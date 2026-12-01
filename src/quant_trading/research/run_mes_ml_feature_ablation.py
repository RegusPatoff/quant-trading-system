"""Select an ordered subset of ALL by backward elimination on frozen 2R labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean
import os

import pandas as pd

from quant_trading.research import mes_ml_classifier as ml, mes_ml_multiclass as multi
from quant_trading.research import run_mes_ml_balanced as balanced, run_mes_ml_classifier as runner
from quant_trading.research import run_mes_ml_feature_study as study
from quant_trading.research.catalog import Catalog, file_hash

YEARS = ("2020", "2021", "2022")
RANK_FIELDS = ("macro_f1", "directional_precision", "directional_recall")
CRITERION = "equal mean of yearly macro F1; ties use directional precision then mean LONG/SHORT recall"


def development_folds(matrix, target):
    if not matrix.session.between(*runner.PARTITIONS["training"], inclusive="left").all():
        raise ValueError("La ablación solo admite datos del periodo de entrenamiento")
    folds = {}
    for year in YEARS:
        past = matrix.session.lt(f"{year}-01-01") & target.notna()
        future = matrix.session.str.startswith(year) & target.notna()
        folds[year] = (matrix.loc[past], target.loc[past], matrix.loc[future], target.loc[future])
    return folds


def evaluate_subset(columns, folds):
    yearly = {}
    for year, (train, y_train, validation, y_true) in folds.items():
        model = multi.fit_feature_subset(train, y_train, list(columns), class_weight="balanced")
        scores = multi.score_feature_subset(model.booster_, validation, balanced.THRESHOLD, columns)
        result = multi.classification(y_true, scores)
        confusion = result["confusion_matrix"]
        directional = sum(row[0] + row[2] for row in confusion)
        report = result["classification_report"]
        yearly[year] = {"macro_f1": report["macro avg"]["f1-score"],
                        "directional_precision": (confusion[0][0] + confusion[2][2]) / directional
                        if directional else 0.,
                        "directional_recall": mean(report[side]["recall"] for side in ("SHORT", "LONG"))}
    return {**{key: mean(row[key] for row in yearly.values()) for key in RANK_FIELDS}, "years": yearly}


def backward_selection(columns, evaluate, progress=None):
    """Evaluate each available removal, accepting at most one per round."""
    current = tuple(columns)
    baseline, = evaluate([current])
    all_f1 = baseline["macro_f1"]
    rows, removed = [], []

    for round_id in range(1, len(columns)):
        candidates = [tuple(column for column in current if column != drop) for drop in current]
        results = list(evaluate(candidates))
        rank = lambda metrics: tuple(metrics[key] for key in RANK_FIELDS)
        best = max(range(len(results)), key=lambda idx: rank(results[idx]))
        accepted = rank(results[best]) >= rank(baseline)
        for idx, (drop, subset, metrics) in enumerate(zip(current, candidates, results, strict=True)):
            rows.append({"round": round_id, "removed": drop, "columns": ",".join(subset), "size": len(subset),
                         "selected": accepted and idx == best, "baseline_macro_f1": baseline["macro_f1"],
                         "delta_macro_f1": metrics["macro_f1"] - baseline["macro_f1"],
                         **{key: metrics[key] for key in RANK_FIELDS},
                         **{f"{key}_{year}": val for year, yearly in metrics["years"].items()
                            for key, val in yearly.items()},
                         **{f"delta_macro_f1_{year}": yearly["macro_f1"] - baseline["years"][year]["macro_f1"]
                            for year, yearly in metrics["years"].items()}})
        if progress:
            progress(round_id, current[best], results[best], baseline, accepted)
        if not accepted:
            break
        removed.append(current[best])
        current, baseline = candidates[best], results[best]

    return {"columns": list(current), "removed": removed, "all_macro_f1": all_f1, "selected_scores": baseline,
            "subsets_tested": len(rows) + 1, "folds": list(YEARS), "criterion": CRITERION}, rows


def search(training, reference, output, context, workers):
    config = {"strategy": multi.FEATURE_ABLATION, "reference_model_id": reference.name,
              "reference_manifest_sha256": file_hash(reference / "manifest.json"), "context": context,
              "years": YEARS, "confidence_threshold": balanced.THRESHOLD, "criterion": CRITERION,
              "feature_columns": training["features"]}
    directory = output / "ablation" / runner.digest(config)

    def progress(round_id, feature, candidate, baseline, accepted):
        result = "se retira" if accepted else "se conserva el conjunto"
        print(f"Ronda {round_id} · {feature} · F1 {baseline['macro_f1']:.6f} → "
              f"{candidate['macro_f1']:.6f} · {result}", flush=True)

    def write(path):
        matrix, target, _ = balanced.archived_frames(reference, "training")
        folds = development_folds(matrix, target)
        print("Velas etiquetadas por corte (entrenamiento, evaluación): "
              + str({year: (len(rows[0]), len(rows[2])) for year, rows in folds.items()}), flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            measure = partial(evaluate_subset, folds=folds)
            result, history = backward_selection(training["features"], partial(pool.map, measure), progress)
        runner.dump(path / "selection.json", config | result)
        pd.DataFrame(history).to_csv(path / "candidates.csv", index=False)

    runner.publish_bundle(directory, "feature-ablation", ("selection.json", "candidates.csv"), write)
    return directory, runner.load_json(directory / "selection.json")


def evaluate_final(catalog, dataset, output, quality, snapshot, context, reference, model, selection_dir):
    reports = {"training": runner.load_json(model / "classification.json")}
    inputs = {}
    for phase in runner.EVALUATION:
        prepared, metadata = runner.prepare_phase(phase, study.TIMEFRAME, dataset, quality, snapshot)
        controls = runner.matched_ml_runs(catalog, phase, metadata, study.TIMEFRAME, study.TICKS, None,
                                          strategy=multi.ALL_FEATURE_STUDY, model_id=reference.name)
        archived = runner.archived_predictions(output, reference, controls)
        predictions = balanced.predict_reference(archived, model, output, phase, metadata, context)
        reports[phase] = runner.load_json(predictions / "classification.json")
        inputs[phase] = prepared, metadata, controls, predictions

    financial, predictive = [], []
    for phase, (prepared, metadata, controls, predictions) in inputs.items():
        for path in runner.backtest(catalog, output, dataset, prepared, metadata, phase, model, predictions,
                                    reports, study.TIMEFRAME, study.TICKS, None, context, controls=controls,
                                    pnl_strategy=ml.MULTICLASS_2R, balanced_reference=True):
            metrics = runner.load_json(path / "metrics.json")
            row = study.financial_row(phase, "ABLATION", path, metrics)
            control = controls[row["slippage_ticks_per_side"]]
            row.update(all_run_id=control["id"], all_pnl_usd=control["metrics"]["net_profit_usd"],
                       all_drawdown_usd=control["metrics"]["max_drawdown_usd"],
                       pnl_delta_vs_all_usd=row["net_profit_usd"] - control["metrics"]["net_profit_usd"])
            financial.append(row)
        for group, report in (("ABLATION", reports[phase]), ("ALL", controls[0]["metrics"]["classification"][phase])):
            predictive.append(study.predictive_row(phase, group, report["predictive_study"]["model"]))
    directory = output / "ablation_results" / runner.digest({"selection": selection_dir.name, "model": model.name})

    def write(path):
        pd.DataFrame(financial).to_csv(path / "trading.csv", index=False)
        pd.DataFrame(predictive).to_csv(path / "predictive.csv", index=False)

    runner.publish_bundle(directory, "feature-ablation-results", ("trading.csv", "predictive.csv"), write)
    print(pd.DataFrame(predictive)[["phase", "group", *RANK_FIELDS[:2], "recall_short", "recall_long"]]
          .to_string(index=False), flush=True)
    print(pd.DataFrame(financial)[["phase", "slippage_ticks_per_side", "net_profit_usd", "all_pnl_usd",
                                   "profit_factor", "max_drawdown_usd", "trades", "run_id"]].to_string(index=False),
          flush=True)
    print(f"Comparación verificada: {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-model-id", required=True)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if not args.dataset or args.workers < 1:
        parser.error("Indica un dataset local y un número de workers positivo")
    if len(args.all_model_id) != 64 or any(char not in "0123456789abcdef" for char in args.all_model_id):
        parser.error("Indica el identificador completo de ALL")
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, runner.ROOT)
    reference = output / "models" / args.all_model_id
    info = runner.model_info(reference, study.TIMEFRAME)
    if (info.get("comparison_variant") != multi.ALL_FEATURE_STUDY
            or info["training"]["snapshot_report_sha256"] != snapshot["snapshot_report_sha256"]
            or info["confidence_selection"]["threshold"] != balanced.THRESHOLD
            or info["model_options"] != multi.MODEL_OPTIONS | {"class_weight": "balanced"}):
        raise ValueError("Se requiere el ALL balanceado archivado para el mismo snapshot y umbral")
    context = runner.feature_context(runner.code_context())
    for source in (__file__, balanced.__file__, study.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    selection_dir, selection = search(info, reference, output, context, args.workers)
    print(f"{selection['subsets_tested']} subconjuntos evaluados · {len(selection['columns'])} variables elegidas · "
          f"F1 {selection['all_macro_f1']:.6f} → {selection['selected_scores']['macro_f1']:.6f}", flush=True)
    print(f"Selección verificada: {selection_dir}\n{selection['columns']}", flush=True)
    summary = {key: selection[key] for key in ("columns", "removed", "folds", "criterion", "selected_scores")}
    summary.update(bundle=selection_dir.name, manifest_sha256=file_hash(selection_dir / "manifest.json"))
    model = balanced.train_reference(reference, output, context, context_metadata=info["training"],
                                     study=multi.FEATURE_ABLATION, selection=summary)
    evaluate_final(Catalog(), dataset, output, quality, snapshot, context, reference, model, selection_dir)


if __name__ == "__main__":
    main()
