"""Evaluate a capped stop and conditionally select a feature set on development years."""

import argparse
from dataclasses import dataclass, replace
from datetime import UTC, datetime
import os
from pathlib import Path

import pandas as pd

from quant_trading.research import mes_ml_classifier as ml, mes_ml_multiclass as multi, mes_orb
from quant_trading.research import run_mes_ml_balanced as balanced, run_mes_ml_classifier as runner
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.mes_macd_mtf import Prepared

DESIGN_SESSION = "2023-01-04"
DEVELOPMENT_YEARS = ("2021", "2022")
TICKS = (0, 1, 2)
THRESHOLD = balanced.THRESHOLD


@dataclass
class Sample:
    prepared: Prepared
    metadata: dict
    matrix: pd.DataFrame
    target: pd.Series
    events: pd.DataFrame
    reference: Path


def load_sample(phase, prepared, metadata, reference, *, resume=None):
    matrix, target, events = balanced.archived_frames(resume or reference, phase)
    pd.testing.assert_frame_equal(prepared.indicator.reindex(matrix.index)[runner.META], matrix[runner.META],
                                  check_dtype=False, check_exact=True)
    if resume is None:
        _, events = ml.net_pnl_labels(prepared, matrix, full_session=True, trailing_stop=True, capped_stop=True)
        target = multi.targets_at_2r(matrix.index, events)
    else:
        pd.testing.assert_series_equal(multi.targets_at_2r(matrix.index, events), target)
        if not events.loc[events.status.eq("filled"), "initial_risk_points"].between(2, ml.STOP_CAP_POINTS).all():
            raise ValueError("Los eventos archivados no respetan el stop limitado")
    print(f"Etiquetas {phase}: {target.notna().sum()} evaluables, "
          f"{target.eq(1).sum()} LONG y {target.eq(-1).sum()} SHORT", flush=True)
    return Sample(prepared, metadata, matrix, target, events, reference)


def resume_prediction(output, model_dir, phase, metadata, reference):
    expected = {"phase": phase, "model_id": model_dir.name, "dataset": metadata,
                "reference_prediction_id": reference.name,
                "reference_manifest_sha256": file_hash(reference / "manifest.json")}
    for path in sorted((output / "predictions" / model_dir.name).iterdir()):
        if not (path / "prediction_config.json").is_file():
            continue
        config = runner.load_json(path / "prediction_config.json")
        if all(config.get(key) == value for key, value in expected.items()):
            return path
    raise ValueError(f"Faltan las etiquetas limitadas archivadas para {phase}")


def operative_scores(matrix, scores):
    fields = ["session", "bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS]
    return matrix[fields].join(scores[[*ml.DECISION_FIELDS, "confidence_rejected"]])


def select_features(sample):
    if not sample.matrix.session.between(*runner.PARTITIONS["training"], inclusive="left").all():
        raise ValueError("La selección de variables solo admite datos del periodo de entrenamiento")
    costs = mes_orb.Assumptions(.75, 2)
    candidates = []
    for feature_set, (_, columns) in multi.CAP_FEATURE_SETS.items():
        folds = []
        for year in DEVELOPMENT_YEARS:
            past = sample.matrix.session.lt(f"{year}-01-01")
            future = sample.matrix.session.str.startswith(year)
            model = multi.fit(sample.matrix.loc[past], sample.target.loc[past], class_weight="balanced",
                              feature_columns=columns)
            matrix = sample.matrix.loc[future]
            scores = multi.infer(model.booster_, matrix, THRESHOLD, feature_columns=columns)
            fold = replace(sample.prepared, windows={day: window for day, window in sample.prepared.windows.items()
                                                     if day.startswith(year)})
            start = pd.Timestamp(f"{year}-01-01").date()
            _, trades, equity = ml.replay(fold, operative_scores(matrix, scores), start, costs, max_entries=None,
                                          full_session=True, trailing_stop=True, capped_stop=True)
            folds.append({"year": year, "eligible_sessions": len(fold.windows), "trades": len(trades),
                          "net_usd": float(trades.net_usd.sum()), "drawdown_usd": float(equity.drawdown_usd.max())})
        candidates.append({"feature_set": feature_set, "columns": columns, "folds": folds,
                           "net_usd": sum(fold["net_usd"] for fold in folds),
                           "max_fold_drawdown_usd": max(fold["drawdown_usd"] for fold in folds)})
    ranking = sorted(candidates, key=lambda row: (-row["net_usd"], row["max_fold_drawdown_usd"], len(row["columns"]),
                                                  row["feature_set"]))
    return {"selected": ranking[0]["feature_set"], "candidates": ranking,
            "criterion": "highest pooled net USD at two ticks; ties use lower drawdown and fewer features"}


def write_model(sample, reference_info, output, context, strategy, feature_set, selection=None):
    version, columns = multi.CAP_FEATURE_SETS[feature_set]
    config = {key: reference_info[key] for key in (
        "experiment", "training", "partitions", "timeframe", "feature_rules", "class_order", "model_options",
    )}
    config.update(comparison_variant=strategy, feature_set=feature_set, features=columns, feature_version=version,
                  label_rules=ml.CAPPED_2R_LABEL_RULES, context=context, reference_model_id=reference_info["model_id"],
                  reference_manifest_sha256=file_hash(sample.reference / "manifest.json"),
                  confidence_rules=reference_info["confidence_rules"], design_session=DESIGN_SESSION)
    if selection is not None:
        config["feature_selection"] = selection
    directory = output / "models" / runner.digest(config)

    def write(path):
        model = multi.fit(sample.matrix, sample.target, class_weight="balanced", feature_columns=columns)
        if model.get_params() != reference_info["model_parameters"]:
            raise ValueError("La configuración del clasificador difiere de PROFILE-DISTANCES")
        scores = multi.infer(model.booster_, sample.matrix, THRESHOLD, feature_columns=columns)
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        reloaded = multi.infer(runner.load_model(path, ml.MULTICLASS_2R), sample.matrix, THRESHOLD,
                               feature_columns=columns)
        pd.testing.assert_frame_equal(scores, reloaded, check_exact=True)
        report = runner.labeled_report(scores, sample.target, sample.events, None, multiclass=True)
        runner.persist_phase(path, "training", sample.matrix, sample.target, sample.events, scores, report, directory.name)
        runner.dump(path / "training.json", config | {
            "model_id": directory.name, "trained_utc": datetime.now(UTC).isoformat(),
            "model_parameters": model.get_params(), "roundtrip_verified": True,
            "confidence_selection": reference_info["confidence_selection"],
        })

    runner.publish_bundle(directory, "training", (*runner.DATA_FILES, multi.MODEL_FILE, "training.json"), write)
    return directory


def write_predictions(sample, model_dir, output, phase, context):
    info = runner.model_info(model_dir, 5)
    config = {"phase": phase, "model_id": model_dir.name, "dataset": sample.metadata, "context": context,
              "feature_version": info["feature_version"], "confidence_threshold": THRESHOLD,
              "reference_prediction_id": sample.reference.name,
              "reference_manifest_sha256": file_hash(sample.reference / "manifest.json")}
    directory = output / "predictions" / model_dir.name / runner.digest(config)

    def write(path):
        model = runner.load_model(model_dir, ml.MULTICLASS_2R)
        scores = multi.infer(model, sample.matrix, THRESHOLD, feature_columns=info["features"])
        report = runner.labeled_report(scores, sample.target, sample.events, None, multiclass=True)
        runner.persist_phase(path, phase, sample.matrix, sample.target, sample.events, scores, report, model_dir.name)
        runner.dump(path / "prediction_config.json", config)

    runner.publish_bundle(directory, "prediction", (*runner.DATA_FILES, "prediction_config.json"), write)
    return directory


def evaluate(catalog, dataset, output, samples, controls, model_dir, context):
    reports = {"training": runner.load_json(model_dir / "classification.json")}
    predictions = {phase: write_predictions(sample, model_dir, output, phase, context)
                   for phase, sample in samples.items()}
    reports.update({phase: runner.load_json(path / "classification.json") for phase, path in predictions.items()})
    deltas = {}
    for phase, sample in samples.items():
        for path in runner.backtest(catalog, output, dataset, sample.prepared, sample.metadata, phase, model_dir,
                                    predictions[phase], reports, 5, TICKS, None, context, controls=controls[phase],
                                    pnl_strategy=ml.MULTICLASS_2R, balanced_reference=True):
            config = runner.load_json(path / "config.json")
            metrics = runner.load_json(path / "metrics.json")
            ticks = config["assumptions"]["slippage_ticks"]
            if ticks == 2:
                daily = pd.read_csv(path / "paired_sessions.csv")
                deltas[phase] = float(daily.loc[daily.date.ne(DESIGN_SESSION), "delta_pnl_usd"].sum())
            print(f"{phase}, {ticks} ticks: {path.name[:10]}, {metrics['trades']} operaciones, "
                  f"{metrics['net_profit_usd']:+.2f} USD", flush=True)
    return deltas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model-id", required=True)
    parser.add_argument("--resume-model-id", help="Reutiliza el modelo con stop limitado y sus etiquetas verificadas")
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    if len(args.reference_model_id) != 64 or any(ch not in "0123456789abcdef" for ch in args.reference_model_id):
        parser.error("Indica el identificador completo del modelo PROFILE-DISTANCES")
    if args.resume_model_id and (len(args.resume_model_id) != 64
                                 or any(ch not in "0123456789abcdef" for ch in args.resume_model_id)):
        parser.error("Indica el identificador completo del modelo con stop limitado")
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, runner.ROOT)
    catalog = Catalog()
    reference = output / "models" / args.reference_model_id
    info = runner.model_info(reference, 5)
    if (info.get("comparison_variant") != multi.PROFILE_DISTANCE_STRATEGY
            or info["confidence_selection"]["threshold"] != THRESHOLD
            or info["model_parameters"].get("class_weight") != "balanced"):
        raise ValueError("Se requiere PROFILE-DISTANCES balanceado con umbral fijo de 0.55")
    context = runner.code_context()
    for source in (__file__, balanced.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    prepared, metadata = runner.prepare_phase("training", 5, dataset, quality, snapshot)
    if metadata != info["training"]:
        raise ValueError("El snapshot no coincide con los datos de entrenamiento de PROFILE-DISTANCES")
    if args.resume_model_id:
        cap = output / "models" / args.resume_model_id
        saved = runner.model_info(cap, 5)
        if (saved.get("comparison_variant") != multi.CAPPED_PROFILE_STRATEGY
                or saved["reference_model_id"] != reference.name
                or saved["reference_manifest_sha256"] != file_hash(reference / "manifest.json")
                or saved["confidence_selection"] != info["confidence_selection"]
                or saved["model_parameters"] != info["model_parameters"] or saved["training"] != metadata
                or any(saved["context"]["code_sha256"].get(name) != context["code_sha256"][name]
                       for name in ("mes_ml_classifier.py", "mes_ml_multiclass.py", "mes_fvab.py", "mes_macd_mtf.py"))):
            raise ValueError("El modelo de reanudación no coincide con las reglas y datos de esta tanda")
        training = load_sample("training", prepared, metadata, reference, resume=cap)
    else:
        training = load_sample("training", prepared, metadata, reference)
        cap = write_model(training, info, output, context, multi.CAPPED_PROFILE_STRATEGY, "all")
    controls, samples = {}, {}
    for phase in runner.EVALUATION:
        prepared, metadata = runner.prepare_phase(phase, 5, dataset, quality, snapshot)
        controls[phase] = runner.matched_ml_runs(catalog, phase, metadata, 5, TICKS, None,
                                                strategy=multi.PROFILE_DISTANCE_STRATEGY, model_id=reference.name)
        predictions = runner.archived_predictions(output, reference, controls[phase])
        resume = resume_prediction(output, cap, phase, metadata, predictions) if args.resume_model_id else None
        samples[phase] = load_sample(phase, prepared, metadata, predictions, resume=resume)
    deltas = evaluate(catalog, dataset, output, samples, controls, cap, context)
    print(f"Deltas a 2 ticks sin el día de diseño: {deltas}", flush=True)
    if any(delta <= 0 for delta in deltas.values()):
        print("El stop limitado no mejora ambos periodos. No se seleccionan nuevas variables.", flush=True)
        return
    selection = select_features(training)
    print(f"Selección 2021–2022: {selection}", flush=True)
    selected = write_model(training, info, output, context, multi.CAPPED_PROFILE_SELECTED, selection["selected"], selection)
    capped_controls = {
        phase: runner.matched_ml_runs(catalog, phase, sample.metadata, 5, TICKS, None,
                                      strategy=multi.CAPPED_PROFILE_STRATEGY, model_id=cap.name)
        for phase, sample in samples.items()
    }
    evaluate(catalog, dataset, output, samples, capped_controls, selected, context)


if __name__ == "__main__":
    main()
