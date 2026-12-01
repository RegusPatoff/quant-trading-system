"""Compare seven fixed feature groups with frozen MES multiclass 2R labels."""

import argparse
import os
from pathlib import Path

import pandas as pd

from quant_trading.research import mes_ml_classifier as ml
from quant_trading.research import mes_ml_feature_engine as engine
from quant_trading.research import mes_ml_multiclass as multi
from quant_trading.research import run_mes_ml_balanced as balanced
from quant_trading.research import run_mes_ml_classifier as runner
from quant_trading.research.catalog import Catalog, file_hash

TIMEFRAME = 5
TICKS = (0, 1, 2)
FINANCIAL_METRICS = (
    "net_profit_usd", "profit_factor", "max_drawdown_usd", "win_rate", "expectancy_usd",
    "trades", "eligible_sessions", "net_usd_per_eligible_session", "mean_mfe_points",
    "mean_mae_points", "mean_mfe_r", "mean_mae_r", "commissions_usd", "modeled_slippage_usd",
)
STUDY_ARTIFACTS = ("predictive.csv", "trading.csv", "breakdowns.csv", "config.json")


def feature_values(prepared, reference, phase):
    matrix, _, _ = balanced.archived_frames(reference, phase)
    bars = prepared.indicator
    pd.testing.assert_frame_equal(bars.loc[matrix.index, runner.META], matrix[runner.META],
                                  check_dtype=False, check_exact=True)
    values = ml.features(bars, feature_group="ALL", timeframe=TIMEFRAME).loc[matrix.index]
    pd.testing.assert_frame_equal(values[ml.FEATURE_COLUMNS], matrix[ml.FEATURE_COLUMNS],
                                  check_dtype=False, check_exact=True)
    return values


def predictive_row(phase, group, metrics):
    row = {"phase": phase, "group": group}
    row.update({key: value for key, value in metrics.items() if not isinstance(value, (dict, list))})
    row.update(metrics["errors"])
    for side, scores in metrics["per_class"].items():
        side_name = side.lower()
        row.update({f"{key}_{side_name}": val for key, val in scores.items()})
        row[f"predictions_{side_name}"] = metrics["predictions"][side]
        row[f"roc_auc_{side_name}"] = metrics["roc_auc_ovr"][side]
        row[f"average_precision_{side_name}"] = metrics["average_precision_ovr"][side]
    return row


def financial_row(phase, group, path, metrics):
    row = {"phase": phase, "group": group, "slippage_ticks_per_side": (
        runner.load_json(path / "config.json")["assumptions"]["slippage_ticks"]),
        "run_id": path.name, "artifact_dir": str(path)}
    row.update({key: metrics[key] for key in FINANCIAL_METRICS})
    for side in ("LONG", "SHORT"):
        result = metrics["breakdowns"].get("direction", {}).get(side, {})
        row[f"trades_{side.lower()}"] = result.get("trades", 0)
        row[f"net_usd_{side.lower()}"] = result.get("net_usd", 0.)
    for count, gain in metrics["top_winners_usd"].items():
        row[f"top_{count}_winners_usd"] = gain
        row[f"net_without_top_{count}_winners_usd"] = row["net_profit_usd"] - gain
    return row


def publish_results(output, config, predictions, financial, coverage, breakdowns):
    ranking = (
        predictions.loc[predictions.phase.eq("validation") & predictions.group.ne("ALWAYS_FLAT")]
        .assign(directional_recall=lambda rows: (rows.recall_long + rows.recall_short) / 2)
        .sort_values(["macro_f1", "directional_precision", "directional_recall", "group"],
                     ascending=[False, False, False, True])
    )
    key = ["phase", "group", "slippage_ticks_per_side"]
    pnl = financial.set_index(key).net_profit_usd
    financial["pnl_delta_vs_base_usd"] = [
        pnl[phase, group, ticks] - pnl[phase, "BASE", ticks]
        for phase, group, ticks in financial[key].itertuples(index=False, name=None)]
    financial["pnl_delta_vs_zero_ticks_usd"] = [
        pnl[phase, group, ticks] - pnl[phase, group, 0]
        for phase, group, ticks in financial[key].itertuples(index=False, name=None)]
    directory = output / "study18" / runner.digest(config)

    def write(path):
        predictions.to_csv(path / "predictive.csv", index=False)
        financial.to_csv(path / "trading.csv", index=False)
        pd.DataFrame(breakdowns, columns=["run_id", "phase", "group", "slippage_ticks_per_side",
                                         "breakdown", "bucket", "trades", "net_usd", "mean_r"]
                     ).to_csv(path / "breakdowns.csv", index=False)
        runner.dump(path / "config.json", config | {"validation_ranking": ranking.group.tolist(),
                    "validation_winner": ranking.iloc[0].group, "feature_coverage": coverage,
                    "prediction_ranking": "validation macro F1, directional precision, directional mean recall",
                    "evaluations": len(financial)})

    runner.publish_bundle(directory, "multiclass-feature-study", STUDY_ARTIFACTS, write)
    print("\nValidación predictiva, orden por F1 macro:", flush=True)
    print(ranking[["group", "macro_f1", "directional_precision", "recall_short", "recall_long"]].to_string(index=False),
          flush=True)
    print("\n" + financial.pivot(index=["group", "phase"], columns="slippage_ticks_per_side",
                                  values="net_profit_usd").to_string(), flush=True)
    print(f"Informe verificado: {directory}", flush=True)
    return directory


def prior_results(directory, config):
    runner.verify_bundle(directory, "multiclass-feature-study", STUDY_ARTIFACTS)
    prior = runner.load_json(directory / "config.json")
    if any(runner.digest(prior.get(key)) != runner.digest(value) for key, value in config.items()):
        raise ValueError("El estudio de origen debe usar las mismas particiones, dataset, controles y política")
    if set(prior["models"]) != set(engine.GROUPS):
        raise ValueError("Se requiere el estudio original con los siete grupos")
    return (prior["models"], *(pd.read_csv(directory / file).to_dict("records") for file in STUDY_ARTIFACTS[:3]))


def run(catalog, dataset, output, quality, snapshot, context, reference, *, prior_study=None):
    info = runner.model_info(reference, TIMEFRAME)
    training, training_meta = runner.prepare_phase("training", TIMEFRAME, dataset, quality, snapshot)
    if training_meta != info["training"] or info.get("comparison_variant") != multi.PROFILE_DISTANCE_STRATEGY:
        raise ValueError("El estudio requiere exactamente los datos del modelo balanceado PROFILE-DISTANCES")
    values = {"training": feature_values(training, reference, "training")}
    del training
    evaluation = {}
    for phase in runner.EVALUATION:
        print(f"Verificando datos y etiquetas archivadas: {phase}", flush=True)
        prepared, metadata = runner.prepare_phase(phase, TIMEFRAME, dataset, quality, snapshot)
        controls = runner.matched_ml_runs(catalog, phase, metadata, TIMEFRAME, TICKS, None,
                                          strategy=multi.PROFILE_DISTANCE_STRATEGY, model_id=reference.name)
        archived = runner.archived_predictions(output, reference, controls)
        values[phase] = feature_values(prepared, archived, phase)
        evaluation[phase] = (prepared, metadata, controls, archived)

    config = {"study": multi.FEATURE_STUDY, "timeframe_minutes": TIMEFRAME, "ticks_per_side": TICKS,
              "partitions": runner.PARTITIONS, "reference_model_id": reference.name,
              "controls": {phase: {str(tick): control["id"] for tick, control in group[2].items()}
                           for phase, group in evaluation.items()},
              "dataset": snapshot, "feature_engine": engine.VERSION, "confidence_threshold": balanced.THRESHOLD}
    predictions, financial, breakdowns, models = [], [], [], {}
    variants = {name: group for name, group in multi.STUDY_GROUPS.items() if group in engine.GROUPS}
    if prior_study is not None:
        models, predictions, financial, breakdowns = prior_results(output / "study18" / prior_study, config)
        config["prior_study_id"] = prior_study
        variants = {multi.VOLUME_VALUE: multi.STUDY_GROUPS[multi.VOLUME_VALUE]}
    for variant, group in variants.items():
        print(f"Entrenando y evaluando {group}", flush=True)
        model = balanced.train_reference(reference, output, context, context_metadata=training_meta,
                                         study=variant, study_values=values["training"])
        models[group] = model.name
        reports = {"training": runner.load_json(model / "classification.json")}
        inputs = {}
        for phase, (prepared, metadata, controls, archived) in evaluation.items():
            bundle = balanced.predict_reference(archived, model, output, phase, metadata, context,
                                                study_values=values[phase])
            reports[phase] = runner.load_json(bundle / "classification.json")
            inputs[phase] = bundle
        for phase, report in reports.items():
            scores = report["predictive_study"]
            predictions.append(predictive_row(phase, group, scores["model"]))
            if group == "BASE":
                predictions.append(predictive_row(phase, "ALWAYS_FLAT", scores["always_flat"]))

        for phase, (prepared, metadata, controls, _) in evaluation.items():
            for path in runner.backtest(catalog, output, dataset, prepared, metadata, phase, model, inputs[phase],
                                        reports, TIMEFRAME, TICKS, None, context, controls=controls,
                                        pnl_strategy=ml.MULTICLASS_2R, balanced_reference=True):
                metrics = runner.load_json(path / "metrics.json")
                row = financial_row(phase, group, path, metrics)
                financial.append(row)
                for dimension in ("year", "direction"):
                    for bucket, result in metrics["breakdowns"].get(dimension, {}).items():
                        breakdowns.append({**{k: row[k] for k in ("run_id", "phase", "group", "slippage_ticks_per_side")},
                                           "breakdown": dimension, "bucket": bucket, **result})
                print(f"  {phase} · {row['slippage_ticks_per_side']} ticks · {path.name[:10]} · "
                      f"{row['trades']} operaciones · {row['net_profit_usd']:+,.2f} USD", flush=True)

    config.update(models=models, context=context)
    coverage = {phase: {"rows": len(matrix), "missing": matrix.isna().sum().to_dict()}
                for phase, matrix in values.items()}
    return publish_results(output, config, pd.DataFrame(predictions), pd.DataFrame(financial), coverage, breakdowns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model-id", required=True)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, default=runner.ROOT)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--add-volume-value-to", metavar="STUDY_ID",
                        help="Evalúa BASE + VOLUME + VALUE y conserva como comparación el estudio indicado")
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    if len(args.reference_model_id) != 64 or any(ch not in "0123456789abcdef" for ch in args.reference_model_id):
        parser.error("Indica el identificador completo de referencia")
    prior_study = args.add_volume_value_to
    if prior_study is not None and (len(prior_study) != 64 or any(ch not in "0123456789abcdef" for ch in prior_study)):
        parser.error("Indica el identificador completo del estudio de origen")
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, args.output)
    context = runner.feature_context(runner.code_context())
    for source in (__file__, balanced.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    print("Verificando datos y etiquetas archivadas: training", flush=True)
    run(Catalog(args.catalog), dataset, output, quality, snapshot, context,
        output / "models" / args.reference_model_id, prior_study=prior_study)


if __name__ == "__main__":
    main()
