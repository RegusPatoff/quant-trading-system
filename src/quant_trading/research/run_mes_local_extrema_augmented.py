"""Add the three original ML features and replay the filtered concurrent strategy."""

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant_trading.research import (
    audit_mes_local_extrema_operations as audit, fvab_diagnostics, mes_local_extrema as labels,
    mes_ml_classifier as ml, mes_ml_multiclass as multi, run_mes_local_extrema_concurrent as concurrent,
    run_mes_local_extrema_study as study, run_mes_ml_classifier as artifacts,
)
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import read_macd_indicator, read_table

MODEL_KIND = "local_extrema_filtered_augmented_model"
MODEL_FILES = ("config.json", "validation.parquet", "features.parquet", multi.MODEL_FILE)


def feature_matrix(archive, indicator, original_columns):
    legacy = ml.features(indicator)
    pd.testing.assert_frame_equal(legacy, indicator[ml.FEATURE_COLUMNS], check_exact=False, rtol=1e-7, atol=1e-9)
    columns = [*original_columns, *ml.FEATURE_COLUMNS]
    if len(set(columns)) != len(columns):
        raise ValueError("Las variables adicionales deben ser distintas de las del modelo de referencia")
    return archive[original_columns].join(legacy, how="left")[columns]


def publish_model(catalog, control, indicator, context):
    from lightgbm import Booster

    experiment_id = control["experiment_id"]
    source = study.study_path(catalog, experiment_id)
    artifacts.verify_bundle(source, study.KIND, study.FILES)
    original = control["config"]["model"]
    old_config = artifacts.load_json(source / "config.json")
    label_manifest = labels.travel_path(catalog, experiment_id, propagate=True) / "manifest.json"
    if (original["id"] != source.name or original["source_manifest_sha256"] != file_hash(source / "manifest.json")
            or original["booster_sha256"] != file_hash(source / multi.MODEL_FILE)
            or old_config["source_manifest_sha256"] != file_hash(label_manifest)
            or old_config["model"] != (multi.MODEL_OPTIONS | {"class_weight": "balanced"})
            or old_config["threshold"] != original["threshold"] or "resampling" in old_config):
        raise ValueError("El control requiere el modelo de febrero entrenado con pesos y sus etiquetas archivadas")
    archived, _ = labels.read_travel(catalog, experiment_id, propagate=True)
    split = study.partitions(archived)
    matrix_archive = pd.read_parquet(source / "features.parquet")
    pd.testing.assert_index_equal(matrix_archive.index, archived.index)
    validation = pd.read_parquet(source / "validation.parquet")
    train_mask, validation_mask = split.values()
    pd.testing.assert_series_equal(archived.loc[validation_mask, "filtered_target"], validation.filtered_target)
    matrix = feature_matrix(matrix_archive, indicator, original["feature_columns"])
    columns = matrix.columns.tolist()
    config = {
        "source_model": original, "source_manifest_sha256": file_hash(label_manifest), "target": "filtered_target",
        "partitions": old_config["partitions"], "feature_columns": columns, "added_features": ml.FEATURE_COLUMNS,
        "model": old_config["model"], "threshold": original["threshold"], "context": context,
    }
    folder = labels.bundle_path(catalog, experiment_id).with_name(f"{experiment_id}-filtered-12-v1")

    def write(path):
        model = multi.fit_feature_subset(matrix.loc[train_mask], archived.loc[train_mask, "filtered_target"],
                                         columns, class_weight="balanced")
        evaluation = matrix.loc[validation_mask]
        probabilities = multi.score_feature_subset(model.booster_, evaluation, original["threshold"], columns)
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        restored = Booster(model_file=str(path / multi.MODEL_FILE))
        reread = multi.score_feature_subset(restored, evaluation, original["threshold"], columns)
        pd.testing.assert_frame_equal(probabilities, reread)
        probabilities.join(validation.filtered_target).to_parquet(path / "validation.parquet")
        matrix.to_parquet(path / "features.parquet")
        artifacts.dump(path / "config.json", config)

    artifacts.publish_bundle(folder, MODEL_KIND, MODEL_FILES, write)
    if artifacts.digest(artifacts.load_json(folder / "config.json")) != artifacts.digest(config):
        raise ValueError("Ya existe un modelo ampliado archivado con otra configuración")
    model = original | {
        "id": folder.name, "source_manifest_sha256": file_hash(folder / "manifest.json"),
        "booster_sha256": file_hash(folder / multi.MODEL_FILE), "feature_columns": columns,
        "selected_subset": "nueve variables originales mas MACD, RSI y EMA9", "added_features": ml.FEATURE_COLUMNS,
    }
    return model, validation, pd.read_parquet(folder / "validation.parquet")


def compared_trades(reference, trades):
    keys = ["signal_utc", "direction"]
    old = reference.set_index(keys)
    new = trades.set_index(keys)
    common = old.index.intersection(new.index)
    cols = [column for column in audit.TRADE_CHECK if column not in keys]
    pd.testing.assert_frame_equal(old.loc[common, cols], new.loc[common, cols], check_exact=False,
                                  check_dtype=False, rtol=1e-12, atol=1e-12)
    groups = {"shared": new.loc[common], "only_nine": old.loc[~old.index.isin(common)],
              "only_twelve": new.loc[~new.index.isin(common)]}
    return {name: {"trades": len(group), "net_usd": float(group.net_usd.sum())} for name, group in groups.items()}


def publish(catalog, control):
    if (control["config"]["rules"].get("directional_entry_filters") != concurrent.FILTERS
            or not control["config"]["rules"].get("concurrent_independent_positions")
            or len(control["config"]["model"]["feature_columns"]) != 9):
        raise ValueError("El control debe ser la ejecución concurrente de nueve variables con filtros LONG/SHORT")
    reference = next(run for run in catalog.runs(control["experiment_id"]) if run["id"] == control["config"]["control_run_id"])
    prepared, _, assumptions = audit.archived_inputs(reference)
    coverage = fvab_diagnostics.verified_sessions(control)
    if coverage["sessions"] != prepared.sessions:
        raise ValueError("La cobertura no coincide con el control concurrente")
    chart = read_macd_indicator(control).set_index("available_utc")
    context = artifacts.code_context()
    for source in (__file__, study.__file__, concurrent.__file__, audit.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    model, original, augmented = publish_model(catalog, control, chart, context)
    score_columns = augmented.columns.drop("filtered_target")
    chart = chart.drop(columns=score_columns).join(augmented[score_columns])
    chart["decision"] = chart.pred_long.map({1: "LONG", 0: "FLAT"}).mask(chart.pred_short.eq(1), "SHORT")
    chart.loc[chart.confidence_rejected.astype("boolean").fillna(False), "decision"] = "LOW_CONFIDENCE"
    config = control["config"].copy()
    config.pop("run_id")
    config.update(context=context, model=model, feature_control_id=control["id"],
                  rules=config["rules"] | {"feature_columns": model["feature_columns"]})
    path = control["artifact_dir"].parent / artifacts.digest(config)
    fresh = not path.exists()
    if fresh:
        prices = chart.loc[augmented.index]
        predictions = audit.candidates(prices, audit.BASE)
        rejected = concurrent.directional_rejections(prices, predictions)
        start, end = map(date.fromisoformat, (config["start_ny"], config["end_ny_exclusive"]))
        signals, trades, equity = concurrent.replay_concurrent(prepared, predictions, start, assumptions,
                                                              rejected_signals=rejected)
        exposures = concurrent.exposure_events(trades)
        metrics = artifacts.finance(trades, equity, signals, start, end, len(prepared.windows))
        metrics["concurrent"] = concurrent.concurrent_statistics(control, signals, trades, exposures)
        prior = read_table(control, "trades.csv", ("signal_utc", "entry_utc", "exit_utc"))
        metrics["feature_comparison"] = {
            "control_id": control["id"], "classification_nine": study.metrics(original.filtered_target, original)[0],
            "classification_twelve": study.metrics(augmented.filtered_target, augmented)[0],
            "trade_overlap": compared_trades(prior, trades),
            "delta_net_usd": float(metrics["net_profit_usd"] - control["metrics"]["net_profit_usd"]),
        }
        concurrent.publish_artifacts(path, config, metrics, signals, trades, equity, chart=chart.reset_index(),
                                     exposure=exposures, coverage=coverage)
    fvab_diagnostics.verified_sessions({"id": path.name, "artifact_dir": path})
    catalog.import_run(control["experiment_id"], path, dataset=control["dataset_dir"], period_class="exploración",
                       git_dirty=context["git_dirty"], executed_at=datetime.now(UTC).isoformat() if fresh else None)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, help="Ejecución concurrente archivada de nueve variables")
    args = parser.parse_args()
    catalog = Catalog()
    matches = [run for run in catalog.runs() if run["id"].startswith(args.control)]
    if len(matches) != 1:
        parser.error("El identificador debe seleccionar un único control")
    path = publish(catalog, matches[0])
    metrics = artifacts.load_json(path / "metrics.json")
    print(f"Ejecución {path.name[:10]} | {metrics['trades']} operaciones | {metrics['net_profit_usd']:+.2f} USD | "
          f"drawdown {metrics['max_drawdown_usd']:.2f} USD")
    print(metrics["feature_comparison"])


if __name__ == "__main__":
    main()
