"""Audit 2023 MES sessions, select features on 2021–2022, and replay the winning model."""

import argparse
from datetime import UTC, datetime
import os
from pathlib import Path

import pandas as pd

from quant_trading.research import (
    mes_macd_mtf as macd, mes_ml_classifier as ml, mes_ml_extrema as extrema,
    mes_ml_multiclass as multi, mes_ml_profile as profile, run_mes_ml_balanced as balanced,
    run_mes_ml_classifier as runner,
)
from quant_trading.research.catalog import Catalog, file_hash

YEARS = ("2021", "2022")
TICKS = (0, 1, 2)
AUDIT_FILE = "label_audit.csv"
SELECTION_RULE = "pooled macro F1; ties: mean directional precision, balanced accuracy, fewer features, name"


def phase_labels(prepared, reference, phase):
    matrix, _, outcomes = balanced.archived_frames(reference, phase)
    _, expected = runner.phase_matrix(prepared, phase)
    pd.testing.assert_frame_equal(expected, matrix[expected.columns], check_dtype=False, check_exact=True)
    windows = pd.DataFrame([(session, opening + macd.ENTRY_START, opening + macd.FULL_SESSION_CUTOFF)
                            for session, (opening, _, _) in prepared.windows.items()],
                           columns=["session", "first", "last"]).set_index("session")
    eligible = matrix[["session"]].join(windows, on="session")
    stamps = eligible.index.to_series()
    times = stamps.loc[stamps.ge(eligible["first"]) & stamps.le(eligible["last"])]
    expected_events = pd.MultiIndex.from_product([times, [-1, 1]], names=["available_utc", "direction"])
    actual_events = pd.MultiIndex.from_frame(outcomes[["available_utc", "direction"]]).sort_values()
    if not actual_events.equals(expected_events):
        raise ValueError(f"El archivo no cubre ambas direcciones en todas las velas elegibles de {phase}")
    regular_bars = prepared.indicator.loc[prepared.indicator.session.isin(prepared.windows)]
    target, events = extrema.label(matrix, regular_bars, outcomes)
    audit = extrema.session_audit(prepared.sessions, events)
    return extrema.extend_features(matrix, prepared.indicator), target, events, audit


def score_summary(target, scores):
    result = multi.classification(target, scores)
    report = result["classification_report"]
    return {
        "accuracy": report["accuracy"],
        "balanced_accuracy": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "directional_precision": (report["LONG"]["precision"] + report["SHORT"]["precision"]) / 2,
        "long_precision": report["LONG"]["precision"], "long_recall": report["LONG"]["recall"],
        "short_precision": report["SHORT"]["precision"], "short_recall": report["SHORT"]["recall"],
        "confusion_matrix": result["confusion_matrix"],
    }


def select_features(matrix, target):
    if not matrix.session.between(*runner.PARTITIONS["training"], inclusive="left").all():
        raise ValueError("La selección de variables solo acepta la partición 2019–2022")
    trials = []
    for name, columns in extrema.FEATURE_SETS.items():
        forward_scores, folds = [], []
        for year in YEARS:
            fit_rows = matrix.session.lt(f"{year}-01-01")
            test_rows = matrix.session.str.startswith(year)
            model = multi.fit(matrix.loc[fit_rows], target.loc[fit_rows], class_weight="balanced",
                              feature_columns=columns)
            scores = multi.infer(model.booster_, matrix.loc[test_rows], extrema.THRESHOLD, feature_columns=columns)
            forward_scores.append(scores)
            folds.append({"year": year, **score_summary(target.loc[test_rows], scores)})
        pooled = pd.concat(forward_scores)
        metrics = score_summary(target.loc[pooled.index], pooled)
        trials.append({"feature_set": name, "columns": columns, **metrics, "folds": folds})
        print(f"{name}: F1 macro {metrics['macro_f1']:.4f}, accuracy {metrics['accuracy']:.4f}, "
              f"precisión direccional {metrics['directional_precision']:.4f}", flush=True)
    trials.sort(key=lambda trial: (-trial["macro_f1"], -trial["directional_precision"], -trial["balanced_accuracy"],
                                   len(trial["columns"]), trial["feature_set"]))
    return {"selected": trials[0]["feature_set"], "candidates": trials, "criterion": SELECTION_RULE, "years": YEARS}


def persist(path, name, phase, sample, booster, columns):
    matrix, target, events, audit = sample
    scores = multi.infer(booster, matrix, extrema.THRESHOLD, feature_columns=columns)
    report = runner.labeled_report(scores, target, events, None, multiclass=True)
    session_events = events.loc[events.label_status.isin(["labeled_close", "labeled_wick"])]
    report["label_audit"] = {
        "calendar_dates": len(audit), "eligible_sessions": int(audit.issue.isna().sum()),
        "sessions_with_targets": int(session_events.session.nunique()),
        "exclusions": audit.issue.value_counts().to_dict(),
        "outcomes": {label: events.loc[events.direction.eq(side), "label_status"].value_counts().to_dict()
                     for label, side in ml.SIDES.items()},
        "classification": score_summary(target, scores),
    }
    runner.persist_phase(path, phase, matrix, target, events, scores, report, name)
    audit.to_csv(path / AUDIT_FILE, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model-id", required=True)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    args = parser.parse_args()
    model_id = args.reference_model_id
    if not args.dataset or len(model_id) != 64 or any(ch not in "0123456789abcdef" for ch in model_id):
        parser.error("Se requiere --dataset o MES_PARQUET_DIR y el identificador completo de PROFILE-DISTANCES")
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, runner.ROOT)
    reference = output / "models" / model_id
    info = runner.model_info(reference, 5)
    if info["comparison_variant"] != multi.PROFILE_DISTANCE_STRATEGY:
        raise ValueError("Se requiere el modelo PROFILE-DISTANCES con reentradas y riesgo original")
    context = runner.code_context()
    for source in (__file__, extrema.__file__, balanced.__file__, profile.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    catalog = Catalog()
    prepared, metadata = runner.prepare_phase("training", 5, dataset, quality, snapshot)
    if metadata != info["training"]:
        raise ValueError("El snapshot de entrenamiento difiere del que generó los resultados hipotéticos")
    training = phase_labels(prepared, reference, "training")
    print("Etiquetado 2019–2022 conciliado con el archivo de simulaciones.", flush=True)
    prepared, audit_metadata = runner.prepare_phase("validation", 5, dataset, quality, snapshot)
    controls = runner.matched_ml_runs(catalog, "validation", audit_metadata, 5, TICKS, None,
                                     strategy=multi.PROFILE_DISTANCE_STRATEGY, model_id=model_id)
    source_prediction = runner.archived_predictions(output, reference, controls)
    audited = phase_labels(prepared, source_prediction, "validation")
    print(f"Auditoría 2023: {len(audited[3])} fechas, {len(audited[2])} resultados direccionales.", flush=True)
    ranking = select_features(training[0], training[1])
    name = ranking["selected"]
    version, columns = extrema.FEATURE_SCHEMAS[name]
    config = {key: info[key] for key in ("experiment", "training", "timeframe", "class_order", "model_options")}
    config.update(comparison_variant=extrema.STRATEGY, partitions={key: runner.PARTITIONS[key]
                  for key in ("training", "validation")}, context=context, feature_set=name, features=columns,
                  feature_version=version, label_rules=extrema.LABEL_RULES, feature_selection=ranking,
                  reference_model_id=model_id, reference_manifest_sha256=file_hash(reference / "manifest.json"),
                  confidence_rules={"fixed_threshold": extrema.THRESHOLD},
                  feature_rules=ml.FEATURE_RULES | multi.CONTEXT_FEATURE_RULES | {
                      "profile": profile.PROFILE_RULES, "price_action": profile.PRICE_ACTION_RULES,
                      "atr_normalized": "use the closed bar ATR; normalized distances are in ATR units",
                  })
    model_dir = output / "models" / runner.digest(config)

    def write_model(path):
        model = multi.fit(training[0], training[1], class_weight="balanced", feature_columns=columns)
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        reloaded = runner.load_model(path, ml.MULTICLASS_2R)
        pd.testing.assert_frame_equal(multi.infer(model.booster_, training[0], extrema.THRESHOLD, feature_columns=columns),
                                      multi.infer(reloaded, training[0], extrema.THRESHOLD, feature_columns=columns))
        persist(path, model_dir.name, "training", training, reloaded, columns)
        runner.dump(path / "training.json", config | {
            "model_id": model_dir.name, "trained_utc": datetime.now(UTC).isoformat(),
            "model_parameters": model.get_params(), "roundtrip_verified": True,
            "confidence_selection": {"threshold": extrema.THRESHOLD, "method": "fixed as PROFILE-DISTANCES"},
        })

    runner.publish_bundle(model_dir, "training", (*runner.DATA_FILES, multi.MODEL_FILE, "training.json", AUDIT_FILE),
                          write_model)
    prediction = {"phase": "validation", "model_id": model_dir.name, "dataset": audit_metadata, "context": context,
                  "feature_version": version, "confidence_threshold": extrema.THRESHOLD,
                  "reference_prediction_id": source_prediction.name,
                  "reference_manifest_sha256": file_hash(source_prediction / "manifest.json")}
    prediction_dir = output / "predictions" / model_dir.name / runner.digest(prediction)

    def write_predictions(path):
        persist(path, model_dir.name, "validation", audited, runner.load_model(model_dir, ml.MULTICLASS_2R), columns)
        runner.dump(path / "prediction_config.json", prediction)

    runner.publish_bundle(prediction_dir, "prediction", (*runner.DATA_FILES, "prediction_config.json", AUDIT_FILE),
                          write_predictions)
    reports = {"training": runner.load_json(model_dir / "classification.json"),
               "validation": runner.load_json(prediction_dir / "classification.json")}
    print(f"Modelo {model_dir.name}, conjunto {name}, auditoría {prediction_dir / AUDIT_FILE}", flush=True)
    for path in runner.backtest(catalog, output, dataset, prepared, audit_metadata, "validation", model_dir,
                                prediction_dir, reports, 5, TICKS, None, context, controls=controls,
                                pnl_strategy=ml.MULTICLASS_2R, balanced_reference=True):
        config = runner.load_json(path / "config.json")
        metrics = runner.load_json(path / "metrics.json")
        print(f"{config['assumptions']['slippage_ticks']} ticks: {path.name[:10]}, "
              f"{metrics['trades']} operaciones, {metrics['net_profit_usd']:+.2f} USD", flush=True)


if __name__ == "__main__":
    main()
