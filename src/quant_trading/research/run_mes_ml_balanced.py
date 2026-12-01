"""Compare balanced multiclass weights using verified, frozen reference archives."""

import argparse
from datetime import UTC, datetime
import os
from pathlib import Path

import numpy as np
import pandas as pd

from quant_trading.research import mes_ml_classifier as ml, mes_ml_multiclass as multi, mes_ml_profile as profile
from quant_trading.research import run_mes_ml_classifier as runner
from quant_trading.research.catalog import Catalog, file_hash

THRESHOLD = .55


def archived_frames(directory, phase):
    """Read immutable inputs; labels are never joined to inference features."""
    kind = "training" if phase == "training" else "prediction"
    required = (*runner.DATA_FILES, "training.json", multi.MODEL_FILE) if kind == "training" else (
        *runner.DATA_FILES, "prediction_config.json",
    )
    runner.verify_bundle(directory, kind, required)
    matrix = pd.read_parquet(directory / "features.parquet")
    labels = pd.read_parquet(directory / "labels.parquet")
    events = pd.read_parquet(directory / "label_events.parquet")
    start, end = runner.PARTITIONS[phase]
    if (matrix.empty or not matrix.index.is_unique or not matrix.index.is_monotonic_increasing
            or not labels.index.equals(matrix.index)
            or not matrix.session.between(start, end, inclusive="left").all()
            or not matrix.period.eq(phase).all() or not labels.period.eq(phase).all()
            or not events.period.eq(phase).all()):
        raise ValueError(f"El archivo no corresponde a la partición {phase}")
    return matrix.drop(columns="period"), labels.target, events.drop(columns="period")


def enrich_matrix(matrix, indicator):
    """Add context to the same frozen observations without changing labels or sample membership."""
    values = multi.context_features(indicator).reindex(matrix.index)
    try:
        pd.testing.assert_frame_equal(matrix[ml.FEATURE_COLUMNS], values[ml.FEATURE_COLUMNS],
                                      check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError("Las variables reconstruidas no coinciden con las observaciones de referencia") from error
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Faltan valores finitos de contexto; revisa ATR, calentamiento y segmentos")
    return matrix.join(values[["macd_atr", "rsi14"]])


def attach_study_columns(matrix, study, values, *, columns=None):
    if study == multi.FEATURE_ABLATION:
        return matrix[[*runner.META, *dict.fromkeys([*columns, *ml.FEATURE_COLUMNS])]]
    if study in multi.STUDY_GROUPS:
        columns = multi.COMPARISON_FEATURES[study][1]
        selected = values.loc[matrix.index, columns]
        pd.testing.assert_frame_equal(matrix[ml.FEATURE_COLUMNS], selected[ml.FEATURE_COLUMNS],
                                      check_dtype=False, check_exact=True)
        return matrix[runner.META].join(selected)
    additions = multi.FEATURE_ADDITIONS.get(study)
    if additions is None:
        return matrix
    columns = additions[2]
    if (values is None or not values.index.is_unique or not matrix.index.isin(values.index).all()):
        raise ValueError("Faltan observaciones causales para el estudio de variables")
    selected = values.loc[matrix.index, columns]
    if np.isinf(selected.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("Las variables del estudio contienen valores infinitos")
    return matrix.join(selected)


def train_reference(reference_dir, output, context, *, context_indicator=None, context_metadata=None,
                    study=None, study_values=None, selection=None):
    info = runner.model_info(reference_dir, 5)
    with_context = context_indicator is not None
    reference_variant = multi.BALANCED_STRATEGY if with_context else None
    if study:
        reference_variant = (multi.PROFILE_DISTANCE_STRATEGY if study in multi.STUDY_GROUPS
                             else multi.FEATURE_STUDY_REFERENCES[study])
    if study == multi.FEATURE_ABLATION:
        reference_variant = multi.ALL_FEATURE_STUDY
    reference_columns = multi.COMPARISON_FEATURES[reference_variant][1] if reference_variant else ml.FEATURE_COLUMNS
    reference_weight = "balanced" if reference_variant else None
    reference_options = multi.MODEL_OPTIONS | ({"class_weight": "balanced"} if reference_variant else {})
    if (info["experiment"] != ml.MULTICLASS_2R or info["model_options"] != reference_options
            or info["model_parameters"].get("class_weight") != reference_weight
            or info["features"] != reference_columns
            or info["confidence_selection"]["threshold"] != THRESHOLD
            or info["partitions"] != {key: list(value) for key, value in runner.PARTITIONS.items()}):
        raise ValueError("Se requiere la referencia multicategoría con el esquema y el peso esperados, y umbral 0.55")
    if reference_variant and (info.get("comparison_variant") != reference_variant or context_metadata != info["training"]):
        raise ValueError("La variante requiere el modelo de referencia y exactamente sus datos de entrenamiento")
    config = {key: info[key] for key in (
        "experiment", "training", "partitions", "timeframe", "features", "feature_version", "feature_rules",
        "label_rules", "class_order",
    )}
    config.update(
        comparison_variant=multi.CONTEXT_STRATEGY if with_context else multi.BALANCED_STRATEGY,
        model_options=multi.MODEL_OPTIONS | {"class_weight": "balanced"}, context=context,
        reference_model_id=reference_dir.name, reference_manifest_sha256=file_hash(reference_dir / "manifest.json"),
        confidence_rules={"selection": "fixed_reference_threshold", "threshold": THRESHOLD, "retuned": False},
    )
    if with_context:
        config.update(features=multi.CONTEXT_FEATURE_COLUMNS, feature_version=multi.CONTEXT_FEATURE_VERSION,
                      feature_rules=info["feature_rules"] | {"context": multi.CONTEXT_FEATURE_RULES})
    if study:
        version, columns = (multi.ablation_schema(selection["columns"]) if study == multi.FEATURE_ABLATION
                            else multi.COMPARISON_FEATURES[study])
        study_rules = {"columns": columns}
        if study in multi.PROFILE_STAGES:
            study_rules["profile"] = profile.PROFILE_RULES
        if study == multi.PRICE_ACTION_STRATEGY:
            study_rules["price_action"] = profile.PRICE_ACTION_RULES
        if study in multi.STUDY_GROUPS:
            study_rules.update(group=multi.STUDY_GROUPS[study], engine=runner.engine.RULES,
                               warmup_calendar_days=runner.shared.WARMUP_DAYS, missing_values="LightGBM native NaN")
        if study == multi.FEATURE_ABLATION:
            study_rules["selection"] = selection
        config.update(comparison_variant=study, features=columns, feature_version=version,
                      feature_rules=info["feature_rules"] | {"study": study_rules})
    model_id = runner.digest(config)
    directory = output / "models" / model_id

    def write(path):
        matrix, target, events = archived_frames(reference_dir, "training")
        if with_context:
            matrix = enrich_matrix(matrix, context_indicator)
        columns = config["features"]
        if study:
            matrix = attach_study_columns(matrix, study, study_values, columns=columns)
        model = multi.fit_feature_subset(matrix, target, columns, class_weight="balanced")
        parameters = model.get_params()
        expected = info["model_parameters"] | {"class_weight": "balanced"}
        if parameters != expected:
            raise ValueError("Se han modificado parámetros distintos a class_weight")
        scores = multi.score_feature_subset(model.booster_, matrix, THRESHOLD, columns)
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        reloaded = multi.score_feature_subset(runner.load_model(path, ml.MULTICLASS_2R), matrix, THRESHOLD, columns)
        pd.testing.assert_frame_equal(scores, reloaded, check_dtype=False, check_exact=True)
        report = runner.labeled_report(scores, target, events, None, multiclass=True)
        if study in multi.STUDY_GROUPS:
            report["predictive_study"] = multi.predictive_study_metrics(target, scores)
        runner.persist_phase(path, "training", matrix, target, events, scores, report, model_id)
        counts = target.dropna().value_counts()
        runner.dump(path / "training.json", config | {
            "model_id": model_id, "trained_utc": datetime.now(UTC).isoformat(),
            "model_parameters": parameters, "roundtrip_verified": True,
            "class_counts": {str(side): int(counts[side]) for side in multi.CLASSES},
            "class_weights": {str(side): len(target.dropna()) / (3 * int(counts[side])) for side in multi.CLASSES},
            "confidence_selection": {"threshold": THRESHOLD, "selection": "fixed_reference_threshold", "retuned": False},
        })

    runner.publish_bundle(directory, "training", (*runner.DATA_FILES, multi.MODEL_FILE, "training.json"), write)
    return directory


def predict_reference(reference_dir, model_dir, output, phase, metadata, context, *, context_indicator=None,
                      study_values=None):
    info = runner.model_info(model_dir, 5)
    if info["training"]["snapshot_report_sha256"] != metadata["snapshot_report_sha256"]:
        raise ValueError("La evaluación requiere el mismo snapshot que el entrenamiento")
    config = {"phase": phase, "model_id": model_dir.name, "dataset": metadata, "context": context,
              "feature_version": info["feature_version"], "confidence_threshold": THRESHOLD,
              "reference_prediction_id": reference_dir.name,
              "reference_manifest_sha256": file_hash(reference_dir / "manifest.json")}
    directory = output / "predictions" / model_dir.name / runner.digest(config)

    def write(path):
        reference_config = runner.load_json(reference_dir / "prediction_config.json")
        if (reference_config["phase"] != phase or reference_config["dataset"] != metadata
                or reference_config["model_id"] != info["reference_model_id"]):
            raise ValueError("Las predicciones de referencia no corresponden al modelo y dataset esperados")
        matrix, target, events = archived_frames(reference_dir, phase)
        if info.get("comparison_variant") == multi.CONTEXT_STRATEGY:
            if context_indicator is None:
                raise ValueError("Se requieren los indicadores con su calentamiento para la variante de contexto")
            matrix = enrich_matrix(matrix, context_indicator)
        variant = info.get("comparison_variant")
        if variant in multi.FEATURE_STUDY_REFERENCES or variant in multi.STUDY_GROUPS:
            matrix = attach_study_columns(matrix, variant, study_values, columns=info["features"])
        scores = multi.score_feature_subset(runner.load_model(model_dir, ml.MULTICLASS_2R), matrix, THRESHOLD,
                                            info["features"])
        report = runner.labeled_report(scores, target, events, None, multiclass=True)
        if variant in multi.STUDY_GROUPS:
            report["predictive_study"] = multi.predictive_study_metrics(target, scores)
        runner.persist_phase(path, phase, matrix, target, events, scores, report, model_dir.name)
        runner.dump(path / "prediction_config.json", config)

    runner.publish_bundle(directory, "prediction", (*runner.DATA_FILES, "prediction_config.json"), write)
    return directory


def run_feature_study(catalog, dataset, output, quality, snapshot, context, reference_dir, ticks):
    training, training_meta = runner.prepare_phase("training", 5, dataset, quality, snapshot)
    evaluation = {phase: runner.prepare_phase(phase, 5, dataset, quality, snapshot) for phase in runner.EVALUATION}
    original = {
        phase: runner.matched_ml_runs(catalog, phase, metadata, 5, [2], None,
                                      strategy=multi.CONTEXT_STRATEGY, model_id=reference_dir.name)[2]["metrics"]
        for phase, (_, metadata) in evaluation.items()
    }

    def evaluate(name, reference, training_values=None, evaluation_values=None):
        print(f"Variante: {name}", flush=True)
        model_dir = train_reference(reference, output, context, context_metadata=training_meta,
                                    study=name, study_values=training_values)
        reports = {"training": runner.load_json(model_dir / "classification.json")}
        inputs = []
        results = {}
        for phase, (prepared, metadata) in evaluation.items():
            controls = runner.matched_ml_runs(catalog, phase, metadata, 5, ticks, None,
                                              strategy=multi.FEATURE_STUDY_REFERENCES[name], model_id=reference.name)
            archived = runner.archived_predictions(output, reference, controls)
            predictions = predict_reference(archived, model_dir, output, phase, metadata, context,
                                            study_values=evaluation_values[phase] if evaluation_values else None)
            reports[phase] = runner.load_json(predictions / "classification.json")
            inputs.append((phase, prepared, metadata, predictions, controls))
        for phase, prepared, metadata, predictions, controls in inputs:
            for path in runner.backtest(catalog, output, dataset, prepared, metadata, phase, model_dir, predictions,
                                        reports, 5, ticks, None, context, controls=controls,
                                        pnl_strategy=ml.MULTICLASS_2R, balanced_reference=True):
                config = runner.load_json(path / "config.json")
                metrics = runner.load_json(path / "metrics.json")
                if config["assumptions"]["slippage_ticks"] == 2:
                    results[phase] = metrics
                print(f"{phase}, {config['assumptions']['slippage_ticks']} ticks: {path.name[:10]} "
                      f"({metrics['trades']} operaciones, {metrics['net_profit_usd']:+.2f} USD)", flush=True)
        improves = all(
            results[phase]["net_profit_usd"] > baseline["net_profit_usd"]
            and results[phase]["max_drawdown_usd"] <= baseline["max_drawdown_usd"]
            for phase, baseline in original.items()
        )
        return model_dir, improves

    two_features, improves = evaluate(multi.CONTEXT_ONLY_STRATEGY, reference_dir)
    accepted = improves
    reference = two_features
    training_profile = profile.price_profile_features(training.indicator)
    evaluation_profile = {phase: profile.price_profile_features(prepared.indicator)
                          for phase, (prepared, _) in evaluation.items()}
    for name in multi.PROFILE_STAGES:
        reference, improves = evaluate(name, reference, training_profile, evaluation_profile)
        accepted = accepted or improves
    if not accepted:
        evaluate(multi.PRICE_ACTION_STRATEGY, two_features, profile.price_action_features(training.indicator),
                 {phase: profile.price_action_features(prepared.indicator)
                  for phase, (prepared, _) in evaluation.items()})
    else:
        print("Alguna variante mejoró el control de cinco variables en los dos periodos a 2 ticks, sin mayor drawdown.",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-model-id", required=True)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, default=runner.ROOT)
    parser.add_argument("--catalog", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--context-features", action="store_true",
                        help="Añade MACD/ATR y RSI14 frente al control balanceado de tres variables")
    variants.add_argument("--feature-study", action="store_true",
                          help="Ejecuta el estudio secuencial con el modelo BALANCED-CONTEXT como referencia")
    parser.add_argument("--ticks", type=int, nargs="+", choices=(0, 1, 2), default=(0, 1, 2))
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    if len(args.reference_model_id) != 64 or any(ch not in "0123456789abcdef" for ch in args.reference_model_id):
        parser.error("Indica el identificador completo de referencia")
    if len(set(args.ticks)) != len(args.ticks):
        parser.error("No repitas escenarios de ticks")
    if args.feature_study and 2 not in args.ticks:
        parser.error("El estudio necesita el escenario de 2 ticks para evaluar la mejora")
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, args.output)
    context = runner.code_context()
    context["code_sha256"][Path(__file__).name] = file_hash(__file__)
    catalog = Catalog(args.catalog)
    reference_dir = output / "models" / args.reference_model_id
    if args.feature_study:
        for source in (profile.__file__, profile.uniform_histogram.__code__.co_filename):
            context["code_sha256"][Path(source).name] = file_hash(source)
        run_feature_study(catalog, dataset, output, quality, snapshot, context, reference_dir, args.ticks)
        return
    if args.context_features:
        prepared, metadata = runner.prepare_phase("training", 5, dataset, quality, snapshot)
        model_dir = train_reference(reference_dir, output, context, context_indicator=prepared.indicator,
                                    context_metadata=metadata)
        del prepared
    else:
        model_dir = train_reference(reference_dir, output, context)
    print(f"Modelo balanceado: {model_dir.name}; umbral fijo: {THRESHOLD}", flush=True)
    reports = {"training": runner.load_json(model_dir / "classification.json")}
    inputs = []
    for phase in runner.EVALUATION:
        prepared, metadata = runner.prepare_phase(phase, 5, dataset, quality, snapshot)
        controls = runner.matched_ml_runs(catalog, phase, metadata, 5, args.ticks, None,
                                           strategy=multi.BALANCED_STRATEGY if args.context_features else ml.MULTICLASS_2R_MULTI_ENTRY,
                                           model_id=reference_dir.name)
        reference_predictions = runner.archived_predictions(output, reference_dir, controls)
        predictions = predict_reference(reference_predictions, model_dir, output, phase, metadata, context,
                                        context_indicator=prepared.indicator if args.context_features else None)
        reports[phase] = runner.load_json(predictions / "classification.json")
        inputs.append((phase, prepared, metadata, predictions, controls))
        print(f"Predicciones {phase}: {predictions.name}", flush=True)
    for phase, prepared, metadata, predictions, controls in inputs:
        for path in runner.backtest(catalog, output, dataset, prepared, metadata, phase, model_dir, predictions,
                                    reports, 5, args.ticks, None, context, controls=controls,
                                    pnl_strategy=ml.MULTICLASS_2R, balanced_reference=True):
            print(f"Evaluación {phase}: {path}", flush=True)


if __name__ == "__main__":
    main()
