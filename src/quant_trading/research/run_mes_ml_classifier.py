"""Train, score and backtest MES-ML-CLASSIFIER-001 using the local Parquet snapshot."""

import argparse
from collections import Counter
from datetime import UTC, datetime, timedelta
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import tempfile

import pandas as pd

from quant_trading.data import databento_mes
from quant_trading.research import (
    fvab_diagnostics, macd_value_audit, mes_fvab, mes_macd_mtf as macd, mes_ml_classifier as ml, mes_ml_labels as labels,
    mes_ml_multiclass as multi, mes_orb, run_mes_macd_mtf as shared, run_mes_orb,
)
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research import (
    mes_ml_extrema as extrema, mes_ml_feature_engine as engine, mes_ml_profile as profile, volume_profile,
)
from quant_trading.research.dashboard_data import read_table
from quant_trading.research.fvab_comparison import uncertainty
from quant_trading.research.registry import _git_context

PARTITIONS = {"training": ("2019-05-06", "2023-01-01"), "validation": ("2023-01-01", "2024-01-01"),
              "diagnostic": ("2024-01-01", "2026-01-01")}
EVALUATION = ("validation", "diagnostic")
HOLDOUT = "2026-01-01"
ROOT = Path("artifacts/mes_ml_classifier_001")
HYPOTHESIS = ("Las características de momentum MACD, variación RSI y distancia a EMA9 permiten identificar "
              "oportunidades LONG y SHORT con capacidad predictiva suficiente para generar operaciones rentables después de costes")
DATA_FILES = ("features.parquet", "labels.parquet", "label_events.parquet", "predictions.parquet", "classification.json")
PNL_CONTROLS = {
    ml.NET_PNL_STRATEGY: ml.STRATEGY,
    ml.NET_PNL_FULL_SESSION: ml.NET_PNL_STRATEGY,
    ml.NET_PNL_TRAILING_STOP: ml.NET_PNL_FULL_SESSION,
    ml.MULTICLASS_2R: ml.NET_PNL_TRAILING_STOP,
}
META = ["bar_open_utc", "session", "segment", "publisher_id", "instrument_id", "contract_symbol",
        "open", "high", "low", "close", "volume", "atr"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def dump(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_json(path):
    return json.loads(path.read_bytes())


def inspect_snapshot(dataset, output):
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output == dataset or output.is_relative_to(dataset):
        raise ValueError("Los experimentos deben guardarse fuera del snapshot de datos")
    quality_path = dataset / "quality.json"
    report = load_json(quality_path)
    query = report["inventory"]["query"]
    if (query["dataset"], query["symbols"], query["schema"], report.get("price_adjustment")) != (
        "GLBX.MDP3", ["MES.n.0"], "ohlcv-1m", "none"
    ):
        raise ValueError("Se requiere GLBX.MDP3 / MES.n.0 / ohlcv-1m sin ajuste")
    return dataset, output, report, {"query": query, "snapshot_report_sha256": file_hash(quality_path),
                                     "price_adjustment": "none"}


def prepare_phase(phase, timeframe, dataset, quality, snapshot, *, execution_audit=False, feature_group=None):
    start, end = PARTITIONS[phase]
    return prepare_interval(start, end, timeframe, dataset, quality, snapshot,
                            execution_audit=execution_audit, feature_group=feature_group)


def prepare_interval(start, end, timeframe, dataset, quality, snapshot, *, execution_audit=False, feature_group=None):
    if not start < end <= HOLDOUT or timeframe not in (1, 5):
        raise ValueError("Temporalidad inválida o acceso a 2026 reservado")
    start_date, end_date = (pd.Timestamp(day).date() for day in (start, end))
    left, right = (pd.Timestamp(day, tz=mes_orb.NY).tz_convert("UTC") for day in (start, end))
    right = min(right, pd.Timestamp(HOLDOUT, tz="UTC"))
    query = snapshot["query"]
    available = pd.Timestamp(query["start"], unit="ns", tz="UTC")
    if left < available or right.value > query["end"]:
        raise ValueError(f"El snapshot no cubre el intervalo {start} / {end}")
    warmup_days = engine.WARMUP_DAYS if feature_group else shared.WARMUP_DAYS
    warmup = max(start_date - timedelta(days=warmup_days), available.tz_convert(mes_orb.NY).date())
    first = max(pd.Timestamp(warmup, tz=mes_orb.NY).tz_convert("UTC"), available)
    raw = databento_mes.load_mes_bars(first, right, directory=dataset)
    if raw.empty or not raw.bar_start_utc.lt(right).all():
        raise ValueError(f"Lectura vacía o fuera del intervalo {start} / {end}")
    content_hash = hashlib.sha256(pd.util.hash_pandas_object(raw, index=False).to_numpy().tobytes()).hexdigest()
    prepared = macd.prepare(raw, warmup, start_date, end_date, timeframe,
                            {row["date"] for row in quality.get("provider_non_available_dates", [])},
                            execution_minutes=1 if execution_audit else timeframe,
                            require_indicator_liquidation=execution_audit)
    if not prepared.windows:
        raise ValueError(f"No hay sesiones elegibles en {start} / {end}")
    metadata = snapshot | {"selected_bars_sha256": content_hash, "rows": len(raw), "warmup_first_utc": str(first),
                           "cutoff_read_utc": str(right), "start_ny": start, "end_ny_exclusive": end}
    return prepared, metadata


def phase_matrix(prepared, phase, *, combined_feature=False, feature_group=None, timeframe=None):
    start, end = PARTITIONS[phase]
    indicator = prepared.indicator
    current = indicator.loc[indicator.session.between(start, end, inclusive="left")]
    values = ml.features(indicator, combined_feature=combined_feature, feature_group=feature_group, timeframe=timeframe)
    if feature_group and not set(ml.FEATURE_COLUMNS).issubset(values.columns):
        values = ml.features(indicator).join(values)
    values = values.reindex(current.index).dropna(subset=ml.FEATURE_COLUMNS if feature_group else None)
    return current, current[META].join(values, how="inner")


def phase_frames(prepared, phase, *, combined_feature=False, pnl_strategy=None, feature_group=None, timeframe=None):
    start, end = PARTITIONS[phase]
    current, matrix = phase_matrix(prepared, phase, combined_feature=combined_feature,
                                   feature_group=feature_group, timeframe=timeframe)
    if pnl_strategy:
        targets, events = ml.net_pnl_labels(
            prepared, matrix, full_session=pnl_strategy in ml.FULL_SESSION_STRATEGIES,
            trailing_stop=pnl_strategy in ml.TRAILING_STOP_STRATEGIES,
        )
        if pnl_strategy == ml.MULTICLASS_2R:
            targets = multi.targets_at_2r(matrix.index, events)
        return matrix, targets, events, None
    targets, events, sensitivity = labels.label_partition(current, start, end)
    return matrix, targets, events, sensitivity


def verify_bundle(directory, bundle_type, required):
    manifest = load_json(directory / "manifest.json")
    if (manifest["id"] != directory.name or manifest["type"] != bundle_type
            or not set(required).issubset(manifest["sha256"])
            or any(file_hash(directory / file) != value for file, value in manifest["sha256"].items())):
        raise ValueError(f"El manifiesto {bundle_type} no coincide con sus archivos: {directory.name}")
    return manifest


def publish_bundle(directory, bundle_type, required, writer):
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".mes-ml-", dir=directory.parent) as temporary:
            result = Path(temporary) / "result"
            result.mkdir()
            writer(result)
            dump(result / "manifest.json", {"id": directory.name, "type": bundle_type,
                                            "sha256": {file: file_hash(result / file) for file in required}})
            try:
                result.rename(directory)
            except OSError:
                if not directory.exists():
                    raise
    return verify_bundle(directory, bundle_type, required)


def labeled_report(scored, target, events, sensitivity, *, multiclass=False):
    report = ml.classify_metrics(scored, target)
    if isinstance(target, pd.DataFrame):
        report["all_rows_target_counts"] = report["true_counts"]
        report["unlabelable_rows"] = len(target) - report["rows_labelable"]
    else:
        report["all_rows_target_counts"] = {str(side): int(target.eq(side).sum()) for side in (-1, 0, 1)}
        report["unlabelable_rows"] = int(target.isna().sum())
    report["label_events"] = {
        name: {status: int(count) for status, count in
               events.loc[events.direction.eq(side), "status"].value_counts().items()}
        for name, side in ml.SIDES.items()
    }
    report["boundary_sensitivity"] = sensitivity
    if multiclass:
        report["multiclass"] = multi.classification(target, scored)
    return report


def persist_phase(path, phase, matrix, target, events, scores, classification, model_id):
    partition = phase
    matrix.assign(period=partition).to_parquet(path / "features.parquet")
    label_frame = target if isinstance(target, pd.DataFrame) else target.to_frame()
    label_frame.assign(period=partition).to_parquet(path / "labels.parquet")
    events.assign(period=partition).to_parquet(path / "label_events.parquet", index=False)
    archive = matrix.join(scores).join(target).assign(model_id=model_id, period=partition)
    archive["decision"] = [ml.decision(a, b)[0] for a, b in zip(archive.pred_long, archive.pred_short, strict=True)]
    if "confidence_rejected" in archive:
        archive.loc[archive.confidence_rejected, "decision"] = "LOW_CONFIDENCE"
        archive.loc[archive.decision.eq("NEUTRAL"), "decision"] = "FLAT"
    archive.to_parquet(path / "predictions.parquet")
    dump(path / "classification.json", classification)


def code_context():
    commit, dirty = _git_context()
    return {"git_head": commit, "git_dirty": dirty, "python": platform.python_version(),
            "dependencies": {name: version(name) for name in
                             ("pandas", "numpy", "pyarrow", "exchange-calendars", "tzdata", "lightgbm", "scipy", "scikit-learn")},
            "code_sha256": {Path(file).name: file_hash(file) for file in
                            (__file__, ml.__file__, multi.__file__, labels.__file__, macd.__file__, mes_fvab.__file__,
                             mes_orb.__file__, databento_mes.__file__, shared.__file__, run_mes_orb.__file__,
                             fvab_diagnostics.__file__)}}


def feature_context(context):
    return context | {"code_sha256": context["code_sha256"] | {
        Path(source.__file__).name: file_hash(source.__file__) for source in (engine, profile, volume_profile)
    }}


def train(prepared, metadata, output, timeframe, context, *, combined_feature=False, pnl_strategy=None, feature_group=None):
    if feature_group and (combined_feature or pnl_strategy):
        raise ValueError("Los grupos utilizan el etiquetado original del clasificador")
    columns = ml.COMBINED_FEATURE_COLUMNS if combined_feature else ml.FEATURE_COLUMNS
    feature_version = ml.COMBINED_FEATURE_VERSION if combined_feature else ml.FEATURE_VERSION
    strategy = pnl_strategy or (ml.COMBINED_FEATURE_STRATEGY if combined_feature else ml.STRATEGY)
    label_rules = ml.PNL_LABEL_SCHEMAS.get(strategy, labels.PARAMETERS)
    config = {"experiment": strategy, "training": metadata, "partitions": PARTITIONS,
              "timeframe": timeframe, "features": columns, "feature_version": feature_version,
              "feature_rules": ml.FEATURE_RULES, "label_rules": label_rules,
              "model_options": ml.MODEL_OPTIONS,
              "context": context}
    if feature_group:
        columns = engine.columns(feature_group)
        strategy = engine.experiment_name(feature_group)
        config.update(experiment=strategy, features=columns, feature_version=engine.VERSION, feature_rules=engine.RULES,
                      feature_group=feature_group)
    if combined_feature:
        config["feature_rules"] = ml.FEATURE_RULES | {"combined_indicator_weights": ml.COMBINED_WEIGHTS}
    multiclass = strategy == ml.MULTICLASS_2R
    model_files = (multi.MODEL_FILE,) if multiclass else tuple(ml.MODEL_FILES.values())
    if multiclass:
        config.update(model_options=multi.MODEL_OPTIONS, class_order=multi.CLASSES, confidence_rules=multi.CONFIDENCE_RULES)
    model_id = digest(config)
    directory = output / "models" / model_id
    required = (*DATA_FILES, *model_files, "training.json")

    def write(path):
        matrix, target, events, sensitivity = phase_frames(prepared, "training", combined_feature=combined_feature,
                                                           pnl_strategy=pnl_strategy, feature_group=feature_group,
                                                           timeframe=timeframe)
        details = {}
        if multiclass:
            confidence = multi.select_confidence(matrix, target, events)
            threshold = confidence["threshold"]
            model = multi.fit(matrix, target)
            scores = multi.infer(model.booster_, matrix, threshold)
            model.booster_.save_model(str(path / multi.MODEL_FILE))
            reloaded = multi.infer(load_model(path, strategy), matrix, threshold)
            parameters = model.get_params()
            details["confidence_selection"] = confidence
        else:
            models = ml.fit_models(matrix, target, feature_columns=columns)
            scores = ml.infer(models, matrix, feature_columns=columns)
            for name, model in models.items():
                model.booster_.save_model(str(path / ml.MODEL_FILES[name]))
            reloaded = ml.infer(ml.load_models(path), matrix, feature_columns=columns)
            parameters = {name: model.get_params() for name, model in models.items()}
        pd.testing.assert_frame_equal(scores, reloaded, check_dtype=False, check_exact=True)
        classification = labeled_report(scores, target, events, sensitivity, multiclass=multiclass)
        persist_phase(path, "training", matrix, target, events, scores, classification, model_id)
        dump(path / "training.json", config | {"model_id": model_id, "trained_utc": datetime.now(UTC).isoformat(),
                                             "model_parameters": parameters, "roundtrip_verified": True} | details)

    publish_bundle(directory, "training", required, write)
    return directory


def load_model(model_dir, strategy):
    if strategy == ml.MULTICLASS_2R:
        from lightgbm import Booster

        return Booster(model_file=str(model_dir / multi.MODEL_FILE))
    return ml.load_models(model_dir)


def model_info(model_dir, timeframe):
    info = load_json(model_dir / "training.json")
    multiclass = info["experiment"] == ml.MULTICLASS_2R
    model_files = (multi.MODEL_FILE,) if multiclass else tuple(ml.MODEL_FILES.values())
    verify_bundle(model_dir, "training", (*DATA_FILES, *model_files, "training.json"))
    schemas = {**multi.FEATURE_SCHEMAS, ml.COMBINED_FEATURE_VERSION: ml.COMBINED_FEATURE_COLUMNS}
    expected_version, expected_features = multi.COMPARISON_FEATURES.get(
        info.get("comparison_variant") if multiclass else None, (ml.FEATURE_VERSION, ml.FEATURE_COLUMNS),
    )
    capped = multiclass and info.get("comparison_variant") in multi.CAPPED_STRATEGIES
    extrema_study = multiclass and info.get("comparison_variant") == extrema.STRATEGY
    ablation = multiclass and info.get("comparison_variant") == multi.FEATURE_ABLATION
    if capped:
        feature_set = info.get("feature_set")
        if (feature_set not in multi.CAP_FEATURE_SETS
                or (info["comparison_variant"] == multi.CAPPED_PROFILE_STRATEGY and feature_set != "all")):
            raise ValueError("Conjunto de variables desconocido para el stop limitado")
        expected_version, expected_features = multi.CAP_FEATURE_SETS[feature_set]
    if extrema_study:
        expected_version, expected_features = extrema.FEATURE_SCHEMAS[info["feature_set"]]
    if ablation:
        expected_version, expected_features = multi.ablation_schema(info["features"])
    group = info.get("feature_group")
    if group:
        if (multiclass or info["experiment"] != engine.experiment_name(group)
                or info["feature_version"] != engine.VERSION or info["label_rules"] != labels.PARAMETERS
                or info["feature_rules"] != engine.RULES):
            raise ValueError("El modelo archivado no corresponde a la versión del grupo de variables")
        schema_columns = engine.columns(group)
    elif ablation:
        schema_columns = expected_features
    else:
        schema_columns = schemas.get(info["feature_version"])
    if (info["model_id"] != model_dir.name or info["timeframe"] != timeframe
            or info["features"] != schema_columns
            or info["training"]["end_ny_exclusive"] != PARTITIONS["training"][1]):
        raise ValueError("El modelo archivado no corresponde a la configuración solicitada")
    label_rules = ml.PNL_LABEL_SCHEMAS.get(info["experiment"])
    if capped:
        label_rules = ml.CAPPED_2R_LABEL_RULES
    if extrema_study:
        label_rules = extrema.LABEL_RULES
    if label_rules is not None and (
        info["label_rules"] != label_rules
        or info["features"] != expected_features or info["feature_version"] != expected_version
    ):
        raise ValueError("El modelo archivado no corresponde al esquema de etiquetas por P&L neto")
    if multiclass and (info["class_order"] != multi.CLASSES
                       or info["confidence_selection"]["threshold"] not in multi.CONFIDENCE_RULES["candidate_thresholds"]):
        raise ValueError("El modelo archivado no corresponde al esquema multicategoría")
    return info


def prediction_bundle(prepared, metadata, output, phase, info, models, context, *, create):
    if phase not in EVALUATION or info["training"]["end_ny_exclusive"] > PARTITIONS[phase][0]:
        raise ValueError("La inferencia requiere una partición posterior al entrenamiento")
    config = {"phase": phase, "model_id": info["model_id"], "dataset": metadata, "context": context,
              "feature_version": info["feature_version"]}
    group = info.get("feature_group")
    if group:
        config.update(feature_group=group, feature_columns=info["features"])
    multiclass = info["experiment"] == ml.MULTICLASS_2R
    if multiclass:
        config["confidence_threshold"] = info["confidence_selection"]["threshold"]
    directory = output / "predictions" / info["model_id"] / digest(config)
    required = (*DATA_FILES, "prediction_config.json")

    def write(path):
        combined_feature = info["features"] == ml.COMBINED_FEATURE_COLUMNS
        pnl_strategy = info["experiment"] if info["experiment"] in ml.PNL_LABEL_SCHEMAS else None
        matrix, target, events, sensitivity = phase_frames(
            prepared, phase, combined_feature=combined_feature, pnl_strategy=pnl_strategy,
            feature_group=group, timeframe=info["timeframe"],
        )
        scores = (multi.infer(models, matrix, config["confidence_threshold"]) if multiclass else
                  ml.infer(models, matrix, feature_columns=info["features"]))
        report = labeled_report(scores, target, events, sensitivity, multiclass=multiclass)
        persist_phase(path, phase, matrix, target, events, scores, report, info["model_id"])
        dump(path / "prediction_config.json", config)

    if create:
        publish_bundle(directory, "prediction", required, write)
    else:
        verify_bundle(directory, "prediction", required)
    return directory


def finance(trades, equity, signals, start, end, eligible):
    metrics = shared.summarize(trades, equity, signals, start, end, eligible)
    month = trades.entry_utc.dt.tz_convert(mes_orb.NY).dt.strftime("%Y-%m") if len(trades) else None
    monthly = {} if month is None else {
        name: {"trades": len(group), "net_usd": float(group.net_usd.sum())}
        for name, group in trades.groupby(month)
    }
    gains = trades.loc[trades.net_usd.gt(0), "net_usd"].astype(float).nlargest(10)
    metrics.update(monthly=monthly, top_winners_usd={str(n): float(gains.head(n).sum()) for n in (5, 10)},
                   pnl_distribution_usd={key: float(trades.net_usd.quantile(q)) if len(trades) else None
                                         for key, q in (("p05", .05), ("median", .50), ("p95", .95))},
                   duration_distribution_minutes={key: float(trades.duration_minutes.quantile(q)) if len(trades) else None
                                                  for key, q in (("p05", .05), ("median", .50), ("p95", .95))},
                   accepted_entries=len(trades))
    return metrics


def experiment_id(catalog, name, related=None):
    existing = next((row["id"] for row in catalog.experiments() if row["name"] == name), None)
    if existing:
        return existing
    if name in {engine.experiment_name(group) for group in engine.GROUPS}:
        return catalog.create(name, "FeatureEngine MES · grupos de variables", "Futuros CME",
                              "Evaluar un grupo de variables con las etiquetas y el clasificador binario originales.",
                              instrument="MES", tags=("MES", "ML", "FeatureEngine"), related_id=related)
    if name == macd.BASE:
        return catalog.create(name, "MACD MTF con ATR", "Futuros CME", "Cruces MACD/SMA y stop de ATR como control.", instrument="MES")
    if name == ml.COMBINED_STRATEGY:
        return catalog.create(name, "LightGBM con filtro de signo del indicador combinado", "Futuros CME",
                              "Evaluar el filtro de signo sobre las predicciones congeladas de MES-ML-CLASSIFIER-001.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == ml.COMBINED_FEATURE_STRATEGY:
        return catalog.create(name, "LightGBM con cuatro features y filtro de signo", "Futuros CME",
                              "Evaluar el indicador combinado como cuarta feature, manteniendo el filtro de signo.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == ml.NET_PNL_STRATEGY:
        return catalog.create(name, "LightGBM con etiquetas por P&L neto", "Futuros CME",
                              "Predecir si cada dirección sería rentable con las reglas de ejecución del backtest.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == ml.NET_PNL_FULL_SESSION:
        return catalog.create(name, "LightGBM con etiquetas de P&L neto y horario ampliado", "Futuros CME",
                              "Evaluar el etiquetado y el replay con entradas hasta las 15:30 NY.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == ml.NET_PNL_TRAILING_STOP:
        return catalog.create(name, "LightGBM con trailing stop en velas de 5 minutos", "Futuros CME",
                              "Evaluar un stop a 1R del mejor cierre favorable tras alcanzar +1R.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == ml.MULTICLASS_2R:
        return catalog.create(name, "LightGBM multicategoría con objetivo 2R", "Futuros CME",
                              "Evaluar un clasificador LONG, SHORT y FLAT con umbral de confianza temporal.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == ml.MULTICLASS_2R_MULTI_ENTRY:
        return catalog.create(name, "LightGBM multicategoría 2R con reentradas", "Futuros CME",
                              "Evaluar las entradas adicionales de un modelo congelado con una posición a la vez.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == ml.MULTICLASS_2R_EXECUTION_AUDIT:
        return catalog.create(name, "LightGBM con señales 5m y ejecución 1m", "Futuros CME",
                              "Medir el efecto de la resolución de ejecución con las predicciones congeladas.",
                              instrument="MES", tags=("MES", "ML", "LightGBM", "execution-audit"), related_id=related)
    if name in multi.CAPPED_STRATEGIES:
        return catalog.create(name, "LightGBM con stop inicial limitado a 12 puntos", "Futuros CME",
                              "Evaluar etiquetas 2R y reentradas con el riesgo del stop limitado desde el fill.",
                              instrument="MES", tags=("MES", "ML", "LightGBM", "Volume Profile"), related_id=related)
    if name == extrema.STRATEGY:
        return catalog.create(name, "LightGBM con extremos locales y filtro de P&L neto", "Futuros CME",
                              "Evaluar los extremos locales que dejan beneficio simulado tras costes.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == multi.BALANCED_STRATEGY:
        return catalog.create(name, "LightGBM multicategoría 2R con reentradas y clases balanceadas", "Futuros CME",
                              "Comparar class_weight=balanced con el modelo original al mismo umbral fijo de 0.55.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name == multi.CONTEXT_STRATEGY:
        return catalog.create(name, "LightGBM 2R balanceado con MACD/ATR y RSI14", "Futuros CME",
                              "Evaluar dos variables de contexto frente al modelo balanceado de tres variables, al umbral fijo 0.55.",
                              instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)
    if name in multi.FEATURE_STUDY_REFERENCES:
        selected = ", ".join(multi.COMPARISON_FEATURES[name][1])
        return catalog.create(name, "LightGBM balanceado con un conjunto alternativo de variables", "Futuros CME",
                              f"Evaluar {selected} frente al control con las mismas etiquetas y costes.",
                              instrument="MES", tags=("MES", "ML", "LightGBM", "Volume Profile"), related_id=related)
    if name in multi.STUDY_GROUPS:
        return catalog.create(name, "Comparación de variables LightGBM multiclase", "Futuros CME",
                              "Evaluar cambios en predicción y trading conservando las etiquetas de objetivo 2R.",
                              instrument="MES", tags=("MES", "ML", "FeatureEngine", "LightGBM"), related_id=related)
    return catalog.create(name, "Clasificadores LightGBM LONG y SHORT independientes", "Futuros CME", HYPOTHESIS,
                          instrument="MES", tags=("MES", "ML", "LightGBM"), related_id=related)


def in_catalog(catalog, path, experiment, dataset, phase, dirty, fresh):
    period_class = "validación" if phase == "validation" else "exploración"
    catalog.import_run(experiment, path, dataset=dataset, period_class=period_class, git_dirty=dirty,
                       executed_at=datetime.now(UTC).isoformat() if fresh else None)
    return next(run for run in catalog.runs(experiment) if run["id"] == path.name)


def matched_ml_runs(catalog, phase, metadata, timeframe, ticks, max_entries, *, strategy, model_id=None):
    candidates = [r for r in catalog.runs() if r["name"] == strategy and r["status"] == "completed"
                  and (model_id is None or r["config"]["model_id"] == model_id)
                  and r["config"]["period"] == f"ml_{phase}"
                  and r["config"]["dataset"] == metadata and r["config"]["rules"]["execution_minutes"] == timeframe
                  and r["config"]["rules"]["max_entries_per_session"] == max_entries]
    controls = {}
    for tick in ticks:
        cost = dict(commission_per_side=.75, exchange_fee_per_side=0., slippage_ticks=tick,
                    contracts=1, initial_equity=100_000.)
        matches = [r for r in candidates if r["config"]["assumptions"] == cost]
        if len(matches) != 1:
            raise ValueError(f"Se requiere un único control {strategy} para {phase}, {timeframe}m y {tick} ticks")
        controls[tick] = matches[0]
    if len({r["config"]["model_id"] for r in controls.values()}) != 1:
        raise ValueError("Los controles emparejados deben usar un único modelo")
    return controls


def archived_predictions(output, model_dir, controls):
    references = [r["config"] for r in controls.values()]
    prediction_ids = {c["prediction_id"] for c in references}
    if len(prediction_ids) != 1:
        raise ValueError("Los controles requieren las mismas predicciones archivadas")
    prediction_dir = output / "predictions" / model_dir.name / prediction_ids.pop()
    verify_bundle(prediction_dir, "prediction", (*DATA_FILES, "prediction_config.json"))
    prediction_hash = file_hash(prediction_dir / "manifest.json")
    model_hash = file_hash(model_dir / "manifest.json")
    if any(c["prediction_manifest_sha256"] != prediction_hash or c["training_manifest_sha256"] != model_hash
           for c in references):
        raise ValueError("Los manifiestos difieren de los archivados por el control")
    return prediction_dir


def compare_breakout(prepared, start, end, assumptions, paired):
    signals, trades, equity = macd.replay(prepared, start, assumptions, colored=False, value_breakout=True,
                                         audit_value_profile_minutes=5)
    benchmark = shared.summarize(trades, equity, signals, start, end, len(prepared.windows))
    session_net = trades.net_usd.groupby(macd_value_audit.session_dates(trades)).sum()
    paired["value_breakout_5m1m"] = paired.date.map(session_net).fillna(0.)
    delta = paired.variant - paired.value_breakout_5m1m
    paired["delta_vs_value_breakout_usd"] = delta
    return {key: benchmark[key] for key in (
        "net_profit_usd", "max_drawdown_usd", "profit_factor", "trades", "win_rate", "expectancy_usd",
    )} | {"net_delta_usd": float(delta.sum()), "delta_uncertainty": uncertainty(paired.assign(delta_pnl_usd=delta))}


def backtest(catalog, output, dataset, prepared, metadata, phase, model_dir, prediction_dir,
             reports, timeframe, ticks, max_entries, context, *, controls=None, combined_feature=False, pnl_strategy=None,
             balanced_reference=False, execution_audit=False, feature_group=None):
    start, end = (pd.Timestamp(day).date() for day in PARTITIONS[phase])
    archived = pd.read_parquet(prediction_dir / "predictions.parquet")
    multiclass = pnl_strategy == ml.MULTICLASS_2R
    info = model_info(model_dir, timeframe) if multiclass or feature_group else None
    comparison_variant = info.get("comparison_variant") if multiclass else None
    study_group = multi.STUDY_GROUPS.get(comparison_variant)
    ablation = comparison_variant == multi.FEATURE_ABLATION
    context_features = comparison_variant == multi.CONTEXT_STRATEGY
    capped_stop = comparison_variant in multi.CAPPED_STRATEGIES
    extrema_study = comparison_variant == extrema.STRATEGY
    unlimited_entries = max_entries is None
    if unlimited_entries and (not multiclass or controls is None):
        raise ValueError("La variante sin límite requiere el control multicategoría archivado")
    if balanced_reference and not unlimited_entries:
        raise ValueError("La comparación balanceada requiere reentradas y controles archivados")
    operative_columns = ["session", "bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS, *ml.DECISION_FIELDS]
    if multiclass:
        operative_columns.append("confidence_rejected")
    operative = archived[operative_columns]
    quality = {"sessions": prepared.sessions, "eligible_sessions": len(prepared.windows),
               "excluded_sessions": dict(Counter(row["issue"] for row in prepared.sessions if row["issue"]))}
    combined = controls is not None and pnl_strategy is None
    full_session = pnl_strategy in ml.FULL_SESSION_STRATEGIES
    trailing_stop = pnl_strategy in ml.TRAILING_STOP_STRATEGIES
    strategy = ml.COMBINED_STRATEGY if combined else ml.STRATEGY
    feature_columns, feature_version = ml.FEATURE_COLUMNS, ml.FEATURE_VERSION
    if combined_feature:
        if not combined:
            raise ValueError("La cuarta feature se compara con el filtro combinado archivado")
        strategy = ml.COMBINED_FEATURE_STRATEGY
        feature_columns, feature_version = ml.COMBINED_FEATURE_COLUMNS, ml.COMBINED_FEATURE_VERSION
    if pnl_strategy:
        strategy = pnl_strategy
    if execution_audit:
        if not multiclass or balanced_reference or controls is None or max_entries != 1 or timeframe != 5:
            raise ValueError("La auditoría requiere el control original MULTICLASS-2R de una entrada")
        pd.testing.assert_frame_equal(prepared.indicator.reindex(archived.index)[META], archived[META],
                                      check_dtype=False, check_exact=True)
        strategy = ml.MULTICLASS_2R_EXECUTION_AUDIT
    if unlimited_entries:
        strategy = ml.MULTICLASS_2R_MULTI_ENTRY
    if balanced_reference:
        if comparison_variant not in multi.COMPARISON_FEATURES and not (capped_stop or extrema_study or ablation):
            raise ValueError("Se requiere un modelo archivado de la comparación balanceada")
        strategy = comparison_variant
    if comparison_variant in multi.COMPARISON_FEATURES:
        if not balanced_reference:
            raise ValueError("La variante requiere su control balanceado archivado")
        feature_version, feature_columns = multi.COMPARISON_FEATURES[comparison_variant]
    if capped_stop or extrema_study or ablation:
        if not balanced_reference:
            raise ValueError("El estudio requiere un control emparejado")
        feature_version, feature_columns = info["feature_version"], info["features"]
    if feature_group:
        if info.get("feature_group") != feature_group or combined or pnl_strategy:
            raise ValueError("El grupo de variables no coincide con el modelo del backtest")
        strategy = info["experiment"]
        feature_version, feature_columns = info["feature_version"], info["features"]
    if controls:
        reference_experiment = controls[ticks[0]]["experiment_id"]
    else:
        reference_experiment = experiment_id(catalog, macd.BASE)
    ml_experiment = experiment_id(catalog, strategy, reference_experiment)
    common_rules = {"execution_mode": "single_timeframe", "indicator_minutes": timeframe, "execution_minutes": timeframe,
                    "atr_wilder": 14, "atr_stop_multiple": 1.5, "risk_points": [2, 12], "reward_risk": 2,
                    "entry_start_ny": "10:00", "entry_end_inclusive_ny": "11:30", "session_close_ny": "12:00",
                    "tick_points": mes_orb.TICK, "usd_per_point": mes_orb.MULTIPLIER,
                    "fill_policy": "next execution bar open; stop first in an ambiguous bar; target fills at limit"}
    if full_session:
        common_rules.update(shared.FULL_SESSION_RULES)
    if execution_audit:
        common_rules.update(execution_mode="execution_audit", execution_minutes=1)
    common = {"mode": "historical_research", "period": f"ml_{phase}", "dataset": metadata,
              "start_ny": metadata["start_ny"], "end_ny_exclusive": metadata["end_ny_exclusive"],
              "context": context, "scope": ml.STRATEGY}
    for slippage in ticks:
        assumptions = mes_orb.Assumptions(.75, slippage)
        costs = {"slippage_ticks": slippage, "commission_per_side": .75, "exchange_fee_per_side": 0.,
                 "contracts": assumptions.contracts, "initial_equity": assumptions.initial_equity}
        if controls:
            control = controls[slippage]
        else:
            baseline_config = common | {"experiment": macd.BASE, "assumptions": costs,
                                        "rules": common_rules | {"max_entries_per_session": 1, "histogram_filter": False,
                                                                "opposite_macd_exit": True}}
            base_path = output / "runs" / macd.BASE / digest(baseline_config)
            fresh = not base_path.exists()
            if fresh:
                signals, trades, equity = macd.replay(prepared, start, assumptions, colored=False)
                metrics = finance(trades, equity, signals, start, end, len(prepared.windows))
                shared.publish(base_path, baseline_config, metrics, signals, trades, equity, prepared.indicator, quality, None)
            control = in_catalog(catalog, base_path, reference_experiment, dataset, phase, context["git_dirty"], fresh)
        config = common | {
            "experiment": strategy, "assumptions": costs, "control_run_id": control["id"],
            "rules": common_rules | {"max_entries_per_session": max_entries, "opposite_ml_exit": False,
                                     "feature_version": feature_version, "feature_columns": feature_columns},
            "model_id": model_dir.name, "prediction_id": prediction_dir.name,
            "training_manifest_sha256": file_hash(model_dir / "manifest.json"),
            "prediction_manifest_sha256": file_hash(prediction_dir / "manifest.json"),
            "classification_periods": sorted(reports),
        }
        if combined:
            config["rules"]["combined_indicator_weights"] = ml.COMBINED_WEIGHTS
            config["rules"]["combined_indicator_inclusive_zero"] = True
        if pnl_strategy:
            config["rules"]["label_rules"] = ml.PNL_LABEL_SCHEMAS[pnl_strategy]
        if capped_stop:
            config["rules"].update(label_rules=ml.CAPPED_2R_LABEL_RULES, initial_stop_cap_points=ml.STOP_CAP_POINTS,
                                   feature_set=info["feature_set"])
        if extrema_study:
            config["rules"].update(label_rules=extrema.LABEL_RULES, feature_set=info["feature_set"],
                                   feature_rules=info["feature_rules"])
        if feature_group:
            config["rules"].update(feature_group=feature_group, feature_rules=info["feature_rules"],
                                   label_rules=info["label_rules"])
        if trailing_stop:
            config["rules"]["trailing_stop"] = ml.TRAILING_STOP_RULES
        if execution_audit:
            config["rules"]["comparison_benchmark"] = macd.VALUE_BREAKOUT
        if multiclass:
            config["rules"]["confidence_threshold"] = info["confidence_selection"]["threshold"]
        if balanced_reference:
            config["model_comparison"] = {"class_weight": "balanced", "threshold_retuned": False,
                                          "reference_model_id": control["config"]["model_id"]}
        if context_features:
            config["rules"]["context_feature_rules"] = multi.CONTEXT_FEATURE_RULES
        if comparison_variant in multi.FEATURE_STUDY_REFERENCES:
            config["rules"]["feature_study"] = info["feature_rules"]["study"]
        if study_group:
            config["rules"].update(feature_group=study_group, feature_study=multi.FEATURE_STUDY,
                                   feature_rules=info["feature_rules"])
        if unlimited_entries:
            config["rules"]["max_concurrent_positions"] = 1
        storage = {
            multi.CAPPED_PROFILE_STRATEGY: "ML-PROFILE-STOP-CAP12",
            multi.CAPPED_PROFILE_SELECTED: "ML-PROFILE-STOP-CAP12-SELECTED",
            extrema.STRATEGY: "ML-EXTREMA",
        }.get(strategy, strategy)
        if feature_group:
            storage = f"ML-FEATURES-{feature_group}"
        if study_group:
            storage = f"ML-MC-STUDY-{study_group}"
        path = output / "runs" / storage / digest(config)
        fresh = not path.exists()
        if fresh:
            signals, trades, equity = ml.replay(prepared, operative, start, assumptions, max_entries=max_entries,
                                               combined=combined, full_session=full_session, trailing_stop=trailing_stop,
                                               execution_audit=execution_audit, capped_stop=capped_stop)
            metrics = finance(trades, equity, signals, start, end, len(prepared.windows))
            metrics["classification"] = reports
            metrics["entry_decisions"] = {name: int(count) for name, count in signals.status.value_counts().items()}
            metrics["directional_signals"] = int(signals.direction.ne(0).sum())
            arm = "combined_indicator" if combined else "ml_classifier"
            if combined_feature:
                arm = "combined_indicator_feature"
            if pnl_strategy:
                arm = "full_session" if full_session else "net_pnl_labels"
            if trailing_stop:
                arm = "trailing_stop"
                adjusted = trades.trailing_stop_moves
                metrics["exit_reasons"]["trailing_stop"] = int(trades.reason.eq("trailing_stop").sum())
                metrics["trailing_stop"] = {"trades_with_adjustments": int(adjusted.gt(0).sum()),
                                            "trades_with_multiple_adjustments": int(adjusted.gt(1).sum()),
                                            "total_adjustments": int(adjusted.sum())}
            if multiclass:
                arm = "multiclass_2r"
                metrics["confidence_selection"] = info["confidence_selection"]
            if unlimited_entries and not balanced_reference:
                arm = "multiclass_2r_multi_entry"
                metrics["additional_entries"] = shared.summarize_additional_entries(control, trades)
            if balanced_reference:
                arm = "multiclass_2r_multi_entry_context" if context_features else "multiclass_2r_multi_entry_balanced"
            if comparison_variant in multi.FEATURE_STUDY_REFERENCES:
                arm = comparison_variant.removeprefix(multi.BALANCED_STRATEGY + "-").lower().replace("-", "_")
            if study_group:
                arm = f"feature_study_{study_group.lower()}"
            if execution_audit:
                arm = "execution_1m_vs_5m"
            if capped_stop:
                arm = "stop_cap12" if comparison_variant == multi.CAPPED_PROFILE_STRATEGY else "stop_cap12_selected_features"
                if "feature_selection" in info:
                    metrics["feature_selection"] = info["feature_selection"]
            if extrema_study:
                arm = "extrema_net_pnl"
                metrics["feature_selection"] = info["feature_selection"]
                metrics["label_audit"] = reports[phase]["label_audit"]
            paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
                control, trades, prepared.sessions, equity, arm,
                allow_multiple_trades=max_entries != 1,
                allow_multiple_control_trades=balanced_reference or (bool(controls) and max_entries not in (None, 1)),
            )
            metrics["control_metrics"] = {key: control["metrics"][key] for key in (
                "net_profit_usd", "profit_factor", "max_drawdown_usd", "trades", "win_rate", "expectancy_usd",
            )}
            if execution_audit:
                original_trades = read_table(control, "trades.csv", macd_value_audit.TIMES)
                paired_trades, metrics["execution_changes"] = macd_value_audit.operation_pairs(original_trades, trades)
                metrics["value_breakout_benchmark"] = compare_breakout(prepared, start, end, assumptions, paired)
            # Historical targets are saved for diagnostics after replay has already completed.
            target_columns = ml.NET_PNL_TARGETS if pnl_strategy and not multiclass else ["target"]
            extra_scores = multi.SCORE_FIELDS if multiclass else []
            chart_features = list(dict.fromkeys([*feature_columns, *ml.FEATURE_COLUMNS]))
            charts = prepared.indicator[META].join(archived[[*chart_features, *ml.DECISION_FIELDS,
                                                            *extra_scores, *target_columns, "decision"]])
            if combined and not combined_feature:
                charts["combined_indicator"] = ml.combined_indicator(charts)
            required = ("indicator.csv", "quality_report.json", "paired_sessions.csv", "run_manifest.json")
            if execution_audit:
                required += ("execution_trades.csv",)

            def extra(folder):
                charts.to_csv(folder / "indicator.csv")
                dump(folder / "quality_report.json", quality)
                paired.to_csv(folder / "paired_sessions.csv", index=False)
                if execution_audit:
                    paired_trades.to_csv(folder / "execution_trades.csv", index=False)
                dump(folder / "run_manifest.json", {"run_id": folder_run_id,
                     "sha256": {file.name: file_hash(file) for file in sorted(folder.iterdir())}})

            folder_run_id = path.name
            run_mes_orb.publish_run(path, config, metrics, signals, trades, equity, extra=extra, extra_files=required)
        try:
            fvab_diagnostics.verified_sessions({"id": path.name, "artifact_dir": path})
        except (OSError, ValueError) as error:
            raise ValueError(f"No se pudo verificar el run {path.name}") from error
        in_catalog(catalog, path, ml_experiment, dataset, phase, context["git_dirty"], fresh)
        yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", "train", "predict", "backtest"), nargs="?", default="all")
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--timeframe", type=int, choices=(1, 5), default=5)
    parser.add_argument("--period", choices=EVALUATION)
    parser.add_argument("--model-id")
    parser.add_argument("--ticks", type=int, nargs="+", choices=(0, 1, 2), default=(2, 1, 0))
    parser.add_argument("--max-entries", type=int, default=1)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--combined-indicator", action="store_true",
                         help="Aplica el filtro de signo a las predicciones y controles archivados de LightGBM")
    variant.add_argument("--combined-feature", action="store_true",
                         help="Entrena con el indicador combinado como cuarta feature y mantiene su filtro de signo")
    variant.add_argument("--net-pnl-labels", dest="pnl_strategy", action="store_const", const=ml.NET_PNL_STRATEGY,
                         help="Entrena con etiquetas de P&L neto y opera con las tres variables originales")
    variant.add_argument("--net-pnl-full-session", dest="pnl_strategy", action="store_const", const=ml.NET_PNL_FULL_SESSION,
                         help="Etiqueta y opera hasta las 15:30 NY con liquidación a las 15:55 NY")
    variant.add_argument("--net-pnl-trailing-stop", dest="pnl_strategy", action="store_const", const=ml.NET_PNL_TRAILING_STOP,
                         help="Etiqueta y opera con un trailing stop de 1R después de +1R al cierre de 5 minutos")
    variant.add_argument("--multiclass-2r", dest="pnl_strategy", action="store_const", const=ml.MULTICLASS_2R,
                         help="Entrena un clasificador LONG, SHORT o FLAT con etiquetas de objetivo 2R")
    variant.add_argument("--multiclass-2r-multi-entry", action="store_true",
                         help="Reutiliza las predicciones archivadas de MULTICLASS-2R sin límite diario")
    variant.add_argument("--multiclass-2r-execution-audit", action="store_true",
                         help="Reutiliza las predicciones de 5 minutos y simula la ejecución con barras de 1 minuto")
    variant.add_argument("--feature-group", type=str.upper, choices=engine.GROUPS,
                         help="Selecciona un grupo versionado del FeatureEngine con las etiquetas originales")
    args = parser.parse_args()
    if args.max_entries < 1:
        parser.error("--max-entries requiere un entero positivo")
    if args.multiclass_2r_multi_entry and (args.stage != "backtest" or args.max_entries != 1):
        parser.error("--multiclass-2r-multi-entry requiere backtest y aplica su propio límite de una posición simultánea")
    if args.multiclass_2r_execution_audit and (args.stage != "backtest" or args.max_entries != 1 or args.timeframe != 5):
        parser.error("--multiclass-2r-execution-audit requiere backtest con señales de 5 minutos y una entrada por sesión")
    if args.combined_indicator and args.stage != "backtest":
        parser.error("--combined-indicator requiere backtest y predicciones archivadas")
    if args.pnl_strategy and args.timeframe != 5:
        parser.error("Las variantes de P&L neto requieren velas de 5 minutos")
    if args.stage in {"predict", "backtest"} and (not args.model_id or len(args.model_id) != 64
                                                  or any(ch not in "0123456789abcdef" for ch in args.model_id)):
        parser.error("Indica --model-id con el identificador completo del entrenamiento")
    catalog = Catalog(args.catalog)
    dataset = args.dataset
    if dataset is None:
        candidate = next((r for r in catalog.runs() if r["name"] == macd.BASE and r["dataset_dir"]), None)
        if not candidate:
            parser.error("Indica --dataset o MES_PARQUET_DIR")
        dataset = candidate["dataset_dir"]
    dataset, output, quality, snapshot = inspect_snapshot(dataset, args.output)
    context = code_context()
    if args.multiclass_2r_execution_audit:
        for source in (macd_value_audit.__file__, uncertainty.__code__.co_filename):
            context["code_sha256"][Path(source).name] = file_hash(source)
    if args.stage in {"all", "train"}:
        training_context = feature_context(context) if args.feature_group else context
        prepared, metadata = prepare_phase("training", args.timeframe, dataset, quality, snapshot,
                                           feature_group=args.feature_group)
        model_dir = train(prepared, metadata, output, args.timeframe, training_context,
                          combined_feature=args.combined_feature, pnl_strategy=args.pnl_strategy,
                          feature_group=args.feature_group)
        print(f"Modelo: {model_dir.name}", flush=True)
        del prepared
        if args.stage == "train":
            return
    else:
        model_dir = output / "models" / args.model_id
    info = model_info(model_dir, args.timeframe)
    if (info.get("comparison_variant") in multi.COMPARISON_FEATURES
            or info.get("comparison_variant") in multi.CAPPED_STRATEGIES
            or info.get("comparison_variant") == extrema.STRATEGY):
        parser.error("Usa el ejecutor de la variante para conservar el control emparejado y el umbral fijo")
    combined_feature = info["features"] == ml.COMBINED_FEATURE_COLUMNS
    group = info.get("feature_group")
    pnl_strategy = info["experiment"] if info["experiment"] in ml.PNL_LABEL_SCHEMAS else None
    frozen_multiclass = args.multiclass_2r_multi_entry or args.multiclass_2r_execution_audit
    if ((args.combined_feature and not combined_feature)
            or (args.feature_group and args.feature_group != group)
            or (group and (args.combined_indicator or args.pnl_strategy or frozen_multiclass))
            or (args.pnl_strategy and args.pnl_strategy != pnl_strategy)
            or (frozen_multiclass and pnl_strategy != ml.MULTICLASS_2R)
            or (args.combined_indicator and (combined_feature or pnl_strategy))):
        parser.error("El esquema del modelo archivado no coincide con la variante solicitada")
    if group:
        context = feature_context(context)
    models = load_model(model_dir, info["experiment"]) if args.stage != "backtest" else None
    reports = {"training": load_json(model_dir / "classification.json")}
    inputs = []
    for phase in (args.period,) if args.period else EVALUATION:
        prepared, metadata = prepare_phase(phase, args.timeframe, dataset, quality, snapshot,
                                           execution_audit=args.multiclass_2r_execution_audit, feature_group=group)
        controls = None
        if args.combined_indicator or frozen_multiclass:
            reference = ml.MULTICLASS_2R if frozen_multiclass else ml.STRATEGY
            controls = matched_ml_runs(catalog, phase, metadata, args.timeframe, args.ticks, args.max_entries,
                                       strategy=reference, model_id=model_dir.name)
            path = archived_predictions(output, model_dir, controls)
        else:
            path = prediction_bundle(prepared, metadata, output, phase, info, models, context, create=args.stage != "backtest")
            if (combined_feature or pnl_strategy) and args.stage in {"all", "backtest"}:
                reference = ml.COMBINED_STRATEGY if combined_feature else PNL_CONTROLS[pnl_strategy]
                controls = matched_ml_runs(catalog, phase, metadata, args.timeframe, args.ticks, args.max_entries,
                                           strategy=reference)
        reports[phase] = load_json(path / "classification.json")
        print(f"Predicciones {phase}: {path}", flush=True)
        if args.stage in {"all", "backtest"}:
            inputs.append((phase, prepared, metadata, path, controls))
    for phase, prepared, metadata, path, controls in inputs:
        max_entries = None if args.multiclass_2r_multi_entry else args.max_entries
        for result in backtest(catalog, output, dataset, prepared, metadata, phase, model_dir, path, reports,
                               args.timeframe, args.ticks, max_entries, context, controls=controls,
                               combined_feature=combined_feature, pnl_strategy=pnl_strategy,
                               execution_audit=args.multiclass_2r_execution_audit, feature_group=group):
            print(f"Backtest {phase}: {result}", flush=True)


if __name__ == "__main__":
    main()
