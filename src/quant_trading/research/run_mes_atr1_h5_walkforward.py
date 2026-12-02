"""Frozen ATR1-H5 chronological partitions, without historical controls or 2026 access."""

import argparse
from datetime import UTC, datetime
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from quant_trading.research import mes_ml_multiclass as multi
from quant_trading.research import run_mes_ml_classifier as runner, run_mes_ml_volume_delta as strategy
from quant_trading.research.catalog import Catalog, file_hash

FOLDS = {
    "fixed_2019_2022": ("2019-05-06", "2023-01-01"),
    "expanding_to_2023": ("2019-05-06", "2024-01-01"),
    "rolling_2020_2023": ("2020-01-01", "2024-01-01"),
    "expanding_to_2024": ("2019-05-06", "2025-01-01"),
    "rolling_2021_2024": ("2021-01-01", "2025-01-01"),
}
EVALUATIONS = {2023: ("fixed_2019_2022",),
               2024: ("fixed_2019_2022", "expanding_to_2023", "rolling_2020_2023"),
               2025: ("fixed_2019_2022", "expanding_to_2024", "rolling_2021_2024")}
SAMPLE_FILES = ("features.parquet", "labels.parquet", "label_events.parquet", "sample.json")


def year_bounds(year):
    if not 2019 <= year <= 2025:
        raise ValueError("El protocolo solo permite 2019–2025; 2026 no está autorizado")
    return max(f"{year}-01-01", "2019-05-06"), f"{year+1}-01-01"


def annual_sample(year, dataset, output, quality, snapshot, context, rules):
    start, end = year_bounds(year)
    config = {"year": year, "start": start, "end_exclusive": end, "snapshot": snapshot,
              "rules": rules, "context": context, "features": strategy.FEATURES}
    directory = output / "atr1_h5_walkforward" / "samples" / runner.digest(config)

    def write(path):
        print(f"Etiquetando {year}: {start} → {end} (fin exclusivo).", flush=True)
        market, metadata = runner.prepare_interval(start, end, 5, dataset, quality, snapshot, feature_group="VOLUME")
        matrix, target, events = strategy.phase_data(market, metadata, rules)
        if (not matrix.index.is_unique or matrix.index.max() >= pd.Timestamp("2026-01-01", tz="UTC")
                or not matrix.session.between(start, end, inclusive="left").all()):
            raise ValueError("La muestra anual contiene observaciones fuera de su intervalo")
        assert not np.isinf(matrix[strategy.FEATURES].to_numpy(dtype=float, na_value=np.nan)).any()
        fills = events.loc[events.status.eq("filled")]
        if not (pd.to_datetime(fills.exit_utc, utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
                .eq(fills.session)).all():
            raise ValueError("Una etiqueta sale fuera de su sesión")
        matrix.to_parquet(path / "features.parquet")
        target.to_frame().to_parquet(path / "labels.parquet")
        events.to_parquet(path / "label_events.parquet", index=False)
        runner.dump(path / "sample.json", config | {"dataset": metadata, "sessions": market.sessions,
            "eligible_sessions": len(market.windows),
            "target_counts": {str(key): int(value) for key, value in target.value_counts(dropna=False).items()},
            "feature_missing": matrix[strategy.FEATURES].isna().sum().astype(int).to_dict()})

    runner.publish_bundle(directory, "atr1-h5-year", SAMPLE_FILES, write)
    print(f"Muestra {year} verificada: {directory.name}", flush=True)
    return directory


def read_sample(directory):
    runner.verify_bundle(directory, "atr1-h5-year", SAMPLE_FILES)
    matrix = pd.read_parquet(directory / "features.parquet")
    target = pd.read_parquet(directory / "labels.parquet").target
    events = pd.read_parquet(directory / "label_events.parquet")
    if not matrix.index.equals(target.index) or not matrix.index.is_unique:
        raise ValueError("Matriz y etiquetas no corresponden a las mismas velas")
    return matrix, target, events


def training_sample(samples, start, end):
    years = [year for year in sorted(samples) if start[:4] <= str(year) < end[:4]]
    parts = [read_sample(samples[year]) for year in years]
    matrix = pd.concat([part[0] for part in parts]).sort_index()
    target = pd.concat([part[1] for part in parts]).reindex(matrix.index)
    events = pd.concat([part[2] for part in parts], ignore_index=True)
    if (not matrix.index.is_unique or not matrix.session.between(start, end, inclusive="left").all()
            or pd.to_datetime(events.exit_utc.dropna(), utc=True).max() >= pd.Timestamp(end, tz="America/New_York")):
        raise ValueError("Las etiquetas de entrenamiento cruzan las fronteras de la partición")
    return matrix, target, events


def train(fold, samples, output, context, rules, snapshot):
    start, end = FOLDS[fold]
    sources = {str(year): {"id": path.name, "sha256": file_hash(path / "manifest.json")}
               for year, path in samples.items() if start[:4] <= str(year) < end[:4]}
    config = {"experiment": strategy.ATR1_H5_NAME, "fold": fold, "timeframe": 5,
        "training": snapshot | {"start_ny": start, "end_ny_exclusive": end, "sources": sources},
        "features": strategy.FEATURES, "class_order": multi.CLASSES, "rules": rules,
        "class_weight": "balanced", "model_options": multi.MODEL_OPTIONS, "context": context,
        "protocol": "chronological_training_windows_v1", "threshold_retuned": False}
    directory = output / "models" / runner.digest(config)

    def write(path):
        sample = training_sample(samples, start, end)
        matrix, target, _ = sample
        model = multi.fit_feature_subset(matrix, target, strategy.FEATURES, class_weight="balanced")
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        scores = multi.score_feature_subset(model.booster_, matrix, strategy.THRESHOLD, strategy.FEATURES)
        restored = multi.score_feature_subset(runner.load_model(path, runner.ml.MULTICLASS_2R),
                                               matrix, strategy.THRESHOLD, strategy.FEATURES)
        pd.testing.assert_frame_equal(scores, restored, check_exact=True)
        strategy.persist_phase(path, "training", directory.name, sample, scores)
        runner.dump(path / "training.json", config | {"model_id": directory.name, "roundtrip_verified": True,
            "trained_utc": datetime.now(UTC).isoformat(), "model_parameters": model.get_params()})

    runner.publish_bundle(directory, "training", (*runner.DATA_FILES, multi.MODEL_FILE, "training.json"), write)
    print(f"Modelo {fold}: {directory.name}", flush=True)
    return directory


def predict(model, sample_dir, output, context):
    info = runner.load_json(model / "training.json")
    metadata = runner.load_json(sample_dir / "sample.json")["dataset"]
    if info["training"]["end_ny_exclusive"] > metadata["start_ny"]:
        raise ValueError("La validación debe ser posterior al entrenamiento, sin solapamiento")
    config = {"phase": "validation", "dataset": metadata, "model_id": model.name, "context": context,
              "training_manifest_sha256": file_hash(model / "manifest.json"),
              "sample_manifest_sha256": file_hash(sample_dir / "manifest.json")}
    directory = output / "predictions" / model.name / runner.digest(config)

    def write(path):
        sample = read_sample(sample_dir)
        scores = multi.score_feature_subset(runner.load_model(model, runner.ml.MULTICLASS_2R),
                                              sample[0], strategy.THRESHOLD, strategy.FEATURES)
        strategy.persist_phase(path, "validation", model.name, sample, scores)
        runner.dump(path / "prediction_config.json", config)

    runner.publish_bundle(directory, "prediction", (*runner.DATA_FILES, "prediction_config.json"), write)
    return directory


def distribution_audit(model, sample_dir):
    training = pd.read_parquet(model / "features.parquet")
    validation, target, _ = read_sample(sample_dir)
    report = {}
    for column in strategy.FEATURES:
        left, right = training[column].dropna(), validation[column].dropna()
        report[column] = {"train_missing_rate": float(training[column].isna().mean()),
            "validation_missing_rate": float(validation[column].isna().mean()),
            "train_median": float(left.median()), "validation_median": float(right.median()),
            "ks_distance": float(ks_2samp(left, right).statistic) if len(left) and len(right) else None}
    return {"features": report, "labels": {str(side): int(count) for side, count in target.value_counts().items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, default=runner.ROOT)
    parser.add_argument("--catalog", type=Path)
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, args.output)
    context = runner.feature_context(runner.code_context())
    for source in (__file__, strategy.__file__, strategy.extrema.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    _, rules = strategy.strategy_rules(strategy.BASE_RISK, atr1_h5=True)
    samples = {year: annual_sample(year, dataset, output, quality, snapshot, context, rules) for year in range(2019, 2026)}
    models = {fold: train(fold, samples, output, context, rules, snapshot) for fold in FOLDS}
    catalog = Catalog(args.catalog)
    experiment = next((row["id"] for row in catalog.experiments() if row["name"] == strategy.ATR1_H5_NAME), None)
    if experiment is None:
        experiment = catalog.create(strategy.ATR1_H5_NAME, "ATR1-H5 · ventanas cronológicas de entrenamiento",
            "Futuros CME", "Medir sensibilidad a la ventana de entrenamiento con reglas, etiquetas y umbral congelados.",
            instrument="MES", tags=("MES", "LightGBM", "walk-forward"))
    rows, audits = [], {}
    for year, folds in EVALUATIONS.items():
        metadata = runner.load_json(samples[year] / "sample.json")["dataset"]
        market, current_metadata = runner.prepare_interval(*year_bounds(year), 5, dataset, quality, snapshot, feature_group="VOLUME")
        if current_metadata != metadata:
            raise ValueError("Los datos de replay difieren de los usados para etiquetar")
        controls = []
        for fold in folds:
            model = models[fold]
            prediction = predict(model, samples[year], output, context)
            audits[f"{fold}/{year}"] = distribution_audit(model, samples[year])
            protocol = {"id": "atr1_h5_walkforward_v1", "fold": fold, "training": list(FOLDS[fold]),
                        "validation": list(year_bounds(year)), "threshold_retuned": False, "holdout_2026_read": False}
            paths = []
            for row, _ in strategy.run_phase(catalog, output, experiment, dataset, market, metadata, "validation",
                model, prediction, context, controls, name=strategy.ATR1_H5_NAME, rules=rules,
                require_controls=False, validation_protocol=protocol):
                rows.append(row | {"fold": fold, "validation_year": year, "model_id": model.name,
                                  "prediction_id": prediction.name, "train_start": FOLDS[fold][0], "train_end_exclusive": FOLDS[fold][1]})
                paths.append(row["run_id"])
            if fold == "fixed_2019_2022":
                controls = [run for run in catalog.runs(experiment) if run["id"] in paths]
    config = {"protocol": "atr1_h5_walkforward_v1", "folds": FOLDS, "evaluations": EVALUATIONS,
              "models": {fold: model.name for fold, model in models.items()}, "runs": [row["run_id"] for row in rows],
              "context": context, "snapshot": snapshot, "rules": rules, "holdout_2026_read": False}
    report = output / "atr1_h5_walkforward" / "reports" / runner.digest(config)

    def write(path):
        pd.DataFrame(rows).to_csv(path / "results.csv", index=False)
        runner.dump(path / "distribution_audit.json", audits)
        runner.dump(path / "config.json", config)

    runner.publish_bundle(report, "atr1-h5-walkforward-report", ("results.csv", "distribution_audit.json", "config.json"), write)
    print(f"Informe verificado: {report}", flush=True)


if __name__ == "__main__":
    main()
