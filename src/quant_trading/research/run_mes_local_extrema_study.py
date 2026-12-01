"""Run an exhaustive feature-block study on the filtered 2025 MES labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from quant_trading.research import (
    mes_local_extrema as labels, mes_local_extrema_features as features, mes_ml_extrema as previous,
    mes_ml_multiclass as multi, mes_ml_profile as profile, run_mes_ml_classifier as artifacts,
)
from quant_trading.research.catalog import Catalog, file_hash

THRESHOLD = .55
REFERENCE = "referencia historica (11 variables)"
FILES = ("config.json", "result.json", "ranking.csv", "features.parquet", "validation.parquet", multi.MODEL_FILE)
KIND = "local_extrema_filtered_feature_study"
ORDER = ["macro_f1", "directional_precision", "balanced_accuracy", "feature_count", "subset"]
RESAMPLE_SEED = 42


def study_path(catalog, experiment_id, *, resample=False):
    base = labels.bundle_path(catalog, experiment_id)
    suffix = "filtered-oversampled-v1" if resample else "filtered-study-v1"
    return base.with_name(f"{base.name}-{suffix}")


def oversample_training(matrix, target):
    """Keep all labeled training rows and repeat minority rows up to the majority count."""
    if not matrix.index.equals(target.index):
        raise ValueError("Las variables y las etiquetas de entrenamiento no están alineadas")
    by_class = [np.flatnonzero(target.eq(side).to_numpy(dtype=bool, na_value=False)) for side in multi.CLASSES]
    if any(len(positions) == 0 for positions in by_class):
        raise ValueError("Se requieren las tres clases para balancear el entrenamiento")
    majority = max(map(len, by_class))
    rng = np.random.default_rng(RESAMPLE_SEED)
    extras = [rng.choice(positions, size=majority - len(positions), replace=True) for positions in by_class]
    sampled = np.sort(np.concatenate([*by_class, *extras]))
    return matrix.iloc[sampled].reset_index(drop=True), target.iloc[sampled].reset_index(drop=True)


def partitions(bars):
    training, validation = labels.REVIEW_PARTITIONS
    in_partition = {}
    for part in (training, validation):
        start, end = labels.PARTITIONS[part]
        in_partition[part] = bars.partition.eq(part) & bars.session.between(start, end, inclusive="left")
    if not (in_partition[training] | in_partition[validation]).all() or not all(mask.any() for mask in in_partition.values()):
        raise ValueError("El estudio solo admite las particiones de entrenamiento y validación ya archivadas")
    return in_partition


def metrics(target, scores):
    report = multi.classification(target, scores)
    classes = report["classification_report"]
    short, flat, long = (classes[name] for name in multi.CLASS_NAMES)
    confusion = report["confusion_matrix"]
    short_signals, _, long_signals = map(sum, zip(*confusion, strict=True))
    support = sum(map(sum, confusion))
    return {
        "accuracy": classes["accuracy"], "macro_f1": classes["macro avg"]["f1-score"],
        "balanced_accuracy": classes["macro avg"]["recall"],
        "directional_precision": (long["precision"] + short["precision"]) / 2,
        "coverage": (long_signals + short_signals) / support,
        "long_precision": long["precision"], "short_precision": short["precision"],
        "long_recall": long["recall"], "short_recall": short["recall"],
        "long_f1": long["f1-score"], "short_f1": short["f1-score"], "flat_f1": flat["f1-score"],
        "long_signals": long_signals, "short_signals": short_signals,
    }, confusion


def run_study(train, validation, train_target, validation_target, *, class_weight="balanced"):
    cases = list(features.feature_subsets())
    reference = tuple(previous.FEATURE_SETS["normalized_profile_price_action"])
    cases.append((REFERENCE, reference))
    rows = []
    for number, (name, columns) in enumerate(cases, start=1):
        model = multi.fit_feature_subset(train, train_target, list(columns), class_weight=class_weight)
        scores = multi.score_feature_subset(model.booster_, validation, THRESHOLD, columns)
        result, _ = metrics(validation_target, scores)
        rows.append({"subset": name, "feature_count": len(columns), "features": ", ".join(columns), **result})
        if number % 64 == 0 or number == len(cases):
            print(f"Clasificadores evaluados: {number}/{len(cases)}", flush=True)
    ranking = pd.DataFrame(rows).sort_values(ORDER, ascending=[False, False, False, True, True]).reset_index(drop=True)
    ranking.insert(0, "rank", ranking.index + 1)
    return ranking


def _sample_summary(bars, target):
    return {"sessions": int(bars.session.nunique()), "bars": len(bars), "eligible": int(target.notna().sum()),
            "unlabeled": int(target.isna().sum()),
            "class_counts": {name: int(target.eq(side).sum()) for side, name in zip(multi.CLASSES, multi.CLASS_NAMES, strict=True)}}


def publish(catalog, experiment_id, *, resample=False):
    from lightgbm import Booster

    source = labels.travel_path(catalog, experiment_id, propagate=True)
    bars, _ = labels.read_travel(catalog, experiment_id, propagate=True)
    split = partitions(bars)
    folder = study_path(catalog, experiment_id, resample=resample)
    class_weight = None if resample else "balanced"
    config = {
        "experiment": labels.STRATEGY, "target": "filtered_target", "label_rules": labels.TRAVEL_RULES,
        "propagation": labels.PROPAGATION_RULES, "source_manifest_sha256": file_hash(source / "manifest.json"),
        "blocks": features.BLOCKS, "waves": {"first": features.FIRST_WAVE, "second": features.SECOND_WAVE},
        "partitions": {name: labels.PARTITIONS[name] for name in split}, "threshold": THRESHOLD,
        "model": multi.MODEL_OPTIONS | {"class_weight": class_weight}, "ranking": ORDER,
        "context": artifacts.code_context() | {"study_sources": {
            Path(path).name: file_hash(path) for path in (__file__, features.__file__, profile.__file__, labels.__file__)
        }},
    }
    if resample:
        weighted_path = study_path(catalog, experiment_id)
        weighted_manifest = artifacts.verify_bundle(weighted_path, KIND, FILES)
        weighted_config = artifacts.load_json(weighted_path / "config.json")
        expected = ("source_manifest_sha256", "partitions", "threshold", "blocks", "waves", "ranking")
        if (any(artifacts.digest(config[key]) != artifacts.digest(weighted_config[key]) for key in expected)
                or weighted_config["model"] != multi.MODEL_OPTIONS | {"class_weight": "balanced"}):
            raise ValueError("El estudio con pesos no usa los mismos datos y parámetros")
        config["resampling"] = {"method": "random oversampling on training only", "seed": RESAMPLE_SEED,
                                "target_count": "size of the majority class",
                                "weighted_manifest_sha256": file_hash(weighted_path / "manifest.json"),
                                "weighted_study_id": weighted_manifest["id"]}

    def write(path):
        matrix = features.build_features(bars)
        training, validation = split.values()
        train, evaluation = matrix.loc[training], matrix.loc[validation]
        train_target = bars.loc[training, "filtered_target"]
        validation_target = bars.loc[validation, "filtered_target"]
        matrix_archive = matrix.join(bars[["session", "partition", "bar_open_utc"]])
        if resample:
            pd.testing.assert_frame_equal(matrix_archive, pd.read_parquet(weighted_path / "features.parquet"))
            pd.testing.assert_series_equal(validation_target, pd.read_parquet(weighted_path / "validation.parquet").filtered_target)
            fit_matrix, fit_target = oversample_training(train, train_target)
            print(f"Entrenamiento balanceado: {fit_target.value_counts().sort_index().to_dict()}", flush=True)
        else:
            fit_matrix, fit_target = train, train_target
        ranking = run_study(fit_matrix, evaluation, fit_target, validation_target, class_weight=class_weight)
        winner = ranking.iloc[0].to_dict()
        columns = winner["features"].split(", ")
        model = multi.fit_feature_subset(fit_matrix, fit_target, columns, class_weight=class_weight)
        scores = multi.score_feature_subset(model.booster_, evaluation, THRESHOLD, columns)
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        restored = Booster(model_file=str(path / multi.MODEL_FILE))
        pd.testing.assert_frame_equal(scores, multi.score_feature_subset(restored, evaluation, THRESHOLD, columns))
        _, confusion = metrics(validation_target, scores)
        flat_scores = pd.DataFrame({"pred_long": 0, "pred_short": 0, "confidence_rejected": False},
                                   index=validation_target.index)
        flat_metrics, _ = metrics(validation_target, flat_scores)
        report = {
            "winner": winner, "confusion_matrix": confusion, "flat_baseline": flat_metrics,
            "reference": ranking.loc[ranking.subset.eq(REFERENCE)].iloc[0].to_dict(),
            "best_by_metric": {metric: ranking.loc[ranking[metric].idxmax()].to_dict() for metric in (
                "accuracy", "balanced_accuracy", "directional_precision", "long_precision", "short_precision",
            )},
            "samples": {"training": _sample_summary(bars.loc[training], train_target),
                        "validation": _sample_summary(bars.loc[validation], validation_target)},
            "block_combinations": len(ranking) - 1,
        }
        if resample:
            weighted_report, weighted_ranking = read_study(catalog, experiment_id)
            paired = ranking.merge(weighted_ranking, on=["subset", "features"], validate="one_to_one",
                                   suffixes=("_resampled", "_weighted"))
            if len(paired) != len(ranking) or len(paired) != len(weighted_ranking):
                raise ValueError("Los conjuntos de variables difieren entre los dos métodos de balanceo")
            weighted_winner = weighted_report["winner"]
            report["resampling"] = config["resampling"] | {
                "training_rows": len(fit_target),
                "class_counts": {name: int(fit_target.eq(side).sum())
                                 for side, name in zip(multi.CLASSES, multi.CLASS_NAMES, strict=True)},
            }
            report["weighted_comparison"] = {
                "winner": weighted_winner,
                "weighted_winner_with_oversampling": ranking.loc[ranking.subset.eq(weighted_winner["subset"])].iloc[0].to_dict(),
                "oversampled_winner_with_weights": weighted_ranking.loc[weighted_ranking.subset.eq(winner["subset"])].iloc[0].to_dict(),
                "subsets_with_higher_macro_f1": int(paired.macro_f1_resampled.gt(paired.macro_f1_weighted).sum()),
            }
        matrix_archive.to_parquet(path / "features.parquet")
        scores.join(validation_target).join(bars[["session", "bar_open_utc"]]).to_parquet(path / "validation.parquet")
        ranking.to_csv(path / "ranking.csv", index=False)
        artifacts.dump(path / "config.json", config)
        artifacts.dump(path / "result.json", report)

    artifacts.publish_bundle(folder, KIND, FILES, write)
    if artifacts.digest(artifacts.load_json(folder / "config.json")) != artifacts.digest(config):
        raise ValueError("Ya existe un estudio con otra configuración o versión")
    return folder


def read_study(catalog, experiment_id, *, resample=False):
    folder = study_path(catalog, experiment_id, resample=resample)
    artifacts.verify_bundle(folder, KIND, FILES)
    return artifacts.load_json(folder / "result.json"), pd.read_csv(folder / "ranking.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oversample", action="store_true", help="Iguala las clases mediante sobremuestreo en entrenamiento")
    args = parser.parse_args()
    catalog = Catalog()
    experiment = next((item for item in catalog.experiments(include_archived=False)
                       if item["name"] == labels.STRATEGY), None)
    if experiment is None:
        raise ValueError("Publica primero las etiquetas filtradas")
    folder = publish(catalog, experiment["id"], resample=args.oversample)
    report, ranking = read_study(catalog, experiment["id"], resample=args.oversample)
    print(ranking[["rank", "subset", "feature_count", "macro_f1", "accuracy",
                   "directional_precision", "coverage"]].head(10).to_string(index=False))
    print(f"Informe: {folder / 'result.json'}")
    print(f"Ranking: {folder / 'ranking.csv'}")
    print(f"Mejor conjunto: {report['winner']['features']}")


if __name__ == "__main__":
    main()
