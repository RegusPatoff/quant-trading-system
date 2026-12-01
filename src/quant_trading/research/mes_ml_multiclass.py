"""Single MES classifier with execution-based 2R labels and temporal confidence selection."""

import numpy as np
import pandas as pd

from quant_trading.research import mes_ml_extrema as extrema, mes_ml_feature_engine as engine, mes_ml_profile as profile
from quant_trading.research.mes_ml_classifier import FEATURE_COLUMNS, FEATURE_VERSION, features, rsi_wilder

MODEL_FILE = "model_multiclass.txt"
CLASSES = [-1, 0, 1]
CLASS_NAMES = ["SHORT", "FLAT", "LONG"]
MODEL_OPTIONS = {"objective": "multiclass", "random_state": 42, "verbosity": -1, "n_jobs": 1}
BALANCED_STRATEGY = "MES-ML-CLASSIFIER-001-MULTICLASS-2R-MULTI-ENTRY-BALANCED"
CONTEXT_STRATEGY = f"{BALANCED_STRATEGY}-CONTEXT"
CONTEXT_FEATURE_COLUMNS = [*FEATURE_COLUMNS, "macd_atr", "rsi14"]
CONTEXT_FEATURE_VERSION = "2.0.0"
CONTEXT_FEATURE_RULES = {"macd_atr": "(EMA12(close) - EMA26(close)) / ATR14 Wilder; ATR > 0",
                         "rsi14": "RSI14 Wilder level; original segment reset and seed"}
CONTEXT_ONLY_STRATEGY = f"{BALANCED_STRATEGY}-MACD-ATR-RSI14"
PROFILE_LEVELS_STRATEGY = f"{CONTEXT_ONLY_STRATEGY}-PROFILE-LEVELS"
PROFILE_PRICE_STRATEGY = f"{CONTEXT_ONLY_STRATEGY}-PROFILE-PRICE"
PROFILE_DISTANCE_STRATEGY = f"{CONTEXT_ONLY_STRATEGY}-PROFILE-DISTANCES"
PRICE_ACTION_STRATEGY = f"{CONTEXT_ONLY_STRATEGY}-PRICE-ACTION"
# Each stage appends its features to the preceding model's input schema.
PROFILE_STAGES = {
    PROFILE_LEVELS_STRATEGY: (CONTEXT_ONLY_STRATEGY, "3.1.0", profile.LEVELS),
    PROFILE_PRICE_STRATEGY: (PROFILE_LEVELS_STRATEGY, "3.2.0", profile.PRICE),
    PROFILE_DISTANCE_STRATEGY: (PROFILE_PRICE_STRATEGY, "3.3.0", profile.DISTANCES),
}
FEATURE_ADDITIONS = PROFILE_STAGES | {
    PRICE_ACTION_STRATEGY: (CONTEXT_ONLY_STRATEGY, "3.4.0", profile.PRICE_ACTION),
}
FEATURE_STUDY = "MES-ML-FEATURE-STUDY-001"
ALL_FEATURE_STUDY = f"{FEATURE_STUDY}-ALL"
VOLUME_VALUE = f"{FEATURE_STUDY}-VOLUME-VALUE"
FEATURE_ABLATION = f"{FEATURE_STUDY}-ABLATION"
STUDY_GROUPS = {f"{FEATURE_STUDY}-{group}": group for group in engine.GROUPS}
FEATURE_STUDY_REFERENCES = {CONTEXT_ONLY_STRATEGY: CONTEXT_STRATEGY} | {
    name: reference for name, (reference, _, _) in FEATURE_ADDITIONS.items()
}
COMPARISON_FEATURES = {
    BALANCED_STRATEGY: (FEATURE_VERSION, FEATURE_COLUMNS),
    CONTEXT_STRATEGY: (CONTEXT_FEATURE_VERSION, CONTEXT_FEATURE_COLUMNS),
    CONTEXT_ONLY_STRATEGY: ("3.0.0", ["macd_atr", "rsi14"]),
}
for strategy, (reference, version, added_columns) in FEATURE_ADDITIONS.items():
    COMPARISON_FEATURES[strategy] = version, [*COMPARISON_FEATURES[reference][1], *added_columns]
for strategy, group in STUDY_GROUPS.items():
    columns = engine.columns(group)
    ordered = columns if group in ("BASE", "ALL") else [*FEATURE_COLUMNS, *columns]
    COMPARISON_FEATURES[strategy] = (f"{engine.VERSION}-multiclass-{group.lower()}", ordered)
STUDY_GROUPS[VOLUME_VALUE] = "VOLUME-VALUE"
COMPARISON_FEATURES[VOLUME_VALUE] = (
    f"{engine.VERSION}-multiclass-volume-value",
    [*engine.columns("BASE"), *engine.columns("VOLUME"), *engine.columns("VALUE")],
)
STUDY_GROUPS[FEATURE_ABLATION] = "ABLATION"
FEATURE_SCHEMAS = dict(COMPARISON_FEATURES.values())
CAPPED_PROFILE_STRATEGY = f"{PROFILE_DISTANCE_STRATEGY}-STOP-CAP12"
CAPPED_PROFILE_SELECTED = f"{CAPPED_PROFILE_STRATEGY}-FEATURE-SELECTION"
CAPPED_STRATEGIES = {CAPPED_PROFILE_STRATEGY, CAPPED_PROFILE_SELECTED}
CAP_FEATURE_SETS = {
    "all": COMPARISON_FEATURES[PROFILE_DISTANCE_STRATEGY],
    "context": COMPARISON_FEATURES[CONTEXT_ONLY_STRATEGY],
    "context_levels": COMPARISON_FEATURES[PROFILE_LEVELS_STRATEGY],
    "context_distances": ("4.0.0", ["macd_atr", "rsi14", *profile.DISTANCES]),
    "distances": ("4.1.0", profile.DISTANCES),
    "context_distances_close": ("4.2.0", ["macd_atr", "rsi14", *profile.PRICE, *profile.DISTANCES]),
}
FEATURE_SCHEMAS.update(dict(CAP_FEATURE_SETS.values()))
FEATURE_SCHEMAS.update(dict(extrema.FEATURE_SCHEMAS.values()))
CONFIDENCE_RULES = {
    "candidate_thresholds": [.40, .45, .50, .55, .60],
    "validation_years": ["2021", "2022"],
    "selection": "maximize pooled net USD of first qualifying fill per session at label costs; higher threshold on tie",
    "comparison": "winning directional score >= threshold",
}
SCORE_FIELDS = ["score_flat", "predicted_class", "confidence", "confidence_rejected"]


def ablation_schema(columns):
    ordered = [column for column in engine.GROUPS["ALL"] if column in columns]
    if not ordered or ordered != list(columns):
        raise ValueError("La ablación requiere un subconjunto no vacío en el orden de ALL")
    return f"{engine.VERSION}-multiclass-ablation", ordered


def targets_at_2r(index, events):
    fills = events.loc[events.status.eq("filled")]
    net = fills.pivot(index="available_utc", columns="direction", values="net_usd").reindex(
        index=index, columns=[1, -1],
    )
    reached = fills.assign(reached=fills.reason.eq("target_touch") & fills.net_usd.gt(0)).pivot(
        index="available_utc", columns="direction", values="reached",
    ).reindex(index=index, columns=[1, -1]).eq(True)
    target = pd.Series(0, index=index, dtype="Int8", name="target")
    target.loc[reached[1] & (~reached[-1] | net[1].gt(net[-1]))] = 1
    target.loc[reached[-1] & (~reached[1] | net[-1].gt(net[1]))] = -1
    return target.where(net.notna().all(axis=1))


def context_features(indicator):
    """Compute additional causal levels with the strategy's original warmup and resets."""
    result = features(indicator)
    result["macd_atr"] = (indicator.macd / indicator.atr).where(indicator.atr.gt(0))
    rsi = [rsi_wilder(bars.close) for _, bars in indicator.groupby("segment", sort=False)]
    result["rsi14"] = pd.concat(rsi).reindex(indicator.index) if rsi else np.nan
    return result[CONTEXT_FEATURE_COLUMNS]


def fit(matrix, target, *, class_weight=None, feature_columns=FEATURE_COLUMNS):
    if feature_columns not in FEATURE_SCHEMAS.values():
        raise ValueError("Esquema de variables multicategoría no admitido")
    return fit_feature_subset(matrix, target, feature_columns, class_weight=class_weight)


def fit_feature_subset(matrix, target, columns, *, class_weight=None):
    from lightgbm import LGBMClassifier

    if class_weight not in (None, "balanced"):
        raise ValueError("class_weight debe ser None o balanced")
    eligible = target.notna()
    if set(target.loc[eligible]) != set(CLASSES):
        raise ValueError("El entrenamiento multicategoría requiere ejemplos LONG, SHORT y FLAT")
    model = LGBMClassifier(**MODEL_OPTIONS, class_weight=class_weight).fit(
        matrix.loc[eligible, columns], target.loc[eligible].astype(int),
    )
    if model.classes_.tolist() != CLASSES:
        raise ValueError("El orden de las clases no coincide con el esquema archivado")
    return model


def apply_confidence(scores, threshold):
    direction = scores.predicted_class
    accepted = scores.confidence.ge(threshold)
    return scores.assign(pred_long=(accepted & direction.eq(1)).astype(int),
                         pred_short=(accepted & direction.eq(-1)).astype(int),
                         confidence_rejected=direction.ne(0) & ~accepted)


def infer(booster, matrix, threshold, *, feature_columns=FEATURE_COLUMNS):
    if feature_columns not in FEATURE_SCHEMAS.values():
        raise ValueError("Las variables y su orden no coinciden con el modelo multicategoría")
    return score_feature_subset(booster, matrix, threshold, feature_columns)


def score_feature_subset(booster, matrix, threshold, columns):
    if booster.feature_name() != list(columns):
        raise ValueError("Las variables y su orden no coinciden con el modelo multicategoría")
    x = matrix[list(columns)]
    probabilities = pd.DataFrame(
        booster.predict(x, num_threads=1, validate_features=True),
        index=x.index, columns=["score_short", "score_flat", "score_long"],
    )
    confidence = probabilities.max(axis=1)
    direction = pd.Series(np.asarray(CLASSES)[probabilities.to_numpy().argmax(axis=1)], index=x.index)
    direction = direction.where(probabilities.eq(confidence, axis=0).sum(axis=1).eq(1), 0)
    return apply_confidence(probabilities.assign(predicted_class=direction, confidence=confidence), threshold)


def select_confidence(matrix, target, events):
    validation = []
    fills = events.loc[events.status.eq("filled"), ["available_utc", "direction", "net_usd"]]
    for year in CONFIDENCE_RULES["validation_years"]:
        past = matrix.session.lt(f"{year}-01-01")
        forward = matrix.session.str.startswith(year)
        model = fit(matrix.loc[past], target.loc[past])
        scores = infer(model.booster_, matrix.loc[forward], 0)
        candidates = scores.join(matrix[["session"]]).rename_axis("available_utc").reset_index()
        candidates = candidates.merge(fills, left_on=["available_utc", "predicted_class"],
                                      right_on=["available_utc", "direction"], validate="one_to_one")
        validation.append((year, candidates))
    trials = []
    for threshold in CONFIDENCE_RULES["candidate_thresholds"]:
        folds = []
        for year, candidates in validation:
            trades = candidates.loc[candidates.confidence.ge(threshold)].sort_values("available_utc")
            trades = trades.drop_duplicates("session")
            folds.append({"year": year, "trades": len(trades), "net_usd": float(trades.net_usd.sum())})
        trials.append({"threshold": threshold, "net_usd": sum(fold["net_usd"] for fold in folds), "folds": folds})
    selected = max(trials, key=lambda trial: (trial["net_usd"], trial["threshold"]))
    return {"threshold": selected["threshold"], "trials": trials}


def classification(target, scored):
    from sklearn.metrics import classification_report, confusion_matrix

    eligible = target.notna()
    chosen = scored.pred_long - scored.pred_short
    actual = target.loc[eligible].astype(int)
    predicted = chosen.loc[eligible]
    return {
        "classification_report": classification_report(actual, predicted, labels=CLASSES, target_names=CLASS_NAMES,
                                                        output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=CLASSES).tolist(),
        "below_threshold": int(scored.confidence_rejected.sum()),
    }


def predictive_study_metrics(target, scored):
    """Measure thresholded decisions and unthresholded class probabilities separately."""
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, classification_report
    from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score

    eligible = target.notna()
    actual = target.loc[eligible].astype(int)
    predicted = (scored.pred_long - scored.pred_short).loc[eligible]
    probabilities = scored.loc[eligible, ["score_short", "score_flat", "score_long"]].to_numpy(dtype=float)
    one_hot = (actual.to_numpy()[:, None] == np.asarray(CLASSES)).astype(int)

    def metrics(decisions, probability):
        classification = classification_report(actual, decisions, labels=CLASSES, target_names=CLASS_NAMES,
                                               output_dict=True, zero_division=0)
        table = confusion_matrix(actual, decisions, labels=CLASSES)
        pred_counts = table.sum(axis=0)
        directional = int(pred_counts[0] + pred_counts[2])
        correct = int(table[0, 0] + table[2, 2])
        per_class = {name: {**classification[name], "support": int(classification[name]["support"])}
                     for name in CLASS_NAMES}
        auc, precision = {}, {}
        for i, name in enumerate(CLASS_NAMES):
            both = len(np.unique(one_hot[:, i])) == 2
            auc[name] = float(roc_auc_score(one_hot[:, i], probability[:, i])) if both else None
            precision[name] = float(average_precision_score(one_hot[:, i], probability[:, i])) if both else None
        return {
            "accuracy": float(np.trace(table) / table.sum()),
            "balanced_accuracy": float(balanced_accuracy_score(actual, decisions)),
            "macro_f1": classification["macro avg"]["f1-score"],
            "weighted_f1": classification["weighted avg"]["f1-score"], "per_class": per_class,
            "confusion_matrix": table.tolist(), "predictions": dict(zip(CLASS_NAMES, map(int, pred_counts), strict=True)),
            "directional_precision": correct / directional if directional else None,
            "directional_correct": correct, "directional_incorrect": directional - correct,
            "errors": {"long_instead_of_short": int(table[0, 2]), "short_instead_of_long": int(table[2, 0]),
                       "direction_instead_of_flat": int(table[1, 0] + table[1, 2]),
                       "flat_instead_of_direction": int(table[0, 1] + table[2, 1])},
            "log_loss": float(log_loss(actual, probability, labels=CLASSES)),
            "brier_multiclass": float(np.square(probability - one_hot).sum(axis=1).mean()),
            "roc_auc_ovr": auc, "average_precision_ovr": precision,
        }

    flat = np.zeros_like(probabilities)
    flat[:, 1] = 1.
    return {"model": metrics(predicted, probabilities), "always_flat": metrics(np.zeros(len(actual), dtype=int), flat)}
