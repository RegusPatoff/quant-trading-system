"""Single MES classifier with execution-based 2R labels and temporal confidence selection."""

import numpy as np
import pandas as pd

from quant_trading.research.mes_ml_classifier import FEATURE_COLUMNS

MODEL_FILE = "model_multiclass.txt"
CLASSES = [-1, 0, 1]
CLASS_NAMES = ["SHORT", "FLAT", "LONG"]
MODEL_OPTIONS = {"objective": "multiclass", "random_state": 42, "verbosity": -1, "n_jobs": 1}
CONFIDENCE_RULES = {
    "candidate_thresholds": [.40, .45, .50, .55, .60],
    "validation_years": ["2021", "2022"],
    "selection": "maximize pooled net USD of first qualifying fill per session at label costs; higher threshold on tie",
    "comparison": "winning directional score >= threshold",
}
SCORE_FIELDS = ["score_flat", "predicted_class", "confidence", "confidence_rejected"]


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


def fit(matrix, target):
    from lightgbm import LGBMClassifier

    eligible = target.notna()
    if set(target.loc[eligible]) != set(CLASSES):
        raise ValueError("El entrenamiento multicategoría requiere ejemplos LONG, SHORT y FLAT")
    model = LGBMClassifier(**MODEL_OPTIONS).fit(matrix.loc[eligible, FEATURE_COLUMNS], target.loc[eligible].astype(int))
    if model.classes_.tolist() != CLASSES:
        raise ValueError("El orden de las clases no coincide con el esquema archivado")
    return model


def apply_confidence(scores, threshold):
    direction = scores.predicted_class
    accepted = scores.confidence.ge(threshold)
    return scores.assign(pred_long=(accepted & direction.eq(1)).astype(int),
                         pred_short=(accepted & direction.eq(-1)).astype(int),
                         confidence_rejected=direction.ne(0) & ~accepted)


def infer(booster, matrix, threshold):
    x = matrix[FEATURE_COLUMNS]
    if booster.feature_name() != FEATURE_COLUMNS:
        raise ValueError("El modelo multicategoría requiere las tres variables originales")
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
