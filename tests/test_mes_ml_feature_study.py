import pandas as pd
import pytest

from quant_trading.research import mes_ml_feature_engine as engine
from quant_trading.research import mes_ml_multiclass as multi
from quant_trading.research import run_mes_ml_feature_ablation as ablation


def test_feature_study_uses_only_ordered_additive_engine_groups():
    sizes = {"BASE": 3, "PRICE": 9, "VOLATILITY": 5, "VOLUME": 5, "VALUE": 6, "CONTEXT": 5, "ALL": 18,
             "VOLUME-VALUE": 8}
    assert set(multi.STUDY_GROUPS.values()) == {*sizes, "ABLATION"}
    for variant, group in multi.STUDY_GROUPS.items():
        if variant == multi.FEATURE_ABLATION:
            continue
        version, columns = multi.COMPARISON_FEATURES[variant]
        if group == "VOLUME-VALUE":
            expected = engine.columns("BASE") + engine.columns("VOLUME") + engine.columns("VALUE")
        else:
            expected = engine.columns(group)
            if group not in ("BASE", "ALL"):
                expected = engine.columns("BASE") + expected
        assert columns == expected
        assert len(columns) == len(set(columns)) == sizes[group]
        assert multi.FEATURE_SCHEMAS[version] == columns


def test_predictive_metrics_distinguish_thresholded_errors_and_raw_probabilities():
    target = pd.Series([-1, -1, -1, 0, 0, 1, 1, 1, pd.NA], dtype="Int64")
    scores = pd.DataFrame(
        [[.8, .1, .1], [.1, .1, .8], [.51, .20, .29], [.15, .1, .75], [.1, .7, .2],
         [.7, .1, .2], [.2, .2, .6], [.2, .6, .2], [.1, .1, .8]],
        columns=["score_short", "score_flat", "score_long"],
    )
    scores["predicted_class"] = scores.iloc[:, :3].idxmax(axis=1).map(
        {"score_short": -1, "score_flat": 0, "score_long": 1},
    )
    scores["confidence"] = scores.iloc[:, :3].max(axis=1)
    result = multi.predictive_study_metrics(target, multi.apply_confidence(scores, .55))
    model, flat = result["model"], result["always_flat"]
    assert model["confusion_matrix"] == [[1, 1, 1], [0, 1, 1], [1, 1, 1]]
    assert model["predictions"] == {"SHORT": 2, "FLAT": 3, "LONG": 3}
    assert model["directional_precision"] == pytest.approx(2 / 5)
    assert model["directional_correct"] == 2
    assert model["directional_incorrect"] == 3
    assert model["errors"] == {"long_instead_of_short": 1, "short_instead_of_long": 1,
                               "direction_instead_of_flat": 1, "flat_instead_of_direction": 2}
    assert model["per_class"]["LONG"]["support"] == 3
    assert model["accuracy"] == pytest.approx(3 / 8)
    assert model["balanced_accuracy"] == pytest.approx((1 / 3 + 1 / 2 + 1 / 3) / 3)
    assert flat["predictions"] == {"SHORT": 0, "FLAT": 8, "LONG": 0}
    assert flat["directional_precision"] is None
    assert flat["errors"]["flat_instead_of_direction"] == 6
    assert flat["roc_auc_ovr"] == {"SHORT": .5, "FLAT": .5, "LONG": .5}
    assert flat["brier_multiclass"] == pytest.approx(1.5)
    assert model["log_loss"] < flat["log_loss"]
    assert model["brier_multiclass"] < flat["brier_multiclass"]
    without_threshold = multi.predictive_study_metrics(target, multi.apply_confidence(scores, 0))["model"]
    assert without_threshold["confusion_matrix"] != model["confusion_matrix"]
    assert without_threshold["log_loss"] == model["log_loss"]


def test_ablation_orders_subsets_as_in_all():
    chosen = ["macd_diff", "relative_volume", "distance_vwap_atr"]
    assert multi.ablation_schema(chosen)[1] == chosen
    for invalid in ([], chosen[::-1], ["macd_diff", "macd_diff"], ["other"]):
        with pytest.raises(ValueError):
            multi.ablation_schema(invalid)


def test_backward_elimination_retakes_baseline_and_stops_when_all_removals_hurt():
    f1 = {("a", "b", "c"): .30, ("b", "c"): .29, ("a", "c"): .33, ("a", "b"): .32,
          ("c",): .31, ("a",): .30}

    def evaluate(subsets):
        for subset in subsets:
            metrics = {"macro_f1": f1[subset], "directional_precision": .4, "directional_recall": .02}
            yield metrics | {"years": {year: metrics for year in ablation.YEARS}}

    result, trials = ablation.backward_selection(["a", "b", "c"], evaluate)
    assert result["columns"] == ["a", "c"]
    assert result["removed"] == ["b"]
    assert result["subsets_tested"] == 6
    second_round = [row for row in trials if row["round"] == 2]
    assert all(row["baseline_macro_f1"] == .33 and row["delta_macro_f1"] < 0 for row in second_round)
    assert [row["removed"] for row in trials if row["selected"]] == ["b"]


def test_ablation_folds_only_use_past_labelled_rows_for_training():
    matrix = pd.DataFrame({"session": ["2019-05-06", "2020-01-02", "2020-01-03", "2021-01-04", "2022-01-03"]})
    target = pd.Series([0, 1, pd.NA, -1, 0], dtype="Int64")
    folds = ablation.development_folds(matrix, target)
    assert {year: (list(rows[0].index), list(rows[2].index)) for year, rows in folds.items()} == {
        "2020": ([0], [1]), "2021": ([0, 1], [3]), "2022": ([0, 1, 3], [4]),
    }
    with pytest.raises(ValueError):
        ablation.development_folds(matrix.assign(session="2023-01-01"), target)
