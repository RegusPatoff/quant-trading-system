import pandas as pd
import pytest

from quant_trading.research import (
    mes_local_extrema_features as features, mes_macd_mtf as macd, mes_ml_classifier as ml,
    run_mes_local_extrema_augmented as augmented, run_mes_local_extrema_study as study,
)


def bars_for(day, size=32):
    opens = pd.date_range(f"{day} 09:30", periods=size, freq="5min", tz="America/New_York").tz_convert("UTC")
    index = opens + pd.Timedelta(minutes=5)
    close = 100 + .25 * pd.Series(range(size), index=index)
    return pd.DataFrame({
        "bar_open_utc": opens, "session": day, "segment": 1, "publisher_id": 1, "instrument_id": 7,
        "open": close - .25, "high": close + 1., "low": close - .50, "close": close, "volume": 100.,
    }, index=index)


def test_every_block_combination_and_all_24_features_are_present():
    subsets = list(features.feature_subsets())
    assert len(features.FIRST_WAVE) == 13 and len(features.SECOND_WAVE) == 11
    assert len(subsets) == 255 and len({frozenset(columns) for _, columns in subsets}) == 255
    assert len(subsets[-1][1]) == 24 and set(subsets[-1][1]) == set(features.FEATURE_COLUMNS)


def test_features_are_causal_and_prior_ranges_and_vwap_exclude_current_bar():
    raw = bars_for("2025-01-06")
    values = features.build_features(raw)
    cut = 20
    pd.testing.assert_frame_equal(values.iloc[:cut], features.build_features(raw.iloc[:cut]))
    row = raw.iloc[cut]
    atr = macd.indicators(raw).atr.iloc[cut]
    prior = raw.iloc[cut - 10:cut]
    earlier = raw.iloc[:cut]
    vwap = ((earlier.high + earlier.low + earlier.close) / 3).mean()
    assert values.iloc[cut].close_location == pytest.approx(-1 / 6)
    assert values.iloc[cut].wick_imbalance == pytest.approx(-.5)
    assert values.iloc[cut].return_3_atr == pytest.approx(.75 / atr)
    assert values.iloc[cut].prior_high_distance_atr == pytest.approx((row.close - prior.high.max()) / atr)
    assert values.iloc[cut].vwap_distance_atr == pytest.approx((row.close - vwap) / atr)
    assert values.iloc[cut].minutes_from_open == (cut + 1) * 5
    assert values.iloc[cut].volume_relative_6 == 1.


def test_session_features_reset_and_selection_rejects_reserved_dates():
    train = bars_for("2025-01-06").assign(partition="Entrenamiento")
    validation = bars_for("2025-02-18").assign(partition="Validación")
    joined = pd.concat([train, validation])
    values = features.build_features(joined)
    assert values.loc[validation.index[0], ["return_1_atr", "return_6_atr", "vwap_distance_atr", "volume_relative_6"]].isna().all()
    assert values.loc[validation.index[0], "minutes_from_open"] == 5
    assert [int(mask.sum()) for mask in study.partitions(joined).values()] == [32, 32]
    with pytest.raises(ValueError, match="solo admite"):
        study.partitions(pd.concat([joined, bars_for("2025-03-03").assign(partition="Test reservado")]))


def test_oversampling_is_deterministic_preserves_unique_rows_and_equalizes_only_labeled_classes():
    matrix = pd.DataFrame({"source": range(8)}, index=pd.date_range("2025-01-06", periods=8, freq="5min", tz="UTC"))
    target = pd.Series([1, -1, 0, 0, -1, 0, pd.NA, 0], index=matrix.index, dtype="Int8", name="filtered_target")
    sampled, sampled_target = study.oversample_training(matrix, target)
    repeated, repeated_target = study.oversample_training(matrix, target)
    pd.testing.assert_frame_equal(sampled, repeated)
    pd.testing.assert_series_equal(sampled_target, repeated_target)
    assert sampled_target.value_counts().to_dict() == {-1: 4, 0: 4, 1: 4}
    assert set(sampled.source) == {0, 1, 2, 3, 4, 5, 7}
    assert sampled.source.is_monotonic_increasing
    assert sampled_target.tolist() == target.iloc[sampled.source].tolist()
    assert target.value_counts().to_dict() == {-1: 2, 0: 4, 1: 1}


def test_augmented_matrix_retains_original_columns_and_legacy_indicator_values():
    bars = bars_for("2025-01-06")
    indicator = macd.indicators(bars)
    legacy = ml.features(indicator)
    original = features.build_features(bars)[["volume_relative_6", "minutes_from_open"]]
    observed = augmented.feature_matrix(original, indicator.join(legacy), original.columns.tolist())
    pd.testing.assert_frame_equal(observed, original.join(legacy))
    corrupt = indicator.join(legacy).copy()
    corrupt.loc[corrupt.index[-1], "macd_diff"] = 100.
    with pytest.raises(AssertionError):
        augmented.feature_matrix(original, corrupt, original.columns.tolist())
