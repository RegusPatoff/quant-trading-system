"""Check the training inputs for causal, reproducible volume profiles."""

import pandas as pd
import pytest

from quant_trading.research import mes_ml_profile as ml
from quant_trading.research.volume_profile import build_profile


def session(day, utc_open):
    starts = pd.date_range(f"{day} {utc_open}Z", periods=5, freq="5min")
    return pd.DataFrame({
        "bar_open_utc": starts,
        "session": day,
        "open": [100, 101, 103, 104, 105],
        "close": [101, 103, 104, 105, 106],
        "high": [101, 103, 105, 107, 107],
        "low": [99, 100, 102, 103, 104],
        "volume": [500, 50, 300, 1000, 100],
    }, index=starts + pd.Timedelta(minutes=5))


def test_profile_uses_only_bars_before_signal_open_and_resets_per_session():
    first = session("2024-03-08", "14:30")
    second = session("2024-03-11", "13:30")  # NY opening after the DST change.
    bars = pd.concat([first, second])
    values = ml.price_profile_features(bars)
    assert values.loc[[first.index[0], second.index[0]], ml.LEVELS].isna().all().all()
    for block in (first, second):
        for offset in range(1, len(block)):
            history = block.iloc[:offset]
            expected = build_profile(history)
            snapshot = values.loc[block.index[offset]]
            assert snapshot[ml.LEVELS].tolist() == [getattr(expected, level) / 4 for level in ml.LEVELS]
            assert snapshot[ml.DISTANCES].tolist() == [snapshot.signal_close - snapshot[level] for level in ml.LEVELS]
    pd.testing.assert_frame_equal(values.iloc[:3], ml.price_profile_features(bars.iloc[:3]))
    changed = bars.copy()
    changed.loc[first.index[2], "volume"] *= 100
    with_volume = ml.price_profile_features(changed)
    pd.testing.assert_series_equal(values.loc[first.index[2]], with_volume.loc[first.index[2]])
    assert values.loc[first.index[3], "poc"] != with_volume.loc[first.index[3], "poc"]


def test_profile_gaps_leave_levels_missing_without_removing_causal_price():
    bars = session("2024-03-08", "14:30")
    values = ml.price_profile_features(bars.drop(bars.index[2]))
    assert values.iloc[1].poc == pytest.approx(100)
    assert values.iloc[:, :3].iloc[2:].isna().all().all()
    assert values.signal_close.tolist() == [101, 103, 105, 106]


def test_price_action_uses_past_volume_and_resets_across_price_segments():
    bars = session("2024-03-08", "14:30")
    extended = bars.copy()
    extended.index += pd.Timedelta(minutes=25)
    extended["bar_open_utc"] += pd.Timedelta(minutes=25)
    bars = pd.concat([bars, extended]).assign(atr=2., segment=[1] * 7 + [2] * 3)
    values = ml.price_action_features(bars)
    assert values.iloc[6].volume_relative_6 == pytest.approx(bars.volume.iloc[6] / bars.volume.iloc[:6].mean())
    assert values.iloc[6].return_3_atr == pytest.approx((bars.close.iloc[6] - bars.close.iloc[3]) / 2)
    assert values.iloc[7:][["return_3_atr", "volume_relative_6"]].isna().all().all()
    pd.testing.assert_frame_equal(values.iloc[:7], ml.price_action_features(bars.iloc[:7]))
