from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from quant_trading.research.fvab_audit import measure_trade


@pytest.mark.parametrize("direction", [1, -1])
def test_intraminute_exit_excludes_unordered_extremes_and_later_bars(direction):
    entry = pd.Timestamp("2024-01-05T15:15Z")
    index = pd.date_range(end=entry + pd.Timedelta(minutes=3), periods=84, freq="min")
    bars = pd.DataFrame(dict(open=100.0, high=100.5, low=99.5, close=100.0, volume=1), index=index)
    bars.loc[entry, ["high", "low"]] = [101.0, 99.0]
    trigger = entry + pd.Timedelta(minutes=1)
    bars.loc[trigger:, ["high", "low"]] = [120, 80]
    trade = SimpleNamespace(
        direction=direction, entry_utc=entry, exit_utc=entry + pd.Timedelta(minutes=2),
        entry=100.0, exit=100.0 - 4.5 * direction, stop=100.0 - 4 * direction,
        initial_risk_points=4, slippage_usd=5, reason="stop", contracts=1,
    )
    signal = SimpleNamespace(val=99, vah=101, poc=100 + 2 * direction,
                             reference_date="2024-01-04", breakout_utc=entry)
    row = measure_trade(trade, signal, bars)
    assert (row["mfe_points"], row["mfe_r"], row["minutes_to_mfe"]) == (1, .25, 1)
    assert (row["mae_points"], row["mae_r"], row["mae_usd"]) == (4, 1, 20)
    assert row["minutes_to_mae"] == 2 and not row["reached_half_r"]
    assert row["minutes_without_half_r"] == 2 and row["exit_minute_extremes_excluded"]
    assert row["poc_reward_risk"] == .5 and row["atr14_5m_points"] == 1


def test_gap_stop_uses_open_without_using_exit_bar_high_or_low():
    entry = pd.Timestamp("2024-01-05T15:15Z")
    exit_at = entry + pd.Timedelta(minutes=1)
    bars = pd.DataFrame([
        (100, 101, 99, 100, 1), (94, 123, 50, 100, 1),
    ], columns=["open", "high", "low", "close", "volume"], index=[entry, exit_at])
    trade = SimpleNamespace(direction=1, entry_utc=entry, exit_utc=exit_at, entry=100, exit=93.50,
                            stop=96, initial_risk_points=4, slippage_usd=5, reason="stop", contracts=1)
    signal = SimpleNamespace(val=99, vah=105, poc=101, reference_date="d", breakout_utc=entry)
    row = measure_trade(trade, signal, bars)
    assert row["mae_points"] == 6 and row["mfe_points"] == 1
    assert row["atr14_5m_points"] is None
