from datetime import date
import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from quant_trading.research.mes_orb import (
    Assumptions, breakout_signals, five_minute_bars, opening_range, prepare_minutes, simulate,
)
from quant_trading.research.run_mes_orb import run_experiment, summarize


START = pd.Timestamp("2024-10-07T13:30Z")
SIGNAL = START + pd.Timedelta(minutes=20)
MINUTE = pd.Timedelta(minutes=1)
FEES = Assumptions(commission_per_side=0.75)


def bars_for(direction=1):
    bars = pd.DataFrame({
        "bar_start_utc": pd.date_range(START, periods=386, freq="min"),
        "publisher_id": 1, "instrument_id": 42,
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 2,
    })
    if direction == 1:
        bars.loc[19, ["high", "close"]] = 102
        bars.loc[20:, ["open", "high", "low", "close"]] = [102, 103, 101, 102]
    else:
        bars.loc[19, ["low", "close"]] = 98
        bars.loc[20:, ["open", "high", "low", "close"]] = [98, 99, 97, 98]
    return bars


def test_range_and_complete_five_minute_bars_without_lookahead():
    raw = bars_for()
    minutes, _ = prepare_minutes(raw)
    assert opening_range(minutes, START) == (99, 101)
    five = five_minute_bars(minutes.iloc[15:20])
    assert five.loc[SIGNAL].to_dict() == dict(open=100, high=102, low=99, close=102, volume=10)
    assert breakout_signals(minutes.iloc[:19], START) == []
    assert breakout_signals(minutes.iloc[:20], START)[0]["signal_utc"] == SIGNAL
    assert breakout_signals(minutes.drop(minutes.index[1]), START) == []
    assert breakout_signals(minutes.iloc[:20].drop(minutes.index[17]), START) == []


@pytest.mark.parametrize("direction,entry,stop,target,exit_open", [
    (1, 102.25, 99.0, 107.25, 108.0),
    (-1, 97.75, 101.0, 92.75, 92.0),
])
def test_target_close_fills_next_bar_and_costs(direction, entry, stop, target, exit_open):
    bars = bars_for(direction)
    bars.loc[21, ["high", "low", "close"]] = [108, 101, 108] if direction == 1 else [99, 92, 92]
    bars.loc[22, ["open", "high", "low", "close"]] = [exit_open] * 4
    signals, trades, equity, _ = simulate(bars, FEES)
    trade = trades.iloc[0]
    assert len(trades) == 1
    assert trade.entry_utc == SIGNAL and trade.exit_utc == SIGNAL + 2 * MINUTE
    assert (trade.entry, trade.stop, trade.target) == (entry, stop, target)
    assert trade.reason == "target_close"
    assert trade.gross_usd == 27.5
    assert trade.fees_usd == 1.5 and trade.slippage_usd == 2.5
    assert trade.net_usd == 26
    assert summarize(trades, equity, signals)["ending_equity_usd"] == 100_026


def test_stop_precedes_target_close_and_stop_gaps_are_adverse():
    bars = bars_for()
    bars.loc[21, ["high", "low", "close"]] = [109, 98, 108]
    _, trades, _, _ = simulate(bars, FEES)
    assert trades.iloc[0].reason == "stop"
    assert trades.iloc[0].exit == 98.75
    bars.loc[21, ["open", "high", "low", "close"]] = [97, 101, 96, 100]
    _, trades, _, _ = simulate(bars, FEES)
    assert trades.iloc[0].exit == 96.75
    assert trades.iloc[0].net_usd == -29


def test_schedule_gaps_and_contract_guard():
    bars = bars_for()
    _, trades, _, _ = simulate(bars, FEES)
    assert trades.iloc[0].reason == "session_close"
    assert trades.iloc[0].exit_utc.tz_convert("America/New_York").strftime("%H:%M") == "15:55"
    signals, _, _, _ = simulate(bars.drop(index=20), FEES)
    assert signals.iloc[0].status == "missing_entry_bar"
    with pytest.raises(ValueError, match="Missing minute"):
        simulate(bars.drop(index=25), FEES)
    with pytest.raises(ValueError, match="No executable exit"):
        simulate(bars.drop(index=385), FEES)
    bars.loc[30, "instrument_id"] = 43
    with pytest.raises(ValueError, match="Contract change"):
        simulate(bars, FEES)
    with pytest.raises(ValueError, match="contract identity"):
        simulate(bars.drop(columns="instrument_id"), FEES)


def test_export_is_reproducible(tmp_path, monkeypatch):
    from quant_trading.research import run_mes_orb

    bars = bars_for()
    bars["bar_start_ny"] = bars["bar_start_utc"].dt.tz_convert("America/New_York")
    monkeypatch.setattr(run_mes_orb.databento_mes, "load_mes_bars", lambda *args, **kwargs: bars)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    query = dict(dataset="GLBX.MDP3", schema="ohlcv-1m", symbols=["MES.n.0"],
                 start=pd.Timestamp("2024-10-01T00:00Z").value,
                 end=pd.Timestamp("2024-11-01T00:00Z").value)
    (dataset / "quality.json").write_text(json.dumps({
        "inventory": {"query": query}, "price_adjustment": "none",
    }), encoding="utf-8")
    args = date(2024, 10, 7), date(2024, 10, 8), dataset, tmp_path / "output", FEES
    result = run_experiment(*args)
    assert run_experiment(*args) == result
    assert {path.name for path in result.iterdir()} == {
        "config.json", "metrics.json", "equity.csv", "signals.csv", "trades.csv",
    }
    assert json.loads((result / "metrics.json").read_text())["trades"] == 1
