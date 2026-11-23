from collections import Counter

import pytest

pd = pytest.importorskip("pandas")

from quant_trading.research import mes_fvab as fvab, mes_orb
from quant_trading.research import fvab_comparison
from quant_trading.research.catalog import file_hash

START = pd.Timestamp("2024-01-05 14:30Z")
COSTS = mes_orb.Assumptions(0.75, 2)
LEVELS = dict(val=105, vah=105, poc=105, publisher_id=1, instrument_id=42,
              contract_symbol=None, reference_date="2024-01-04")


def minutes(side=1):
    frame = pd.DataFrame(
        dict(open=105.0, high=105.0, low=105.0, close=105.0, volume=1),
        index=pd.date_range(START, periods=151, freq="min"),
    )
    frame.iloc[4] = [105, 110, 104.75, 104.75, 1]
    frame.iloc[9] = [105, 106, 105, 106, 1]
    frame.iloc[10:12, :4] = 107
    if side == -1:
        frame[["open", "high", "low", "close"]] = 210 - frame[["open", "low", "high", "close"]].to_numpy()
    return frame


def replay(frame, policy=True):
    return fvab.simulate_session(frame, START, LEVELS, COSTS, 100000, 100000, Counter(),
                                 invalidation_exit=policy)


@pytest.mark.parametrize("mirror,direction", [(1, -1), (-1, 1)])
def test_invalidation_during_open_position_at_next_open(mirror, direction):
    frame = minutes(mirror)
    signals, trades, _, cash = replay(frame)
    prior_signals, control, *_ = replay(frame, False)
    trade, = trades
    assert signals == prior_signals
    assert trade["direction"] == direction
    assert all(trade[key] == control[0][key] for key in ("entry", "entry_utc", "stop", "target"))
    assert trade["reason"] == fvab.INVALIDATION_EXIT
    assert trade["invalidation_available_utc"] == frame.index[10] == trade["exit_utc"]
    assert trade["invalidation_bar_start_utc"] == frame.index[5]
    assert trade["invalidation_requested_utc"] == trade["invalidation_execution_utc"]
    assert trade["net_usd"] == -16.50 and trade["slippage_usd"] == 5
    assert cash == 99983.50
    assert replay(frame)[1] == trades


@pytest.mark.parametrize("direction", [1, -1])
def test_equality_at_boundary_is_not_invalidation(direction):
    frame = minutes(direction)
    frame.iloc[9, frame.columns.get_loc("close")] = 105
    assert replay(frame)[1][0]["reason"] == "session_close"


@pytest.mark.parametrize("reason,extreme,value", [("stop", "high", 112), ("target_touch", "low", 94)])
def test_existing_protections_finish_before_invalidation(reason, extreme, value):
    frame = minutes()
    frame.iloc[9, frame.columns.get_loc(extreme)] = value
    trade, = replay(frame)[1]
    assert trade["reason"] == reason
    assert "invalidation_available_utc" not in trade


def test_incomplete_window_does_not_invalidate_and_pending_order_waits_for_open():
    frame = minutes()
    # Existing gap liquidation wins if the 5m observation is itself incomplete.
    missing_inside = frame.drop(frame.index[8])
    assert replay(missing_inside)[1][0]["reason"] == "critical_gap"
    gap_after_close = frame.drop(frame.index[10])
    fills = replay(gap_after_close)[1]
    trade, = fills
    assert trade["reason"] == fvab.INVALIDATION_EXIT
    assert trade["invalidation_available_utc"] == frame.index[10]
    assert trade["exit_utc"] == frame.index[11]
    at_noon = frame.drop(frame.index[10:150])
    trade, = replay(at_noon)[1]
    assert trade["reason"] == "session_close" and trade["exit_utc"] == frame.index[150]


def test_paired_blocks_keep_zero_sessions_in_denominator():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=56, freq="D"),
                          "delta_pnl_usd": [7, 0, 0, 0, 0, 0, 0] * 8})
    assert fvab_comparison.uncertainty(frame)["interval_95_usd"] == [1, 1]


def test_paired_report_reconciles_against_frozen_control(tmp_path):
    import json

    frame = minutes()
    signals, original, *_ = replay(frame, False)
    _, variant, *_ = replay(frame)
    signals = pd.DataFrame(signals)
    sessions = [
        {"date": "2024-01-05", "issue": None},
        {"date": "2024-01-08", "issue": None},
        {"date": "2024-01-09", "issue": "no_mes_bars"},
    ]
    signals.to_csv(tmp_path / "signals.csv", index=False)
    pd.DataFrame(original).to_csv(tmp_path / "trades.csv", index=False)
    (tmp_path / "quality_report.json").write_text(json.dumps({"sessions": sessions}))
    hashes = {name.name: file_hash(name) for name in tmp_path.iterdir()}
    (tmp_path / "run_manifest.json").write_text(json.dumps({"run_id": "control", "sha256": hashes}))
    control = dict(id="control", artifact_dir=tmp_path, fingerprints=hashes)
    daily, paired, summary = fvab_comparison.compare(control, signals, pd.DataFrame(variant), sessions)
    assert len(daily) == 2 and daily.iloc[-1].delta_pnl_usd == 0
    assert summary["sessions_without_trade"] == 1 and summary["invalidation_exits"] == 1
    assert summary["mean_delta_usd_per_session"] == paired.iloc[0].delta_pnl_usd / 2
    assert all(file_hash(tmp_path / name) == digest for name, digest in hashes.items())
    variant[0]["stop"] += 1
    with pytest.raises(AssertionError):
        fvab_comparison.compare(control, signals, pd.DataFrame(variant), sessions)
