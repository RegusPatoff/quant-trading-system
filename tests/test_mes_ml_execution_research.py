import json

import pandas as pd
import pytest

from quant_trading.research import mes_macd_mtf as macd, mes_ml_classifier as ml, mes_ml_multiclass as multi, mes_orb
from quant_trading.research import run_mes_ml_execution_research as research


def market_input():
    day = "2025-02-18"
    opening = pd.Timestamp(f"{day} 09:30", tz=mes_orb.NY).tz_convert("UTC")
    duration = 5 * mes_orb.MINUTE
    index = pd.date_range(opening, periods=78, freq=duration)
    bars = pd.DataFrame({"open": 100., "high": 100., "low": 100., "close": 100., "volume": 8}, index=index)
    identity = {"publisher_id": 1, "instrument_id": 2, "contract_symbol": "MESH5"}
    prepared = macd.Prepared([{"date": day, "issue": None}], {day: (opening, bars, identity)}, pd.DataFrame(), duration)
    stamp = index[6]
    scores = pd.DataFrame({"session": day, "bar_open_utc": stamp - duration, "close": 100., "atr": 2.,
                           "macd_diff": .1, "rsi_change": .2, "price_vs_ema9": .01,
                           "pred_long": 1, "pred_short": 0, "score_long": .7, "score_short": .2}, index=[stamp])
    return prepared, scores, day, stamp, duration


@pytest.mark.parametrize("gap", [False, True])
def test_no_progress_uses_six_closed_bars_and_keeps_stop_at_next_open(gap):
    prepared, scores, day, stamp, duration = market_input()
    due = stamp + 6 * duration
    if gap:
        prepared.windows[day][1].loc[due, ["open", "high", "low", "close"]] = 96.
    _, trades, _ = research.replay(prepared, scores, pd.DataFrame(), research.Rules(progress_bars=6),
                                   pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2, 2))
    trade, = trades.itertuples()
    assert trade.entry_utc == stamp
    assert trade.exit_utc == due
    assert trade.reason == ("stop" if gap else "no_progress")


def test_stop_multiplier_and_target_are_rounded_to_ticks():
    prepared, scores, day, stamp, _ = market_input()
    params = research.Rules(stop_atr=1.25, target_r=1.5)
    _, trades, _ = research.replay(prepared, scores, pd.DataFrame(), params, pd.Timestamp(day).date(),
                                   mes_orb.Assumptions(.75, 2, 2))
    trade, = trades.itertuples()
    assert trade.entry_utc == stamp
    assert trade.stop == trade.entry - 2.5
    assert trade.target == trade.entry + 3.75


def test_morning_vwap_filter_checks_direction_and_excludes_noon():
    index = pd.date_range("2025-02-18 16:50:00", periods=3, freq="5min", tz="UTC")
    scores = pd.DataFrame({"pred_long": [1, 0, 1], "pred_short": [0, 1, 0]}, index=index.as_unit("us"))
    features = pd.DataFrame({"distance_vwap_atr": [-.2, -.2, .2]}, index=index.as_unit("ns"))
    actual = research.entry_filter(scores, features, "morning_vwap")
    assert actual.index.tolist() == [index[1]]


def test_predictions_outside_entry_hours_or_eligible_sessions_are_ignored():
    prepared, scores, day, stamp, duration = market_input()
    early = scores.set_axis([stamp - duration]).assign(bar_open_utc=stamp - 2 * duration)
    other = scores.set_axis([stamp + pd.Timedelta(days=1)]).assign(session="2025-02-19")
    signals, trades, _ = research.replay(prepared, pd.concat([early, scores, other]), pd.DataFrame(),
                                         research.Rules(), pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2, 2))
    assert signals.signal_utc.tolist() == [stamp]
    assert trades.entry_utc.tolist() == [stamp]


def test_concurrent_replay_preserves_session_entry_limit_after_a_target():
    prepared, scores, day, stamp, duration = market_input()
    prepared.windows[day][1].loc[stamp, "high"] = 108.
    next_signal = scores.set_axis([stamp + duration]).assign(bar_open_utc=stamp)
    predictions = pd.concat([scores, next_signal])
    signals, trades, _ = research.sizing.concurrent.replay_concurrent(
        prepared, predictions, pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2),
        position_limit=2, max_entries_per_session=1, trailing_stop=False,
    )
    assert trades.reason.tolist() == ["target_touch"]
    assert signals.status.tolist() == ["filled", "session_limit"]


@pytest.mark.parametrize("side", [1, -1])
def test_additional_entry_requires_favorable_completed_close_relative_to_fill(side):
    prepared, scores, day, stamp, duration = market_input()
    bars = prepared.windows[day][1]
    first_fill = 100 + side * .5
    favorable_close = first_fill + side * .5
    scores = scores.assign(pred_long=int(side == 1), pred_short=int(side == -1),
                           score_long=.7 if side == 1 else .2, score_short=.7 if side == -1 else .2)
    second = scores.set_axis([stamp + duration]).assign(bar_open_utc=stamp, close=first_fill)
    third = scores.set_axis([stamp + 2 * duration]).assign(bar_open_utc=stamp + duration, close=favorable_close)
    bars.loc[stamp, ["high", "low", "close"]] = [max(100, first_fill), min(100, first_fill), first_fill]
    bars.loc[stamp + duration, ["high", "low", "close"]] = [max(100, favorable_close), min(100, favorable_close), favorable_close]
    assert side * (bars.loc[stamp + 2 * duration, "open"] - first_fill) < 0

    predictions = pd.concat([scores, second, third])
    args = prepared, predictions, pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2)
    settings = {"position_limit": 2, "same_direction": True, "trailing_stop": False}
    signals, trades, _ = research.sizing.concurrent.replay_concurrent(
        *args, require_favorable_open_leg=True, **settings,
    )
    assert signals.status.tolist() == ["filled", "existing_position_not_favorable", "filled"]
    assert trades.entry_utc.tolist() == [stamp, stamp + 2 * duration]
    assert trades.entry.iloc[0] == first_fill

    baseline, _, _ = research.sizing.concurrent.replay_concurrent(*args, **settings)
    assert baseline.status.tolist() == ["filled", "filled", "concurrent_position_limit"]


@pytest.mark.parametrize("gap,stop_reason", [(False, ml.OPPOSITE_ML_EXIT), (True, "stop")])
def test_targetless_trailing_reverses_at_next_open_and_preserves_open_stop(gap, stop_reason):
    prepared, scores, day, stamp, duration = market_input()
    early, reversal = stamp + duration, stamp + 2 * duration
    candidates = pd.concat([scores, scores.set_axis([early]), scores.set_axis([reversal])])
    candidates = candidates.assign(bar_open_utc=candidates.index - duration, predicted_class=[1, -1, -1],
                                   confidence=[.8, .649, .65])
    predictions = multi.apply_confidence(candidates, .65)
    bars = prepared.windows[day][1]
    if gap:
        bars.loc[reversal, ["open", "high", "low", "close"]] = 96.
    signals, trades, _ = ml.replay(prepared, predictions, pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2, 2),
                                   max_entries=None, full_session=True, trailing_stop=True, opposite_ml_exit=True)
    assert signals.status.tolist() == ["filled", "low_confidence", "filled"]
    assert trades.direction.tolist() == [1, -1]
    assert trades.iloc[0].reason == stop_reason
    assert trades.iloc[0].exit_utc == trades.iloc[1].entry_utc == reversal
    assert trades.iloc[0].exit == (96. if gap else 100.) - .5
    assert trades.target.isna().all() and trades.contracts.eq(2).all()


def test_targetless_trailing_ignores_the_previous_2r_limit_and_moves_only_after_close():
    prepared, scores, day, stamp, duration = market_input()
    bars = prepared.windows[day][1]
    bars.loc[stamp, ["high", "low", "close"]] = [107., 100., 104.]
    bars.loc[stamp + duration, ["open", "high", "low", "close"]] = [104., 107., 104., 105.]
    bars.loc[stamp + 2 * duration, ["open", "high", "low", "close"]] = [105., 105., 101., 102.]
    _, trades, _ = ml.replay(prepared, scores, pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2, 2),
                             max_entries=None, full_session=True, trailing_stop=True, opposite_ml_exit=True)
    trade, = trades.itertuples()
    assert trade.reason == "trailing_stop"
    assert trade.trailing_stop_moves == 2 and trade.active_stop_at_exit == 102.
    assert trade.exit_utc == stamp + 3 * duration and trade.exit == 101.5

    _, events = ml.net_pnl_labels(prepared, scores, full_session=True, trailing_stop=True, take_profit=False)
    hypothetical = events.loc[events.direction.eq(1)].iloc[0]
    assert hypothetical.reason == "trailing_stop" and hypothetical.net_usd > 0


def test_opposite_prediction_after_entry_cutoff_closes_without_reopening():
    prepared, scores, day, _, duration = market_input()
    cutoff = prepared.windows[day][0] + macd.FULL_SESSION_CUTOFF
    first = scores.set_axis([cutoff]).assign(bar_open_utc=cutoff - duration)
    opposite = scores.set_axis([cutoff + duration]).assign(bar_open_utc=cutoff, pred_long=0, pred_short=1)
    signals, trades, _ = ml.replay(prepared, pd.concat([first, opposite]), pd.Timestamp(day).date(),
                                   mes_orb.Assumptions(.75, 2, 2),
                                   max_entries=None, full_session=True, trailing_stop=True, opposite_ml_exit=True)
    trade, = trades.itertuples()
    assert trade.reason == ml.OPPOSITE_ML_EXIT
    assert trade.entry_utc == cutoff and trade.exit_utc == cutoff + duration
    assert signals.signal_utc.tolist() == [cutoff]


@pytest.mark.parametrize("atr,risk,accepted", [(8.5, 12.75, True), (10., 15., True), (10.1, 15.25, False)])
def test_new_risk_limit_applies_to_hypothetical_labels_and_targetless_replay(atr, risk, accepted):
    prepared, scores, day, _, _ = market_input()
    scores = scores.assign(atr=atr)
    rules = {"full_session": True, "trailing_stop": True}
    _, old_outcomes = ml.net_pnl_labels(prepared, scores, take_profit=False, **rules)
    assert old_outcomes.status.tolist() == ["entry_risk", "entry_risk"]

    _, events = ml.net_pnl_labels(prepared, scores, take_profit=False, max_entry_risk_points=15, **rules)
    signals, trades, _ = ml.replay(
        prepared, scores, pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2),
        max_entries=None, opposite_ml_exit=True, max_entry_risk_points=15, **rules,
    )
    expected = "filled" if accepted else "entry_risk"
    assert events.status.tolist() == [expected, expected]
    assert signals.status.tolist() == [expected]
    assert signals.stop_distance.tolist() == [risk]
    if accepted:
        observed = trades.iloc[0]
        label = events.loc[events.direction.eq(1)].iloc[0]
        assert observed.initial_risk_points == risk
        assert abs(observed.entry - observed.stop) == risk
        assert observed.net_usd == label.net_usd
    else:
        assert trades.empty


def test_one_atr_label_uses_next_open_after_five_bars_and_replay_keeps_position():
    prepared, scores, day, stamp, duration = market_input()
    scores = scores.assign(atr=16.01)
    due = stamp + 5 * duration
    bars = prepared.windows[day][1]
    bars.loc[due, ["open", "high", "low", "close"]] = 105.
    _, events = ml.net_pnl_labels(
        prepared, scores, full_session=True, trailing_stop=True, take_profit=False, label_horizon_bars=5,
    )
    long = events.loc[events.direction.eq(1)].iloc[0]
    assert long.status == "filled"
    assert long.initial_risk_points == 16.25 and long.stop == 84.25
    assert long.exit_utc == due and long.reason == ml.LABEL_HORIZON_EXIT
    assert long.exit == 104.50 and long.net_usd == 18.50

    _, trades, _ = ml.replay(
        prepared, scores, pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2), max_entries=None,
        full_session=True, trailing_stop=True, opposite_ml_exit=True, one_atr_uncapped=True,
    )
    trade, = trades.itertuples()
    assert trade.stop == long.stop and trade.initial_risk_points == long.initial_risk_points
    assert trade.reason == "session_close" and trade.exit_utc > due


@pytest.mark.parametrize("side", [1, -1])
def test_one_atr_trailing_moves_to_entry_first_then_requires_new_best_close(side):
    prepared, scores, day, stamp, duration = market_input()
    scores = scores.assign(atr=2.13, pred_long=int(side == 1), pred_short=int(side == -1))
    bars = prepared.windows[day][1]
    entry = 100 + side * .5
    levels = [100, entry + side * 4.5, entry + side * 3.5, entry + side * 5.5, entry + side * 2.]
    for position, (opening, closing) in enumerate(zip(levels, levels[1:])):
        bars.loc[stamp + position * duration, ["open", "high", "low", "close"]] = [
            opening, max(opening, closing), min(opening, closing), closing,
        ]
    _, trades, _ = ml.replay(
        prepared, scores, pd.Timestamp(day).date(), mes_orb.Assumptions(.75, 2), max_entries=None,
        full_session=True, trailing_stop=True, opposite_ml_exit=True, one_atr_uncapped=True,
    )
    trade, = trades.itertuples()
    assert trade.stop == entry - side * 2.25
    assert json.loads(trade.trailing_stop_history) == [
        [(stamp + duration).isoformat(), entry], [(stamp + 3 * duration).isoformat(), entry + side * 3.25],
    ]
    assert trade.reason == "trailing_stop" and trade.exit_utc == stamp + 4 * duration


@pytest.mark.parametrize("gap", [False, True])
def test_one_atr_label_preserves_stop_at_horizon_and_rejects_missing_window(gap):
    prepared, scores, day, stamp, duration = market_input()
    opening, bars, identity = prepared.windows[day]
    due = stamp + 5 * duration
    if gap:
        prepared.windows[day] = opening, bars.drop(index=due), identity
    else:
        bars.loc[due, ["open", "high", "low", "close"]] = 97.
    _, events = ml.net_pnl_labels(
        prepared, scores, full_session=True, trailing_stop=True, take_profit=False, label_horizon_bars=5,
    )
    long = events.loc[events.direction.eq(1)].iloc[0]
    if gap:
        assert long.status == "incomplete_label_window" and pd.isna(long.net_usd)
    else:
        assert long.reason == "stop" and long.exit == 96.5 and long.exit_utc == due


def test_last_label_entry_liquidates_at_1555_when_horizon_coincides():
    prepared, scores, day, _, duration = market_input()
    opening, _, _ = prepared.windows[day]
    cutoff = opening + macd.FULL_SESSION_CUTOFF
    scores = scores.set_axis([cutoff]).assign(bar_open_utc=cutoff - duration)
    _, events = ml.net_pnl_labels(
        prepared, scores, full_session=True, trailing_stop=True, take_profit=False, label_horizon_bars=5,
    )
    assert events.exit_utc.eq(opening + macd.FULL_SESSION_LIQUIDATION).all()
    assert events.reason.eq("session_close").all()


def test_stop_on_reopening_does_not_hide_incomplete_five_bar_label_window():
    prepared, scores, day, stamp, duration = market_input()
    opening, bars, identity = prepared.windows[day]
    prepared.windows[day] = opening, bars.drop(index=stamp + duration), identity
    prepared.windows[day][1].loc[stamp + 2 * duration, ["open", "high", "low", "close"]] = 90.
    _, events = ml.net_pnl_labels(prepared, scores, full_session=True, trailing_stop=True,
                                   take_profit=False, label_horizon_bars=5)
    long = events.loc[events.direction.eq(1)].iloc[0]
    assert long.status == "incomplete_label_window"
    assert pd.isna(long.net_usd) and pd.isna(long.exit_utc)
