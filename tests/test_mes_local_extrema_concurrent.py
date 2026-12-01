import pandas as pd
import pytest

from quant_trading.research import (
    mes_macd_mtf as macd, mes_ml_classifier as ml, mes_orb,
    run_mes_local_extrema_concurrent as concurrent, run_mes_ml_sized_thresholds as thresholds,
    run_mes_volume_sizing as sizing,
)


def test_combined_equity_retains_realized_results_after_each_leg_exits():
    timeline = pd.date_range("2025-02-18 15:00", periods=5, freq="5min", tz="UTC")
    first = pd.DataFrame({"timestamp_utc": timeline[1:3], "equity_usd": [70., 110.],
                          "realized_net_usd": [0., 10.]})
    second = pd.DataFrame({"timestamp_utc": timeline[2:4], "equity_usd": [55., 90.],
                           "realized_net_usd": [0., -10.]})
    curve = concurrent.portfolio_equity([first, second], timeline, 100.)
    assert curve.equity_usd.tolist() == [100., 70., 65., 100., 100.]
    assert curve.realized_net_usd.tolist() == [0., 0., 10., 0., 0.]
    assert curve.drawdown_usd.max() == 35.


def test_exposure_tracks_gross_contracts_without_netcancelling_long_and_short():
    timeline = pd.date_range("2025-02-18 15:00", periods=4, freq="5min", tz="UTC")
    fills = pd.DataFrame({"entry_utc": timeline[:2], "exit_utc": timeline[2:], "contracts": [1, 1],
                          "direction": [1, -1], "initial_risk_usd": [60., 90.]})
    exposure = concurrent.exposure_events(fills)
    assert exposure.gross_contracts.tolist() == [1, 2, 1, 0]
    assert exposure.open_initial_risk_usd.tolist() == [60., 150., 90., 0.]


def test_no_risk_filter_keeps_existing_atr_stop_distance():
    opening = pd.Timestamp("2025-02-18 14:30", tz="UTC")
    empty = pd.DataFrame(columns=["bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS, *ml.DECISION_FIELDS])
    policy = concurrent.UnfilteredRiskPolicy(opening, empty, max_entries=None)
    costs = mes_orb.Assumptions(.75, 2)
    for atr, expected in [(11., 16.5), (1., 1.5)]:
        signal = {"direction": -1, "atr": atr}
        assert policy.request(signal, costs) == "authorized"
        assert signal["stop_distance"] == expected


def test_directional_filters_use_strict_thresholds_and_leave_unknown_levels_eligible():
    stamp = pd.date_range("2025-02-18 15:00", periods=7, freq="5min", tz="UTC")
    predictions = pd.DataFrame({"pred_long": [1, 1, 1, 0, 0, 0, 0],
                                "pred_short": [0, 0, 0, 1, 1, 1, 0]}, index=stamp)
    bars = pd.DataFrame({"prior_high_distance_atr": [-.99, -1., float("nan"), 0., 0., 0., 0.],
                         "volume_relative_6": [2., 2., 2., 1.51, 1.5, float("nan"), 2.]}, index=stamp)
    assert concurrent.directional_rejections(bars, predictions) == {
        stamp[0]: "long_structural_room", stamp[3]: "short_high_volume",
    }


@pytest.mark.parametrize("trailing_stop", [False, True])
def test_concurrency_frees_slots_when_exit_is_available_and_preserves_risk(trailing_stop):
    day = "2025-02-18"
    opening = pd.Timestamp(f"{day} 09:30", tz=mes_orb.NY).tz_convert("UTC")
    spacing = 5 * mes_orb.MINUTE
    index = pd.date_range(opening, periods=78, freq=spacing)
    stamps = index[6:12]
    bars = pd.DataFrame({"open": 100., "high": 100., "low": 100., "close": 100., "volume": 10}, index=index)
    bars.loc[stamps[3], "low"] = 97.
    identity = {"publisher_id": 1, "instrument_id": 2, "contract_symbol": "MESH5"}
    prepared = macd.Prepared([{"date": day, "issue": None}], {day: (opening, bars, identity)},
                             pd.DataFrame(), spacing)
    predictions = pd.DataFrame({"session": day, "bar_open_utc": stamps - spacing, "close": 100.,
                                "atr": [2.] * 5 + [11.], "macd_diff": 0., "rsi_change": 0.,
                                "price_vs_ema9": 0., "pred_long": [1, 1, 1, 0, 0, 0],
                                "pred_short": [0, 0, 0, 1, 1, 1], "score_long": .8, "score_short": .8},
                               index=stamps)
    start = pd.Timestamp(day).date()
    control = sizing.simulate(prepared, predictions, mes_orb.Assumptions(.75, 2), start, 2, trailing_stop=trailing_stop)
    changed = sizing.simulate(prepared, predictions, mes_orb.Assumptions(.75, 2, 2), start, 2, trailing_stop=trailing_stop)
    signals, trades, _ = changed
    assert signals.status.tolist() == ["filled", "filled", "concurrent_position_limit", "opposite_position_open",
                                       "filled", "entry_risk"]
    assert trades.entry_utc.tolist() == [stamps[0], stamps[1], stamps[4]]
    assert trades.exit_utc.iloc[:2].tolist() == [stamps[4]] * 2
    assert concurrent.exposure_events(trades).gross_contracts.max() == 4
    sizing.validate_size(changed, control, 2)


def test_higher_threshold_filters_the_selected_direction_inclusively():
    scores = pd.DataFrame({"pred_long": [1, 0, 0, 1], "pred_short": [0, 1, 1, 0],
                           "score_long": [.60, .25, .64, .59], "score_short": [.25, .70, .59, .24]})
    assert thresholds.threshold_signals(scores, .60).index.tolist() == [0, 1]
    assert thresholds.threshold_signals(scores, .70).index.tolist() == [1]
