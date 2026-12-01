import pandas as pd
import pytest

from quant_trading.research import mes_ml_extrema as extrema, run_mes_ml_extrema as study


def test_labeling_recovers_wicks_filters_net_pnl_and_reports_outside_opportunities():
    index = pd.date_range("2023-01-04 15:00", periods=11, freq="5min", tz="UTC", name="available_utc")
    bars = pd.DataFrame({
        "session": "2023-01-04", "segment": 1, "publisher_id": 1, "instrument_id": 7,
        "close": [100, 99.8, 99.6, 99.4, 99.2, 99, 98.8, 98.6, 98.4, 98.2, 98],
        "low": [99.5, 99.3, 99.1, 96, 98.7, 98.5, 98.3, 98.1, 95, 97.7, 97.5],
        "high": [100.5, 100.3, 100.1, 104, 99.7, 99.5, 99.3, 103, 98.9, 98.7, 98.5],
    }, index=index)
    outcomes = pd.DataFrame({
        "available_utc": index[[3, 3, 7, 8, 10]], "direction": [1, -1, -1, 1, 1],
        "status": ["filled"] * 4 + ["risk_out_of_range"], "net_usd": [15., 10., -1.50, 0., None],
    })
    outside = pd.DataFrame({"available_utc": [index[5]], "direction": [1], "status": ["filled"], "net_usd": [5.]})
    target, events = extrema.label(bars[["session"]], bars, pd.concat((outcomes, outside), ignore_index=True))
    assert target.iloc[3] == 1
    assert list(target.iloc[[5, 7, 8]]) == [0, 0, 0]
    assert pd.isna(target.iloc[10])
    assert events.label_status.tolist() == [
        "labeled_wick", "direction_conflict", "filtered_by_net_pnl", "filtered_by_net_pnl",
        "unfillable", "profitable_outside_extrema",
    ]
    audit = extrema.session_audit([{"date": "2023-01-04", "bars": 390, "issue": None},
                                   {"date": "2023-01-05", "bars": 0, "issue": "no_mes_bars"}], events)
    assert audit.long_labeled_wick.tolist() == [1, 0]
    assert audit.long_profitable_outside_extrema.tolist() == [1, 0]


def test_extrema_candidates_do_not_bridge_missing_bars_or_contracts():
    index = pd.date_range("2023-01-04 15:00", periods=6, freq="5min", tz="UTC", name="available_utc")
    bars = pd.DataFrame({
        "session": "2023-01-04", "segment": [1, 1, 1, 2, 2, 2], "publisher_id": 1, "instrument_id": 7,
        "close": [100, 102, 108, 92, 98, 100],
        "low": [99, 101, 107, 91, 97, 99], "high": [101, 103, 109, 93, 99, 101],
    }, index=index)
    observed = extrema.candidates(bars)
    assert not observed.close_extremum_zone.any()
    assert not observed.wick_extremum.any()


def test_wick_extrema_propagate_two_bars_only_inside_their_continuous_block():
    index = pd.date_range("2023-01-04 15:00", periods=7, freq="5min", tz="UTC", name="available_utc")
    bars = pd.DataFrame({
        "session": "2023-01-04", "segment": [1, 1, 1, 1, 2, 2, 2], "publisher_id": 1, "instrument_id": 7,
        "close": 100., "low": 99.5, "high": [100.5, 100.5, 103., 100.5, 100.5, 100.5, 100.5],
    }, index=index)
    original = extrema.candidates(bars)
    expanded = extrema.candidates(bars, wick_radius=2)
    assert original.loc[original.wick_extremum, "available_utc"].tolist() == [index[2]]
    assert expanded.loc[expanded.wick_extremum, "available_utc"].tolist() == index[:4].tolist()
    assert expanded.loc[expanded.wick_extremum, "direction"].eq(-1).all()
    assert not expanded.close_extremum_zone.any()


def test_selection_rejects_the_audit_year():
    with pytest.raises(ValueError, match="2019"):
        study.select_features(pd.DataFrame({"session": ["2023-01-04"]}), None)
