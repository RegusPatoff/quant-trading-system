from types import SimpleNamespace

import pandas as pd
import pytest

from quant_trading.research import mes_local_extrema as extrema


def candles(day, size=28):
    index = pd.date_range(f"{day} 14:35", periods=size, freq="5min", tz="UTC", name="available_utc")
    return pd.DataFrame({
        "bar_open_utc": index - pd.Timedelta(minutes=5), "session": day, "segment": 1,
        "publisher_id": 1, "instrument_id": 7, "contract_symbol": "MESH5",
        "open": 101., "high": 102., "low": 100., "close": 101., "volume": 100,
    }, index=index)


def test_labels_exact_wick_pivots_and_masks_conflicts_and_edges():
    bars = candles("2025-01-06")
    bars.loc[bars.index[[3, 8, 15]], "low"] = [95., 96., 94.]
    bars.loc[bars.index[[15, 26]], "high"] = [105., 107.]
    result = extrema.swing_labels(bars)
    assert result.iloc[3].target == 1 and result.iloc[3].long_prominence == 5
    assert result.iloc[8].target == 0
    assert result.iloc[26].target == -1 and result.iloc[26].short_prominence == 5
    assert result.iloc[15].label_status == "ambiguous" and pd.isna(result.iloc[15].target)
    assert result.iloc[[0, -1]].label_status.eq("block_edge").all()
    assert result.iloc[[0, -1]].target.isna().all()


def test_partitions_keep_test_sealed_and_do_not_bridge_segments():
    parts = [candles(day, size=6) for day in ("2025-01-06", "2025-02-18", "2025-03-03")]
    parts[0].loc[parts[0].index[:3], "segment"] = 2
    parts[0].loc[parts[0].index[2], "low"] = 90
    parts[1].loc[parts[1].index[2], "low"] = 90
    prepared = SimpleNamespace(indicator=pd.concat(parts),
                               sessions=[{"date": frame.session.iloc[0], "issue": None} for frame in parts])
    result, sessions = extrema.partition_labels(prepared)
    assert set(result.partition) == {"Entrenamiento", "Validación"}
    assert set(result.session) == {"2025-01-06", "2025-02-18"}
    assert sessions.long.tolist() == [0, 1]
    assert sessions.block_edge.tolist() == [4, 2]


def test_travel_uses_next_open_closed_atr_and_exactly_ten_bars_after_costs():
    bars = candles("2025-01-06", size=38)
    bars["target"] = pd.Series(0, index=bars.index, dtype="Int8")
    bars.loc[bars.index[[5, 13, 20, 29]], "target"] = [1, 1, -1, -1]
    bars.loc[bars.index[14], "open"] = 101.5
    bars.loc[bars.index[23], "high"] = 105.5
    bars.loc[bars.index[31], "low"] = 80.
    result = extrema.filter_travel(bars.assign(partition="Entrenamiento"))
    kept = result.iloc[13]
    assert kept.pivot_atr == 2 and kept.travel_entry == 101.5
    assert kept.travel_gross_points == 4
    assert kept.travel_net_points == pytest.approx(2.70)
    assert kept.travel_net_atr == pytest.approx(1.35)
    assert kept.filtered_target == 1
    assert result.iloc[20].travel_gross_points == 1
    assert result.iloc[20].filtered_target == 0
    assert result.iloc[20].travel_status == "low_travel"
    assert result.iloc[5].travel_status == "atr_unavailable"
    assert result.iloc[29].travel_status == "incomplete_window"
    assert result.iloc[[5, 29]].filtered_target.isna().all()
    pd.testing.assert_series_equal(result.target, bars.target)
    counts = extrema.travel_summary(result).set_index("direction")
    assert counts.loc["LONG", ["before", "after", "unavailable"]].tolist() == [2, 1, 1]
    assert counts.loc["SHORT", ["before", "after", "low_travel", "unavailable"]].tolist() == [2, 0, 1, 1]


def test_travel_does_not_complete_a_window_with_bars_from_another_block():
    bars = candles("2025-01-06")
    bars["target"] = pd.Series(0, index=bars.index, dtype="Int8")
    bars.loc[bars.index[16], "target"] = 1
    bars.loc[bars.index[19:], "segment"] = 2
    result = extrema.filter_travel(bars)
    assert result.iloc[16].travel_status == "incomplete_window"
    assert pd.isna(result.iloc[16].filtered_target)


def test_propagation_keeps_pivots_and_excludes_opposite_overlaps_and_other_blocks():
    bars = candles("2025-01-06")
    bars["target"] = pd.Series(0, index=bars.index, dtype="Int8")
    bars["label_status"] = "flat"
    bars.loc[bars.index[1], ["target", "label_status"]] = [pd.NA, "ambiguous"]
    bars.loc[bars.index[3], ["target", "label_status"]] = [1, "long"]
    bars.loc[bars.index[6], ["target", "label_status"]] = [-1, "short"]
    bars.loc[bars.index[8:], "segment"] = 2
    propagated = extrema.propagate_targets(bars)
    assert propagated.iloc[1].label_status == "ambiguous"
    assert propagated.iloc[2].target == 1 and propagated.iloc[2].pivot_offset_bars == -1
    assert propagated.iloc[3].target == 1 and propagated.iloc[3].pivot_offset_bars == 0
    assert propagated.iloc[[4, 5]].label_status.eq("propagation_conflict").all()
    assert propagated.iloc[[4, 5]].target.isna().all()
    assert propagated.iloc[6].target == -1 and propagated.iloc[7].pivot_available_utc == bars.index[6]
    assert propagated.iloc[8].target == 0
    pd.testing.assert_series_equal(propagated.pivot_target, bars.target, check_names=False)


def test_each_propagated_target_is_filtered_from_its_own_next_bar():
    bars = candles("2025-01-06").assign(partition="Entrenamiento", label_status="flat")
    bars["target"] = pd.Series(0, index=bars.index, dtype="Int8")
    bars.loc[bars.index[15], ["target", "label_status"]] = [1, "long"]
    bars.loc[bars.index[16], ["open", "high"]] = [104., 104.5]
    result = extrema.filter_travel(extrema.propagate_targets(bars))
    assert result.iloc[14].travel_entry == 101. and result.iloc[14].travel_status == "kept"
    assert result.iloc[15].travel_entry == 104. and result.iloc[15].travel_status == "low_travel"
    counts, = extrema.travel_summary(result).to_dict("records")
    assert (counts["original"], counts["added"], counts["before"], counts["added_kept"]) == (1, 4, 5, 2)
