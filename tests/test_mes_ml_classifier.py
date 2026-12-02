from datetime import date
from pathlib import Path
from runpy import run_path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from quant_trading.research import mes_macd_mtf as macd, mes_ml_classifier as ml, mes_orb

START = pd.Timestamp("2024-01-02 09:30", tz=mes_orb.NY).tz_convert("UTC")
DAY = "2024-01-02"
IDENTITY = {"publisher_id": 1, "instrument_id": 42, "contract_symbol": None}


def grid(n, minutes=5):
    return pd.date_range(START, periods=n, freq=f"{minutes}min", name="available_utc")


def label_deps():
    pytest.importorskip("scipy")
    from quant_trading.research import mes_ml_labels

    return mes_ml_labels


def training_deps():
    for package in ("scipy", "sklearn", "lightgbm", "pyarrow"):
        pytest.importorskip(package)
    from quant_trading.research import run_mes_ml_classifier

    return run_mes_ml_classifier


def test_features_order_and_scalar_ema_sma_rsi_are_causal():
    prices = pd.Series([100 + ((j % 9) - 4) + .2 * j for j in range(60)], index=grid(60))
    data = pd.DataFrame({"close": prices, "high": prices + 1, "low": prices - 1})
    result = ml.features(macd.indicators(data).assign(segment=0))
    assert result.columns.tolist() == ["macd_diff", "rsi_change", "price_vs_ema9"]
    assert result.dropna().index[0] == prices.index[15]

    def ema(span):
        output = [prices.iloc[0]]
        for price in prices.iloc[1:]:
            output.append(output[-1] + 2 * (price - output[-1]) / (span + 1))
        return np.array(output)

    line = ema(12) - ema(26)
    assert result.macd_diff.iloc[20] == pytest.approx(line[20] - np.mean(line[12:21]))
    assert result.price_vs_ema9.iloc[20] == pytest.approx((prices.iloc[20] - ema(9)[20]) / prices.iloc[20])
    changes = prices.diff()
    gain, loss = changes.iloc[1:15].clip(lower=0).mean(), -changes.iloc[1:15].clip(upper=0).mean()
    expected_rsi14 = 100 * gain / (gain + loss)
    gain, loss = (13 * gain + max(changes.iloc[15], 0)) / 14, (13 * loss + max(-changes.iloc[15], 0)) / 14
    assert result.rsi_change.iloc[15] == pytest.approx(100 * gain / (gain + loss) - expected_rsi14)
    for prefix in (15, 30, 50):
        pd.testing.assert_frame_equal(result.iloc[:prefix], ml.features(macd.indicators(data.iloc[:prefix]).assign(segment=0)))


def test_wilder_flat_directional_values_and_rollover_warmup():
    assert ml.rsi_wilder(pd.Series([100.] * 20)).dropna().eq(50).all()
    assert ml.rsi_wilder(pd.Series(np.arange(20, dtype=float))).dropna().eq(100).all()
    assert ml.rsi_wilder(pd.Series(-np.arange(20, dtype=float))).dropna().eq(0).all()
    x = pd.Series(np.arange(40, dtype=float) + 100, index=grid(40))
    raw = pd.DataFrame({"close": x, "high": x + 1, "low": x - 1})
    segmented = pd.concat([macd.indicators(raw.iloc[:20]).assign(segment=0),
                           macd.indicators(raw.iloc[20:]).assign(segment=1)])
    assert ml.features(segmented).rsi_change.iloc[20:35].isna().all()
    assert ml.features(segmented).price_vs_ema9.iloc[20] == 0


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("offset", [10, 11])
def test_peaks_troughs_exact_horizon_threshold_and_propagation(side, offset):
    labels = label_deps()
    prices = np.full(30, 5000. + side * 2)
    prices[5], prices[5 + offset] = 5000., 5000. + side * 10
    block = pd.DataFrame({"close": prices}, index=grid(len(prices)))
    target, events = labels.label_block(block)
    event = next(event for event in events if event["available_utc"] == block.index[5] and event["direction"] == side)
    assert event["horizon_end_utc"] == block.index[15]
    assert event["status"] == ("accepted" if offset == 10 else "below_required_return")
    assert target.iloc[3:8].eq(side if offset == 10 else 0).all()
    assert target.iloc[-10:].isna().all()


def test_short_precedence_and_final_extremum_is_unlabelable():
    labels = label_deps()
    prices = np.full(30, 5004.)
    prices[[6, 9, 15, 27]] = [4990., 5012., 4992., 5020.]
    block = pd.DataFrame({"close": prices}, index=grid(len(prices)))
    target, events = labels.label_block(block)
    assert target.iloc[4:7].eq(1).all()
    assert target.iloc[7:12].eq(-1).all()
    assert next(event for event in events if event["available_utc"] == block.index[27])["status"] == "incomplete_horizon"
    assert target.iloc[27:].isna().all()


def test_contract_blocks_and_chronological_partitions_do_not_share_label_windows():
    labels = label_deps()
    prices = np.full(30, 5002.)
    prices[[4, 14]] = [5000., 5020.]
    frame = pd.DataFrame({"close": prices, "session": DAY, "segment": [1] * 12 + [2] * 18,
                          "publisher_id": 1, "instrument_id": [11] * 12 + [22] * 18}, index=grid(30))
    target, events, sensitivity = labels.label_partition(frame, DAY, "2024-01-03")
    assert target.iloc[2:12].isna().all() and target.iloc[-10:].isna().all()
    assert next(row.status for row in events.itertuples() if row.available_utc == frame.index[4]) == "incomplete_horizon"
    assert sensitivity["trimmed_bars_each_end"] == 2
    with pytest.raises(ValueError, match="partición"):
        labels.label_partition(frame.assign(session="2023-12-29"), DAY, "2024-01-03")
    with pytest.raises(ValueError, match="2026"):
        labels.label_partition(frame, DAY, "2026-01-02")


@pytest.mark.parametrize("combined_feature", [False, True])
def test_independent_weighted_models_reload_and_inference_has_no_target(tmp_path, combined_feature):
    training_deps()
    size = 240
    target = pd.Series(np.tile([-1, 0, 0, 1], 60), dtype="Int8")
    x = pd.DataFrame({"macd_diff": target.astype(float) + np.arange(size) / size,
                      "rsi_change": np.sin(np.arange(size)), "price_vs_ema9": np.cos(np.arange(size))})
    columns = ml.COMBINED_FEATURE_COLUMNS if combined_feature else ml.FEATURE_COLUMNS
    if combined_feature:
        x["combined_indicator"] = ml.combined_indicator(x)
    for name, side, weight in (("long", 1, 10), ("short", -1, 5)):
        mask, binary = ml.binary_rows(target, side)
        assert set(target[mask]) == {0, side} and binary.sum() == 60
        assert ml.MODEL_OPTIONS[name]["class_weight"] == {0: 1, 1: weight}
    models = ml.fit_models(x, target, feature_columns=columns)
    assert models["long"] is not models["short"]
    first = ml.infer(models, x, feature_columns=columns)
    refit = ml.fit_models(x, target, feature_columns=columns)
    pd.testing.assert_frame_equal(first, ml.infer(refit, x, feature_columns=columns), check_exact=True)
    pd.testing.assert_frame_equal(first, ml.infer(models, x.assign(target=-target), feature_columns=columns), check_exact=True)
    for name, model in models.items():
        assert model.booster_.feature_name() == columns
        model.booster_.save_model(str(tmp_path / ml.MODEL_FILES[name]))
    loaded = ml.load_models(tmp_path)
    pd.testing.assert_frame_equal(first, ml.infer(loaded, x, feature_columns=columns), check_dtype=False, check_exact=True)
    if combined_feature:
        with pytest.raises(ValueError, match="columnas"):
            ml.infer(loaded, x)
    report = ml.classify_metrics(first, target)
    assert report["long"]["report"]["1"]["support"] == 60
    assert report["short"]["always_zero"]["1"]["recall"] == 0
    assert sum(report["joint"]["decisions"].values()) == size
    with pytest.raises(ValueError, match="ambas clases"):
        ml.fit_models(x, target * 0)


def test_combined_feature_is_last_and_matches_the_causal_sign_filter():
    prices = pd.Series([100 + ((j % 9) - 4) + .2 * j for j in range(60)], index=grid(60))
    data = pd.DataFrame({"close": prices, "high": prices + 1, "low": prices - 1})
    indicator = macd.indicators(data).assign(segment=0)
    plain = ml.features(indicator)
    extended = ml.features(indicator, combined_feature=True)
    assert extended.columns.tolist() == [*plain.columns, "combined_indicator"]
    pd.testing.assert_series_equal(extended.combined_indicator,
                                   ml.combined_indicator(plain).rename("combined_indicator"))
    assert plain.dropna().index.equals(extended.dropna().index)
    pd.testing.assert_frame_equal(extended.iloc[:30], ml.features(indicator.iloc[:30], combined_feature=True))


@pytest.mark.parametrize("flags,expected", [((0, 0), ("NEUTRAL", 0)), ((1, 1), ("CONFLICT", 0)),
                                           ((1, 0), ("LONG", 1)), ((0, 1), ("SHORT", -1))])
def test_decision_rules(flags, expected):
    assert ml.decision(*flags) == expected


def replay_data(minutes):
    index = grid(390 // minutes, minutes)
    bars = pd.DataFrame({"open": 100., "high": 100., "low": 100., "close": 100., "volume": 8}, index=index)
    due = START + 30 * mes_orb.MINUTE
    records = pd.DataFrame({"bar_open_utc": [due - minutes * mes_orb.MINUTE, due], "session": DAY,
                            "close": [99., 100.], "atr": 2., "macd_diff": .1, "rsi_change": 2.,
                            "price_vs_ema9": .02, "pred_long": [1, 0], "pred_short": [0, 1],
                            "score_long": [.8, .3], "score_short": [.2, .9]},
                           index=[due, due + minutes * mes_orb.MINUTE])
    return macd.Prepared([{"date": DAY, "issue": None}], {DAY: (START, bars, IDENTITY)}, pd.DataFrame(),
                         minutes * mes_orb.MINUTE), records, due


@pytest.mark.parametrize("side", [1, -1])
def test_net_pnl_labels_match_a_standalone_replay_and_ignore_the_score(side):
    prepared, scored, due = replay_data(5)
    bars = prepared.windows[DAY][1]
    bars.loc[due, "high" if side == 1 else "low"] = 100 + side * 7
    scored.loc[due, ml.FEATURE_COLUMNS] = [-side, 0., 0.]
    matrix = scored.drop(columns=ml.DECISION_FIELDS)
    targets, events = ml.net_pnl_labels(prepared, matrix)
    name = "long" if side == 1 else "short"
    opposite = "short" if side == 1 else "long"
    assert targets.at[due, f"target_{name}"] == 1
    assert targets.at[due, f"target_{opposite}"] == 0
    assert len(events) == 4  # Two independent entries on each signal, regardless of the session cap.
    signal = scored.iloc[[0]].assign(pred_long=int(side == 1), pred_short=int(side == -1))
    _, trades, _ = ml.replay(prepared, signal, date.fromisoformat(DAY), mes_orb.Assumptions(.75, 2))
    actual, = trades.itertuples()
    hypothetical, = events.loc[events.available_utc.eq(due) & events.direction.eq(side)].itertuples()
    for field in ("entry_utc", "exit_utc", "entry", "exit", "reason", "fees_usd", "slippage_usd", "net_usd"):
        assert getattr(actual, field) == getattr(hypothetical, field)
    with pytest.raises(ValueError, match="causales"):
        ml.replay(prepared, scored.join(targets), date.fromisoformat(DAY), mes_orb.Assumptions(.75))


def test_net_pnl_labels_leave_ineligible_bars_unlabeled():
    prepared, scored, due = replay_data(5)
    opening, bars, identity = prepared.windows[DAY]
    prepared.windows[DAY] = opening, bars.drop(due), identity
    scored.loc[scored.index[1], "atr"] = 20.
    outside = scored.iloc[[-1]].set_axis([opening + 125 * mes_orb.MINUTE])
    matrix = pd.concat([scored, outside]).drop(columns=ml.DECISION_FIELDS)
    targets, events = ml.net_pnl_labels(prepared, matrix)
    assert targets.isna().all().all()
    assert events.status.value_counts().to_dict() == {"missing_entry_bar": 4}

    prepared.windows[DAY] = opening, bars, identity
    targets, events = ml.net_pnl_labels(prepared, matrix)
    assert targets.iloc[1:].isna().all().all()
    assert targets.iloc[0].tolist() == [0, 0]
    assert events.status.value_counts().to_dict() == {"filled": 2, "entry_risk": 2}


def test_net_pnl_labels_use_net_result_at_noon_and_allow_the_last_entry():
    prepared, scored, _ = replay_data(5)
    noon = START + macd.LIQUIDATION
    entering = START + macd.ENTRY_CUTOFF
    matrix = scored.iloc[[0]].set_axis([entering]).drop(columns=ml.DECISION_FIELDS)
    matrix["bar_open_utc"] = entering - 5 * mes_orb.MINUTE
    bars = prepared.windows[DAY][1]
    bars.loc[noon, ["open", "high", "low", "close"]] = 101.25
    bars.loc[noon + 5 * mes_orb.MINUTE, ["open", "high", "low", "close"]] = 110.
    targets, events = ml.net_pnl_labels(prepared, matrix)
    assert targets.iloc[0].tolist() == [0, 0]
    assert events.reason.tolist() == ["session_close", "session_close"]
    assert events.exit_utc.eq(noon).all()
    assert events.net_usd.iloc[0] == -.25


def test_independent_pnl_targets_include_all_evaluable_rows_per_direction():
    target = pd.DataFrame({"target_long": [0, 1, 0, 1, pd.NA],
                           "target_short": [1, 0, 0, 1, pd.NA]}, dtype="Int8")
    for direction, side in ml.SIDES.items():
        selected, binary = ml.binary_rows(target, side)
        assert selected.tolist() == [True, True, True, True, False]
        assert binary.tolist() == target[f"target_{direction}"].iloc[:4].tolist()
    prediction = pd.DataFrame({"pred_long": [0, 1, 0, 1, 1], "pred_short": [1, 0, 0, 1, 0],
                               "score_long": [.2, .8, .4, .7, .6], "score_short": [.8, .2, .3, .8, .4]})
    report = ml.classify_metrics(prediction, target)
    assert report["rows_labelable"] == 4
    assert report["true_counts"] == {"-1": 1, "0": 1, "1": 1, "BOTH": 1}
    assert report["joint"]["label_vs_decision"]["BOTH"]["CONFLICT"] == 1


@pytest.mark.parametrize("minutes_after_open", [200, 360])
def test_full_session_labels_and_replay_enter_in_the_afternoon_and_liquidate_at_1555(minutes_after_open):
    prepared, scored, _ = replay_data(5)
    duration = 5 * mes_orb.MINUTE
    due = START + minutes_after_open * mes_orb.MINUTE
    outside = START + macd.FULL_SESSION_CUTOFF + duration
    scored = scored.set_axis([due, outside])
    scored["bar_open_utc"] = scored.index - duration
    cutoff = START + macd.FULL_SESSION_LIQUIDATION
    bars = prepared.windows[DAY][1]
    bars.loc[cutoff, ["open", "high", "low", "close"]] = 101.5
    matrix = scored.drop(columns=ml.DECISION_FIELDS)
    targets, events = ml.net_pnl_labels(prepared, matrix, full_session=True)
    assert targets.loc[due].tolist() == [1, 0]
    assert targets.loc[outside].isna().all()
    assert events.exit_utc.eq(cutoff).all()
    assert events.net_usd.iloc[0] == 1.

    costs = mes_orb.Assumptions(.75, 2)
    signals, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs, full_session=True)
    assert signals.signal_utc.tolist() == [due]
    assert trades.entry_utc.tolist() == [due]
    assert trades.exit_utc.tolist() == [cutoff]
    assert trades.net_usd.tolist() == [events.net_usd.iloc[0]]
    assert ml.replay(prepared, scored, date.fromisoformat(DAY), costs)[1].empty


def test_full_session_rejects_missing_scheduled_liquidation():
    prepared, scored, _ = replay_data(5)
    opening, bars, identity = prepared.windows[DAY]
    prepared.windows[DAY] = opening, bars.drop(opening + macd.FULL_SESSION_LIQUIDATION), identity
    with pytest.raises(ValueError, match="15:55"):
        ml.net_pnl_labels(prepared, scored, full_session=True)
    with pytest.raises(ValueError, match="15:55"):
        ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75), full_session=True)


@pytest.mark.parametrize("side", [1, -1])
def test_capped_stop_recomputes_risk_and_two_r_for_labels_and_replay(side):
    from quant_trading.research import mes_ml_multiclass as multi

    prepared, scored, due = replay_data(5)
    scored = scored.iloc[:1].assign(atr=11.07, pred_long=int(side == 1), pred_short=int(side == -1))
    bars = prepared.windows[DAY][1]
    bars.loc[due, "high" if side == 1 else "low"] = 100 + side * 25
    costs = mes_orb.Assumptions(.75, 2)
    _, original, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs,
                               full_session=True, trailing_stop=True)
    assert original.empty
    _, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs,
                             full_session=True, trailing_stop=True, capped_stop=True)
    trade, = trades.itertuples()
    assert trade.initial_risk_points == 12.
    assert trade.stop == trade.entry - side * 12.
    assert trade.target == trade.entry + side * 24.
    _, events = ml.net_pnl_labels(prepared, scored, full_session=True, trailing_stop=True, capped_stop=True)
    event, = events.loc[events.direction.eq(side)].itertuples()
    assert event.net_usd == trade.net_usd and event.target == trade.target and event.stop == trade.stop
    assert multi.targets_at_2r(scored.index, events).at[due] == side


def test_capped_stop_retains_the_minimum_risk_and_rejects_future_feature_selection():
    from types import SimpleNamespace
    from quant_trading.research.run_mes_ml_stop_cap import select_features

    prepared, scored, _ = replay_data(5)
    scored["atr"] = 1.
    signals, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75),
                                   full_session=True, trailing_stop=True, capped_stop=True)
    assert signals.status.tolist() == ["entry_risk", "entry_risk"] and trades.empty
    with pytest.raises(ValueError, match="solo admite"):
        select_features(SimpleNamespace(matrix=scored))


def test_multiclass_target_requires_actual_2r_and_resolves_both_directions():
    from quant_trading.research import mes_ml_multiclass as multi

    index = grid(5)
    outcomes = [
        (("trailing_stop", 4.), ("stop", -10.)),
        (("target_touch", 20.), ("session_close", 1.)),
        (("target_touch", 20.), ("target_touch", 21.)),
        (("target_touch", 20.), ("target_touch", 20.)),
        (("target_touch", 20.), (None, None)),
    ]
    events = pd.DataFrame([
        {"available_utc": stamp, "direction": side, "reason": reason, "net_usd": pnl,
         "status": "filled" if reason else "missing_entry_bar"}
        for stamp, pair in zip(index, outcomes, strict=True)
        for side, (reason, pnl) in zip((1, -1), pair, strict=True)
    ])
    targets = multi.targets_at_2r(index, events)
    assert targets.iloc[:4].tolist() == [0, 1, -1, 0]
    assert pd.isna(targets.iloc[4])


def execution_audit_data():
    prepared, scored, due = replay_data(1)
    closes = pd.date_range(due, periods=3, freq="5min")
    prepared.indicator = pd.DataFrame({"bar_open_utc": closes - pd.Timedelta(minutes=5),
                                       "close": [100., 105., 100.]}, index=closes)
    scored = scored.iloc[[0]].assign(bar_open_utc=due - pd.Timedelta(minutes=5))
    return prepared, scored, due


def test_execution_audit_reaches_minute_target_before_later_stop():
    prepared, scored, due = execution_audit_data()
    bars = prepared.windows[DAY][1]
    bars.loc[due, "high"] = 107.
    bars.loc[due + mes_orb.MINUTE, "low"] = 95.
    costs = mes_orb.Assumptions(.75, 2)
    _, fills, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs, full_session=True,
                             trailing_stop=True, execution_audit=True)
    fill, = fills.itertuples()
    assert (fill.entry_utc, fill.exit_utc, fill.reason) == (due, due + mes_orb.MINUTE, "target_touch")
    assert fill.net_usd == 28.5 and not fill.ambiguous_intrabar


def test_execution_audit_tightens_on_the_five_minute_close_and_not_earlier():
    prepared, scored, due = execution_audit_data()
    minute = mes_orb.MINUTE
    bars = prepared.windows[DAY][1]
    bars.loc[due + minute, ["open", "low", "high", "close"]] = [100., 100., 105., 105.]
    bars.loc[due + 2 * minute, ["open", "low", "high", "close"]] = [105., 99., 105., 100.]
    bars.loc[due + 4 * minute, ["open", "low", "high", "close"]] = [100., 100., 105., 105.]
    bars.loc[due + 5 * minute, ["open", "low", "high", "close"]] = [104., 101.5, 104., 102.]
    costs = mes_orb.Assumptions(.75, 2)
    _, fills, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs, full_session=True,
                             trailing_stop=True, execution_audit=True)
    fill, = fills.itertuples()
    assert fill.trailing_stop_moves == 1
    assert fill.active_stop_at_exit == 102.
    assert fill.exit_utc == due + 6 * minute and fill.reason == "trailing_stop"
    assert fill.exit == 101.5 and fill.net_usd == 3.5


def test_execution_audit_does_not_fill_old_signal_after_an_entry_gap():
    prepared, scored, due = execution_audit_data()
    opening, bars, identity = prepared.windows[DAY]
    prepared.windows[DAY] = opening, bars.drop(due), identity
    signals, fills, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75, 2),
                                   full_session=True, trailing_stop=True, execution_audit=True)
    assert signals.status.tolist() == ["missing_entry_bar"] and fills.empty


def test_multiclass_confidence_has_one_direction_and_logs_abstention():
    from quant_trading.research import mes_ml_multiclass as multi

    raw = pd.DataFrame({"predicted_class": [1, -1, 0, -1], "confidence": [.50, .51, .95, .49]})
    scores = multi.apply_confidence(raw, .50)
    assert scores.pred_long.tolist() == [1, 0, 0, 0]
    assert scores.pred_short.tolist() == [0, 1, 0, 0]
    assert scores.confidence_rejected.tolist() == [False, False, False, True]
    prepared, scored, due = replay_data(5)
    scored = scored.iloc[[0]].assign(pred_long=0, pred_short=0, confidence_rejected=True)
    signals, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75),
                                   full_session=True, trailing_stop=True)
    assert signals.signal_utc.tolist() == [due]
    assert signals.status.tolist() == ["low_confidence"]
    assert trades.empty


def test_confidence_selection_uses_forward_predictions_and_first_eligible_trade(monkeypatch):
    from types import SimpleNamespace
    from quant_trading.research import mes_ml_multiclass as multi

    index = pd.to_datetime(["2020-01-02 15:00Z", "2021-01-04 15:00Z", "2021-01-04 15:05Z",
                            "2022-01-03 15:00Z", "2022-01-03 15:05Z"], utc=True)
    matrix = pd.DataFrame({"session": index.strftime("%Y-%m-%d"),
                           "confidence": [.9, .42, .59, .48, .57]}, index=index)
    target = pd.Series(1, index=index)
    fitted = []

    def fake_fit(past, labels):
        fitted.append(past.session.max())
        return SimpleNamespace(booster_=None)

    monkeypatch.setattr(multi, "fit", fake_fit)
    monkeypatch.setattr(multi, "infer", lambda model, forward, cutoff:
                        forward[["confidence"]].assign(predicted_class=1))
    events = pd.DataFrame({"available_utc": index, "direction": 1, "status": "filled",
                           "net_usd": [1000., -30., 20., -10., 15.]})
    result = multi.select_confidence(matrix, target, events)
    assert fitted == ["2020-01-02", "2021-01-04"]
    assert result["threshold"] == .55
    assert result["trials"][0]["net_usd"] == -40.
    assert result["trials"][3]["net_usd"] == 35.


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("exit_kind", ["retracement", "gap", "target"])
def test_trailing_stop_moves_twice_after_close_and_matches_labels(side, exit_kind):
    import json

    prepared, scored, due = replay_data(5)
    duration = 5 * mes_orb.MINUTE
    bars = prepared.windows[DAY][1]
    # Both tightening bars trade beyond the new stop before the close confirms it.
    prices = [(0, 4., -1., 3.5), (3.5, 5.75, 1., 5.5), (4.5, 5., 3., 4.25)]
    prices.append({
        "retracement": (3.5, 4., 2., 3.),
        "gap": (1., 2., .5, 1.5),
        "target": (4.25, 7., 3.5, 6.75),
    }[exit_kind])
    for offset, (opening, high, low, close) in enumerate(prices):
        extreme_a, extreme_b = 100 + side * high, 100 + side * low
        bars.loc[due + offset * duration, ["open", "high", "low", "close"]] = (
            100 + side * opening, max(extreme_a, extreme_b), min(extreme_a, extreme_b), 100 + side * close,
        )
    scored = scored.iloc[[0]].assign(pred_long=int(side == 1), pred_short=int(side == -1))
    costs = mes_orb.Assumptions(.75, 2)
    _, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs, full_session=True, trailing_stop=True)
    trade, = trades.itertuples()
    assert trade.stop == 100 - side * 2.5
    assert trade.active_stop_at_exit == 100 + side * 2.5
    assert trade.trailing_stop_moves == 2
    assert json.loads(trade.trailing_stop_history) == [
        [(due + duration).isoformat(), 100 + side * .5],
        [(due + 2 * duration).isoformat(), 100 + side * 2.5],
    ]
    assert trade.exit_utc == due + (3 if exit_kind == "gap" else 4) * duration
    assert trade.reason == ("target_touch" if exit_kind == "target" else "trailing_stop")
    assert trade.net_usd == {"retracement": 6., "gap": -1.5, "target": 28.5}[exit_kind]

    targets, events = ml.net_pnl_labels(prepared, scored, full_session=True, trailing_stop=True)
    historical, = events.loc[events.direction.eq(side)].itertuples()
    assert historical.trailing_stop_history == trade.trailing_stop_history
    assert historical.net_usd == trade.net_usd
    target_column = "target_long" if side == 1 else "target_short"
    assert targets.at[due, target_column] == int(trade.net_usd > 0)


@pytest.mark.parametrize("flags,sign,expected", [
    ((1, 0), 1., "filled"), ((1, 0), 0., "filled"), ((1, 0), -1., ml.COMBINED_REJECTION),
    ((0, 1), -1., "filled"), ((0, 1), 0., "filled"), ((0, 1), 1., ml.COMBINED_REJECTION),
    ((1, 1), 1., "conflict"), ((1, 1), 0., "conflict"),
    ((0, 0), -1., "neutral"), ((0, 0), 0., "neutral"),
])
def test_combined_indicator_uses_sign_only_with_exactly_one_positive_model(flags, sign, expected):
    prepared, scored, due = replay_data(5)
    first = scored.iloc[:1].copy()
    first.loc[:, ["pred_long", "pred_short"]] = flags
    first.loc[:, ml.FEATURE_COLUMNS] = [2. * sign, 10. * sign, -5. * sign]
    signals, trades, _ = ml.replay(prepared, first, date.fromisoformat(DAY), mes_orb.Assumptions(.75, 2), combined=True)
    assert signals.combined_indicator.tolist() == [3. * sign]
    assert signals.status.tolist() == [expected]
    if expected == "filled":
        trade, = trades.itertuples()
        assert trade.entry_utc == due and trade.direction == flags[0] - flags[1]
        assert trade.combined_indicator == 3. * sign
    else:
        assert trades.empty


def test_combined_rejection_leaves_daily_slot_for_the_next_eligible_signal():
    prepared, scored, due = replay_data(5)
    scored.loc[:, ml.FEATURE_COLUMNS] = [-1., 0., 0.]
    signals, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75), combined=True)
    assert signals.status.tolist() == [ml.COMBINED_REJECTION, "filled"]
    assert trades.entry_utc.tolist() == [due + 5 * mes_orb.MINUTE]
    assert trades.direction.tolist() == [-1]


@pytest.mark.parametrize("minutes", [1, 5])
@pytest.mark.parametrize("event", ["stop", "target_touch", "session_close"])
def test_existing_replay_uses_open_slippage_stop_target_and_ignores_opposite_predictions(minutes, event):
    prepared, scored, due = replay_data(minutes)
    bars = prepared.windows[DAY][1]
    if event != "session_close":
        bars.loc[due, "high"] = 107.
    if event == "stop":
        bars.loc[due, "low"] = 96.
    costs = mes_orb.Assumptions(.75, 2)
    signals, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs)
    trade, = trades.itertuples()
    assert (trade.entry_utc, trade.entry, trade.stop, trade.target) == (due, 100.5, 97.5, 106.5)
    assert trade.reason == event and trade.fees_usd == 1.5
    if event == "stop":
        assert trade.ambiguous_intrabar and trade.exit == 97. and trade.net_usd == -19.
    elif event == "target_touch":
        assert trade.exit == 106.5 and trade.net_usd == 28.5 and trade.slippage_usd == 2.5
    else:
        assert trade.exit_utc == START + 150 * mes_orb.MINUTE
        assert signals.iloc[1].status == "position_open"
    with pytest.raises(ValueError, match="causales"):
        ml.replay(prepared, scored.assign(target=1), date.fromisoformat(DAY), costs)


def test_missing_open_cancels_stale_order_and_conflict_cannot_enter():
    prepared, scored, due = replay_data(5)
    opening, bars, identity = prepared.windows[DAY]
    prepared.windows[DAY] = opening, bars.drop(due), identity
    scored.loc[scored.index[1], "pred_long"] = 1
    signals, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75))
    assert signals.status.tolist() == ["missing_entry_bar", "conflict"] and trades.empty


def test_configurable_daily_limit_preserves_single_position():
    prepared, scored, due = replay_data(5)
    bars = prepared.windows[DAY][1]
    bars.loc[due, "high"] = 107.
    bars.loc[due + 5 * mes_orb.MINUTE, "low"] = 93.
    _, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75, 2), max_entries=2)
    assert trades.direction.tolist() == [1, -1]
    assert trades.entry_utc.iloc[1] >= trades.exit_utc.iloc[0]


def test_unlimited_entries_require_a_new_signal_and_a_flat_position():
    prepared, scored, due = replay_data(5)
    duration = 5 * mes_orb.MINUTE
    stamps = pd.date_range(due, periods=4, freq=duration)
    scored = scored.iloc[[0, 1, 1, 0]].set_axis(stamps)
    scored["bar_open_utc"] = stamps - duration
    bars = prepared.windows[DAY][1]
    bars.loc[stamps[1], "high"] = 107.
    bars.loc[stamps[2], "low"] = 93.
    bars.loc[stamps[3], "high"] = 107.
    costs = mes_orb.Assumptions(.75, 2)

    signals, trades, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs,
                                   max_entries=None, full_session=True, trailing_stop=True)
    assert signals.status.tolist() == ["filled", "position_open", "filled", "filled"]
    assert trades.entry_utc.tolist() == stamps[[0, 2, 3]].tolist()
    assert trades.direction.tolist() == [1, -1, 1]
    assert (trades.entry_utc.iloc[1:].reset_index(drop=True) >=
            trades.exit_utc.iloc[:-1].reset_index(drop=True)).all()

    _, original, _ = ml.replay(prepared, scored, date.fromisoformat(DAY), costs,
                               full_session=True, trailing_stop=True)
    pd.testing.assert_frame_equal(original, trades.iloc[:1])


def test_reserved_period_rejected_before_loading_bars(monkeypatch):
    runner = training_deps()
    monkeypatch.setitem(runner.PARTITIONS, "diagnostic", ("2024-01-01", "2026-01-02"))
    with pytest.raises(ValueError, match="2026"):
        runner.prepare_phase("diagnostic", 5, None, None, None)


def test_financial_summary_supports_no_directional_trades():
    runner = training_deps()
    prepared, scored, _ = replay_data(5)
    scored = scored.assign(pred_long=0, pred_short=0)
    signals, trades, equity = ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75))
    assert trades.empty
    metrics = runner.finance(trades, equity, signals, date.fromisoformat(DAY), date(2024, 1, 3), 1)
    assert metrics["trades"] == metrics["net_profit_usd"] == metrics["accepted_entries"] == 0
    assert metrics["top_winners_usd"] == {"5": 0., "10": 0.}


def test_label_and_prediction_markers_have_independent_visibility_and_timestamps():
    subplots = pytest.importorskip("plotly.subplots")
    pytest.importorskip("streamlit")
    dashboard = run_path(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py"))
    _, scored, due = replay_data(5)
    candles = scored.rename_axis("available_utc").reset_index().assign(target=[1, -1], high=101., low=99.)
    signals = pd.DataFrame({"signal_utc": [due], "status": ["filled"]})
    figure = subplots.make_subplots(rows=3, cols=1)
    dashboard["ml_prediction_layers"](figure, candles, signals,
                                      {"target_long": True, "target_short": False,
                                       "prediction_long": False, "prediction_short": True})
    traces = {row.name: row for row in figure.data}
    assert set(traces) == {"Target LONG retrospectivo", "Predicción SHORT", "Score SHORT"}
    assert pd.Timestamp(traces["Target LONG retrospectivo"].x[0]) == pd.Timestamp(f"{DAY} 09:55")
    assert pd.Timestamp(traces["Predicción SHORT"].x[0]) == pd.Timestamp(f"{DAY} 10:05")


def test_immutable_bundle_and_catalog_registration(tmp_path):
    runner = training_deps()
    from quant_trading.research.catalog import Catalog
    from quant_trading.research.run_mes_orb import publish_run

    folder = tmp_path / "models" / "test"
    runner.publish_bundle(folder, "training", ["payload"], lambda directory: (directory / "payload").write_text("first"))
    runner.publish_bundle(folder, "training", ["payload"], lambda directory: pytest.fail("overwrite"))
    assert (folder / "payload").read_text() == "first"
    (folder / "payload").write_text("mutated")
    with pytest.raises(ValueError, match="manifiesto"):
        runner.verify_bundle(folder, "training", ["payload"])
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    experiment = runner.experiment_id(catalog, ml.STRATEGY)
    assert runner.experiment_id(catalog, ml.STRATEGY) == experiment
    prepared, scored, _ = replay_data(5)
    signals, trades, equity = ml.replay(prepared, scored, date.fromisoformat(DAY), mes_orb.Assumptions(.75))
    path = publish_run(tmp_path / "run", {"experiment": ml.STRATEGY}, {"trades": len(trades)}, signals, trades, equity)
    assert runner.in_catalog(catalog, path, experiment, tmp_path, "diagnostic", False, True)["status"] == "completed"
