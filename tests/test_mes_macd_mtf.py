from collections import Counter
from datetime import date
import json
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("exchange_calendars")

from quant_trading.research import mes_fvab, mes_macd_mtf as macd, mes_orb


START = pd.Timestamp("2024-10-07T13:30Z")
M = mes_orb.MINUTE
IDENTITY = dict(publisher_id=1, instrument_id=42, contract_symbol=None)
FIELDS = ["open", "high", "low", "close"]


def minutes(start=START, price=100.):
    return pd.DataFrame(dict(open=price, high=price + 1, low=price - 1, close=price, volume=8),
                        index=pd.date_range(start, periods=390, freq="min"))


def snapshot(raw, instrument=42):
    frame = raw.rename_axis("bar_start_utc").reset_index()
    return frame.assign(bar_start_ny=frame.bar_start_utc.dt.tz_convert(mes_orb.NY), publisher_id=1,
                        instrument_id=instrument, contract_symbol=None)


def test_macd_uses_two_emas_and_nine_value_sma_and_wilder_atr():
    close = [100 + n / 2 if n < 19 else 110 - (n - 19) for n in range(32)]
    raw = pd.DataFrame({"close": close, "high": [p + 1 for p in close], "low": [p - 2 for p in close]})
    result = macd.indicators(raw)
    for span, field in ((12, "ema_fast"), (26, "ema_slow")):
        previous = close[0]
        values = []
        for price in close:
            previous += (price - previous) * (2 / (span + 1))
            values.append(previous)
        assert result[field].tolist() == pytest.approx(values)
    assert result.macd.tolist() == pytest.approx((result.ema_fast - result.ema_slow).tolist())
    assert result.signal.iloc[:8].isna().all()
    for n in range(8, len(close)):
        smoothed = sum(result.macd.iloc[n - 8:n + 1]) / 9
        assert result.signal.iloc[n] == pytest.approx(smoothed)
        assert result.histogram.iloc[n] == pytest.approx(result.macd.iloc[n] - smoothed)
    assert result.atr.iloc[:13].isna().all()
    assert result.atr.iloc[13] == pytest.approx(3)
    altered = raw.copy()
    altered.loc[14, "high"] = 109
    assert macd.indicators(altered).atr.iloc[14] == pytest.approx((13 * 3 + 4) / 14)


def test_histogram_equality_zero_and_direction():
    values = pd.Series([float("nan"), 1., 2., 2., 1., 0., -1., -.5, -.5, 0., 1.])
    colors = macd.histogram_states(values)
    assert colors.iloc[0] is pd.NA or pd.isna(colors.iloc[0])
    assert colors.iloc[1:].tolist() == [
        "YELLOW", "AQUA", "YELLOW", "BLUE", "RED", "RED", "MAROON", "YELLOW", "MAROON", "AQUA",
    ]


def test_crosses_match_signed_line_crossings_and_include_previous_equality():
    close = [100.] * 15 + [105.] * 10 + [90.] * 12 + [120.] * 15
    result = macd.indicators(pd.DataFrame({"close": close, "high": close, "low": close}))
    assert result.cross.iloc[15] == 1
    assert (result.cross.iloc[:15] == 0).all()
    assert -1 in result.cross.tolist()
    for n in range(1, len(result)):
        earlier, current = result.iloc[n - 1], result.iloc[n]
        expected = 1 if earlier.macd <= earlier.signal and current.macd > current.signal else (
            -1 if earlier.macd >= earlier.signal and current.macd < current.signal else 0
        )
        assert current.cross == expected
        if expected:
            assert current.histogram_state == ("AQUA" if expected == 1 else "RED")


@pytest.mark.parametrize("timeframe", [1, 5, 7])
def test_aggregation_uses_only_closed_aligned_bars(timeframe):
    raw = minutes().iloc[:2 * timeframe]
    raw.loc[START + (2 * timeframe - 1) * M, "high"] = 120.
    partial = macd.complete_bars(raw.iloc[:-1], START, timeframe)
    full = macd.complete_bars(raw, START, timeframe)
    assert partial.index.tolist() == [START + timeframe * M]
    pd.testing.assert_frame_equal(partial, full.iloc[:1])
    assert full.high.iloc[1] == 120
    assert full.volume.tolist() == [8 * timeframe] * 2
    gap = macd.complete_bars(raw.drop(raw.index[0]), START, timeframe)
    assert gap.index.tolist() == [START + 2 * timeframe * M]


def test_indicator_prefix_is_independent_of_later_input():
    raw = minutes()
    raw.loc[START + 75 * M:, ["high", "close"]] = 110.
    first = macd.indicators(macd.complete_bars(raw.iloc[:74], START, 5))
    full = macd.indicators(macd.complete_bars(raw, START, 5))
    pd.testing.assert_frame_equal(first, full.loc[first.index])


def test_contract_reset_mixed_session_and_intraday_gap():
    d1 = snapshot(minutes(START, 100), 42)
    d2 = snapshot(minutes(START + pd.Timedelta(days=1), 120), 43)
    d3 = snapshot(minutes(START + pd.Timedelta(days=2), 121), 43)
    d3 = d3.drop(d3.index[6])
    d4 = snapshot(minutes(START + pd.Timedelta(days=3), 140), 44)
    d4.loc[d4.index[240:], "instrument_id"] = 45
    prepared = macd.prepare(pd.concat([d1, d2, d3, d4]), date(2024, 10, 7), date(2024, 10, 7),
                            date(2024, 10, 11), 5)
    indicator = prepared.indicator
    first_d1 = indicator[indicator.session.eq("2024-10-07")].iloc[0]
    first_d2 = indicator[indicator.session.eq("2024-10-08")].iloc[0]
    day3 = indicator[indicator.session.eq("2024-10-09")]
    assert first_d2.segment != first_d1.segment
    assert first_d2.macd == 0 and pd.isna(first_d2.atr)
    assert first_d2.ema_fast == first_d2.ema_slow == 120
    assert day3.segment.iloc[0] == first_d2.segment and day3.segment.iloc[1] != first_d2.segment
    assert day3.macd.iloc[1] == 0 and pd.isna(day3.atr.iloc[1])
    assert prepared.sessions[-1]["issue"] == "intraday_rollover"


def crossings(*rows):
    return pd.DataFrame([
        dict(bar_open_utc=stamp - 5 * M, cross=side, close=100., macd=float(side), signal=0., histogram=float(side),
             histogram_state="AQUA" if side == 1 else "RED", atr=atr)
        for stamp, side, atr in rows
    ], index=[row[0] for row in rows])


def order_replay(raw, side, atr=2.1, ticks=2, additional=(), colored=True):
    cross = crossings((START + 30 * M, side, atr), *additional)
    policy = macd.Policy(START, cross, colored)
    return mes_fvab.simulate_session(raw, START, IDENTITY, mes_orb.Assumptions(.75, ticks),
                                    100000., 100000., Counter(), policy=policy)


@pytest.mark.parametrize("side", [-1, 1])
def test_entry_at_first_open_stop_atr_rounding_and_ambiguous_stop_first(side):
    raw = minutes()
    raw.iloc[30, :4] = [100., 108., 92., 100.]
    signals, trades, *_ = order_replay(raw, side)
    signal, = signals
    trade, = trades
    assert signal["signal_utc"] == trade["entry_utc"] == START + 30 * M
    assert signal["indicator_open_utc"] == START + 25 * M
    assert trade["entry"] == 100 + side * .5
    assert signal["estimated_risk_points"] == trade["initial_risk_points"] == 3.25
    assert trade["stop"] == 100 - side * 2.75
    assert trade["target"] == 100 + side * 7
    assert trade["reason"] == "stop" and trade["ambiguous_intrabar"]
    assert trade["exit"] == trade["stop"] - side * .5
    assert trade["mfe_points"] == 0
    assert trade["slippage_usd"] == 5 and trade["net_usd"] == -20.25


@pytest.mark.parametrize("side", [-1, 1])
def test_target_at_two_r_respects_limit_and_entry_slippage(side):
    raw = minutes()
    raw.iloc[31, :4] = [100., 108., 100., 100.] if side == 1 else [100., 100., 92., 100.]
    _, trades, *_ = order_replay(raw, side)
    trade, = trades
    assert trade["reason"] == "target_touch"
    assert trade["exit"] == trade["target"] == 100 + side * 7
    assert trade["slippage_usd"] == 2.5 and trade["net_usd"] == 31.


@pytest.mark.parametrize("side", [-1, 1])
def test_opposite_cross_exits_at_next_open_and_ignores_following_extremes(side):
    raw = minutes()
    raw.iloc[35, :4] = [100.25, 108., 92., 100.]
    stamp = START + 35 * M
    _, trades, *_ = order_replay(raw, side, additional=((stamp, -side, 2.1),))
    trade, = trades
    assert trade["reason"] == macd.CROSS_EXIT and trade["exit_utc"] == trade["exit_signal_utc"] == stamp
    assert trade["exit"] == 100.25 - side * .5
    assert trade["mfe_points"] <= 1


@pytest.mark.parametrize("side", [-1, 1])
def test_gap_through_stop_uses_first_open_and_adverse_slippage(side):
    raw = minutes()
    opening = 100 - 4 * side
    raw.iloc[32, :4] = [opening, opening, opening, opening]
    raw = raw.drop(raw.index[31])
    _, trades, *_ = order_replay(raw, side)
    trade, = trades
    assert trade["reason"] == "stop" and trade["exit_utc"] == START + 32 * M
    assert trade["exit"] == opening - side * .50


@pytest.mark.parametrize("atr,status", [(float("nan"), "atr_warmup"), (1., "entry_risk"),
                                        (1.3, "filled"), (8., "filled"), (8.1, "entry_risk")])
def test_preorder_bounds_and_minute_of_fill(atr, status):
    signals, trades, *_ = order_replay(minutes(), 1, atr)
    assert [signal["status"] for signal in signals] == [status]
    assert bool(trades) == (status == "filled")


def test_cross_seen_once_and_missing_entry_is_cancelled():
    raw = minutes()
    raw = raw.drop(raw.index[30])
    signals, trades, *_ = order_replay(raw, 1)
    assert [signal["status"] for signal in signals] == ["missing_entry_bar"] and not trades
    signals, trades, *_ = order_replay(minutes(), 1, additional=((START + 35 * M, 1, 2.1),))
    assert len(signals) == len(trades) == 1
    assert trades[0]["exit_utc"] == START + 150 * M


@pytest.mark.parametrize("side", [1, -1])
def test_zero_line_rejects_opposite_sign_and_zero_leaves_session_slot_and_preserves_exit(side):
    entry = START + 40 * M
    exit_at = entry + 5 * M
    crosses = crossings((START + 30 * M, side, 2.1), (START + 35 * M, side, 2.1),
                        (entry, side, 2.1), (exit_at, -side, 2.1))
    crosses["macd"] = [-2. * side, 0., 2. * side, 1. * side]
    policy = macd.Policy(START, crosses, False, zero_line=True)
    signals, trades, *_ = mes_fvab.simulate_session(
        minutes(), START, IDENTITY, mes_orb.Assumptions(.75), 100000., 100000., Counter(), policy=policy,
    )
    assert [signal["status"] for signal in signals] == [macd.ZERO_FILTER, macd.ZERO_FILTER, "filled"]
    trade, = trades
    assert trade["direction"] == side and trade["entry_utc"] == entry
    assert trade["reason"] == macd.CROSS_EXIT and trade["exit_utc"] == exit_at


@pytest.mark.parametrize("side", [-1, 1])
def test_five_minute_execution_uses_only_the_aggregate_ohlc(side):
    raw = minutes()
    raw.iloc[30, :4] = [100., 108., 100., 100.] if side == 1 else [100., 100., 92., 100.]
    raw.iloc[34, :4] = [100., 100., 92., 100.] if side == 1 else [100., 108., 100., 100.]
    day = START.tz_convert(mes_orb.NY).date()
    next_day = date(2024, 10, 8)
    stamp = START + 30 * M
    for execution, reason, elapsed in ((1, "target_touch", M), (5, "stop", 5 * M)):
        prepared = macd.prepare(snapshot(raw), day, day, next_day, 5, execution_minutes=execution)
        prepared.indicator = crossings((stamp, side, 2.1)).assign(session=day.isoformat())
        _, trades, equity = macd.replay(prepared, day, mes_orb.Assumptions(.75, 2), colored=False)
        trade = trades.iloc[0]
        assert len(trades) == 1
        assert trade.entry_utc == stamp
        assert trade.entry == 100. + side * .5
        assert trade.reason == reason and trade.exit_utc == stamp + elapsed
        assert bool(trade.ambiguous_intrabar) == (execution == 5)
        assert stamp + elapsed in equity.timestamp_utc.tolist()


def test_five_minute_execution_does_not_fill_on_an_incomplete_bar():
    raw = minutes().drop(START + 32 * M)
    day = START.tz_convert(mes_orb.NY).date()
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 5, execution_minutes=5)
    stamp = START + 30 * M
    prepared.indicator = crossings((stamp, 1, 2.1)).assign(session=day.isoformat())
    signals, trades, _ = macd.replay(prepared, day, mes_orb.Assumptions(.75), colored=False)
    assert trades.empty
    assert signals.status.tolist() == ["missing_entry_bar"]


@pytest.mark.parametrize("reason,elapsed", [(macd.CROSS_EXIT, 5), ("critical_gap", 10), ("session_close", 120)])
def test_five_minute_market_exits_use_the_eligible_open(reason, elapsed):
    raw = minutes()
    day = START.tz_convert(mes_orb.NY).date()
    entry = START + 30 * M
    exit_at = entry + elapsed * M
    rows = [(entry, 1, 2.1)]
    raw.loc[exit_at, FIELDS] = [100.25, 108., 92., 100.]
    if reason == macd.CROSS_EXIT:
        rows.append((exit_at, -1, 2.1))
    if reason == "critical_gap":
        raw = raw.drop(entry + 7 * M)
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 5, execution_minutes=5)
    prepared.indicator = crossings(*rows).assign(session=day.isoformat())
    _, trades, _ = macd.replay(prepared, day, mes_orb.Assumptions(.75, 2), colored=False)
    trade = trades.iloc[0]
    assert trade.reason == reason and trade.exit_utc == exit_at
    assert trade.exit == 100.25 - .5
    assert trade.mfe_points <= 1 and trade.mae_points <= 2


@pytest.mark.parametrize("side", [1, -1])
def test_momentum_confirmations_require_consecutive_closed_bars_strictly_on_one_side(side):
    index = [START + n * M for n in (0, 1, 2, 3, 5, 6, 7, 8, 9, 10)]
    bars = pd.DataFrame({"histogram": side * pd.Series([3., 2., 1., 1., 3., 2., 1., 0., -1., -2.]).to_numpy(),
                         "segment": [0] * 6 + [1] * 4}, index=index)
    assert macd.momentum_confirmations(bars.iloc[:2], M) == {}
    assert macd.momentum_confirmations(bars.iloc[:3], M) == {START + 2 * M: side}
    assert macd.momentum_confirmations(bars, M) == {START + 2 * M: side}


@pytest.mark.parametrize("timeframe", [1, 5])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("scenario", ["armed", "arm_at_open", "same_close", "unarmed", "late_touch", "stop_at_open",
                                      "target_at_open", "ambiguous_before_arm", "opposite_cross"])
def test_momentum_replay_is_causal_and_existing_protection_keeps_priority(timeframe, side, scenario):
    raw = minutes()
    day = START.tz_convert(mes_orb.NY).date()
    step = timeframe * M
    entry = START + 30 * M
    confirm = entry + 3 * step
    favorable = "high" if side == 1 else "low"
    adverse = "low" if side == 1 else "high"
    if scenario in {"armed", "stop_at_open", "target_at_open", "ambiguous_before_arm", "opposite_cross"}:
        raw.loc[entry + 2 * step - M, favorable] = 100. + side * 3.5
    if scenario == "arm_at_open":
        raw.loc[entry + step, FIELDS] = 100. + side * 3.5
    if scenario == "same_close":
        raw.loc[confirm - M, favorable] = 100. + side * 3.5
    if scenario == "late_touch":
        raw.loc[confirm + step - M, favorable] = 100. + side * 3.5
    if scenario == "ambiguous_before_arm":
        raw.loc[entry + 2 * step - M, adverse] = 100. - side * 4
    if scenario in {"stop_at_open", "target_at_open"}:
        price = 100. + side * (7 if scenario == "target_at_open" else -4)
        raw.loc[confirm, FIELDS] = price
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), timeframe, execution_minutes=timeframe)
    indicator = crossings((entry, side, 2.0))
    indicator.loc[entry, "bar_open_utc"] = entry - step
    prepared.indicator = indicator.reindex([entry + n * step for n in range(5)]).assign(
        histogram=[side * value for value in (1., 3., 2., 1., 2.)],
        cross=[side, 0, 0, 0, 0], segment=0, session=day.isoformat(),
    )
    if scenario == "opposite_cross":
        prepared.indicator.loc[confirm, ["histogram", "cross"]] = [-side, -side]
    assumptions = mes_orb.Assumptions(.75, 2)
    _, baseline, _ = macd.replay(prepared, day, assumptions, colored=False)
    _, variant, _ = macd.replay(prepared, day, assumptions, colored=False, momentum_exit=True)
    trade = variant.iloc[0]
    assert len(baseline) == len(variant) == 1 and trade.entry_utc == entry
    armed_offsets = {"armed": 2, "arm_at_open": 1, "same_close": 3}
    if scenario in armed_offsets:
        assert trade.reason == macd.MOMENTUM_EXIT
        assert trade.momentum_armed_utc == entry + armed_offsets[scenario] * step
        assert trade.momentum_signal_utc == trade.exit_utc == confirm
        assert trade.exit == 100. - side * .5
        assert trade.mfe_r == pytest.approx(1.)
    else:
        expected = baseline.iloc[0]
        assert (trade.reason, trade.exit, trade.exit_utc) == (expected.reason, expected.exit, expected.exit_utc)
        if scenario == "late_touch":
            assert trade.momentum_armed_utc == confirm + step and pd.isna(trade.momentum_signal_utc)
        if scenario in {"unarmed", "ambiguous_before_arm"}:
            assert pd.isna(trade.momentum_armed_utc) and pd.isna(trade.momentum_signal_utc)
        if scenario == "opposite_cross":
            assert trade.reason == macd.CROSS_EXIT and trade.exit_utc == confirm


@pytest.fixture
def synthetic_macd(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from quant_trading.research import run_mes_macd_mtf
    from quant_trading.research.catalog import Catalog

    raw = minutes()
    raw.loc[START + 70 * M:, FIELDS] += 2
    frame = snapshot(raw)
    monkeypatch.setattr(run_mes_macd_mtf.databento_mes, "load_mes_bars", lambda *args, **kwargs: frame)
    dataset = tmp_path / "snapshot"
    dataset.mkdir()
    query = dict(dataset="GLBX.MDP3", schema="ohlcv-1m", symbols=["MES.n.0"],
                 start=(START - 2 * pd.Timedelta(days=1)).value, end=(START + 2 * pd.Timedelta(days=1)).value)
    (dataset / "quality.json").write_text(json.dumps({"inventory": {"query": query}, "price_adjustment": "none"}))
    catalog = Catalog(tmp_path / "research.sqlite3")
    paths = list(run_mes_macd_mtf.run("2024-10-07", "2024-10-08", dataset, tmp_path / "first", catalog,
                                     period="integration", ticks=(2,)))
    return catalog, dataset, paths, frame


def test_macd_catalog_pair_and_reproducible_manifest(synthetic_macd, tmp_path):
    from quant_trading.research import run_mes_macd_mtf
    from quant_trading.research.catalog import file_hash

    catalog, dataset, paths, _ = synthetic_macd
    copies = list(run_mes_macd_mtf.run("2024-10-07", "2024-10-08", dataset, tmp_path / "replay", catalog,
                                      period="integration", ticks=(2,)))
    for first, second in zip(paths, copies, strict=True):
        assert first.name == second.name
        assert {p.name: file_hash(p) for p in first.iterdir()} == {p.name: file_hash(p) for p in second.iterdir()}
    base, main = paths
    assert file_hash(base / "trades.csv") == file_hash(main / "trades.csv")
    runs = {run["name"]: run for run in catalog.runs()}
    assert runs[macd.STRATEGY]["config"]["control_run_id"] == base.name
    assert runs[macd.STRATEGY]["metrics"]["trades"] == 1
    assert runs[macd.STRATEGY]["metrics"]["paired_comparison"]["net_delta_usd"] == 0
    assert (main / "paired_sessions.csv").is_file()


def test_macd_dashboard_shows_histogram_lines_cross_and_protection(synthetic_macd, monkeypatch):
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from quant_trading.research import dashboard_data

    catalog, _, _, raw = synthetic_macd
    monkeypatch.setenv("QUANT_CATALOG", str(catalog.path))
    monkeypatch.setattr(dashboard_data, "load_mes_bars",
                        lambda start, end, **_: raw.loc[raw.bar_start_utc.between(start, end, inclusive="left")])
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    app.checkbox(key="positive_runs_only").uncheck().run()
    assert not app.exception and any("Cruces detectados" == metric.label for metric in app.metric)
    app.sidebar.radio[0].set_value("Velas").run()
    assert not app.exception and not app.warning
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    plots = {trace.get("name"): trace for trace in spec["data"]}
    assert {"MACD", "Signal SMA 9", "Histograma MACD", "Cruce alcista", "Cruce bajista",
            "Entrada LONG", "Stop ATR", "Objetivo 2R", "Fill de salida"} <= plots.keys()
    assert plots["Histograma MACD"]["yaxis"] == "y3"
    assert "USD netos" in plots["Fill de salida"]["text"][0]
    run = next(item for item in catalog.runs() if item["name"] == macd.STRATEGY)
    trade = dashboard_data.read_table(run, "trades.csv", ("indicator_open_utc", "signal_utc", "entry_utc")).iloc[0]
    indicator = dashboard_data.read_macd_indicator(run)
    signal = indicator.loc[indicator.available_utc.eq(trade.signal_utc)].iloc[0]
    candle_open = trade.indicator_open_utc.tz_convert(mes_orb.NY).tz_localize(None)
    fill = trade.entry_utc.tz_convert(mes_orb.NY).tz_localize(None)
    confirmation = trade.signal_utc.tz_convert(mes_orb.NY).tz_localize(None)
    interval = f"{candle_open:%H:%M}–{confirmation:%H:%M}"
    assert trade.signal_utc - trade.indicator_open_utc == 5 * M
    assert confirmation in pd.to_datetime(plots["Histograma MACD"]["x"])
    assert plots["MACD"]["line"]["shape"] == "hv"
    assert pd.to_datetime(plots["Cruce alcista"]["x"]).tolist() == [confirmation]
    assert plots["Cruce alcista"]["y"] == [pytest.approx(signal.signal)]
    assert plots["Cruce alcista"]["customdata"] == [interval]
    assert pd.to_datetime(plots["Entrada LONG"]["x"]).tolist() == [fill]
    assert pd.to_datetime(plots["Delta estimado"]["x"]).to_series().diff().dropna().eq(M).all()

    next(widget for widget in app.radio if widget.label == "Velas de precio").set_value(5).run()
    assert not app.exception and not app.warning
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    plots = {trace.get("name"): trace for trace in spec["data"]}
    assert candle_open in pd.to_datetime(plots["Histograma MACD"]["x"])
    assert pd.to_datetime(plots["Cruce alcista"]["x"]).tolist() == [candle_open]
    assert plots["Cruce alcista"]["customdata"] == [interval]
    assert pd.to_datetime(plots["Entrada LONG"]["x"]).tolist() == [fill]
    volume = plots["Delta estimado"]
    stamps = pd.to_datetime(volume["x"])
    assert stamps.to_series().diff().dropna().eq(5 * M).all()
    assert volume["customdata"][stamps.get_loc(candle_open)] == signal.volume

    app.radio(key="candle_view_mode").set_value("Sesión completa").run()
    assert not app.exception and not app.warning
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    session_plots = {trace.get("name"): trace for trace in spec["data"]}
    stamps = pd.to_datetime(session_plots["Delta estimado"]["x"])
    assert len(stamps) == 390
    assert stamps[0].strftime("%H:%M") == "09:30" and stamps[-1].strftime("%H:%M") == "15:59"
    assert pd.to_datetime(session_plots["Entrada LONG"]["x"]).tolist() == [fill]
    assert "MACD" in session_plots


def test_single_timeframe_base_catalog_and_five_minute_dashboard(synthetic_macd, tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from quant_trading.research import run_mes_macd_mtf
    from quant_trading.research.catalog import Catalog

    _, dataset, _, _ = synthetic_macd
    catalog = Catalog(tmp_path / "base.sqlite3")
    paths = [path for timeframe in (1, 5) for path in run_mes_macd_mtf.run(
        "2024-10-07", "2024-10-08", dataset, tmp_path / "single", catalog,
        period="integration", timeframe=timeframe, base_only=True,
    )]
    assert len({path.name for path in paths}) == 6
    assert [entry["name"] for entry in catalog.experiments()] == [macd.BASE]
    by_scenario = {}
    for run in catalog.runs():
        config = run["config"]
        rules = config["rules"]
        assert rules["execution_mode"] == "single_timeframe" and not rules["histogram_filter"]
        assert rules["indicator_minutes"] == rules["execution_minutes"]
        by_scenario[rules["execution_minutes"], config["assumptions"]["slippage_ticks"]] = run["id"]
    assert by_scenario.keys() == {(timeframe, ticks) for timeframe in (1, 5) for ticks in (0, 1, 2)}

    monkeypatch.setenv("QUANT_CATALOG", str(catalog.path))
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    app.checkbox(key="positive_runs_only").uncheck().run()
    app.sidebar.radio[0].set_value("Velas").run()
    assert any("5 min · 2 ticks/lado" in option for option in app.selectbox[0].options)
    app.selectbox[0].set_value(by_scenario[1, 2]).run()
    assert app.selectbox[0].value == by_scenario[1, 2]
    app.selectbox[0].set_value(by_scenario[5, 2]).run()
    assert app.selectbox[0].value == by_scenario[5, 2]
    assert not app.exception and not app.warning
    assert not any(widget.label == "Velas de precio" for widget in app.radio)
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    plots = {trace.get("name"): trace for trace in spec["data"]}
    stamps = pd.to_datetime(plots["Delta estimado"]["x"])
    assert len(stamps) > 1 and stamps.to_series().diff().dropna().eq(5 * M).all()
    assert plots["Cruce alcista"]["x"] == plots["Entrada LONG"]["x"]

    app.radio(key="candle_view_mode").set_value("Sesión completa").run()
    assert not app.exception and not app.warning
    assert app.selectbox(key="candle_session_date").value == date(2024, 10, 7)
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    session_plots = {trace.get("name"): trace for trace in spec["data"]}
    stamps = pd.to_datetime(session_plots["Delta estimado"]["x"])
    assert len(stamps) == 78
    assert stamps[0].strftime("%H:%M") == "09:30" and stamps[-1].strftime("%H:%M") == "15:55"
    assert session_plots["Entrada LONG"]["x"] == plots["Entrada LONG"]["x"]
    assert session_plots["Fill de salida"]["x"] == plots["Fill de salida"]["x"]
    assert "MACD" in session_plots
    assert len(app.dataframe[0].value) == 1

    from quant_trading.research.dashboard_data import read_macd_indicator
    from quant_trading.research.volume_profile import build_profile

    run = next(r for r in catalog.runs() if r["id"] == by_scenario[5, 2])
    indicator = read_macd_indicator(run)
    indicator = indicator.loc[indicator.session.eq("2024-10-07")]
    for count in (1, 25, 78):
        expected = build_profile(indicator.iloc[:count])
        for name in ("VAH", "VAL", "POC"):
            trace = session_plots[name]
            assert trace["zorder"] == -1 and trace["line"]["shape"] == "hv"
            stamp = pd.Timestamp(trace["x"][count - 1]).tz_localize(mes_orb.NY).tz_convert("UTC")
            assert stamp == indicator.available_utc.iloc[count - 1]
            assert trace["y"][count - 1] == getattr(expected, name.lower()) * mes_orb.TICK


def test_session_chart_marks_only_registered_discarded_signals():
    from runpy import run_path

    pytest.importorskip("streamlit")
    subplots = pytest.importorskip("plotly.subplots")
    app = run_path(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py"))
    add_markers = app["add_discarded_signal_markers"]
    figure = subplots.make_subplots(rows=1, cols=1)
    signals = pd.DataFrame({
        "signal_utc": [START + offset * M for offset in (45, 10, 30, -1, 15)],
        "status": [macd.BREAKOUT_FILTER, "filled", "position_open", "entry_risk", macd.BREAKOUT_FILTER],
        "direction": [-1, 1, -1, 1, 1],
        "signal_close": [101.0, 102.0, 100.0, 99.0, 100.25],
    })
    result = add_markers(figure, signals, START, START + 390 * M)
    assert result["Hora NY"].tolist() == ["09:45", "10:00", "10:15"]
    assert result["Motivo"].tolist() == ["El cierre no superó el VAH", "Ya había una posición abierta",
                                        "El cierre no perforó el VAL"]
    trace, = figure.data
    assert trace.name == "Señales descartadas"
    assert list(trace.y) == [100.25, 100.0, 101.0]


def test_zero_line_is_paired_only_with_the_existing_single_timeframe_base(synthetic_macd, tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from quant_trading.research import run_mes_macd_mtf
    from quant_trading.research.catalog import file_hash

    catalog, dataset, _, _ = synthetic_macd
    args = ("2024-10-07", "2024-10-08", dataset, tmp_path / "comparison", catalog)
    common = dict(period="integration", timeframe=5, ticks=(2,))
    with pytest.raises(ValueError, match="BASE archivado.*Coincidencias: 0"):
        list(run_mes_macd_mtf.run(*args, **common, zero_line=True))
    baseline, = run_mes_macd_mtf.run(*args, **common, base_only=True)
    baseline_hashes = {item.name: file_hash(item) for item in baseline.iterdir()}
    variant, = run_mes_macd_mtf.run(*args, **common, zero_line=True)
    assert variant != baseline and (variant / "paired_sessions.csv").is_file()
    assert {item.name: file_hash(item) for item in baseline.iterdir()} == baseline_hashes
    zero = next(row for row in catalog.runs() if row["name"] == macd.ZERO)
    assert zero["config"]["control_run_id"] == baseline.name
    assert zero["metrics"]["paired_comparison"]["control_id"] == baseline.name
    assert zero["config"]["rules"][macd.ZERO_FILTER] is True
    assert file_hash(variant / "indicator.csv") == baseline_hashes["indicator.csv"]

    monkeypatch.setenv("QUANT_CATALOG", str(catalog.path))
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    app.checkbox(key="positive_runs_only").uncheck().run()
    assert not app.exception
    assert any(f"Delta frente a BASE {baseline.name[:8]}" in item.value for item in app.caption)
    app.sidebar.radio[0].set_value("Velas").run()
    app.selectbox[0].set_value(variant.name).run()
    assert not app.exception and not app.warning
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert "Histograma MACD" in {trace.get("name") for trace in spec["data"]}


def test_momentum_catalog_keeps_base_entries_and_publishes_trade_comparison(synthetic_macd, tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from quant_trading.research import run_mes_macd_mtf
    from quant_trading.research.catalog import file_hash

    catalog, dataset, _, _ = synthetic_macd
    args = ("2024-10-07", "2024-10-08", dataset, tmp_path / "momentum", catalog)
    settings = dict(period="integration", timeframe=5, ticks=(2,))
    base, = run_mes_macd_mtf.run(*args, **settings, base_only=True)
    fingerprint = file_hash(base / "trades.csv")
    variant, = run_mes_macd_mtf.run(*args, **settings, momentum_exit=True)
    run = next(row for row in catalog.runs() if row["name"] == macd.MOMENTUM)
    assert run["config"]["control_run_id"] == base.name
    assert run["metrics"]["momentum_comparison"]["closed_early"] == 0
    assert file_hash(base / "trades.csv") == fingerprint
    pairs = pd.read_csv(variant / "paired_trades.csv")
    assert len(pairs) == 1 and pairs.reason_base.tolist() == pairs.reason_variant.tolist()

    monkeypatch.setenv("QUANT_CATALOG", str(catalog.path))
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    app.checkbox(key="positive_runs_only").uncheck().run()
    assert not app.exception
    assert any(metric.label == "Cierres por momentum" for metric in app.metric)


@pytest.mark.parametrize("timeframe", [1, 5])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("case,status", [("touch", "filled"), ("close_outside", "filled"),
                                        ("miss", macd.VALUE_FILTER), ("gap", macd.VALUE_UNAVAILABLE)])
def test_value_filter_uses_only_bars_before_the_complete_signal(timeframe, side, case, status):
    raw = minutes()
    raw.loc[:, FIELDS] = 100.
    day = START.tz_convert(mes_orb.NY).date()
    duration = timeframe * M
    stamp = START + 30 * M
    boundary = stamp - duration
    close = 100. + side * (.25 if case == "close_outside" else -.50)
    extreme = 100. + side * (.25 if case == "close_outside" else -.25 if case == "miss" else 0.)
    upper, lower = sorted((close, extreme), reverse=True)
    raw.loc[boundary:stamp - M, FIELDS] = [close, upper, lower, close]
    raw.loc[boundary:stamp - M, "volume"] = 100_000
    if case == "gap":
        raw = raw.drop(boundary - M)
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), timeframe, execution_minutes=timeframe)
    cross = crossings((stamp, side, 2.0)).assign(session=day.isoformat(), high=upper, low=lower, close=close,
                                                bar_open_utc=boundary)
    prepared.indicator = cross
    signals, trades, _ = macd.replay(prepared, day, mes_orb.Assumptions(.75, 2), colored=False, value_area=True)
    assert signals.status.tolist() == [status]
    if case != "gap":
        signal = signals.iloc[0]
        assert signal.profile_vah == signal.profile_val == 100.
        assert signal.profile_available_utc == boundary
        assert signal.profile_last_bar_start_utc == boundary - duration
    assert bool(len(trades)) == (status == "filled")
    if len(trades):
        trade = trades.iloc[0]
        assert trade.entry_utc == stamp and trade.entry == 100. + side * .5
        assert trade.profile_available_utc == boundary
    breakout_signals, breakout_trades, _ = macd.replay(prepared, day, mes_orb.Assumptions(.75, 2), colored=False,
                                                       value_breakout=True)
    expected = {"close_outside": "filled", "gap": macd.VALUE_UNAVAILABLE}.get(case, macd.BREAKOUT_FILTER)
    assert breakout_signals.status.tolist() == [expected]
    assert len(breakout_trades) == (case == "close_outside")


def test_value_catalog_pairs_base_and_displays_frozen_levels(synthetic_macd, tmp_path, monkeypatch):
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from quant_trading.research import run_mes_macd_mtf
    from quant_trading.research.catalog import file_hash

    catalog, dataset, _, _ = synthetic_macd
    args = ("2024-10-07", "2024-10-08", dataset, tmp_path / "value", catalog)
    settings = dict(period="integration", timeframe=5, ticks=(2,))
    base, = run_mes_macd_mtf.run(*args, **settings, base_only=True)
    baseline_hash = file_hash(base / "trades.csv")
    variant, = run_mes_macd_mtf.run(*args, **settings, value_area=True)
    run = next(row for row in catalog.runs() if row["name"] == macd.VALUE)
    assert run["config"]["control_run_id"] == base.name
    assert run["config"]["rules"][macd.VALUE_FILTER]["profile_minutes"] == 5
    assert (variant / "paired_sessions.csv").is_file()
    assert file_hash(base / "trades.csv") == baseline_hash

    monkeypatch.setenv("QUANT_CATALOG", str(catalog.path))
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    app.checkbox(key="positive_runs_only").uncheck().run()
    assert any(metric.label == "Cruces rechazados por VAH/VAL" for metric in app.metric)
    app.sidebar.radio[0].set_value("Velas").run()
    app.selectbox[0].set_value(variant.name).run()
    assert not app.exception and not app.warning
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    plots = {plot.get("name"): plot for plot in spec["data"]}
    levels = next(plot for name, plot in plots.items() if name and name.startswith("VAH de la"))
    assert pd.to_datetime(levels["x"])[1] - pd.to_datetime(levels["x"])[0] == 5 * M


def test_value_audit_classifies_touches_strictly_by_signal_close():
    from quant_trading.research.macd_value_audit import VALUE_CLASS, classify_signals

    signals = pd.DataFrame({
        "direction": [1, 1, 1, 1, -1, -1, -1, -1, 1], "profile_vah": [101.] * 8 + [float("nan")],
        "profile_val": [99.] * 9, "signal_high": [101., 102., 102., 100., 100., 100., 100., 100., 102.],
        "signal_low": [99., 99., 99., 99., 99., 98., 98., 100., 99.],
        "signal_close": [101., 102., 100., 100., 99., 98., 100., 100., 102.],
    })
    assert classify_signals(signals)[VALUE_CLASS].tolist() == [
        "TEST", "BREAKOUT", "TEST", "", "TEST", "BREAKOUT", "TEST", "", "",
    ]


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("ticks", [0, 1, 2])
def test_value_audit_keeps_five_minute_profile_and_fills_only_after_confirmation(side, ticks):
    raw = minutes()
    raw.loc[:, FIELDS] = 100.
    day = START.tz_convert(mes_orb.NY).date()
    stamp = START + 30 * M
    raw.loc[stamp - M, FIELDS] = [100., 110., 90., 100.]
    raw.loc[stamp - M, "volume"] = 1_000_000
    raw.loc[stamp, FIELDS] = [100., 108., 100., 100.] if side == 1 else [100., 100., 92., 100.]
    raw.loc[stamp + 4 * M, FIELDS] = [100., 100., 92., 100.] if side == 1 else [100., 108., 100., 100.]
    for execution, expected_reason, exit_at in ((1, "target_touch", stamp + M), (5, "stop", stamp + 5 * M)):
        prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 5, execution_minutes=execution)
        prepared.indicator["cross"] = 0
        prepared.indicator.loc[stamp, ["cross", "atr"]] = [side, 2.]
        signals, trades, _ = macd.replay(prepared, day, mes_orb.Assumptions(.75, ticks), colored=False,
                                         value_area=True, audit_value_profile_minutes=5 if execution == 1 else None)
        signal = signals.iloc[0]
        assert signal.profile_vah == signal.profile_val == 100.
        assert signal.profile_available_utc == stamp - 5 * M
        assert signal.profile_last_bar_start_utc == stamp - 10 * M
        trade = trades.iloc[0]
        assert trade.entry_utc == stamp and trade.entry == 100. + side * .25 * ticks
        assert trade.reason == expected_reason and trade.exit_utc == exit_at


def test_value_execution_audit_registers_pairs_against_original_runs(synthetic_macd, tmp_path):
    from quant_trading.research import run_mes_macd_mtf
    from quant_trading.research.catalog import file_hash

    catalog, dataset, _, _ = synthetic_macd
    args = ("2024-10-07", "2024-10-08", dataset, tmp_path / "resolution_audit", catalog)
    common = dict(period="integration", timeframe=5, ticks=(2, 0))
    originals = [*run_mes_macd_mtf.run(*args, **common, base_only=True),
                 *run_mes_macd_mtf.run(*args, **common, value_area=True)]
    hashes = {path.name: file_hash(path / "run_manifest.json") for path in originals}
    audit = list(run_mes_macd_mtf.run(*args, **common, execution_audit=True))
    by_id = {run["id"]: run for run in catalog.runs()}
    assert {path.name for path in audit}.isdisjoint(hashes) and len(audit) == 4
    for path in audit:
        run = by_id[path.name]
        cfg = run["config"]
        assert cfg["archived_execution_run_id"] in hashes
        assert cfg["rules"]["indicator_minutes"] == 5 and cfg["rules"]["execution_minutes"] == 1
        assert (path / "execution_trades.csv").is_file()
        assert run["metrics"]["execution_changes"]["different_signal"] == 0
        if run["name"] == macd.VALUE_AUDIT:
            assert by_id[cfg["control_run_id"]]["name"] == macd.BASE_AUDIT
            assert len(run["metrics"]["value_cohorts"]) == 6
            assert (path / "filter_resolution_sessions.csv").is_file()
        if cfg["assumptions"]["slippage_ticks"] == 2:
            assert (path / "slippage_trades.csv").is_file()
    assert {path.name: file_hash(path / "run_manifest.json") for path in originals} == hashes

    full_controls = {path.name: file_hash(path / "run_manifest.json") for path in (*originals, *audit)}
    for mode, control_name in (("5m", macd.VALUE), ("5m1m", macd.VALUE_AUDIT)):
        for path in run_mes_macd_mtf.run(*args, **common, breakout_execution=mode):
            runs = {row["id"]: row for row in catalog.runs()}
            run = runs[path.name]
            control = runs[run["config"]["control_run_id"]]
            assert run["name"] == macd.VALUE_BREAKOUT and control["name"] == control_name
            assert {key: val for key, val in run["config"]["rules"].items() if key != macd.BREAKOUT_FILTER} == control["config"]["rules"]
            assert (path / "paired_trades.csv").is_file()
    assert {path.name: file_hash(path / "run_manifest.json") for path in (*originals, *audit)} == full_controls


@pytest.mark.parametrize("side", [1, -1])
def test_breakout_rejects_close_at_level_and_leaves_slot_for_later_cross(side):
    raw = minutes()
    raw.loc[:, FIELDS] = 100.
    day = START.tz_convert(mes_orb.NY).date()
    first, next_cross = START + 30 * M, START + 35 * M
    raw.loc[next_cross - M, FIELDS] = 100. + side * .25
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 1)
    prepared.indicator["cross"] = 0
    prepared.indicator.loc[[first, next_cross], ["cross", "atr"]] = [side, 2.]
    assumptions = mes_orb.Assumptions(.75, 2)
    _, value, _ = macd.replay(prepared, day, assumptions, colored=False, value_area=True)
    signals, breakout, _ = macd.replay(prepared, day, assumptions, colored=False, value_breakout=True)
    assert signals.status.tolist() == [macd.BREAKOUT_FILTER, "filled"]
    assert value.entry_utc.tolist() == [first] and breakout.entry_utc.tolist() == [next_cross]


@pytest.mark.parametrize("exit_at_open", [True, False])
def test_breakout_multi_entry_keeps_exact_open_and_never_overlaps_positions(exit_at_open):
    raw = minutes()
    raw.loc[:, FIELDS] = 100.
    day = START.tz_convert(mes_orb.NY).date()
    first, second, third = (START + offset * M for offset in (35, 45, 55))
    second_side = -1 if exit_at_open else 1
    for entry, side in ((first, 1), (second, second_side), (third, 1)):
        raw.loc[entry - M, FIELDS] = 100. + side
    raw.loc[first + M, "high"] = 103.
    if not exit_at_open:
        raw.loc[second + M, "high"] = 107.

    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 5, execution_minutes=5)
    prepared.indicator["cross"] = 0
    prepared.indicator.loc[[first, second, third], "cross"] = [1, second_side, 1]
    prepared.indicator.loc[[first, second, third], "atr"] = 2.
    args = (prepared, day, mes_orb.Assumptions(.75, 2))
    _, baseline, _ = macd.replay(*args, colored=False, value_breakout=True)
    signals, trades, equity = macd.replay(*args, colored=False, value_breakout=True, breakout_multi_entry=True)

    pd.testing.assert_frame_equal(trades.iloc[:1], baseline)
    assert (trades.entry_utc.iloc[1:].to_numpy() >= trades.exit_utc.iloc[:-1].to_numpy()).all()
    assert trades.iloc[-1].mfe_points == 0
    assert equity.realized_net_usd.iloc[-1] == trades.net_usd.sum()
    if exit_at_open:
        assert signals.status.tolist() == ["filled", "filled", "filled"]
        assert trades.entry_utc.tolist() == [first, second, third]
        assert trades.exit_utc.iloc[:2].tolist() == [second, third]
        assert trades.direction.tolist() == [1, -1, 1]
    else:
        assert signals.status.tolist() == ["filled", "position_open", "filled"]
        assert trades.entry_utc.tolist() == [first, third]
        assert trades.exit_utc.iloc[0] == second + 5 * M
        assert trades.reason.iloc[0] == "target_touch"


def test_single_bar_momentum_requires_a_strict_change_and_adjacent_closed_bars():
    index = [START + n * M for n in (0, 5, 10, 15, 25, 30, 35)]
    bars = pd.DataFrame({"histogram": [2., 1., 1., 2., 1., .5, 1.], "segment": [1] * 5 + [2, 2]}, index=index)
    assert macd.single_bar_momentum_confirmations(bars.iloc[:1], 5 * M) == {}
    assert macd.single_bar_momentum_confirmations(bars, 5 * M) == {index[1]: 1, index[3]: -1, index[-1]: -1}


@pytest.mark.parametrize("day,forced_utc", [(date(2024, 1, 8), "20:55"), (date(2024, 7, 8), "19:55")])
@pytest.mark.parametrize("include_last_entry", [True, False])
def test_full_session_entry_cutoffs_and_forced_fill_with_ny_dst(day, forced_utc, include_last_entry):
    opening = pd.Timestamp(f"{day} 09:30", tz=mes_orb.NY).tz_convert("UTC")
    raw = minutes(opening)
    raw.loc[:, FIELDS] = 100.
    early, first, cross_exit, last, after, forced = (opening + n * M for n in (25, 30, 40, 360, 365, 385))
    direction = {early: 1, first: 1, cross_exit: -1, after: 1, forced: -1}
    raw.loc[[early - M, first - M, after - M], FIELDS] = 100.25
    if include_last_entry:
        direction[last] = 1
        raw.loc[last - M, FIELDS] = 100.5
        raw.loc[last - M, "volume"] = 100_000
    raw.loc[forced:, FIELDS] = 101.
    raw.loc[forced + M, ["low", "high"]] = [96., 107.]
    prepared = macd.prepare(snapshot(raw), day, day, day + pd.Timedelta(days=1), 5, execution_minutes=5)
    prepared.indicator["cross"] = 0
    for stamp, side in direction.items():
        prepared.indicator.loc[stamp, ["cross", "atr"]] = [side, 2.]

    args = (prepared, day, mes_orb.Assumptions(.75, 2))
    _, morning, _ = macd.replay(*args, colored=False, value_breakout=True, breakout_multi_entry=True)
    signals, trades, _ = macd.replay(*args, colored=False, value_breakout=True, breakout_multi_entry=True,
                                    full_regular_session=True)
    pd.testing.assert_frame_equal(morning, trades.iloc[:1])
    assert signals.signal_utc.tolist() == ([first, cross_exit, last] if include_last_entry else [first, cross_exit])
    assert trades.entry_utc.tolist() == ([first, last] if include_last_entry else [first])
    if include_last_entry:
        final = trades.iloc[-1]
        assert final.profile_available_utc == last - 5 * M and final.profile_vah == 100.
        assert final.reason == "session_close" and final.exit == 100.5
        assert final.exit_utc.strftime("%H:%M") == forced_utc
        assert final.exit_utc.tz_convert(mes_orb.NY).strftime("%H:%M") == "15:55"


@pytest.mark.parametrize("previous,current,crosses,body,adjacent,same_segment,max_bars,expected", [
    (-.5, -.25, (0, 0), 1, True, True, 1., 1),
    (-.5, -.375, (0, 0), 1, True, True, 1., 0),
    (-.5, -.375, (0, 0), 1, True, True, 3., 1),
    (-.25, -.25, (0, 0), 1, True, True, 1., 0),
    (-.25, .05, (0, 1), 1, True, True, 1., 0),
    (-.5, -.25, (0, 0), 0, True, True, 1., 0),
    (.25, -.125, (0, -1), -1, True, True, 1., -1),
    (-.25, -.125, (-1, 0), -1, True, True, 1., -1),
    (-.25, -.125, (-1, 0), 1, True, True, 1., 1),
    (-.25, -.125, (0, 0), -1, True, True, 1., 0),
    (-.25, 0, (-1, 0), -1, True, True, 1., 0),
    (-.25, -.125, (-1, 0), -1, False, True, 1., 0),
    (-.5, -.25, (0, 0), 1, True, False, 1., 0),
])
def test_reversal_entry_direction_uses_only_adjacent_completed_bars(
        previous, current, crosses, body, adjacent, same_segment, max_bars, expected):
    availability = START + (5 if adjacent else 10) * M
    data = pd.DataFrame({"histogram": [previous, current], "cross": crosses, "open": [100., 100.],
                         "close": [100., 100. + body], "segment": [1, 1 if same_segment else 2]},
                        index=[START, availability])
    assert macd.reversal_entry_bars(data.iloc[:1], 5 * M, max_bars).empty
    candidates = macd.reversal_entry_bars(data, 5 * M, max_bars)
    if expected:
        assert candidates.cross.to_dict() == {availability: expected}
    else:
        assert candidates.empty


@pytest.mark.parametrize("side,previous,current,body,expected", [
    (1, -1., -.9, .25, 1),
    (-1, 1., .9, -.25, -1),
    (1, -.9, -1., .25, 0),
    (-1, .9, 1., -.25, 0),
    (1, -.9, 0., .25, 0),
    (-1, .9, 0., -.25, 0),
    (-1, .9, .5, .25, 0),
    (1, -.9, -.5, 0., 0),
    (-1, .5, .5, -.25, 0),
])
def test_pre_cross_reversal_requires_convergence_on_the_same_side_without_cross(side, previous, current, body, expected):
    data = pd.DataFrame({"histogram": [previous, current], "cross": [0, 0], "open": [100., 100.],
                         "close": [100., 100. + body], "segment": [1, 1]}, index=[START, START + 5 * M])
    assert macd.reversal_entry_bars(data.iloc[:1], 5 * M, None).empty
    candidates = macd.reversal_entry_bars(data, 5 * M, None)
    assert candidates.cross.tolist() == ([side] if expected else [])


@pytest.mark.parametrize("side,cross_on_prior,pre_cross", [
    (1, False, False), (-1, False, False), (-1, True, False), (1, False, True), (-1, False, True),
])
@pytest.mark.parametrize("touch", [True, False])
def test_reversal_enters_next_open_only_at_value_edge_and_retains_macd_exit(side, cross_on_prior, pre_cross, touch):
    raw = minutes()
    raw.loc[:, FIELDS] = 100.
    day = START.tz_convert(mes_orb.NY).date()
    entry = START + 70 * M
    boundary, cross_exit = entry - 5 * M, entry + 20 * M
    opening, close = 100. + side * .25, 100. + side * .5
    if pre_cross:
        edge = 100. - side * .25 if touch else 100.
    else:
        edge = 100. if touch else opening
    raw.loc[boundary:entry - M, FIELDS] = [opening, max(edge, close), min(edge, close), close]
    raw.loc[boundary:entry - M, "volume"] = 100_000
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 5, execution_minutes=5)
    prepared.indicator["cross"] = 0
    prepared.indicator["histogram"] = .5
    prepared.indicator.loc[entry, ["histogram", "atr"]] = [-.25, 2.]
    if side == 1 or cross_on_prior:
        prepared.indicator.loc[boundary, "histogram"] = -.5
    if side == -1 and pre_cross:
        prepared.indicator.loc[boundary, "histogram"] = .5
        prepared.indicator.loc[entry, "histogram"] = .25
    elif side == -1:
        prepared.indicator.loc[boundary if cross_on_prior else entry, "cross"] = -1
    prepared.indicator.loc[cross_exit, "cross"] = -side

    signals, trades, _ = macd.replay(prepared, day, mes_orb.Assumptions(.75, 2), colored=False, value_breakout=True,
                                    breakout_multi_entry=True, full_regular_session=True, pre_cross_reversal=pre_cross,
                                    reversal_max_bars=None if pre_cross else 1.)
    signal, = signals.itertuples(index=False)
    rejected = macd.PRE_CROSS_REVERSAL_FILTER if pre_cross else macd.REVERSAL_FILTER
    assert signal.status == ("filled" if touch else rejected)
    assert signal.direction == side and signal.signal_utc == entry
    assert signal.profile_available_utc == boundary and signal.profile_vah == signal.profile_val == 100.
    if touch:
        trade, = trades.itertuples(index=False)
        assert trade.entry_utc == entry and trade.entry == 100. + side * .5
        assert trade.stop == trade.entry - side * 3 and trade.target == trade.entry + side * 6
        assert trade.reason == macd.CROSS_EXIT and trade.exit_utc == cross_exit
    else:
        assert trades.empty


def test_tuned_pre_cross_preserves_initial_stop_and_arms_after_close():
    raw = minutes()
    raw.loc[:, FIELDS] = 100.
    day = START.tz_convert(mes_orb.NY).date()
    entry = START + 70 * M
    next_open = entry + 5 * M
    raw.loc[entry - M, FIELDS] = [100., 100.5, 99., 100.5]
    raw.loc[next_open - M, FIELDS] = 103.5
    raw.loc[next_open:next_open + 4 * M, FIELDS] = 101.
    raw.loc[next_open + M, "low"] = 100.5
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 5, execution_minutes=5)
    prepared.indicator["cross"] = 0
    prepared.indicator["histogram"] = .5
    prepared.indicator.loc[entry - 5 * M, "histogram"] = -.5
    prepared.indicator.loc[entry, ["histogram", "atr"]] = [-.25, 2.]
    options = dict(colored=False, value_breakout=True, breakout_multi_entry=True, full_regular_session=True,
                   pre_cross_reversal=True)
    tuning = macd.PreCrossTuning(penetration_atr=.5, histogram_retracement=.5, target_r=2.5, breakeven_r=1.)
    args = (prepared, day, mes_orb.Assumptions(.75, 2))
    _, trades, _ = macd.replay(*args, **options, pre_cross_tuning=tuning)
    trade, = trades.itertuples(index=False)
    assert trade.stop == 97.5 and trade.target == 108.
    assert trade.entry_stop_active_utc == next_open and trade.active_stop_at_exit == 100.5
    assert trade.reason == macd.ENTRY_PRICE_STOP and trade.exit_utc == next_open + 5 * M
    assert trade.net_usd == -4.
    signals, rejected, _ = macd.replay(*args, **options, pre_cross_tuning=macd.PreCrossTuning(penetration_atr=.51))
    assert signals.status.tolist() == [macd.PRE_CROSS_TUNING_FILTER]
    assert rejected.empty


def test_macd_tuning_rejects_larger_drawdown_and_ties_by_lower_risk():
    from quant_trading.research.macd_pre_cross_tuning import select_best

    baseline = {"trades": 5, "net_usd": 2.5, "drawdown_usd": 120.}
    improved = {"trades": 3, "net_usd": 25., "drawdown_usd": 30.}
    aggressive = {"trades": 4, "net_usd": 50., "drawdown_usd": 121.}
    tied = improved | {"drawdown_usd": 40.}
    assert select_best([baseline, aggressive, tied, improved], baseline) == improved


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("event", ["momentum", "stop_before_close", "stop_at_open", "target_at_open", "opposite_macd_cross"])
def test_breakout_momentum_acts_after_first_post_fill_close_and_keeps_protection(side, event):
    raw = minutes()
    raw.loc[:, FIELDS] = 100.
    day = START.tz_convert(mes_orb.NY).date()
    entry = START + 35 * M
    confirmed = entry + 5 * M
    raw.loc[entry - M, FIELDS] = 100. + side * .25
    if event == "stop_before_close":
        raw.loc[entry + M, "low" if side == 1 else "high"] = 100. - side * 4.
    if event in {"stop_at_open", "target_at_open"}:
        raw.loc[confirmed, FIELDS] = 100. + side * (-4. if event == "stop_at_open" else 7.)
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 5, execution_minutes=5)
    prepared.indicator["cross"] = 0
    prepared.indicator["histogram"] = float("nan")
    prepared.indicator.loc[entry, ["cross", "atr", "histogram"]] = [side, 2., side * .6]
    prepared.indicator.loc[confirmed, "histogram"] = side * .4
    if event == "opposite_macd_cross":
        prepared.indicator.loc[confirmed, ["cross", "histogram"]] = [-side, -side * .4]
    assumptions = mes_orb.Assumptions(.75, 2)
    signals, trades, _ = macd.replay(prepared, day, assumptions, colored=False, breakout_momentum=True)
    base_signals, base_trades, _ = macd.replay(prepared, day, assumptions, colored=False, value_breakout=True)
    pd.testing.assert_frame_equal(signals, base_signals)
    trade = trades.iloc[0]
    assert trade.entry_utc == trade.momentum_armed_utc == entry
    assert trade.entry == 100. + side * .5
    if event == "momentum":
        assert trade.reason == macd.MOMENTUM_EXIT
        assert trade.exit_utc == trade.momentum_signal_utc == confirmed
        assert trade.exit == 100. - side * .5 and trade.mfe_r < 1
        assert base_trades.iloc[0].reason == "session_close"
    else:
        columns = ["exit_utc", "exit", "reason", "net_usd"]
        pd.testing.assert_frame_equal(trades[columns], base_trades[columns])
        if event in {"stop_before_close", "opposite_macd_cross"}:
            assert pd.isna(trade.momentum_signal_utc)


def test_breakout_momentum_registers_only_against_archived_five_minute_breakout(synthetic_macd, tmp_path):
    from quant_trading.research import run_mes_macd_mtf
    from quant_trading.research.catalog import file_hash

    catalog, dataset, _, _ = synthetic_macd
    args = ("2024-10-07", "2024-10-08", dataset, tmp_path / "breakout_momentum", catalog)
    common = dict(period="integration", ticks=(2,))
    list(run_mes_macd_mtf.run(*args, **common, base_only=True))
    list(run_mes_macd_mtf.run(*args, **common, value_area=True))
    control, = run_mes_macd_mtf.run(*args, **common, breakout_execution="5m")
    archive = file_hash(control / "run_manifest.json")
    variant, = run_mes_macd_mtf.run(*args, **common, breakout_momentum=True)
    by_id = {run["id"]: run for run in catalog.runs()}
    cfg = by_id[variant.name]["config"]
    assert cfg["control_run_id"] == control.name
    assert {key: value for key, value in cfg["rules"].items() if key != macd.SINGLE_BAR_MOMENTUM_EXIT} == by_id[control.name]["config"]["rules"]
    assert file_hash(variant / "signals.csv") == file_hash(control / "signals.csv")
    assert file_hash(control / "run_manifest.json") == archive
    assert (variant / "paired_trades.csv").is_file()

    multi, = run_mes_macd_mtf.run(*args, **common, breakout_execution="5m", breakout_multi_entry=True)
    multi_row = next(row for row in catalog.runs() if row["id"] == multi.name)
    assert multi_row["name"] == macd.VALUE_BREAKOUT_MULTI_ENTRY
    assert multi_row["config"]["control_run_id"] == control.name
    assert multi_row["config"]["rules"] == by_id[control.name]["config"]["rules"] | {"max_entries_per_session": None}
    assert file_hash(control / "run_manifest.json") == archive
    assert (multi / "paired_sessions.csv").is_file()

    multi_hash = file_hash(multi / "run_manifest.json")
    full, = run_mes_macd_mtf.run(*args, **common, breakout_execution="5m", breakout_multi_entry=True,
                                 full_regular_session=True)
    full_row = next(row for row in catalog.runs() if row["id"] == full.name)
    assert full_row["name"] == macd.VALUE_BREAKOUT_FULL_SESSION
    assert full_row["config"]["control_run_id"] == multi.name
    assert full_row["config"]["rules"] == multi_row["config"]["rules"] | {
        "entry_end_inclusive_ny": "15:30", "session_close_ny": "15:55",
    }
    daily = pd.read_csv(full / "paired_sessions.csv")
    assert daily.variant_trades.sum() == full_row["metrics"]["trades"]
    assert daily.baseline_trades.sum() == multi_row["metrics"]["trades"]
    assert file_hash(multi / "run_manifest.json") == multi_hash

    full_hash = file_hash(full / "run_manifest.json")
    reversal, = run_mes_macd_mtf.run(*args, **common, breakout_execution="5m", breakout_multi_entry=True,
                                     full_regular_session=True, reversal_max_bars=1.)
    reversal_row = next(row for row in catalog.runs() if row["id"] == reversal.name)
    assert reversal_row["name"] == macd.VALUE_REVERSAL
    assert reversal_row["config"]["control_run_id"] == full.name
    reversal_rules = reversal_row["config"]["rules"]
    assert reversal_rules[macd.REVERSAL_FILTER]["long_max_bars_to_zero"] == 1.
    assert {k: v for k, v in reversal_rules.items() if k != macd.REVERSAL_FILTER} == {
        k: v for k, v in full_row["config"]["rules"].items() if k != macd.BREAKOUT_FILTER
    }
    assert file_hash(full / "run_manifest.json") == full_hash
    assert "entry_policy_comparison" in reversal_row["metrics"]

    reversal_hash = file_hash(reversal / "run_manifest.json")
    pre_cross, = run_mes_macd_mtf.run(*args, **common, breakout_execution="5m", breakout_multi_entry=True,
                                      full_regular_session=True, pre_cross_reversal=True)
    pre_cross_row = next(row for row in catalog.runs() if row["id"] == pre_cross.name)
    assert pre_cross_row["name"] == macd.VALUE_PRE_CROSS_REVERSAL
    assert pre_cross_row["config"]["control_run_id"] == full.name
    pre_cross_rules = pre_cross_row["config"]["rules"]
    assert "long_max_bars_to_zero" not in pre_cross_rules[macd.PRE_CROSS_REVERSAL_FILTER]
    assert {k: v for k, v in pre_cross_rules.items() if k != macd.PRE_CROSS_REVERSAL_FILTER} == {
        k: v for k, v in full_row["config"]["rules"].items() if k != macd.BREAKOUT_FILTER
    }
    assert file_hash(reversal / "run_manifest.json") == reversal_hash

    stop, = run_mes_macd_mtf.run(*args, **common, breakout_entry_stop=True)
    row = next(row for row in catalog.runs() if row["id"] == stop.name)
    rules = row["config"]["rules"]
    assert row["name"] == macd.VALUE_BREAKOUT_ENTRY_STOP
    assert row["config"]["control_run_id"] == control.name
    assert {key: value for key, value in rules.items() if key != macd.ENTRY_PRICE_STOP} == by_id[control.name]["config"]["rules"]
    assert file_hash(stop / "signals.csv") == file_hash(control / "signals.csv")
    assert file_hash(control / "run_manifest.json") == archive
    assert (stop / "paired_trades.csv").is_file()

    stop_manifest = file_hash(stop / "run_manifest.json")
    touch, = run_mes_macd_mtf.run(*args, **common, entry_stop_on_touch=True)
    touch_row = next(row for row in catalog.runs() if row["id"] == touch.name)
    assert touch_row["name"] == macd.VALUE_BREAKOUT_TOUCH_STOP
    assert touch_row["config"]["control_run_id"] == stop.name
    expected_rules = rules | {macd.ENTRY_PRICE_STOP: rules[macd.ENTRY_PRICE_STOP] | {
        "activation": "closed_bar_high_or_low_touched_1r_favorable",
    }}
    assert touch_row["config"]["rules"] == expected_rules
    assert file_hash(touch / "signals.csv") == file_hash(stop / "signals.csv")
    assert file_hash(stop / "run_manifest.json") == stop_manifest
    assert macd.ENTRY_STOP_TRIGGER_PRICE in pd.read_csv(touch / "paired_trades.csv")


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("case", ["touch_only", "miss_by_tick", "same_bar_original_stop", "next_bar_touch",
                                   "gap", "target", "latched"])
@pytest.mark.parametrize("on_touch", [False, True], ids=["activation_by_close", "activation_by_touch"])
def test_breakout_entry_stop_activates_only_after_its_bar(side, case, on_touch):
    raw = minutes()
    raw.loc[:, FIELDS] = 100.
    day = START.tz_convert(mes_orb.NY).date()
    entry = START + 35 * M
    next_open = entry + 5 * M
    raw.loc[entry - M, FIELDS] = 100. + side * .25
    threshold = 100. + side * 3.5
    raw.loc[next_open - M, FIELDS] = threshold
    if case == "touch_only":
        raw.loc[next_open - M, "close"] = 100. + side * 2.
        raw.loc[next_open - M, "low" if side == 1 else "high"] = 100. + side * 2.
    if case == "miss_by_tick":
        raw.loc[next_open - M, FIELDS] = threshold - side * .25
    if case == "same_bar_original_stop":
        raw.loc[entry + M, "low" if side == 1 else "high"] = 100. - side * 4.
    if case in {"next_bar_touch", "latched"}:
        raw.loc[next_open:next_open + 4 * M, FIELDS] = 100. + side * 2.
    if case == "next_bar_touch":
        raw.loc[next_open + M, "low" if side == 1 else "high"] = 100. + side * .5
    if case == "gap":
        raw = raw.drop(next_open + M)
    if case == "target":
        raw.loc[next_open:next_open + 4 * M, FIELDS] = 100. + side * 7.
    prepared = macd.prepare(snapshot(raw), day, day, date(2024, 10, 8), 5, execution_minutes=5)
    prepared.indicator["cross"] = 0
    prepared.indicator.loc[entry, ["cross", "atr"]] = [side, 2.]
    assumptions = mes_orb.Assumptions(.75, 2)
    _, trades, _ = macd.replay(prepared, day, assumptions, colored=False,
                               breakout_entry_stop=not on_touch, entry_stop_on_touch=on_touch)
    trade = trades.iloc[0]
    assert trade.entry == 100. + side * .5 and trade.initial_risk_points == 3.
    if case in {"miss_by_tick", "same_bar_original_stop"} or (case == "touch_only" and not on_touch):
        assert pd.isna(trade.entry_stop_active_utc) and trade.active_stop_at_exit == trade.stop
        assert trade.reason == ("stop" if case == "same_bar_original_stop" else "session_close")
    else:
        assert trade.entry_stop_active_utc == next_open
        assert trade.entry_stop_trigger_close == (100. + side * 2. if case == "touch_only" else threshold)
        if on_touch:
            assert trade[macd.ENTRY_STOP_TRIGGER_PRICE] == threshold
        assert trade.active_stop_at_exit == trade.entry
        assert trade.exit_utc == (next_open if case == "touch_only" else next_open + 5 * M)
        if case == "target":
            assert trade.reason == "target_touch" and trade.exit == trade.target
        else:
            assert trade.reason == macd.ENTRY_PRICE_STOP
            assert trade.exit == (trade.entry if case == "next_bar_touch" else 100.) - side * .5
            assert trade.net_usd == (-4. if case == "next_bar_touch" else -6.5)


def test_reserved_year_rejected_before_dataset_access(tmp_path):
    from quant_trading.research.run_mes_macd_mtf import run

    with pytest.raises(ValueError, match="2026"):
        list(run("2026-01-01", "2026-01-03", tmp_path / "absent", tmp_path, None, period="diagnostic"))
