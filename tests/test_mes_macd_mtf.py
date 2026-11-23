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
    confirmation = trade.signal_utc.tz_convert(mes_orb.NY).strftime("%H:%M")
    assert trade.signal_utc - trade.indicator_open_utc == 5 * M
    assert candle_open in pd.to_datetime(plots["Histograma MACD"]["x"])
    assert pd.to_datetime(plots["Cruce alcista"]["x"]).tolist() == [candle_open]
    assert plots["Cruce alcista"]["y"] == [pytest.approx(signal.signal)]
    assert plots["Cruce alcista"]["customdata"] == [confirmation]
    assert pd.to_datetime(plots["Entrada LONG"]["x"]).tolist() == [fill]


def test_reserved_year_rejected_before_dataset_access(tmp_path):
    from quant_trading.research.run_mes_macd_mtf import run

    with pytest.raises(ValueError, match="2026"):
        list(run("2026-01-01", "2026-01-03", tmp_path / "absent", tmp_path, None, period="diagnostic"))
