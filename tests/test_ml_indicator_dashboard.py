"""Verify indicator reconstruction, warmup, reset boundaries and chart alignment."""

from pathlib import Path
from runpy import run_path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from quant_trading.research import mes_macd_mtf as macd, mes_ml_classifier as ml
from quant_trading.research.dashboard_data import ml_indicator_values

DASHBOARD = Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py"


@pytest.fixture
def archived():
    stamps = pd.DatetimeIndex([stamp for day in ("2024-01-02", "2024-01-03", "2024-01-04")
        for stamp in pd.date_range(f"{day} 14:35Z", periods=78, freq="5min")], name="available_utc")
    close = 4700 + np.sin(np.arange(len(stamps)) / 3) * 3 + np.arange(len(stamps)) * .02
    bars = pd.DataFrame({"open": close - .1, "high": close + .5, "low": close - .5,
        "close": close, "volume": 100, "segment": [1] * 156 + [2] * 78,
        "available_utc": stamps, "bar_open_utc": stamps - pd.Timedelta(minutes=5)}, index=stamps)
    computed = pd.concat([macd.indicators(block) for _, block in bars.groupby("segment", sort=False)])
    return bars.join(ml.features(computed))


def test_reconstruction_keeps_exact_features_and_uses_previous_session_warmup(archived):
    before = archived.copy(deep=True)
    result = ml_indicator_values(archived)
    pd.testing.assert_frame_equal(result[archived.columns], before)
    np.testing.assert_allclose(result.macd - result.signal, result.macd_diff, equal_nan=True)
    for _, group in result.groupby("segment"):
        np.testing.assert_allclose(group.rsi14.diff(), group.rsi_change, equal_nan=True)
        np.testing.assert_allclose((group.close - group.ema9) / group.close, group.price_vs_ema9, equal_nan=True)
    first = result.loc["2024-01-03"].iloc[0]
    assert pd.notna(first.rsi14) and pd.notna(first.signal)
    assert first.ema9 != first.close
    reset = result.loc[result.segment.eq(2)]
    assert reset.ema9.iloc[0] == reset.close.iloc[0]
    assert reset.rsi14.iloc[:14].isna().all()
    pd.testing.assert_frame_equal(archived, before)


def test_reconstruction_is_causal_and_rejects_missing_history(archived):
    full = ml_indicator_values(archived)
    prefix = ml_indicator_values(archived.iloc[:120])
    pd.testing.assert_frame_equal(prefix, full.iloc[:120])
    with pytest.raises(ValueError, match="calentamiento"):
        ml_indicator_values(archived.loc["2024-01-03"])


@pytest.mark.parametrize("feature", ml.FEATURE_COLUMNS)
def test_reconstruction_rejects_disagreement_with_archived_feature(archived, feature):
    archived.loc[archived.index[30], feature] += 1
    with pytest.raises(ValueError, match=feature):
        ml_indicator_values(archived)


@pytest.mark.parametrize("native", [True, False])
def test_indicator_panels_show_features_crosses_and_exact_candle_times(archived, native):
    dashboard = run_path(str(DASHBOARD))
    data = ml_indicator_values(archived).loc["2024-01-03"]
    figure = dashboard["minute_candle_figure"](data.rename(columns={"bar_open_utc": "bar_start_utc"}),
                                               macd_panel=True, price_minutes=5, ml_panels=True)
    dashboard["add_ml_indicator_panels"](figure, data, 5, native=native)
    traces = {trace.name: trace for trace in figure.data if trace.name}
    expected = {"EMA9 del precio", "Precio cruza sobre EMA9", "Precio cruza bajo EMA9",
        "MACD", "Signal SMA 9", "macd_diff · MACD − Signal", "Cruce alcista", "Cruce bajista",
        "RSI14 Wilder", "rsi_change · ΔRSI", "price_vs_ema9"}
    assert expected <= traces.keys()
    x = data.bar_open_utc if native else data.available_utc
    np.testing.assert_array_equal(traces["RSI14 Wilder"].x, dashboard["ny_axis"](x).to_numpy())
    np.testing.assert_allclose(traces["rsi_change · ΔRSI"].y, data.rsi_change)
    np.testing.assert_allclose(traces["price_vs_ema9"].y, data.price_vs_ema9)
    assert traces["MACD"].yaxis == "y4"
    assert traces["RSI14 Wilder"].yaxis == "y5"
    assert traces["rsi_change · ΔRSI"].yaxis == "y6"
    assert traces["price_vs_ema9"].yaxis == "y7"
    for side, name in ((1, "Cruce alcista"), (-1, "Cruce bajista")):
        expected_crosses = dashboard["ny_axis"](x.loc[data.cross.eq(side)])
        np.testing.assert_array_equal(traces[name].x, expected_crosses.to_numpy())
        assert len(traces[name].x) > 0
        assert "confirmado al cierre" in traces[name].hovertemplate
    assert figure.layout.xaxis.matches == "x6"
    figure.to_json()  # Includes the secondary axis, shapes and hover templates.


@pytest.mark.parametrize("with_context", [False, True])
def test_streamlit_full_session_keeps_warmup_and_switches_indicator_alignment(archived, with_context):
    from streamlit.testing.v1 import AppTest

    payload = archived.reset_index(drop=True).to_json(orient="split", date_format="iso", double_precision=15)
    source = '''
from io import StringIO
from runpy import run_path
import pandas as pd
import streamlit as st
dashboard = run_path(DASHBOARD_PATH)
namespace = dashboard["ml_candle_view"].__globals__
data = pd.read_json(StringIO(ARCHIVED_JSON), orient="split")
for name in ("available_utc", "bar_open_utc"):
    data[name] = pd.to_datetime(data[name], utc=True)
data["session"] = data.available_utc.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
data = data.assign(score_long=.60, score_short=.25, score_flat=.15, pred_long=1, pred_short=0, decision="LONG", target=0)
data = namespace["ml_indicator_values"](data)
namespace["read_macd_indicator"] = lambda run: data.copy()
namespace["read_trades"] = lambda run: pd.DataFrame({"entry_utc": pd.Series(dtype="datetime64[ns, UTC]")})
namespace["read_table"] = lambda *args: pd.DataFrame({"signal_utc": data.available_utc, "status": "neutral"})
namespace["trade_fill_markers"] = lambda *args, **kwargs: None
def capture(figure, height, **kwargs):
    figure.to_json()
    traces = {trace.name: trace for trace in figure.data if trace.name}
    st.session_state["first_ema_time"] = str(traces["EMA9 del precio"].x[0])
    st.session_state["first_rsi"] = float(traces["RSI14 Wilder"].y[0])
    st.session_state["height"] = height
    st.session_state["price_hover"] = next(trace.text[0] for trace in figure.data if trace.text is not None)
namespace["show_candle_chart"] = capture
dashboard["ml_candle_view"]({"id": "preview", "config": {"start_ny": "2024-01-03", "end_ny_exclusive": "2024-01-05",
    "rules": {"feature_columns": FEATURE_COLUMNS, "execution_minutes": 5, "confidence_threshold": .55}}})
'''.replace("DASHBOARD_PATH", repr(str(DASHBOARD))).replace("ARCHIVED_JSON", repr(payload)).replace(
    "FEATURE_COLUMNS", repr([*ml.FEATURE_COLUMNS, "macd_atr", "rsi14"] if with_context else ml.FEATURE_COLUMNS))
    app = AppTest.from_string(source).run(timeout=30)
    assert not app.exception and not app.warning
    assert app.session_state["height"] == 1250
    assert pd.Timestamp(app.session_state["first_ema_time"]) == pd.Timestamp("2024-01-03 09:30")
    assert np.isfinite(app.session_state["first_rsi"])
    for name in ([*ml.FEATURE_COLUMNS, "macd_atr", "rsi14"] if with_context else ml.FEATURE_COLUMNS):
        assert f"{name}:" in app.session_state["price_hover"]
    original_rsi = app.session_state["first_rsi"]
    app.radio(key="ml_indicator_alignment_preview").set_value("Cierre (confirmación)").run()
    assert not app.exception and not app.warning
    assert pd.Timestamp(app.session_state["first_ema_time"]) == pd.Timestamp("2024-01-03 09:35")
    assert app.session_state["first_rsi"] == original_rsi
