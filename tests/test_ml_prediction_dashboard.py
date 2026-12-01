"""Check display-only confidence filtering and prediction tooltips."""

from pathlib import Path
from runpy import run_path

import pytest

pd = pytest.importorskip("pandas")
subplots = pytest.importorskip("plotly.subplots")
pytest.importorskip("streamlit")

DASHBOARD = Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py"


@pytest.fixture(scope="module")
def dashboard():
    return run_path(str(DASHBOARD))


@pytest.fixture
def candles():
    stamps = pd.date_range("2024-01-02 15:00Z", periods=6, freq="5min")
    return pd.DataFrame({
        "available_utc": stamps, "bar_open_utc": stamps - pd.Timedelta(minutes=5),
        "close": 4700., "high": 4701., "low": 4699.,
        "score_long": [.48, .15, .15, .55, .50, float("nan")],
        "score_short": [.30, .60, .20, .20, .50, float("nan")],
        "score_flat": [.22, .25, .65, .25, .00, float("nan")],
        "pred_long": [0, 0, 0, 1, 0, 0], "pred_short": [0, 1, 0, 0, 0, 0],
        "decision": ["LOW_CONFIDENCE", "SHORT", "FLAT", "LONG", "FLAT", None],
        "target": [1, -1, 0, 1, 0, None],
    })


def markers(dashboard, candles, threshold, show_all=False, **visibility):
    signals = pd.DataFrame({"signal_utc": candles.available_utc.iloc[:5],
                            "status": ["low_confidence", "entry_risk", "neutral", "filled", "neutral"][:min(5, len(candles))]})
    figure = subplots.make_subplots(rows=3, cols=1)
    dashboard["ml_prediction_layers"](figure, candles, signals,
        {"prediction_long": True, "prediction_short": True, **visibility}, threshold=threshold, show_all=show_all)
    return {trace.name: trace for trace in figure.data if trace.name.startswith("Predicción ")}


def test_visual_threshold_defaults_match_archive_and_can_reveal_hidden_long(dashboard, candles):
    before = candles.copy(deep=True)
    original = markers(dashboard, candles, .55)
    assert len(original["Predicción LONG"].x) == candles.pred_long.sum() == 1
    assert len(original["Predicción SHORT"].x) == candles.pred_short.sum() == 1
    assert "Predicción FLAT" not in original
    lowered = markers(dashboard, candles, .48)
    assert len(lowered["Predicción LONG"].x) == 2
    assert markers(dashboard, candles, 1.) == {}
    pd.testing.assert_frame_equal(candles, before)


def test_show_all_includes_flat_ties_and_low_confidence_but_not_missing_scores(dashboard, candles):
    traces = markers(dashboard, candles, 1., show_all=True)
    assert {name: len(trace.x) for name, trace in traces.items()} == {
        "Predicción LONG": 2, "Predicción SHORT": 1, "Predicción FLAT": 2,
    }
    assert traces["Predicción FLAT"].customdata[-1][4] == "FLAT (empate)"
    assert traces["Predicción LONG"].customdata[0][5] == "LOW_CONFIDENCE"
    hidden = markers(dashboard, candles, .55, show_all=True, prediction_long=False, prediction_flat=False)
    assert set(hidden) == {"Predicción SHORT"}


def test_hover_keeps_scores_winner_and_historical_rejection_separate(dashboard, candles):
    traces = markers(dashboard, candles, .48, show_all=True)
    long = traces["Predicción LONG"]
    assert list(long.customdata[0][1:7]) == [.48, .30, .22, "LONG", "LONG", "LOW_CONFIDENCE"]
    assert list(long.customdata[0][7:]) == ["low_confidence", 4700.]
    assert traces["Predicción SHORT"].customdata[0][7] == "entry_risk"
    for text in ("Score LONG", "Score SHORT", "Score FLAT", "Ganadora", "Estado histórico", "Decisión archivada"):
        assert text in long.hovertemplate
    assert pd.Timestamp(long.x[0]) == pd.Timestamp("2024-01-02 10:00")


def test_candle_marker_styles_match_labels_and_keep_entries_at_their_fill(dashboard, candles):
    labels = subplots.make_subplots()
    dashboard["add_local_extrema_markers"](labels, candles, "Iniciales")
    initial = {trace.name: trace for trace in labels.data}
    chart = subplots.make_subplots(rows=3, cols=1)
    entries = candles.loc[[3, 1], ["available_utc", "close"]].rename(
        columns={"available_utc": "entry_utc", "close": "entry"},
    ).assign(direction=[1, -1])
    dashboard["ml_prediction_layers"](
        chart, candles, pd.DataFrame({"signal_utc": entries.entry_utc, "status": "filled"}),
        {"target_long": True, "target_short": True, "prediction_long": True, "prediction_short": True},
        threshold=.55,
    )
    dashboard["trade_fill_markers"](chart, entries, directional=True, exits=False)
    traces = {trace.name: trace for trace in chart.data}
    for side, direction, symbol in (("LONG", 1, "arrow-up"), ("SHORT", -1, "arrow-down")):
        label = initial[f"Iniciales · {side}"]
        target = traces[f"Target {side} retrospectivo"]
        prediction = traces[f"Predicción {side}"]
        entry = traces[f"Entrada {side}"]
        assert target.marker == label.marker
        assert target.marker.symbol == symbol and list(target.y) == list(label.y)
        assert prediction.marker.symbol == "diamond-open" and prediction.marker.line.width == 2
        assert entry.marker.size > target.marker.size and entry.marker.symbol.startswith("triangle-")
        assert list(prediction.x) == list(entry.x) and list(entry.y) == [4700.]
        assert prediction.customdata[0][8] == entry.y[0]
        assert direction * (prediction.y[0] - target.y[0]) < 0


def test_travel_target_markers_distinguish_kept_and_unavailable(dashboard, candles):
    bars = candles.set_index("available_utc").assign(
        travel_status=["kept", "low_travel", None, "incomplete_window", None, None],
        travel_net_points=[2., .5, None, None, None, None],
        travel_net_atr=[1.5, .25, None, None, None, None],
    )
    figure = subplots.make_subplots()
    dashboard["add_local_extrema_markers"](figure, bars, "Todas")
    traces = {trace.name: trace for trace in figure.data}
    assert list(traces["Conservadas"].x) == [pd.Timestamp("2024-01-02 09:55")]
    assert traces["Conservadas"].marker.symbol == "circle"
    assert traces["Eliminadas"].marker.symbol == "x"
    assert "Poco recorrido" in traces["Eliminadas"].customdata[0][1]
    assert "Ventana incompleta" in traces["Eliminadas"].customdata[1][1]


@pytest.mark.parametrize("threshold", [-.01, 1.01, float("nan")])
def test_visual_threshold_rejects_invalid_values(dashboard, candles, threshold):
    with pytest.raises(ValueError, match="umbral"):
        dashboard["ml_visual_predictions"](candles, threshold)


def test_missing_scores_do_not_become_flat_predictions(dashboard, candles):
    assert markers(dashboard, candles.iloc[-1:], .55, show_all=True) == {}


def test_target_hover_explains_label_costs_both_directions_and_causal_features(dashboard, candles):
    data = candles.iloc[:1].assign(macd_diff=.125, rsi_change=-2.5, price_vs_ema9=-.0005)
    before = data.copy(deep=True)
    events = pd.DataFrame({"available_utc": [data.available_utc.iloc[0]] * 2, "direction": [1, -1],
                           "status": "filled", "entry": 4700.5, "exit": [4710.5, 4692.5],
                           "reason": "target_touch", "net_usd": [48.5, 38.5], "fees_usd": 1.5})
    rules = {"confidence_threshold": .55, "label_rules": {"positive": "target_touch at 2R and net_usd > 0",
             "slippage_ticks": 2, "commission_per_side": .75}}
    features = ["macd_diff", "rsi_change", "price_vs_ema9"]
    figure = subplots.make_subplots(rows=3, cols=1)
    dashboard["ml_prediction_layers"](figure, data,
        pd.DataFrame({"signal_utc": data.available_utc, "status": "low_confidence"}),
        {"target_long": True}, threshold=.45, label_events=events, rules=rules, features=features)
    target, = [trace for trace in figure.data if trace.name.startswith("Target ")]
    assert pd.Timestamp(target.x[0]) == pd.Timestamp("2024-01-02 09:55")
    assert pd.Timestamp(target.customdata[0][0]) == data.available_utc.iloc[0]
    detail = target.customdata[0][1]
    for expected in ("2R", "+48.50 USD", "target_touch", "mayor P&L neto", "+38.50 USD",
                     "2 ticks", "0.75 USD por lado", "55.0%", "45.0%", "no etiqueta targets",
                     "macd_diff: 0.125", "rsi_change: -2.5", "price_vs_ema9: -0.0005", "10:00 NY"):
        assert expected in detail
    pd.testing.assert_frame_equal(data, before)


def test_target_without_label_events_reports_missing_pnl(dashboard, candles):
    row = next(candles.itertuples())
    detail = dashboard["ml_target_details"](row, 1, {},
        {"label_rules": {"positive": "net_usd > 0"}}, ["macd_diff"], None)
    assert "P&L neto &gt; 0 USD" in detail
    assert "P&L hipotético: no disponible" in detail
    assert "macd_diff: no disponible" in detail
    assert "2R" not in detail


@pytest.mark.parametrize("with_extrema", [False, True])
def test_streamlit_controls_use_run_threshold_and_update_display_only(with_extrema):
    from streamlit.testing.v1 import AppTest

    source = '''
from runpy import run_path
import pandas as pd
import streamlit as st
from plotly.subplots import make_subplots
dashboard = run_path(DASHBOARD_PATH)
namespace = dashboard["ml_candle_view"].__globals__
stamps = pd.date_range("2024-01-02 15:00Z", periods=3, freq="5min")
data = pd.DataFrame({"available_utc": stamps, "bar_open_utc": stamps-pd.Timedelta(minutes=5),
    "session": "2024-01-02", "open": 4699., "close": 4700., "high": 4701., "low": 4698.,
    "volume": 25, "macd_diff": 0.,
    "score_long": [.48, .15, .15], "score_short": [.30, .60, .20], "score_flat": [.22, .25, .65],
    "pred_long": 0, "pred_short": [0, 1, 0], "decision": ["LOW_CONFIDENCE", "SHORT", "FLAT"], "target": [1, -1, 0]})
namespace["read_macd_indicator"] = lambda run: data.copy()
namespace["read_trades"] = lambda run: pd.DataFrame({"entry_utc": pd.Series(dtype="datetime64[ns, UTC]")})
namespace["read_table"] = lambda *args: pd.DataFrame({"signal_utc": stamps, "status": ["low_confidence", "entry_risk", "neutral"]})
events = pd.DataFrame({"available_utc": [stamps[0], stamps[0], stamps[1], stamps[2]], "direction": [1, -1, -1, 1],
    "net_usd": [48.5, 12., None, 100.], "reason": ["target_touch", "stop", None, "trailing_stop"],
    "status": ["filled", "filled", "entry_risk", "filled"],
    "close_extremum_zone": [True, True, False, False], "wick_extremum": [False, False, True, False],
    "label_status": ["labeled_close", "direction_conflict", "unfillable", "profitable_outside_extrema"]})
namespace["read_ml_label_events"] = lambda *args: events.copy()
namespace["minute_candle_figure"] = lambda *args, **kwargs: make_subplots(rows=3, cols=1)
namespace["trade_fill_markers"] = lambda *args, **kwargs: None
def capture(figure, *args, **kwargs):
    st.session_state["markers"] = {trace.name: len(trace.x) for trace in figure.data if trace.name.startswith("Predicción ")}
    labels = [trace for trace in figure.data if trace.name.startswith(("Target ", "Iniciales · "))
              or trace.name in ("Conservadas", "Eliminadas")]
    st.session_state["targets"] = [trace.customdata[0][1] for trace in labels]
    st.session_state["target_markers"] = {trace.name: (trace.marker.symbol, len(trace.x)) for trace in labels}
    st.session_state["eliminated_details"] = [row[1] for trace in labels if trace.name == "Eliminadas"
                                             for row in trace.customdata]
namespace["show_candle_chart"] = capture
run_id = st.selectbox("Ejecución de prueba", ["A", "B"])
dashboard["ml_candle_view"]({"id": run_id, "config": {"start_ny": "2024-01-01", "end_ny_exclusive": "2026-01-01",
    "rules": {"feature_columns": ["macd_diff"], "execution_minutes": 5, "confidence_threshold": .55 if run_id == "A" else .60,
        "label_rules": {"method": "local_extrema_then_simulated_net_pnl" if WITH_EXTREMA else "independent_hypothetical_entries",
                        "positive": "net_usd > 0" if WITH_EXTREMA else "target_touch at 2R and net_usd > 0",
                        "slippage_ticks": 2, "commission_per_side": .75}}}})
'''.replace("DASHBOARD_PATH", repr(str(DASHBOARD))).replace("WITH_EXTREMA", repr(with_extrema))
    app = AppTest.from_string(source).run(timeout=30)
    assert not app.exception
    assert app.number_input(key="ml_visual_threshold_A").value == pytest.approx(55.)
    assert app.session_state["markers"] == {"Predicción SHORT": 1}
    assert app.checkbox(key="ml_show_target_long").value and app.checkbox(key="ml_show_target_short").value
    if with_extrema:
        assert app.session_state["target_markers"] == {
            "Iniciales · LONG": ("arrow-up", 1), "Iniciales · SHORT": ("arrow-down", 2),
            "Conservadas": ("circle", 1), "Eliminadas": ("x", 2),
        }
        assert "Conflicto con la dirección opuesta" in app.session_state["eliminated_details"][0]
        assert "Riesgo inicial fuera del rango permitido" in app.session_state["eliminated_details"][1]
        options = app.radio(key="ml_target_display_A")
        for mode, names in (("Iniciales", {"Iniciales · LONG", "Iniciales · SHORT"}),
                            ("Conservadas", {"Conservadas"}), ("Eliminadas", {"Eliminadas"})):
            options.set_value(mode).run()
            assert not app.exception
            assert set(app.session_state["target_markers"]) == names
            assert app.session_state["markers"] == {"Predicción SHORT": 1}
        options.set_value("Todas").run()
        app.checkbox(key="ml_show_target_short").uncheck().run()
        assert set(app.session_state["target_markers"]) == {"Iniciales · LONG", "Conservadas"}
    app.number_input(key="ml_visual_threshold_A").set_value(48.).run()
    assert not app.exception
    assert app.session_state["markers"] == {"Predicción LONG": 1, "Predicción SHORT": 1}
    app.selectbox(key="ml_prediction_mode_A").select("Todas (sin filtro de confianza)").run()
    assert not app.exception
    assert app.session_state["markers"] == {"Predicción LONG": 1, "Predicción SHORT": 1, "Predicción FLAT": 1}
    app.checkbox(key="ml_show_target_long").check().run()
    assert not app.exception
    assert "+48.50 USD" in app.session_state["targets"][0]
    assert "macd_diff: 0" in app.session_state["targets"][0]
    assert "Delta estimado: +25 contratos" in app.session_state["targets"][0]
    app.number_input(key="ml_visual_threshold_A").set_value(100.).run()
    assert not app.exception
    assert app.session_state["markers"] == {"Predicción LONG": 1, "Predicción SHORT": 1, "Predicción FLAT": 1}
    app.selectbox[0].select("B").run()
    assert not app.exception
    assert app.number_input(key="ml_visual_threshold_B").value == pytest.approx(60.)
