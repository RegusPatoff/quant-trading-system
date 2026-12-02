"""Training and validation labels are readable through actual linked dashboard artifacts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from quant_trading.research import mes_macd_mtf as macd, mes_ml_classifier as ml
from quant_trading.research import run_mes_ml_classifier as runner, run_mes_ml_volume_delta as strategy
from quant_trading.research import run_mes_macd_mtf as archive
from quant_trading.research.catalog import Catalog
from quant_trading.research.dashboard_data import read_ml_label_events, read_ml_training_predictions


@pytest.fixture
def displayed_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("v")
    model_id, prediction_id = "a" * 64, "b" * 64
    model, prediction = root / "models" / model_id, root / "predictions" / model_id / prediction_id
    _, rules = strategy.strategy_rules(12, atr1_h5=True)

    def frame(day):
        index = pd.date_range(f"{day} 14:35Z", periods=78, freq="5min", name="available_utc")
        close = 4700 + np.sin(np.arange(78) / 3) * 3
        raw = pd.DataFrame({"open": close-.1, "high": close+.5, "low": close-.5, "close": close,
            "volume": 100, "session": day, "segment": 1, "publisher_id": 1, "instrument_id": 17,
            "contract_symbol": None, "bar_open_utc": index-pd.Timedelta(minutes=5)}, index=index)
        indicator = macd.indicators(raw)
        matrix = indicator[runner.META].join(ml.features(indicator)).assign(relative_volume=1., volume_pressure_proxy=.2, volume_delta=100)
        target = pd.Series(np.resize([1, 0, -1], len(index)), index=index, dtype="Int8", name="target")
        scores = pd.DataFrame({"score_long": .6, "score_short": .25, "score_flat": .15, "pred_long": 0,
            "pred_short": 0, "predicted_class": 1, "confidence": .6, "confidence_rejected": True}, index=index)
        events = pd.DataFrame({"available_utc": index.repeat(2), "direction": [1,-1]*len(index),
            "session": day, "status": "filled", "reason": "label_horizon", "entry": 4700., "exit": 4702.,
            "net_usd": 8.5, "fees_usd": 1.5, "close_extremum_zone": True, "wick_extremum": False,
            "label_status": "labeled_close"})
        return indicator, matrix, target, events, scores

    training_info = {"model_id": model_id, "training": {"start_ny": "2019-05-06", "end_ny_exclusive": "2023-01-01"}}

    def write_model(path):
        _, matrix, target, events, scores = frame("2021-01-04")
        runner.persist_phase(path, "training", matrix, target, events, scores, {}, model_id)
        runner.dump(path / "training.json", training_info)

    runner.publish_bundle(model, "training", (*runner.DATA_FILES, "training.json"), write_model)
    metadata = {"start_ny": "2023-01-01", "end_ny_exclusive": "2024-01-01"}

    def write_prediction(path):
        _, matrix, target, events, scores = frame("2023-01-03")
        runner.persist_phase(path, "validation", matrix, target, events, scores, {}, model_id)
        runner.dump(path / "prediction_config.json", {"phase": "validation", "dataset": metadata, "model_id": model_id})

    runner.publish_bundle(prediction, "prediction", (*runner.DATA_FILES, "prediction_config.json"), write_prediction)
    path = root / "runs" / "ATR1" / ("c" * 64)
    config = {"experiment": strategy.ATR1_H5_NAME, "rules": rules, "dataset": metadata, "period": "ml_validation",
        "start_ny": metadata["start_ny"], "end_ny_exclusive": metadata["end_ny_exclusive"],
        "model_id": model_id, "prediction_id": prediction_id, "validation_protocol": {"fold": "fixed_2019_2022"},
        "training_manifest_sha256": runner.file_hash(model / "manifest.json"),
        "prediction_manifest_sha256": runner.file_hash(prediction / "manifest.json")}
    indicator, _, _, _, _ = frame("2023-01-03")
    scored = pd.read_parquet(prediction / "predictions.parquet")
    chart = indicator[runner.META].join(scored.drop(columns=runner.META))
    signals = pd.DataFrame({"signal_utc": indicator.index, "direction": 0, "status": "low_confidence"})
    trades = pd.DataFrame(columns=["signal_utc", "entry_utc", "exit_utc", "direction", "entry", "exit", "reason", "net_usd"])
    archive.publish(path, config, {}, signals, trades,
        pd.DataFrame({"timestamp_utc": indicator.index, "equity_usd": 100000., "drawdown_usd": 0.}), chart, {}, None)
    catalog = Catalog(root / "research.sqlite3")
    experiment = catalog.create(strategy.ATR1_H5_NAME, "ATR1-H5", "MES", "Synthetic UI check")
    catalog.import_run(experiment, path)
    return catalog, catalog.runs(experiment)[0]


def test_readers_distinguish_training_and_validation_and_detect_tampering(displayed_run):
    _, run = displayed_run
    data, metadata = read_ml_training_predictions(run)
    assert data.session.unique().tolist() == ["2021-01-04"]
    assert metadata["end_ny_exclusive"] == "2023-01-01"
    for training, day in ((True, "2021-01-04"), (False, "2023-01-03")):
        events = read_ml_label_events(run | ({"label_phase": "training"} if training else {}),
            pd.Timestamp(f"{day} 14:30Z"), pd.Timestamp(f"{day} 21:00Z"))
        assert len(events) == 156 and events.period.eq("training" if training else "validation").all()
    (run["artifact_dir"].parents[2] / "models" / run["config"]["model_id"] / "training.json").write_text("changed")
    with pytest.raises(ValueError, match="entrenamiento"):
        read_ml_training_predictions(run)


def test_streamlit_training_and_validation_show_labels_and_features(displayed_run):
    catalog, run = displayed_run
    dashboard = Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py"
    source = '''
from runpy import run_path
import streamlit as st
from quant_trading.research.catalog import Catalog
d = run_path(DASHBOARD)
def capture(figure, *args, **kwargs):
    figure.to_json()
    st.session_state["target_markers"] = sum(len(trace.x) for trace in figure.data if (trace.name or "").startswith("Iniciales"))
    st.session_state["hover"] = next(trace.text[0] for trace in figure.data if trace.text is not None)
d["ml_candle_view"].__globals__["show_candle_chart"] = capture
d["ml_candle_view"](Catalog(CATALOG).runs()[0])
'''.replace("DASHBOARD", repr(str(dashboard))).replace("CATALOG", repr(str(catalog.path)))
    app = AppTest.from_string(source).run(timeout=30)
    assert not app.exception
    assert app.selectbox(key="ml_session_date_False").value == "2023-01-03"
    assert app.session_state["target_markers"] > 0
    app.radio(key=f"ml_data_source_{run['id']}").set_value("Entrenamiento").run(timeout=30)
    assert not app.exception
    assert app.selectbox(key="ml_session_date_True").value == "2021-01-04"
    assert app.session_state["target_markers"] > 0
    assert "Delta estimado: +100 contratos" in app.session_state["hover"]
    assert not any("P&L de las etiquetas" in message.value for message in app.warning)
