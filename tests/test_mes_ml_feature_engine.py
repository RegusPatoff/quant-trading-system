from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_trading.research import (
    mes_fvab, mes_macd_mtf as macd, mes_ml_classifier as ml, mes_ml_feature_engine as engine,
    mes_ml_labels as labels, mes_orb, run_mes_ml_classifier as runner,
)
from quant_trading.research.catalog import Catalog
from quant_trading.research.volume_profile import build_profile


def test_estimated_volume_delta_uses_only_the_current_completed_bar():
    bars = pd.DataFrame({"open": [100., 102., 104.], "close": [101., 100., 104.], "volume": [8, 9, 11]})
    observed = engine.estimated_volume_delta(bars)
    assert observed.name == "volume_delta" and observed.tolist() == [8, -9, 0]
    bars.loc[2, ["close", "volume"]] = [105., 30]
    pd.testing.assert_series_equal(engine.estimated_volume_delta(bars).iloc[:2], observed.iloc[:2])


def prepared_days(days, minutes, size):
    sessions, windows, pieces = [], {}, []
    width = pd.Timedelta(minutes=minutes)
    for day, session_number in zip(days, range(len(days)), strict=True):
        opening = pd.Timestamp(f"{day} 09:30", tz=mes_orb.NY).tz_convert("UTC")
        index = pd.date_range(opening, periods=size, freq=width, name="bar_open_utc")
        close = 5000 + .25 * np.rint(72 * np.sin(np.arange(size) * np.pi / 8)) + .25 * session_number
        prices = pd.DataFrame({
            "open": close - .25, "high": close + 1., "low": close - .75, "close": close,
            "volume": 100 + 8 * session_number + np.arange(size),
        }, index=index)
        identity = {"publisher_id": 1, "instrument_id": 17, "contract_symbol": "MESH5"}
        windows[day] = opening, prices, identity
        sessions.append({"date": day, "issue": None})
        piece = prices.set_axis((index + width).rename("available_utc")).assign(
            bar_open_utc=index, session=day, segment=0, **identity,
        )
        pieces.append(piece)
    return macd.Prepared(sessions, windows, macd.indicators(pd.concat(pieces)), width)


def session_dates():
    start, end = date(2025, 2, 3), date(2025, 4, 10)
    return [day.date().isoformat() for day, _, issue in mes_fvab.calendar_sessions(start, end) if issue is None][:26]


@pytest.mark.parametrize("minutes", [1, 5])
def test_all_formulas_and_exact_column_order(minutes):
    days = session_dates()
    bars = prepared_days(days, minutes, 46).indicator
    out = ml.features(bars, feature_group="ALL", timeframe=minutes)
    today = bars.loc[bars.session.eq(days[-1])]
    slot = 35
    current = today.iloc[slot]
    previous = today.iloc[:slot]
    atr = current.atr
    close = current.close
    extent = current.high - current.low
    levels = build_profile(previous)
    vwap = (((previous.high + previous.low + previous.close) / 3) * previous.volume).sum() / previous.volume.sum()
    prior_sessions = bars.loc[bars.session.isin(days[-21:-1])].groupby("session").nth(slot)
    first_half_hour = today.iloc[:30 // minutes]
    rsi = ml.rsi_wilder(bars.close)
    macd_line = bars.close.ewm(span=12, adjust=False).mean() - bars.close.ewm(span=26, adjust=False).mean()
    ema9 = bars.close.ewm(span=9, adjust=False).mean()
    expected = {
        "macd_diff": (macd_line - macd_line.rolling(9).mean()).at[current.name],
        "rsi_change": rsi.diff().at[current.name],
        "price_vs_ema9": (close - ema9.at[current.name]) / close,
        "return_3_atr": (close - previous.close.iloc[-3]) / atr,
        "close_location": (close - current.low) / extent,
        "upper_wick_ratio": (current.high - max(current.open, close)) / extent,
        "lower_wick_ratio": (min(current.open, close) - current.low) / extent,
        "distance_high_12_atr": (close - previous.high.tail(12).max()) / atr,
        "distance_low_12_atr": (close - previous.low.tail(12).min()) / atr,
        "atr_pct": atr / close, "range_to_atr": extent / atr,
        "relative_volume": current.volume / prior_sessions.volume.median(),
        "volume_pressure_proxy": (2 * close - current.high - current.low) / extent
        * current.volume / previous.volume.tail(20).mean(),
        "distance_vah_atr": (close - levels.vah * mes_orb.TICK) / atr,
        "distance_val_atr": (close - levels.val * mes_orb.TICK) / atr,
        "distance_vwap_atr": (close - vwap) / atr,
        "minutes_from_open": (slot + 1) * minutes,
        "opening_range_position": (close - first_half_hour.low.min()) / (first_half_hour.high.max() - first_half_hour.low.min()),
    }
    assert out.columns.tolist() == list(expected)
    assert out.loc[current.name].to_dict() == pytest.approx(expected)
    for group in engine.GROUPS:
        single = ml.features(bars, feature_group=group, timeframe=minutes)
        pd.testing.assert_frame_equal(single, out[engine.columns(group)])
    pd.testing.assert_frame_equal(out[ml.FEATURE_COLUMNS], ml.features(bars))


@pytest.mark.parametrize("minutes", [1, 5])
def test_prefix_snapshots_opening_range_and_slot_causality(minutes):
    days = session_dates()
    bars = prepared_days(days, minutes, 40).indicator
    last = bars.loc[bars.session.eq(days[-1])]
    observed = ml.features(bars, feature_group="ALL", timeframe=minutes)
    boundary = last.index[30 // minutes - 1]
    assert observed.loc[last.index[last.index < boundary], "opening_range_position"].isna().all()
    assert pd.notna(observed.at[boundary, "opening_range_position"])
    assert observed.loc[last.index[0], engine.columns("VALUE")].isna().all()
    cut = last.index[-3]
    prefix = ml.features(bars.loc[:cut], feature_group="ALL", timeframe=minutes)
    pd.testing.assert_frame_equal(observed.loc[:cut], prefix)
    modified = bars.copy()
    modified.loc[cut, "volume"] *= 100
    value = ml.features(modified, feature_group="VALUE", timeframe=minutes)
    pd.testing.assert_series_equal(value.loc[cut], observed.loc[cut, engine.columns("VALUE")])
    with pytest.raises(ValueError, match="temporalidad"):
        ml.features(bars, feature_group="PRICE", timeframe=1 if minutes == 5 else 5)


def test_missing_sessions_slots_rollover_and_undefined_denominators():
    days = session_dates()
    bars = prepared_days(days, 5, 30).indicator
    latest = bars.loc[bars.session.eq(days[-1])]
    same_slot = latest.index[11]
    previous_day = bars.loc[bars.session.eq(days[-3])]
    with_gap = bars.drop(previous_day.index[11]).copy()
    with_gap = with_gap.drop(latest.index[3])
    with_gap.loc[latest.index[5:], "segment"] = 1
    inspect = latest.index[-1]
    with_gap.loc[inspect, ["open", "high", "low"]] = with_gap.at[inspect, "close"]
    with_gap.loc[inspect, "atr"] = 0.
    values = ml.features(with_gap, feature_group="ALL", timeframe=5)
    assert pd.isna(values.at[same_slot, "relative_volume"])
    assert pd.notna(values.at[latest.index[12], "relative_volume"])
    assert values.loc[latest.index[4], engine.columns("VALUE")].isna().all()
    assert pd.isna(values.at[latest.index[5], "opening_range_position"])
    assert values.loc[inspect, ["atr_pct", "range_to_atr", "close_location", "volume_pressure_proxy",
                                "upper_wick_ratio", "lower_wick_ratio"]].isna().all()
    missing_day = bars.loc[bars.session.ne(days[-3])]
    assert pd.isna(ml.features(missing_day, feature_group="VOLUME", timeframe=5).at[same_slot, "relative_volume"])
    rollover = bars.copy()
    rollover.loc[latest.index, ["segment", "instrument_id"]] = [2, 19]
    assert ml.features(rollover, feature_group="VOLUME", timeframe=5).loc[latest.index, "relative_volume"].isna().all()


@pytest.mark.parametrize("minutes,group", [(1, "ALL"), (5, "PRICE")])
def test_pipeline_training_prediction_catalog_and_order(tmp_path_factory, minutes, group, monkeypatch):
    for name in ("lightgbm", "pyarrow", "sklearn"):
        pytest.importorskip(name)
    folder = tmp_path_factory.mktemp("f")
    training = prepared_days(["2019-05-06", "2019-05-07", "2019-05-08"], minutes, 390 // minutes)
    validation = prepared_days(["2023-01-03", "2023-01-04", "2023-01-05"], minutes, 390 // minutes)
    metadata = lambda phase: {"start_ny": runner.PARTITIONS[phase][0], "end_ny_exclusive": runner.PARTITIONS[phase][1]}
    cols = engine.columns(group)
    context = runner.feature_context(runner.code_context())
    model = runner.train(training, metadata("training"), folder, minutes, context, feature_group=group)
    info = runner.model_info(model, minutes)
    assert info["label_rules"] == labels.PARAMETERS and info["features"] == cols
    assert info["feature_group"] == group and info["roundtrip_verified"]
    loaded = runner.load_model(model, info["experiment"])
    for estimator in loaded.values():
        assert estimator.feature_name() == cols
    expected, actual_labels, _, _ = runner.phase_frames(validation, "validation", feature_group=group, timeframe=minutes)
    _, baseline_labels, _, _ = runner.phase_frames(validation, "validation")
    pd.testing.assert_series_equal(actual_labels, baseline_labels)
    assert set(ml.FEATURE_COLUMNS).issubset(expected.columns)
    prediction = runner.prediction_bundle(validation, metadata("validation"), folder, "validation", info, loaded,
                                          context, create=True)
    archived = pd.read_parquet(prediction / "predictions.parquet")
    pd.testing.assert_frame_equal(archived[cols], expected[cols])
    direct = ml.infer(loaded, expected, feature_columns=cols)
    pd.testing.assert_frame_equal(archived[ml.DECISION_FIELDS], direct)
    with pytest.raises(ValueError, match="columnas"):
        ml.infer(loaded, expected, feature_columns=cols[::-1])
    catalog = Catalog(folder / "research.sqlite3")
    reports = {"validation": runner.load_json(prediction / "classification.json")}
    results = list(runner.backtest(catalog, folder, folder / "unused_data", validation, metadata("validation"),
                                   "validation", model, prediction, reports, minutes, (2,), 1, context,
                                   feature_group=group))
    [run] = [run for run in catalog.runs() if run["name"] == engine.experiment_name(group)]
    assert run["id"] == results[0].name and run["status"] == "completed"
    assert run["config"]["rules"]["feature_columns"] == cols and run["config"]["rules"]["execution_minutes"] == minutes
    assert run["config"]["rules"]["feature_group"] == group and run["config"]["rules"]["feature_version"] == engine.VERSION
    if group == "PRICE":
        app_test = pytest.importorskip("streamlit.testing.v1").AppTest
        monkeypatch.setenv("QUANT_CATALOG", str(catalog.path))
        dashboard = Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py"
        app = app_test.from_file(str(dashboard), default_timeout=25).run()
        app.checkbox(key="positive_runs_only").uncheck()
        app.selectbox(key="explorer_feature_group").set_value(group).run()
        assert not app.exception and any(item.label == f"Variables del grupo {group}" for item in app.expander)
