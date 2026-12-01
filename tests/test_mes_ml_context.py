"""Verify the five-feature variant preserves frozen labels, costs and model parameters."""

from pathlib import Path
from runpy import run_path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
pytest.importorskip("pyarrow")

from quant_trading.research import mes_macd_mtf as macd, mes_ml_classifier as ml, mes_ml_multiclass as multi
from quant_trading.research import run_mes_ml_balanced as balanced, run_mes_ml_classifier as runner


@pytest.fixture
def indicator():
    stamps = pd.date_range("2021-01-04 14:35Z", periods=240, freq="5min", name="available_utc")
    close = 4000 + np.arange(240) * .01 + np.sin(np.arange(240) / 3) * 3
    return macd.indicators(pd.DataFrame({"close": close, "open": close - .25, "high": close + .5,
        "low": close - .5, "volume": 100, "segment": 1, "session": stamps.strftime("%Y-%m-%d"),
        "bar_open_utc": stamps - pd.Timedelta(minutes=5)}, index=stamps))


@pytest.fixture
def reference(tmp_path, indicator):
    matrix = indicator.join(ml.features(indicator)).dropna(subset=ml.FEATURE_COLUMNS)
    target = pd.Series(np.resize([-1, 0, 0, 1], len(matrix)), index=matrix.index, dtype="Int8", name="target")
    target.iloc[-1] = pd.NA
    events = pd.DataFrame({"available_utc": matrix.index.repeat(2), "direction": [1, -1] * len(matrix), "status": "filled"})
    metadata = {"end_ny_exclusive": "2023-01-01", "snapshot_report_sha256": "same"}
    config = {"experiment": ml.MULTICLASS_2R, "comparison_variant": multi.BALANCED_STRATEGY,
        "model_options": multi.MODEL_OPTIONS | {"class_weight": "balanced"}, "training": metadata,
        "partitions": runner.PARTITIONS, "timeframe": 5, "features": ml.FEATURE_COLUMNS,
        "feature_version": ml.FEATURE_VERSION, "feature_rules": ml.FEATURE_RULES,
        "label_rules": ml.PNL_LABEL_SCHEMAS[ml.MULTICLASS_2R], "class_order": multi.CLASSES}
    directory = tmp_path / "models" / runner.digest(config)

    def write(path):
        model = multi.fit(matrix, target, class_weight="balanced")
        scores = multi.infer(model.booster_, matrix, .55)
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        runner.persist_phase(path, "training", matrix, target, events, scores,
            runner.labeled_report(scores, target, events, None, multiclass=True), directory.name)
        runner.dump(path / "training.json", config | {"model_id": directory.name, "model_parameters": model.get_params(),
                    "confidence_selection": {"threshold": .55}})

    runner.publish_bundle(directory, "training", (*runner.DATA_FILES, multi.MODEL_FILE, "training.json"), write)
    return directory, metadata


def test_context_features_are_causal_and_keep_original_definitions(indicator):
    full = multi.context_features(indicator)
    assert full.columns.tolist() == multi.CONTEXT_FEATURE_COLUMNS
    pd.testing.assert_frame_equal(full[ml.FEATURE_COLUMNS], ml.features(indicator))
    np.testing.assert_allclose(full.macd_atr, indicator.macd / indicator.atr, equal_nan=True)
    np.testing.assert_allclose(full.rsi14, ml.rsi_wilder(indicator.close), equal_nan=True)
    prefix = multi.context_features(macd.indicators(indicator.iloc[:100]))
    pd.testing.assert_frame_equal(prefix, full.iloc[:100])
    assert multi.context_features(indicator.assign(atr=0)).macd_atr.isna().all()


def test_context_training_preserves_parameters_labels_and_reference(reference, tmp_path, indicator):
    directory, metadata = reference
    before = {path.name: runner.file_hash(path) for path in directory.iterdir()}
    output = balanced.train_reference(directory, tmp_path, {"test": True},
                                      context_indicator=indicator, context_metadata=metadata)
    info = runner.model_info(output, 5)
    original = runner.model_info(directory, 5)
    assert info["features"] == multi.CONTEXT_FEATURE_COLUMNS
    assert info["comparison_variant"] == multi.CONTEXT_STRATEGY
    assert info["model_parameters"] == original["model_parameters"]
    assert info["confidence_selection"]["threshold"] == .55
    assert not info["confidence_selection"]["retuned"]
    for name in ("labels.parquet", "label_events.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(output / name), pd.read_parquet(directory / name))
    original_matrix = pd.read_parquet(directory / "features.parquet")
    expanded = pd.read_parquet(output / "features.parquet")
    pd.testing.assert_frame_equal(expanded[original_matrix.columns], original_matrix)
    assert before == {path.name: runner.file_hash(path) for path in directory.iterdir()}
    model = runner.load_model(output, ml.MULTICLASS_2R)
    assert model.feature_name() == multi.CONTEXT_FEATURE_COLUMNS
    first = multi.infer(model, expanded, .55, feature_columns=multi.CONTEXT_FEATURE_COLUMNS)
    pd.testing.assert_frame_equal(first, multi.infer(model, expanded.assign(target=-999), .55,
        feature_columns=multi.CONTEXT_FEATURE_COLUMNS), check_exact=True)
    with pytest.raises(ValueError, match="orden"):
        multi.infer(model, expanded, .55)


def test_context_requires_matching_training_dataset(reference, tmp_path, indicator):
    directory, _ = reference
    with pytest.raises(ValueError, match="exactamente"):
        balanced.train_reference(directory, tmp_path, {}, context_indicator=indicator, context_metadata={"other": True})


def test_feature_study_trains_two_variables_then_appends_causal_profile(reference, tmp_path, indicator):
    directory, metadata = reference
    contextual = balanced.train_reference(directory, tmp_path, {}, context_indicator=indicator,
                                          context_metadata=metadata)
    reduced = balanced.train_reference(contextual, tmp_path, {}, context_metadata=metadata,
                                       study=multi.CONTEXT_ONLY_STRATEGY)
    base = pd.read_parquet(reduced / "features.parquet")
    extra = pd.DataFrame({"vah": 4002., "val": 3998., "poc": 4000.}, index=base.index)
    extra.loc[base.index[0], :] = np.nan
    levels = balanced.train_reference(reduced, tmp_path, {}, context_metadata=metadata,
                                      study=multi.PROFILE_LEVELS_STRATEGY, study_values=extra)
    model = runner.load_model(reduced, ml.MULTICLASS_2R)
    assert model.feature_name() == ["macd_atr", "rsi14"]
    assert runner.load_model(levels, ml.MULTICLASS_2R).feature_name() == ["macd_atr", "rsi14", "vah", "val", "poc"]
    for name in ("labels.parquet", "label_events.parquet"):
        pd.testing.assert_frame_equal(pd.read_parquet(contextual / name), pd.read_parquet(levels / name))
    actual = pd.read_parquet(levels / "features.parquet")
    pd.testing.assert_frame_equal(actual[base.columns], base)
    pd.testing.assert_frame_equal(actual[extra.columns], extra)
    with pytest.raises(ValueError, match="observaciones causales"):
        balanced.attach_study_columns(base, multi.PROFILE_LEVELS_STRATEGY, extra.iloc[1:])


def test_context_rejects_missing_warmup_or_nonfinite_inputs(indicator):
    matrix = indicator.join(ml.features(indicator)).dropna(subset=ml.FEATURE_COLUMNS)
    with pytest.raises(ValueError, match="coinciden"):
        balanced.enrich_matrix(matrix, macd.indicators(indicator.iloc[80:]))
    with pytest.raises(ValueError, match="finitos"):
        balanced.enrich_matrix(matrix, indicator.assign(atr=0))


def test_price_candle_hover_shows_all_five_features_at_its_close(indicator):
    pytest.importorskip("streamlit")
    dashboard = run_path(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py"))
    row = indicator.join(multi.context_features(indicator)).dropna(subset=multi.CONTEXT_FEATURE_COLUMNS).iloc[:1]
    bars = row.rename(columns={"bar_open_utc": "bar_start_utc"}).assign(available_utc=row.index)
    before = bars.copy(deep=True)
    figure = dashboard["minute_candle_figure"](bars, macd_panel=True, price_minutes=5,
                                               feature_columns=multi.CONTEXT_FEATURE_COLUMNS)
    price = next(trace for trace in figure.data if trace.text is not None)
    for name in multi.CONTEXT_FEATURE_COLUMNS:
        assert f"{name}: {bars[name].iloc[0]:.8g}" in price.text[0]
    assert "Variables al cierre de esta vela" in price.text[0]
    assert pd.Timestamp(price.x[0]) == bars.bar_start_utc.iloc[0].tz_convert("America/New_York").tz_localize(None)
    pd.testing.assert_frame_equal(bars, before)
