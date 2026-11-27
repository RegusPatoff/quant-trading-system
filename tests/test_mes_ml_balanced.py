"""Regression checks for the isolated class-weight comparison."""

from pathlib import Path
from runpy import run_path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
pytest.importorskip("pyarrow")

from quant_trading.research import mes_ml_classifier as ml, mes_ml_multiclass as multi
from quant_trading.research import run_mes_ml_balanced as balanced, run_mes_ml_classifier as runner


@pytest.fixture
def reference(tmp_path):
    size = 240
    index = pd.date_range("2021-01-04 15:00Z", periods=size, freq="5min", name="available_utc")
    target = pd.Series(np.tile([-1, 0, 0, 0, 0, 1], 40), index=index, dtype="Int8", name="target")
    target.iloc[-1] = pd.NA
    matrix = pd.DataFrame({"macd_diff": np.sin(np.arange(size)), "rsi_change": np.cos(np.arange(size)),
                           "price_vs_ema9": np.arange(size) / size, "session": index.strftime("%Y-%m-%d")}, index=index)
    events = pd.DataFrame({"available_utc": index.repeat(2), "direction": [1, -1] * size, "status": "filled"})
    config = {"experiment": ml.MULTICLASS_2R, "training": {"end_ny_exclusive": "2023-01-01",
               "snapshot_report_sha256": "snapshot"}, "partitions": runner.PARTITIONS, "timeframe": 5,
              "features": ml.FEATURE_COLUMNS, "feature_version": ml.FEATURE_VERSION, "feature_rules": ml.FEATURE_RULES,
              "label_rules": ml.PNL_LABEL_SCHEMAS[ml.MULTICLASS_2R], "class_order": multi.CLASSES,
              "model_options": multi.MODEL_OPTIONS}
    directory = tmp_path / "models" / runner.digest(config)

    def write(path):
        model = multi.fit(matrix, target)
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        scores = multi.infer(model.booster_, matrix, .55)
        report = runner.labeled_report(scores, target, events, None, multiclass=True)
        runner.persist_phase(path, "training", matrix, target, events, scores, report, directory.name)
        runner.dump(path / "training.json", config | {"model_id": directory.name,
                    "model_parameters": model.get_params(), "confidence_selection": {"threshold": .55}})

    runner.publish_bundle(directory, "training", (*runner.DATA_FILES, multi.MODEL_FILE, "training.json"), write)
    return directory, matrix, target


def test_balanced_training_changes_only_weights_and_preserves_reference(reference, tmp_path):
    directory, matrix, target = reference
    before = {file.name: runner.file_hash(file) for file in directory.iterdir()}
    path = balanced.train_reference(directory, tmp_path, {"test": True})
    info = runner.model_info(path, 5)
    original = runner.model_info(directory, 5)
    assert info["model_parameters"] == original["model_parameters"] | {"class_weight": "balanced"}
    assert info["confidence_selection"] == {"threshold": .55, "selection": "fixed_reference_threshold", "retuned": False}
    assert info["roundtrip_verified"]
    for side, count in target.dropna().value_counts().items():
        assert info["class_counts"][str(side)] == count
        assert info["class_weights"][str(side)] * count == pytest.approx(target.notna().sum() / 3)
    pd.testing.assert_frame_equal(pd.read_parquet(path / "features.parquet"), pd.read_parquet(directory / "features.parquet"))
    pd.testing.assert_frame_equal(pd.read_parquet(path / "labels.parquet"), pd.read_parquet(directory / "labels.parquet"))
    assert before == {file.name: runner.file_hash(file) for file in directory.iterdir()}
    assert balanced.train_reference(directory, tmp_path, {"test": True}) == path
    assert multi.MODEL_OPTIONS.get("class_weight") is None
    assert runner.load_json(directory / "training.json")["model_parameters"]["class_weight"] is None


def test_archived_partitions_reject_holdout_and_tampering(reference):
    directory, _, _ = reference
    file = directory / "features.parquet"
    matrix = pd.read_parquet(file)
    matrix["session"] = "2026-01-02"
    matrix.to_parquet(file)
    manifest = runner.load_json(directory / "manifest.json")
    manifest["sha256"][file.name] = runner.file_hash(file)
    runner.dump(directory / "manifest.json", manifest)
    with pytest.raises(ValueError, match="partición"):
        balanced.archived_frames(directory, "training")
    (directory / "features.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifiesto"):
        balanced.archived_frames(directory, "training")


def test_weight_option_rejects_unsupported_values():
    with pytest.raises(ValueError, match="class_weight"):
        multi.fit(None, None, class_weight="custom")


def test_balanced_dashboard_is_recognized():
    pytest.importorskip("streamlit")
    dashboard = run_path(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py"))
    assert multi.BALANCED_STRATEGY in dashboard["ML_EXPERIMENTS"]
