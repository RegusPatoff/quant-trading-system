"""Verify label provenance and UTC association before displaying hypothetical P&L."""

import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from quant_trading.research.catalog import file_hash
from quant_trading.research.dashboard_data import read_ml_label_events


@pytest.fixture
def linked_events(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("l")
    model_id, prediction_id = "a" * 64, "b" * 64
    folder = tmp_path / "predictions" / model_id / prediction_id
    folder.mkdir(parents=True)
    stamps = pd.to_datetime(["2024-01-02 15:00Z", "2024-01-02 15:00Z", "2024-01-03 15:00Z"], utc=True)
    pd.DataFrame({"available_utc": stamps, "direction": [1, -1, 1], "period": "diagnostic",
                  "reason": ["target_touch", "stop", "target_touch"], "net_usd": [48.5, -26.5, 31.]}).to_parquet(
                      folder / "label_events.parquet", index=False)
    prediction = {"model_id": model_id, "phase": "diagnostic", "dataset": {"snapshot": "same"}}
    (folder / "prediction_config.json").write_text(json.dumps(prediction))
    manifest = {"id": prediction_id, "type": "prediction", "sha256": {
        name: file_hash(folder / name) for name in ("label_events.parquet", "prediction_config.json")}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    run = {
        "artifact_dir": tmp_path / "runs" / "strategy" / ("c" * 64),
        "config": {"model_id": model_id, "prediction_id": prediction_id, "period": "ml_diagnostic",
                   "dataset": prediction["dataset"], "prediction_manifest_sha256": file_hash(folder / "manifest.json")}}
    left, right = pd.Timestamp("2024-01-02 14:30Z"), pd.Timestamp("2024-01-02 21:00Z")
    return run, folder, left, right


def test_reads_matching_bar_outcomes_only_without_modifying_files(linked_events):
    run, folder, left, right = linked_events
    before = {path.name: file_hash(path) for path in folder.iterdir()}
    events = read_ml_label_events(run, left, right)
    assert events.direction.tolist() == [1, -1]
    assert events.net_usd.tolist() == [48.5, -26.5]
    assert events.available_utc.eq(pd.Timestamp("2024-01-02 15:00Z")).all()
    assert before == {path.name: file_hash(path) for path in folder.iterdir()}


@pytest.mark.parametrize("field,value", [("period", "ml_validation"), ("dataset", {"snapshot": "other"})])
def test_rejects_another_period_or_dataset(linked_events, field, value):
    run, _, left, right = linked_events
    run["config"][field] = value
    with pytest.raises(ValueError, match="periodo y dataset"):
        read_ml_label_events(run, left, right)


@pytest.mark.parametrize("name", ["label_events.parquet", "prediction_config.json", "manifest.json"])
def test_rejects_modified_label_artifacts(linked_events, name):
    run, folder, left, right = linked_events
    with (folder / name).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="manifiesto"):
        read_ml_label_events(run, left, right)
