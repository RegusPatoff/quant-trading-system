"""Chronological guards and independent walk-forward orchestration checks."""

import pandas as pd
import pytest

from quant_trading.research import run_mes_atr1_h5_walkforward as wf, run_mes_ml_classifier as runner


def test_frozen_protocol_is_forward_only_and_does_not_open_2026():
    assert sum(map(len, wf.EVALUATIONS.values())) == 7
    assert len(wf.FOLDS) == 5
    for year, folds in wf.EVALUATIONS.items():
        start, end = wf.year_bounds(year)
        assert end <= "2026-01-01"
        for fold in folds:
            left, right = wf.FOLDS[fold]
            assert left < right <= start
    with pytest.raises(ValueError, match="2026"):
        wf.year_bounds(2026)


def test_prepare_interval_rejects_holdout_before_loading(monkeypatch):
    monkeypatch.setattr(runner.databento_mes, "load_mes_bars", lambda *a, **k: pytest.fail("No debe leer datos"))
    with pytest.raises(ValueError, match="2026"):
        runner.prepare_interval("2025-01-01", "2026-01-02", 5, None, None, None)


def sample_bundle(tmp_path, year, exit_year=None):
    index = pd.date_range(f"{year}-06-03 15:00Z", periods=3, freq="5min", name="available_utc")
    matrix = pd.DataFrame({"session": index.strftime("%Y-%m-%d"), "macd_diff": [1., 0., -1.]}, index=index)
    target = pd.Series([1, 0, -1], index=index, dtype="Int8", name="target")
    exits = index + pd.Timedelta(minutes=25)
    if exit_year is not None:
        exits = pd.date_range(f"{exit_year}-06-03 15:00Z", periods=3, freq="5min")
    events = pd.DataFrame({"available_utc": index, "exit_utc": exits})
    path = tmp_path / str(year)

    def write(folder):
        matrix.to_parquet(folder / "features.parquet")
        target.to_frame().to_parquet(folder / "labels.parquet")
        events.to_parquet(folder / "label_events.parquet")
        runner.dump(folder / "sample.json", {"dataset": {"start_ny": f"{year}-01-01", "end_ny_exclusive": f"{year+1}-01-01"}})

    runner.publish_bundle(path, "atr1-h5-year", wf.SAMPLE_FILES, write)
    return path


def test_training_uses_only_years_before_its_cutoff(tmp_path):
    samples = {year: sample_bundle(tmp_path, year) for year in (2021, 2022, 2023)}
    matrix, target, events = wf.training_sample(samples, "2021-01-01", "2023-01-01")
    assert len(matrix) == len(target) == len(events) == 6
    assert matrix.index.max() < pd.Timestamp("2023-01-01", tz="UTC")


def test_training_rejects_labels_whose_outcome_crosses_cutoff(tmp_path):
    samples = {2022: sample_bundle(tmp_path, 2022, 2023)}
    with pytest.raises(ValueError, match="fronteras"):
        wf.training_sample(samples, "2022-01-01", "2023-01-01")
