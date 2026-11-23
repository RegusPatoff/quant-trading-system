import json
from pathlib import Path
import sqlite3

import pytest

from quant_trading.research.catalog import ARTIFACTS, Catalog, file_hash


def bundle(path, run_id="original-id", count=0, **config):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"run_id": run_id, **config}), encoding="utf-8")
    (path / "metrics.json").write_text(json.dumps({"run_id": run_id, "trades": count, "net_profit_usd": 0}))
    (path / "equity.csv").write_text("timestamp_utc,equity_usd,drawdown_usd\n2024-10-07T00:00:00Z,100000,0\n")
    (path / "signals.csv").write_text("signal_utc,direction\n")
    (path / "trades.csv").write_text("signal_utc,entry_utc,exit_utc,net_usd,direction,reason,entry,exit\n")
    return path


def test_persist_and_import_without_overwriting(tmp_path):
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    experiment = catalog.create("Baseline", "ORB", "CME", "Hypothesis", tags=["test"])
    other = catalog.create("Next test", "ORB", "CME", "Another hypothesis", related_id=experiment)
    assert other != experiment
    with pytest.raises(sqlite3.IntegrityError):
        catalog.create("baseline", "ORB", "CME", "Duplicate name")
    directory = bundle(tmp_path / "run")
    original = {name: file_hash(directory / name) for name in ARTIFACTS}
    for _ in range(2):
        assert catalog.import_run(experiment, directory) == "original-id"
    with pytest.raises(ValueError, match="otro experimento"):
        catalog.import_run(other, directory)
    assert {name: file_hash(directory / name) for name in ARTIFACTS} == original
    catalog.append_note(experiment, "First observation")
    catalog.append_note(experiment, "Second observation")
    catalog.update_research(experiment, notes="working notes", conclusions="insufficient sample",
                            decision="revisar", state="exploratorio")
    reopened = Catalog(catalog.path)
    assert [row["body"] for row in reopened.journal(experiment)] == ["Second observation", "First observation"]
    assert reopened.experiments()[0]["conclusions"] == "insufficient sample"
    run, = reopened.runs(experiment)
    assert run["status"] == "completed" and run["executed_at"] is None
    assert run["metrics"]["net_profit_usd"] == 0
    (directory / "metrics.json").write_text('{"run_id": "original-id", "net_profit_usd": 7}')
    with pytest.raises(ValueError, match="distintos"):
        reopened.import_run(experiment, directory)
    assert reopened.runs(experiment)[0]["metrics"]["net_profit_usd"] == 0
    restored = tmp_path / "restored.sqlite3"
    reopened.backup(restored)
    assert Catalog(restored).runs(experiment)[0]["metrics"] == run["metrics"]


def test_missing_artifacts_and_failed_runs(tmp_path):
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    experiment = catalog.create("Baseline", "ORB", "CME", "Hypothesis")
    directory = bundle(tmp_path / "run")
    (directory / "trades.csv").unlink()
    catalog.import_run(experiment, directory)
    failed = catalog.record_failure(experiment, {"start_ny": "2024-10-07"}, "Missing dataset")
    assert failed.startswith("failed-")
    runs = {run["status"]: run for run in catalog.runs(experiment)}
    assert runs["failed"]["issue"] == "Missing dataset"
    assert "trades.csv" in runs["incomplete"]["issue"]


def test_dashboard_reader_and_comparison(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from quant_trading.research.dashboard_data import (
        candle_window, comparison_differences, integrity_messages, read_table, trade_statistics,
    )

    catalog = Catalog(tmp_path / "catalog.sqlite3")
    experiment = catalog.create("Baseline", "ORB", "CME", "Hypothesis", instrument="MES")
    config = dict(
        start_ny="2024-10-07", end_ny_exclusive="2024-10-12",
        dataset=dict(query={"symbols": ["MES.n.0"]}, publisher_id=1, instrument_id=42,
                     snapshot_report_sha256="hash"),
        assumptions=dict(initial_equity=100000, commission_per_side=1, slippage_ticks=1),
    )
    first = bundle(tmp_path / "run", **config)
    second = bundle(tmp_path / "second", run_id="next-id", **(config | {"start_ny": "2024-10-08"}))
    catalog.import_run(experiment, first)
    catalog.import_run(experiment, second)
    indexed = {run["id"]: run for run in catalog.runs(experiment)}
    run = indexed["original-id"]
    assert comparison_differences(indexed.values())["Periodo"] == "valores distintos"
    trades = read_table(run, "trades.csv", ("signal_utc", "entry_utc", "exit_utc"))
    assert trades.empty and all(frame.empty for frame in trade_statistics(trades))
    with pytest.raises(ValueError, match="Falta quality.json"):
        candle_window(run, {}, directory=tmp_path / "missing")
    (first / "equity.csv").unlink()
    assert "Falta equity.csv" in integrity_messages(run)


def test_dashboard_handles_empty_trades_and_compares_two_runs(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setenv("QUANT_CATALOG", str(tmp_path / "research.sqlite3"))
    catalog = Catalog()
    ids = [catalog.create(name, "ORB", "CME", "Test hypothesis", instrument="MES")
           for name in ("A", "B")]
    for index, experiment in enumerate(ids):
        config = dict(
            start_ny=f"2024-10-0{index + 1}", end_ny_exclusive="2024-10-12",
            dataset=dict(publisher_id=1, instrument_id=42, snapshot_report_sha256="hash"),
            assumptions=dict(initial_equity=100000, commission_per_side=1, slippage_ticks=1),
        )
        catalog.import_run(experiment, bundle(tmp_path / f"run-{index}", run_id=f"run-{index}", **config))
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Estadística").run()
    assert any("no contiene operaciones" in item.value for item in app.info)
    app.sidebar.radio[0].set_value("Comparador").run()
    app.multiselect[0].set_value(["run-0", "run-1"]).run()
    assert not app.exception
    assert any("Periodo · valores distintos" == item.value for item in app.warning)
    assert len(app.dataframe[0].value) == 2


def test_explorer_sorts_by_execution_and_highlights_selected_row(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setenv("QUANT_CATALOG", str(tmp_path / "research.sqlite3"))
    catalog = Catalog()
    old = catalog.create("A older", "FVAB", "CME", "Older execution")
    latest = catalog.create("B latest", "FVAB", "CME", "Most recent execution")
    unknown = catalog.create("C unknown", "FVAB", "CME", "Unknown execution")
    catalog.import_run(latest, bundle(tmp_path / "latest", run_id="latest"), executed_at="2025-05-08T09:45:00+00:00")
    catalog.import_run(old, bundle(tmp_path / "old", run_id="old"), executed_at="2025-05-08T09:05:00+00:00")
    catalog.import_run(unknown, bundle(tmp_path / "unknown", run_id="unknown"))
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    selected = app.selectbox(key="explorer_experiment")
    assert not app.exception
    assert selected.value == latest
    assert app.dataframe[0].value["Nombre"].tolist() == ["B latest", "A older", "C unknown"]
    assert "row0_col0" in app.dataframe[0].proto.arrow_data.styler.styles
    selected.set_value(old).run()
    assert app.selectbox(key="explorer_experiment").value == old
    assert "row1_col0" in app.dataframe[0].proto.arrow_data.styler.styles
    catalog.import_run(latest, bundle(tmp_path / "later", run_id="later"), executed_at="2025-05-08T10:45:00+00:00")
    app.run()
    assert app.selectbox(key="explorer_experiment").value == latest
    assert "row0_col0" in app.dataframe[0].proto.arrow_data.styler.styles


def test_wrapper_registers_success_and_failure(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from quant_trading.research import run_mes_orb
    from quant_trading.research.mes_orb import Assumptions
    from quant_trading.research.registry import run_registered

    catalog = Catalog(tmp_path / "catalog.sqlite3")
    experiment = catalog.create("Baseline", "ORB", "CME", "Hypothesis")
    output = tmp_path / "output"
    output.mkdir()
    args = catalog, experiment, "2024-10-07", "2024-10-12", tmp_path / "dataset", output, Assumptions(1), None
    monkeypatch.setattr(run_mes_orb, "run_experiment", lambda *unused: bundle(output / "complete"))
    directory = run_registered(*args)
    assert directory == output / "complete"
    completed, = catalog.runs(experiment)
    assert completed["executed_at"].endswith("+00:00") and completed["status"] == "completed"

    def fail(*unused):
        raise FileNotFoundError("missing parquet")

    monkeypatch.setattr(run_mes_orb, "run_experiment", fail)
    with pytest.raises(FileNotFoundError, match="missing parquet"):
        run_registered(*args)
    assert [run["status"] for run in catalog.runs(experiment)] == ["failed", "completed"]
