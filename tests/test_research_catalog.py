import json
from pathlib import Path
import re
import sqlite3

import pytest

from quant_trading.research.catalog import ARTIFACTS, Catalog, file_hash


def bundle(path, run_id="original-id", count=0, *, net_profit_usd=0, max_drawdown_usd=None, **config):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"run_id": run_id, **config}), encoding="utf-8")
    metrics = {"run_id": run_id, "trades": count, "net_profit_usd": net_profit_usd}
    if max_drawdown_usd is not None:
        metrics["max_drawdown_usd"] = max_drawdown_usd
    (path / "metrics.json").write_text(json.dumps(metrics))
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


def test_archive_all_preserves_history_and_only_new_runs_reactivate_an_experiment(tmp_path):
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    experiment = catalog.create("Original", "ORB", "CME", "Hypothesis")
    unused = catalog.create("Unused", "MACD", "CME", "Hypothesis")
    catalog.append_note(experiment, "Original note")
    original = bundle(tmp_path / "original")
    catalog.import_run(experiment, original)
    fingerprint = catalog.runs(experiment)[0]["fingerprints"]

    assert catalog.archive_all() == (2, 1)
    assert catalog.archive_all() == (0, 0)
    assert catalog.experiments(include_archived=False) == []
    assert catalog.runs(include_archived=False) == []
    assert {row["id"] for row in catalog.experiments()} == {experiment, unused}
    assert catalog.runs(experiment)[0]["fingerprints"] == fingerprint
    assert catalog.journal(experiment)[0]["body"] == "Original note"
    assert all(file_hash(original / name) == digest for name, digest in fingerprint.items())

    catalog.import_run(experiment, original)
    assert catalog.experiments(include_archived=False) == []
    catalog.import_run(experiment, bundle(tmp_path / "new", run_id="new"))
    active, = catalog.experiments(include_archived=False)
    assert active["id"] == experiment and active["run_count"] == 1
    assert [row["id"] for row in catalog.runs(include_archived=False)] == ["new"]
    assert len(catalog.runs(experiment)) == 2


def test_dashboard_starts_empty_and_can_show_archived_runs(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setenv("QUANT_CATALOG", str(tmp_path / "research.sqlite3"))
    catalog = Catalog()
    experiment = catalog.create("Archived", "ORB", "CME", "Test hypothesis")
    catalog.import_run(experiment, bundle(tmp_path / "run", net_profit_usd=10))
    catalog.archive_all()

    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    assert not app.exception and not app.dataframe
    app.sidebar.radio[0].set_value("Resumen").run()
    assert not app.exception and not app.selectbox
    app.checkbox(key="include_archived").check().run()
    assert not app.exception and any("Archived" in label for label in app.selectbox[0].options)
    app.sidebar.radio[0].set_value("Explorador").run()
    assert not app.exception
    assert list(app.dataframe[0].value["Nombre"]) == ["Archived"]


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
    app.checkbox(key="positive_runs_only").uncheck().run()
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
    app.checkbox(key="positive_runs_only").uncheck().run()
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


def test_explorer_shows_best_run_metrics_and_highlights_leader(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setenv("QUANT_CATALOG", str(tmp_path / "research.sqlite3"))
    catalog = Catalog()
    older = catalog.create("Older", "MACD", "CME", "Better drawdown")
    newer = catalog.create("Newer", "MACD", "CME", "More recent")
    hidden = catalog.create("Hidden", "MACD", "CME", "Negative P&L")
    early_period = ("2019-05-06", "2024-01-01")
    late_period = ("2024-01-01 00:00:00-05:00", "2026-01-01 00:00:00-05:00")
    runs = (
        (older, 70, 25, 1, 5, 5, late_period),
        (older, 300, 80, 0, 5, 1, early_period),
        (older, 300, 85, 1, 5, 5, early_period),
        (older, 50, 1, 2, 1, 1, late_period),
        (newer, 300, 120, 2, 1, 1, late_period),
        (hidden, -10, 20, None, None, None, (None, None)),
    )
    for day, (experiment, pnl, drawdown, ticks, signal, execution, period) in enumerate(runs, start=1):
        run_id = f"run-{day}"
        config = {}
        if ticks is not None:
            config = {"assumptions": {"slippage_ticks": ticks},
                      "rules": {"indicator_minutes": signal, "execution_minutes": execution},
                      "start_ny": period[0], "end_ny_exclusive": period[1]}
        path = bundle(tmp_path / run_id, run_id=run_id, net_profit_usd=pnl, max_drawdown_usd=drawdown, **config)
        catalog.import_run(experiment, path, executed_at=f"2025-05-0{day}T09:45:00+00:00")

    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    assert not app.exception
    assert app.selectbox(key="explorer_experiment").value == newer
    table = app.dataframe[0]
    assert table.value["Nombre"].tolist() == ["Newer", "Older"]
    assert table.value["Mejor P&L neto (USD)"].tolist() == [300, 300]
    assert table.value["Drawdown de esa ejecución (USD)"].tolist() == [120, 80]
    assert table.value["Slippage (ticks/lado)"].tolist() == [2, 0]
    assert table.value["Temporalidad"].tolist() == ["1 min", "señal 5 min · ejecución 1 min"]
    assert table.value["Periodo"].tolist() == ["2024-01-01 → 2025-12-31", "2019-05-06 → 2023-12-31"]
    styles = table.proto.arrow_data.styler.styles
    assert re.search(r"row0_col0[^{]*\{[^}]*#dbeafe", styles)
    assert re.search(r"row1_col0[^{]*\{[^}]*#dcfce7", styles)

    toggle = next(widget for widget in app.checkbox if widget.label == "Mostrar fichas sin ejecuciones visibles")
    toggle.check().run()
    hidden_row = app.dataframe[0].value.set_index("Nombre").loc["Hidden"]
    assert hidden_row["Runs"] == 0
    assert hidden_row["Mejor P&L neto (USD)"] == -10
    assert hidden_row["Drawdown de esa ejecución (USD)"] == 20
    assert hidden_row["Temporalidad"] == "—"
    assert hidden_row["Periodo"] == "—"

    toggle.uncheck().run()
    app.selectbox(key="explorer_slippage").set_value(2).run()
    table = app.dataframe[0]
    assert table.value["Nombre"].tolist() == ["Newer", "Older"]
    assert table.value["Mejor P&L neto (USD)"].tolist() == [300, 50]
    assert table.value["Drawdown de esa ejecución (USD)"].tolist() == [120, 1]
    assert re.search(r"row0_col0[^{]*\{[^}]*#dcfce7", table.proto.arrow_data.styler.styles)

    app.selectbox(key="explorer_timeframe").set_value("5 min").run()
    assert not app.exception and not app.dataframe
    assert any("filtros seleccionados" in item.value for item in app.info)

    app.selectbox(key="explorer_slippage").set_value(None).run()
    table = app.dataframe[0]
    assert app.selectbox(key="explorer_experiment").value == older
    assert table.value["Nombre"].tolist() == ["Older"]
    assert table.value["Temporalidad"].tolist() == ["5 min"]
    assert table.value["Slippage (ticks/lado)"].tolist() == [1]
    assert table.value["Drawdown de esa ejecución (USD)"].tolist() == [85]

    app.selectbox(key="explorer_slippage").set_value(1)
    app.selectbox(key="explorer_period").set_value("2024-01-01 → 2025-12-31").run()
    assert not app.exception
    table = app.dataframe[0].value
    assert table["Nombre"].tolist() == ["Older"]
    assert table["Periodo"].tolist() == ["2024-01-01 → 2025-12-31"]
    assert table["Runs"].tolist() == [1]
    assert table["Mejor P&L neto (USD)"].tolist() == [70]
    assert table["Drawdown de esa ejecución (USD)"].tolist() == [25]


def test_explorer_hides_experiments_without_runs_by_default(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setenv("QUANT_CATALOG", str(tmp_path / "research.sqlite3"))
    catalog = Catalog()
    first = catalog.create("MACD", "MACD", "CME", "Test hypothesis")
    catalog.create("ORB", "ORB", "CME", "Another hypothesis")
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    app.checkbox(key="positive_runs_only").uncheck().run()
    assert not app.exception and not app.dataframe
    assert any(info.value == "Aún no hay ejecuciones registradas." for info in app.info)

    toggle = next(widget for widget in app.checkbox if widget.label == "Mostrar fichas sin ejecuciones visibles")
    toggle.check().run()
    assert app.dataframe[0].value["Nombre"].tolist() == ["MACD", "ORB"]
    toggle.uncheck().run()
    catalog.import_run(first, bundle(tmp_path / "first", run_id="first"))
    app.run()
    assert not app.exception
    assert app.selectbox(key="explorer_experiment").value == first
    assert app.dataframe[0].value["Nombre"].tolist() == ["MACD"]


def test_dashboard_filters_nonpositive_runs_in_explorer_and_selectors(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setenv("QUANT_CATALOG", str(tmp_path / "research.sqlite3"))
    catalog = Catalog()
    visible = catalog.create("Visible", "ORB", "CME", "Test hypothesis")
    hidden = catalog.create("Hidden", "ORB", "CME", "Another hypothesis")
    for run_id, pnl, experiment in (("winner", 11.5, visible), ("loser", -5, visible),
                                    ("zero", 0, hidden), ("unknown", None, hidden), ("incomplete", 7, hidden)):
        path = bundle(tmp_path / run_id, run_id=run_id, net_profit_usd=pnl)
        if run_id == "incomplete":
            (path / "signals.csv").unlink()
        day = 1 if run_id == "winner" else 2
        catalog.import_run(experiment, path, executed_at=f"2025-05-0{day}T09:45:00+00:00")
    catalog.record_failure(hidden, {}, "No metrics")

    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    assert not app.exception and app.main.checkbox(key="positive_runs_only").value
    assert not any(control.key == "positive_runs_only" for control in app.sidebar.checkbox)
    assert app.dataframe[0].value["Nombre"].tolist() == ["Visible"]
    assert app.dataframe[0].value["Runs"].tolist() == [1]
    assert app.dataframe[0].value["Última ejecución UTC"].tolist() == ["2025-05-01T09:45:00+00:00"]
    assert app.dataframe[1].value["Run"].tolist() == ["winner"]
    app.sidebar.radio[0].set_value("Comparador").run()
    assert len(app.multiselect[0].options) == 1 and "winner" in app.multiselect[0].options[0]
    app.sidebar.radio[0].set_value("Resumen").run()
    assert app.selectbox[0].value == "winner" and len(app.selectbox[0].options) == 1
    app.sidebar.checkbox(key="positive_runs_only").uncheck().run()
    app.selectbox[0].set_value("loser").run()
    assert app.selectbox[0].value == "loser"
    app.sidebar.radio[0].set_value("Explorador").run()
    assert not app.main.checkbox(key="positive_runs_only").value
    app.main.checkbox(key="positive_runs_only").check().run()
    app.sidebar.radio[0].set_value("Resumen").run()
    assert not app.exception
    assert all(message.value.startswith("Muestra de ") for message in app.warning)
    assert app.sidebar.checkbox(key="positive_runs_only").value
    assert app.selectbox[0].value == "winner"
    assert len(catalog.runs()) == 6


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
