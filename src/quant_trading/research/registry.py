"""Register existing artifacts or run the MES ORB executor with catalog tracking."""

import argparse
from dataclasses import asdict
from datetime import UTC, date, datetime
import os
from pathlib import Path
import sqlite3
import subprocess

from quant_trading.research.catalog import Catalog, PERIODS, file_hash


def _git_context():
    try:
        options = dict(cwd=Path(__file__).resolve().parent, text=True, stderr=subprocess.DEVNULL)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], **options).strip()
        dirty = bool(subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain"], **options
        ).strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def run_registered(catalog, experiment_id, start, end, dataset, output, assumptions, period_class):
    from quant_trading.research.run_mes_orb import run_experiment

    commit, dirty = _git_context()
    if experiment_id not in {item["id"] for item in catalog.experiments()}:
        raise ValueError("Experimento desconocido")
    existing = {path.parent.name for path in Path(output).glob("*/config.json")}
    try:
        directory = run_experiment(start, end, dataset, output, assumptions)
    except Exception as error:
        report = Path(dataset) / "quality.json"
        try:
            snapshot = file_hash(report)
        except OSError:
            snapshot = None
        catalog.record_failure(experiment_id, {
            "experiment": "mes_orb_reference_v1", "git_head": commit,
            "start_ny": str(start), "end_ny_exclusive": str(end), "assumptions": asdict(assumptions),
            "dataset": {"snapshot_report_sha256": snapshot}, "rollover_policy": "single_contract",
        }, f"{type(error).__name__}: {error}", dataset=dataset, period_class=period_class, git_dirty=dirty)
        raise
    fresh = directory.name not in existing
    catalog.import_run(experiment_id, directory, dataset=dataset, period_class=period_class,
                       executed_at=datetime.now(UTC).isoformat() if fresh else None,
                       git_dirty=dirty if fresh else None)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    for name in ("name", "strategy", "market", "hypothesis"):
        create.add_argument("--" + name, required=True)
    create.add_argument("--instrument", default="")
    importer = commands.add_parser("import-run")
    importer.add_argument("experiment_id")
    importer.add_argument("directory", type=Path)
    execute = commands.add_parser("run-mes-orb")
    execute.add_argument("experiment_id")
    execute.add_argument("--start", type=date.fromisoformat, required=True)
    execute.add_argument("--end", type=date.fromisoformat, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--commission", type=float, required=True)
    execute.add_argument("--slippage-ticks", type=int, default=1)
    execute.add_argument("--contracts", type=int, default=1)
    for command in (importer, execute):
        command.add_argument("--dataset", default=os.environ.get("MES_PARQUET_DIR"))
        command.add_argument("--period-class", choices=PERIODS)
    listing = commands.add_parser("list")
    listing.add_argument("--include-archived", action="store_true")
    commands.add_parser("archive-all", help="Archiva las fichas y ejecuciones actuales")
    backup = commands.add_parser("backup")
    backup.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        catalog = Catalog(args.catalog)
        if args.command == "create":
            print(catalog.create(args.name, args.strategy, args.market, args.hypothesis,
                                 instrument=args.instrument))
        elif args.command == "import-run":
            print(catalog.import_run(args.experiment_id, args.directory, dataset=args.dataset,
                                     period_class=args.period_class))
        elif args.command == "list":
            for item in catalog.experiments(include_archived=args.include_archived):
                print(item["id"], item["name"], f"({item['run_count']} runs)")
        elif args.command == "archive-all":
            experiments, runs = catalog.archive_all()
            print(f"Archivados: {experiments} experimentos y {runs} ejecuciones")
        elif args.command == "backup":
            catalog.backup(args.destination)
        else:
            from quant_trading.research.mes_orb import Assumptions

            if not args.dataset:
                parser.error("Indica --dataset o MES_PARQUET_DIR")
            print(run_registered(
                catalog, args.experiment_id, args.start, args.end, args.dataset, args.output,
                Assumptions(args.commission, args.slippage_ticks, args.contracts), args.period_class,
            ))
    except (ValueError, OSError, KeyError, sqlite3.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
