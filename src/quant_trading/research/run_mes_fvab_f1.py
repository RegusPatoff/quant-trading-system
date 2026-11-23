"""Run the frozen FVAB-002-F1 experiment against archived controls."""

import argparse
import os
from pathlib import Path

from quant_trading.research.catalog import Catalog
from quant_trading.research.run_mes_fvab import run_scenarios

PERIODS = {
    "integration": ("2024-10-07", "2024-10-12", ("e713c028", "c6fab6d8", "43d49feb")),
    "development": ("2019-05-06", "2024-01-01", ("1d11299e", "c657f27b", "49b5b839")),
    "diagnostic": ("2024-01-01", "2026-01-01", ("f6370b95", "55da05a6", "21f5ec11")),
}


def run_period(period, catalog, output, *, dataset=None, ticks=(2, 1, 0)):
    start, end, prefixes = PERIODS[period]
    candidates = [run for run in catalog.runs() if run["status"] == "completed"
                  and run["config"].get("experiment") == "MES-FVAB-002"]
    controls = {}
    for tick in ticks:
        matches = [run for run in candidates if run["id"].startswith(prefixes[tick])]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one FVAB-002 control for {period}, {tick} ticks")
        controls[tick] = matches[0]
    first = controls[ticks[0]]
    settings = first["config"]["assumptions"]
    return run_scenarios(
        start, end, dataset or first["dataset_dir"], output, catalog,
        commission=settings["commission_per_side"], fee=settings["exchange_fee_per_side"],
        contracts=settings["contracts"], ticks=ticks, fvab002=True, structural_controls=controls,
        period_class="exploración",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=PERIODS, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--dataset", default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/mes_fvab_002_f1"))
    parser.add_argument("--ticks", type=int, nargs="+", choices=(0, 1, 2), default=(2, 1, 0))
    args = parser.parse_args()
    for run in run_period(args.period, Catalog(args.catalog), args.output, dataset=args.dataset, ticks=args.ticks):
        print(run, flush=True)


if __name__ == "__main__":
    main()
