"""Run the frozen FVAB invalidation-exit comparisons."""

import argparse
import os
from pathlib import Path

from quant_trading.research.catalog import Catalog
from quant_trading.research.run_mes_fvab import run_scenarios

# Controls published and audited before the C hypothesis was implemented.
PERIODS = {
    "integration": ("2024-10-07", "2024-10-12", ("7ae698ca", "cd506e51", "94713062")),
    "development": ("2019-05-06", "2024-01-01", ("da8611bc", "68c01c7c", "b295872b")),
    "diagnostic": ("2024-01-01", "2026-01-01", ("8654e6a1", "ea517d91", "327e7348")),
}


def run_period(period, catalog, output, *, dataset=None, ticks=(0, 1, 2)):
    start, end, prefixes = PERIODS[period]
    runs = catalog.runs()
    controls = {}
    for tick in ticks:
        candidates = [run for run in runs if run["id"].startswith(prefixes[tick])
                      and run["status"] == "completed"
                      and run["config"].get("experiment") == "MES-FVAB-001"]
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one archived control for {period}, {tick} ticks")
        controls[tick] = candidates[0]
    first = controls[ticks[0]]
    assumptions = first["config"]["assumptions"]
    return run_scenarios(
        start, end, dataset or first["dataset_dir"], output, catalog,
        commission=assumptions["commission_per_side"], fee=assumptions["exchange_fee_per_side"],
        contracts=assumptions["contracts"], ticks=ticks, period_class="exploración", controls=controls,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", required=True, choices=PERIODS)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--dataset", default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", default="artifacts/mes_fvab_c", type=Path)
    parser.add_argument("--ticks", type=int, nargs="+", choices=(0, 1, 2), default=(0, 1, 2))
    args = parser.parse_args()
    for path in run_period(args.period, Catalog(args.catalog), args.output, dataset=args.dataset, ticks=args.ticks):
        print(path, flush=True)


if __name__ == "__main__":
    main()
