"""Audit archived arms A/B and run the frozen FVAB F1 ablations C/D."""

import argparse
from pathlib import Path

from quant_trading.research.catalog import Catalog
from quant_trading.research.fvab_diagnostic_observations import publish_details
from quant_trading.research.fvab_diagnostics import ROOT, audit
from quant_trading.research.run_mes_fvab import run_scenarios
from quant_trading.research.run_mes_fvab_f1 import PERIODS

A = {
    "integration": ("6ebef1ce", "3f50f755", "5ec928ae"),
    "development": ("9ec2b37b", "434e14b4", "67bfe05b"),
    "diagnostic": ("b1b413fc", "206b4bc8", "d1f00142"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=A, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--output", type=Path, default=Path(ROOT))
    parser.add_argument("--arms", nargs="+", choices=("AB", "C", "D"), default=("AB", "C", "D"))
    parser.add_argument("--ticks", nargs="+", type=int, choices=(0, 1, 2), default=(2, 1, 0))
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    completed = [r for r in catalog.runs() if r["status"] == "completed"]
    start, end, arm_b = PERIODS[args.period]

    def archived(prefix):
        matched = [r for r in completed if r["id"].startswith(prefix)]
        if len(matched) != 1:
            raise ValueError(f"Expected one completed run for {prefix}")
        return matched[0]

    controls = {tick: archived(A[args.period][tick]) for tick in args.ticks}
    base = controls[args.ticks[0]]
    params = base["config"]["assumptions"]
    for arm in args.arms:
        if arm == "AB":
            for tick, control in controls.items():
                folder = audit(control, archived(arm_b[tick]), args.output)
                publish_details(control, folder)
                print("AB", tick, folder, flush=True)
        else:
            for result in run_scenarios(
                start, end, base["dataset_dir"], args.output / arm, catalog,
                commission=params["commission_per_side"], fee=params["exchange_fee_per_side"],
                contracts=params["contracts"], ticks=args.ticks, period_class="exploración",
                fvab002=True, ablation=arm, ablation_controls=controls,
            ):
                print(arm, result, flush=True)


if __name__ == "__main__":
    main()
