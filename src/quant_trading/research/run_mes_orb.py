"""Export one local MES ORB research experiment."""

import argparse
from dataclasses import asdict
from datetime import date
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from zoneinfo import TZPATH

import pandas as pd

from quant_trading.data import databento_mes
from quant_trading.research import mes_orb


def summarize(trades, equity, signals):
    net = trades["net_usd"]
    winners, losers = net[net > 0], net[net < 0]
    return {
        "trades": len(trades), "winners": len(winners), "losers": len(losers),
        "breakeven": len(trades) - len(winners) - len(losers),
        "win_rate": len(winners) / len(trades) if len(trades) else None,
        "average_win_usd": float(winners.mean()) if len(winners) else None,
        "average_loss_usd": float(losers.mean()) if len(losers) else None,
        "gross_profit_usd": float(trades["gross_usd"].sum()),
        "net_profit_usd": float(net.sum()),
        "profit_factor": float(winners.sum() / -losers.sum()) if len(losers) else None,
        "expectancy_usd": float(net.mean()) if len(trades) else None,
        "max_drawdown_usd": float(equity["drawdown_usd"].max()),
        "max_drawdown_pct": float(equity["drawdown_pct"].max()),
        "commissions_usd": float(trades["fees_usd"].sum()),
        "modeled_slippage_usd": float(trades["slippage_usd"].sum()),
        "ending_equity_usd": float(equity["equity_usd"].iloc[-1]),
        "round_trip_contracts": int(trades["contracts"].sum()),
        "exposure_minutes": float(
            (trades["exit_utc"] - trades["entry_utc"]).dt.total_seconds().sum() / 60
        ) if len(trades) else 0.0,
        "signals": {str(key): int(value) for key, value in signals["status"].value_counts().items()},
    }


def _git_head():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _timezone_metadata():
    try:
        tzdata = version("tzdata")
    except PackageNotFoundError:
        tzdata = None
    return {"tzdata": tzdata, "system_tzpath": list(TZPATH)}


def run_experiment(start, end, dataset, output, assumptions):
    """Run complete NY civil dates, with an exclusive end date."""
    left, right = (pd.Timestamp(day, tz=mes_orb.NY) for day in (start, end))
    if left >= right:
        raise ValueError("start must be earlier than end")
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if output == dataset or dataset in output.parents:
        raise ValueError("Choose an output directory outside the dataset")
    report_file = dataset / "quality.json"
    report_bytes = report_file.read_bytes()
    report = json.loads(report_bytes)
    query = report["inventory"]["query"]
    if (query["dataset"], query["schema"], query["symbols"], report.get("price_adjustment")) != (
        "GLBX.MDP3", "ohlcv-1m", ["MES.n.0"], "none"
    ):
        raise ValueError("Expected an unadjusted Databento MES.n.0 OHLCV-1m snapshot")
    if left.value < query["start"] or right.value > query["end"]:
        raise ValueError("Requested NY dates exceed the snapshot query")

    bars = databento_mes.load_mes_bars(left, right, directory=dataset)
    signals, trades, equity, diagnostics = mes_orb.simulate(bars, assumptions)
    config = {
        "experiment": "mes_orb_reference_v1", "mode": "historical_research",
        "start_ny": str(left), "end_ny_exclusive": str(right),
        "rules": dict(range_start="09:30", range_end="09:45", signal_minutes=5,
                      entry_cutoff_exclusive="11:30", exit_at="15:55", reward_risk=1.5,
                      ema=False, tick_points=mes_orb.TICK, usd_per_point=mes_orb.MULTIPLIER),
        "assumptions": asdict(assumptions),
        "git_head": _git_head(),
        "code_sha256": {
            Path(module_file).name: hashlib.sha256(Path(module_file).read_bytes()).hexdigest()
            for module_file in (__file__, mes_orb.__file__, databento_mes.__file__)
        },
        "dependencies": {"python": platform.python_version(), **{
            name: version(name) for name in ("pandas", "numpy", "pyarrow")
        }},
        "timezone_data": _timezone_metadata(),
        "dataset": {
            "query": query,
            "snapshot_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "selected_bars_sha256": hashlib.sha256(bars.to_csv(index=False).encode("utf-8")).hexdigest(),
            "rows": len(bars),
            "publisher_id": int(bars["publisher_id"].iloc[0]),
            "instrument_id": int(bars["instrument_id"].iloc[0]),
        },
    }
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    target = output / run_id
    expected_files = {"signals.csv", "trades.csv", "equity.csv", "config.json", "metrics.json"}
    if target.exists():
        if all((target / name).is_file() for name in expected_files):
            return target
        raise FileExistsError(f"Incomplete existing experiment: {target}")
    metrics = summarize(trades, equity, signals)
    observed = set(bars["bar_start_ny"].dt.date)
    diagnostics.extend(
        dict(date=str(day.date()), issue="no_bars_on_weekday")
        for day in pd.date_range(left, right, inclusive="left", freq="D")
        if day.day_of_week < 5 and day.date() not in observed
    )
    return publish_run(target, config, metrics | {"diagnostics": diagnostics}, signals, trades, equity)


def publish_run(target, config, metrics, signals, trades, equity, *, extra=None, extra_files=()):
    """Publish the common research bundle atomically with optional strategy artifacts."""
    expected_files = {"signals.csv", "trades.csv", "equity.csv", "config.json", "metrics.json", *extra_files}
    if target.exists():
        if all((target / name).is_file() for name in expected_files):
            return target
        raise FileExistsError(f"Incomplete existing experiment: {target}")
    output, run_id = target.parent, target.name
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".experiment-") as temporary:
        result = Path(temporary) / "result"
        result.mkdir()
        for name, frame in (("signals", signals), ("trades", trades), ("equity", equity)):
            frame.to_csv(result / f"{name}.csv", index=False)
        for name, payload in (
            ("config", config | {"run_id": run_id}),
            ("metrics", metrics | {"run_id": run_id}),
        ):
            (result / f"{name}.json").write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8",
            )
        if extra is not None:
            extra(result)
        if not all((result / name).is_file() for name in expected_files):
            raise ValueError("Missing artifacts before publication")
        try:
            result.rename(target)
        except OSError:
            if not all((target / name).is_file() for name in expected_files):
                raise
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="Exclusive NY date")
    parser.add_argument("--dataset", default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--commission", type=float, required=True, help="USD per contract and side")
    parser.add_argument("--slippage-ticks", type=int, default=1)
    parser.add_argument("--contracts", type=int, default=1)
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Pass --dataset or set MES_PARQUET_DIR")
    try:
        print(run_experiment(
            args.start, args.end, args.dataset, args.output,
            mes_orb.Assumptions(args.commission, args.slippage_ticks, args.contracts),
        ))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
