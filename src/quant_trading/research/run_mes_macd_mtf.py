"""Run and register both exploratory MES MACD/SMA experiments."""

import argparse
from collections import Counter
from datetime import UTC, date, datetime, timedelta
import hashlib
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import platform

import pandas as pd

from quant_trading.data import databento_mes
from quant_trading.research import fvab_diagnostics, mes_fvab, mes_macd_mtf as macd, mes_orb, run_mes_fvab, run_mes_orb
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.registry import _git_context


PERIODS = {
    "integration": ("2024-10-07", "2024-10-12"),
    "development": ("2019-05-06", "2024-01-01"),
    "diagnostic": ("2024-01-01", "2026-01-01"),
}
EXTRA = ("indicator.csv", "quality_report.json", "run_manifest.json")
WARMUP_DAYS = 14


def register(catalog):
    names = {row["name"]: row["id"] for row in catalog.experiments()}
    names.setdefault(macd.BASE, None)
    if not names[macd.BASE]:
        names[macd.BASE] = catalog.create(
            macd.BASE, "MACD MTF con ATR", "Futuros CME",
            "Cruces MACD/SMA y stop de ATR como control emparejado.",
            instrument="MES", state="EXPLORATORY", tags=("MACD", "MTF", "control"),
        )
    if macd.STRATEGY not in names:
        names[macd.STRATEGY] = catalog.create(
            macd.STRATEGY, "MACD MTF con ATR", "Futuros CME",
            "Los estados AQUA y RED podrían seleccionar cruces MACD/SMA con mejor expectativa neta.",
            instrument="MES", state="EXPLORATORY", tags=("MACD", "MTF"), related_id=names[macd.BASE],
        )
    return {name: names[name] for name in (macd.BASE, macd.STRATEGY)}


def summarize(trades, equity, signals, start, end, eligible):
    result = run_mes_fvab.metrics_for(trades, equity, signals, start, end)
    result.update(
        eligible_sessions=eligible, net_usd_per_eligible_session=result["net_profit_usd"] / eligible if eligible else None,
        signal_counts={"detected": len(signals), "rejected": int(signals.status.ne("filled").sum())},
        **{f"mean_{key}": float(trades[key].mean()) if len(trades) else None
           for key in ("mfe_points", "mae_points", "mfe_r", "mae_r")},
        net_r_quantiles={name: float(trades.net_r.quantile(q)) for name, q in
                         (("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("max", 1))} if len(trades) else {},
    )
    result["exit_reasons"][macd.CROSS_EXIT] = int(trades.reason.eq(macd.CROSS_EXIT).sum())
    return result


def publish(path, scenario, metrics, signals, trades, equity, indicator, quality, paired):
    extra_files = (*EXTRA, "paired_sessions.csv") if paired is not None else EXTRA

    def extra(folder):
        indicator.to_csv(folder / "indicator.csv")
        (folder / "quality_report.json").write_text(json.dumps(quality, indent=2, allow_nan=False), encoding="utf-8")
        if paired is not None:
            paired.to_csv(folder / "paired_sessions.csv", index=False)
        manifest = {"run_id": path.name, "sha256": {p.name: file_hash(p) for p in sorted(folder.iterdir())}}
        (folder / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    run_mes_orb.publish_run(path, scenario, metrics, signals, trades, equity, extra_files=extra_files, extra=extra)
    manifest = json.loads((path / "run_manifest.json").read_bytes())
    expected = {"config.json", "metrics.json", "signals.csv", "trades.csv", "equity.csv", *extra_files} - {"run_manifest.json"}
    if (manifest["run_id"] != path.name or set(manifest["sha256"]) != expected
            or any(file_hash(path / name) != digest for name, digest in manifest["sha256"].items())):
        raise ValueError(f"El manifiesto difiere para {path.name}")


def run(start, end, dataset, output, catalog, *, period, timeframe=5, ticks=(2, 1, 0), commission=.75, fee=0.):
    start, end = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if start >= end or end > date(2026, 1, 1):
        raise ValueError("Intervalo inválido o dentro de 2026 reservado")
    if not 1 <= timeframe <= 390 or not ticks or any(tick not in (0, 1, 2) for tick in ticks):
        raise ValueError("Temporalidad o escenario de slippage inválido")
    if not all(isfinite(x) and x >= 0 for x in (commission, fee)):
        raise ValueError("Los costes deben ser finitos y no negativos")
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if dataset == output or dataset in output.parents:
        raise ValueError("Guarda los resultados fuera del snapshot")
    quality_path = dataset / "quality.json"
    quality_source = json.loads(quality_path.read_bytes())
    query = quality_source["inventory"]["query"]
    if (query["dataset"], query["schema"], query["symbols"], quality_source.get("price_adjustment")) != (
        "GLBX.MDP3", "ohlcv-1m", ["MES.n.0"], "none",
    ):
        raise ValueError("Se requieren barras MES.n.0 OHLCV-1m sin ajuste")
    left, right = (pd.Timestamp(day, tz=mes_orb.NY) for day in (start, end))
    available = pd.Timestamp(query["start"], unit="ns", tz="UTC")
    if left < available or right.value > query["end"]:
        raise ValueError("El intervalo excede las fechas del Parquet")
    warmup = max(start - timedelta(days=WARMUP_DAYS), available.tz_convert(mes_orb.NY).date())
    first = max(pd.Timestamp(warmup, tz=mes_orb.NY), available)
    bars = databento_mes.load_mes_bars(first, right, directory=dataset)
    prepared = macd.prepare(bars, warmup, start, end, timeframe,
                            {row["date"] for row in quality_source.get("provider_non_available_dates", [])})
    eligible = len(prepared.windows)
    if not eligible:
        raise ValueError("Intervalo sin sesiones elegibles de MES")
    commit, dirty = _git_context()
    rules = {
        "indicator_minutes": timeframe, "execution_minutes": 1, "ema_fast": 12, "ema_slow": 26,
        "signal_sma": 9, "atr_wilder": 14, "atr_stop_multiple": 1.5, "risk_points": [2, 12],
        "reward_risk": 2, "entry_start_ny": "10:00", "entry_end_inclusive_ny": "11:30",
        "session_close_ny": "12:00", "max_entries_per_session": 1, "tick_points": mes_orb.TICK,
        "usd_per_point": mes_orb.MULTIPLIER, "warmup_calendar_days": WARMUP_DAYS,
        "indicator_session": "XNYS full session at 09:30–16:00 NY, CMES schedule, no extended hours",
        "rollover_policy": "reset on contract change or incomplete indicator data; exclude mixed sessions",
        "fill_policy": "next minute open; stop first in an ambiguous bar; target fills at limit",
    }
    config = {
        "strategy_version": macd.VERSION, "engine_version": mes_fvab.VERSION, "mode": "historical_research",
        "period": period, "start_ny": str(left), "end_ny_exclusive": str(right), "git_head": commit,
        "code_sha256": {Path(module).name: file_hash(module) for module in (
            __file__, macd.__file__, databento_mes.__file__, mes_fvab.__file__, mes_orb.__file__,
            run_mes_fvab.__file__, run_mes_orb.__file__, fvab_diagnostics.__file__,
        )},
        "dependencies": {"python": platform.python_version(), **{
            name: version(name) for name in ("pandas", "numpy", "pyarrow", "exchange-calendars", "tzdata")
        }},
        "dataset": {"query": query, "snapshot_report_sha256": file_hash(quality_path),
                    "selected_bars_sha256": hashlib.sha256(pd.util.hash_pandas_object(bars, index=False).to_numpy().tobytes()).hexdigest(),
                    "rows": len(bars), "price_adjustment": "none", "warmup_first_utc": str(first.tz_convert("UTC"))},
    }
    quality = {"sessions": prepared.sessions, "eligible_sessions": eligible,
               "excluded_sessions": dict(Counter(s["issue"] for s in prepared.sessions if s["issue"])),
               "input_first_utc": str(bars.bar_start_utc.min()), "input_last_utc": str(bars.bar_start_utc.max())}
    experiments = register(catalog)
    for tick in ticks:
        assumptions = mes_orb.Assumptions(commission + fee, tick)
        scenario_base = config | {"assumptions": dict(commission_per_side=commission, exchange_fee_per_side=fee,
                                                       slippage_ticks=tick, contracts=assumptions.contracts,
                                                       initial_equity=assumptions.initial_equity)}
        baseline = None
        for name in (macd.BASE, macd.STRATEGY):
            colored = name == macd.STRATEGY
            scenario = scenario_base | {"experiment": name, "rules": rules | {"histogram_filter": colored}}
            if baseline:
                scenario["control_run_id"] = baseline["id"]
            run_id = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
            path = output / name / run_id
            fresh = not path.exists()
            if fresh:
                try:
                    signals, trades, equity = macd.replay(prepared, start, assumptions, colored=colored)
                    trades["commission_usd"] = 2 * commission
                    trades["exchange_fee_usd"] = 2 * fee
                    metrics = summarize(trades, equity, signals, start, end, eligible)
                    metrics.update(commission_only_usd=float(trades.commission_usd.sum()),
                                   exchange_fees_usd=float(trades.exchange_fee_usd.sum()))
                    if abs(equity.equity_usd.iloc[-1] - assumptions.initial_equity - metrics["net_profit_usd"]) >= 1e-6:
                        raise ValueError("El P&L neto no reconcilia con el capital final")
                    paired = None
                    if baseline:
                        paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
                            baseline, trades, prepared.sessions, equity, "histogram_filter",
                        )
                    publish(path, scenario, metrics, signals, trades, equity, prepared.indicator, quality, paired)
                except (OSError, ValueError, KeyError, AssertionError) as error:
                    catalog.record_failure(experiments[name], scenario, str(error), dataset=dataset,
                                           period_class="exploración", git_dirty=dirty)
                    raise
            else:
                verified = {"id": run_id, "artifact_dir": path}
                fvab_diagnostics.verified_sessions(verified)
            catalog.import_run(experiments[name], path, dataset=dataset, period_class="exploración",
                               executed_at=datetime.now(UTC).isoformat() if fresh else None, git_dirty=dirty)
            if not colored:
                baseline = {"id": run_id, "artifact_dir": path,
                            "fingerprints": {name: file_hash(path / name) for name in ("trades.csv",)}}
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=PERIODS, required=True)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/mes_macd_mtf_001"))
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--timeframe", type=int, default=5)
    parser.add_argument("--ticks", nargs="+", type=int, choices=(2, 1, 0), default=(2, 1, 0))
    parser.add_argument("--commission", type=float, default=.75)
    parser.add_argument("--fee", type=float, default=0.)
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    dataset = args.dataset
    if dataset is None:
        source = next((row for row in catalog.runs() if row["id"].startswith("9510e8a0")), None)
        dataset = source["dataset_dir"] if source else None
    if dataset is None:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    for path in run(*PERIODS[args.period], dataset, args.output, catalog, period=args.period, timeframe=args.timeframe,
                    ticks=args.ticks, commission=args.commission, fee=args.fee):
        print(path, flush=True)


if __name__ == "__main__":
    main()
