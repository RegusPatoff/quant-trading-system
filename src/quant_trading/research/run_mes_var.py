"""Publish exploratory MES-VAR-001 replays using the shared MES research engine."""

import argparse
from collections import Counter
from datetime import UTC, date, datetime
import hashlib
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import platform

import pandas as pd

from quant_trading.data import databento_mes
from quant_trading.research import mes_fvab, mes_orb, mes_var, run_mes_fvab, run_mes_orb, volume_profile
from quant_trading.research import fvab_diagnostics, mes_var_experiments, mes_var_level_stop
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.registry import _git_context


PERIODS = {
    "integration": ("2024-10-07", "2024-10-12"),
    "development": ("2019-05-06", "2024-01-01"),
    "diagnostic": ("2024-01-01", "2026-01-01"),
}
EXTRA = ("events.csv", "current_profiles.csv", "profile_levels.csv", "quality_report.json",
         "run_manifest.json", "research_report.md")
FUNNEL = ("breakout_attempt", "valid_rejections", "ambiguous_rejection", "confirmed", "confirmed_1",
          "confirmed_2", "expired_setups", "pre_order_risk_rejections", "entry_order", "entry_cancelled",
          "entry_fill", "risk_breach", "trailing_activated")
RULES = {
    "profile_start": "09:30", "profile_end": "16:00", "profile_minimum_minutes": 30,
    "profile_method": volume_profile.PROFILE_METHOD, "value_area_method": volume_profile.AREA_METHOD,
    "value_area": .70, "entry_start": "10:00", "entry_end_inclusive": "11:30", "exit_at": "12:00",
    "signal_minutes": 1, "breakout_points": .50, "reentry_points": .25, "confirmation_bars": 2,
    "min_body_ratio": .40, "close_location_long_min": .70, "close_location_short_max": .30,
    "stop_buffer_points": .50, "risk_points": [mes_var.RISK_MIN, mes_var.RISK_MAX],
    "tick_points": mes_orb.TICK, "usd_per_point": mes_orb.MULTIPLIER, "trailing_activation_r": 1,
    "trailing_distance_r": .75, "fixed_target_active": False, "max_entries_per_session": 1,
    "signals": "CURRENT only; snapshot available at rejection minute open; POC diagnostic",
    "fill_policy": "authorize from confirmation close plus slippage; exact next minute OPEN plus slippage",
    "risk_breach_policy": "keep fill; stop active immediately; emergency at first subsequent observed OPEN",
    "stop_priority": "standing stop intraminute; stop at open before pending market exits except noon",
    "trailing_rounding": "distance ceil to ticks, round stop towards protection, never loosen",
    "rollover_policy": "one publisher and instrument per regular session; fresh profile every day",
    "calendar": "XNYS full cash session, CMES schedule and observed MES availability",
}


def register(catalog, *, level_stop=False, variant=None):
    experiments = {row["name"]: row["id"] for row in catalog.experiments()}
    trial = mes_var_experiments.VARIANTS[variant] if variant else None
    strategy = trial.name if trial else mes_var_level_stop.STRATEGY if level_stop else mes_var.STRATEGY
    if strategy in experiments:
        return experiments[strategy]
    if trial:
        return catalog.create(
            strategy, "Current Value Area False Breakout", "Futuros CME", trial.description,
            instrument="MES", state="EXPLORATORY", tags=("MES", "VAR", "Ablación"),
            description="Experimento independiente de MES-VAR-001.", related_id=experiments[mes_var.STRATEGY],
        )
    if level_stop:
        return catalog.create(
            strategy, "Current Value Area False Breakout", "Futuros CME",
            "Situar el stop inicial dos ticks fuera del VAH o VAL congelado puede cambiar la pérdida y el trailing.",
            instrument="MES", state="EXPLORATORY", tags=("MES", "VAR", "Level Stop"),
            description="Versión 1.1.0. Stop inicial por nivel congelado.", related_id=experiments.get(mes_var.STRATEGY),
        )
    return catalog.create(
        mes_var.STRATEGY, "Current Value Area False Breakout", "Futuros CME",
        "El rechazo intraminuto del VAH o VAL acumulado actual, seguido de una vela que confirma "
        "presión direccional, puede generar movimientos de reversión explotables con un stop estructural próximo",
        instrument="MES", state="EXPLORATORY", tags=("MES", "VAR", "Volume Profile"),
        description="Versión 1.0.0. Exploración de confirmaciones de 1 minuto con perfiles causales.",
    )


def clean_metrics(value):
    if isinstance(value, dict):
        return {name: clean_metrics(item) for name, item in value.items()}
    if isinstance(value, float) and not isfinite(value):
        return None
    return value


def summarize(signals, trades, equity, sessions, counts, start, end):
    result = run_mes_fvab.metrics_for(trades, equity, signals, start, end)
    eligible = sum(s["issue"] is None for s in sessions)
    exposure = result["exposure_minutes"]
    distances = trades.initial_risk_ticks.dropna()
    stop_distances = {name: float(distances.quantile(value)) for name, value in
                      (("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("max", 1))} if len(distances) else {}
    result.update(
        funnel={key: counts.get(key, 0) for key in FUNNEL},
        eligible_sessions=eligible, net_usd_per_eligible_session=result["net_profit_usd"] / eligible if eligible else None,
        exposure_minutes=exposure, exposure_pct_of_morning=100 * exposure / (eligible * 120) if eligible else None,
        mean_initial_risk_ticks=float(distances.mean()) if len(distances) else None,
        initial_risk_ticks_quantiles=stop_distances,
        reach_one_r=int(trades.mfe_r.ge(1).sum()),
        giveback_usd=float(trades.giveback_usd.sum()),
        exit_reasons={name: int(trades.reason.eq(name).sum()) for name in
                      ("stop", "trailing_stop", "VAH_INVALIDATION", "VAL_INVALIDATION", mes_var.EMERGENCY,
                       "session_close", "critical_gap")},
        **{f"mean_{field}": float(trades[field].mean()) if len(trades) else None
           for field in ("mfe_points", "mae_points", "mfe_r", "mae_r")},
    )
    return clean_metrics(result)


def _write_extras(path, profiles, factory, quality, metrics, run_id, strategy, paired=None):
    profiles.to_csv(path / "profile_levels.csv", index=False)
    (pd.DataFrame(factory.events) if factory.events else
     pd.DataFrame(columns=["session", "timestamp_utc", "event", "setup_id", "direction"])).to_csv(
        path / "events.csv", index=False,
    )
    (pd.DataFrame(factory.snapshots) if factory.snapshots else
     pd.DataFrame(columns=["session", "available_utc", "vah", "val", "poc"])).to_csv(
        path / "current_profiles.csv", index=False,
    )
    (path / "quality_report.json").write_text(json.dumps(quality, indent=2, allow_nan=False), encoding="utf-8")
    (path / "research_report.md").write_text(
        f"# {strategy} · Exploración histórica\n\n"
        f"Sesiones elegibles: {metrics['eligible_sessions']}. Operaciones: {metrics['trades']}. "
        f"P&L neto: {metrics['net_profit_usd']:.2f} USD.\n\n"
        "La aproximación OHLCV desconoce el orden intraminuto y el volumen negociado por precio. "
        "Los periodos son exploratorios y el coste es un supuesto de simulación.\n",
        encoding="utf-8",
    )
    if paired is not None:
        paired.to_csv(path / "paired_sessions.csv", index=False)
    manifest = {"run_id": run_id, "sha256": {entry.name: file_hash(entry) for entry in sorted(path.iterdir())}}
    (path / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def run(start, end, dataset, output, catalog, *, period, commission=.75, fee=0., ticks=(2, 1, 0),
        level_stop=False, variant=None, controls=None):
    start, end = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if start >= end or end > date(2026, 1, 1):
        raise ValueError("Intervalo inválido o dentro de 2026 reservado")
    if not all(isfinite(cost) and cost >= 0 for cost in (commission, fee)):
        raise ValueError("Los costes deben ser finitos y no negativos")
    if not ticks or any(tick not in (0, 1, 2) for tick in ticks):
        raise ValueError("Los escenarios congelados son 0, 1 y 2 ticks")
    if variant is not None and (level_stop or variant not in mes_var_experiments.VARIANTS):
        raise ValueError("La ablación requiere el stop estructural de MES-VAR-001")
    trial = mes_var_experiments.VARIANTS[variant] if variant else None
    if trial and controls is None:
        controls = mes_var_experiments.archived_controls(catalog, period, ticks)
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if dataset == output or dataset in output.parents:
        raise ValueError("Los resultados requieren una carpeta independiente del snapshot")
    quality_path = dataset / "quality.json"
    input_quality = json.loads(quality_path.read_bytes())
    query = input_quality["inventory"]["query"]
    if (query["dataset"], query["schema"], query["symbols"], input_quality.get("price_adjustment")) != (
        "GLBX.MDP3", "ohlcv-1m", ["MES.n.0"], "none"
    ):
        raise ValueError("Se requieren barras MES.n.0 OHLCV-1m sin ajuste")
    left, right = (pd.Timestamp(day, tz=mes_orb.NY) for day in (start, end))
    if left.tz_convert("UTC").value < query["start"] or right.tz_convert("UTC").value > query["end"]:
        raise ValueError("El intervalo no está cubierto por la consulta original")
    bars = databento_mes.load_mes_bars(left, right, directory=dataset)
    if bars.empty:
        raise ValueError("Intervalo sin barras MES")
    contracts = bars[["publisher_id", "instrument_id"]].drop_duplicates().sort_values(["publisher_id", "instrument_id"])
    commit, dirty = _git_context()
    strategy = mes_var_level_stop if level_stop else mes_var
    name = trial.name if trial else strategy.STRATEGY
    config = {
        "experiment": name, "strategy_version": mes_var_experiments.VERSION if trial else strategy.VERSION,
        "engine_version": mes_fvab.VERSION,
        "mode": "historical_research", "period": period, "start_ny": str(left), "end_ny_exclusive": str(right),
        "git_head": commit,
        "code_sha256": {Path(module).name: file_hash(module) for module in (
            __file__, mes_var.__file__, mes_fvab.__file__, mes_orb.__file__, volume_profile.__file__,
            databento_mes.__file__, run_mes_fvab.__file__, run_mes_orb.__file__,
        )},
        "dependencies": {"python": platform.python_version(), **{
            name: version(name) for name in ("pandas", "numpy", "pyarrow", "exchange-calendars", "tzdata")
        }},
        "rules": RULES,
        "dataset": {"query": query, "snapshot_report_sha256": file_hash(quality_path),
                    "selected_bars_sha256": hashlib.sha256(pd.util.hash_pandas_object(bars, index=False).to_numpy().tobytes()).hexdigest(),
                    "rows": len(bars), "contracts": contracts.astype(int).to_dict("records"),
                    "price_adjustment": "none"},
    }
    if level_stop:
        config["rules"] = RULES | {"initial_stop": "LONG: frozen VAL minus two ticks; SHORT: frozen VAH plus two ticks"}
        path = Path(mes_var_level_stop.__file__)
        config["code_sha256"][path.name] = file_hash(path)
    if trial:
        config["rules"] = RULES | trial.rules
        for module in (mes_var_experiments, fvab_diagnostics):
            path = Path(module.__file__)
            config["code_sha256"][path.name] = file_hash(path)
    experiment = register(catalog, level_stop=level_stop, variant=variant)
    extra_files = (*EXTRA, "paired_sessions.csv") if trial else EXTRA
    degraded = {row["date"] for row in input_quality.get("provider_non_available_dates", [])}
    for slippage in ticks:
        assumptions = mes_orb.Assumptions(commission + fee, slippage, 1)
        scenario = config | {"assumptions": dict(commission_per_side=commission, exchange_fee_per_side=fee,
                                                slippage_ticks=slippage, contracts=1,
                                                initial_equity=assumptions.initial_equity)}
        if trial:
            control = controls[slippage]
            baseline = control["config"]
            for key in ("dataset", "start_ny", "end_ny_exclusive", "assumptions", "dependencies", "engine_version"):
                if baseline[key] != scenario[key]:
                    raise ValueError(f"El control VAR difiere en {key}")
            if (baseline["experiment"] != mes_var.STRATEGY
                    or str(baseline.get("period")) != period or baseline["rules"] != RULES):
                raise ValueError("Se requiere un control VAR con stop estructural y reglas originales")
            scenario["control_run_id"] = control["id"]
        run_id = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
        target = output / run_id
        fresh = not target.exists()
        if fresh:
            try:
                factory = mes_var_experiments.PolicyFactory(variant) if trial else strategy.PolicyFactory()
                signals, trades, equity, profiles, sessions, counts = mes_fvab.simulate(
                    bars, start, end, assumptions, degraded_dates=degraded, policy_factory=factory,
                    current_session=True,
                )
                trades["commission_usd"] = 2 * commission
                trades["exchange_fee_usd"] = 2 * fee
                metrics = summarize(signals, trades, equity, sessions, counts, start, end)
                paired = None
                if trial:
                    paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
                        control, trades, sessions, equity, variant,
                    )
                    metrics["funnel"]["pre_order_cost_rejections"] = counts.get("pre_order_cost_rejections", 0)
                    reason = mes_var_experiments.NO_CONTINUATION
                    metrics["exit_reasons"][reason] = int(trades.reason.eq(reason).sum())
                metrics.update(commission_only_usd=float(trades.commission_usd.sum()),
                               exchange_fees_usd=float(trades.exchange_fee_usd.sum()))
                quality = dict(eligible_sessions=metrics["eligible_sessions"], sessions=sessions, counts=counts,
                               exclusions=dict(Counter(s["issue"] for s in sessions if s["issue"])),
                               input_first_utc=str(bars.bar_start_utc.min()), input_last_utc=str(bars.bar_start_utc.max()))
                if not abs(equity.equity_usd.iloc[-1] - assumptions.initial_equity - metrics["net_profit_usd"]) < 1e-6:
                    raise ValueError("El P&L neto no reconcilia con el capital final")
                run_mes_orb.publish_run(
                    target, scenario, metrics | {"coverage": {k: v for k, v in quality.items() if k != "sessions"}},
                    signals, trades, equity, extra_files=extra_files,
                    extra=lambda path: _write_extras(path, profiles, factory, quality, metrics, run_id, name, paired),
                )
            except (OSError, ValueError, KeyError, AssertionError) as error:
                catalog.record_failure(experiment, scenario, str(error), dataset=dataset,
                                       period_class="exploración", git_dirty=dirty)
                raise
        manifest = json.loads((target / "run_manifest.json").read_bytes())
        expected = {"config.json", "metrics.json", "signals.csv", "trades.csv", "equity.csv", *extra_files} - {"run_manifest.json"}
        if (manifest["run_id"] != run_id or set(manifest["sha256"]) != expected
                or any(file_hash(target / name) != digest for name, digest in manifest["sha256"].items())):
            raise ValueError(f"El manifiesto difiere para {run_id}")
        catalog.import_run(experiment, target, dataset=dataset, period_class="exploración",
                           executed_at=datetime.now(UTC).isoformat() if fresh else None, git_dirty=dirty)
        yield target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", required=True, choices=PERIODS)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--commission", default=.75, type=float)
    parser.add_argument("--fee", default=0., type=float)
    parser.add_argument("--ticks", type=int, nargs="+", choices=(2, 1, 0), default=(2, 1, 0))
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--level-stop", action="store_true", help="Use two ticks outside the frozen VAH or VAL")
    variants.add_argument("--variant", choices=mes_var_experiments.VARIANTS, help="Run one of the standalone VAR ablations")
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    dataset = args.dataset
    if dataset is None:
        reference = next((row for row in catalog.runs() if row["id"].startswith("9510e8a0")), None)
        dataset = reference["dataset_dir"] if reference else None
    if dataset is None:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    output = args.output or Path("artifacts/mes_var_001_level_stop" if args.level_stop else "artifacts/mes_var_001")
    if args.variant and args.output is None:
        output = Path("artifacts/mes_var_001_experiments") / args.variant
    for path in run(*PERIODS[args.period], dataset, output, catalog, period=args.period,
                    commission=args.commission, fee=args.fee, ticks=args.ticks, level_stop=args.level_stop,
                    variant=args.variant):
        print(path, flush=True)


if __name__ == "__main__":
    main()
