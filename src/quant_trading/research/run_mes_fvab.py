"""Run and register MES-FVAB-001 using the existing research artifact contract."""

import argparse
from collections import Counter
from datetime import UTC, date, datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from quant_trading.data import databento_mes
from quant_trading.research import mes_fvab as fvab, mes_orb, run_mes_orb, volume_profile
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.registry import _git_context

EXTRA = ("profile_levels.csv", "quality_report.json", "run_manifest.json", "research_report.md")


def _weekly_interval(trades, start, end):
    weeks = pd.period_range(pd.Timestamp(start).to_period("W-SUN"),
                            (pd.Timestamp(end) - pd.Timedelta(days=1)).to_period("W-SUN"), freq="W-SUN")
    if len(trades) < 50 or len(weeks) < 52:
        return {"interval_95_usd": None, "reason": "Requires 50 trades and 52 calendar weeks"}
    exited = trades["exit_utc"].dt.tz_convert(fvab.NY).dt.tz_localize(None).dt.to_period("W-SUN")
    values = trades.groupby(exited)["net_usd"].agg(["sum", "size"]).reindex(weeks, fill_value=0).to_numpy()
    rng = np.random.default_rng(1)
    starts = rng.integers(0, len(weeks), size=(2000, (len(weeks) + 3) // 4))
    indices = ((starts[:, :, None] + np.arange(4)) % len(weeks)).reshape(2000, -1)[:, :len(weeks)]
    samples = values[indices].sum(axis=1)
    samples = samples[samples[:, 1] > 0]
    return {"interval_95_usd": np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975]).tolist(),
            "method": "Circular overlapping weekly blocks of 4 weeks, 2000 draws, seed 1",
            "limitation": "Exploratory; stationarity and dependence beyond the block remain unverified"}


def metrics_for(trades, equity, signals, start, end, *, invalidation_exit=False):
    metrics = run_mes_orb.summarize(trades, equity, signals)
    win, loss = metrics["average_win_usd"], metrics["average_loss_usd"]
    metrics.update(
        exit_reasons={key: int(trades["reason"].eq(key).sum()) for key in
                      ("stop", "target_touch", "session_close", "critical_gap")},
        ambiguous_intrabar=int(trades["ambiguous_intrabar"].eq(True).sum()),
        long=int(trades["direction"].eq(1).sum()), short=int(trades["direction"].eq(-1).sum()),
        expectancy_r=float(trades["net_r"].mean()) if len(trades) else None,
        average_duration_minutes=metrics["exposure_minutes"] / len(trades) if len(trades) else None,
        average_win_loss_ratio=win / abs(loss) if win is not None and loss else None,
        total_modeled_cost_usd=metrics["commissions_usd"] + metrics["modeled_slippage_usd"],
        expectancy_uncertainty=_weekly_interval(trades, start, end),
    )
    explanations = {"profit_factor": "No losing trades", "average_win_usd": "No winning trades",
                    "average_loss_usd": "No losing trades", "average_win_loss_ratio": "Requires wins and losses"}
    metrics["undefined_metrics"] = {
        key: explanations.get(key, "No completed trades") for key, value in metrics.items() if value is None
    }
    metrics["breakdowns"] = {}
    if invalidation_exit:
        metrics["exit_reasons"][fvab.INVALIDATION_EXIT] = int(trades.reason.eq(fvab.INVALIDATION_EXIT).sum())
    if len(trades):
        ny = trades["entry_utc"].dt.tz_convert(fvab.NY)
        for name, grouping in (("year", ny.dt.year), ("entry_hour_ny", ny.dt.strftime("%H:00")),
                               ("direction", trades["direction"].map({1: "LONG", -1: "SHORT"}))):
            metrics["breakdowns"][name] = {
                str(key): {"trades": len(group), "net_usd": float(group["net_usd"].sum()),
                           "mean_r": float(group["net_r"].mean())}
                for key, group in trades.groupby(grouping, sort=True)
            }
    return metrics


def experiment_id(catalog):
    for experiment in catalog.experiments():
        if experiment["name"] == fvab.STRATEGY:
            return experiment["id"]
    return catalog.create(
        fvab.STRATEGY, "MES Failed Value Area Breakout", "Futuros CME",
        "Las rupturas fallidas del área de valor de la sesión regular anterior pueden generar "
        "movimientos de reversión intradía explotables después de costes de ejecución",
        instrument="MES", state="EXPLORATORY", tags=("MES", "Volume Profile", "FVAB"),
        description="Hipótesis v1.0.0. Conclusión y decisión pendientes.",
    )


def _write_extras(path, profiles, quality, metrics, scenario, run_id):
    profiles.to_csv(path / "profile_levels.csv", index=False)
    (path / "quality_report.json").write_text(json.dumps(quality, indent=2, allow_nan=False), encoding="utf-8")
    (path / "research_report.md").write_text(
        "# MES-FVAB-001\n\n"
        f"Periodo: {scenario['start_ny']} a {scenario['end_ny_exclusive']} (exclusivo).\n\n"
        f"Slippage configurado: {scenario['assumptions']['slippage_ticks']} ticks por fill no limitado.\n\n"
        f"Operaciones: {metrics['trades']}. P&L neto: {metrics['net_profit_usd']:.2f} USD.\n\n"
        f"Sesiones válidas: {quality['eligible_sessions']}. Exclusiones: {quality['exclusions']}.\n\n"
        "Perfil aproximado por OHLCV. El intervalo estadístico es exploratorio. "
        "El ticker negociable puede faltar y la decisión económica permanece pendiente.\n",
        encoding="utf-8",
    )
    (path / "run_manifest.json").write_text(json.dumps({
        "run_id": run_id, "sha256": {item.name: file_hash(item) for item in sorted(path.iterdir())},
    }, indent=2), encoding="utf-8")


def run_scenarios(start, end, dataset, output, catalog, *, commission, fee=0.0, contracts=1, ticks=(0, 1, 2),
                  period_class=None, controls=None, fvab002=False, fixed_target=False, structural_controls=None,
                  ablation=None, ablation_controls=None):
    start, end = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if (controls is not None or fvab002) and end > date(2026, 1, 1):
        raise ValueError("2026 is reserved")
    if (fvab002 and controls is not None) or (fixed_target and not fvab002) or (
        structural_controls is not None and (not fvab002 or fixed_target)
    ) or ((ablation is None) != (ablation_controls is None)) or (
        ablation is not None and (ablation not in {"C", "D"} or not fvab002 or fixed_target
                                  or structural_controls is not None)
    ):
        raise ValueError("Incompatible strategy options")
    if start >= end or not all(np.isfinite(cost) and cost >= 0 for cost in (commission, fee)):
        raise ValueError("Invalid period or execution costs")
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if dataset == output or dataset in output.parents:
        raise ValueError("Store results outside the snapshot")
    report_path = dataset / "quality.json"
    report = json.loads(report_path.read_bytes())
    query = report["inventory"]["query"]
    if (query["dataset"], query["schema"], query["symbols"], report.get("price_adjustment")) != (
        "GLBX.MDP3", "ohlcv-1m", ["MES.n.0"], "none"
    ):
        raise ValueError("Expected unadjusted Databento MES.n.0 OHLCV-1m")
    left, right = (pd.Timestamp(day, tz=fvab.NY).tz_convert("UTC") for day in (start, end))
    available_start, available_end = (pd.Timestamp(query[key], unit="ns", tz="UTC") for key in ("start", "end"))
    if left < available_start or pd.Timestamp(f"{end} 00:00", tz="UTC") > available_end:
        raise ValueError("Interval exceeds snapshot query dates")
    bars = databento_mes.load_mes_bars(max(left - pd.Timedelta(days=14), available_start),
                                      min(right, available_end), directory=dataset)
    if bars.empty:
        raise ValueError("The selected dataset has no bars")
    identity_columns = ["publisher_id", "instrument_id"]
    identities = bars[identity_columns].dropna().drop_duplicates().sort_values(identity_columns).astype(int)
    commit, dirty = _git_context()
    config = {
        "experiment": fvab.STRATEGY, "engine_version": fvab.VERSION, "mode": "historical_research",
        "start_ny": str(left.tz_convert(fvab.NY)), "end_ny_exclusive": str(right.tz_convert(fvab.NY)),
        "git_head": commit,
        "code_sha256": {Path(module).name: file_hash(module) for module in (
            __file__, fvab.__file__, mes_orb.__file__, volume_profile.__file__, databento_mes.__file__,
            run_mes_orb.__file__,
        )},
        "dependencies": {"python": platform.python_version(), **{
            name: version(name) for name in ("pandas", "pyarrow", "numpy", "exchange-calendars", "tzdata")
        }},
        "rules": {
            "profile_start": "09:30", "profile_end": "16:00", "entry_start": "09:35",
            "entry_end_inclusive": "11:30", "exit_at": "12:00", "value_area": 0.70, "tick_points": 0.25,
            "usd_per_point": 5, "signal_minutes": 5, "breakout_points": 0.50, "confirmation_points": 0.25,
            "confirmation_bars": 4, "stop_buffer_points": 0.50, "risk_points": [4, 16], "reward_risk": 1.5,
            "profile_method": fvab.PROFILE_METHOD, "value_area_method": fvab.AREA_METHOD,
            "rollover_policy": "stable identities within and across reference and current session",
            "calendar": "XNYS full cash session, CMES schedule and observed MES availability",
            "fill_policy": "next minute open; stop first; targets at limit; critical gaps exit at first same-session open",
        },
        "dataset": {
            "query": query, "snapshot_report_sha256": file_hash(report_path), "rows": len(bars),
            "selected_bars_sha256": hashlib.sha256(pd.util.hash_pandas_object(bars, index=False).to_numpy().tobytes()).hexdigest(),
            "contracts_including_warmup": identities.to_dict("records"),
        },
    }
    extra_files = EXTRA
    if fvab002:
        from quant_trading.research import mes_fvab_002

        matches = [item["id"] for item in catalog.experiments() if item["name"] == mes_fvab_002.STRATEGY]
        identifier = matches[0] if matches else catalog.create(
            mes_fvab_002.STRATEGY, "Failed Value Area Breakout with Level Rejection Exits", "Futuros CME",
            "Confirmar la reversión después de un fallo de ruptura y cerrar ante un rechazo confirmado "
            "de niveles congelados puede modificar la expectativa neta.",
            instrument="MES", state="EXPLORATORY", tags=("MES", "FVAB", "level-rejection"),
        )
        config["experiment"] = mes_fvab_002.STRATEGY
        config["code_sha256"]["mes_fvab_002.py"] = file_hash(mes_fvab_002.__file__)
        config["rules"].update(
            directional_confirmation_bars=2, current_profile_minimum_minutes=30,
            current_entry_snapshot="as of start of evaluated 5m bar",
            exit_profile_snapshots="frozen at entry", level_rejection_points=0.50,
            fixed_target_active=fixed_target, reward_risk=1.5 if fixed_target else None,
            fill_policy="next eligible open for confirmed rejection; protection and noon take precedence",
        )
        extra_files = (*EXTRA, "setup_events.csv", "current_profiles.csv")
    else:
        identifier = experiment_id(catalog)
    if controls is not None:
        from quant_trading.research import fvab_comparison

        identifier = fvab_comparison.variant_id(catalog, identifier)
        config["experiment"] = fvab_comparison.STRATEGY_C
        config["rules"]["invalidation_exit"] = "strict complete 5m close beyond VAH/VAL; next eligible open"
        config["code_sha256"]["fvab_comparison.py"] = file_hash(fvab_comparison.__file__)
        extra_files = (*EXTRA, "paired_sessions.csv", "paired_operations.csv", "comparison.json")
    if structural_controls is not None:
        from quant_trading.research import fvab_comparison, fvab_structural

        identifier = fvab_structural.register(catalog, identifier)
        config["experiment"] = fvab_structural.STRATEGY
        config["rules"]["structural_gate"] = fvab_structural.FROZEN
        config["code_sha256"].update({
            "fvab_structural.py": file_hash(fvab_structural.__file__),
            "fvab_comparison.py": file_hash(fvab_comparison.__file__),
        })
        extra_files += ("paired_sessions.csv", "discarded_baseline_trades.csv", "comparison.json")
    elif ablation:
        from quant_trading.research import fvab_diagnostics, fvab_structural

        parent = fvab_structural.register(catalog, identifier)
        identifier = fvab_diagnostics.register(catalog, parent, ablation)
        config["experiment"] = fvab_diagnostics.EXPERIMENTS[ablation]
        config["rules"]["structural_gate"] = fvab_structural.FROZEN
        if ablation == "C":
            config["rules"].update(directional_confirmation_bars=0, entry_trigger="failure_close")
        else:
            config["rules"].update(
                fixed_target_active=True, reward_risk=1.5, level_rejection_exit=False,
                fill_policy="next minute open; stop first; targets at limit; noon and critical gaps retained",
            )
        for module in (fvab_diagnostics, fvab_structural):
            config["code_sha256"][Path(module.__file__).name] = file_hash(module.__file__)
        extra_files += ("paired_sessions.csv", "comparison.json")
    degraded = {item["date"] for item in report.get("provider_non_available_dates", [])}
    results = []
    for slip in ticks:
        if slip not in (0, 1, 2):
            raise ValueError("The frozen sensitivity scenarios are 0, 1 and 2 ticks")
        assumptions = mes_orb.Assumptions(commission + fee, slip, contracts)
        scenario = config | {"assumptions": {
            "commission_per_side": commission, "exchange_fee_per_side": fee, "slippage_ticks": slip,
            "contracts": contracts, "initial_equity": assumptions.initial_equity,
        }}
        pair_controls = ablation_controls or structural_controls or controls
        if pair_controls is not None:
            control = pair_controls[slip]
            original = control["config"]
            for key in ("start_ny", "end_ny_exclusive", "dataset", "assumptions"):
                if scenario[key] != original[key]:
                    raise ValueError(f"Variant differs from the archived control: {key}")
            if ablation:
                fvab_diagnostics.verify_rules(config["rules"], original["rules"], ablation)
            else:
                added_rule = "structural_gate" if structural_controls is not None else "invalidation_exit"
                if {key: value for key, value in config["rules"].items() if key != added_rule} != original["rules"]:
                    raise ValueError("Rules other than the studied change differ from archived control")
            scenario["control_run_id"] = control["id"]
        run_id = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
        target = output / run_id
        fresh = not target.exists()
        if fresh:
            try:
                if ablation:
                    factory = fvab_diagnostics.Factory(slip, ablation)
                elif structural_controls is not None:
                    factory = fvab_structural.PolicyFactory(slip)
                else:
                    factory = mes_fvab_002.PolicyFactory(fixed_target) if fvab002 else None
                signals, trades, equity, profiles, sessions, counts = fvab.simulate(
                    bars, start, end, assumptions, degraded_dates=degraded,
                    invalidation_exit=controls is not None, policy_factory=factory,
                )
                trades["commission_usd"] = 2 * commission * contracts
                trades["exchange_fee_usd"] = 2 * fee * contracts
                metrics = metrics_for(trades, equity, signals, start, end, invalidation_exit=controls is not None)
                if factory:
                    metrics["level_rejection"] = mes_fvab_002.strategy_metrics(factory, trades, sessions)
                    for reason in (mes_fvab_002.SHORT_EXIT, mes_fvab_002.LONG_EXIT):
                        metrics["exit_reasons"][reason] = int(trades.reason.eq(reason).sum())
                metrics.update(commission_only_usd=float(trades["commission_usd"].sum()),
                               exchange_fees_usd=float(trades["exchange_fee_usd"].sum()))
                exclusions = Counter(row["issue"] for row in sessions if row["issue"])
                quality = {
                    "available_sessions": sum(bool(row["bars"]) and row["issue"] not in
                                              {"weekend", "equity_holiday"} for row in sessions),
                    "eligible_sessions": sum(row["issue"] is None for row in sessions),
                    "excluded_sessions": sum(count for reason, count in exclusions.items() if reason != "weekend"),
                    "exclusions": dict(exclusions), "sessions": sessions, "counts": counts,
                    "incomplete_profile_windows": sum(
                        row.get("profile_issue") == "incomplete_reference_window" for row in sessions
                    ),
                    "missing_execution_minutes": sum(row.get("missing_execution_minutes", 0) for row in sessions),
                    "signals": len(signals), "trades": len(trades),
                    "input_first_utc": str(bars["bar_start_utc"].min()),
                    "input_last_utc": str(bars["bar_start_utc"].max()),
                }
                if not np.isclose(equity["equity_usd"].iloc[-1] - assumptions.initial_equity,
                                  metrics["net_profit_usd"], atol=1e-6, rtol=0):
                    raise ValueError("Equity does not reconcile with closed net P&L")
                if controls is not None:
                    paired, operations, comparison = fvab_comparison.compare(control, signals, trades, sessions)
                    metrics["paired_comparison"] = comparison
                elif structural_controls is not None:
                    paired, discarded, comparison = fvab_structural.compare(control, signals, trades, sessions, factory.events)
                    metrics["paired_comparison"] = comparison
                elif ablation:
                    paired, comparison = fvab_diagnostics.compare(control, trades, sessions, equity, ablation)
                    metrics["paired_comparison"] = comparison

                def extras(path):
                    if factory:
                        pd.DataFrame(factory.events or [], columns=None if factory.events else
                                     ["session", "event", "timestamp_utc"]).to_csv(path / "setup_events.csv", index=False)
                        pd.DataFrame(factory.snapshots or [], columns=None if factory.snapshots else
                                     ["session", "available_utc", "valid"]).to_csv(path / "current_profiles.csv", index=False)
                    if pair_controls is not None:
                        paired.to_csv(path / "paired_sessions.csv", index=False)
                        if controls is not None:
                            operations.to_csv(path / "paired_operations.csv", index=False)
                        elif structural_controls is not None:
                            discarded.to_csv(path / "discarded_baseline_trades.csv", index=False)
                        (path / "comparison.json").write_text(
                            json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8",
                        )
                    _write_extras(path, profiles, quality, metrics, scenario, run_id)

                run_mes_orb.publish_run(
                    target, scenario, metrics | {"coverage": {key: value for key, value in quality.items() if key != "sessions"}},
                    signals, trades, equity, extra_files=extra_files, extra=extras,
                )
            except (OSError, ValueError, KeyError, AssertionError) as error:
                catalog.record_failure(identifier, scenario, str(error), dataset=dataset,
                                       period_class=period_class, git_dirty=dirty)
                raise
        manifest = json.loads((target / "run_manifest.json").read_bytes())
        expected = {"config.json", "metrics.json", "signals.csv", "trades.csv", "equity.csv", *extra_files} - {"run_manifest.json"}
        if manifest["run_id"] != run_id or set(manifest["sha256"]) != expected or any(file_hash(target / name) != digest
                                               for name, digest in manifest["sha256"].items()):
            raise ValueError("FVAB run failed manifest verification")
        catalog.import_run(identifier, target, dataset=dataset, period_class=period_class,
                           executed_at=datetime.now(UTC).isoformat() if fresh else None, git_dirty=dirty)
        results.append(target)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--dataset", default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--commission", type=float, required=True)
    parser.add_argument("--fee", type=float, default=0.0)
    parser.add_argument("--contracts", type=int, default=1)
    parser.add_argument("--ticks", type=int, nargs="+", choices=(0, 1, 2), default=(0, 1, 2))
    parser.add_argument("--phase", choices=("development", "validation", "exploration"), default="exploration")
    parser.add_argument("--strategy", choices=("001", "002"), default="001")
    parser.add_argument("--fixed-target", action="store_true", help="Enable the optional 1.5R target for FVAB-002")
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Set MES_PARQUET_DIR or pass --dataset")
    period = {"development": "entrenamiento", "validation": "validación", "exploration": "exploración"}
    for path in run_scenarios(
        args.start, args.end, args.dataset, args.output, Catalog(args.catalog),
        commission=args.commission, fee=args.fee, contracts=args.contracts, ticks=args.ticks,
        period_class=period[args.phase], fvab002=args.strategy == "002", fixed_target=args.fixed_target,
    ):
        print(path)


if __name__ == "__main__":
    main()
