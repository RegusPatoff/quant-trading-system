"""Run isolated VOLUME exit and concurrent-entry hypotheses on already inspected periods."""

from functools import partial
from pathlib import Path

import pandas as pd

from quant_trading.research import audit_mes_holdout_2026 as audit, fvab_diagnostics, mes_ml_classifier as ml, mes_orb
from quant_trading.research import run_mes_ml_classifier as runner
from quant_trading.research import run_mes_ml_execution_research as execution, run_mes_volume_sizing as sizing
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import read_table

NAME = "MES-ML-VOLUME-065-ISOLATION"
PERIODS = {"2023": "ml_validation", "2024–2025": "ml_diagnostic", "2026": "holdout_2026"}
HOURS = {"FULL": "15:30", "AM": "11:55"}
CONTROLS = {
    "FULL": ("MES-ML-VOLUME-065-2POS-2MES", "MES-ML-VOLUME-065-1POS-2MES",
             "MES-COMMON-EXITS-001-e377e66bdc-FULL"),
    "AM": ("MES-ML-EXECUTION-001-VOLUME-0677e94999", None, "MES-ML-EXECUTION-001-VOLUME-e3cffa9ac6"),
}
VARIANTS = {
    "FIXED-2": (2, False, 0, False),
    "FIXED-1": (1, False, 0, False),
    "TRAILING": (2, True, 0, False),
    "TIME": (2, False, 6, False),
    "CONDITIONAL": (2, False, 0, True),
    "TRAILING-TIME": (2, True, 6, False),
}


def archived_run(runs, experiment, period):
    name = f"MES-HOLDOUT-2026-{experiment}" if period == "holdout_2026" else experiment
    candidates = [run for run in runs if run["name"] == name and run["status"] == "completed"
                  and run["config"]["period"] == period and run["config"]["assumptions"]["slippage_ticks"] == 2]
    if len(candidates) != 1:
        raise ValueError(f"Se requiere un control único de 2 ticks para {name}, {period}")
    match, = candidates
    return match


def replay(market, predictions, reference, variant):
    positions, trailing, progress, condition = VARIANTS[variant]
    costs = reference["config"]["assumptions"]
    assumptions = mes_orb.Assumptions(costs["commission_per_side"], costs["slippage_ticks"],
                                    costs["contracts"], costs["initial_equity"])
    policy = execution.Rules(trailing=trailing, progress_bars=progress)
    start = pd.Timestamp(reference["config"]["start_ny"]).date()
    return sizing.concurrent.replay_concurrent(
        market, predictions, start, assumptions, position_limit=positions, same_direction=True,
        preserve_risk=True, require_favorable_open_leg=condition,
        policy_factory=partial(execution.ExecutionPolicy, rules=policy),
    )


def publish(catalog, output, market, result, control, hours, variant, context, selection):
    positions, trailing, progress, condition = VARIANTS[variant]
    name = f"{NAME}-{hours}-{variant}"
    config = {key: value for key, value in control["config"].items()
              if key not in ("run_id", "holdout_2026", "selection_id", "indicator_source")}
    config.update(experiment=name, mode="historical_research", context=context, control_run_id=control["id"],
                  period="retrospective_2026" if control["config"].get("holdout_2026") else control["config"]["period"],
                  introduced_after_holdout=True, study_selection_id=selection.name)
    config["rules"] = config["rules"] | {
        "max_concurrent_positions": positions, "maximum_gross_contracts": positions * 2,
        "entry_end_inclusive_ny": HOURS[hours], "entry_filter": "all",
        "confidence_threshold": .65, "trailing_stop": ml.TRAILING_STOP_RULES if trailing else None,
        "progress_exit_bars": progress, "progress_exit_min_r": .5,
        "additional_entry_requires_favorable_close": condition,
        "simultaneous_direction": "same side",
    }
    path = output / "runs" / f"VI-{hours}-{variant}" / runner.digest(config)
    if not path.exists():
        signals, trades, equity = result
        start, end = (pd.Timestamp(config[field]).date() for field in ("start_ny", "end_ny_exclusive"))
        metrics = runner.finance(trades, equity, signals, start, end, len(market.windows))
        metrics["exit_reasons"].update(
            {reason: int(trades.reason.eq(reason).sum()) for reason in ("no_progress", "trailing_stop")})
        metrics["concurrent"] = sizing.concurrent.concurrent_statistics(
            control, signals, trades, sizing.concurrent.exposure_events(trades))
        coverage = {"sessions": market.sessions, "eligible_sessions": len(market.windows)}
        sizing.archive.publish(path, config, metrics, signals, trades, equity, market.indicator, coverage, None)
    fvab_diagnostics.verified_sessions({"id": path.name, "artifact_dir": path})
    experiment = next((row["id"] for row in catalog.experiments() if row["name"] == name), None)
    if experiment is None:
        experiment = catalog.create(name, f"VOLUME 0,65 · {hours} · {variant}", "Futuros CME",
                                    "Aislar los cambios propuestos tras revisar el holdout de 2026.",
                                    instrument="MES", tags=("MES", "ML", "VOLUME"), related_id=control["experiment_id"])
    catalog.import_run(experiment, path, dataset=control["dataset_dir"], period_class="exploración",
                       git_dirty=context["git_dirty"])
    return path.name


def compare_all(catalog, output, sources, context, selection):
    rows, trade_pairs = [], []
    for period, controls in sources.items():
        full = controls["FULL"][0]
        market, _ = sizing.audit.archived_market(full)
        frozen = sizing.frozen_signals(full)
        local_time = frozen.index.tz_convert(mes_orb.NY).strftime("%H:%M")
        for hours, cutoff in HOURS.items():
            base_run, single_run, combined_run = controls[hours]
            active = frozen.loc[local_time <= cutoff]
            pd.testing.assert_frame_equal(active, sizing.frozen_signals(base_run), check_exact=True)
            baseline = read_table(base_run, "trades.csv", audit.TIMES)
            archived = {"FIXED-2": base_run, "FIXED-1": single_run, "TRAILING-TIME": combined_run}
            for variant in VARIANTS:
                result = replay(market, active, full, variant)
                existing = archived.get(variant)
                if existing is not None:
                    sizing.validate_reproduction(result, existing, trailing_stop=VARIANTS[variant][1])
                    run_id = existing["id"]
                else:
                    run_id = publish(catalog, output, market, result, base_run, hours, variant, context, selection)
                signals, trades, equity = result
                pair = audit.pair_rows(baseline, trades)
                metadata = {"period": period, "hours": hours, "variant": variant, "run_id": run_id,
                            "control_id": base_run["id"]}
                trade_pairs.append(pair.assign(**metadata))
                rows.append(metadata | {"trades": len(trades), "max_drawdown_usd": equity.drawdown_usd.max(),
                                        "rejected_by_condition": int(signals.status.eq("existing_position_not_favorable").sum()),
                                        **audit.pair_summary(pair)})
            print(f"{period} · {hours} · 6 configuraciones verificadas", flush=True)
    return pd.DataFrame(rows), pd.concat(trade_pairs, ignore_index=True)


def main():
    catalog = Catalog()
    runs = catalog.runs(include_archived=False)
    sources = {period: {hours: tuple(archived_run(runs, name, archive_period) if name else None for name in controls)
                        for hours, controls in CONTROLS.items()} for period, archive_period in PERIODS.items()}
    context = runner.code_context()
    for module in (execution, sizing, sizing.concurrent, sizing.audit, sizing.archive, audit):
        context["code_sha256"][Path(module.__file__).name] = file_hash(module.__file__)
    context["code_sha256"][Path(__file__).name] = file_hash(__file__)
    config = {"study": NAME, "runs": {period: {hours: [r["id"] if r else None for r in controls]
                                             for hours, controls in scopes.items()} for period, scopes in sources.items()},
              "introduced_after_holdout": True, "variants": VARIANTS, "slippage_ticks_per_side": 2, "context": context}
    output = runner.ROOT.resolve()
    selection = output / "volume_exit_selection" / runner.digest(config)
    runner.publish_bundle(selection, "mes-volume-exit-selection", ("config.json",),
                          lambda path: runner.dump(path / "config.json", config))
    summary, pairs = compare_all(catalog, output, sources, context, selection)
    destination = output / "volume_exit_isolation" / selection.name

    def write(path):
        summary.to_csv(path / "trading.csv", index=False)
        pairs.to_csv(path / "paired_trades.csv", index=False)

    runner.publish_bundle(destination, "mes-volume-exit-isolation", ("trading.csv", "paired_trades.csv"), write)
    print(summary[["period", "hours", "variant", "trades", "net_variant", "delta_usd", "rejected_by_condition",
                   "target_lost_by_early_exit", "stop_saved_by_early_exit"]].to_string(index=False), flush=True)
    print(f"Informe verificado: {destination}", flush=True)


if __name__ == "__main__":
    main()
