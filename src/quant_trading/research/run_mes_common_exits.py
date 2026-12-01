"""Compare positive catalog strategies under fixed exits and two entry schedules."""

from collections import defaultdict
from functools import partial
from pathlib import Path

import pandas as pd

from quant_trading.research import fvab_diagnostics, mes_ml_classifier as ml, mes_orb
from quant_trading.research import run_mes_ml_classifier as runner, run_mes_orb
from quant_trading.research import run_mes_ml_execution_research as execution, run_mes_volume_sizing as sizing
from quant_trading.research.catalog import Catalog, file_hash

NAME = "MES-COMMON-EXITS-001"
SCENARIOS = {"FULL": "15:30", "AM": "11:55"}
TICKS = (0, 1, 2)
LOCAL = "MES-LOCAL-EXTREMA-001"


def key_for(run):
    config = run["config"]
    phase = config["period"].removeprefix("ml_") if run["name"] != LOCAL else "local"
    return phase, config["assumptions"]["slippage_ticks"]


def signal_source(run, by_id):
    config = run["config"]
    reference = config.get("provenance", {}).get("signal_source_run_id")
    if not reference and config["rules"].get("position_model") == "independent stops and targets per entry":
        reference = config["control_run_id"]
    return by_id[reference] if reference else run


def signature(run, source):
    config, rules = run["config"], run["config"]["rules"]
    candidate = config.get("candidate", {})
    original = source["config"]
    return {
        "source_name": source["name"],
        "model": original.get("model_id") or original.get("provenance", {}).get("refitted_model"),
        "threshold": rules.get("confidence_threshold", candidate.get("min_score")),
        "positions": rules.get("max_concurrent_positions", 1),
        "contracts": config["assumptions"]["contracts"],
        "session_limit": rules["max_entries_per_session"],
        "entry_filter": "all" if rules.get("entry_filter") in (None, "morning") else rules["entry_filter"],
        "risk_points": [float(value) for value in rules["risk_points"]],
    }


def build_cohort(runs):
    by_id = {run["id"]: run for run in runs}
    by_name = defaultdict(list)
    for run in runs:
        if run["status"] == "completed" and not run["name"].startswith(NAME + "-"):
            by_name[run["name"]].append(run)
    cases, excluded = {}, []
    for name, records in by_name.items():
        if name == LOCAL:
            records = [r for r in records if r["config"].get("rules", {}).get("risk_points") == [2, 16.5]
                       and r["config"]["start_ny"] == "2025-03-03" and r["config"]["end_ny_exclusive"] == "2025-03-17"]
        if not any(row["metrics"].get("net_profit_usd", 0) > 0 for row in records):
            continue
        expected = {"local"} if name == LOCAL else set(runner.EVALUATION)
        required = {(phase, ticks) for phase in expected for ticks in TICKS}
        data = [row for row in records if key_for(row) in required and row["config"]["rules"].get("execution_minutes") == 5]
        if len(data) != len(required) or {key_for(row) for row in data} != required:
            excluded.append(name)
            continue
        controls = {key_for(row): row for row in data}
        sources = {key: signal_source(row, by_id) for key, row in controls.items()}
        configs = [signature(row, sources[key]) for key, row in controls.items()]
        spec = configs[0]
        if any(item != spec for item in configs[1:]):
            raise ValueError(f"Los parámetros cambian entre periodos en {name}")
        case_id = runner.digest(spec)[:10]
        if case_id not in cases:
            cases[case_id] = {"id": case_id, "spec": spec, "names": [], "controls": controls, "sources": sources}
        cases[case_id]["names"].append(name)
        if name == spec["source_name"] or name.startswith(("MES-ML-VOLUME-065-", "MES-ML-ALL-055-")):
            cases[case_id].update(controls=controls, sources=sources)
    return list(cases.values()), excluded


def cached_market(run, cache):
    if run["id"] not in cache:
        cache[run["id"]] = sizing.audit.archived_market(run)[0]
    return cache[run["id"]]


def trade_inputs(case, source, market, clock):
    spec = case["spec"]
    scored = sizing.frozen_signals(source)
    threshold = spec["threshold"]
    if threshold is not None:
        confidence = scored.score_long.where(scored.pred_long.eq(1), scored.score_short)
        scored = scored.loc[confidence.ge(threshold)]
    local = scored.index.tz_convert(mes_orb.NY).strftime("%H:%M")
    scored = scored.loc[(local >= "10:00") & (local <= SCENARIOS[clock]) & scored.session.isin(market.windows)]
    return execution.entry_filter(scored, market.indicator, spec["entry_filter"])


def replay(case, market, scores, assumptions, start):
    spec = case["spec"]
    risk = execution.Rules(max_risk_points=spec["risk_points"][1], progress_bars=6, trailing=True)
    return sizing.concurrent.replay_concurrent(
        market, scores, start, assumptions, position_limit=spec["positions"], same_direction=True,
        policy_factory=partial(execution.ExecutionPolicy, rules=risk), max_entries_per_session=spec["session_limit"],
    )


def publish(output, catalog, case, source, control, market, scores, clock, start, end, context):
    phase, ticks = key_for(control)
    spec = case["spec"]
    name = f"{NAME}-{case['id']}-{clock}"
    original = control["config"]
    config = {key: value for key, value in original.items() if key not in ("run_id", "context")}
    config.update(experiment=name, context=context, control_run_id=control["id"],
                  source_configurations=sorted(case["names"]), base_parameters=spec,
                  indicator_source={
                      "run_id": source["id"],
                      "directory": source["artifact_dir"].resolve().relative_to(output.parent).as_posix(),
                      "manifest_sha256": file_hash(source["artifact_dir"] / "run_manifest.json"),
                  })
    config["rules"] = original["rules"] | {
        "entry_filter": spec["entry_filter"], "entry_end_inclusive_ny": SCENARIOS[clock], "hours_scenario": clock,
        "atr_stop_multiple": 1.5, "reward_risk": 2, "trailing_stop": ml.TRAILING_STOP_RULES,
        "progress_exit_bars": 6, "progress_exit_min_r": .5, "common_exit_comparison": True,
    }
    path = output / "runs" / f"CE-{case['id']}" / runner.digest(config)
    fresh = not path.exists()
    if fresh:
        costs = original["assumptions"]
        assumptions = mes_orb.Assumptions(costs["commission_per_side"], ticks, spec["contracts"], costs["initial_equity"])
        signals, trades, equity = replay(case, market, scores, assumptions, start)
        if clock == "AM" and "MES-ML-EXECUTION-001-VOLUME-e3cffa9ac6" in case["names"]:
            peers = [r for r in catalog.runs() if r["name"] == "MES-ML-EXECUTION-001-VOLUME-e3cffa9ac6"
                     and r["status"] == "completed" and key_for(r) == (phase, ticks)]
            if len(peers) != 1:
                raise ValueError("Falta el control del que procede la gestión común")
            sizing.validate_reproduction((signals, trades, equity), peers[0], trailing_stop=True)
        exposure = sizing.concurrent.exposure_events(trades)
        metrics = runner.finance(trades, equity, signals, start, end, len(market.windows))
        metrics["concurrent"] = sizing.concurrent.concurrent_statistics(control, signals, trades, exposure)
        for reason in ("no_progress", "trailing_stop"):
            metrics["exit_reasons"][reason] = int(trades.reason.eq(reason).sum())
        if "classification" in control["metrics"] and "confidence_selection" in control["metrics"]:
            metrics.update(classification=control["metrics"]["classification"],
                           confidence_selection=control["metrics"]["confidence_selection"],
                           directional_signals=len(signals), entry_decisions=signals.status.value_counts().to_dict(),
                           control_metrics={key: control["metrics"][key] for key in
                                            ("net_profit_usd", "profit_factor", "max_drawdown_usd", "trades",
                                             "win_rate", "expectancy_usd")})
        paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
            control, trades, market.sessions, equity, clock, allow_multiple_trades=True,
            allow_multiple_control_trades=True)
        if metrics["concurrent"]["max_contracts"] > spec["positions"] * spec["contracts"]:
            raise ValueError("La ejecución supera el límite de exposición")

        def extra(folder):
            paired.to_csv(folder / "paired_sessions.csv", index=False)
            exposure.to_csv(folder / "concurrent_exposure.csv")
            runner.dump(folder / "quality_report.json",
                        {"sessions": market.sessions, "eligible_sessions": len(market.windows)})
            runner.dump(folder / "run_manifest.json", {
                "run_id": path.name, "sha256": {file.name: file_hash(file) for file in sorted(folder.iterdir())},
            })

        run_mes_orb.publish_run(path, config, metrics, signals, trades, equity, extra=extra,
                                extra_files=("paired_sessions.csv", "concurrent_exposure.csv",
                                             "quality_report.json", "run_manifest.json"))
    fvab_diagnostics.verified_sessions({"id": path.name, "artifact_dir": path})
    experiment_id = next((r["id"] for r in catalog.experiments() if r["name"] == name), None)
    if experiment_id is None:
        experiment_id = catalog.create(name, f"{spec['source_name']} · {clock}", "Futuros CME",
                                       "Comparar el mismo modelo y las mismas salidas en dos horarios.",
                                       related_id=control["experiment_id"], tags=("MES", "salidas comunes"), instrument="MES")
    runner.in_catalog(catalog, path, experiment_id, control["dataset_dir"], phase, context["git_dirty"], fresh)
    if not fresh:
        equity = pd.read_csv(path / "equity.csv")
        metrics = runner.load_json(path / "metrics.json")
    return {"case_id": case["id"], "source": spec["source_name"], "phase": phase, "slippage_ticks": ticks,
            "hours": clock, "run_id": path.name, **spec,
            **{key: metrics[key] for key in ("trades", "net_profit_usd", "max_drawdown_usd", "profit_factor")}}, equity


def combine_periods(rows, equity):
    offset = 0.
    parts = []
    for row, curve in zip(rows, equity, strict=True):
        parts.append(curve.equity_usd + offset)
        offset += row["net_profit_usd"]
    stitched = pd.concat(parts, ignore_index=True)
    drawdown = float((stitched.cummax() - stitched).max())
    return offset, drawdown


def leader_table(summary):
    subset = summary.loc[summary.slippage_ticks.eq(2)]
    for (scope, clock), rows in subset.groupby(["scope", "hours"]):
        columns = ["case_id", "source", "threshold", "positions", "contracts", "entry_filter",
                   "net_profit_usd", "max_drawdown_usd", "trades"]
        print(f"{scope} · {clock} · 2 ticks · mejores por P&L", flush=True)
        print(rows.nlargest(5, "net_profit_usd")[columns].to_string(index=False), flush=True)
        print(f"{scope} · {clock} · 2 ticks · menor drawdown entre positivos", flush=True)
        print(rows.loc[rows.net_profit_usd.gt(0)].nsmallest(3, "max_drawdown_usd")[columns].to_string(index=False),
              flush=True)


def main():
    catalog = Catalog()
    cases, excluded = build_cohort(catalog.runs(include_archived=False))
    if not cases:
        raise ValueError("El catálogo activo no tiene configuraciones comparables")
    context = runner.code_context()
    for source in (__file__, sizing.__file__, sizing.audit.__file__, sizing.concurrent.__file__, execution.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    output = runner.ROOT.resolve()
    config = {"cases": {case["id"]: {"parameters": case["spec"], "names": sorted(case["names"]),
                                     "controls": sorted(r["id"] for r in case["controls"].values())} for case in cases},
              "excluded": excluded, "context": context, "schedules": SCENARIOS}
    print(f"{len(cases)} configuraciones · {sum(len(case['controls']) for case in cases) * len(SCENARIOS)} backtests",
          flush=True)
    print(f"Estrategias positivas sin el par requerido: {excluded}", flush=True)
    details, summaries = [], []
    markets = {}
    reference_datasets = {}
    for clock in SCENARIOS:
        for case in cases:
            controls = case["controls"]
            phases = ("local",) if ("local", 2) in controls else runner.EVALUATION
            for ticks in TICKS:
                group, curves = [], []
                for phase in phases:
                    source, control = case["sources"][phase, ticks], controls[phase, ticks]
                    archived_market = case["sources"][phase, 2]
                    market = cached_market(archived_market, markets)
                    if (source["config"]["dataset"] != control["config"]["dataset"]
                            or source["config"]["dataset"] != archived_market["config"]["dataset"]):
                        raise ValueError("El dataset del control y de las señales congeladas difiere")
                    shared = (control["config"]["dataset"], control["config"]["start_ny"],
                              control["config"]["end_ny_exclusive"])
                    if reference_datasets.setdefault(phase, shared) != shared:
                        raise ValueError("Las configuraciones de una misma cohorte deben usar las mismas sesiones y datos")
                    scores = trade_inputs(case, source, market, clock)
                    start, end = (pd.Timestamp(control["config"][key]).date()
                                  for key in ("start_ny", "end_ny_exclusive"))
                    row, curve = publish(output, catalog, case, source, control, market, scores, clock, start, end, context)
                    group.append(row)
                    curves.append(curve)
                details.extend(group)
                net, dd = combine_periods(group, curves)
                summaries.append({"case_id": case["id"], "hours": clock, "slippage_ticks": ticks,
                                  "scope": "Marzo 2025" if phases == ("local",) else "2023–2025",
                                  **case["spec"], "source": case["spec"]["source_name"], "net_profit_usd": net,
                                  "max_drawdown_usd": dd, "trades": sum(r["trades"] for r in group),
                                  "positive_each_period": all(r["net_profit_usd"] > 0 for r in group),
                                  "run_ids": ",".join(r["run_id"] for r in group)})
            print(f"{clock} · {case['id']} · {case['spec']['source_name']} · {len(details)} backtests verificados",
                  flush=True)
    summary = pd.DataFrame(summaries)
    destination = output / "common_exits" / runner.digest(config)

    def write(folder):
        runner.dump(folder / "config.json", config)
        pd.DataFrame(details).to_csv(folder / "periods.csv", index=False)
        summary.to_csv(folder / "ranking.csv", index=False)

    runner.publish_bundle(destination, "mes-common-exits", ("config.json", "periods.csv", "ranking.csv"), write)
    leader_table(summary)
    print(f"Informe verificado: {destination}", flush=True)


if __name__ == "__main__":
    main()
