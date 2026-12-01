"""Replay frozen ML VOLUME or ALL signals with bounded concurrency and fixed contract sizes."""

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from quant_trading.research import (
    audit_mes_local_extrema_operations as audit, fvab_diagnostics, mes_ml_classifier as ml, mes_ml_multiclass as multi,
    mes_orb,
    run_mes_local_extrema_concurrent as concurrent, run_mes_macd_mtf as archive,
    run_mes_ml_classifier as runner, run_mes_ml_feature_study as study, run_mes_pareto as pareto,
)
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import read_table

SOURCE = pareto.Candidate("ML", "VOLUME", "both", min_score=.65, trailing=False)
SOURCE_NAME = f"{pareto.NAME}-ML-{SOURCE.id}"
NAME = "MES-ML-VOLUME-065"
ALL_NAME = "MES-ML-ALL-055"
ARMS = ((2, 1), (1, 2), (2, 2))
TIMESTAMPS = ("entry_utc", "exit_utc", "signal_utc")
SCALED_FIELDS = ["gross_usd", "fees_usd", "net_usd", "slippage_usd", "initial_risk_usd"]
IDENTITY_FIELDS = [field for field in audit.TRADE_CHECK if field != "net_usd"]


def frozen_signals(control):
    frame = read_table(control, "signals.csv", ("signal_utc", "indicator_open_utc"))
    signals = frame.set_index("signal_utc").sort_index()
    signals = signals.rename(columns={"indicator_open_utc": "bar_open_utc", "signal_close": "close"})
    fields = ["bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS, *ml.DECISION_FIELDS]
    if not signals.index.is_unique:
        raise ValueError("Las señales archivadas deben tener timestamps únicos")
    signals = signals.loc[signals.pred_long.ne(signals.pred_short)]
    session = signals.index.tz_convert(mes_orb.NY).strftime("%Y-%m-%d")
    return signals[fields].assign(session=session)


def match_controls(catalog, reference):
    config = reference["config"]
    rules = config["rules"]
    if reference["status"] != "completed" or config["assumptions"] != {
        "contracts": 1, "exchange_fee_per_side": 0., "commission_per_side": .75, "initial_equity": 100_000,
        "slippage_ticks": config["assumptions"]["slippage_ticks"],
    }:
        raise ValueError("Se requieren los costes y el tamaño de los controles originales")
    if reference["name"] == multi.ALL_FEATURE_STUDY:
        _, columns = multi.COMPARISON_FEATURES[multi.ALL_FEATURE_STUDY]
        if (rules["feature_columns"] != columns or rules["confidence_threshold"] != .55
                or rules["trailing_stop"] != ml.TRAILING_STOP_RULES
                or any(rules.get(key) != value for key, value in pareto.RISK.items() if key != "fill_policy")
                or rules["max_entries_per_session"] is not None or rules["opposite_ml_exit"]):
            raise ValueError("Se requiere ALL original, con umbral 0,55 y trailing stop")
    elif (reference["name"] != SOURCE_NAME or config["candidate"] != asdict(SOURCE) or rules != pareto.RISK | {
        "max_entries_per_session": None, "signal_definition": "balanced LightGBM, frozen 2R labels",
        "trailing_stop": None,
    }):
        raise ValueError("Se requiere ALL o el ML VOLUME original con umbral 0,65 y stop fijo")
    rows = catalog.runs(reference["experiment_id"])
    matches = {}
    for phase in runner.EVALUATION:
        start, end = runner.PARTITIONS[phase]
        for ticks in study.TICKS:
            candidates = [
                row for row in rows if row["status"] == "completed"
                and row["config"]["period"] == f"ml_{phase}"
                and (row["config"]["start_ny"], row["config"]["end_ny_exclusive"]) == (start, end)
                and row["config"]["rules"] == config["rules"]
                and row["config"].get("candidate") == config.get("candidate")
                and row["config"]["dataset"]["snapshot_report_sha256"] == config["dataset"]["snapshot_report_sha256"]
                and row["config"].get("model_id") == config.get("model_id")
                and row["config"].get("provenance", {}).get("refitted_model")
                == config.get("provenance", {}).get("refitted_model")
                and row["config"]["assumptions"] == config["assumptions"] | {"slippage_ticks": ticks}
            ]
            if len(candidates) != 1:
                raise ValueError(f"Se requiere exactamente un control original para {phase} y {ticks} ticks")
            matches[phase, ticks] = candidates[0]
    return matches


def same_values(actual, expected):
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, check_exact=False, rtol=0, atol=1e-8)


def validate_size(actual, original, quantity):
    _, trades, equity = actual
    _, base_trades, base_equity = original
    identity = IDENTITY_FIELDS + [field for field in ml.TRAILING_TRADE_FIELDS if field in trades]
    same_values(trades[identity], base_trades[identity])
    same_values(trades[SCALED_FIELDS], base_trades[SCALED_FIELDS] * quantity)
    same_values(equity[["drawdown_usd", "realized_net_usd"]],
                base_equity[["drawdown_usd", "realized_net_usd"]] * quantity)
    if not trades.contracts.eq(quantity).all():
        raise ValueError("El tamaño registrado no coincide con el escenario")


def simulate(prepared, signals, assumptions, start, position_limit, *, trailing_stop=False):
    return concurrent.replay_concurrent(prepared, signals, start, assumptions, position_limit=position_limit,
                                        same_direction=True, trailing_stop=trailing_stop, preserve_risk=True)


def publish(catalog, output, control, prepared, result, position_limit, quantity, context, *,
            threshold=None, comparison_control=None, classification=None, execution_variant=None):
    original = control["config"]
    all_reference = control["name"] == multi.ALL_FEATURE_STUDY
    comparator = comparison_control if comparison_control is not None else control
    source_trades = read_table(comparator, "trades.csv", TIMESTAMPS)
    family = "ALL" if all_reference else "VOLUME"
    name_root = (f"MES-ML-{family}-{round(threshold * 100):03d}" if threshold is not None
                 else ALL_NAME if all_reference else NAME)
    name = f"{name_root}-{position_limit}POS-{quantity}MES"
    if execution_variant:
        name, execution_rules = execution_variant
    config = {key: original[key] for key in ("mode", "period", "dataset", "start_ny", "end_ny_exclusive")}
    source_fields = ("model_id", "prediction_id", "training_manifest_sha256",
                     "prediction_manifest_sha256", "classification_periods") if all_reference else ("candidate",)
    config.update({key: original[key] for key in source_fields})
    config.update(experiment=name, context=context, control_run_id=comparator["id"],
                  assumptions=original["assumptions"] | {"contracts": quantity},
                  rules=original["rules"] | {"max_concurrent_positions": position_limit,
                                              "maximum_gross_contracts": position_limit * quantity,
                                              "simultaneous_direction": "same side",
                                              "position_model": "independent stops and targets per entry"},
                  provenance={"signals_sha256": control["fingerprints"]["signals.csv"],
                              "reference_manifest_sha256": file_hash(control["artifact_dir"] / "run_manifest.json"),
                              "original_model": original["model_id"] if all_reference else
                              original["provenance"]["refitted_model"]})
    if threshold is not None:
        config["rules"].update(confidence_threshold=threshold, threshold_comparison=True)
        config["provenance"]["signal_source_run_id"] = control["id"]
        if not all_reference:
            config["candidate"] = config["candidate"] | {"min_score": threshold}
    if execution_variant:
        config["rules"].update(execution_rules)
        config["rules"]["execution_rule_comparison"] = True
        config["provenance"]["signal_source_run_id"] = control["id"]
    prefix = "MA" if all_reference else "MV"
    run_path = output / "runs" / f"{prefix}-{position_limit}P-{quantity}C" / runner.digest(config)
    fresh = not run_path.exists()
    if fresh:
        signals, trades, equity = result
        exposure = concurrent.exposure_events(trades)
        start, end = (pd.Timestamp(config[key]).date() for key in ("start_ny", "end_ny_exclusive"))
        sessions = len(prepared.windows)
        metrics = runner.finance(trades, equity, signals, start, end, sessions)
        if execution_variant:
            metrics["exit_reasons"]["no_progress"] = int(trades.reason.eq("no_progress").sum())
            metrics["exit_reasons"]["trailing_stop"] = int(trades.reason.eq("trailing_stop").sum())
        if all_reference:
            source_metrics = control["metrics"]
            confidence = source_metrics["confidence_selection"] if threshold is None else {
                "threshold": threshold, "selection": "fixed threshold experiment", "retuned": False,
            }
            metrics.update(classification=source_metrics["classification"] if classification is None else classification,
                           confidence_selection=confidence,
                           control_metrics={key: comparator["metrics"][key] for key in
                                            ("net_profit_usd", "profit_factor", "max_drawdown_usd", "trades",
                                             "win_rate", "expectancy_usd")},
                           directional_signals=len(signals), entry_decisions=signals.status.value_counts().to_dict())
            moves = trades.trailing_stop_moves
            metrics["exit_reasons"]["trailing_stop"] = int(trades.reason.eq("trailing_stop").sum())
            metrics["trailing_stop"] = {"trades_with_adjustments": int(moves.gt(0).sum()),
                                        "trades_with_multiple_adjustments": int(moves.gt(1).sum()),
                                        "total_adjustments": int(moves.sum())}
        metrics["concurrent"] = concurrent.concurrent_statistics(comparator, signals, trades, exposure)
        peak = metrics["concurrent"]["max_contracts"]
        if peak > quantity * position_limit or (
            exposure.long_contracts.gt(0) & exposure.short_contracts.gt(0)
        ).any():
            raise ValueError("Se excedió la exposición autorizada del escenario")
        metrics["concurrent"].update(max_positions=peak // quantity,
                                     new_vs_control=int((~trades.signal_utc.isin(source_trades.signal_utc)).sum()),
                                     displaced_control=int((~source_trades.signal_utc.isin(trades.signal_utc)).sum()))
        paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
            comparator, trades, prepared.sessions, equity, name, allow_multiple_trades=True,
            allow_multiple_control_trades=True)
        quality = {"sessions": prepared.sessions, "eligible_sessions": sessions}
        archive.publish(run_path, config, metrics, signals, trades, equity, prepared.indicator, quality, paired,
                        audit_tables={"concurrent_exposure.csv": exposure.reset_index()})
    fvab_diagnostics.verified_sessions({"id": run_path.name, "artifact_dir": run_path})
    existing = next((row["id"] for row in catalog.experiments() if row["name"] == name), None)
    if existing is None:
        existing = catalog.create(name, f"ML {family} · concurrencia y tamaño", "Futuros CME",
                                  f"Evaluar {quantity} MES por entrada con hasta {position_limit} posiciones simultáneas.",
                                  tags=("MES", "ML", family), related_id=comparator["experiment_id"], instrument="MES")
    phase = config["period"].removeprefix("ml_")
    runner.in_catalog(catalog, run_path, existing, control["dataset_dir"], phase, context["git_dirty"], fresh)
    metrics = runner.load_json(run_path / "metrics.json")
    return study.financial_row(phase, f"{position_limit}POS-{quantity}MES", run_path, metrics) | {
        "control_id": comparator["id"], "control_pnl_usd": comparator["metrics"]["net_profit_usd"],
        "control_drawdown_usd": comparator["metrics"]["max_drawdown_usd"],
        **{key: metrics["concurrent"][key] for key in (
            "max_positions", "max_contracts", "max_open_initial_risk_usd", "new_vs_control", "displaced_control")},
    }


def validate_reproduction(result, control, *, trailing_stop):
    archived = read_table(control, "trades.csv", TIMESTAMPS)
    fields = [*IDENTITY_FIELDS, *SCALED_FIELDS, *(ml.TRAILING_TRADE_FIELDS if trailing_stop else ())]
    same_values(result[1][fields], archived[fields])
    equity = read_table(control, "equity.csv", ("timestamp_utc",)).set_index("timestamp_utc")
    observed = result[2].set_index("timestamp_utc").loc[equity.index, equity.columns]
    same_values(observed, equity)


def compare_archived_volume(catalog, all_controls, volume_reference, rows):
    if volume_reference["name"] != SOURCE_NAME:
        raise ValueError("La referencia de comparación debe ser VOLUME 0,65 original")
    volume_controls = match_controls(catalog, volume_reference)
    pairs, comparisons = {}, []
    for (phase, ticks), control in all_controls.items():
        original = volume_controls[phase, ticks]
        if (control["config"]["dataset"] != original["config"]["dataset"]
                or control["config"]["assumptions"] != original["config"]["assumptions"]):
            raise ValueError("ALL y VOLUME deben compartir exactamente los datos y costes")
        pairs[phase, ticks] = fvab_diagnostics.verified_sessions(control)["sessions"]
        if fvab_diagnostics.verified_sessions(original)["sessions"] != pairs[phase, ticks]:
            raise ValueError("ALL y VOLUME no comparten la misma cobertura")
        comparisons.append(comparison_row(phase, ticks, "1POS-1MES", control["id"], control["metrics"], original))
    archives = catalog.runs()
    for row in rows:
        phase, ticks, arm = (row[key] for key in ("phase", "slippage_ticks_per_side", "group"))
        matches = [run for run in archives if run["name"] == f"{NAME}-{arm}" and run["status"] == "completed"
                   and run["config"]["control_run_id"] == volume_controls[phase, ticks]["id"]]
        if len(matches) != 1 or fvab_diagnostics.verified_sessions(matches[0])["sessions"] != pairs[phase, ticks]:
            raise ValueError(f"Falta un VOLUME archivado y comparable para {phase}, {ticks} ticks, {arm}")
        comparisons.append(comparison_row(phase, ticks, arm, row["run_id"], row, matches[0]))
    return comparisons


def comparison_row(phase, ticks, arm, all_id, all_metrics, volume):
    volume_metrics = volume["metrics"]
    metrics = ("net_profit_usd", "max_drawdown_usd", "trades", "profit_factor")
    return {"phase": phase, "slippage_ticks_per_side": ticks, "group": arm, "all_id": all_id, "volume_id": volume["id"],
            **{f"{family}_{key}": source[key] for family, source in
               (("all", all_metrics), ("volume", volume_metrics)) for key in metrics}}


def run(catalog, reference, output, context, *, volume_reference=None):
    controls = match_controls(catalog, reference)
    all_reference = reference["name"] == multi.ALL_FEATURE_STUDY
    if volume_reference and not all_reference:
        raise ValueError("La comparación con VOLUME requiere ALL como referencia principal")
    rows = []
    for phase in runner.EVALUATION:
        two_ticks = controls[phase, 2]
        prepared, _ = audit.archived_market(two_ticks)
        signals = frozen_signals(two_ticks)
        for ticks in study.TICKS:
            control = controls[phase, ticks]
            if fvab_diagnostics.verified_sessions(control)["sessions"] != prepared.sessions:
                raise ValueError("Los controles difieren en cobertura")
            pd.testing.assert_frame_equal(signals, frozen_signals(control), check_exact=True)
            costs = control["config"]["assumptions"]
            start = pd.Timestamp(control["config"]["start_ny"]).date()
            results = {}
            for positions, quantity in ((1, 1), *ARMS):
                assumptions = mes_orb.Assumptions(costs["commission_per_side"], ticks, quantity, costs["initial_equity"])
                result = simulate(prepared, signals, assumptions, start, positions, trailing_stop=all_reference)
                results[positions, quantity] = result
                if positions == quantity == 1:
                    validate_reproduction(result, control, trailing_stop=all_reference)
                    continue
                if quantity == 2:
                    validate_size(result, results[positions, 1], quantity)
                row = publish(catalog, output, control, prepared, result, positions, quantity, context)
                print(f"{phase} · {ticks} ticks · {row['group']} · {row['trades']} operaciones · "
                      f"P&L {row['net_profit_usd']:+,.2f} · DD {row['max_drawdown_usd']:,.2f} · "
                      f"pico {row['max_contracts']} MES · {row['run_id'][:10]}", flush=True)
                rows.append(row)
    config = {"controls": [row["id"] for row in controls.values()], "arms": ARMS, "context": context}
    comparison = compare_archived_volume(catalog, controls, volume_reference, rows) if volume_reference else []
    if comparison:
        config["comparison_runs"] = [row["volume_id"] for row in comparison]
    directory = output / ("all_sizing" if all_reference else "volume_sizing") / runner.digest(config)

    def write(path):
        runner.dump(path / "config.json", config)
        pd.DataFrame(rows).to_csv(path / "trading.csv", index=False)
        if comparison:
            pd.DataFrame(comparison).to_csv(path / "comparison.csv", index=False)

    files = ("config.json", "trading.csv", "comparison.csv") if comparison else ("config.json", "trading.csv")
    runner.publish_bundle(directory, "mes-all-sizing" if all_reference else "mes-volume-sizing", files, write)
    if comparison:
        table = pd.DataFrame(comparison).query("slippage_ticks_per_side == 2")
        print(table[["phase", "group", "all_net_profit_usd", "all_max_drawdown_usd", "volume_net_profit_usd",
                     "volume_max_drawdown_usd"]].to_string(index=False), flush=True)
    print(f"Informe verificado: {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--compare-volume", metavar="REFERENCE")
    args = parser.parse_args()
    catalog = Catalog()
    rows = catalog.runs()

    def select(prefix):
        matches = [row for row in rows if row["id"].startswith(prefix)]
        if len(matches) != 1:
            parser.error(f"El identificador {prefix} debe seleccionar un único backtest")
        return matches[0]
    context = runner.code_context()
    for module in (audit, concurrent, archive, pareto):
        context["code_sha256"][Path(module.__file__).name] = file_hash(module.__file__)
    context["code_sha256"][Path(__file__).name] = file_hash(__file__)
    volume_reference = select(args.compare_volume) if args.compare_volume else None
    run(catalog, select(args.reference), runner.ROOT.resolve(), context, volume_reference=volume_reference)


if __name__ == "__main__":
    main()
