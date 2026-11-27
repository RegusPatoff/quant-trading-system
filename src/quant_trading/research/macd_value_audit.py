"""Paired audit of five-minute MACD signals with original minute-bar execution."""

from datetime import UTC, datetime
import hashlib
import json

import numpy as np
import pandas as pd

from quant_trading.research import fvab_diagnostics, mes_macd_mtf as macd, mes_orb
from quant_trading.research.catalog import file_hash
from quant_trading.research.dashboard_data import read_table
from quant_trading.research.fvab_comparison import uncertainty


VALUE_CLASS = "value_signal_class"
TIMES = ("signal_utc", "entry_utc", "exit_utc")
OPERATIONS = [*TIMES, "direction", "entry", "exit", "reason", "net_usd", "slippage_usd", "ambiguous_intrabar"]


def classify_signals(signals):
    long = signals.direction.eq(1)
    touches = (long & signals.signal_high.ge(signals.profile_vah)
               | ~long & signals.signal_low.le(signals.profile_val))
    breakout = (long & signals.signal_close.gt(signals.profile_vah)
                | ~long & signals.signal_close.lt(signals.profile_val))
    return signals.assign(**{VALUE_CLASS: np.select([touches & breakout, touches], ["BREAKOUT", "TEST"], default="")})


def classify_trades(trades, signals):
    labels = signals[["signal_utc", "direction", VALUE_CLASS]].assign(signal_utc=pd.to_datetime(signals.signal_utc, utc=True))
    result = trades.assign(signal_utc=pd.to_datetime(trades.signal_utc, utc=True)).merge(
        labels, on=["signal_utc", "direction"], how="left", validate="one_to_one",
    )
    if not result[VALUE_CLASS].isin(("TEST", "BREAKOUT")).all():
        raise ValueError("VALUE fill without an exclusive TEST or BREAKOUT classification")
    return result


def session_dates(trades):
    return pd.to_datetime(trades.entry_utc, utc=True).dt.tz_convert(mes_orb.NY).dt.strftime("%Y-%m-%d")


def cohort_metrics(trades, sessions):
    rows, daily = [], pd.DataFrame({"date": [row["date"] for row in sessions if row["issue"] is None]})
    for label in ("TEST", "BREAKOUT"):
        cohort = trades.loc[trades[VALUE_CLASS].eq(label)].sort_values("exit_utc")
        daily[label] = daily.date.map(pd.Series(cohort.net_usd.to_numpy(), index=session_dates(cohort))).fillna(0.)
        for side, group in (("ALL", cohort), ("LONG", cohort.loc[cohort.direction.eq(1)]),
                            ("SHORT", cohort.loc[cohort.direction.eq(-1)])):
            net = group.net_usd
            realized = pd.concat([pd.Series([0.]), net.cumsum()], ignore_index=True)
            losses = -net.loc[net.lt(0)].sum()
            rows.append({VALUE_CLASS: label, "direction": side, "trades": len(group), "net_profit_usd": float(net.sum()),
                         "profit_factor": float(net.loc[net.gt(0)].sum() / losses) if losses else None,
                         "expectancy_usd": float(net.mean()) if len(group) else None,
                         "realized_drawdown_usd": float((realized.cummax() - realized).max()),
                         **{f"mean_{key}": float(group[key].mean()) if len(group) else None
                            for key in ("mfe_points", "mae_points", "mfe_r", "mae_r")}})
    daily["delta_pnl_usd"] = daily.BREAKOUT - daily.TEST
    return rows, uncertainty(daily)


def operation_pairs(control, variant):
    def dated(trades):
        frame = trades[OPERATIONS].assign(date=session_dates(trades))
        return frame.assign(**{field: pd.to_datetime(frame[field], utc=True) for field in TIMES})

    paired = dated(control).merge(dated(variant), on="date", how="outer", suffixes=("_control", "_variant"),
                                  validate="one_to_one").sort_values("date")
    has_control, has_variant = paired.entry_utc_control.notna(), paired.entry_utc_variant.notna()
    common = has_control & has_variant
    paired = paired.assign(
        selection=np.select([~has_control, ~has_variant,
                             paired.signal_utc_control.eq(paired.signal_utc_variant)
                             & paired.direction_control.eq(paired.direction_variant)],
                            ["variant_only", "control_only", "same_signal"], default="different_signal"),
        entry_price_changed=common & paired.entry_control.ne(paired.entry_variant),
        entry_time_changed=common & paired.entry_utc_control.ne(paired.entry_utc_variant),
        exit_time_changed=common & paired.exit_utc_control.ne(paired.exit_utc_variant),
        exit_price_changed=common & paired.exit_control.ne(paired.exit_variant),
        exit_reason_changed=common & paired.reason_control.ne(paired.reason_variant),
        delta_pnl_usd=paired.net_usd_variant.fillna(0.) - paired.net_usd_control.fillna(0.),
    )
    summary = {key: int(paired.selection.eq(key).sum()) for key in
               ("variant_only", "control_only", "same_signal", "different_signal")}
    for field in ("entry_price_changed", "entry_time_changed", "exit_time_changed", "exit_price_changed", "exit_reason_changed"):
        summary[field] = int(paired[field].sum())
    summary["pnl_changed"] = int(paired.delta_pnl_usd.ne(0.).sum())
    return paired, summary


def experiment_ids(catalog):
    names = {row["name"]: row["id"] for row in catalog.experiments()}
    for audit, control in ((macd.BASE_AUDIT, macd.BASE), (macd.VALUE_AUDIT, macd.VALUE)):
        if audit not in names:
            names[audit] = catalog.create(audit, "Auditoría MACD 5 min con ejecución de 1 min", "Futuros CME",
                                          "Medir la sensibilidad de la estrategia a la resolución de ejecución.",
                                          instrument="MES", state="EXPLORATORY", tags=("MACD", "execution-audit"),
                                          related_id=names[control])
    return {name: names[name] for name in (macd.BASE_AUDIT, macd.VALUE_AUDIT)}


def run_audit(prepared, start, end, dataset, output, catalog, config, quality, rules, controls, costs,
              assumptions_by_tick, *, dirty, summarize, publish):
    experiments = experiment_ids(catalog)
    sessions = prepared.sessions
    eligible = len(prepared.windows)
    zero_runs = {}
    for tick in sorted(costs):
        hybrid_base = None
        for name, original in ((macd.BASE_AUDIT, macd.BASE), (macd.VALUE_AUDIT, macd.VALUE)):
            control = controls[original][tick]
            audit_rules = control["config"]["rules"] | rules
            scenario = config | {"experiment": name, "rules": audit_rules, "assumptions": assumptions_by_tick[tick],
                                 "archived_execution_run_id": control["id"]}
            if hybrid_base:
                scenario["control_run_id"] = hybrid_base["id"]
            if tick:
                scenario["zero_slippage_run_id"] = zero_runs[name][0]["id"]
            run_id = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
            path = output / name / run_id
            archived = read_table(control, "trades.csv", TIMES)
            fresh = not path.exists()
            if fresh:
                try:
                    is_value = original == macd.VALUE
                    signals, trades, equity = macd.replay(prepared, start, costs[tick], colored=False, value_area=is_value,
                                                         audit_value_profile_minutes=5 if is_value else None)
                    trades["commission_usd"] = 2 * scenario["assumptions"]["commission_per_side"]
                    trades["exchange_fee_usd"] = 2 * scenario["assumptions"]["exchange_fee_per_side"]
                    if is_value:
                        signals = classify_signals(signals)
                        trades = classify_trades(trades, signals)
                    metrics = summarize(trades, equity, signals, start, end, eligible)
                    if abs(equity.equity_usd.iloc[-1] - costs[tick].initial_equity - metrics["net_profit_usd"]) >= 1e-6:
                        raise ValueError("Audit P&L does not reconcile with the final equity")
                    execution, metrics["execution_comparison"] = fvab_diagnostics.compare(
                        control, trades, sessions, equity, "execution_1m_vs_5m",
                    )
                    operations, metrics["execution_changes"] = operation_pairs(archived, trades)
                    tables = {"execution_sessions.csv": execution, "execution_trades.csv": operations}
                    paired = None
                    if hybrid_base:
                        paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
                            hybrid_base, trades, sessions, equity, macd.VALUE_FILTER,
                        )
                        base_trades = read_table(hybrid_base, "trades.csv", TIMES)
                        filter_pairs, metrics["filter_selection_changes"] = operation_pairs(base_trades, trades)
                        metrics["filter_selection_delta_usd"] = filter_pairs.groupby("selection").delta_pnl_usd.sum().to_dict()
                        tables["filter_trades.csv"] = filter_pairs
                        old_signals = classify_signals(read_table(control, "signals.csv", ("signal_utc",)))
                        archived_classified = classify_trades(archived, old_signals)
                        metrics["value_cohorts"], metrics["cohort_uncertainty"] = cohort_metrics(trades, sessions)
                        metrics["archived_value_cohorts"], _ = cohort_metrics(archived_classified, sessions)
                        metrics["value_signal_classes"] = {label: int(signals[VALUE_CLASS].eq(label).sum())
                                                           for label in ("TEST", "BREAKOUT")}
                        base_resolution = pd.read_csv(hybrid_base["artifact_dir"] / "execution_sessions.csv")
                        interaction = execution[["date", "delta_pnl_usd"]].merge(
                            base_resolution[["date", "delta_pnl_usd"]], on="date", validate="one_to_one", suffixes=("_value", "_base"),
                        )
                        interaction["delta_pnl_usd"] = interaction.delta_pnl_usd_value - interaction.delta_pnl_usd_base
                        metrics["filter_resolution_interaction"] = {"net_delta_usd": float(interaction.delta_pnl_usd.sum()),
                                                                     "uncertainty": uncertainty(interaction)}
                        tables["filter_resolution_sessions.csv"] = interaction
                    if tick:
                        zero_run, zero_trades = zero_runs[name]
                        slippage, metrics["slippage_changes"] = operation_pairs(zero_trades, trades)
                        slip_daily, metrics["slippage_comparison"] = fvab_diagnostics.compare(
                            zero_run, trades, sessions, equity, "slippage_vs_zero",
                        )
                        tables.update({"slippage_trades.csv": slippage, "slippage_sessions.csv": slip_daily})
                        archived_zero = controls[original][0]
                        archived_slip, metrics["archived_slippage_changes"] = operation_pairs(
                            read_table(archived_zero, "trades.csv", TIMES), archived,
                        )
                        tables["archived_slippage_trades.csv"] = archived_slip
                    publish(path, scenario, metrics, signals, trades, equity, prepared.indicator, quality, paired,
                            audit_tables=tables)
                except (OSError, ValueError, KeyError, AssertionError) as error:
                    catalog.record_failure(experiments[name], scenario, str(error), dataset=dataset,
                                           period_class="exploración", git_dirty=dirty)
                    raise
            run = {"id": run_id, "artifact_dir": path, "fingerprints": {"trades.csv": file_hash(path / "trades.csv")}}
            if not fresh:
                fvab_diagnostics.verified_sessions(run)
            catalog.import_run(experiments[name], path, dataset=dataset, period_class="exploración",
                               executed_at=datetime.now(UTC).isoformat() if fresh else None, git_dirty=dirty)
            if original == macd.BASE:
                hybrid_base = run
            if tick == 0:
                zero_runs[name] = run, trades if fresh else read_table(run, "trades.csv", TIMES)
            yield path
