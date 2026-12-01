"""Replay all frozen directional signals as independent concurrent MES positions."""

import argparse
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from quant_trading.research import (
    audit_mes_local_extrema_operations as audit, fvab_diagnostics, mes_fvab, mes_macd_mtf as macd,
    mes_ml_classifier as ml, mes_orb, run_mes_local_extrema_backtest as backtest,
    run_mes_ml_classifier as artifacts, run_mes_orb,
)
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import read_macd_indicator, read_table

FILTERS = {"long_minimum_room_atr": 1., "short_maximum_relative_volume_6": 1.5}


class UnfilteredRiskPolicy(ml.TrailingStopPolicy):
    def request(self, signal, assumptions):
        status = super().request(signal, assumptions)
        if status == "entry_risk" and signal["stop_distance"] > 0:
            return "authorized"
        return status


def portfolio_equity(marks, timeline, initial):
    """Sum changes in each leg's marked equity and realized P&L by timestamp."""
    index = pd.DatetimeIndex(timeline, name="timestamp_utc").sort_values().unique()
    fields = ["equity_usd", "realized_net_usd"]
    changes = []
    for leg in marks:
        aligned = leg.set_index("timestamp_utc")[fields]
        if not aligned.index.isin(index).all() or not aligned.index.is_unique:
            raise ValueError("Las valoraciones de la posición no coinciden con el reloj de la cartera")
        delta = aligned.diff()
        delta.iloc[0] = aligned.iloc[0] - [initial, 0.]
        changes.append(delta)
    if changes:
        equity = pd.concat(changes).groupby(level=0).sum().reindex(index, fill_value=0.).cumsum()
        equity["equity_usd"] += initial
    else:
        equity = pd.DataFrame({"equity_usd": initial, "realized_net_usd": 0.}, index=index)
    peak = equity.equity_usd.cummax()
    equity["drawdown_usd"] = peak - equity.equity_usd
    equity["drawdown_pct"] = 100 * equity.drawdown_usd / peak
    return equity.reset_index()


def exposure_events(trades):
    active = trades.loc[trades.entry_utc.lt(trades.exit_utc)]
    amounts = pd.DataFrame({
        "gross_contracts": active.contracts,
        "long_contracts": active.contracts.where(active.direction.eq(1), 0),
        "short_contracts": active.contracts.where(active.direction.eq(-1), 0),
        "open_initial_risk_usd": active.initial_risk_usd,
    })
    opened = amounts.set_axis(pd.DatetimeIndex(active.entry_utc, name="timestamp_utc"))
    closed = -amounts.set_axis(pd.DatetimeIndex(active.exit_utc, name="timestamp_utc"))
    return pd.concat([opened, closed]).groupby(level=0, sort=True).sum().cumsum()


def directional_rejections(prices, predictions):
    """Evaluate the two fixed thresholds using only the completed signal bar."""
    known = prices.loc[predictions.index]
    no_long_room = predictions.pred_long.eq(1) & known.prior_high_distance_atr.gt(-FILTERS["long_minimum_room_atr"])
    high_short_volume = predictions.pred_short.eq(1) & known.volume_relative_6.gt(FILTERS["short_maximum_relative_volume_6"])
    return dict.fromkeys(predictions.index[no_long_room], "long_structural_room") | dict.fromkeys(
        predictions.index[high_short_volume], "short_high_volume",
    )


def replay_concurrent(prepared, predictions, start, assumptions, *, rejected_signals=None,
                      position_limit=None, same_direction=False, trailing_stop=True, preserve_risk=False,
                      policy_factory=None, max_entries_per_session=None, require_favorable_open_leg=False):
    if position_limit is not None and (type(position_limit) is not int or position_limit < 1):
        raise ValueError("El máximo concurrente debe ser un entero positivo")
    if max_entries_per_session is not None and (type(max_entries_per_session) is not int
                                                 or max_entries_per_session < 1):
        raise ValueError("El máximo de entradas por sesión debe ser un entero positivo")
    if not predictions.index.is_unique:
        raise ValueError("Las señales concurrentes requieren timestamps únicos")
    initial = assumptions.initial_equity
    timeline = [pd.Timestamp(start, tz=mes_orb.NY).tz_convert("UTC")]
    outcomes, trades, marks = [], [], []
    directional = predictions.loc[predictions.pred_long.ne(predictions.pred_short)].sort_index()
    groups = dict(iter(directional.groupby("session", sort=False)))
    rejected_signals = rejected_signals or {}
    trailing_policy = ml.TrailingStopPolicy if preserve_risk else UnfilteredRiskPolicy
    for day, (opening, bars, identity) in prepared.windows.items():
        open_legs = []
        entries = 0
        duration = prepared.execution_duration
        timeline.extend(bars.index + duration)
        session = groups.get(day)
        if session is None:
            continue
        for stamp in session.index:
            row = session.loc[[stamp]]
            if policy_factory is not None:
                policy = policy_factory(opening, row, duration)
            elif trailing_stop:
                policy = trailing_policy(opening, row, max_entries=None, execution_duration=duration)
            else:
                policy = ml.DecisionPolicy(opening, row, max_entries=None, full_session=True)
            reason = rejected_signals.get(stamp)
            # Intrabar exits are timestamped at the bar close. Opening exits use the open.
            open_legs = [leg for leg in open_legs if leg["exit_utc"] > stamp]
            signal = policy.proposal(stamp, policy.predictions[stamp])
            if not reason and same_direction and any(leg["direction"] != signal["direction"] for leg in open_legs):
                reason = "opposite_position_open"
            if not reason and position_limit is not None and len(open_legs) >= position_limit:
                reason = "concurrent_position_limit"
            if not reason and max_entries_per_session is not None and entries >= max_entries_per_session:
                reason = "session_limit"
            if not reason and require_favorable_open_leg and open_legs:
                first_leg = open_legs[0]
                if first_leg["direction"] * (signal["signal_close"] - first_leg["entry"]) <= 0:
                    reason = "existing_position_not_favorable"
            if reason or stamp not in bars.index or stamp - duration not in bars.index:
                outcomes.append(signal | identity | {"status": reason or "missing_entry_bar"})
                continue
            proposals, fills, equity, _ = mes_fvab.simulate_session(
                bars.loc[stamp - duration:], opening, identity, assumptions, initial, initial, Counter(),
                policy=policy, bar_duration=duration, entry_cutoff=stamp,
                liquidation_time=policy.liquidation_time, stop_after_trade=True,
            )
            outcomes.extend(proposals)
            if fills:
                entries += len(fills)
                open_legs.extend(fills)
                trades.extend(fills)
                marks.append(pd.DataFrame(equity))
    signals = pd.DataFrame(outcomes, columns=[*ml.SIGNAL_FIELDS, "decision"])
    trailing_fields = ml.TRAILING_TRADE_FIELDS if trailing_stop else []
    fills = pd.DataFrame(trades, columns=[*macd.TRADE_FIELDS, *ml.FEATURE_COLUMNS, *ml.DECISION_FIELDS, *trailing_fields])
    fills = fills.sort_values("entry_utc", ignore_index=True)
    curve = portfolio_equity(marks, timeline, initial)
    if (len(outcomes) != len(directional) or not signals.signal_utc.is_unique
            or not fills.entry_utc.eq(fills.signal_utc).all()
            or abs(curve.realized_net_usd.iloc[-1] - fills.net_usd.sum()) > 1e-8
            or abs(curve.equity_usd.iloc[-1] - initial - fills.net_usd.sum()) > 1e-8):
        raise ValueError("Las señales, aperturas o valoraciones concurrentes no concilian")
    return signals, fills, curve


def concurrent_statistics(control, signals, trades, exposure):
    original = read_table(control, "signals.csv", ("signal_utc",)).set_index("signal_utc")
    previous_status = trades.signal_utc.map(original.status).fillna("not_directional_in_control")
    groups = trades.groupby(previous_status).net_usd.agg(["size", "sum"])
    peak = exposure.max().fillna(0.)
    return {
        "signals": len(signals), "filled": len(trades), "rejections": dict(Counter(signals.loc[signals.status.ne("filled"), "status"])),
        "max_contracts": int(peak.gross_contracts), "max_long_contracts": int(peak.long_contracts),
        "max_short_contracts": int(peak.short_contracts), "max_open_initial_risk_usd": float(peak.open_initial_risk_usd),
        "pnl_by_control_status": {key: {"trades": int(row["size"]), "net_usd": float(row["sum"])}
                                  for key, row in groups.iterrows()},
        "baseline": {key: control["metrics"][key]
                     for key in ("trades", "net_profit_usd", "max_drawdown_usd", "win_rate", "profit_factor")},
    }


def publish_artifacts(path, config, metrics, signals, trades, equity, *, chart, exposure, coverage):
    def extra(folder):
        chart.to_csv(folder / "indicator.csv", index=False)
        exposure.to_csv(folder / "concurrent_exposure.csv")
        artifacts.dump(folder / "quality_report.json", coverage)
        artifacts.dump(folder / "run_manifest.json", {
            "run_id": path.name, "sha256": {file.name: file_hash(file) for file in sorted(folder.iterdir())},
        })

    run_mes_orb.publish_run(path, config, metrics, signals, trades, equity, extra=extra,
                            extra_files=(*backtest.EXTRAS, "concurrent_exposure.csv"))


def publish(catalog, control, *, apply_filters=False):
    prepared, prices, assumptions = audit.archived_inputs(control)
    config = control["config"].copy()
    first, last = config["start_ny"], config["end_ny_exclusive"]
    start, end = map(date.fromisoformat, (first, last))
    context = artifacts.code_context()
    for source in (__file__, audit.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    config.update(context=context, period="exploración", control_run_id=control["id"],
                  rules=config["rules"] | {"risk_points": None, "initial_risk_filter": False,
                                           "max_concurrent_positions": None, "concurrent_independent_positions": True})
    config.pop("run_id")
    predictions = audit.candidates(prices, audit.BASE)
    rejected_signals = {}
    if apply_filters:
        matches = [run for run in catalog.runs(control["experiment_id"])
                   if run["config"].get("control_run_id") == control["id"]
                   and run["config"]["rules"] == config["rules"] and run["status"] == "completed"]
        if len(matches) != 1:
            raise ValueError("Se requiere una ejecución concurrente archivada para comparar los filtros")
        unfiltered = matches[0]
        fvab_diagnostics.verified_sessions(unfiltered)
        config["concurrent_control_id"] = unfiltered["id"]
        config["rules"]["directional_entry_filters"] = FILTERS
        rejected_signals = directional_rejections(prices, predictions)
    run_id = artifacts.digest(config)
    path = control["artifact_dir"].parent / run_id
    fresh = not path.exists()
    if fresh:
        signals, trades, equity = replay_concurrent(prepared, predictions, start, assumptions,
                                                   rejected_signals=rejected_signals)
        metrics = artifacts.finance(trades, equity, signals, start, end, len(prepared.windows))
        exposure = exposure_events(trades)
        metrics["concurrent"] = concurrent_statistics(control, signals, trades, exposure)
        if apply_filters:
            prior = read_table(unfiltered, "trades.csv", ("signal_utc", "entry_utc", "exit_utc"))
            mask = prior.signal_utc.isin(rejected_signals)
            retained = prior.loc[~mask, audit.TRADE_CHECK].reset_index(drop=True)
            pd.testing.assert_frame_equal(trades[audit.TRADE_CHECK], retained, check_exact=False,
                                          check_dtype=False, rtol=1e-12, atol=1e-12)
            removed = prior.loc[mask]
            metrics["directional_filter_comparison"] = {
                "control_id": unfiltered["id"], "removed_winners": int(removed.net_usd.gt(0).sum()),
                "removed_losers": int(removed.net_usd.lt(0).sum()),
                "baseline": {key: unfiltered["metrics"][key] for key in (
                    "net_profit_usd", "max_drawdown_usd", "profit_factor", "trades", "winners", "losers",
                )},
                "delta_net_usd": float(metrics["net_profit_usd"] - unfiltered["metrics"]["net_profit_usd"]),
                "removed_net_usd_by_filter": {
                    key: float(group.net_usd.sum())
                    for key, group in removed.groupby(removed.signal_utc.map(rejected_signals))
                },
            }
        coverage = fvab_diagnostics.verified_sessions(control)
        chart = read_macd_indicator(control)

        publish_artifacts(path, config, metrics, signals, trades, equity, chart=chart, exposure=exposure, coverage=coverage)
    fvab_diagnostics.verified_sessions({"id": run_id, "artifact_dir": path})
    catalog.import_run(control["experiment_id"], path, dataset=control["dataset_dir"], period_class="exploración",
                       git_dirty=context["git_dirty"], executed_at=datetime.now(UTC).isoformat() if fresh else None)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, help="ID o prefijo de la validación original con 2 ticks")
    parser.add_argument("--directional-filters", action="store_true", help="Aplica espacio LONG y volumen SHORT")
    args = parser.parse_args()
    catalog = Catalog()
    matches = [run for run in catalog.runs() if run["id"].startswith(args.control)]
    if len(matches) != 1:
        parser.error("El identificador debe seleccionar un único control")
    path = publish(catalog, matches[0], apply_filters=args.directional_filters)
    metrics = artifacts.load_json(path / "metrics.json")
    print(f"Ejecución {path.name[:10]} | {metrics['trades']} operaciones | {metrics['net_profit_usd']:+.2f} USD | "
          f"drawdown {metrics['max_drawdown_usd']:.2f} USD")
    print(metrics["concurrent"])
    if args.directional_filters:
        print(metrics["directional_filter_comparison"])


if __name__ == "__main__":
    main()
