"""Audit frozen February predictions and compare causal execution filters."""

import argparse
from bisect import bisect_right
from dataclasses import dataclass, replace
from datetime import date
from itertools import product

import pandas as pd

from quant_trading.research import (
    fvab_diagnostics, mes_local_extrema as labels, mes_macd_mtf as macd, mes_ml_classifier as ml,
    mes_ml_multiclass as multi, mes_orb, run_mes_local_extrema_backtest as backtest,
    run_mes_ml_classifier as artifacts,
)
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import read_macd_indicator, read_table

THRESHOLDS = (.55, .65, .75)
RISK_LIMITS = (10., 12., 16.5)
DIRECTIONS = {"ambas": 0, "LONG": 1, "SHORT": -1}
HOURS = {"completa": ("10:00", "15:30"), "manana": ("10:00", "11:55"), "tarde": ("12:00", "15:30")}
FILES = ("config.json", "summary.json", "signals.csv", "oracle_trades.csv", "ranking.csv", "pareto.csv")
KIND = "local_extrema_operating_audit"
TRADE_CHECK = ["signal_utc", "entry_utc", "exit_utc", "direction", "entry", "exit", "stop", "target", "reason", "net_usd"]


@dataclass(frozen=True)
class Configuration:
    threshold: float
    risk_limit_points: float
    direction: str
    hours: str

    @property
    def key(self):
        return f"{self.threshold:.2f}/{self.risk_limit_points:g}/{self.direction}/{self.hours}"


BASE = Configuration(.55, 12., "ambas", "completa")


def archived_inputs(run):
    config = run["config"]
    if (run["name"] != labels.STRATEGY or run["status"] != "completed"
            or (config["start_ny"], config["end_ny_exclusive"]) != labels.PARTITIONS["Validación"]
            or config["rules"]["risk_points"] != [2, 12] or config["rules"]["confidence_threshold"] != BASE.threshold
            or config["assumptions"]["slippage_ticks"] != 2):
        raise ValueError("El control debe ser el backtest de validación congelado, con 12 puntos y 2 ticks")
    scoped, prices = archived_market(run)
    return scoped, prices, mes_orb.Assumptions(**config["assumptions"])


def archived_market(run):
    config = run["config"]
    if config["rules"]["execution_minutes"] != 5:
        raise ValueError("La reconstrucción requiere ejecuciones de cinco minutos")
    quality = fvab_diagnostics.verified_sessions(run)
    chart = read_macd_indicator(run)
    prices = chart.loc[chart.session.between(config["start_ny"], config["end_ny_exclusive"], inclusive="left")]
    prices = prices.set_index("available_utc")
    windows = {}
    for row in quality["sessions"]:
        if row["issue"] is not None:
            continue
        day = row["date"]
        bars = prices.loc[prices.session.eq(day)]
        identity = bars[["publisher_id", "instrument_id", "contract_symbol"]].drop_duplicates()
        if len(identity) != 1 or not (bars.index - bars.bar_open_utc).eq(5 * mes_orb.MINUTE).all():
            raise ValueError(f"Velas archivadas incompatibles con la sesión {day}")
        opening = pd.Timestamp(f"{day} 09:30", tz=mes_orb.NY).tz_convert("UTC")
        windows[day] = opening, bars.set_index("bar_open_utc")[macd.PRICE_COLUMNS], identity.iloc[0].to_dict()
    scoped = macd.Prepared(quality["sessions"], windows, prices, 5 * mes_orb.MINUTE)
    return scoped, prices


def candidates(prices, configuration):
    first, last = HOURS[configuration.hours]
    clock = prices.index.tz_convert(mes_orb.NY).strftime("%H:%M")
    selected = prices.loc[(clock >= first) & (clock <= last)]
    selected = multi.apply_confidence(selected, configuration.threshold)
    side = DIRECTIONS[configuration.direction]
    if side:
        selected = selected.loc[selected.predicted_class.eq(side)]
    columns = ["session", "bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS, *ml.DECISION_FIELDS, "confidence_rejected"]
    return selected[columns]


def simulate(prepared, predictions, assumptions, risk_limit):
    start = date.fromisoformat(next(iter(prepared.windows)))
    signals, trades, equity = ml.replay(
        prepared, predictions, start, assumptions, max_entries=None, full_session=True, trailing_stop=True,
        max_entry_risk_points=risk_limit,
    )
    backtest.validate_execution(trades)
    return signals, trades, equity


def independent_outcomes(prepared, predictions, baseline_signals, prices, assumptions):
    rows = []
    directional = predictions.loc[predictions.pred_long.ne(predictions.pred_short)]
    historical = baseline_signals.set_index("signal_utc")
    for day, frame in directional.groupby("session", sort=False):
        if day not in prepared.windows:
            continue
        scoped = replace(prepared, windows={day: prepared.windows[day]})
        for stamp in frame.index:
            signals, trades, _ = simulate(scoped, frame.loc[[stamp]], assumptions, BASE.risk_limit_points)
            signal = signals.set_index("signal_utc").loc[stamp]
            row = {
                "session": day, "signal_utc": stamp, "direction": signal.direction,
                "score": float(prices.at[stamp, "confidence"]), "target": prices.at[stamp, "target"],
                "original_status": historical.at[stamp, "status"], "isolated_status": signal.status,
                "atr": float(signal.atr), "stop_distance": signal.stop_distance,
            }
            if len(trades):
                row.update(trades.iloc[0][["entry_utc", "exit_utc", "reason", "net_usd"]].to_dict())
            rows.append(row)
    return pd.DataFrame(rows)


def oracle_selection(outcomes):
    """Find the maximum hindsight P&L among compatible isolated trades."""
    ordered = outcomes.loc[outcomes.isolated_status.eq("filled")].sort_values(["exit_utc", "entry_utc", "signal_utc"])
    exits = ordered.exit_utc.tolist()
    best = [(0., ())]
    for index, trade in enumerate(ordered.itertuples()):
        predecessor = bisect_right(exits, trade.entry_utc, hi=index)
        past_net, past_stamps = best[predecessor]
        chosen = (past_net + trade.net_usd, (*past_stamps, trade.signal_utc))
        best.append(chosen if chosen[0] > best[-1][0] else best[-1])
    return best[-1]


def economics(trades, equity):
    pnl = trades.net_usd
    losses = pnl.loc[pnl.lt(0)]
    return {
        "trades": len(trades), "net_usd": float(pnl.sum()), "drawdown_usd": float(equity.drawdown_usd.max()),
        "profit_factor": float(pnl.loc[pnl.gt(0)].sum() / -losses.sum()) if len(losses) else None,
        "win_rate": float(pnl.gt(0).mean()) if len(trades) else None,
    }


def pareto_front(ranking):
    """Keep policies with trades that are undominated on net P&L and drawdown."""
    busy = ranking.loc[ranking.full_trades.gt(0)]
    return busy.loc[[
        not ((busy.full_net_usd.ge(row.full_net_usd) & busy.full_drawdown_usd.le(row.full_drawdown_usd))
             & (busy.full_net_usd.gt(row.full_net_usd) | busy.full_drawdown_usd.lt(row.full_drawdown_usd))).any()
        for row in busy.itertuples()
    ]].sort_values(["full_net_usd", "full_drawdown_usd"], ascending=[False, True])


def metric_record(row):
    return {key: value if pd.notna(value) else None for key, value in row.to_dict().items()}


def evaluate_grid(prepared, prices, assumptions):
    days = list(prepared.windows)
    cut = (len(days) + 1) // 2
    design, check = days[:cut], days[cut:]
    slices = {"full": prepared, "design": replace(prepared, windows={d: prepared.windows[d] for d in design}),
              "check": replace(prepared, windows={d: prepared.windows[d] for d in check})}
    rows = []
    for configuration in (Configuration(*values) for values in product(THRESHOLDS, RISK_LIMITS, DIRECTIONS, HOURS)):
        predictions = candidates(prices, configuration)
        row = {"key": configuration.key, **vars(configuration)}
        for name, scope in slices.items():
            _, trades, equity = simulate(scope, predictions, assumptions, configuration.risk_limit_points)
            row.update({f"{name}_{key}": value for key, value in economics(trades, equity).items()})
        rows.append(row)
    ranking = pd.DataFrame(rows)
    ranking["design_score_usd"] = ranking.design_net_usd - ranking.design_drawdown_usd
    return ranking, design, check


def publish(catalog, run):
    prepared, prices, assumptions = archived_inputs(run)
    baseline = candidates(prices, BASE)
    signals, trades, equity = simulate(prepared, baseline, assumptions, BASE.risk_limit_points)
    archived = read_table(run, "trades.csv", ("signal_utc", "entry_utc", "exit_utc"))
    pd.testing.assert_frame_equal(trades[TRADE_CHECK], archived[TRADE_CHECK], check_exact=False,
                                  check_dtype=False, rtol=1e-12, atol=1e-12)
    archived_signals = read_table(run, "signals.csv", ("signal_utc",))
    pd.testing.assert_frame_equal(signals[["signal_utc", "direction", "status"]],
                                  archived_signals[["signal_utc", "direction", "status"]], check_dtype=False)
    print(f"Control conciliado: {len(trades)} operaciones, {trades.net_usd.sum():+.2f} USD.", flush=True)
    folder = catalog.path.parent / "mes_local_extrema_001" / f"op-audit-{run['id'][:12]}-v1"
    config = {
        "control_id": run["id"], "run_manifest_sha256": file_hash(run["artifact_dir"] / "run_manifest.json"),
        "audit_code_sha256": file_hash(__file__),
        "thresholds": THRESHOLDS, "risk_limits": RISK_LIMITS, "directions": DIRECTIONS, "windows_ny": HOURS,
        "design_selection": "max net minus drawdown; ties use higher net, lower drawdown and configuration key",
        "context": artifacts.code_context(),
    }

    def write(path):
        outcomes = independent_outcomes(prepared, baseline, signals, prices, assumptions)
        oracle_net, stamps = oracle_selection(outcomes)
        _, oracle, curve = simulate(prepared, baseline.loc[list(stamps)].sort_index(), assumptions, BASE.risk_limit_points)
        if len(stamps) != len(oracle) or oracle_net != oracle.net_usd.sum():
            raise ValueError("La cota retrospectiva no se reproduce con una posición a la vez")
        outcomes["oracle_selected"] = outcomes.signal_utc.isin(stamps)
        ranked, design, check = evaluate_grid(prepared, prices, assumptions)
        front = pareto_front(ranked)
        design_choice = ranked.loc[ranked.design_trades.gt(0)].sort_values(
            ["design_score_usd", "design_net_usd", "design_drawdown_usd", "key"], ascending=[False, False, True, True],
        ).iloc[0]
        isolated = outcomes.loc[outcomes.isolated_status.eq("filled")]
        valid_target = outcomes.target.notna()
        profitable = front.loc[front.full_net_usd.gt(0)].sort_values("full_drawdown_usd")
        summary = {
            "baseline": economics(trades, equity), "grid_size": len(ranked), "sessions": list(prepared.windows),
            "signal_audit": {
                "directional_signals": len(outcomes), "original_status": outcomes.original_status.value_counts().to_dict(),
                "isolated_status": outcomes.isolated_status.value_counts().to_dict(),
                "isolated_pnl_usd": float(isolated.net_usd.sum()),
                "isolated_winner_sum_usd": float(isolated.loc[isolated.net_usd.gt(0), "net_usd"].sum()),
                "isolated_winners": int(isolated.net_usd.gt(0).sum()),
                "oracle": economics(oracle, curve),
                "target_evaluable": int(valid_target.sum()),
                "target_matches": int(outcomes.loc[valid_target, "direction"].eq(outcomes.loc[valid_target, "target"]).sum()),
                "by_original_status": {
                    key: {"isolated_fills": len(group), "positive": int(group.net_usd.gt(0).sum()),
                          "net_usd": float(group.net_usd.sum())}
                    for key, group in isolated.groupby("original_status")
                },
            },
            "design_sessions": design, "check_sessions": check,
            "design_choice": metric_record(design_choice),
            "baseline_grid": metric_record(ranked.loc[ranked.key.eq(BASE.key)].iloc[0]),
            "highest_full_pnl": metric_record(front.iloc[0]),
            "lowest_dd_with_profit": metric_record(profitable.iloc[0]) if len(profitable) else None,
        }
        artifacts.dump(path / "config.json", config)
        artifacts.dump(path / "summary.json", summary)
        outcomes.to_csv(path / "signals.csv", index=False)
        oracle.to_csv(path / "oracle_trades.csv", index=False)
        ranked.to_csv(path / "ranking.csv", index=False)
        front.to_csv(path / "pareto.csv", index=False)

    artifacts.publish_bundle(folder, KIND, FILES, write)
    if artifacts.digest(artifacts.load_json(folder / "config.json")) != artifacts.digest(config):
        raise ValueError("Ya existe una auditoría archivada con otra configuración")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, help="ID o prefijo de la validación de 12 puntos y 2 ticks")
    args = parser.parse_args()
    catalog = Catalog()
    matches = [run for run in catalog.runs() if run["id"].startswith(args.control)]
    if len(matches) != 1:
        parser.error("El identificador debe seleccionar un único control")
    folder = publish(catalog, matches[0])
    print(f"Auditoría: {folder}")
    print(artifacts.load_json(folder / "summary.json"))


if __name__ == "__main__":
    main()
