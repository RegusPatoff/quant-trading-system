"""Audit the frozen 2024–2025 FVAB C replays against their archived runs."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from quant_trading.data.databento_mes import load_mes_bars
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import NY, read_table
from quant_trading.research.fvab_diagnostics import compare, verified_sessions


ROOT = Path("artifacts/fvab_c_robustness")
PREFIXES = {
    "C": ("9510e8a0", "c001d1ca", "7aeae737"),
    "FVAB-001": ("8654e6a1", "ea517d91", "327e7348"),
    "FVAB-002": ("f6370b95", "55da05a6", "21f5ec11"),
    "F1": ("b1b413fc", "206b4bc8", "d1f00142"),
}
START, END = (pd.Timestamp(day, tz=NY) for day in ("2024-01-01", "2026-01-01"))
TRADE_KEY = ["entry_utc", "direction", "publisher_id", "instrument_id"]
MINUTE = pd.Timedelta(minutes=1)


def stats(frame):
    net = frame.net_usd
    win, loss = net[net > 0], net[net < 0]
    return dict(
        trades=len(net), net_usd=net.sum(), gross_usd=frame.gross_usd.sum(),
        win_rate=len(win) / len(net) if len(net) else None,
        profit_factor=win.sum() / -loss.sum() if len(loss) else None,
        expectancy_usd=net.mean() if len(net) else None,
        expectancy_r=frame.net_r.mean() if len(net) else None,
    )


def verify_replay(run, replay):
    config = run["config"].copy()
    identifier = config.pop("run_id")
    derived = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if not (derived == identifier == run["id"] == replay.name):
        raise ValueError("Replay ID does not match the archived configuration")
    old = json.loads((run["artifact_dir"] / "run_manifest.json").read_bytes())
    new = json.loads((replay / "run_manifest.json").read_bytes())
    if old != new or any(file_hash(replay / name) != digest for name, digest in new["sha256"].items()):
        raise ValueError(f"Replay artifacts differ from archive: {identifier}")
    return len(new["sha256"])


def reconcile_fills(run, trades, bars, ticks):
    config = run["config"]
    assumptions, rules = config["assumptions"], config["rules"]
    per_side = ticks * rules["tick_points"]
    rows = []
    for trade in trades.itertuples():
        contract = trade.publisher_id, trade.instrument_id
        entry_open = bars.at[(trade.entry_utc, *contract), "open"]
        exit_kind = trade.reason
        exit_reference = None
        if trade.reason == "stop":
            last = trade.exit_utc - MINUTE, *contract
            if last[0] >= trade.entry_utc and last in bars.index:
                opening = bars.at[last, "open"]
                adverse = bars.at[last, "low" if trade.direction == 1 else "high"]
                if trade.direction * (opening - trade.stop) > 0 >= trade.direction * (adverse - trade.stop):
                    exit_reference, exit_kind = trade.stop, "intraminute_stop"
            if exit_reference is None:
                exit_reference = bars.at[(trade.exit_utc, *contract), "open"]
                if trade.direction * (exit_reference - trade.stop) > 0:
                    raise ValueError(f"Stop opening is on the wrong side: {trade.exit_utc}")
                exit_kind = "open_stop"
        elif trade.reason in {"RESISTANCE_REJECTION_EXIT", "SUPPORT_BOUNCE_EXIT", "session_close", "critical_gap"}:
            exit_reference = bars.at[(trade.exit_utc, *contract), "open"]
        else:
            raise ValueError(f"Unexpected exit for C: {trade.reason}")
        units = rules["usd_per_point"] * trade.contracts
        commission = 2 * assumptions["commission_per_side"] * trade.contracts
        exchange_fee = 2 * assumptions["exchange_fee_per_side"] * trade.contracts
        entry_slip = (trade.entry - entry_open) * trade.direction * units
        exit_slip = (exit_reference - trade.exit) * trade.direction * units
        before_slip = trade.direction * (exit_reference - entry_open) * units
        gross = before_slip - 2 * per_side * units
        np.testing.assert_allclose(
            [entry_slip, exit_slip, trade.slippage_usd, trade.gross_usd, trade.commission_usd,
             trade.exchange_fee_usd, trade.fees_usd, trade.net_usd],
            [per_side * units, per_side * units, 2 * per_side * units, gross, commission,
             exchange_fee, commission + exchange_fee, gross - commission - exchange_fee],
            atol=1e-8, rtol=0, err_msg=f"{ticks} ticks at {trade.entry_utc}",
        )
        rows.append(dict(
            ticks=ticks, entry_utc=trade.entry_utc, exit_utc=trade.exit_utc, direction=trade.direction,
            publisher_id=trade.publisher_id, instrument_id=trade.instrument_id, exit_kind=exit_kind,
            raw_entry=entry_open, raw_exit=exit_reference, filled_entry=trade.entry, filled_exit=trade.exit,
            before_slip_usd=before_slip, entry_slip_usd=entry_slip, exit_slip_usd=exit_slip,
            gross_usd=gross, commissions_usd=commission, exchange_fee_usd=exchange_fee, net_usd=trade.net_usd,
        ))
    return pd.DataFrame(rows)


def selection_changes(fills, candidates):
    zero = fills[0].set_index(TRADE_KEY).before_slip_usd
    rows = []
    for ticks in (1, 2):
        other = fills[ticks].set_index(TRADE_KEY).before_slip_usd
        same = zero.index.intersection(other.index)
        left, right = zero.index.difference(other.index), other.index.difference(zero.index)
        rows.append(dict(
            ticks=ticks, same_entries=len(same), only_zero=len(left), only_scenario=len(right),
            delta_common_raw_pnl_usd=other.loc[same].sum() - zero.loc[same].sum(),
            delta_changed_entries_raw_pnl_usd=other.loc[right].sum() - zero.loc[left].sum(),
            delta_slippage_usd=-candidates[ticks]["metrics"]["modeled_slippage_usd"],
            delta_fees_usd=candidates[0]["metrics"]["commissions_usd"] - candidates[ticks]["metrics"]["commissions_usd"],
            delta_net_usd=candidates[ticks]["metrics"]["net_profit_usd"] - candidates[0]["metrics"]["net_profit_usd"],
        ))
    return pd.DataFrame(rows)


def analyze(catalog, root):
    runs = catalog.runs()
    selected = {
        arm: [next(run for run in runs if run["id"].startswith(prefix) and run["status"] == "completed")
              for prefix in prefixes]
        for arm, prefixes in PREFIXES.items()
    }
    base = selected["C"][0]
    config = base["config"]
    const = {"run_id", "assumptions", "control_run_id"}
    fixed = {key: value for key, value in config.items() if key not in const}
    for ticks, run in enumerate(selected["C"]):
        expected_costs = config["assumptions"] | {"slippage_ticks": ticks}
        if ({key: value for key, value in run["config"].items() if key not in const} != fixed
                or run["config"]["assumptions"] != expected_costs
                or run["config"]["control_run_id"] != selected["F1"][ticks]["id"]):
            raise ValueError("C scenarios differ in a non-cost configuration field")
    dataset = base["dataset_dir"]
    if file_hash(dataset / "quality.json") != config["dataset"]["snapshot_report_sha256"]:
        raise ValueError("Snapshot fingerprint differs from the archived run")
    bars = load_mes_bars(START, END, directory=dataset).set_index(["bar_start_utc", "publisher_id", "instrument_id"])
    if not bars.index.is_unique:
        raise ValueError("Duplicate minute within a contract")

    rows, calendar, sides, distribution, concentration, top, daily = ([] for _ in range(7))
    fill_audits, replays, pairs = {}, {}, {}
    for ticks, run in enumerate(selected["C"]):
        replays[run["id"]] = verify_replay(run, root / "replay" / "C" / run["id"])
        coverage = verified_sessions(run)["sessions"]
        eligible = pd.DatetimeIndex([entry["date"] for entry in coverage if entry["issue"] is None])
        trades = read_table(run, "trades.csv", ("entry_utc", "exit_utc"))
        equity = read_table(run, "equity.csv", ("timestamp_utc",))
        fill_audits[ticks] = reconcile_fills(run, trades, bars, ticks)
        equity_net = equity.equity_usd.iloc[-1] - run["config"]["assumptions"]["initial_equity"]
        drawdown = (equity.equity_usd.cummax() - equity.equity_usd).max()
        actual = stats(trades)
        metrics = run["metrics"]
        np.testing.assert_allclose(
            [equity_net, actual["net_usd"], actual["gross_usd"], actual["profit_factor"],
             actual["win_rate"], actual["expectancy_usd"], drawdown],
            [metrics["net_profit_usd"], metrics["net_profit_usd"], metrics["gross_profit_usd"],
             metrics["profit_factor"], metrics["win_rate"], metrics["expectancy_usd"], metrics["max_drawdown_usd"]],
            atol=1e-8, rtol=0,
        )

        for arm, scenarios in selected.items():
            reference = scenarios[ticks]
            if any(reference["config"][key] != run["config"][key] for key in
                   ("dataset", "assumptions", "start_ny", "end_ny_exclusive")):
                raise ValueError(f"Unmatched configuration: {arm} {ticks}")
            if arm != "C":
                dates, pair = compare(reference, trades, coverage, equity, "C")
                daily.append(dates.assign(ticks=ticks, control=arm))
                pairs[f"{arm}/{ticks}"] = pair
            metrics = reference["metrics"]
            rows.append(dict(
                arm=arm, ticks=ticks, run_id=reference["id"], eligible_sessions=len(eligible),
                net_per_session_usd=metrics["net_profit_usd"] / len(eligible),
                **{key: metrics[key] for key in (
                    "trades", "gross_profit_usd", "net_profit_usd", "profit_factor", "max_drawdown_usd",
                    "win_rate", "expectancy_usd", "expectancy_r", "commission_only_usd", "exchange_fees_usd",
                    "modeled_slippage_usd", "exposure_minutes",
                )},
            ))

        trade_dates = trades.entry_utc.dt.tz_convert(NY).dt.tz_localize(None)
        for label, freq in (("year", "Y"), ("quarter", "Q"), ("month", "M")):
            dates = eligible.to_period(freq).value_counts().sort_index()
            groups = trades.groupby(trade_dates.dt.to_period(freq))
            for period, sessions in dates.items():
                group = groups.get_group(period) if period in groups.groups else trades.iloc[:0]
                calendar.append(dict(ticks=ticks, granularity=label, period=str(period), eligible_sessions=sessions,
                                     net_per_session_usd=group.net_usd.sum() / sessions, **stats(group)))
        for side, group in trades.groupby("direction"):
            sides.append(dict(ticks=ticks, direction={1: "LONG", -1: "SHORT"}[side], **stats(group)))

        wins = trades[trades.net_usd.gt(0)].sort_values(["net_usd", "entry_utc"], ascending=[False, True])
        losses = trades[trades.net_usd.lt(0)]
        top.append(wins.head(10)[["entry_utc", "exit_utc", "direction", "net_usd", "reason"]].assign(
            ticks=ticks, rank=range(1, min(10, len(wins)) + 1),
        ))
        for n in (5, 10):
            amount = wins.head(n).net_usd.sum()
            remaining = trades.drop(wins.head(n).index)
            concentration.append(dict(
                ticks=ticks, top_n=n, top_net_usd=amount, share_of_winning_usd=amount / wins.net_usd.sum(),
                **stats(remaining),
            ))
        for label, group in (("all", trades), ("winners", wins), ("losers", losses)):
            duration = (group.exit_utc - group.entry_utc) / MINUTE
            for metric, series in (("net_usd", group.net_usd), ("duration_minutes", duration)):
                distribution.append(dict(
                    ticks=ticks, group=label, metric=metric, n=len(series), mean=series.mean(),
                    min=series.min(), p10=series.quantile(.10), p25=series.quantile(.25), median=series.median(),
                    p75=series.quantile(.75), p90=series.quantile(.90), max=series.max(),
                ))
    changes = selection_changes(fill_audits, selected["C"])
    np.testing.assert_allclose(changes[["delta_common_raw_pnl_usd", "delta_changed_entries_raw_pnl_usd",
                                       "delta_slippage_usd", "delta_fees_usd"]].sum(axis=1), changes.delta_net_usd)
    tables = dict(
        scenarios=pd.DataFrame(rows), calendar=pd.DataFrame(calendar), directions=pd.DataFrame(sides),
        distribution=pd.DataFrame(distribution), concentration=pd.DataFrame(concentration),
        top_winners=pd.concat(top), fill_reconciliation=pd.concat(fill_audits.values()),
        selection_changes=changes, paired_sessions=pd.concat(daily),
    )
    metadata = dict(reproduced_artifact_counts=replays, paired_comparisons=pairs, positive_run_config=config)
    return tables, metadata, base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--catalog", type=Path)
    args = parser.parse_args()
    catalog = Catalog(args.catalog)
    tables, metadata, base = analyze(catalog, args.root)
    output = args.root / "analysis"
    with tempfile.TemporaryDirectory(dir=args.root) as temp:
        stage = Path(temp) / "analysis"
        stage.mkdir()
        for name, frame in tables.items():
            frame.to_csv(stage / f"{name}.csv", index=False)
        (stage / "audit.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        if output.exists():
            if any(file_hash(path) != file_hash(output / path.name) for path in stage.iterdir()):
                raise ValueError("Published audit differs from the current calculation")
        else:
            stage.rename(output)

    note = (
        "Auditoría de robustez 2024–2025. Repetición exacta de los runs C a 0, 1 y 2 ticks. "
        "Neto +685,00 / +197,25 / −821,50 USD. "
        "Conciliación por fill, comparaciones emparejadas, calendario y concentración disponibles en "
        f"{output.as_posix()}. Informe en docs/fvab_c_robustness.md."
    )
    if all(record["body"] != note for record in catalog.journal(base["experiment_id"])):
        catalog.append_note(base["experiment_id"], note)
    print(output)


if __name__ == "__main__":
    main()
