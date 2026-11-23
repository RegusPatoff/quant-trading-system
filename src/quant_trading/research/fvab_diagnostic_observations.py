"""Additional observations read from archived runs and their minute bars."""

import json
from pathlib import Path
import tempfile

import pandas as pd

from quant_trading.data.databento_mes import load_mes_bars
from quant_trading.research.dashboard_data import NY, read_table
from quant_trading.research.mes_fvab_002 import MINUTE


def minute_touches(trade, bars):
    """Return the first observable touch minute of each favorable frozen level."""
    active = bars.loc[(bars.index >= trade.entry_utc) & (bars.index < trade.exit_utc)]
    if len(active) and active.index[-1] == trade.exit_utc - MINUTE:
        last = active.iloc[-1]
        intraminute_stop = (
            trade.reason == "stop" and trade.direction * (last.open - trade.stop) > 0
            and trade.direction * ((last.low if trade.direction == 1 else last.high) - trade.stop) <= 0
        )
    else:
        intraminute_stop = False
    terminal = active.iloc[-1] if intraminute_stop else None
    if intraminute_stop:
        active = active.iloc[:-1]
    best = active.high if trade.direction == 1 else active.low
    touches = []
    for level in json.loads(trade.candidate_levels_json):
        crossed = best.index[trade.direction * (best - level["price"]) >= 0]
        if len(crossed):
            start, available = crossed[0], crossed[0] + MINUTE
        elif (terminal is not None and terminal.name > trade.entry_utc
              and trade.direction * (terminal.open - level["price"]) >= 0):
            start = available = terminal.name
        elif (trade.reason in {"session_close", "critical_gap", "SUPPORT_BOUNCE_EXIT", "RESISTANCE_REJECTION_EXIT"}
              and trade.exit_utc in bars.index
              and trade.direction * (bars.at[trade.exit_utc, "open"] - level["price"]) >= 0):
            start = available = trade.exit_utc
        else:
            continue
        touches.append(level | {"minute_start_utc": start.isoformat(), "observed_by_utc": available.isoformat()})
    return touches


def publish_details(run, folder):
    output = folder / "observations"
    if output.exists():
        return
    events = pd.read_csv(run["artifact_dir"] / "setup_events.csv")
    events = events.loc[events.event.isin(["setup_cancelled", "ambiguous_breakout"])].copy()
    events["year"] = events.session.str[:4].astype(int)
    events["direction"] = events.direction.map({1: "LONG", -1: "SHORT"}).fillna("Ambas")
    events["reference_source"] = events.reference_source.fillna("Combinado")
    events["reason"] = events.reason.fillna(events.event)
    event_counts = events.groupby(["year", "direction", "reference_source", "reason"]).size().rename("count")
    trades = read_table(run, "trades.csv", ("entry_utc", "exit_utc", "signal_utc"))
    signals = read_table(run, "signals.csv", ("signal_utc",))
    accepted = signals.loc[signals.status.eq("filled"), ["signal_utc", "direction", "structural_room_r"]]
    trades = trades.merge(accepted, on=["signal_utc", "direction"], how="left", validate="one_to_one")
    rows = []
    for _, group in trades.groupby(pd.Grouper(key="entry_utc", freq="MS")):
        if group.empty:
            continue
        bars = load_mes_bars(group.entry_utc.min(), group.exit_utc.max() + MINUTE,
                             directory=run["dataset_dir"]).set_index("bar_start_utc")
        for trade in group.itertuples(index=False):
            same_contract = bars.loc[bars.publisher_id.eq(trade.publisher_id)
                                     & bars.instrument_id.eq(trade.instrument_id)]
            touches = minute_touches(trade, same_contract)
            first = min((pd.Timestamp(t["observed_by_utc"]) for t in touches), default=pd.NaT)
            rows.append(dict(
                session=trade.entry_utc.tz_convert(NY).date().isoformat(), entry_utc=trade.entry_utc,
                direction=trade.direction, structural_room_r=trade.structural_room_r, net_usd=trade.net_usd,
                first_touch_observed_by_utc=first, level_touches_in_1m_json=json.dumps(touches),
                minutes_to_touch_observed=(first - trade.entry_utc) / MINUTE,
                minutes_observed_touch_to_exit=(trade.exit_utc - first) / MINUTE,
            ))
    columns = ("session", "entry_utc", "direction", "structural_room_r", "net_usd",
               "first_touch_observed_by_utc", "level_touches_in_1m_json", "minutes_to_touch_observed",
               "minutes_observed_touch_to_exit")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp) / "observations"
        staging.mkdir()
        event_counts.to_csv(staging / "setup_cancellations.csv")
        pd.DataFrame(rows, columns=columns).to_csv(staging / "minute_touches.csv", index=False)
        staging.rename(output)
