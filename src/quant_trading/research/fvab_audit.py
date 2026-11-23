"""Post-trade diagnostics for immutable FVAB runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import pandas as pd

from quant_trading.data.databento_mes import load_mes_bars
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import NY, read_table
from quant_trading.research.mes_orb import MINUTE, MULTIPLIER, five_minute_bars

FIVE = 5 * MINUTE
DEFAULT_ROOT = "artifacts/fvab_audit"


def _minutes(delta):
    return delta.total_seconds() / 60


def measure_trade(trade, signal, bars):
    entry_at, exit_at = trade.entry_utc, trade.exit_utc
    side, entry = int(trade.direction), float(trade.entry)
    boundary = signal.val if side == 1 else signal.vah
    risk = float(trade.initial_risk_points)
    duration = _minutes(exit_at - entry_at)
    if not bars.index.is_unique or risk <= 0 or duration < 0:
        raise ValueError("Invalid minute bars or trade inputs")
    windows = five_minute_bars(bars)
    atr_window = windows.reindex(pd.date_range(end=entry_at, periods=15, freq="5min"))
    prior_close = atr_window.close.shift()
    true_range = pd.concat([atr_window.high - atr_window.low, (atr_window.high - prior_close).abs(),
                            (atr_window.low - prior_close).abs()], axis=1).max(axis=1)
    atr = float(true_range.iloc[1:].mean()) if atr_window.close.notna().all() else None
    if atr == 0:
        atr = None
    favorable_poc = side * (signal.poc - entry)
    had_outside_close = bool(((windows.loc[signal.breakout_utc:entry_at - FIVE, "close"] - boundary) * side < 0).any())

    # The exit model stamps intraminute touches at the bar's end. Reconstruct
    # the trigger bar from OHLC and the effective exit, as the engine does.
    trigger = float(trade.stop if trade.reason == "stop" else trade.target)
    if trade.reason == "stop":
        offset = trade.slippage_usd / (2 * MULTIPLIER * trade.contracts)
        past = bars.loc[entry_at:exit_at - MINUTE]
        hits = past.low.le(trigger) if side == 1 else past.high.ge(trigger)
        if hits.any():
            touch = hits.index[hits][0]
            opening = float(past.at[touch, "open"])
            if side * (opening - trigger) <= 0 or touch + MINUTE != exit_at:
                raise ValueError("Archived stop does not match the first intrabar touch")
            terminal = touch
        else:
            terminal = exit_at
        reference = trigger if terminal < exit_at else float(bars.at[terminal, "open"])
        if abs(reference - side * offset - trade.exit) > 1e-8:
            raise ValueError("Archived stop fill cannot be reconciled")
    elif trade.reason == "target_touch":
        terminal, reference = exit_at - MINUTE, trigger
    elif trade.reason in {"session_close", "critical_gap"}:
        terminal = exit_at
        reference = float(bars.at[terminal, "open"])
    else:
        raise ValueError(f"Unknown exit reason: {trade.reason}")

    complete = bars.loc[entry_at:terminal - MINUTE]
    missing = len(pd.date_range(entry_at, terminal, freq="min", inclusive="left").difference(complete.index)) if terminal > entry_at else 0
    if missing and trade.reason != "critical_gap":
        raise ValueError("Missing minute while position was open")
    # Compare market prices with the simulated entry. The entry minute OPEN
    # precedes the modeled fill. Only subsequent opens are observable marks.
    movement = [(entry_at, 0.0)]
    for stamp, row in complete.iterrows():
        movement.extend((stamp + MINUTE, side * (price - entry)) for price in (row.high, row.low))
    if terminal > entry_at:
        movement.append((terminal, side * (float(bars.at[terminal, "open"]) - entry)))
    movement.append((exit_at, side * (reference - entry)))
    movement.sort(key=lambda event: event[0])
    mfe_at, mfe = max(movement, key=lambda event: event[1])
    mae_at, adverse = min(movement, key=lambda event: event[1])
    half_at = next((stamp for stamp, excursion in movement if excursion >= 0.5 * risk), None)
    # The 5m close must be strictly before exit, even for an intrabar exit
    # stamped at that same five-minute boundary.
    after = windows.loc[(windows.index > entry_at) & (windows.index < exit_at), "close"]
    invalid = after[(after - boundary) * side < 0]
    return {
        "vah": signal.vah, "val": signal.val, "poc": signal.poc, "reference_date": signal.reference_date,
        "atr14_5m_points": atr,
        "entry_to_vah_points": abs(entry - signal.vah), "entry_to_val_points": abs(entry - signal.val),
        "entry_to_vah_atr": abs(entry - signal.vah) / atr if atr else None,
        "entry_to_val_atr": abs(entry - signal.val) / atr if atr else None,
        "active_edge_distance_points": abs(entry - boundary),
        "active_edge_distance_atr": abs(entry - boundary) / atr if atr else None,
        "entry_inside_active_edge": side * (entry - boundary) >= 0,
        "entry_to_poc_points": abs(favorable_poc), "favorable_poc_points": favorable_poc,
        "poc_reward_risk": favorable_poc / risk,
        "mfe_points": mfe, "mae_points": -adverse,
        "mfe_usd": mfe * MULTIPLIER * trade.contracts, "mae_usd": -adverse * MULTIPLIER * trade.contracts,
        "mfe_r": mfe / risk, "mae_r": -adverse / risk,
        "minutes_to_mfe": _minutes(mfe_at - entry_at), "minutes_to_mae": _minutes(mae_at - entry_at),
        "invalidated_5m": bool(len(invalid)),
        "minutes_to_invalidation": _minutes(invalid.index[0] - entry_at) if len(invalid) else None,
        "reached_half_r": half_at is not None,
        "minutes_without_half_r": _minutes(half_at - entry_at) if half_at is not None else duration,
        "outside_close_before_confirmation": had_outside_close, "duration_minutes": duration,
        "missing_while_open": missing,
        "exit_minute_extremes_excluded": bool(terminal < exit_at),
    }


def audit_run(run, directory=None):
    path = Path(directory or run["dataset_dir"])
    expected = run["config"]["dataset"]["snapshot_report_sha256"]
    if file_hash(path / "quality.json") != expected:
        raise ValueError("Snapshot fingerprint differs from the archived run")
    trades = read_table(run, "trades.csv", ("signal_utc", "breakout_utc", "entry_utc", "exit_utc"))
    signals = read_table(run, "signals.csv", ("signal_utc", "breakout_utc"))
    if trades.empty:
        return trades
    rows = []
    trades["session"] = trades.entry_utc.dt.tz_convert(NY).dt.date
    for _, group in trades.groupby(pd.Grouper(key="entry_utc", freq="MS")):
        if group.empty:
            continue
        bars = load_mes_bars(group.entry_utc.min() - 80 * MINUTE, group.exit_utc.max() + MINUTE,
                             directory=path).set_index("bar_start_utc")
        for trade in group.itertuples(index=False):
            matches = signals.loc[signals.signal_utc.eq(trade.signal_utc) & signals.direction.eq(trade.direction)
                                  & signals.instrument_id.eq(trade.instrument_id)
                                  & signals.publisher_id.eq(trade.publisher_id) & signals.status.eq("filled")]
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous signal: {trade.signal_utc}")
            window = bars.loc[trade.entry_utc - 80 * MINUTE:trade.exit_utc]
            window = window.loc[window.publisher_id.eq(trade.publisher_id) & window.instrument_id.eq(trade.instrument_id)]
            rows.append(trade._asdict() | measure_trade(trade, matches.iloc[0], window))
    return pd.DataFrame(rows).assign(run_id=run["id"], period=run["period_class"],
                                     ticks=run["config"]["assumptions"]["slippage_ticks"])


def aggregate(frame):
    work = frame.assign(
        dirección=frame.direction.map({1: "LONG", -1: "SHORT"}),
        año=frame.entry_utc.dt.tz_convert(NY).dt.year,
        distancia=pd.cut(frame.active_edge_distance_points, [-1, 1, 2, 4, float("inf")]),
        distancia_atr=pd.cut(frame.active_edge_distance_atr, [-1, .5, 1, 2, float("inf")]),
        poc=pd.cut(frame.poc_reward_risk, [-float("inf"), 0, .5, 1, float("inf")]),
        mfe=pd.cut(frame.mfe_r, [-1, .5, 1, 1.5, float("inf")], right=False),
        mae=pd.cut(frame.mae_r, [-1, .5, 1, 1.5, float("inf")], right=False),
        duración=pd.cut(frame.duration_minutes, [-1, 15, 30, 60, float("inf")]),
        invalidación=frame.invalidated_5m,
        cierre_previo_fuera=frame.outside_close_before_confirmation,
        alcanzó_medio_r=frame.reached_half_r,
    )
    result = []
    for feature in ("dirección", "año", "distancia", "distancia_atr", "poc", "mfe", "mae", "duración",
                    "invalidación", "cierre_previo_fuera", "alcanzó_medio_r"):
        keys = work[feature].astype("string").fillna("Sin dato")
        for label, group in work.groupby(keys, sort=False):
            result.append(dict(feature=feature, group=label, trades=len(group),
                               net_usd=group.net_usd.sum(), mean_usd=group.net_usd.mean(),
                               win_rate=group.net_usd.gt(0).mean()))
    return pd.DataFrame(result)


def publish(run, root, directory=None):
    provenance = {"run_id": run["id"], "source": run["fingerprints"],
                  "audit_code_sha256": file_hash(__file__),
                  "snapshot_sha256": run["config"]["dataset"]["snapshot_report_sha256"]}
    audit_id = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    parent = Path(root) / run["id"]
    target = parent / audit_id
    if target.exists():
        return target
    operations = audit_run(run, directory)
    if operations.empty:
        return None
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        bundle = Path(temporary) / "result"
        bundle.mkdir()
        operations.to_csv(bundle / "operations.csv", index=False)
        aggregate(operations).to_csv(bundle / "aggregates.csv", index=False)
        (bundle / "audit.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        bundle.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog")
    parser.add_argument("--dataset")
    parser.add_argument("--output", default=os.environ.get("FVAB_AUDIT_DIR", DEFAULT_ROOT))
    args = parser.parse_args()
    runs = [run for run in Catalog(args.catalog).runs() if run["status"] == "completed"
            and run["config"].get("experiment") == "MES-FVAB-001"]
    frozen = {json.dumps(run["config"]["code_sha256"], sort_keys=True) for run in runs
              if run["period_class"] in {"entrenamiento", "validación"}}
    for run in runs:
        if json.dumps(run["config"]["code_sha256"], sort_keys=True) in frozen:
            print(run["period_class"], run["config"]["assumptions"]["slippage_ticks"],
                  publish(run, args.output, args.dataset), flush=True)


if __name__ == "__main__":
    main()
