"""Independent FVAB-F1 ablations and read-only diagnostics of archived runs."""

import json
from pathlib import Path
import tempfile

import pandas as pd

from quant_trading.data.databento_mes import load_mes_bars
from quant_trading.research import fvab_structural as structural
from quant_trading.research.catalog import file_hash
from quant_trading.research.dashboard_data import NY, read_table
from quant_trading.research.fvab_comparison import uncertainty
from quant_trading.research.mes_fvab_002 import FIVE, MINUTE, TICK, Snapshot

EXPERIMENTS = {"C": "MES-FVAB-002-F1-NO-CONFIRM", "D": "MES-FVAB-002-F1-TP15"}
ROOT = "artifacts/fvab_diagnostics"


class Factory(structural.PolicyFactory):
    def __init__(self, ticks, ablation):
        super().__init__(ticks)
        self.ablation = ablation
        self.fixed_target = ablation == "D"

    def __call__(self, minutes, opening, levels, counts):
        policy = super().__call__(minutes, opening, levels, counts)
        policy.directional_confirmation = self.ablation != "C"
        policy.rejection_exit = self.ablation != "D"
        return policy


def register(catalog, parent, ablation):
    name = EXPERIMENTS[ablation]
    for exp in catalog.experiments():
        if exp["name"] == name:
            if exp["related_id"] != parent:
                raise ValueError("Unexpected ablation parent")
            return exp["id"]
    description = (
        "Autorizar al cierre del fallo con el extremo disponible en ese instante."
        if ablation == "C" else
        "Sustituir el rechazo de niveles por un objetivo fijo de 1,5R."
    )
    return catalog.create(name, "FVAB-002-F1", "Futuros CME", description, instrument="MES",
                          state="EXPLORATORY", related_id=parent, tags=("FVAB", "F1", "ablación"))


def verify_rules(actual, archived, ablation):
    allowed = ({"directional_confirmation_bars", "entry_trigger"} if ablation == "C" else
               {"fixed_target_active", "reward_risk", "level_rejection_exit", "fill_policy"})
    if {k: v for k, v in actual.items() if k not in allowed} != {
        k: v for k, v in archived.items() if k not in allowed
    }:
        raise ValueError("Unrelated rules differ from F1")


def verified_sessions(run):
    folder = run["artifact_dir"]
    manifest = json.loads((folder / "run_manifest.json").read_bytes())
    if manifest["run_id"] != run["id"] or any(
        file_hash(folder / name) != digest for name, digest in manifest["sha256"].items()
    ):
        raise ValueError(f"Invalid run manifest: {run['id']}")
    return json.loads((folder / "quality_report.json").read_bytes())


def compare(control, trades, sessions, equity, arm, *, allow_multiple_trades=False,
            allow_multiple_control_trades=False):
    coverage = verified_sessions(control)
    if coverage["sessions"] != sessions:
        raise ValueError("Paired session coverage differs")
    original = read_table(control, "trades.csv", ("entry_utc",))
    daily = pd.DataFrame({"date": [r["date"] for r in sessions if r["issue"] is None]})
    summary = {"control_id": control["id"], "arm": arm, "eligible_sessions": len(daily)}
    for name, frame in (("baseline", original), ("variant", trades)):
        dates = pd.to_datetime(frame.entry_utc, utc=True).dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
        multi = allow_multiple_control_trades if name == "baseline" else allow_multiple_trades
        if (dates.duplicated().any() and not multi
                or not dates.isin(daily.date).all()):
            raise ValueError("Unexpected trade dates")
        session_pnl = frame.net_usd.groupby(dates).sum()
        daily[name] = daily.date.map(session_pnl).fillna(0)
        daily[f"{name}_traded"] = daily.date.isin(dates)
        if allow_multiple_control_trades:
            daily[f"{name}_trades"] = daily.date.map(dates.value_counts()).fillna(0).astype(int)
    daily["delta_pnl_usd"] = daily.variant - daily.baseline
    summary.update(
        mean_delta_usd_per_session=float(daily.delta_pnl_usd.mean()),
        net_delta_usd=float(daily.delta_pnl_usd.sum()), uncertainty=uncertainty(daily),
        variant_drawdown_usd=float(equity.drawdown_usd.max()),
        by_year={
            year: {"sessions": len(group), "baseline_usd": float(group.baseline.sum()),
                   "variant_usd": float(group.variant.sum()), "delta_usd": float(group.delta_pnl_usd.sum())}
            for year, group in daily.groupby(daily.date.str[:4])
        },
        by_direction={
            label: {"baseline_usd": float(original.loc[original.direction.eq(side), "net_usd"].sum()),
                    "variant_usd": float(trades.loc[trades.direction.eq(side), "net_usd"].sum())}
            for side, label in ((1, "LONG"), (-1, "SHORT"))
        },
    )
    return daily, summary


def archived_comparison(control, variant, arm):
    subjects = control["config"], variant["config"]
    for key in ("dataset", "start_ny", "end_ny_exclusive", "assumptions"):
        if subjects[0][key] != subjects[1][key]:
            raise ValueError(f"Incompatible archived comparison: {key}")
    rules = subjects[0]["rules"].copy()
    rules.pop("structural_gate")
    if rules != subjects[1]["rules"]:
        raise ValueError("Arm B differs by more than the structural gate")
    trades = read_table(variant, "trades.csv", ("entry_utc",))
    equity = read_table(variant, "equity.csv", ("timestamp_utc",))
    return compare(control, trades, verified_sessions(variant)["sessions"], equity, arm)


def funnel(events, signals):
    parts = []
    stages = {"breakout": "Ruptura", "failure_confirmed": "Fallo", "directional_confirmed": "Confirmación"}
    for event, stage in stages.items():
        data = events.loc[events.event.eq(event), ["timestamp_utc", "direction", "reference_source"]].copy()
        parts.append(data.assign(stage=stage, reason="", primary=True))
    for row in signals.itertuples(index=False):
        reasons = json.loads(row.gate_reasons_json)
        if pd.notna(row.execution_rejection):
            reason = row.execution_rejection
            if reason == "entry_risk" and pd.notna(row.effective_risk_points):
                reason = "RISK_BELOW_4" if row.effective_risk_points < 4 else "RISK_ABOVE_16"
            reasons.append(reason)
        for index, reason in enumerate(reasons or ["filled" if row.status == "filled" else row.status]):
            parts.append(pd.DataFrame([dict(timestamp_utc=row.signal_utc, direction=row.direction,
                                            reference_source=row.reference_source,
                                            stage="Entrada" if reason == "filled" else "Rechazo de señal",
                                            reason=reason, primary=index == 0)]))
    cancelled = events.loc[events.event.eq("setup_cancelled") & events.reason.isin(["cutoff", "incomplete_window"]),
                          ["timestamp_utc", "direction", "reference_source", "reason"]]
    parts.append(cancelled.assign(stage="Cancelación previa a señal", primary=True))
    frame = pd.concat(parts, ignore_index=True)
    frame["direction"] = frame.direction.map({1: "LONG", -1: "SHORT"})
    frame["year"] = pd.to_datetime(frame.timestamp_utc, utc=True).dt.tz_convert(NY).dt.year
    return frame.groupby(["year", "direction", "reference_source", "stage", "reason", "primary"],
                         dropna=False).size().rename("count").reset_index()


def excursions(trades, multiplier=5):
    output = trades.copy()
    output["latent_gross_usd"] = output.mfe_points * output.contracts * multiplier
    output["giveback_gross_usd"] = (output.latent_gross_usd - output.gross_usd).clip(lower=0)
    touches = output.level_touches_json.map(lambda value: json.loads(value) if pd.notna(value) else [])
    first = touches.map(lambda values: min((v["touch_utc"] for v in values), default=None))
    first = pd.to_datetime(first, utc=True, format="mixed")
    output["first_observed_touch_utc"] = first
    output["minutes_to_first_touch"] = (first - output.entry_utc).dt.total_seconds() / 60
    output["minutes_touch_to_exit"] = (output.exit_utc - first).dt.total_seconds() / 60
    for threshold in (.5, 1, 1.5):
        output[f"loss_after_{threshold:g}R"] = output.net_usd.lt(0) & output.mfe_r.ge(threshold)
    return output


def confirmation_timing(run, events, signals, coverage, profiles, current):
    failures = events.loc[events.event.eq("failure_confirmed")].copy()
    failures = failures.rename(columns={"timestamp_utc": "failed_at"})
    failures = failures.merge(
        signals[["breakout_utc", "signal_utc", "stop", "status", "direction", "reference_source"]]
        .rename(columns={"stop": "confirmed_stop"}),
        on=["breakout_utc", "direction", "reference_source"], how="left", validate="one_to_one",
    )
    profiles = {r.date: r for r in profiles.loc[profiles.valid.eq(True)].itertuples(index=False)}
    current = {pd.Timestamp(r.available_utc): r for r in current.loc[current.valid.eq(True)].itertuples(index=False)}
    sessions = {record["date"]: record for record in coverage["sessions"]}
    slip = run["config"]["assumptions"]["slippage_ticks"]
    gate = structural.RoomFilter()
    rows = []
    for _, group in failures.groupby(pd.Grouper(key="failed_at", freq="MS")):
        if group.empty:
            continue
        last = max(group.failed_at.max(), group.signal_utc.max()) if group.signal_utc.notna().any() else group.failed_at.max()
        bars = load_mes_bars(group.failed_at.min(), last + MINUTE, directory=run["dataset_dir"]).set_index("bar_start_utc")
        for r in group.itertuples(index=False):
            session = sessions[r.session]
            row = dict(session=r.session, direction=r.direction, reference_source=r.reference_source,
                       breakout_utc=r.breakout_utc, failure_utc=r.failed_at, confirmation_utc=r.signal_utc, status=r.status)
            prior = profiles[session["reference_date"]]
            prior_end = pd.Timestamp(f"{prior.date} 16:00", tz=NY).tz_convert("UTC")
            previous = Snapshot("PREVIOUS", prior_end, prior.vah, prior.val, prior.poc)
            for label, stamp, stop in (("failure", r.failed_at, r.extreme - r.direction * 2 * TICK),
                                       ("confirmation", r.signal_utc, r.confirmed_stop)):
                if pd.isna(stamp) or stamp not in bars.index:
                    continue
                raw = bars.loc[stamp]
                if (raw.publisher_id, raw.instrument_id) != (session["publisher_id"], session["instrument_id"]):
                    continue
                cur = current.get(stamp)
                recent = Snapshot("CURRENT", stamp, cur.vah, cur.val, cur.poc) if cur else None
                # A post-signal counterfactual fill proxy at the first eligible OPEN.
                result = gate.evaluate(dict(direction=r.direction, signal_utc=stamp,
                                            signal_close=raw.open, stop=stop), previous, recent, slip)
                row.update({f"{label}_{key}": result.get(key) for key in (
                    "gate_reference_price", "gate_risk_ticks", "gate_distance_ticks", "gate_obstacle_price",
                    "gate_previous_poc_ticks", "gate_current_poc_ticks", "structural_room_r", "gate_primary",
                )})
            if "failure_gate_reference_price" in row and "confirmation_gate_reference_price" in row:
                span = bars.loc[r.failed_at:r.signal_utc - MINUTE]
                if len(span) == (r.signal_utc - r.failed_at) / MINUTE:
                    favorable = span.high.max() if r.direction == 1 else span.low.min()
                    row["favorable_before_confirmation_ticks"] = max(
                        0, r.direction * (favorable - row["failure_gate_reference_price"]) / TICK
                    )
                row["additional_minutes"] = (r.signal_utc - r.failed_at) / MINUTE
                row["worse_entry_ticks"] = r.direction * (
                    row["confirmation_gate_reference_price"] - row["failure_gate_reference_price"]) / TICK
                row["risk_delta_ticks"] = row["confirmation_gate_risk_ticks"] - row["failure_gate_risk_ticks"]
            rows.append(row)
    return pd.DataFrame(rows)


def audit(control, variant, output=ROOT):
    coverage = verified_sessions(control)
    folder = control["artifact_dir"]
    root = Path(output) / control["id"]
    if root.exists():
        return root
    if file_hash(control["dataset_dir"] / "quality.json") != control["config"]["dataset"]["snapshot_report_sha256"]:
        raise ValueError("Snapshot differs from archived run")
    signals = read_table(control, "signals.csv", ("signal_utc", "breakout_utc", "failure_utc"))
    trades = read_table(control, "trades.csv", ("entry_utc", "exit_utc"))
    events = pd.read_csv(folder / "setup_events.csv")
    for col in ("timestamp_utc", "breakout_utc"):
        events[col] = pd.to_datetime(events[col], utc=True, format="mixed")
    current = pd.read_csv(folder / "current_profiles.csv")
    profiles = pd.read_csv(folder / "profile_levels.csv")
    daily, comparison = archived_comparison(control, variant, "B")
    comparison["variant_id"] = variant["id"]
    timing = confirmation_timing(control, events, signals, coverage, profiles, current)
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        staging = Path(temp) / "audit"
        staging.mkdir()
        for name, data in (("funnel", funnel(events, signals)), ("timing", timing),
                           ("excursions", excursions(trades)), ("paired_sessions_B", daily)):
            data.to_csv(staging / f"{name}.csv", index=False)
        (staging / "comparison_B.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        (staging / "coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
        staging.rename(root)
    return root
