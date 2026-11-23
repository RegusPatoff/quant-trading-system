"""Signal-time structural room gate and paired FVAB-002 comparison."""

from collections import Counter
from dataclasses import dataclass
import json

import pandas as pd

from quant_trading.research import mes_fvab_002 as base
from quant_trading.research.catalog import file_hash
from quant_trading.research.dashboard_data import NY, read_table
from quant_trading.research.fvab_comparison import uncertainty
from quant_trading.research.volume_profile import price_ticks

STRATEGY = "MES-FVAB-002-F1"
FROZEN = {"min_poc_distance_ticks": 2, "min_room_r": 1.0, "require_favorable_level": True,
          "entry_reference": "confirmed_5m_close_plus_adverse_expected_slippage"}
AUDIT_FIELDS = [
    "gate_timestamp_utc", "gate_observed_close", "gate_reference_price", "gate_risk_ticks",
    "gate_obstacle_price", "gate_obstacle_sources_json", "gate_distance_ticks", "structural_room_r",
    "gate_previous_snapshot_json", "gate_current_snapshot_json", "gate_previous_poc_ticks",
    "gate_current_poc_ticks", "gate_primary", "gate_reasons_json", "execution_rejection",
    "gate_effective_fill",
]
KEY = ["signal_utc", "direction", "publisher_id", "instrument_id"]


@dataclass(frozen=True)
class RoomFilter:
    min_poc_distance_ticks: int = 2
    min_room_r: float = 1.0
    require_favorable_level: bool = True

    def evaluate(self, signal, previous, current, slippage_ticks):
        stamp, close = signal["signal_utc"], signal["signal_close"]
        direction = signal["direction"]
        if direction not in (-1, 1) or any(
            snapshot is not None and snapshot.available > stamp for snapshot in (previous, current)
        ):
            raise ValueError("Invalid direction or noncausal profile snapshot")
        audit = {
            "gate_timestamp_utc": stamp, "gate_observed_close": close,
            "gate_previous_snapshot_json": json.dumps(previous.record()) if previous else None,
            "gate_current_snapshot_json": json.dumps(current.record()) if current else None,
        }
        reasons = []
        try:
            reference = price_ticks(close) + direction * slippage_ticks
            risk = direction * (reference - price_ticks(signal["stop"]))
            obstacles = {}
            for snapshot in (previous, current):
                if snapshot is None:
                    continue
                source = snapshot.source
                poc_distance = abs(reference - price_ticks(snapshot.poc))
                audit[f"gate_{source.lower()}_poc_ticks"] = poc_distance
                if poc_distance < self.min_poc_distance_ticks and "POC_PROXIMITY" not in reasons:
                    reasons.append("POC_PROXIMITY")
                for name in ("poc", "val" if direction == -1 else "vah"):
                    tick = price_ticks(getattr(snapshot, name))
                    if direction * (tick - reference) > 0:
                        obstacles.setdefault(tick, []).append(f"{source}_{name.upper()}")
            audit.update(gate_reference_price=reference * base.TICK, gate_risk_ticks=abs(risk))
            if risk <= 0:
                reasons.insert(0, "INVALID_REFERENCE_RISK")
            if obstacles:
                nearest = min(obstacles, key=lambda tick: abs(reference - tick))
                distance = abs(reference - nearest)
                ratio = distance / risk if risk > 0 else None
                audit.update(gate_obstacle_price=nearest * base.TICK,
                             gate_obstacle_sources_json=json.dumps(obstacles[nearest]),
                             gate_distance_ticks=distance, structural_room_r=ratio)
                if ratio is not None and ratio < self.min_room_r:
                    reasons.append("INSUFFICIENT_STRUCTURAL_ROOM")
            elif self.require_favorable_level:
                reasons.append("NO_VERIFIABLE_FAVORABLE_LEVEL")
        except (ValueError, ArithmeticError, TypeError):
            reasons.insert(0, "INVALID_GATE_DATA")
        audit["gate_primary"] = reasons[0] if reasons else "authorized"
        audit["gate_reasons_json"] = json.dumps(reasons)
        return audit


class Policy(base.Policy):
    def __init__(self, *args, ticks, **kwargs):
        super().__init__(*args, **kwargs)
        self.ticks = ticks
        self.gate = RoomFilter()

    def observe(self, stamp, bar):
        signal = super().observe(stamp, bar)
        if signal is not None:
            signal.update(self.gate.evaluate(signal, self.prior, self.profile.at(stamp), self.ticks))
        return signal

    def _blocked(self, signal):
        primary = signal["gate_primary"]
        if primary != "authorized":
            self._log("entry_filtered", signal["signal_utc"], reason=primary,
                      breakout_utc=signal["breakout_utc"], reasons_json=signal["gate_reasons_json"])
            return primary
        return None

    def authorize(self, signal, stamp, opening, assumptions):
        if stamp != signal["signal_utc"]:
            signal["execution_rejection"] = "missing_entry_bar"
        blocked = self._blocked(signal)
        if blocked:
            return None, blocked
        position, status = super().authorize(signal, stamp, opening, assumptions)
        if position:
            signal["gate_effective_fill"] = position.entry
        else:
            signal["execution_rejection"] = status
        return position, status

    def missing_entry(self, signal):
        signal["execution_rejection"] = "missing_entry_bar"
        blocked = self._blocked(signal)
        if blocked is None:
            super().missing_entry(signal)
        return blocked


class PolicyFactory(base.PolicyFactory):
    signal_fields = base.SIGNAL_FIELDS + AUDIT_FIELDS

    def __init__(self, ticks):
        super().__init__(False)
        self.ticks = ticks

    def __call__(self, minutes, opening, levels, counts):
        return Policy(minutes, opening, levels, counts, self.events, self.snapshots, self.fixed_target,
                      ticks=self.ticks)


def register(catalog, parent):
    for experiment in catalog.experiments():
        if experiment["name"] == STRATEGY:
            if experiment["related_id"] != parent:
                raise ValueError("Unexpected F1 parent experiment")
            return experiment["id"]
    return catalog.create(
        STRATEGY, "Structural Room Filter", "Futuros CME",
        "Exigir espacio respecto a niveles del perfil puede mejorar el P&L neto por sesión.",
        instrument="MES", state="EXPLORATORY", related_id=parent, tags=("MES", "FVAB", "F1"),
    )


def compare(control, signals, trades, sessions, events):
    folder = control["artifact_dir"]
    manifest = json.loads((folder / "run_manifest.json").read_bytes())
    if manifest["run_id"] != control["id"] or any(
        file_hash(folder / name) != digest for name, digest in manifest["sha256"].items()
    ):
        raise ValueError("Archived control failed manifest verification")
    archived_sessions = json.loads((folder / "quality_report.json").read_bytes())["sessions"]
    if archived_sessions != sessions:
        raise ValueError("Control and F1 eligibility differ")
    old_signals = read_table(control, "signals.csv", ("signal_utc", "breakout_utc", "failure_utc"))
    original = read_table(control, "trades.csv", ("signal_utc", "breakout_utc", "entry_utc", "exit_utc",
                                                 "rejection_confirmed_utc", "exit_request_utc"))

    def keyed(frame):
        stamp = pd.to_datetime(frame.signal_utc, utc=True).astype("datetime64[ns, UTC]")
        return frame.assign(signal_utc=stamp).set_index(KEY, verify_integrity=True)

    after = keyed(signals)
    before = keyed(old_signals)
    shared_rule_fields = ["breakout_utc", "failure_utc", "signal_close", "failure_close", "stop",
                          "reference_level", "reference_source", "reference_profile_json", "setup_bars"]
    pd.testing.assert_frame_equal(before[shared_rule_fields], after.reindex(before.index)[shared_rule_fields],
                                  check_dtype=False, check_exact=True)
    baseline, variant = keyed(original), keyed(trades)
    kept = baseline.index.intersection(variant.index)
    replacements = variant.loc[~variant.index.isin(kept)]
    dropped = baseline.loc[~baseline.index.isin(kept)].copy()
    would_block = after.loc[dropped.index, "gate_primary"]
    if not would_block.ne("authorized").all():
        raise ValueError("A discarded control trade lacks a structural rejection")
    if len(kept):
        common = list(baseline.columns)
        pd.testing.assert_frame_equal(
            _normalize(baseline.loc[kept, common]),
            _normalize(variant.loc[kept, common]), check_dtype=False, rtol=1e-12, atol=1e-12,
        )
    dropped["gate_primary"] = would_block
    dropped["gate_reasons_json"] = after.loc[dropped.index, "gate_reasons_json"]
    daily = pd.DataFrame({"date": [row["date"] for row in sessions if row["issue"] is None]})
    for label, frame in (("baseline", original), ("f1", trades)):
        date = pd.to_datetime(frame.entry_utc, utc=True).dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
        if date.duplicated().any() or not date.isin(daily["date"]).all():
            raise ValueError("Trades must be unique per eligible session")
        daily[label] = daily["date"].map(pd.Series(frame.net_usd.to_numpy(), index=date)).fillna(0)
        daily[f"has_{label}_trade"] = daily["date"].isin(date)
    daily["delta_pnl_usd"] = daily.f1 - daily.baseline
    positive = dropped.loc[dropped.net_usd.gt(0)]
    negative = dropped.loc[dropped.net_usd.lt(0)]
    rejected = signals.gate_primary.ne("authorized")
    signals["also_in_baseline"] = after.index.isin(before.index)
    rejected_baseline = after.loc[before.index, "gate_primary"].ne("authorized")
    all_reasons = Counter(reason for raw in signals.gate_reasons_json for reason in json.loads(raw))
    cancellations = Counter(
        event["reason"] for event in events
        if event["event"] == "setup_cancelled" and event.get("reason") in {"cutoff", "incomplete_window"}
    )
    stats = {
        "control_id": control["id"], "eligible_sessions": len(daily),
        "baseline_signals": len(before), "f1_signals": len(after), "additional_f1_signals": len(after) - len(before),
        "structural_signal_rejections": int(rejected.sum()),
        "structural_signal_rejection_rate": float(rejected.mean()) if len(signals) else None,
        "baseline_signals_rejected": int(rejected_baseline.sum()),
        "baseline_signal_rejection_rate": float(rejected_baseline.mean()) if len(before) else None,
        "all_gate_causes": dict(all_reasons), "setup_cancellations_before_signal": dict(cancellations),
        "execution_rejections": signals.execution_rejection.dropna().value_counts().astype(int).to_dict(),
        "baseline_trades": len(baseline), "f1_trades": len(variant), "kept_trades": len(kept),
        "baseline_trades_discarded": len(dropped),
        "baseline_trade_discard_rate": len(dropped) / len(baseline) if len(baseline) else None,
        "replacement_trades": len(replacements),
        "replacement_net_usd": float(replacements.net_usd.sum()),
        "discarded_baseline_winners": len(positive), "discarded_baseline_losers": len(negative),
        "gross_winners_foregone_usd": float(positive.gross_usd.sum()),
        "net_winners_foregone_usd": float(positive.net_usd.sum()),
        "net_losses_avoided_usd": float(-negative.net_usd.sum()),
        "discarded_commissions_usd": float(dropped.fees_usd.sum()),
        "discarded_modeled_slippage_usd": float(dropped.slippage_usd.sum()),
        "net_delta_usd": float(daily.delta_pnl_usd.sum()),
        "mean_delta_usd_per_session": float(daily.delta_pnl_usd.mean()),
        "uncertainty": uncertainty(daily),
        "delta_without_top_five_absolute_sessions_usd": float(
            daily.delta_pnl_usd.drop(daily.delta_pnl_usd.abs().nlargest(5).index).sum()
        ),
        "by_year": {
            year: {"sessions": len(group), "baseline_usd": float(group.baseline.sum()),
                   "f1_usd": float(group.f1.sum()), "delta_usd": float(group.delta_pnl_usd.sum())}
            for year, group in daily.groupby(daily.date.str[:4])
        },
        "by_direction": {
            label: {"baseline_trades": int(original.direction.eq(side).sum()),
                    "f1_trades": int(trades.direction.eq(side).sum()),
                    "baseline_usd": float(original.loc[original.direction.eq(side), "net_usd"].sum()),
                    "f1_usd": float(trades.loc[trades.direction.eq(side), "net_usd"].sum())}
            for side, label in ((1, "LONG"), (-1, "SHORT"))
        },
    }
    return daily, dropped.reset_index(), stats


def _normalize(frame):
    result = frame.copy()
    for column in result:
        series = result[column]
        if column.endswith("_utc"):
            result[column] = pd.to_datetime(series, utc=True).astype("datetime64[ns, UTC]")
        elif (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
              or series.isna().all()):
            result[column] = series.astype("string")
    return result
