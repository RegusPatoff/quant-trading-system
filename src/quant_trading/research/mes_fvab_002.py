"""Causal FVAB-002 setup and position policies for the shared FVAB replay."""

from collections import Counter
from dataclasses import dataclass, replace
import json

import pandas as pd

from quant_trading.research import mes_fvab as fvab
from quant_trading.research.mes_orb import MINUTE, TICK, five_minute_bars
from quant_trading.research.volume_profile import PROFILE_METHOD, expand_value_area, uniform_histogram

STRATEGY = "MES-FVAB-002"
FIVE = fvab.FIVE
SHORT_EXIT = "SUPPORT_BOUNCE_EXIT"
LONG_EXIT = "RESISTANCE_REJECTION_EXIT"


@dataclass(frozen=True)
class Snapshot:
    source: str
    available: pd.Timestamp
    vah: float
    val: float
    poc: float

    def record(self):
        return dict(profile_id=f"{self.source}:{self.available.isoformat()}", source=self.source,
                    available_utc=self.available.isoformat(), vah=self.vah, val=self.val, poc=self.poc,
                    method=PROFILE_METHOD)


class CumulativeProfile:
    """Accumulate completed minutes only, caching immutable snapshots at boundaries."""

    def __init__(self, minutes, start):
        self.minutes = minutes
        self.start = self.cursor = start
        self.histogram = Counter()
        self.snapshots = {}
        self.valid = True

    def at(self, end):
        if end < self.start + 6 * FIVE:
            return None
        if (end - self.start) % FIVE:
            raise ValueError("Current profile must be requested on a five-minute boundary")
        while self.cursor < end:
            boundary = max(self.cursor + FIVE, self.start + 6 * FIVE)
            bars = self.minutes.loc[self.cursor:boundary - MINUTE]
            self.valid = self.valid and len(bars) == (boundary - self.cursor) / MINUTE
            self.cursor = boundary
            snapshot = None
            if self.valid:
                self.histogram.update(uniform_histogram(bars))
                profile = expand_value_area(self.histogram)
                snapshot = Snapshot("CURRENT", boundary, profile.vah * TICK, profile.val * TICK, profile.poc * TICK)
            self.snapshots[boundary] = snapshot
        return self.snapshots[end]


@dataclass
class Episode:
    direction: int
    snapshot: Snapshot
    reference: float
    breakout: pd.Timestamp
    extreme: float
    failure: pd.Timestamp | None = None
    failure_close: float | None = None


def frozen_levels(snapshots, direction, entry):
    levels = {}
    for snapshot in snapshots:
        if snapshot is None:
            continue
        for name in ("poc", "val" if direction == -1 else "vah"):
            price = getattr(snapshot, name)
            if direction * (price - entry) >= TICK:
                levels.setdefault(price, []).append({
                    "source": snapshot.source, "level": name.upper(), "profile_id": snapshot.record()["profile_id"],
                })
    return levels


class LevelRejection:
    def __init__(self, levels, direction):
        self.levels, self.direction = levels, direction
        self.touched = {}

    def observe(self, stamp, bar):
        direction = self.direction
        reach = bar.high if direction == 1 else bar.low
        new = [price for price in self.levels if price not in self.touched and direction * (reach - price) >= 0]
        self.touched.update({price: stamp for price in new})
        rejected = [
            price for price in self.touched
            if direction * (bar.close - price) <= -2 * TICK and direction * (bar.close - bar.open) < 0
        ]
        return new, rejected

    def detail(self, price):
        return {"price": price, "sources": self.levels[price], "touch_utc": self.touched[price].isoformat()}


SIGNAL_FIELDS = [
    "failure_utc", "failure_close", "reference_level", "reference_source", "reference_profile_json",
    "previous_profile_json", "current_profile_json", "distance_to_reference_points", "effective_risk_points",
]
TRADE_FIELDS = [
    "reference_source", "reference_level", "previous_profile_json", "current_profile_json",
    "candidate_levels_json", "level_touches_json", "rejection_levels_json", "rejection_confirmed_utc",
    "exit_request_utc", "exit_intent_status", "trigger_level", "trigger_source",
    "trigger_minutes_to_touch", "trigger_minutes_touch_to_confirmation",
    "mfe_points", "mae_points", "mfe_r", "mae_r", "duration_minutes",
]


class Policy:
    """Keep the setup episode distinct from the filled position's exit state."""

    directional_confirmation = True
    rejection_exit = True

    def __init__(self, minutes, start, levels, counts, events, snapshots, fixed_target):
        prior_end = pd.Timestamp(f"{levels['reference_date']} 16:00", tz=fvab.NY).tz_convert("UTC")
        self.prior = Snapshot("PREVIOUS", prior_end, levels["vah"], levels["val"], levels["poc"])
        self.profile = CumulativeProfile(minutes, start)
        self.start, self.cutoff, self.noon = start, start + 24 * FIVE, start + 30 * FIVE
        self.counts, self.events, self.fixed_target = counts, events, fixed_target
        self.snapshots = snapshots
        self.day = start.tz_convert(fvab.NY).date().isoformat()
        self.closes = five_minute_bars(minutes.loc[start:self.noon - MINUTE])
        self.active = None
        self.previous = start
        self.beyond = {}
        self.rejection = None
        self.mfe = self.mae = 0.0

    def _log(self, event, stamp, **fields):
        self.events.append(dict(session=self.day, event=event, timestamp_utc=stamp, **fields))

    def update_profile(self, stamp):
        if self.start + 6 * FIVE <= stamp <= self.noon and (stamp - self.start) % FIVE == pd.Timedelta(0):
            snapshot = self.profile.at(stamp)
            self.snapshots.append(dict(session=self.day, available_utc=stamp, valid=snapshot is not None)
                                  | (snapshot.record() if snapshot else {}))

    def _episode_log(self, event, stamp, **fields):
        setup = self.active
        self._log(event, stamp, direction=setup.direction, breakout_utc=setup.breakout,
                  failure_utc=setup.failure, reference_level=setup.reference,
                  reference_source=setup.snapshot.source, snapshot_json=json.dumps(setup.snapshot.record()),
                  extreme=setup.extreme, **fields)

    def close(self, reason="cutoff"):
        if self.active:
            self.counts["expired_setups"] += 1
            stamp = self.cutoff if reason == "cutoff" else self.previous
            self._episode_log("setup_cancelled", stamp, reason=reason)
            self.active = None

    def observe(self, stamp, bar):
        if not self.start + FIVE <= stamp <= self.cutoff:
            self.close()
            return None
        gap = stamp != self.previous + FIVE
        self.previous = stamp
        if gap:
            self.close("incomplete_window")
        current = self.profile.at(stamp - FIVE)
        candidates = []
        for snapshot in (self.prior, current):
            if snapshot is None:
                continue
            for direction, edge, extreme in ((-1, snapshot.vah, bar.high), (1, snapshot.val, bar.low)):
                key = snapshot.source, direction
                broken = direction * (extreme - edge) <= -2 * TICK
                if broken and not self.beyond.get(key, False) and not gap:
                    candidates.append((direction, snapshot, edge, extreme))
                self.beyond[key] = broken
        if self.active is None:
            if len({item[0] for item in candidates}) > 1:
                self.counts["ambiguous_breakout_bars"] += 1
                self._log("ambiguous_breakout", stamp, sources=json.dumps([item[1].record() for item in candidates]))
                return None
            if not candidates:
                return None
            direction, snapshot, reference, extreme = candidates[0]
            self.active = Episode(direction, snapshot, reference, stamp, extreme)
            self.counts["setups"] += 1
            self._episode_log("breakout", stamp, simultaneous_sources=json.dumps([item[1].source for item in candidates]))
        setup = self.active
        direction = setup.direction
        extreme = bar.low if direction == 1 else bar.high
        intact = direction * (extreme - setup.extreme) >= 0
        setup.extreme = min(setup.extreme, extreme) if direction == 1 else max(setup.extreme, extreme)
        in_value = direction * (bar.close - setup.reference) >= TICK
        if setup.failure is None:
            if in_value:
                setup.failure, setup.failure_close = stamp, float(bar.close)
                self._episode_log("failure_confirmed", stamp, close_price=bar.close)
                if not self.directional_confirmation:
                    return self._confirmed_signal(stamp, bar, "failure_entry_signal")
            elif stamp >= setup.breakout + 3 * FIVE:
                self.close("failure_expired")
            return None
        if (stamp > setup.failure and in_value and intact and
                direction * (bar.close - bar.open) > 0 and direction * (bar.close - setup.failure_close) > 0):
            return self._confirmed_signal(stamp, bar, "directional_confirmed")
        if stamp >= setup.failure + 2 * FIVE:
            self.close("directional_confirmation_expired")
        return None

    def _confirmed_signal(self, stamp, bar, event):
        setup = self.active
        stop = setup.extreme - setup.direction * 2 * TICK
        self._episode_log(event, stamp, close_price=bar.close, stop=stop)
        self.active = None
        return dict(signal_utc=stamp, breakout_utc=setup.breakout, failure_utc=setup.failure,
                    failure_close=setup.failure_close, direction=setup.direction, signal_close=float(bar.close),
                    stop=stop, setup_bars=int((stamp - setup.breakout) / FIVE) + 1,
                    reference_level=setup.reference, reference_source=setup.snapshot.source,
                    reference_profile_json=json.dumps(setup.snapshot.record()))

    def missing_entry(self, signal):
        self._log("entry_cancelled", signal["signal_utc"], breakout_utc=signal["breakout_utc"],
                  reason="missing_entry_bar")

    def authorize(self, signal, stamp, opening, assumptions):
        position, status = fvab.authorize(signal, stamp, opening, assumptions)
        effective = opening + signal["direction"] * assumptions.slippage_ticks * TICK
        if stamp == signal["signal_utc"]:
            signal["distance_to_reference_points"] = abs(effective - signal["reference_level"])
            signal["effective_risk_points"] = signal["direction"] * (effective - signal["stop"])
        if position:
            current = self.profile.at(stamp)
            signal["previous_profile_json"] = json.dumps(self.prior.record())
            signal["current_profile_json"] = json.dumps(current.record()) if current else None
            self.rejection = LevelRejection(frozen_levels((self.prior, current), position.direction, position.entry),
                                            position.direction)
        self._log("entry_fill" if position else "entry_cancelled",
                  stamp if position else signal["signal_utc"], breakout_utc=signal["breakout_utc"],
                  reason=status, stop=signal["stop"], reference_source=signal["reference_source"],
                  effective_risk_points=signal.get("effective_risk_points"))
        return replace(position, target=None) if position and not self.fixed_target else position, status

    def exit_intent(self, position, available):
        if not position.entered_at + FIVE <= available <= self.noon or available not in self.closes.index:
            return None
        bar = self.closes.loc[available]
        new, rejected = self.rejection.observe(available, bar)
        if new:
            self._log("levels_touched", available, details_json=json.dumps([self.rejection.detail(x) for x in new]))
        if not rejected or not self.rejection_exit:
            return None
        details = [self.rejection.detail(price) for price in rejected]
        # The first configured source wins attribution, never an assumed touch order.
        primary = next(price for price in self.rejection.levels if price in rejected)
        reason = SHORT_EXIT if position.direction == -1 else LONG_EXIT
        self._log("exit_requested", available, reason=reason, details_json=json.dumps(details))
        return dict(reason=reason, available=available, primary=primary, details=details)

    def observe_execution(self, position, stamp, bar, event):
        prices = [] if stamp == position.entered_at else [bar.open]
        if event:
            prices.append(event[0])
            # At an intraminute terminal event the remaining OHLC order is unknown.
            if event[1] > stamp and event[1] in self.closes.index and event[2] in {"stop", "target_touch"}:
                self._log("close_evaluation_suppressed", event[1], reason=event[2])
        else:
            prices.extend((bar.high, bar.low))
        for price in prices:
            change = position.direction * (price - position.entry)
            self.mfe = max(self.mfe, change)
            self.mae = max(self.mae, -change)

    def trade_details(self, trade, signal, intent):
        risk = trade["initial_risk_points"]
        result = dict(
            reference_source=signal["reference_source"], reference_level=signal["reference_level"],
            previous_profile_json=signal["previous_profile_json"], current_profile_json=signal["current_profile_json"],
            candidate_levels_json=json.dumps([{"price": price, "sources": sources}
                                              for price, sources in self.rejection.levels.items()]),
            level_touches_json=json.dumps([self.rejection.detail(price) for price in self.rejection.touched]),
            mfe_points=self.mfe, mae_points=self.mae, mfe_r=self.mfe / risk, mae_r=self.mae / risk,
            duration_minutes=(trade["exit_utc"] - trade["entry_utc"]) / MINUTE,
        )
        if intent:
            primary = self.rejection.detail(intent["primary"])
            source = primary["sources"][0]
            touched = self.rejection.touched[intent["primary"]]
            result.update(rejection_levels_json=json.dumps(intent["details"]),
                          rejection_confirmed_utc=intent["available"], exit_request_utc=intent["available"],
                          exit_intent_status="filled" if trade["reason"] == intent["reason"] else "superseded",
                          trigger_level=intent["primary"], trigger_source=f"{source['source']}_{source['level']}",
                          trigger_minutes_to_touch=(touched - trade["entry_utc"]) / MINUTE,
                          trigger_minutes_touch_to_confirmation=(intent["available"] - touched) / MINUTE)
        self._log("position_closed", trade["exit_utc"], reason=trade["reason"], exit_price=trade["exit"],
                  exit_intent_status=result.get("exit_intent_status"))
        return result


class PolicyFactory:
    signal_fields = SIGNAL_FIELDS
    trade_fields = TRADE_FIELDS

    def __init__(self, fixed_target=False):
        self.fixed_target = fixed_target
        self.events = []
        self.snapshots = []

    def __call__(self, minutes, opening, levels, counts):
        return Policy(minutes, opening, levels, counts, self.events, self.snapshots, self.fixed_target)


def strategy_metrics(factory, trades, sessions):
    def labels(event):
        return f"{event['reference_source']}_{'VAH' if event['direction'] == -1 else 'VAL'}"

    setups = Counter(labels(event) for event in factory.events if event["event"] == "breakout")
    failures = Counter(labels(event) for event in factory.events if event["event"] == "failure_confirmed")
    eligible = sum(row["issue"] is None for row in sessions)
    total = len(trades)
    triggered = trades.loc[trades["reason"].isin((SHORT_EXIT, LONG_EXIT))]
    levels = [f"{source}_{level}" for source in ("PREVIOUS", "CURRENT") for level in ("POC", "VAL", "VAH")]
    def mean(values):
        return float(values.mean()) if values.notna().any() else None

    def level_stats(label):
        group = triggered.loc[triggered["trigger_source"].eq(label)]
        return {
            "trades": len(group), "mean_net_usd": mean(group.net_usd),
            "mean_minutes_to_touch": mean(group.trigger_minutes_to_touch),
            "mean_minutes_from_touch": mean(group.trigger_minutes_touch_to_confirmation),
        }

    return {
        "eligible_sessions": eligible,
        "net_usd_per_eligible_session": float(trades.net_usd.sum()) / eligible if eligible else None,
        "setups_by_origin": dict(setups), "failures_by_origin": dict(failures),
        "failure_rate_per_setup": sum(failures.values()) / sum(setups.values()) if setups else None,
        "failure_rate_by_origin": {label: failures[label] / count for label, count in setups.items()},
        "directional_confirmations": sum(e["event"] == "directional_confirmed" for e in factory.events),
        "entries_per_eligible_session": {key: int(trades.direction.eq(side).sum()) / eligible if eligible else None
                                         for key, side in (("LONG", 1), ("SHORT", -1))},
        "trades_by_origin": trades["reference_source"].value_counts().astype(int).to_dict(),
        "exits_by_primary_level": {label: level_stats(label) for label in levels},
        "mean_mfe_points": mean(trades.mfe_points), "mean_mae_points": mean(trades.mae_points),
        "mean_mfe_r": mean(trades.mfe_r), "mean_mae_r": mean(trades.mae_r),
        "exit_intents_superseded": int(trades.exit_intent_status.eq("superseded").sum()),
        "trades": total,
    }
