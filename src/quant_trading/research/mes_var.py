"""Causal one-minute setup and position policy for MES-VAR-001."""

from collections import Counter
from dataclasses import dataclass, replace
import json
from math import ceil, floor

import pandas as pd

from quant_trading.research.mes_fvab import NY
from quant_trading.research.mes_orb import MINUTE, MULTIPLIER, TICK, Position
from quant_trading.research.volume_profile import AREA_METHOD, PROFILE_METHOD, expand_value_area, uniform_histogram


STRATEGY, VERSION = "MES-VAR-001", "1.0.0"
RISK_MIN, RISK_MAX = 1.0, 6.0
EMERGENCY = "RISK_EMERGENCY"
OHLC = ("open", "high", "low", "close")
SIGNAL = [
    "setup_id", "rejection_bar_utc", "confirmation_bar_utc", "confirmation_number", "frozen_profile_json",
    "reference_level", "estimated_entry", "estimated_risk_points", "effective_risk_points",
    "order_utc", "fill_utc", "risk_breach",
]
TRADE = [
    *[name for name in SIGNAL if name != "confirmation_number"], "confirmation_number",
    "initial_risk_ticks", "trailing_activated_utc", "active_stop_at_exit", "stop_updates_json",
    "mfe_points", "mae_points", "mfe_r", "mae_r", "duration_minutes", "giveback_usd",
    "exit_request_utc", "exit_request_reason",
]


def ohlc(bar):
    return {name: float(getattr(bar, name)) for name in OHLC}


class MinuteProfile:
    """Advance a current-session profile to completed minute boundaries."""

    def __init__(self, minutes, start, identity):
        self.minutes = minutes
        self.start = self.cursor = start
        self.identity = identity
        self.histogram = Counter()
        self.volume = 0
        self.valid = True
        self.last = None

    def at(self, boundary):
        if boundary < self.start + 30 * MINUTE:
            return None
        if boundary < self.cursor or (boundary - self.start) % MINUTE:
            raise ValueError("Perfil solicitado fuera del orden de minutos")
        if boundary == self.cursor:
            return self.last
        bars = self.minutes.loc[self.cursor:boundary - MINUTE]
        self.valid = self.valid and len(bars) == (boundary - self.cursor) / MINUTE
        self.cursor = boundary
        self.last = None
        if self.valid:
            self.histogram.update(uniform_histogram(bars))
            self.volume += int(bars.volume.sum())
            if self.volume:
                profile = expand_value_area(self.histogram)
                self.last = dict(
                    source="CURRENT", available_utc=boundary.isoformat(),
                    last_bar_start_utc=(boundary - MINUTE).isoformat(), method=PROFILE_METHOD,
                    value_area_method=AREA_METHOD, **self.identity,
                    vah=profile.vah * TICK, val=profile.val * TICK, poc=profile.poc * TICK,
                )
        return self.last


@dataclass
class Setup:
    key: str
    direction: int
    bar_start: pd.Timestamp
    bar: dict
    snapshot: dict
    level: float
    extreme: float
    processed: int = 0


def confirmation(bar, setup):
    side = setup.direction
    width = bar.high - bar.low
    body = abs(bar.close - bar.open) / width if width else None
    location = (bar.close - bar.low) / width if width else None
    breaks = side * (bar.close - setup.bar["high" if side == 1 else "low"]) > 0
    direction_ok = side * (bar.close - bar.open) > 0
    failures = []
    if not width:
        failures.append("zero_range")
    if not direction_ok:
        failures.append("direction")
    if not breaks:
        failures.append("rejection_extreme")
    if width and body < .40:
        failures.append("body_ratio")
    if width and (location < .70 if side == 1 else location > .30):
        failures.append("close_location")
    return dict(candle_direction="LONG" if bar.close > bar.open else "SHORT" if bar.close < bar.open else "FLAT",
                body_ratio=body, close_location=location, breaks_rejection_extreme=bool(breaks),
                confirmed=not failures, failures_json=json.dumps(failures))


class Policy:
    observe_minutes = True
    confirmation_bars = 2

    def __init__(self, minutes, start, identity, counts, events, snapshots):
        self.start, self.cutoff, self.noon = start, start + 120 * MINUTE, start + 150 * MINUTE
        self.day = start.tz_convert(NY).date().isoformat()
        self.identity, self.counts, self.events, self.snapshots = identity, counts, events, snapshots
        self.profile = MinuteProfile(minutes, start, identity)
        self.active = None
        self.last_snapshot = None
        self.profile_gap_logged = False
        self.trade_signal = None
        self.next_stop = None
        self.trailing_at = None
        self.stop_updates = []
        self.pending = None
        self.mfe = self.mae = 0.0

    def log(self, event, stamp, *, setup_id=None, direction=None, **details):
        self.events.append(dict(session=self.day, timestamp_utc=stamp, event=event, setup_id=setup_id,
                                direction=direction, **self.identity, **details))
        self.counts[event] += 1

    def episode_log(self, stage, stamp, **details):
        setup = self.active
        self.log(stage, stamp, setup_id=setup.key, direction=setup.direction, **details)

    def position_log(self, stage, stamp, **details):
        signal = self.trade_signal
        self.log(stage, stamp, setup_id=signal["setup_id"], direction=signal["direction"], **details)

    def close(self, reason="entry_cutoff", stamp=None):
        if self.active:
            self.episode_log("setup_cancelled", self.cutoff if stamp is None else stamp, reason=reason)
            if reason == "confirmation_expired":
                self.counts["expired_setups"] += 1
            self.active = None

    def update_profile(self, stamp):
        # The profile advances lazily at the start of a candidate rejection bar.
        pass

    def observe(self, stamp, bar):
        start = stamp - MINUTE
        if stamp > self.cutoff:
            self.close(stamp=stamp)
            return None
        if self.active:
            expected = self.active.bar_start + (self.active.processed + 1) * MINUTE
            if start == expected:
                return self.process_confirmation(stamp, bar)
            self.close("missing_confirmation_minute", stamp)
        if start < self.start + 30 * MINUTE:
            return None
        snapshot = self.profile.at(start)
        if not snapshot:
            if not self.profile_gap_logged:
                self.log("profile_unavailable", start, reason="incomplete_or_zero_volume")
                self.profile_gap_logged = True
            return None
        if self.last_snapshot != start:
            self.snapshots.append(dict(session=self.day, **snapshot))
            self.last_snapshot = start
        valid = self.rejection_candidates(stamp, bar, snapshot)
        if len(valid) > 1:
            self.log("ambiguous_rejection", stamp, reason="long_and_short")
        elif valid:
            self.active = valid[0]
        return None

    def rejection_candidates(self, stamp, bar, snapshot):
        valid = []
        for direction, level, extreme in ((-1, snapshot["vah"], bar.high), (1, snapshot["val"], bar.low)):
            if direction * (extreme - level) > -2 * TICK:
                continue
            key = f"{stamp.isoformat()}:{direction}"
            failed = direction * (bar.close - level) >= TICK
            self.log("breakout_attempt", stamp, setup_id=key, direction=direction, **ohlc(bar),
                     bar_start_utc=stamp - MINUTE, level=level, frozen_profile_json=json.dumps(snapshot),
                     breakout_ok=True, failure_ok=failed, reason=None if failed else "close_outside")
            if failed:
                self.counts["valid_rejections"] += 1
                valid.append(Setup(key, direction, stamp - MINUTE, ohlc(bar), snapshot, level, extreme))
        return valid

    def process_confirmation(self, stamp, bar):
        setup = self.active
        setup.processed += 1
        setup.extreme = min(setup.extreme, bar.low) if setup.direction == 1 else max(setup.extreme, bar.high)
        result = confirmation(bar, setup)
        self.episode_log("confirmation_check", stamp, bar_start_utc=stamp - MINUTE, **ohlc(bar),
                         confirmation_number=setup.processed, episode_extreme=setup.extreme, **result)
        if result["confirmed"]:
            self.episode_log("confirmed", stamp, confirmation_number=setup.processed)
            self.counts[f"confirmed_{setup.processed}"] += 1
            self.active = None
            return dict(
                setup_id=setup.key, direction=setup.direction, breakout_utc=setup.bar_start + MINUTE,
                rejection_bar_utc=setup.bar_start, confirmation_bar_utc=stamp - MINUTE, signal_utc=stamp,
                confirmation_number=setup.processed, setup_bars=setup.processed + 1, signal_close=float(bar.close),
                frozen_profile_json=json.dumps(setup.snapshot), reference_level=setup.level,
                stop=setup.extreme - setup.direction * 2 * TICK,
            )
        if setup.processed == self.confirmation_bars:
            self.close("confirmation_expired", stamp)
        return None

    def entry_rejection(self, risk, assumptions):
        return None if RISK_MIN <= risk <= RISK_MAX else "entry_risk"

    def request(self, signal, assumptions):
        """Authorize with the completed candle alone, before reading the next open."""
        side, stamp = signal["direction"], signal["signal_utc"]
        estimated_entry = signal["signal_close"] + side * assumptions.slippage_ticks * TICK
        risk = side * (estimated_entry - signal["stop"])
        signal.update(estimated_entry=estimated_entry, estimated_risk_points=risk)
        status = self.entry_rejection(risk, assumptions) or "authorized"
        fields = dict(setup_id=signal["setup_id"], direction=side)
        self.log("entry_authorization", stamp, **fields, reason=status, price=estimated_entry,
                 risk_points=risk, stop=signal["stop"])
        if status == "authorized":
            signal["order_utc"] = stamp
            self.log("entry_order", stamp, **fields)
        elif status == "entry_risk":
            self.counts["pre_order_risk_rejections"] += 1
        return status

    def missing_entry(self, signal):
        self.log("entry_cancelled", signal["signal_utc"], setup_id=signal["setup_id"],
                 direction=signal["direction"], reason="missing_entry_bar")
        return "missing_entry_bar"

    def authorize(self, signal, stamp, opening, assumptions):
        if stamp != signal["order_utc"]:
            return None, self.missing_entry(signal)
        side, stop = signal["direction"], signal["stop"]
        fill = opening + side * assumptions.slippage_ticks * TICK
        risk = side * (fill - stop)
        breach = not RISK_MIN <= risk <= RISK_MAX
        signal.update(fill_utc=stamp, effective_risk_points=risk, risk_breach=breach)
        self.trade_signal, self.next_stop = signal, stop
        self.position_log("entry_fill", stamp, price=fill, raw_open=opening, risk_points=risk)
        self.position_log("stop_activated", stamp, stop=stop)
        if breach:
            self.position_log("risk_breach", stamp, risk_points=risk, reason="below_min" if risk < RISK_MIN else "above_max")
            self.request_exit(stamp, EMERGENCY)
        return Position(side, stamp, fill, stop, None), "filled"

    def request_exit(self, stamp, reason):
        self.pending = dict(available=stamp, reason=reason)
        self.position_log("exit_requested", stamp, reason=reason)

    def exit_intent(self, position, available):
        return self.pending

    def protection(self, position):
        return replace(position, stop=self.next_stop)

    def observe_execution(self, position, stamp, bar, event):
        side = position.direction
        prices = [] if stamp == position.entered_at else [bar.open]
        prices.extend((event[0],) if event else (bar.high, bar.low))
        for price in prices:
            change = side * (price - position.entry)
            self.mfe, self.mae = max(self.mfe, change), max(self.mae, -change)
        if event or self.pending:
            return
        available = stamp + MINUTE
        if available >= self.noon:
            return
        if side * (bar.close - self.trade_signal["reference_level"]) < 0:
            self.request_exit(available, "VAL_INVALIDATION" if side == 1 else "VAH_INVALIDATION")
        self.update_trailing(position, available)

    def update_trailing(self, position, available):
        risk = self.trade_signal["effective_risk_points"]
        if self.mfe < risk:
            return
        if self.trailing_at is None:
            self.trailing_at = available
            self.position_log("trailing_activated", available, mfe_points=self.mfe)
        side = position.direction
        distance = ceil(.75 * risk / TICK) * TICK
        candidate = position.entry + side * (self.mfe - distance)
        rounded = (ceil if side == 1 else floor)(candidate / TICK) * TICK
        if side * (rounded - self.next_stop) > 0:
            self.next_stop = rounded
            self.stop_updates.append(dict(available_utc=available.isoformat(), stop=rounded))
            self.position_log("trailing_updated", available, stop=rounded)

    def trade_details(self, trade, signal, intent):
        risk = signal["effective_risk_points"]
        self.position_log("position_closed", trade["exit_utc"], reason=trade["reason"],
                          price=trade["exit"], net_usd=trade["net_usd"], stop=self.next_stop)
        return {field: signal.get(field) for field in SIGNAL} | dict(
            initial_risk_ticks=risk / TICK, active_stop_at_exit=self.next_stop,
            trailing_activated_utc=self.trailing_at, stop_updates_json=json.dumps(self.stop_updates),
            mfe_points=self.mfe, mae_points=self.mae,
            mfe_r=self.mfe / risk if risk > 0 else None, mae_r=self.mae / risk if risk > 0 else None,
            duration_minutes=(trade["exit_utc"] - trade["entry_utc"]) / MINUTE,
            giveback_usd=max(0.0, self.mfe * MULTIPLIER * trade["contracts"] - trade["gross_usd"]),
            exit_request_utc=self.pending["available"] if self.pending else None,
            exit_request_reason=self.pending["reason"] if self.pending else None,
        )


class PolicyFactory:
    signal_fields, trade_fields = SIGNAL, TRADE

    def __init__(self):
        self.events, self.snapshots = [], []

    def __call__(self, minutes, opening, levels, counts):
        return Policy(minutes, opening, levels, counts, self.events, self.snapshots)
