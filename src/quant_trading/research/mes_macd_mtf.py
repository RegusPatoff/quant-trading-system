"""Closed-bar MACD/SMA and ATR policy for the existing MES minute replay."""

from collections import Counter
from dataclasses import dataclass, replace
from math import ceil, isfinite

import numpy as np
import pandas as pd

from quant_trading.research import mes_fvab, mes_orb
from quant_trading.research.volume_profile import build_profile


STRATEGY = "MES-MACD-MTF-001"
BASE = f"{STRATEGY}-BASE"
ZERO = f"{STRATEGY}-ZERO"
MOMENTUM = f"{STRATEGY}-MOMENTUM-EXIT"
VALUE = f"{STRATEGY}-VALUE"
VALUE_BREAKOUT = f"{VALUE}-BREAKOUT"
VALUE_BREAKOUT_MULTI_ENTRY = f"{VALUE_BREAKOUT}-MULTI-ENTRY"
VALUE_BREAKOUT_FULL_SESSION = f"{VALUE_BREAKOUT_MULTI_ENTRY}-FULL-SESSION"
VALUE_REVERSAL = f"{VALUE}-REVERSAL"
VALUE_PRE_CROSS_REVERSAL = f"{VALUE_REVERSAL}-PRE-CROSS"
VALUE_PRE_CROSS_TUNED = f"{VALUE_PRE_CROSS_REVERSAL}-JAN02-TUNED"
VALUE_BREAKOUT_MOMENTUM = f"{VALUE_BREAKOUT}-MOMENTUM-EXIT"
VALUE_BREAKOUT_ENTRY_STOP = f"{VALUE_BREAKOUT}-BREAKEVEN-STOP"
VALUE_BREAKOUT_TOUCH_STOP = f"{VALUE_BREAKOUT_ENTRY_STOP}-TOUCH"
BASE_AUDIT = f"{BASE}-AUDIT-5M1M"
VALUE_AUDIT = f"{VALUE}-AUDIT-5M1M"
VERSION = "1.0.0"
CROSS_EXIT = "opposite_macd_cross"
ZERO_FILTER = "zero_line_filter"
MOMENTUM_EXIT = "momentum_exit"
SINGLE_BAR_MOMENTUM_EXIT = "single_bar_momentum_exit"
ENTRY_PRICE_STOP = "entry_price_stop"
ENTRY_STOP_FIELDS = ["entry_stop_active_utc", "entry_stop_trigger_close", "active_stop_at_exit"]
ENTRY_STOP_TRIGGER_PRICE = "entry_stop_trigger_price"
MOMENTUM_TRADE_FIELDS = ["momentum_armed_utc", "momentum_signal_utc"]
VALUE_FILTER = "value_area_filter"
BREAKOUT_FILTER = "value_breakout_filter"
REVERSAL_FILTER = "value_reversal_filter"
PRE_CROSS_REVERSAL_FILTER = "value_pre_cross_reversal_filter"
PRE_CROSS_TUNING_FILTER = "pre_cross_tuning_filter"
DEFAULT_BARS_TO_ZERO = 1.0
VALUE_UNAVAILABLE = "value_profile_unavailable"
ENTRY_START = 30 * mes_orb.MINUTE
ENTRY_CUTOFF = 120 * mes_orb.MINUTE
LIQUIDATION = 150 * mes_orb.MINUTE
FULL_SESSION_CUTOFF = 360 * mes_orb.MINUTE
FULL_SESSION_LIQUIDATION = 385 * mes_orb.MINUTE
VALUE_FIELDS = ["profile_available_utc", "profile_last_bar_start_utc", "profile_vah", "profile_val",
                "signal_high", "signal_low"]
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
INDICATOR_COLUMNS = ["ema_fast", "ema_slow", "macd", "signal", "histogram", "histogram_state", "atr", "cross"]
SIGNAL_FIELDS = [
    "signal_utc", "indicator_open_utc", "direction", "signal_close", "macd", "signal", "histogram",
    "histogram_state", "atr", "stop_distance", "estimated_risk_points", "effective_risk_points", "stop",
    "target", "status", "publisher_id", "instrument_id", "contract_symbol",
]
TRADE_FIELDS = mes_fvab.TRADE_FIELDS + [
    "indicator_open_utc", "atr", "mfe_points", "mae_points", "mfe_r", "mae_r", "duration_minutes",
    "exit_signal_utc",
]


def complete_bars(minutes, opening, timeframe):
    """Label a bar by the instant its last source minute is complete."""
    if not 1 <= timeframe <= 390:
        raise ValueError("Indicator timeframe must be between 1 and 390 minutes")
    grouping = minutes.resample(f"{timeframe}min", origin=opening, closed="left", label="right")
    aggregated = grouping.agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
    complete = grouping.size().eq(timeframe) & (aggregated.index > opening)
    complete &= aggregated.index <= opening + 390 * mes_orb.MINUTE
    return aggregated.loc[complete]


def histogram_states(histogram):
    previous = histogram.shift()
    positive = histogram.gt(0)
    rising, falling = histogram.gt(previous), histogram.lt(previous)
    states = np.select(
        [positive & rising, positive & falling, histogram.le(0) & falling, histogram.le(0) & rising],
        ["AQUA", "BLUE", "RED", "MAROON"], default="YELLOW",
    )
    return pd.Series(states, index=histogram.index).where(histogram.notna())


def indicators(bars):
    """Compute one uninterrupted single-contract segment of closed bars."""
    fast = bars.close.ewm(span=12, adjust=False).mean()
    slow = bars.close.ewm(span=26, adjust=False).mean()
    macd = fast - slow
    signal = macd.rolling(9).mean()
    hist = macd - signal
    previous = hist.shift()
    cross = (hist.gt(0) & previous.le(0)).astype(int) - (hist.lt(0) & previous.ge(0)).astype(int)

    close = bars.close.shift()
    true_range = pd.concat([bars.high - bars.low, (bars.high - close).abs(), (bars.low - close).abs()],
                           axis=1).max(axis=1)
    atr = pd.Series(np.nan, index=bars.index)
    if len(true_range) >= 14:
        seed = true_range.iloc[13:].copy()
        seed.iloc[0] = true_range.iloc[:14].mean()
        atr.loc[seed.index] = seed.ewm(alpha=1 / 14, adjust=False).mean()
    return bars.assign(ema_fast=fast, ema_slow=slow, macd=macd, signal=signal, histogram=hist,
                       histogram_state=histogram_states(hist), atr=atr, cross=cross)


@dataclass
class Prepared:
    sessions: list
    windows: dict
    indicator: pd.DataFrame
    execution_duration: pd.Timedelta = mes_orb.MINUTE


def prepare(bars, warmup, start, end, timeframe, degraded_dates=(), *, execution_minutes=1,
            require_indicator_liquidation=False):
    """Validate and label exchange sessions without carrying a price across rolls or gaps."""
    widths = timeframe * mes_orb.MINUTE
    if not 1 <= timeframe <= 390:
        raise ValueError("Indicator timeframe must be between 1 and 390 minutes")
    if execution_minutes != 1 and (execution_minutes != 5 or timeframe != 5):
        raise ValueError("Five-minute execution requires a five-minute indicator")
    execution_duration = execution_minutes * mes_orb.MINUTE
    clock = bars.bar_start_ny.dt.hour * 60 + bars.bar_start_ny.dt.minute
    regular = bars.loc[clock.between(570, 959)]
    by_date = {key: frame for key, frame in regular.groupby(regular.bar_start_ny.dt.date, sort=True)}
    sessions, windows, completed = [], {}, []
    contract, tail_complete, segment = None, False, 0
    for day, opening, issue in mes_fvab.calendar_sessions(warmup, end):
        day = day.date()
        info = {"date": day.isoformat(), "bars": 0}
        frame = by_date.get(day)
        if issue is None:
            if info["date"] in degraded_dates:
                issue = "provider_degraded"
            elif frame is None:
                issue = "no_mes_bars"
            elif frame[["publisher_id", "instrument_id"]].drop_duplicates().shape[0] != 1:
                issue = "intraday_rollover"
            else:
                try:
                    minutes, identity = mes_orb.prepare_minutes(frame.drop(columns="contract_changed", errors="ignore"))
                except ValueError:
                    issue = "invalid_ohlcv_or_identity"
                else:
                    if minutes.index[-1] < opening + 150 * mes_orb.MINUTE:
                        issue = "no_same_session_liquidation"
        if frame is not None:
            info["bars"] = len(frame)
        if issue is None:
            info.update(identity)
            htf = complete_bars(minutes, opening, timeframe)
            current = identity["publisher_id"], identity["instrument_id"]
            if htf.empty:
                issue = "no_complete_indicator_bars"
            elif ((execution_minutes > 1 or require_indicator_liquidation)
                  and htf.index[-1] - widths < opening + 150 * mes_orb.MINUTE):
                issue = "no_same_session_liquidation"
            else:
                start_new = not (current == contract and tail_complete and htf.index[0] == opening + widths)
                breaks = htf.index.to_series().diff().ne(widths)
                breaks.iloc[0] = start_new
                ids = segment + breaks.cumsum()
                segment = int(ids.iloc[-1])
                completed.append(htf.assign(session=info["date"], segment=ids, **identity,
                                            bar_open_utc=htf.index - widths))
                tail_complete = htf.index[-1] == opening + (390 // timeframe) * widths
                contract = current
                if day >= start:
                    execution_bars = minutes if execution_minutes == 1 else htf.set_axis(htf.index - widths)
                    windows[info["date"]] = opening, execution_bars, identity
        if issue and issue not in {"weekend", "equity_holiday"}:
            tail_complete = False
        if day >= start:
            sessions.append(info | {"issue": issue})
    if completed:
        frames = pd.concat(completed).rename_axis("available_utc")
        output = pd.concat([indicators(group) for _, group in frames.groupby("segment", sort=False)])
    else:
        output = pd.DataFrame(columns=[*PRICE_COLUMNS, *INDICATOR_COLUMNS, "session", "segment", "bar_open_utc",
                                       "publisher_id", "instrument_id", "contract_symbol"])
        output.index = pd.DatetimeIndex([], tz="UTC", name="available_utc")
    return Prepared(sessions, windows, output, execution_duration)


class Policy:
    observe_minutes = True
    max_entry_risk_points = 12.0
    stop_atr_multiple = 1.5

    def __init__(self, opening, crosses, colored, *, zero_line=False,
                 entry_cutoff=ENTRY_CUTOFF, liquidation=LIQUIDATION):
        self.opening = opening
        self.entry_cutoff = opening + entry_cutoff
        self.liquidation_time = opening + liquidation
        self.crosses = {stamp: bar for stamp, bar in zip(crosses.index, crosses.itertuples(index=False), strict=True)}
        self.entry_bars = self.crosses
        self.colored = colored
        self.zero_line = zero_line
        self.mfe = self.mae = 0.0

    def update_profile(self, stamp):
        """The strategy consumes precomputed, timestamp-gated MACD bars."""

    def close(self):
        """This policy maintains no pending setup across bars."""

    def observe(self, stamp, bar):
        cross = self.entry_bars.get(stamp)
        if cross is None or not self.in_entry_window(stamp):
            return None
        return self.proposal(stamp, cross)

    def in_entry_window(self, stamp):
        return self.opening + ENTRY_START <= stamp <= self.entry_cutoff

    @staticmethod
    def proposal(stamp, cross):
        return {
            "signal_utc": stamp, "breakout_utc": stamp, "indicator_open_utc": cross.bar_open_utc,
            "direction": cross.cross, "signal_close": cross.close, "macd": cross.macd, "signal": cross.signal,
            "histogram": cross.histogram, "histogram_state": cross.histogram_state, "atr": cross.atr,
        }

    def request(self, signal, assumptions):
        side = signal["direction"]
        if self.zero_line and side * signal["macd"] <= 0:
            return ZERO_FILTER
        needed = "AQUA" if side == 1 else "RED"
        if self.colored and signal["histogram_state"] != needed:
            return "histogram_filter"
        if pd.isna(signal["atr"]):
            return "atr_warmup"
        distance = ceil(self.stop_atr_multiple * signal["atr"] / mes_orb.TICK) * mes_orb.TICK
        signal.update(stop_distance=distance, estimated_risk_points=distance)
        return "authorized" if 2 <= distance <= self.max_entry_risk_points else "entry_risk"

    def missing_entry(self, signal):
        return "missing_entry_bar"

    def authorize(self, signal, stamp, opening, assumptions):
        if stamp != signal["signal_utc"]:
            return None, self.missing_entry(signal)
        side, distance = signal["direction"], signal["stop_distance"]
        entry = opening + side * assumptions.slippage_ticks * mes_orb.TICK
        stop, target = entry - side * distance, entry + side * 2 * distance
        signal.update(stop=stop, target=target, effective_risk_points=abs(entry - stop))
        self.mfe = self.mae = 0.0
        return mes_orb.Position(side, stamp, entry, stop, target), "filled"

    def exit_intent(self, position, available):
        cross = self.crosses.get(available)
        if cross is not None and cross.cross == -position.direction and available < self.liquidation_time:
            return {"reason": CROSS_EXIT, "available": available}
        return None

    def protection(self, position):
        return position

    def observe_execution(self, position, stamp, bar, event):
        # A terminal minute can identify its opening and trigger. The remaining extremes are unordered.
        prices = [] if stamp == position.entered_at else [bar.open]
        prices.extend((event[0],) if event else (bar.high, bar.low))
        for price in prices:
            change = position.direction * (price - position.entry)
            self.mfe, self.mae = max(self.mfe, change), max(self.mae, -change)

    def trade_details(self, trade, signal, intent):
        risk = signal["effective_risk_points"]
        return dict(indicator_open_utc=signal["indicator_open_utc"], atr=signal["atr"],
                    mfe_points=self.mfe, mae_points=self.mae, mfe_r=self.mfe / risk, mae_r=self.mae / risk,
                    duration_minutes=(trade["exit_utc"] - trade["entry_utc"]) / mes_orb.MINUTE,
                    exit_signal_utc=intent["available"] if intent else None)


def momentum_confirmations(indicator, duration):
    histogram = indicator.histogram
    previous, earlier = histogram.shift(), histogram.shift(2)
    adjacent = (indicator.index.to_series().diff().eq(duration)
                & indicator.segment.eq(indicator.segment.shift()))
    long = histogram.gt(0) & histogram.lt(previous) & previous.lt(earlier)
    short = histogram.lt(0) & histogram.gt(previous) & previous.gt(earlier)
    direction = long.astype(int) - short.astype(int)
    return direction.loc[adjacent & adjacent.shift(fill_value=False) & direction.ne(0)].to_dict()


class MomentumExitPolicy(Policy):
    def __init__(self, opening, crosses, confirmations, duration):
        super().__init__(opening, crosses, False)
        self.confirmations = confirmations
        self.duration = duration
        self.armed_at = None

    def observe_execution(self, position, stamp, bar, event):
        super().observe_execution(position, stamp, bar, event)
        risk = abs(position.entry - position.stop)
        if self.armed_at is None and self.mfe >= risk:
            reached_at_open = position.direction * (bar.open - position.entry) >= risk
            available = event[1] if event else stamp + self.duration
            self.armed_at = stamp if reached_at_open else available

    def exit_intent(self, position, available):
        original = super().exit_intent(position, available)
        if original:
            return original
        if (self.armed_at is not None and self.armed_at <= available < self.liquidation_time
                and self.confirmations.get(available) == position.direction):
            return {"reason": MOMENTUM_EXIT, "available": available, "preserve_open_protection": True}
        return None

    def trade_details(self, trade, signal, intent):
        details = super().trade_details(trade, signal, intent)
        details["momentum_armed_utc"] = self.armed_at
        details["momentum_signal_utc"] = intent["available"] if intent and intent["reason"] == MOMENTUM_EXIT else None
        return details


class ValueEntryPolicy(Policy):
    def __init__(self, opening, crosses, bars, duration, *, entry_cutoff=ENTRY_CUTOFF, liquidation=LIQUIDATION):
        super().__init__(opening, crosses, False, entry_cutoff=entry_cutoff, liquidation=liquidation)
        self.bars = bars
        self.duration = duration

    def evaluate_value(self, signal):
        cross = self.entry_bars[signal["signal_utc"]]
        signal.update(signal_high=cross.high, signal_low=cross.low)
        boundary = cross.bar_open_utc
        last = boundary - self.duration
        history = self.bars.loc[self.opening:last]
        expected = (boundary - self.opening) // self.duration
        if len(history) != expected or history.volume.sum() <= 0:
            return VALUE_UNAVAILABLE

        profile = build_profile(history)
        vah, val = profile.vah * mes_orb.TICK, profile.val * mes_orb.TICK
        signal.update(profile_available_utc=boundary, profile_last_bar_start_utc=last,
                      profile_vah=vah, profile_val=val)
        return None if self.cross_matches(cross, signal["direction"], vah, val) else self.rejection_reason

    rejection_reason = VALUE_FILTER

    @staticmethod
    def cross_matches(cross, direction, vah, val):
        return cross.high >= vah if direction == 1 else cross.low <= val

    def request(self, signal, assumptions):
        return self.evaluate_value(signal) or super().request(signal, assumptions)

    def trade_details(self, trade, signal, intent):
        return super().trade_details(trade, signal, intent) | {key: signal[key] for key in VALUE_FIELDS}


class ValueBreakoutPolicy(ValueEntryPolicy):
    rejection_reason = BREAKOUT_FILTER

    @staticmethod
    def cross_matches(cross, direction, vah, val):
        return cross.close > vah if direction == 1 else cross.close < val


def reversal_entry_bars(indicator, duration, max_bars_to_zero):
    histogram = indicator.histogram
    increase = histogram.diff()
    adjacent = (indicator.index.to_series().diff().eq(duration)
                & indicator.segment.eq(indicator.segment.shift()))
    long = adjacent & histogram.lt(0) & increase.gt(0) & indicator.close.gt(indicator.open)
    short = adjacent & indicator.close.lt(indicator.open)
    if max_bars_to_zero is None:
        short &= histogram.gt(0) & increase.lt(0)
    else:
        long &= (-histogram).le(max_bars_to_zero * increase)
        recent_bearish_cross = indicator.cross.eq(-1) | indicator.cross.shift().eq(-1)
        short &= histogram.lt(0) & recent_bearish_cross
    direction = long.astype(int) - short.astype(int)
    candidates = direction.ne(0)
    return indicator.loc[candidates].assign(cross=direction.loc[candidates])


class ValueReversalPolicy(ValueEntryPolicy):
    rejection_reason = REVERSAL_FILTER

    def __init__(self, opening, crosses, bars, duration, entry_bars):
        super().__init__(opening, crosses, bars, duration, entry_cutoff=FULL_SESSION_CUTOFF,
                         liquidation=FULL_SESSION_LIQUIDATION)
        self.entry_bars = dict(zip(entry_bars.index, entry_bars.itertuples(index=False), strict=True))

    @staticmethod
    def cross_matches(cross, direction, vah, val):
        return cross.low <= val if direction == 1 else cross.high >= vah


class ValuePreCrossReversalPolicy(ValueReversalPolicy):
    rejection_reason = PRE_CROSS_REVERSAL_FILTER

    @staticmethod
    def cross_matches(cross, direction, vah, val):
        return cross.low < val if direction == 1 else cross.high > vah


@dataclass(frozen=True)
class PreCrossTuning:
    penetration_atr: float = 0.
    histogram_retracement: float = 0.
    target_r: float = 2.
    breakeven_r: float | None = None


class TunedPreCrossReversalPolicy(ValuePreCrossReversalPolicy):
    def __init__(self, opening, crosses, bars, duration, entry_bars, tuning):
        super().__init__(opening, crosses, bars, duration, entry_bars)
        self.tuning = tuning
        self.activation = self.trigger_close = None

    def request(self, signal, assumptions):
        status = super().request(signal, assumptions)
        if status != "authorized":
            return status
        penetration = (signal["profile_val"] - signal["signal_low"] if signal["direction"] == 1
                       else signal["signal_high"] - signal["profile_vah"])
        candidate = self.entry_bars[signal["signal_utc"]]
        if (penetration < self.tuning.penetration_atr * signal["atr"]
                or candidate.histogram_retracement < self.tuning.histogram_retracement):
            return PRE_CROSS_TUNING_FILTER
        return status

    def authorize(self, signal, stamp, opening, assumptions):
        position, status = super().authorize(signal, stamp, opening, assumptions)
        if position is not None:
            self.activation = self.trigger_close = None
            risk = signal["effective_risk_points"]
            distance = ceil(self.tuning.target_r * risk / mes_orb.TICK) * mes_orb.TICK
            signal["target"] = position.entry + position.direction * distance
            position = replace(position, target=signal["target"])
        return position, status

    def observe_execution(self, position, stamp, bar, event):
        super().observe_execution(position, stamp, bar, event)
        available = stamp + self.duration
        if (self.tuning.breakeven_r is not None and self.activation is None and event is None
                and available < self.liquidation_time
                and position.direction * (bar.close - position.entry)
                >= self.tuning.breakeven_r * abs(position.entry - position.stop)):
            self.activation, self.trigger_close = available, bar.close

    def protection(self, position):
        return replace(position, stop=position.entry) if self.activation is not None else position

    def trade_details(self, trade, signal, intent):
        details = super().trade_details(trade, signal, intent)
        details.update(entry_stop_active_utc=self.activation, entry_stop_trigger_close=self.trigger_close,
                       active_stop_at_exit=trade["entry"] if self.activation is not None else trade["stop"])
        if trade["reason"] == "trailing_stop":
            details["reason"] = ENTRY_PRICE_STOP
        return details


def single_bar_momentum_confirmations(indicator, duration):
    histogram = indicator.histogram
    previous = histogram.shift()
    adjacent = (indicator.index.to_series().diff().eq(duration)
                & indicator.segment.eq(indicator.segment.shift()))
    direction = histogram.lt(previous).astype(int) - histogram.gt(previous).astype(int)
    return direction.loc[adjacent & direction.ne(0)].to_dict()


class ValueBreakoutMomentumPolicy(ValueBreakoutPolicy):
    def __init__(self, opening, crosses, bars, duration, confirmations):
        super().__init__(opening, crosses, bars, duration)
        self.confirmations = confirmations

    def exit_intent(self, position, available):
        original = super().exit_intent(position, available)
        if original:
            return original
        if (position.entered_at < available < self.liquidation_time
                and self.confirmations.get(available) == position.direction):
            return {"reason": MOMENTUM_EXIT, "available": available, "preserve_open_protection": True}
        return None

    def trade_details(self, trade, signal, intent):
        details = super().trade_details(trade, signal, intent)
        details["momentum_armed_utc"] = trade["entry_utc"]
        details["momentum_signal_utc"] = intent["available"] if intent and intent["reason"] == MOMENTUM_EXIT else None
        return details


class ValueBreakoutEntryStopPolicy(ValueBreakoutPolicy):
    def __init__(self, opening, crosses, bars, duration, *, on_touch=False):
        super().__init__(opening, crosses, bars, duration)
        self.on_touch = on_touch
        self.activation = None
        self.trigger_close = None
        self.trigger_price = None

    def observe_execution(self, position, stamp, bar, event):
        super().observe_execution(position, stamp, bar, event)
        available = stamp + self.duration
        risk = abs(position.entry - position.stop)
        trigger_price = bar.close
        if self.on_touch:
            trigger_price = bar.high if position.direction == 1 else bar.low
        if (event is None and self.activation is None and available < self.liquidation_time
                and position.direction * (trigger_price - position.entry) >= risk):
            self.activation = available
            self.trigger_close = bar.close
            self.trigger_price = trigger_price

    def protection(self, position):
        return replace(position, stop=position.entry) if self.activation is not None else position

    def trade_details(self, trade, signal, intent):
        details = super().trade_details(trade, signal, intent)
        details.update(entry_stop_active_utc=self.activation, entry_stop_trigger_close=self.trigger_close,
                       active_stop_at_exit=trade["entry"] if self.activation is not None else trade["stop"])
        if self.on_touch:
            details[ENTRY_STOP_TRIGGER_PRICE] = self.trigger_price
        if trade["reason"] == "trailing_stop":
            details["reason"] = ENTRY_PRICE_STOP
        return details


def replay(prepared, start, assumptions, *, colored, zero_line=False, momentum_exit=False, value_area=False,
           audit_value_profile_minutes=None, value_breakout=False, breakout_momentum=False, breakout_entry_stop=False,
           entry_stop_on_touch=False, breakout_multi_entry=False, full_regular_session=False, reversal_max_bars=None,
           pre_cross_reversal=False, pre_cross_tuning=None):
    """Feed the prepared sessions into the shared execution loop."""
    breakout_entry_stop = breakout_entry_stop or entry_stop_on_touch
    if breakout_multi_entry and (not value_breakout or breakout_entry_stop or breakout_momentum or momentum_exit):
        raise ValueError("Multiple entries require the original VALUE BREAKOUT exit policy")
    if full_regular_session and (not breakout_multi_entry or prepared.execution_duration != 5 * mes_orb.MINUTE
                                 or audit_value_profile_minutes is not None):
        raise ValueError("La sesión ampliada requiere VALUE BREAKOUT MULTI-ENTRY de 5 minutos")
    if reversal_max_bars is not None and (not full_regular_session or not isfinite(reversal_max_bars) or reversal_max_bars <= 0):
        raise ValueError("La reversión requiere la sesión ampliada y una proximidad positiva y finita")
    if pre_cross_reversal and (not full_regular_session or reversal_max_bars is not None):
        raise ValueError("La reversión anticipada requiere la sesión ampliada y se ejecuta sin umbral de proximidad")
    if pre_cross_tuning is not None and not pre_cross_reversal:
        raise ValueError("La calibración exige VALUE-REVERSAL-PRE-CROSS")
    uses_value_profile = value_area or value_breakout or breakout_momentum or breakout_entry_stop
    if audit_value_profile_minutes is not None and not uses_value_profile:
        raise ValueError("Audit profile bars require the VALUE policy")
    if ((breakout_momentum or breakout_entry_stop)
            and (prepared.execution_duration != 5 * mes_orb.MINUTE or audit_value_profile_minutes is not None)):
        raise ValueError("VALUE BREAKOUT protection variants require five-minute execution and profile bars")
    initial = cash = assumptions.initial_equity
    signals, trades = [], []
    marks = [dict(timestamp_utc=pd.Timestamp(start, tz=mes_orb.NY).tz_convert("UTC"),
                  equity_usd=initial, realized_net_usd=0)]
    counts = Counter()
    crosses_by_day = {day: group for day, group in prepared.indicator.loc[
        prepared.indicator.cross.ne(0)
    ].groupby("session", sort=False)}
    if reversal_max_bars is not None or pre_cross_reversal:
        candidates = reversal_entry_bars(prepared.indicator, prepared.execution_duration, reversal_max_bars)
        if pre_cross_tuning is not None:
            hist = prepared.indicator.histogram
            retracement = hist.diff().abs() / hist.shift().abs()
            candidates = candidates.assign(histogram_retracement=retracement.reindex(candidates.index))
        entries_by_day = dict(iter(candidates.groupby("session", sort=False)))
        reversal_policy = ValuePreCrossReversalPolicy if pre_cross_reversal else ValueReversalPolicy
    confirmations = momentum_confirmations(prepared.indicator, prepared.execution_duration) if momentum_exit else None
    if breakout_momentum:
        confirmations = single_bar_momentum_confirmations(prepared.indicator, prepared.execution_duration)
    if audit_value_profile_minutes is not None:
        profile_duration = audit_value_profile_minutes * mes_orb.MINUTE
        profiles = {day: rows for day, rows in prepared.indicator.groupby("session", sort=False)}
    for day, (opening, bars, identity) in prepared.windows.items():
        crosses = crosses_by_day.get(day)
        if crosses is None:
            crosses = prepared.indicator.iloc[:0]
        if full_regular_session:
            if reversal_max_bars is None and not pre_cross_reversal:
                policy = ValueBreakoutPolicy(opening, crosses, bars, prepared.execution_duration,
                                             entry_cutoff=FULL_SESSION_CUTOFF, liquidation=FULL_SESSION_LIQUIDATION)
            else:
                entries = entries_by_day.get(day, candidates.iloc[:0])
                if pre_cross_tuning is None:
                    policy = reversal_policy(opening, crosses, bars, prepared.execution_duration, entries)
                else:
                    policy = TunedPreCrossReversalPolicy(opening, crosses, bars, prepared.execution_duration,
                                                       entries, pre_cross_tuning)
            if policy.liquidation_time not in bars.index:
                raise ValueError(f"Falta la vela de liquidación de las 15:55 NY para {day}")
        elif momentum_exit:
            policy = MomentumExitPolicy(opening, crosses, confirmations, prepared.execution_duration)
        elif breakout_momentum:
            policy = ValueBreakoutMomentumPolicy(opening, crosses, bars, prepared.execution_duration, confirmations)
        elif breakout_entry_stop:
            policy = ValueBreakoutEntryStopPolicy(opening, crosses, bars, prepared.execution_duration,
                                                  on_touch=entry_stop_on_touch)
        elif uses_value_profile:
            policy_class = ValueBreakoutPolicy if value_breakout else ValueEntryPolicy
            if audit_value_profile_minutes is None:
                policy = policy_class(opening, crosses, bars, prepared.execution_duration)
            else:
                profile_bars = profiles[day].set_index("bar_open_utc")
                policy = policy_class(opening, crosses, profile_bars, profile_duration)
        else:
            policy = Policy(opening, crosses, colored, zero_line=zero_line)
        proposals, fills, points, cash = mes_fvab.simulate_session(
            bars, opening, identity, assumptions, cash, initial, counts,
            policy=policy, bar_duration=prepared.execution_duration, allow_reentry=breakout_multi_entry,
            entry_cutoff=policy.entry_cutoff, liquidation_time=policy.liquidation_time,
        )
        seen = {row["signal_utc"] for row in proposals}
        for stamp, cross in policy.entry_bars.items():
            if stamp not in seen and policy.in_entry_window(stamp):
                status = "session_limit"
                if breakout_multi_entry:
                    occupied = any(trade["entry_utc"] < stamp <= trade["exit_utc"] for trade in fills)
                    status = "position_open" if occupied else "missing_entry_bar"
                signal = policy.proposal(stamp, cross) | identity | {"status": status}
                if audit_value_profile_minutes is not None:
                    policy.evaluate_value(signal)
                proposals.append(signal)
        signals.extend(sorted(proposals, key=lambda row: row["signal_utc"]))
        trades.extend(fills)
        marks.extend(points)
    equity = pd.DataFrame(marks)
    peak = equity.equity_usd.cummax()
    equity["drawdown_usd"] = peak - equity.equity_usd
    equity["drawdown_pct"] = 100 * equity.drawdown_usd / peak
    signal_fields, trade_fields = SIGNAL_FIELDS, TRADE_FIELDS
    if uses_value_profile:
        signal_fields = SIGNAL_FIELDS + VALUE_FIELDS
        trade_fields = TRADE_FIELDS + VALUE_FIELDS
    if momentum_exit or breakout_momentum:
        trade_fields = trade_fields + MOMENTUM_TRADE_FIELDS
    if breakout_entry_stop or pre_cross_tuning is not None:
        trade_fields = trade_fields + ENTRY_STOP_FIELDS
    if entry_stop_on_touch:
        trade_fields = trade_fields + [ENTRY_STOP_TRIGGER_PRICE]
    return pd.DataFrame(signals, columns=signal_fields), pd.DataFrame(trades, columns=trade_fields), equity
