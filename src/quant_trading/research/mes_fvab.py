"""MES FVAB-001 signal policy and session orchestration."""

from collections import Counter
from dataclasses import dataclass, replace
from math import ceil, floor

import pandas as pd

from quant_trading.research import mes_orb as engine
from quant_trading.research.volume_profile import AREA_METHOD, PROFILE_METHOD, build_profile

STRATEGY = "MES-FVAB-001"
INVALIDATION_EXIT = "VALUE_AREA_INVALIDATION"
VERSION = "1.0.0"
FIVE = 5 * engine.MINUTE
TICK = engine.TICK
NY = engine.NY


@dataclass
class Setup:
    direction: int
    breakout_utc: pd.Timestamp
    deadline_utc: pd.Timestamp
    extreme: float
    bars: int = 1
    confirmed: bool = False


class Setups:
    """One active episode; crossing latches survive expiration and confirmation."""

    def __init__(self, vah, val, start, cutoff, counts):
        self.vah, self.val, self.start, self.cutoff = vah, val, start, cutoff
        self.counts = counts
        self.active = None
        self.previous = start
        self.beyond = (False, False)

    def close(self):
        if self.active:
            self.counts["expired_setups"] += 1
            self.active = None

    def observe(self, stamp, bar):
        if not self.start + FIVE <= stamp <= self.cutoff:
            self.close()
            return None
        if stamp != self.previous + FIVE:
            self.close()
            # An episode beginning inside an unobserved window cannot be identified.
            self.beyond = (True, True)
            self.counts["incomplete_signal_windows"] += int((stamp - self.previous) / FIVE) - 1
        self.previous = stamp
        above, below = bar.high >= self.vah + 2 * TICK, bar.low <= self.val - 2 * TICK
        was_above, was_below = self.beyond
        self.beyond = above, below
        if above and below:
            self.counts["ambiguous_breakout_bars"] += 1
            self.close()
            return None
        if self.active:
            setup = self.active
            setup.bars += 1
            setup.extreme = min(setup.extreme, bar.low) if setup.direction == 1 else max(setup.extreme, bar.high)
        elif (above and not was_above) or (below and not was_below):
            direction = -1 if above else 1
            extreme = bar.high if above else bar.low
            setup = self.active = Setup(direction, stamp, min(stamp + 3 * FIVE, self.cutoff), extreme)
            self.counts["setups"] += 1
        else:
            return None
        boundary = self.val if setup.direction == 1 else self.vah
        if setup.direction * (bar.close - boundary) >= TICK:
            setup.confirmed = True
            self.active = None
            return dict(
                signal_utc=stamp, breakout_utc=setup.breakout_utc, direction=setup.direction,
                signal_close=float(bar.close), stop=setup.extreme - setup.direction * 2 * TICK,
                setup_bars=setup.bars,
            )
        if stamp >= setup.deadline_utc:
            self.close()
        return None


def authorize(signal, stamp, open_price, assumptions):
    direction, stop = signal["direction"], signal["stop"]
    entry = open_price + direction * assumptions.slippage_ticks * TICK
    risk = direction * (entry - stop)
    if stamp != signal["signal_utc"]:
        return None, "missing_entry_bar"
    if not 4 <= risk <= 16:
        return None, "entry_risk"
    rounded = (entry + direction * 1.5 * risk) / TICK
    target = (ceil(rounded) if direction == 1 else floor(rounded)) * TICK
    return engine.Position(direction, stamp, entry, stop, target), "filled"


def exit_event(position, stamp, bar, noon, missing, *, bar_duration=engine.MINUTE):
    if missing or stamp >= noon:
        return bar.open, stamp, "critical_gap" if missing else "session_close", False
    stop = engine._stop_reference(position, bar)
    target = position.target is not None and (
        bar.high >= position.target if position.direction == 1 else bar.low <= position.target
    )
    if stop is not None:
        when = stamp if position.direction * (bar.open - position.stop) <= 0 else stamp + bar_duration
        return stop, when, "stop", target
    if target:
        return position.target, stamp + bar_duration, "target_touch", False
    return None


def _finish(position, event, assumptions, signal, *, effective_risk=None):
    reference, stamp, reason, ambiguous = event
    # A modeled limit fill respects its price; market and stop exits pay adverse slippage.
    costs = replace(assumptions, slippage_ticks=0) if reason == "target_touch" else assumptions
    result = engine._trade(position, reference, stamp, reason, costs)
    if reason == "target_touch":
        result["slippage_usd"] = assumptions.slippage_ticks * TICK * engine.MULTIPLIER * assumptions.contracts
    risk = abs(position.entry - position.stop) if effective_risk is None else effective_risk
    return result | dict(
        signal_utc=signal["signal_utc"], breakout_utc=signal["breakout_utc"],
        initial_risk_points=risk, initial_risk_usd=risk * engine.MULTIPLIER * assumptions.contracts,
        net_r=result["net_usd"] / (risk * engine.MULTIPLIER * assumptions.contracts) if risk > 0 else None,
        ambiguous_intrabar=ambiguous,
        publisher_id=signal["publisher_id"], instrument_id=signal["instrument_id"],
        contract_symbol=signal["contract_symbol"],
    )


def _invalidation_intent(position, available, closed_price, levels, noon):
    if closed_price is None or not position.entered_at < available < noon:
        return None
    boundary = levels["val"] if position.direction == 1 else levels["vah"]
    if position.direction * (closed_price - boundary) >= 0:
        return None
    return dict(invalidation_bar_start_utc=available - FIVE,
                invalidation_bar_end_utc=available, invalidation_available_utc=available,
                invalidation_requested_utc=available, invalidation_close=float(closed_price))


def _exit_pending_invalidation(position, stamp, opening, noon, reason=INVALIDATION_EXIT):
    if stamp >= noon:
        return opening, stamp, "session_close", False
    if position.direction * (opening - position.stop) <= 0:
        return opening, stamp, "stop", False
    if position.target is not None and position.direction * (opening - position.target) >= 0:
        return position.target, stamp, "target_touch", False
    return opening, stamp, reason, False


def simulate_session(bars, start, levels, assumptions, cash, initial_cash, counts, *,
                     invalidation_exit=False, policy=None, bar_duration=engine.MINUTE, allow_reentry=False,
                     entry_cutoff=None, liquidation_time=None, stop_after_trade=False):
    """Replay orders and protection on open-labeled OHLC bars."""
    cutoff = start + 24 * FIVE if entry_cutoff is None else entry_cutoff
    liquidation = start + 30 * FIVE if liquidation_time is None else liquidation_time
    machine = policy or Setups(levels["vah"], levels["val"], start, cutoff, counts)
    minute_policy = policy if getattr(policy, "observe_minutes", False) else None
    if bar_duration != engine.MINUTE and (not minute_policy or invalidation_exit):
        raise ValueError("This policy requires one-minute execution bars")
    invalidation_closes = (
        engine.five_minute_bars(bars.loc[start:liquidation - engine.MINUTE])["close"].to_dict()
        if invalidation_exit else {}
    )
    if minute_policy:
        candidates = bars.loc[start:cutoff - bar_duration]
        closes = iter(zip(candidates.index + bar_duration, candidates.itertuples(index=False), strict=True))
    else:
        closes = iter(engine.five_minute_bars(
            bars.loc[(bars.index >= start) & (bars.index < cutoff)]
        ).iterrows())
    next_close = next(closes, None)
    signals, trades, equity = [], [], []
    position, signal, previous = None, None, None

    def enter_at_open(stamp, opening):
        nonlocal next_close, signal
        while next_close and next_close[0] <= stamp:
            closed, completed_bar = next_close
            next_close = next(closes, None)
            proposal = machine.observe(closed, completed_bar)
            if proposal is None:
                continue
            signal = proposal | levels
            signals.append(signal)
            if minute_policy:
                signal["status"] = minute_policy.request(signal, assumptions)
                if signal["status"] != "authorized":
                    counts["rejected_entries"] += 1
                    continue
            filled, signal["status"] = (
                policy.authorize(signal, stamp, opening, assumptions)
                if policy else authorize(signal, stamp, opening, assumptions)
            )
            if filled:
                machine.close()
                return filled
            counts["rejected_entries"] += 1
        return None

    def manage_position(stamp, bar):
        nonlocal cash, position
        if position:
            missing = stamp != position.entered_at and stamp != previous + bar_duration
            intent = None
            if invalidation_exit and previous is not None:
                available = previous + bar_duration
                intent = _invalidation_intent(position, available, invalidation_closes.get(available), levels, liquidation)
            if policy and previous is not None and stamp != position.entered_at:
                available = previous + bar_duration
                intent = policy.exit_intent(position, available)
            protected = minute_policy.protection(position) if minute_policy else position
            opening_reason = intent["reason"] if intent and policy else INVALIDATION_EXIT if intent else None
            if minute_policy and missing:
                opening_reason = "critical_gap"
            if intent and intent.get("preserve_open_protection") and not missing:
                stop_at_open = protected.direction * (bar.open - protected.stop) <= 0
                target_at_open = (protected.target is not None
                                  and protected.direction * (bar.open - protected.target) >= 0)
                if stop_at_open or target_at_open:
                    opening_reason = None
            event = (_exit_pending_invalidation(protected, stamp, bar.open, liquidation, opening_reason)
                     if opening_reason else exit_event(protected, stamp, bar, liquidation, missing,
                                                       bar_duration=bar_duration))
            if minute_policy and event and event[2] == "stop" and protected.stop != position.stop:
                event = event[0], event[1], "trailing_stop", event[3]
            if policy:
                policy.observe_execution(position, stamp, bar, event)
            if event:
                trade = _finish(position, event, assumptions, signal, effective_risk=(
                    signal["effective_risk_points"] if minute_policy else None
                ))
                if policy:
                    trade.update(policy.trade_details(trade, signal, intent))
                elif intent:
                    trade.update(intent, invalidation_execution_utc=stamp if event[2] == INVALIDATION_EXIT else None,
                                 invalidation_execution_price=trade["exit"] if event[2] == INVALIDATION_EXIT else None,
                                 invalidation_exit_slippage_ticks=assumptions.slippage_ticks if event[2] == INVALIDATION_EXIT else None)
                trades.append(trade)
                cash += trade["net_usd"]
                position = None
                return event[1] == stamp and not missing
        return False

    for stamp, bar in zip(bars.index, bars.itertuples(index=False), strict=True):
        if policy and previous is not None:
            policy.update_profile(previous + bar_duration)
        if not position and (allow_reentry or not trades):
            position = enter_at_open(stamp, bar.open)
        if stamp > cutoff:
            machine.close()
        had_open_position = position is not None and position.entered_at < stamp
        closed_at_open = manage_position(stamp, bar)
        if allow_reentry and had_open_position:
            # An opening exit frees the slot immediately. An intrabar exit cannot free it at the open.
            if closed_at_open and stamp <= cutoff:
                position = enter_at_open(stamp, bar.open)
                manage_position(stamp, bar)
            while next_close and next_close[0] <= stamp:
                next_close = next(closes, None)
        previous = stamp
        mark = cash
        if position:
            mark += ((bar.close - position.entry) * position.direction * engine.MULTIPLIER
                     - assumptions.commission_per_side) * assumptions.contracts
        if stamp <= liquidation or position or (trades and trades[-1]["exit_utc"] == stamp):
            equity.append(dict(timestamp_utc=stamp + bar_duration, equity_usd=mark,
                               realized_net_usd=cash - initial_cash))
        if (stop_after_trade and trades) or (stamp >= liquidation and not position):
            break
    if (allow_reentry or not trades) and not position:
        while next_close:
            proposal = machine.observe(*next_close)
            if proposal:
                signal = proposal | levels
                status = minute_policy.request(signal, assumptions) if minute_policy else "authorized"
                if status == "authorized":
                    status = policy.missing_entry(signal) if policy else None
                signals.append(signal | {"status": status or "missing_entry_bar"})
                counts["rejected_entries"] += 1
            next_close = next(closes, None)
    machine.close()
    if position:
        raise ValueError(f"No same-session price to liquidate the position from {position.entered_at}")
    return signals, trades, equity, cash


def calendar_sessions(start, end):
    import exchange_calendars as calendars

    dates = pd.date_range(start, end, inclusive="left", freq="D")
    bounds = {"start": dates[0], "end": dates[-1] + pd.Timedelta(days=1)}
    schedule = calendars.get_calendar("XNYS", **bounds).schedule
    futures = calendars.get_calendar("CMES", **bounds).schedule
    for day in dates:
        opening = pd.Timestamp(f"{day.date()} 09:30", tz=NY).tz_convert("UTC")
        if day not in schedule.index:
            yield day, opening, "weekend" if day.day_of_week >= 5 else "equity_holiday"
        elif schedule.at[day, "open"] != opening or schedule.at[day, "close"] != opening + 78 * FIVE:
            yield day, opening, "equity_short_session"
        elif day not in futures.index:
            yield day, opening, "cme_closed"
        elif futures.at[day, "open"] > opening or futures.at[day, "close"] < opening + 78 * FIVE:
            yield day, opening, "cme_short_session"
        else:
            yield day, opening, None


SIGNAL_FIELDS = [
    "signal_utc", "breakout_utc", "direction", "signal_close", "stop", "setup_bars", "status",
    "poc", "vah", "val", "reference_date", "publisher_id", "instrument_id", "contract_symbol",
]
TRADE_FIELDS = engine.TRADE_COLUMNS + ["breakout_utc", "initial_risk_points", "initial_risk_usd", "net_r", "ambiguous_intrabar"]
INVALIDATION_FIELDS = [
    "invalidation_bar_start_utc", "invalidation_bar_end_utc", "invalidation_available_utc",
    "invalidation_requested_utc", "invalidation_execution_utc", "invalidation_close",
    "invalidation_execution_price", "invalidation_exit_slippage_ticks",
]


def simulate(bars, start, end, assumptions, *, degraded_dates=(), invalidation_exit=False, policy_factory=None,
             current_session=False):
    """Carry only the last scheduled full session's profile into the next session."""
    market_time = bars["bar_start_ny"]
    clock = market_time.dt.hour * 60 + market_time.dt.minute
    regular = bars.loc[clock.between(570, 959)]
    grouped = {day: frame for day, frame in regular.groupby(regular["bar_start_ny"].dt.date, sort=True)}
    days = pd.Timestamp(start)
    cash = assumptions.initial_equity
    equity = [dict(timestamp_utc=pd.Timestamp(start, tz=NY).tz_convert("UTC"), equity_usd=cash, realized_net_usd=0.0)]
    signals, trades, sessions, profiles = [], [], [], []
    counts = Counter()
    prior = None
    first_day = min(days.date(), min(grouped, default=days.date()))
    for day, opening, calendar_issue in calendar_sessions(first_day, end):
        date = str(day.date())
        research_day = day >= days
        frame = grouped.get(day.date(), bars.iloc[:0])
        frame = frame.loc[(frame["bar_start_utc"] >= opening) & (frame["bar_start_utc"] < opening + 78 * FIVE)]
        issue = calendar_issue
        info = dict(date=date, bars=len(frame), reference_date=prior["date"] if prior and not current_session else None)
        if issue in {"equity_short_session", "cme_closed", "cme_short_session"}:
            prior = None
        if issue is None:
            if date in degraded_dates:
                issue = "provider_degraded"
            elif frame.empty:
                issue = "no_mes_bars"
            elif frame[["publisher_id", "instrument_id"]].drop_duplicates().shape[0] > 1:
                issue = "intraday_rollover"
            else:
                try:
                    minutes, identity = engine.prepare_minutes(frame.drop(columns="contract_changed", errors="ignore"))
                except ValueError:
                    issue = "invalid_ohlcv_or_identity"
                else:
                    info.update(identity)
                    execution_window = pd.date_range(opening, opening + 30 * FIVE, freq="min")
                    info["missing_execution_minutes"] = len(execution_window.difference(minutes.index))
                    info["missing_profile_minutes"] = 390 - len(minutes)
                    prior_id = (prior["publisher_id"], prior["instrument_id"]) if prior else None
                    identity_pair = identity["publisher_id"], identity["instrument_id"]
                    if current_session and len(pd.date_range(opening, periods=30, freq="min").difference(minutes.index)):
                        issue = "incomplete_current_profile_warmup"
                    elif not current_session and not prior:
                        issue = "no_previous_valid_profile"
                    elif not current_session and prior_id != identity_pair:
                        issue = "reference_contract_mismatch"
                    elif info["missing_execution_minutes"] == len(execution_window):
                        issue = "no_execution_minutes"
                    elif research_day:
                        levels = dict(identity)
                        if not current_session:
                            levels.update({key: prior[key] for key in ("poc", "vah", "val")}, reference_date=prior["date"])
                        policy = policy_factory(minutes, opening, levels, counts) if policy_factory else None
                        signal_rows, trade_rows, marks, cash = simulate_session(
                            minutes, opening, levels, assumptions, cash, assumptions.initial_equity, counts,
                            invalidation_exit=invalidation_exit, policy=policy,
                        )
                        signals.extend(signal_rows)
                        trades.extend(trade_rows)
                        equity.extend(marks)
                    if len(minutes) == 390:
                        profile = build_profile(minutes)
                        prior = dict(date=date, **identity, poc=profile.poc * TICK, vah=profile.vah * TICK,
                                     val=profile.val * TICK, volume=profile.volume, coverage=float(profile.coverage))
                        profiles.append(prior | {"reference_date": info["reference_date"], "valid": True,
                                                 "profile_method": PROFILE_METHOD, "value_area_method": AREA_METHOD})
                    else:
                        prior = None
                        info["profile_issue"] = "incomplete_reference_window"
            if issue in {"provider_degraded", "no_mes_bars", "intraday_rollover", "invalid_ohlcv_or_identity"}:
                prior = None
        if research_day:
            sessions.append(info | {"issue": issue})
        if calendar_issue not in {"weekend", "equity_holiday"} and (not prior or prior["date"] != date):
            profiles.append(info | {"valid": False, "profile_method": PROFILE_METHOD, "value_area_method": AREA_METHOD,
                                    "issue": info.get("profile_issue", issue)})
    series = pd.DataFrame(equity)
    peak = series["equity_usd"].cummax()
    series["drawdown_usd"] = peak - series["equity_usd"]
    series["drawdown_pct"] = 100 * series["drawdown_usd"] / peak
    fields = TRADE_FIELDS + INVALIDATION_FIELDS if invalidation_exit else TRADE_FIELDS
    if policy_factory:
        fields = fields + policy_factory.trade_fields
    signal_fields = SIGNAL_FIELDS + policy_factory.signal_fields if policy_factory else SIGNAL_FIELDS
    return (pd.DataFrame(signals, columns=signal_fields), pd.DataFrame(trades, columns=fields),
            series, pd.DataFrame(profiles), sessions, dict(counts))
