"""Single-contract MES ORB reference experiment using closed minute bars."""

from dataclasses import dataclass
from math import ceil, floor, isfinite

import pandas as pd

NY = "America/New_York"
MINUTE = pd.Timedelta(minutes=1)
TICK = 0.25
MULTIPLIER = 5


@dataclass(frozen=True)
class Assumptions:
    commission_per_side: float
    slippage_ticks: int = 1
    contracts: int = 1
    initial_equity: float = 100_000
    max_trade_risk: float = 150
    max_daily_loss: float = 200

    def __post_init__(self):
        if type(self.contracts) is not int or self.contracts < 1:
            raise ValueError("contracts must be a positive integer")
        if type(self.slippage_ticks) is not int or self.slippage_ticks < 0:
            raise ValueError("slippage_ticks must be a non-negative integer")
        for value in (self.initial_equity, self.max_trade_risk, self.max_daily_loss):
            if not isfinite(value) or value <= 0:
                raise ValueError("Equity and risk limits must be finite and positive")
        if not isfinite(self.commission_per_side) or self.commission_per_side < 0:
            raise ValueError("commission_per_side must be finite and non-negative")


@dataclass(frozen=True)
class Position:
    direction: int
    entered_at: pd.Timestamp
    entry: float
    stop: float
    target: float


def prepare_minutes(bars):
    """Validate the single-contract and minute-data assumptions before simulation."""
    fields = ["bar_start_utc", "publisher_id", "instrument_id", "open", "high", "low", "close", "volume"]
    if bars.empty or not set(fields).issubset(bars) or bars[fields].isna().any().any():
        raise ValueError("Empty or incomplete MES bars, including contract identity or OHLCV")
    identity = bars[["publisher_id", "instrument_id"]]
    if (identity <= 0).any().any() or identity.mod(1).ne(0).any().any():
        raise ValueError("Invalid publisher_id or instrument_id")
    symbols = bars["contract_symbol"].dropna().unique() if "contract_symbol" in bars else []
    changed = bars["contract_changed"].fillna(False).any() if "contract_changed" in bars else False
    if len(identity.drop_duplicates()) != 1 or len(symbols) > 1 or changed:
        raise ValueError("Contract change detected; select a single-contract interval")
    minutes = bars.set_index("bar_start_utc").sort_index()
    index = minutes.index
    if not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC":
        raise ValueError("bar_start_utc must contain timezone-aware UTC timestamps")
    if index.has_duplicates or not index.equals(index.floor("min")):
        raise ValueError("Expected unique minute-aligned bars")
    prices = minutes[["open", "high", "low", "close"]]
    if (
        not prices.map(isfinite).all().all() or prices.le(0).any().any()
        or prices.mod(TICK).ne(0).any().any()
        or prices["low"].ne(prices.min(axis=1)).any()
        or prices["high"].ne(prices.max(axis=1)).any()
        or not minutes["volume"].map(isfinite).all() or minutes["volume"].le(0).any()
        or minutes["volume"].mod(1).ne(0).any()
    ):
        raise ValueError("Invalid MES OHLCV")
    return minutes, {
        "publisher_id": int(identity.iloc[0]["publisher_id"]),
        "instrument_id": int(identity.iloc[0]["instrument_id"]),
        "contract_symbol": str(symbols[0]) if len(symbols) else None,
    }


def five_minute_bars(minutes):
    """Aggregate complete, aligned windows and label by their closing instant."""
    grouped = minutes.resample("5min", closed="left", label="right")
    aggregated = grouped.agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
    return aggregated.loc[grouped.size().eq(5)]


def opening_range(minutes, session_start, *, window_minutes=15, bar_minutes=1):
    """Compute the range from an exact sequence of complete, open-labeled bars."""
    end = session_start + window_minutes * MINUTE
    window = minutes.loc[(minutes.index >= session_start) & (minutes.index < end)]
    expected = pd.date_range(session_start, end, freq=bar_minutes * MINUTE, inclusive="left")
    if not window.index.equals(expected) or window.high.max() <= window.low.min():
        return None
    return float(window.low.min()), float(window.high.max())


def breakout_signals(minutes, session_start):
    bounds = opening_range(minutes, session_start)
    if bounds is None:
        return []
    low, high = bounds
    end = session_start + 15 * MINUTE
    cutoff = session_start + 120 * MINUTE
    candidates = five_minute_bars(minutes.loc[(minutes.index >= end) & (minutes.index < cutoff)])
    return [
        dict(signal_utc=stamp, direction=1 if bar.close > high else -1, signal_close=bar.close,
             range_low=low, range_high=high)
        for stamp, bar in candidates.iterrows()
        if end < stamp < cutoff and (bar.close > high or bar.close < low)
    ]


def _open_position(signal, stamp, open_price, assumptions):
    direction = signal["direction"]
    stop = signal["range_low"] if direction == 1 else signal["range_high"]
    offset = assumptions.slippage_ticks * TICK
    entry = open_price + direction * offset
    risk_at_signal = direction * (signal["signal_close"] + direction * offset - stop)
    risk_at_fill = direction * (entry - stop)
    multiplier = MULTIPLIER * assumptions.contracts
    if risk_at_signal * multiplier > assumptions.max_trade_risk:
        return None, "signal_risk"
    if risk_at_fill <= 0 or risk_at_fill * multiplier > assumptions.max_trade_risk:
        return None, "entry_risk"
    if max(risk_at_signal, risk_at_fill) * multiplier >= assumptions.max_daily_loss:
        return None, "daily_risk_budget"
    target = (entry + direction * 1.5 * risk_at_fill) / TICK
    target = (ceil(target) if direction == 1 else floor(target)) * TICK
    return Position(direction, stamp, entry, stop, target), "filled"


def _stop_reference(position, bar):
    if position.direction == 1 and bar.low <= position.stop:
        return min(position.stop, bar.open)
    if position.direction == -1 and bar.high >= position.stop:
        return max(position.stop, bar.open)
    return None


def _trade(position, reference, exit_stamp, reason, assumptions):
    exit_price = reference - position.direction * TICK * assumptions.slippage_ticks
    quantity = assumptions.contracts
    gross = position.direction * (exit_price - position.entry) * MULTIPLIER * quantity
    fees = 2 * assumptions.commission_per_side * quantity
    return dict(
        entry_utc=position.entered_at, exit_utc=exit_stamp, direction=position.direction,
        contracts=quantity, entry=position.entry, exit=exit_price, stop=position.stop,
        target=position.target, reason=reason, gross_usd=gross, fees_usd=fees,
        net_usd=gross - fees, slippage_usd=2 * assumptions.slippage_ticks * TICK * MULTIPLIER * quantity,
    )


SIGNAL_COLUMNS = [
    "signal_utc", "direction", "signal_close", "range_low", "range_high", "status",
    "publisher_id", "instrument_id", "contract_symbol",
]
TRADE_COLUMNS = [
    "signal_utc", "entry_utc", "exit_utc", "direction", "contracts", "entry", "exit", "stop",
    "target", "reason", "gross_usd", "fees_usd", "net_usd", "slippage_usd", "publisher_id",
    "instrument_id", "contract_symbol",
]


def simulate(bars, assumptions):
    """Run the fixed ORB hypothesis on observed New York weekday sessions."""
    minutes, identity = prepare_minutes(bars)
    signals, trades, diagnostics = [], [], []
    cash = assumptions.initial_equity
    equity = [dict(timestamp_utc=minutes.index[0], equity_usd=cash, realized_net_usd=0.0)]
    for day, observed in minutes.groupby(minutes.index.tz_convert(NY).normalize()):
        if day.day_of_week >= 5:
            continue
        session_start = (day + pd.Timedelta(hours=9, minutes=30)).tz_convert("UTC")
        scheduled_exit = session_start + pd.Timedelta(hours=6, minutes=25)
        session = observed.loc[session_start:scheduled_exit]
        if opening_range(session, session_start) is None:
            diagnostics.append(dict(date=str(day.date()), issue="missing_or_flat_opening_range"))
        missing = len(pd.date_range(session_start, scheduled_exit, freq="min").difference(session.index))
        if missing:
            diagnostics.append(dict(date=str(day.date()), issue="absent_session_minutes", minutes=missing))
        candidates = {item["signal_utc"]: item | identity for item in breakout_signals(session, session_start)}
        for item in candidates.values():
            item["status"] = "missing_entry_bar"
        signals.extend(candidates.values())
        position, previous, pending_exit = None, None, None
        attempted, trade_signal = False, None
        session_equity = cash
        for stamp, bar in zip(session.index, session.itertuples(index=False), strict=True):
            if position and stamp != previous + MINUTE:
                raise ValueError(f"Missing minute with open position before {stamp}")
            previous = stamp
            exit_reference, reason, exit_time = None, None, stamp
            if position and (pending_exit or stamp == scheduled_exit):
                exit_reference, reason = bar.open, pending_exit or "session_close"
            if stamp in candidates:
                signal = candidates[stamp]
                if attempted:
                    signal["status"] = "already_attempted"
                else:
                    position, signal["status"] = _open_position(signal, stamp, bar.open, assumptions)
                    if position:
                        attempted, trade_signal = True, stamp
            if position and exit_reference is None:
                exit_reference = _stop_reference(position, bar)
                if exit_reference is not None:
                    reason = "stop"
                    # OHLC cannot time intraminute touches; record when they become observable.
                    exit_time = stamp if position.direction * (bar.open - position.stop) <= 0 else stamp + MINUTE
            if position and exit_reference is not None:
                trade = _trade(position, exit_reference, exit_time, reason, assumptions)
                trades.append(trade | identity | {"signal_utc": trade_signal})
                cash += trade["net_usd"]
                position, pending_exit = None, None
            mark = cash
            if position:
                mark += (bar.close - position.entry) * position.direction * MULTIPLIER * assumptions.contracts
                mark -= assumptions.commission_per_side * assumptions.contracts
                if session_equity - mark >= assumptions.max_daily_loss:
                    pending_exit = "daily_loss"
                elif position.direction * (bar.close - position.target) >= 0:
                    pending_exit = "target_close"
            equity.append(dict(timestamp_utc=stamp + MINUTE, equity_usd=mark,
                               realized_net_usd=cash - assumptions.initial_equity))
        if position:
            raise ValueError(f"No executable exit before the end of session {day.date()}")
    equity_frame = pd.DataFrame(equity)
    equity_frame["drawdown_usd"] = equity_frame["equity_usd"].cummax() - equity_frame["equity_usd"]
    equity_frame["drawdown_pct"] = 100 * equity_frame["drawdown_usd"] / equity_frame["equity_usd"].cummax()
    return (
        pd.DataFrame(signals, columns=SIGNAL_COLUMNS),
        pd.DataFrame(trades, columns=TRADE_COLUMNS),
        equity_frame,
        diagnostics,
    )
