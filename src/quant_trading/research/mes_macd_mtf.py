"""Closed-bar MACD/SMA and ATR policy for the existing MES minute replay."""

from collections import Counter
from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd

from quant_trading.research import mes_fvab, mes_orb


STRATEGY = "MES-MACD-MTF-001"
BASE = f"{STRATEGY}-BASE"
VERSION = "1.0.0"
CROSS_EXIT = "opposite_macd_cross"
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


def prepare(bars, warmup, start, end, timeframe, degraded_dates=()):
    """Validate and label exchange sessions without carrying a price across rolls or gaps."""
    widths = timeframe * mes_orb.MINUTE
    if not 1 <= timeframe <= 390:
        raise ValueError("Indicator timeframe must be between 1 and 390 minutes")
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
                    windows[info["date"]] = opening, minutes, identity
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
    return Prepared(sessions, windows, output)


class Policy:
    observe_minutes = True

    def __init__(self, opening, crosses, colored):
        self.opening = opening
        self.crosses = {stamp: bar for stamp, bar in zip(crosses.index, crosses.itertuples(index=False), strict=True)}
        self.colored = colored
        self.mfe = self.mae = 0.0

    def update_profile(self, stamp):
        """The strategy consumes precomputed, timestamp-gated MACD bars."""

    def close(self):
        """This policy maintains no pending setup across bars."""

    def observe(self, stamp, bar):
        cross = self.crosses.get(stamp)
        if cross is None or not self.opening + 30 * mes_orb.MINUTE <= stamp <= self.opening + 120 * mes_orb.MINUTE:
            return None
        return self.proposal(stamp, cross)

    @staticmethod
    def proposal(stamp, cross):
        return {
            "signal_utc": stamp, "breakout_utc": stamp, "indicator_open_utc": cross.bar_open_utc,
            "direction": cross.cross, "signal_close": cross.close, "macd": cross.macd, "signal": cross.signal,
            "histogram": cross.histogram, "histogram_state": cross.histogram_state, "atr": cross.atr,
        }

    def request(self, signal, assumptions):
        side = signal["direction"]
        needed = "AQUA" if side == 1 else "RED"
        if self.colored and signal["histogram_state"] != needed:
            return "histogram_filter"
        if pd.isna(signal["atr"]):
            return "atr_warmup"
        distance = ceil(1.5 * signal["atr"] / mes_orb.TICK) * mes_orb.TICK
        signal.update(stop_distance=distance, estimated_risk_points=distance)
        return "authorized" if 2 <= distance <= 12 else "entry_risk"

    def missing_entry(self, signal):
        return "missing_entry_bar"

    def authorize(self, signal, stamp, opening, assumptions):
        if stamp != signal["signal_utc"]:
            return None, self.missing_entry(signal)
        side, distance = signal["direction"], signal["stop_distance"]
        entry = opening + side * assumptions.slippage_ticks * mes_orb.TICK
        stop, target = entry - side * distance, entry + side * 2 * distance
        signal.update(stop=stop, target=target, effective_risk_points=abs(entry - stop))
        return mes_orb.Position(side, stamp, entry, stop, target), "filled"

    def exit_intent(self, position, available):
        cross = self.crosses.get(available)
        if cross is not None and cross.cross == -position.direction and available < self.opening + 150 * mes_orb.MINUTE:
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


def replay(prepared, start, assumptions, *, colored):
    """Feed the prepared sessions into the shared minute execution loop."""
    initial = cash = assumptions.initial_equity
    signals, trades = [], []
    marks = [dict(timestamp_utc=pd.Timestamp(start, tz=mes_orb.NY).tz_convert("UTC"),
                  equity_usd=initial, realized_net_usd=0)]
    counts = Counter()
    crosses_by_day = {day: group for day, group in prepared.indicator.loc[
        prepared.indicator.cross.ne(0)
    ].groupby("session", sort=False)}
    for day, (opening, minutes, identity) in prepared.windows.items():
        crosses = crosses_by_day.get(day)
        if crosses is None:
            crosses = prepared.indicator.iloc[:0]
        policy = Policy(opening, crosses, colored)
        proposals, fills, points, cash = mes_fvab.simulate_session(
            minutes, opening, identity, assumptions, cash, initial, counts, policy=policy,
        )
        seen = {row["signal_utc"] for row in proposals}
        for stamp, cross in policy.crosses.items():
            if stamp not in seen and opening + 30 * mes_orb.MINUTE <= stamp <= opening + 120 * mes_orb.MINUTE:
                proposals.append(policy.proposal(stamp, cross) | identity | {"status": "session_limit"})
        signals.extend(sorted(proposals, key=lambda row: row["signal_utc"]))
        trades.extend(fills)
        marks.extend(points)
    equity = pd.DataFrame(marks)
    peak = equity.equity_usd.cummax()
    equity["drawdown_usd"] = peak - equity.equity_usd
    equity["drawdown_pct"] = 100 * equity.drawdown_usd / peak
    return pd.DataFrame(signals, columns=SIGNAL_FIELDS), pd.DataFrame(trades, columns=TRADE_FIELDS), equity
