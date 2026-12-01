"""Causal price and regular-session volume profile features for MES LightGBM."""

from collections import Counter

import pandas as pd

from quant_trading.research import mes_orb
from quant_trading.research.volume_profile import AREA_METHOD, PROFILE_METHOD, expand_value_area, uniform_histogram

LEVELS = ["vah", "val", "poc"]
PRICE = ["signal_close"]
DISTANCES = [f"close_minus_{level}" for level in LEVELS]
PRICE_ACTION = ["return_3_atr", "close_location", "volume_relative_6"]
PROFILE_RULES = {
    "session_open_ny": "09:30",
    "bar_minutes": 5,
    "available_at": "signal_bar_open",
    "volume_profile_method": PROFILE_METHOD,
    "value_area_method": AREA_METHOD,
    "value_area_fraction": .70,
    "missing_level": "NaN until positive prior volume or after a gap; retain original observations",
    "distance": "signal close minus the last available level, in points",
}
PRICE_ACTION_RULES = {
    "return_3_atr": "(close - close three bars earlier) / ATR14",
    "close_location": "(close - low) / (high - low) - 0.5",
    "volume_relative_6": "current volume / mean volume of six prior bars",
    "history": "closed five-minute bars within the same session and segment",
    "missing": "NaN for unavailable history or zero denominator",
}


def complete_session_prefix(bars, bar_minutes):
    """Identify bars preceded by uninterrupted coverage from the regular open."""
    day = bars.session.iloc[0]
    opening = pd.Timestamp(f"{day} 09:30", tz=mes_orb.NY).tz_convert("UTC")
    width = bar_minutes * mes_orb.MINUTE
    expected = pd.date_range(opening, periods=len(bars), freq=width)
    aligned = (pd.DatetimeIndex(bars.bar_open_utc) == expected) & (bars.index == expected + width)
    return pd.Series(aligned, index=bars.index).cummin()


def price_profile_features(indicator, *, bar_minutes=5):
    """Read the session profile before each signal bar and the price at its close."""
    snapshots = {}
    for _, bars in indicator.groupby("session", sort=False):
        bars = bars.loc[complete_session_prefix(bars, bar_minutes)]
        histogram = Counter()
        volume = 0
        for offset, bar in enumerate(bars.itertuples()):
            if volume > 0:
                profile = expand_value_area(histogram)
                snapshots[bar.Index] = [getattr(profile, name) * mes_orb.TICK for name in LEVELS]
            histogram.update(uniform_histogram(bars.iloc[offset:offset + 1]))
            volume += bar.volume
    levels = pd.DataFrame.from_dict(snapshots, orient="index", columns=LEVELS, dtype=float).reindex(indicator.index)
    closes = indicator.close.rename(PRICE[0]).astype(float)
    distances = levels.rsub(closes, axis=0).set_axis(DISTANCES, axis=1)
    return pd.concat([levels, closes, distances], axis=1)


def session_vwap_before_open(bars):
    by_session = bars.groupby("session", sort=False)
    turnover = (bars.high + bars.low + bars.close) / 3 * bars.volume
    prior_turnover = turnover.groupby(bars.session, sort=False).transform(lambda values: values.cumsum().shift())
    prior_volume = by_session.volume.transform(lambda values: values.cumsum().shift())
    return prior_turnover / prior_volume.where(prior_volume.gt(0))


def normalized_close_location(bars):
    bar_range = bars.high - bars.low
    return (bars.close - bars.low) / bar_range.where(bar_range.gt(0))


def candle_wick_lengths(bars):
    return bars.high - bars[["open", "close"]].max(axis=1), bars[["open", "close"]].min(axis=1) - bars.low


def prior_price_range(by_block, length):
    return (by_block.high.transform(lambda values: values.shift().rolling(length).max()),
            by_block.low.transform(lambda values: values.shift().rolling(length).min()))


def return_in_atr(close, atr, length):
    return close.diff(length) / atr


def price_action_features(indicator):
    parts = []
    for _, bars in indicator.groupby(["session", "segment"], sort=False):
        atr = bars.atr.where(bars.atr.gt(0))
        previous_volume = bars.volume.shift().rolling(6).mean()
        parts.append(pd.DataFrame({
            "return_3_atr": return_in_atr(bars.close, atr, 3),
            "close_location": normalized_close_location(bars) - .5,
            "volume_relative_6": bars.volume / previous_volume.where(previous_volume.gt(0)),
        }, index=bars.index))
    return pd.concat(parts).reindex(indicator.index) if parts else pd.DataFrame(index=indicator.index, columns=PRICE_ACTION)
