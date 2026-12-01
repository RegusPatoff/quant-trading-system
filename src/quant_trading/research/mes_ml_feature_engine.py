"""Versioned feature groups for the MES binary-classifier FeatureEngine."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from quant_trading.research import mes_fvab, mes_ml_classifier as ml, mes_ml_profile as profile, mes_orb
from quant_trading.research.mes_ml_labels import BLOCK

VERSION = "2.0.0-features18"
WARMUP_DAYS = 60
GROUPS = {
    "BASE": tuple(ml.FEATURE_COLUMNS),
    "PRICE": ("return_3_atr", "close_location", "upper_wick_ratio", "lower_wick_ratio",
              "distance_high_12_atr", "distance_low_12_atr"),
    "VOLATILITY": ("atr_pct", "range_to_atr"),
    "VOLUME": ("relative_volume", "volume_pressure_proxy"),
    "VALUE": ("distance_vah_atr", "distance_val_atr", "distance_vwap_atr"),
    "CONTEXT": ("minutes_from_open", "opening_range_position"),
}
GROUPS["ALL"] = tuple(column for names in GROUPS.values() for column in names)
RULES = ml.FEATURE_RULES | {
    "warmup_calendar_days": WARMUP_DAYS, "atr_wilder": 14, "returns_prior_bars": 3, "price_range_prior_bars": 12,
    "close_location": "unshifted (close - low) / range", "volume_reference_prior_sessions": 20,
    "volume_reference": "median of the exact NY opening slot; no carry across contract changes",
    "pressure_reference_prior_bars": 20, "rolling_history": "same regular session and unbroken segment",
    "profile": profile.PROFILE_RULES | {"bar_minutes": "same as model timeframe"},
    "vwap": "prior complete session bars, typical price weighted by volume",
    "opening_range_ny": ["09:30", "10:00"], "opening_range_available": "from the close at 10:00",
    "undefined": "NaN (unavailable history, gap, or zero denominator)",
}


def columns(group):
    if group not in GROUPS:
        raise ValueError(f"Grupo de variables desconocido: {group}")
    return list(GROUPS[group])


def experiment_name(group):
    return f"{ml.STRATEGY}-FEATURES-{group}"


def estimated_volume_delta(bars):
    direction = bars.close.gt(bars.open).astype(int) - bars.close.lt(bars.open).astype(int)
    return (bars.volume * direction).rename("volume_delta")


def same_slot_relative_volume(bars):
    opening_ny = bars.bar_open_utc.dt.tz_convert(mes_orb.NY)
    slot = (opening_ny.dt.hour * 60 + opening_ny.dt.minute).rename("slot")
    keys = pd.MultiIndex.from_arrays([bars.session, slot])
    by_slot = bars.volume.set_axis(keys).unstack("slot")
    first = date.fromisoformat(by_slot.index.min())
    last = date.fromisoformat(by_slot.index.max()) + timedelta(days=1)
    scheduled = pd.Index([day.date().isoformat() for day, _, issue in mes_fvab.calendar_sessions(first, last)
                          if issue is None], name="session").union(by_slot.index).sort_values()
    identity_columns = ["publisher_id", "instrument_id"]
    identities = bars.groupby("session")[identity_columns].first().reindex(scheduled).ffill()
    contract_blocks = identities.ne(identities.shift()).any(axis=1).cumsum()
    medians = by_slot.reindex(scheduled).groupby(contract_blocks, sort=False).transform(
        lambda values: values.shift().rolling(20, min_periods=20).median(),
    )
    typical = pd.Series(medians.stack().reindex(keys).to_numpy(), index=bars.index, dtype=float)
    return bars.volume / typical.where(typical.gt(0))


def opening_range_position(bars, timeframe):
    values = pd.Series(np.nan, index=bars.index, dtype=float)
    for day, session in bars.groupby("session", sort=False):
        opening = pd.Timestamp(f"{day} 09:30", tz=mes_orb.NY).tz_convert("UTC")
        bounds = mes_orb.opening_range(session.set_index("bar_open_utc"), opening,
                                       window_minutes=30, bar_minutes=timeframe)
        if bounds is None:
            continue
        low, high = bounds
        eligible = session.loc[session.index >= opening + 30 * mes_orb.MINUTE, "close"]
        values.loc[eligible.index] = (eligible - low) / (high - low)
    return values


def build_features(bars, group, timeframe):
    """Build the requested group from close-labeled, single-timeframe prepared bars."""
    selected = columns(group)
    if (timeframe not in (1, 5) or not bars.index.is_unique or not bars.index.is_monotonic_increasing
            or (bars.index - bars.bar_open_utc).ne(timeframe * mes_orb.MINUTE).any()):
        raise ValueError("Las variables requieren velas completas y ordenadas de una sola temporalidad (1m o 5m)")
    if bars.empty:
        return pd.DataFrame(index=bars.index, columns=selected, dtype=float)
    identities = bars[["session", "publisher_id", "instrument_id"]].drop_duplicates()
    if identities.session.duplicated().any():
        raise ValueError("El FeatureEngine requiere una única identidad de contrato por sesión")
    active = set(GROUPS) - {"ALL"} if group == "ALL" else {group}
    result = pd.DataFrame(index=bars.index)
    if "BASE" in active:
        result = ml.features(bars)
    atr = bars.atr.where(bars.atr.gt(0))
    bar_range = bars.high - bars.low
    positive_range = bar_range.where(bar_range.gt(0))
    by_block = bars.groupby(BLOCK, sort=False)
    location = profile.normalized_close_location(bars) if active.intersection({"PRICE", "VOLUME"}) else None
    if "PRICE" in active:
        upper, lower = profile.candle_wick_lengths(bars)
        prior_high, prior_low = profile.prior_price_range(by_block, 12)
        result = result.assign(return_3_atr=profile.return_in_atr(by_block.close, atr, 3), close_location=location,
                               upper_wick_ratio=upper / positive_range, lower_wick_ratio=lower / positive_range,
                               distance_high_12_atr=(bars.close - prior_high) / atr,
                               distance_low_12_atr=(bars.close - prior_low) / atr)
    if "VOLATILITY" in active:
        result = result.assign(atr_pct=atr / bars.close.where(bars.close.gt(0)), range_to_atr=bar_range / atr)
    if "VOLUME" in active:
        mean = by_block.volume.transform(lambda values: values.shift().rolling(20).mean())
        result = result.assign(relative_volume=same_slot_relative_volume(bars),
                               volume_pressure_proxy=(2 * location - 1) * (bars.volume / mean.where(mean.gt(0))))
    if "VALUE" in active:
        levels = profile.price_profile_features(bars, bar_minutes=timeframe)
        prefix = pd.concat([profile.complete_session_prefix(session, timeframe)
                            for _, session in bars.groupby("session", sort=False)]).reindex(bars.index)
        vwap = profile.session_vwap_before_open(bars).where(prefix)
        result = result.assign(distance_vah_atr=levels.close_minus_vah / atr, distance_val_atr=levels.close_minus_val / atr,
                               distance_vwap_atr=(bars.close - vwap) / atr)
    if "CONTEXT" in active:
        close_ny = bars.index.tz_convert(mes_orb.NY)
        result = result.assign(minutes_from_open=close_ny.hour * 60 + close_ny.minute - (9 * 60 + 30),
                               opening_range_position=opening_range_position(bars, timeframe))
    return result[selected].replace([np.inf, -np.inf], np.nan)
