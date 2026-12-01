"""Closed-bar MES features for the local-extrema classifier study."""

from itertools import combinations

import pandas as pd

from quant_trading.research import mes_macd_mtf as macd, mes_ml_profile as profile, mes_orb
from quant_trading.research.mes_ml_classifier import rsi_wilder
from quant_trading.research.mes_ml_labels import BLOCK

FIRST_WAVE = (
    "close_location", "wick_imbalance", "return_3_atr", "histogram_atr", "histogram_change_atr",
    "rsi14", "ema9_distance_atr", "ema20_slope_atr", "close_minus_vah_atr", "close_minus_val_atr",
    "close_minus_poc_atr", "volume_relative_6", "candle_range_atr",
)
SECOND_WAVE = (
    "prior_high_distance_atr", "prior_low_distance_atr", "body_fraction", "return_1_atr", "return_6_atr",
    "macd_atr", "rsi_change", "ema9_ema20_spread_atr", "vwap_distance_atr", "session_range_atr", "minutes_from_open",
)
FEATURE_COLUMNS = (*FIRST_WAVE, *SECOND_WAVE)
BLOCKS = {
    "vela": ("close_location", "wick_imbalance", "body_fraction", "candle_range_atr"),
    "retornos": ("return_1_atr", "return_3_atr", "return_6_atr"),
    "estructura": ("prior_high_distance_atr", "prior_low_distance_atr"),
    "momentum": ("histogram_atr", "histogram_change_atr", "macd_atr", "rsi14", "rsi_change"),
    "tendencia": ("ema9_distance_atr", "ema20_slope_atr", "ema9_ema20_spread_atr"),
    "perfil": ("close_minus_vah_atr", "close_minus_val_atr", "close_minus_poc_atr", "vwap_distance_atr"),
    "volumen": ("volume_relative_6",),
    "sesion": ("session_range_atr", "minutes_from_open"),
}
INPUT_COLUMNS = ["bar_open_utc", *BLOCK, *macd.PRICE_COLUMNS]


def feature_subsets():
    for size in range(1, len(BLOCKS) + 1):
        for names in combinations(BLOCKS, size):
            yield " + ".join(names), tuple(name for group in names for name in BLOCKS[group])


def _segment_features(bars):
    indicator = macd.indicators(bars)
    close = bars.close
    atr = indicator.atr.where(indicator.atr.gt(0))
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    rsi14 = rsi_wilder(close)
    return pd.DataFrame({
        "atr": atr, "histogram_atr": indicator.histogram / atr,
        "histogram_change_atr": indicator.histogram.diff() / atr, "macd_atr": indicator.macd / atr,
        "rsi14": rsi14, "rsi_change": rsi14.diff(), "ema9_distance_atr": (close - ema9) / atr,
        "ema20_slope_atr": ema20.diff(3) / (3 * atr), "ema9_ema20_spread_atr": (ema9 - ema20) / atr,
    })


def build_features(bars):
    if bars.empty or not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Se requieren velas no vacías, ordenadas y con timestamps únicos")
    bars = bars[INPUT_COLUMNS]
    segment = pd.concat([_segment_features(block) for _, block in bars.groupby("segment", sort=False)]).reindex(bars.index)
    atr = segment.atr
    candle_range = bars.high - bars.low
    nonzero_range = candle_range.where(candle_range.gt(0))
    upper, lower = profile.candle_wick_lengths(bars)
    profile_values = profile.price_profile_features(bars)
    action = profile.price_action_features(bars.join(atr))
    by_block = bars.groupby(BLOCK, sort=False)
    by_session = bars.groupby("session", sort=False)
    prior_high, prior_low = profile.prior_price_range(by_block, 10)
    vwap = profile.session_vwap_before_open(bars)
    ny = bars.index.tz_convert(mes_orb.NY)
    distances = profile_values[profile.DISTANCES].div(atr, axis=0).add_suffix("_atr")
    return segment.join(action).join(distances).assign(
        wick_imbalance=(lower - upper) / nonzero_range,
        body_fraction=(bars.close - bars.open).abs() / nonzero_range,
        candle_range_atr=candle_range / atr,
        return_1_atr=by_block.close.diff() / atr,
        return_6_atr=by_block.close.diff(6) / atr,
        prior_high_distance_atr=(bars.close - prior_high) / atr,
        prior_low_distance_atr=(bars.close - prior_low) / atr,
        vwap_distance_atr=(bars.close - vwap) / atr,
        session_range_atr=(by_session.high.cummax() - by_session.low.cummin()) / atr,
        minutes_from_open=ny.hour * 60 + ny.minute - (9 * 60 + 30),
    )[list(FEATURE_COLUMNS)]
