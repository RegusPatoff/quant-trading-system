"""Two-stage retrospective labels and causal feature sets for MES."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from quant_trading.research import mes_ml_classifier as ml, mes_ml_labels as previous, mes_ml_profile as profile

STRATEGY = "MES-ML-CLASSIFIER-001-EXTREMA-NET-PNL"
LABEL_RULES = ml.FULL_SESSION_LABEL_RULES | {
    "method": "local_extrema_then_simulated_net_pnl",
    "version": "1.0.0",
    "trailing_stop": ml.TRAILING_STOP_RULES,
    "close_prominence_points": previous.PROMINENCE,
    "close_minimum_separation_bars": previous.DISTANCE,
    "close_candidate_radius_bars": previous.PROPAGATION,
    "wick_prominence_points": previous.PROMINENCE,
    "wick_candidate_radius_bars": 0,
    "blocks": previous.BLOCK,
    "both_positive": "higher net_usd, FLAT on tie",
}
THRESHOLD = .55
TREND = ["macd_atr", "rsi14"]
NORMALIZED_MOMENTUM = ["histogram_atr", "macd_atr", "rsi14", "rsi_change", "ema9_distance_atr"]
NORMALIZED_DISTANCES = [f"{name}_atr" for name in profile.DISTANCES]
FEATURE_SETS = {
    "original": ml.FEATURE_COLUMNS,
    "macd_atr_rsi14": TREND,
    "context": [*ml.FEATURE_COLUMNS, *TREND],
    "profile_levels": [*TREND, *profile.LEVELS],
    "profile_distances": [*TREND, *profile.DISTANCES],
    "profile_distances_price": [*TREND, *profile.LEVELS, *profile.PRICE, *profile.DISTANCES],
    "normalized_momentum": NORMALIZED_MOMENTUM,
    "normalized_profile": [*NORMALIZED_MOMENTUM, *NORMALIZED_DISTANCES],
    "price_action": profile.PRICE_ACTION,
    "momentum_price_action": [*NORMALIZED_MOMENTUM, *profile.PRICE_ACTION],
    "normalized_profile_price_action": [*NORMALIZED_MOMENTUM, *NORMALIZED_DISTANCES, *profile.PRICE_ACTION],
    "profile_price_action": [*TREND, *profile.LEVELS, *profile.PRICE, *profile.DISTANCES, *profile.PRICE_ACTION],
}
FEATURE_SCHEMAS = {name: (f"5.{i}.0", columns) for i, (name, columns) in enumerate(FEATURE_SETS.items())}


def candidates(bars, *, wick_radius=0):
    """Identify both families on the complete session, never across a gap or contract."""
    families = []
    for _, block in bars.groupby(previous.BLOCK, sort=False):
        close = block.close.to_numpy(dtype=float)
        for direction, wick in ((1, "low"), (-1, "high")):
            peaks, _ = find_peaks(-direction * close, prominence=previous.PROMINENCE, distance=previous.DISTANCE)
            close_zone = np.zeros(len(block), dtype=bool)
            for i in peaks:
                close_zone[max(0, i - previous.PROPAGATION):i + previous.PROPAGATION + 1] = True
            wick_peaks, _ = find_peaks(-direction * block[wick].to_numpy(dtype=float), prominence=previous.PROMINENCE)
            wick_zone = np.zeros(len(block), dtype=bool)
            for i in wick_peaks:
                wick_zone[max(0, i - wick_radius):i + wick_radius + 1] = True
            families.append(pd.DataFrame({"available_utc": block.index, "direction": direction,
                                          "close_extremum_zone": close_zone, "wick_extremum": wick_zone}))
    return pd.concat(families, ignore_index=True)


def label(matrix, regular_bars, outcomes, *, wick_radius=0):
    """Filter candidates with their own next-open net P&L and retain every audit outcome."""
    enriched = outcomes.merge(candidates(regular_bars, wick_radius=wick_radius), on=["available_utc", "direction"],
                              how="left", validate="one_to_one")
    if enriched[["close_extremum_zone", "wick_extremum"]].isna().any().any():
        raise ValueError("Faltan barras de sesión para los resultados hipotéticos")
    enriched["session"] = matrix.session.reindex(enriched.available_utc).to_numpy()
    if enriched.session.isna().any():
        raise ValueError("Hay resultados fuera de la matriz")
    filled = enriched.status.eq("filled")
    profitable = filled & enriched.net_usd.gt(0)
    extreme = enriched.close_extremum_zone | enriched.wick_extremum
    positive = profitable & extreme
    net = enriched.loc[positive].pivot(index="available_utc", columns="direction", values="net_usd").reindex(
        index=matrix.index, columns=[-1, 1],
    )
    target = pd.Series(0, index=matrix.index, dtype="Int8", name="target")
    target.loc[net[1].notna() & (net[-1].isna() | net[1].gt(net[-1]))] = 1
    target.loc[net[-1].notna() & (net[1].isna() | net[-1].gt(net[1]))] = -1
    target = target.where(target.index.isin(enriched.loc[filled, "available_utc"]))
    selected = enriched.direction.eq(target.reindex(enriched.available_utc).to_numpy(dtype=float, na_value=np.nan))
    enriched["label_status"] = np.select(
        [~filled, selected & enriched.close_extremum_zone, selected, positive, profitable, extreme],
        ["unfillable", "labeled_close", "labeled_wick", "direction_conflict", "profitable_outside_extrema",
         "filtered_by_net_pnl"], default="unprofitable_outside_extrema",
    )
    return target, enriched


def session_audit(sessions, events):
    """Reconcile all outcomes by date and direction, including dates without a label."""
    counts = events.groupby(["session", "direction", "label_status"]).size().unstack(["direction", "label_status"],
                                                                                   fill_value=0)
    counts.columns = [f"{'long' if side == 1 else 'short'}_{status}" for side, status in counts.columns]
    result = pd.DataFrame(sessions)[["date", "bars", "issue"]].rename(columns={"date": "session"})
    result = result.join(counts, on="session")
    result[counts.columns] = result[counts.columns].fillna(0).astype(int)
    if result[counts.columns].to_numpy().sum() != len(events):
        raise ValueError("La auditoría no concilia con los eventos archivados")
    return result


def extend_features(matrix, indicator):
    atr = matrix.atr.where(matrix.atr.gt(0))
    normalized = matrix[profile.DISTANCES].div(atr, axis=0).set_axis(NORMALIZED_DISTANCES, axis=1)
    return matrix.join(profile.price_action_features(indicator)).join(normalized).assign(
        histogram_atr=matrix.macd_diff / atr, ema9_distance_atr=matrix.price_vs_ema9 * matrix.close / atr,
    )
