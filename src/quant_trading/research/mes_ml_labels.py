"""Retrospective session labels, isolated from features and trading decisions."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

BLOCK = ["session", "segment", "publisher_id", "instrument_id"]
PROMINENCE = 1.
DISTANCE = 10
HORIZON = 10
MIN_RETURN = .002
PROPAGATION = 2
PARAMETERS = {"prominence_points": PROMINENCE, "distance_bars": DISTANCE, "horizon_bars": HORIZON,
              "min_return": MIN_RETURN, "propagation_bars": PROPAGATION, "blocks": BLOCK,
              "precedence": "SHORT", "trailing_rows": "unlabelable"}
EVENT_COLUMNS = [*BLOCK, "available_utc", "direction", "close", "prominence_points", "future_return",
                 "status", "horizon_end_utc", "propagation_start_utc", "propagation_end_utc"]


def label_block(block):
    prices = block.close.to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any() or not block.index.is_monotonic_increasing or block.index.has_duplicates:
        raise ValueError("El bloque de etiquetado requiere cierres positivos y timestamps únicos y ordenados")
    labels = pd.Series(0, index=block.index, dtype="Int8", name="target")
    labelable = max(len(block) - HORIZON, 0)
    labels.iloc[labelable:] = pd.NA
    events = []
    for side in (1, -1):
        extrema, props = find_peaks(-side * prices, prominence=PROMINENCE, distance=DISTANCE)
        for i, prominence in zip(extrema, props["prominences"], strict=True):
            event = {"available_utc": block.index[i], "direction": side, "close": prices[i],
                     "prominence_points": prominence, "status": "incomplete_horizon"}
            if i < labelable:
                future = prices[i + 1:i + HORIZON + 1]
                move = float(max(side * (future - prices[i])) / prices[i])
                event.update(future_return=move, horizon_end_utc=block.index[i + HORIZON], status="below_required_return")
                if move >= MIN_RETURN:
                    lo, hi = max(i - PROPAGATION, 0), min(i + PROPAGATION + 1, labelable)
                    labels.iloc[lo:hi] = side
                    event.update(status="accepted", propagation_start_utc=block.index[lo],
                                 propagation_end_utc=block.index[hi - 1])
            events.append(event)
    return labels, events


def label_partition(bars, start, end):
    """Bound find_peaks itself, not just its ten future closes."""
    if (not start < end <= "2026-01-01" or not bars.session.between(start, end, inclusive="left").all()):
        raise ValueError("El etiquetado requiere una única partición anterior a 2026")
    labels = pd.Series(pd.NA, index=bars.index, dtype="Int8", name="target")
    events = []
    changed = checked = 0
    for keys, block in bars.groupby(BLOCK, sort=False, dropna=False):
        target, detected = label_block(block)
        labels.loc[block.index] = target
        info = dict(zip(BLOCK, keys, strict=True))
        events.extend(info | event for event in detected)
        shortened, _ = label_block(block.iloc[PROPAGATION:-PROPAGATION])
        comparable = shortened.dropna()
        checked += len(comparable)
        changed += int(comparable.ne(target.loc[comparable.index]).sum())
    return labels, pd.DataFrame(events, columns=EVENT_COLUMNS), {
        "trimmed_bars_each_end": PROPAGATION, "comparable": checked, "changed_labels": changed,
        "changed_fraction": changed / checked if checked else None,
    }
