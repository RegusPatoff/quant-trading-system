"""Publish retrospective MES swing labels for review before training."""

import argparse
from datetime import date
import hashlib
from math import isfinite
import os
from pathlib import Path

import pandas as pd
from scipy.signal import find_peaks

from quant_trading.data import databento_mes
from quant_trading.research import mes_macd_mtf as macd, mes_orb, run_mes_ml_classifier as artifacts
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.mes_ml_labels import BLOCK, DISTANCE, PROMINENCE, PROPAGATION

STRATEGY = "MES-LOCAL-EXTREMA-001"
TIMEFRAME = 5
PARTITIONS = {
    "Entrenamiento": ("2025-01-06", "2025-02-18"),
    "Validación": ("2025-02-18", "2025-03-03"),
    "Test reservado": ("2025-03-03", "2025-03-17"),
}
REVIEW_PARTITIONS = tuple(PARTITIONS)[:2]
RULES = {
    "version": "1.0.0",
    "long": "local minimum of low", "short": "local maximum of high",
    "prominence_points": PROMINENCE, "distance_bars_same_side": DISTANCE,
    "block": BLOCK, "conflicts_and_block_endpoints": "excluded from classification",
}
BUNDLE_TYPE = "local_extrema_labels"
FILES = ("config.json", "bars.parquet", "sessions.csv")
BAR_COLUMNS = ["bar_open_utc", *BLOCK, "contract_symbol", *macd.PRICE_COLUMNS]
TRAVEL_WINDOW = 10
TRAVEL_ATR = 1.0
TRAVEL_TICKS_PER_SIDE = 2
TRAVEL_COMMISSION_PER_SIDE = .75
TRAVEL_COST_POINTS = 2 * (TRAVEL_TICKS_PER_SIDE * mes_orb.TICK + TRAVEL_COMMISSION_PER_SIDE / mes_orb.MULTIPLIER)
TRAVEL_RULES = {
    "version": "2.0.0", "entry": "next five-minute bar open", "window_bars": TRAVEL_WINDOW,
    "min_net_travel_atr": TRAVEL_ATR, "atr_periods": 14, "atr_method": "Wilder at pivot close",
    "slippage_ticks_per_side": TRAVEL_TICKS_PER_SIDE, "commission_usd_per_side": TRAVEL_COMMISSION_PER_SIDE,
    "round_trip_cost_points": TRAVEL_COST_POINTS,
}
TRAVEL_FILES = ("config.json", "bars.parquet", "summary.csv")
PROPAGATION_RULES = {
    "bars_each_side": PROPAGATION, "block": BLOCK, "existing_pivots": "keep original direction",
    "opposite_proposals": "unlabelable", "same_direction": "closest pivot; earlier pivot on tie",
}


def bundle_path(catalog, experiment_id):
    return catalog.path.parent / "mes_local_extrema_001" / experiment_id


def travel_path(catalog, experiment_id, *, propagate=False):
    base = bundle_path(catalog, experiment_id)
    suffix = "propagated-travel-v2" if propagate else "travel-v2"
    return base.with_name(f"{base.name}-{suffix}")


def swing_labels(bars):
    """Use only OHLC within one uninterrupted session and contract for each pivot."""
    if not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError("Las velas deben tener timestamps únicos y ordenados")
    labeled = bars.assign(
        target=pd.Series(0, index=bars.index, dtype="Int8"),
        label_status="flat", long_prominence=float("nan"), short_prominence=float("nan"),
    )
    for _, block in bars.groupby(BLOCK, sort=False):
        for column, sign, field, target in (("low", -1, "long_prominence", 1),
                                             ("high", 1, "short_prominence", -1)):
            points, properties = find_peaks(sign * block[column].to_numpy(), prominence=PROMINENCE, distance=DISTANCE)
            labeled.loc[block.index[points], field] = properties["prominences"]
            labeled.loc[block.index[points], "target"] = target
        labeled.loc[block.index[[0, -1]], ["target", "label_status"]] = [pd.NA, "block_edge"]
    labeled.loc[labeled.target.eq(1), "label_status"] = "long"
    labeled.loc[labeled.target.eq(-1), "label_status"] = "short"
    conflict = labeled.long_prominence.notna() & labeled.short_prominence.notna()
    labeled.loc[conflict, ["target", "label_status"]] = [pd.NA, "ambiguous"]
    return labeled


def partition_labels(prepared):
    parts, calendar = [], []
    for name in REVIEW_PARTITIONS:
        start, end = PARTITIONS[name]
        bars = prepared.indicator.loc[prepared.indicator.session.between(start, end, inclusive="left"), BAR_COLUMNS]
        if bars.empty:
            raise ValueError(f"No hay velas en {name}")
        parts.append(swing_labels(bars).assign(partition=name))
        calendar.extend(row | {"partition": name} for row in prepared.sessions if start <= row["date"] < end)
    labeled = pd.concat(parts)
    counts = labeled.groupby(["session", "label_status"]).size().unstack(fill_value=0)
    categories = ["long", "short", "flat", "ambiguous", "block_edge"]
    counts = counts.reindex(columns=categories, fill_value=0)
    sessions = pd.DataFrame(calendar)[["partition", "date", "issue"]].join(counts, on="date")
    sessions[categories] = sessions[categories].fillna(0).astype(int)
    if sessions[categories].to_numpy().sum() != len(labeled):
        raise ValueError("Los totales por sesión no concilian con el etiquetado")
    return labeled, sessions


def publish(catalog, dataset):
    dataset, _, quality, snapshot = artifacts.inspect_snapshot(dataset, catalog.path.parent)
    start = PARTITIONS[REVIEW_PARTITIONS[0]][0]
    end = PARTITIONS[REVIEW_PARTITIONS[-1]][1]
    first, cutoff = (pd.Timestamp(day, tz=mes_orb.NY).tz_convert("UTC") for day in (start, end))
    query = snapshot["query"]
    if first.value < query["start"] or cutoff.value > query["end"]:
        raise ValueError("El snapshot no cubre las particiones de revisión")
    raw = databento_mes.load_mes_bars(first, cutoff, directory=dataset)
    if raw.empty or not raw.bar_start_utc.between(first, cutoff, inclusive="left").all():
        raise ValueError("Lectura vacía o fuera de las particiones de revisión")
    prepared = macd.prepare(raw, date.fromisoformat(start), date.fromisoformat(start), date.fromisoformat(end),
                            TIMEFRAME, {row["date"] for row in quality.get("provider_non_available_dates", [])},
                            execution_minutes=TIMEFRAME)
    labeled, sessions = partition_labels(prepared)
    experiment_id = next((e["id"] for e in catalog.experiments() if e["name"] == STRATEGY), None)
    if experiment_id is None:
        experiment_id = catalog.create(
            STRATEGY, "Reversión de extremos locales en velas de 5 minutos", "Futuros CME",
            "Los extremos locales podrían distinguir oportunidades de giro a partir de información disponible al cierre.",
            instrument="MES", description="Fase 1: revisión de etiquetas retrospectivas en 2025.",
            tags=("MES", "ML", "etiquetado"),
        )
    folder = bundle_path(catalog, experiment_id)
    config = {
        "strategy": STRATEGY, "timeframe": TIMEFRAME, "dataset": snapshot | {
            "rows": len(raw), "start_utc": str(first), "end_utc_exclusive": str(cutoff),
            "selected_bars_sha256": hashlib.sha256(pd.util.hash_pandas_object(raw, index=False).to_numpy()).hexdigest(),
        },
        "session_timezone": mes_orb.NY, "session_hours": ["09:30", "16:00"], "partitions": PARTITIONS,
        "review_partitions": REVIEW_PARTITIONS, "rules": RULES, "context": artifacts.code_context() | {
            "labeler_sha256": file_hash(__file__),
        },
    }

    def write(path):
        artifacts.dump(path / "config.json", config)
        labeled.to_parquet(path / "bars.parquet")
        sessions.to_csv(path / "sessions.csv", index=False)

    artifacts.publish_bundle(folder, BUNDLE_TYPE, FILES, write)
    if artifacts.digest(artifacts.load_json(folder / "config.json")) != artifacts.digest(config):
        raise ValueError("Ya existe un etiquetado archivado con otra configuración o versión")
    return folder, sessions


def read_review(catalog, experiment_id):
    folder = bundle_path(catalog, experiment_id)
    artifacts.verify_bundle(folder, BUNDLE_TYPE, FILES)
    return (artifacts.load_json(folder / "config.json"), pd.read_parquet(folder / "bars.parquet"),
            pd.read_csv(folder / "sessions.csv"))


def propagate_targets(bars):
    """Assign neighboring FLAT bars to a pivot within the same continuous block."""
    duration = TIMEFRAME * mes_orb.MINUTE
    radius = PROPAGATION * duration
    result = bars.assign(
        pivot_target=bars.target, pivot_available_utc=pd.Series(pd.NaT, index=bars.index, dtype=bars.index.dtype),
        pivot_offset_bars=pd.Series(pd.NA, index=bars.index, dtype="Int8"),
    )
    for _, block in bars.groupby(BLOCK, sort=False):
        seeds = block.target.loc[block.target.isin([-1, 1])]
        if seeds.empty:
            continue
        result.loc[seeds.index, "pivot_available_utc"] = seeds.index
        result.loc[seeds.index, "pivot_offset_bars"] = 0
        for stamp in block.index[block.target.eq(0).fillna(False)]:
            proposals = seeds.loc[(seeds.index >= stamp - radius) & (seeds.index <= stamp + radius)]
            if proposals.empty:
                continue
            if proposals.nunique() > 1:
                result.loc[stamp, ["target", "label_status"]] = [pd.NA, "propagation_conflict"]
                continue
            pivot = min(proposals.index, key=lambda candidate: (abs(stamp - candidate), candidate))
            direction = proposals.at[pivot]
            result.loc[stamp, ["target", "label_status"]] = [direction, "long" if direction == 1 else "short"]
            result.loc[stamp, "pivot_available_utc"] = pivot
            result.loc[stamp, "pivot_offset_bars"] = (stamp - pivot) // duration
    return result


def filter_travel(bars):
    """Grade each labeled bar using a complete forward window in its own block."""
    atr = pd.concat([macd.indicators(block).atr for _, block in bars.groupby("segment", sort=False)])
    result = bars.assign(
        filtered_target=bars.target, travel_status=pd.Series(pd.NA, index=bars.index, dtype="string"),
        pivot_atr=atr.reindex(bars.index), travel_entry=float("nan"), travel_gross_points=float("nan"),
        travel_net_points=float("nan"), travel_net_atr=float("nan"),
    )
    duration = TIMEFRAME * mes_orb.MINUTE
    for _, block in result.groupby(BLOCK, sort=False):
        pivots = block.index[block.target.isin([-1, 1])]
        for stamp, position in zip(pivots, block.index.get_indexer(pivots), strict=True):
            future = block.iloc[position + 1:position + TRAVEL_WINDOW + 1]
            expected = pd.date_range(stamp + duration, periods=TRAVEL_WINDOW, freq=duration)
            pivot_atr = block.at[stamp, "pivot_atr"]
            if not future.index.equals(expected):
                result.loc[stamp, ["filtered_target", "travel_status"]] = [pd.NA, "incomplete_window"]
                continue
            if not isfinite(pivot_atr) or pivot_atr <= 0:
                result.loc[stamp, ["filtered_target", "travel_status"]] = [pd.NA, "atr_unavailable"]
                continue
            entry = float(future.open.iloc[0])
            target = block.at[stamp, "target"]
            gross = float(future.high.max() - entry if target == 1 else entry - future.low.min())
            net = gross - TRAVEL_COST_POINTS
            ratio = net / pivot_atr
            result.loc[stamp, ["travel_entry", "travel_gross_points", "travel_net_points", "travel_net_atr"]] = (
                entry, gross, net, ratio,
            )
            kept = ratio >= TRAVEL_ATR
            result.loc[stamp, ["filtered_target", "travel_status"]] = [target if kept else 0,
                                                                       "kept" if kept else "low_travel"]
    return result


def travel_summary(bars, group="partition"):
    pivots = bars.loc[bars.target.isin([-1, 1])].copy()
    pivots["direction"] = pivots.target.map({1: "LONG", -1: "SHORT"})
    pivots["kept"] = pivots.travel_status.eq("kept")
    pivots["low_travel"] = pivots.travel_status.eq("low_travel")
    pivots["unavailable"] = pivots.travel_status.isin(["incomplete_window", "atr_unavailable"])
    aggregations = dict(
        before=("target", "size"), after=("kept", "sum"), low_travel=("low_travel", "sum"),
        unavailable=("unavailable", "sum"),
    )
    if "pivot_target" in pivots:
        pivots["original"] = pivots.pivot_offset_bars.eq(0)
        pivots["added"] = ~pivots.original
        pivots["added_kept"] = pivots.added & pivots.kept
        aggregations.update(original=("original", "sum"), added=("added", "sum"), added_kept=("added_kept", "sum"))
    counts = pivots.groupby([group, "direction"], sort=False).agg(**aggregations).reset_index()
    if not counts.before.eq(counts.after + counts.low_travel + counts.unavailable).all():
        raise ValueError("El recuento del filtro no concilia con los pivotes originales")
    return counts


def publish_travel(catalog, experiment_id, *, propagate=False):
    source = bundle_path(catalog, experiment_id)
    config, bars, _ = read_review(catalog, experiment_id)
    review_mask = pd.Series(False, index=bars.index)
    for name in REVIEW_PARTITIONS:
        start, end = PARTITIONS[name]
        review_mask |= bars.partition.eq(name) & bars.session.between(start, end, inclusive="left")
    if config["timeframe"] != TIMEFRAME or not review_mask.all():
        raise ValueError("El filtro requiere las velas de cinco minutos de las dos particiones de revisión")
    metadata = {"rules": TRAVEL_RULES, "source_manifest_sha256": file_hash(source / "manifest.json"),
                "context": artifacts.code_context() | {"travel_code_sha256": file_hash(__file__)}}
    if propagate:
        metadata["propagation"] = PROPAGATION_RULES
    folder = travel_path(catalog, experiment_id, propagate=propagate)

    def write(path):
        candidates = propagate_targets(bars) if propagate else bars
        filtered = filter_travel(candidates)
        filtered.to_parquet(path / "bars.parquet")
        travel_summary(filtered).to_csv(path / "summary.csv", index=False)
        artifacts.dump(path / "config.json", metadata)

    artifacts.publish_bundle(folder, "local_extrema_travel", TRAVEL_FILES, write)
    _, counts = read_travel(catalog, experiment_id, propagate=propagate)
    return folder, counts


def read_travel(catalog, experiment_id, *, propagate=False):
    folder = travel_path(catalog, experiment_id, propagate=propagate)
    artifacts.verify_bundle(folder, "local_extrema_travel", TRAVEL_FILES)
    config = artifacts.load_json(folder / "config.json")
    propagation = PROPAGATION_RULES if propagate else None
    if (config["rules"] != TRAVEL_RULES or config.get("propagation") != propagation or
            config["source_manifest_sha256"] != file_hash(bundle_path(catalog, experiment_id) / "manifest.json")):
        raise ValueError("El filtro de recorrido no corresponde al etiquetado original")
    return pd.read_parquet(folder / "bars.parquet"), pd.read_csv(folder / "summary.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--filter-travel", action="store_true", help="Filtra el etiquetado archivado por recorrido neto")
    parser.add_argument("--propagate", action="store_true", help="Extiende los pivotes antes de filtrar por recorrido")
    args = parser.parse_args()
    if args.propagate and not args.filter_travel:
        parser.error("--propagate requiere --filter-travel")
    catalog = Catalog()
    if args.filter_travel:
        experiment = next((e for e in catalog.experiments(include_archived=False) if e["name"] == STRATEGY), None)
        if experiment is None:
            parser.error("Publica primero el etiquetado original")
        folder, summary = publish_travel(catalog, experiment["id"], propagate=args.propagate)
        print(f"{STRATEGY}: {folder}")
        print(summary.to_string(index=False))
        return
    if not args.dataset:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    folder, sessions = publish(catalog, args.dataset)
    print(f"{STRATEGY}: {folder}")
    print(sessions.loc[sessions.issue.isna()].groupby("partition").agg(
        sesiones=("date", "size"), long=("long", "sum"), short=("short", "sum"),
        flat=("flat", "sum"), ambiguas=("ambiguous", "sum"), bordes=("block_edge", "sum"),
    ).to_string())


if __name__ == "__main__":
    main()
