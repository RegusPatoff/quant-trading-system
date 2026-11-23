"""Paired session comparison against the archived FVAB control."""

import json

import numpy as np
import pandas as pd

from quant_trading.research.catalog import file_hash
from quant_trading.research.dashboard_data import NY, read_table
from quant_trading.research.mes_fvab import INVALIDATION_EXIT

STRATEGY_C = "MES-FVAB-001-C"
ENTRY_FIELDS = ["signal_utc", "breakout_utc", "entry_utc", "direction", "publisher_id",
                "instrument_id", "contract_symbol", "contracts", "entry", "stop", "target",
                "initial_risk_points", "initial_risk_usd"]


def variant_id(catalog, parent):
    for experiment in catalog.experiments():
        if experiment["name"] == STRATEGY_C:
            if experiment["related_id"] != parent:
                raise ValueError("FVAB-001-C is linked to an unexpected control")
            return experiment["id"]
    return catalog.create(
        STRATEGY_C, "FVAB — Value Area Invalidation Exit", "Futuros CME",
        "En operaciones FVAB, cerrar anticipadamente una posición después de observar un cierre "
        "completo de cinco minutos que invalida el rechazo del área de valor puede mejorar el "
        "rendimiento neto frente a mantener el stop, objetivo y cierre horario originales",
        instrument="MES", state="EXPLORATORY", tags=("MES", "FVAB", "variant-C"),
        related_id=parent, description="Contraste emparejado. 2024–2025 se usa como diagnóstico.",
    )


def uncertainty(sessions):
    dates = pd.to_datetime(sessions["date"]).dt.to_period("W-SUN")
    weeks = pd.period_range(dates.min(), dates.max(), freq="W-SUN")
    if len(weeks) < 8:
        return {"interval_95_usd": None, "reason": "Fewer than eight calendar weeks"}
    weekly = sessions.groupby(dates)["delta_pnl_usd"].agg(["sum", "size"]).reindex(weeks, fill_value=0).to_numpy()
    rng = np.random.default_rng(1)
    anchors = rng.integers(len(weeks), size=(5000, (len(weeks) + 3) // 4))
    indices = ((anchors[:, :, None] + np.arange(4)) % len(weeks)).reshape(5000, -1)[:, :len(weeks)]
    sums = weekly[indices].sum(axis=1)
    sums = sums[sums[:, 1] > 0]
    return {"interval_95_usd": np.quantile(sums[:, 0] / sums[:, 1], [.025, .975]).tolist(),
            "method": "paired circular 4-calendar-week blocks, 5000 samples, seed 1",
            "unit": "USD per eligible session"}


def compare(control, signals, trades, sessions):
    folder = control["artifact_dir"]
    manifest = json.loads((folder / "run_manifest.json").read_bytes())
    if manifest["run_id"] != control["id"] or any(
        file_hash(folder / name) != checksum for name, checksum in manifest["sha256"].items()
    ):
        raise ValueError("Archived control manifest does not match")
    prior_sessions = json.loads((folder / "quality_report.json").read_bytes())["sessions"]
    if prior_sessions != sessions:
        raise ValueError("Session eligibility or underlying session data differs from control")
    prior_signals = read_table(control, "signals.csv", ("signal_utc", "breakout_utc"))
    baseline = read_table(control, "trades.csv", ("signal_utc", "breakout_utc", "entry_utc", "exit_utc"))
    def normalized(frame):
        return frame.assign(contract_symbol=frame.contract_symbol.astype("string"))

    pd.testing.assert_frame_equal(normalized(prior_signals), normalized(signals), check_dtype=False, check_exact=True)
    pd.testing.assert_frame_equal(normalized(baseline[ENTRY_FIELDS]), normalized(trades[ENTRY_FIELDS]),
                                  check_dtype=False, check_exact=True)
    pd.testing.assert_series_equal(baseline.fees_usd, trades.fees_usd, check_dtype=False)
    dates = baseline.entry_utc.dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
    if dates.duplicated().any():
        raise ValueError("More than one trade for an eligible session")
    current = trades.rename(columns={column: f"{column}_c" for column in trades})
    operations = pd.concat([dates.rename("date"), baseline.add_suffix("_baseline"), current], axis=1)
    operations["delta_pnl_usd"] = trades.net_usd - baseline.net_usd
    operations["invalidated"] = trades["invalidation_available_utc"].notna()
    modified = trades.reason.eq(INVALIDATION_EXIT)
    same_fields = ["exit_utc", "exit", "reason", "net_usd", "slippage_usd", "ambiguous_intrabar"]
    # A protection crossed at the first eligible open retains the original
    # outcome under the frozen baseline's stop-before-target OHLC policy.
    pd.testing.assert_frame_equal(baseline.loc[~modified, same_fields],
                                  trades.loc[~modified, same_fields], check_dtype=False)
    daily = pd.DataFrame({"date": [row["date"] for row in sessions if row["issue"] is None]})
    daily = daily.merge(operations[["date", "net_usd_baseline", "net_usd_c"]], how="left", on="date",
                        validate="one_to_one")
    daily["has_trade"] = daily["net_usd_baseline"].notna()
    daily[["net_usd_baseline", "net_usd_c"]] = daily[["net_usd_baseline", "net_usd_c"]].fillna(0)
    daily["delta_pnl_usd"] = daily.net_usd_c - daily.net_usd_baseline
    if daily["has_trade"].sum() != len(trades):
        raise ValueError("A trade fell outside the paired eligible sessions")
    result = {
        "control_id": control["id"],
        "eligible_sessions": len(daily), "sessions_without_trade": int((~daily.has_trade).sum()),
        "mean_delta_usd_per_session": float(daily.delta_pnl_usd.mean()),
        "net_delta_usd": float(daily.delta_pnl_usd.sum()),
        "uncertainty": uncertainty(daily),
        "invalidation_intents": int(operations.invalidated.sum()),
        "invalidation_exits": int(modified.sum()),
        "stops_avoided": int((modified & baseline.reason.eq("stop")).sum()),
        "targets_missed": int((modified & baseline.reason.eq("target_touch")).sum()),
        "baseline_winners_hurt": int((baseline.net_usd.gt(0) & operations.delta_pnl_usd.lt(0)).sum()),
        "modified_net_baseline_usd": float(baseline.loc[modified, "net_usd"].sum()),
        "modified_net_c_usd": float(trades.loc[modified, "net_usd"].sum()),
        "by_year": {}, "by_direction": {},
    }
    for label, frame in daily.groupby(daily.date.str[:4]):
        result["by_year"][label] = {"sessions": len(frame), "trades": int(frame.has_trade.sum()),
                                   "baseline_usd": float(frame.net_usd_baseline.sum()),
                                   "variant_usd": float(frame.net_usd_c.sum()),
                                   "delta_usd": float(frame.delta_pnl_usd.sum())}
    for direction, name in ((1, "LONG"), (-1, "SHORT")):
        frame = operations.loc[baseline.direction.eq(direction)]
        result["by_direction"][name] = {"trades": len(frame), "baseline_usd": float(frame.net_usd_baseline.sum()),
                                       "variant_usd": float(frame.net_usd_c.sum()),
                                       "delta_usd": float(frame.delta_pnl_usd.sum())}
    return daily, operations, result
