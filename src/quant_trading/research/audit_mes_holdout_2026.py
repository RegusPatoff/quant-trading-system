"""Audit strategy trades from the completed 2026 holdout without changing the backtests."""

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from quant_trading.research import mes_orb, run_mes_ml_classifier as runner
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import read_table

TIMES = ("signal_utc", "entry_utc", "exit_utc")
KEY = ["signal_utc", "direction"]
PAIRINGS = {
    "concurrencia": ("MES-ML-VOLUME-065-2POS-2MES", "MES-ML-VOLUME-065-1POS-2MES"),
    "horario": ("MES-ML-VOLUME-065-2POS-2MES", "MES-ML-EXECUTION-001-VOLUME-0677e94999"),
    "salidas_manana": ("MES-ML-EXECUTION-001-VOLUME-0677e94999", "MES-ML-EXECUTION-001-VOLUME-e3cffa9ac6"),
    "salidas_completo": ("MES-ML-VOLUME-065-2POS-2MES", "MES-COMMON-EXITS-001-e377e66bdc-FULL"),
    "umbral": ("MES-ML-VOLUME-065-2POS-2MES", "MES-ML-VOLUME-070-2POS-2MES"),
    "vwap_all": ("MES-COMMON-EXITS-001-8f8fde498f-FULL", "MES-COMMON-EXITS-001-58cc0648b8-FULL"),
}


def model_key(config):
    source = config.get("provenance", {})
    model = config.get("model_id") or config.get("model") or source.get("refitted_model") or source.get("original_model")
    if isinstance(model, dict):
        model = model["id"]
    return model or f"regla:{config['candidate']['signal']}"


def trading_rows(run):
    trades = read_table(run, "trades.csv", TIMES)
    metrics = run["metrics"]
    if (len(trades) != metrics["trades"] or abs(trades.net_usd.sum() - metrics["net_profit_usd"]) > 1e-8
            or not (trades.gross_usd - trades.fees_usd - trades.net_usd).abs().le(1e-8).all()
            or trades.duplicated(KEY).any() or not trades.entry_utc.eq(trades.signal_utc).all()):
        raise ValueError(f"Las operaciones del run {run['id'][:10]} difieren de sus métricas")
    local = trades.entry_utc.dt.tz_convert(mes_orb.NY)
    trades = trades.assign(
        year=local.dt.year, month=local.dt.strftime("%Y-%m"), ny_hour=local.dt.strftime("%H:00"),
        schedule=local.dt.hour.lt(12).map({True: "10:00–11:55", False: "12:00–15:30"}),
        side=trades.direction.map({1: "LONG", -1: "SHORT"}),
        confidence=trades.score_long.where(trades.direction.eq(1), trades.score_short),
        net_per_contract=trades.net_usd / trades.contracts,
        favorable_half_r=trades.mfe_r.ge(.5), favorable_one_r=trades.mfe_r.ge(1.),
        favorable_one_r_then_loss=trades.mfe_r.ge(1.) & trades.net_usd.lt(0),
    )
    return trades


def economics(frame):
    net = frame.net_usd
    wins = net.loc[net.gt(0)]
    losses = net.loc[net.lt(0)]
    return {
        "trades": len(frame), "net_usd": float(net.sum()), "mean_usd": net.mean(),
        "mean_usd_per_contract": frame.net_per_contract.mean(), "mean_r": frame.net_r.mean(),
        "winners": len(wins), "losers": len(losses), "win_rate": net.gt(0).mean(),
        "profit_factor": wins.sum() / -losses.sum() if len(losses) else None,
        "mfe_r": frame.mfe_r.mean(), "mae_r": frame.mae_r.mean(),
        "median_minutes": frame.duration_minutes.median(),
        "reached_half_r": int(frame.favorable_half_r.sum()), "reached_one_r": int(frame.favorable_one_r.sum()),
        "reached_one_r_then_lost": int(frame.favorable_one_r_then_loss.sum()),
        **{f"net_without_top_{n}": float(net.sum() - wins.nlargest(n).sum()) for n in (1, 3, 5)},
    }


def stratify(frame):
    dimensions = {
        "year": frame.year, "month": frame.month, "entry_hour_ny": frame.ny_hour, "session_block": frame.schedule,
        "side": frame.side, "exit": frame.reason,
        "side_and_hour": frame.side + " " + frame.ny_hour,
        "initial_risk_points": pd.cut(frame.initial_risk_points, [0, 4, 6, 8, 10, 12, 24]),
        "confidence": pd.cut(frame.confidence, [0, .55, .60, .65, .70, .75, .8, 1.01], right=False)
                        .astype("string").fillna("regla sin score"),
        "mfe_r": pd.cut(frame.mfe_r, [0, .5, 1, 1.5, 2., float("inf")], right=False),
        "position_vs_ema9": (frame.price_vs_ema9 * frame.direction).gt(0).map({True: "a favor", False: "resto"}),
    }
    return [{"dimension": name, "bucket": str(bucket), **economics(sample)}
            for name, values in dimensions.items() for bucket, sample in frame.groupby(values, observed=True)]


def pair_rows(base, variant):
    fields = KEY + ["entry_utc", "exit_utc", "entry", "net_usd", "reason", "mfe_r", "mae_r", "net_r"]
    paired = base[fields].merge(variant[fields], on=KEY, how="outer", suffixes=("_base", "_variant"),
                               indicator=True, validate="one_to_one")
    common = paired["_merge"].eq("both")
    if not paired.loc[common, "entry_base"].eq(paired.loc[common, "entry_variant"]).all():
        raise ValueError("Las operaciones emparejadas tienen otro precio de entrada")
    paired["delta_usd"] = paired.net_usd_variant.fillna(0.) - paired.net_usd_base.fillna(0.)
    paired["exit_transition"] = paired.reason_base.fillna("sin entrada") + " → " + paired.reason_variant.fillna("sin entrada")
    paired["closed_before_original"] = paired.exit_utc_variant.lt(paired.exit_utc_base)
    return paired


def pair_summary(frame):
    shared = frame.loc[frame["_merge"].eq("both")]
    return {
        "net_base": frame.net_usd_base.sum(), "net_variant": frame.net_usd_variant.sum(),
        "delta_usd": frame.delta_usd.sum(), "matched": len(shared),
        "matched_pnl_delta": shared.delta_usd.sum(),
        "matched_improved": int(shared.delta_usd.gt(0).sum()), "matched_worsened": int(shared.delta_usd.lt(0).sum()),
        "base_only": int(frame["_merge"].eq("left_only").sum()),
        "base_only_net": frame.loc[frame["_merge"].eq("left_only"), "net_usd_base"].sum(),
        "variant_only": int(frame["_merge"].eq("right_only").sum()),
        "variant_only_net": frame.loc[frame["_merge"].eq("right_only"), "net_usd_variant"].sum(),
        "target_lost_by_early_exit": int((shared.reason_base.eq("target_touch")
                                          & shared.closed_before_original & shared.reason_variant.ne("target_touch")).sum()),
        "stop_saved_by_early_exit": int((shared.reason_base.eq("stop")
                                         & shared.closed_before_original & shared.delta_usd.gt(0)).sum()),
    }


def summarize_by_model(operations):
    # Repeated copies of the same fill and exit contribute one outcome before taking the median per model and signal.
    distinct = operations.drop_duplicates(["model", *KEY, "exit_utc", "net_per_contract", "reason"])
    model_signals = distinct.groupby(["model", *KEY], as_index=False).agg(
        ny_hour=("ny_hour", "first"), side=("side", "first"), schedule=("schedule", "first"),
        net_r=("net_r", "median"), net_per_contract=("net_per_contract", "median"),
    )
    summaries = []
    for dimension in ("side", "ny_hour", "schedule"):
        for (model, bucket), frame in model_signals.groupby(["model", dimension], observed=True):
            summaries.append({"model": model, "dimension": dimension, "bucket": str(bucket),
                              "signals": len(frame), "mean_r": frame.net_r.mean(),
                              "mean_usd_per_contract": frame.net_per_contract.mean()})
    return model_signals, pd.DataFrame(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True, help="Identificador del estudio reservado que generó el ranking")
    args = parser.parse_args()
    catalog = Catalog()
    catalog_rows = catalog.runs()
    runs = {r["config"]["source_experiment"]: r for r in catalog_rows if r["config"].get("holdout_2026")
            and r["status"] == "completed" and r["config"]["selection_id"] == args.selection}
    if not runs:
        parser.error("La selección no tiene ejecuciones de 2026")
    output = runner.ROOT.resolve()
    source = output / "holdout_2026" / args.selection
    runner.verify_bundle(source, "mes-holdout-results", ("ranking.csv", "coverage.json"))
    if set(pd.read_csv(source / "ranking.csv").run_id) != {r["id"] for r in runs.values()}:
        raise ValueError("La lista del catálogo difiere del ranking")
    config = {"selection_id": args.selection, "analysis_sha256": file_hash(__file__),
              "input_manifest_sha256": file_hash(source / "manifest.json"),
              "runs": {name: run["id"] for name, run in runs.items()}}
    destination = output / "holdout_2026_audit" / runner.digest(config)
    reads = {}

    def trade_data(run):
        if run["id"] not in reads:
            reads[run["id"]] = trading_rows(run)
        return reads[run["id"]]

    summary, segments, operations = [], [], []
    for strategy, run in runs.items():
        trades = trade_data(run)
        context = {"strategy": strategy, "run_id": run["id"], "model": model_key(run["config"])}
        operations.append(trades.assign(**context))
        summary.append(context | economics(trades))
        segments.extend(context | row for row in stratify(trades))
    trades = pd.concat(operations, ignore_index=True)
    independent, by_model = summarize_by_model(trades)
    per_strategy = pd.DataFrame(summary).sort_values("net_usd", ascending=False)

    history = defaultdict(list)
    for run in catalog_rows:
        if run["status"] == "completed" and run["config"].get("period") in ("ml_validation", "ml_diagnostic"):
            if run["config"]["assumptions"]["slippage_ticks"] == 2:
                history[run["name"], run["config"]["period"]].append(run)
    paired_tables, paired_rows = [], []
    for label, (left, right) in PAIRINGS.items():
        for period in ("2026", "ml_validation", "ml_diagnostic"):
            if period == "2026":
                a, b = runs[left], runs[right]
            else:
                originals = [history[name, period] for name in (left, right)]
                if any(len(items) != 1 for items in originals):
                    raise ValueError(f"Falta control emparejado para {label} en {period}")
                a, b = (items[0] for items in originals)
            pair = pair_rows(trade_data(a), trade_data(b))
            context = {"comparison": label, "period": period, "base": left, "variant": right,
                       "base_id": a["id"], "variant_id": b["id"]}
            paired_tables.append(pair.assign(**context))
            paired_rows.append(context | pair_summary(pair))
    pairs = pd.DataFrame(paired_rows)
    pair_details = pd.concat(paired_tables, ignore_index=True)

    def write(folder):
        runner.dump(folder / "config.json", config | {"executions": len(runs), "trade_rows": len(trades),
                                                      "distinct_model_signals": len(independent)})
        per_strategy.to_csv(folder / "strategies.csv", index=False)
        pd.DataFrame(segments).to_csv(folder / "segments.csv", index=False)
        by_model.to_csv(folder / "model_segments.csv", index=False)
        pairs.to_csv(folder / "paired_summary.csv", index=False)
        pair_details.to_csv(folder / "paired_trades.csv", index=False)

    files = ("config.json", "strategies.csv", "segments.csv", "model_segments.csv", "paired_summary.csv",
             "paired_trades.csv")
    runner.publish_bundle(destination, "mes-holdout-trade-audit", files, write)
    print(f"{len(runs)} estrategias · {len(trades)} operaciones registradas · {len(independent)} señales modelo-timestamp "
          f"· {independent.model.nunique()} modelos/reglas", flush=True)
    print("Estrategias líderes y concentración:", flush=True)
    print(per_strategy.head(8)[["strategy", "trades", "net_usd", "net_without_top_1", "net_without_top_3",
                               "reached_half_r", "reached_one_r", "reached_one_r_then_lost"]].to_string(index=False))
    print("Comparaciones emparejadas, delta de variante menos control:", flush=True)
    print(pairs.drop(columns=["base", "variant", "base_id", "variant_id"]).to_string(index=False))
    print("Motivos emparejados de las salidas de mañana en 2026:", flush=True)
    morning = pair_details.loc[pair_details.comparison.eq("salidas_manana") & pair_details.period.eq("2026")]
    print(morning.groupby("exit_transition").delta_usd.agg(["size", "sum"]).to_string(), flush=True)
    print("Modelos con muestra por bloque horario:", flush=True)
    print(by_model.loc[by_model.dimension.eq("schedule") & by_model.signals.ge(10)].to_string(index=False), flush=True)
    print("Detalle por bloque, dirección, riesgo y confianza de VOLUME 0,65 completo:", flush=True)
    selected = pd.DataFrame(segments)
    view = selected.loc[selected.strategy.eq(PAIRINGS["concurrencia"][0]) & selected.dimension.isin(
        ["side", "session_block", "initial_risk_points", "confidence", "mfe_r"])]
    print(view[["dimension", "bucket", "trades", "net_usd", "mean_r"]].to_string(index=False), flush=True)
    print(f"Informe verificado: {destination}", flush=True)


if __name__ == "__main__":
    main()
