"""Replay the frozen weighted MES local-extrema classifier on 2025 data."""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import UTC, date, datetime
import hashlib
import os
from pathlib import Path

import pandas as pd

from quant_trading.data import databento_mes
from quant_trading.research import (
    fvab_diagnostics, mes_local_extrema as labels, mes_local_extrema_features as features, mes_macd_mtf as macd,
    mes_ml_classifier as ml, mes_ml_multiclass as multi, mes_ml_profile as profile, mes_orb,
    run_mes_local_extrema_study as study, run_mes_ml_classifier as artifacts, run_mes_orb,
)
from quant_trading.research.catalog import Catalog, file_hash

PERIODS = {"Validación": "validación", "Test reservado": "out-of-sample"}
TICKS = (0, 1, 2)
EXTRAS = ("indicator.csv", "quality_report.json", "run_manifest.json")
HIGHER_RISK_LIMIT = 16.5
DESIGN_SESSION = "2025-03-03"


def prepare_data(dataset, catalog, experiment_id):
    first_day = labels.PARTITIONS["Entrenamiento"][0]
    last_day = labels.PARTITIONS["Test reservado"][1]
    first, cutoff = (pd.Timestamp(day, tz=mes_orb.NY).tz_convert("UTC") for day in (first_day, last_day))
    original, labeled, _ = labels.read_review(catalog, experiment_id)
    dataset, _, quality, snapshot = artifacts.inspect_snapshot(dataset, catalog.path.parent)
    if any(original["dataset"].get(key) != value for key, value in snapshot.items()):
        raise ValueError("El snapshot debe coincidir con el utilizado para etiquetar")
    query = snapshot["query"]
    if first.value < query["start"] or cutoff.value > query["end"]:
        raise ValueError("El snapshot no cubre el test reservado")
    raw = databento_mes.load_mes_bars(first, cutoff, directory=dataset)
    if raw.empty or not raw.bar_start_utc.between(first, cutoff, inclusive="left").all():
        raise ValueError("Lectura vacía o fuera del intervalo congelado")
    prepared = macd.prepare(raw, date.fromisoformat(first_day), date.fromisoformat(first_day),
                            date.fromisoformat(last_day), labels.TIMEFRAME,
                            {row["date"] for row in quality.get("provider_non_available_dates", [])},
                            execution_minutes=labels.TIMEFRAME)
    review_end = labels.PARTITIONS["Validación"][1]
    reviewed = prepared.indicator.loc[prepared.indicator.session.lt(review_end), labels.BAR_COLUMNS]
    pd.testing.assert_frame_equal(reviewed, labeled[labels.BAR_COLUMNS], check_dtype=False, check_exact=True)
    return dataset, prepared, raw, snapshot


def scoped_replay(prepared, start, end):
    sessions = [row.copy() for row in prepared.sessions if start <= row["date"] < end]
    windows = {}
    for row in sessions:
        window = prepared.windows.get(row["date"])
        if window is None:
            continue
        opening, bars, _ = window
        if opening + macd.FULL_SESSION_LIQUIDATION not in bars.index:
            row["issue"] = "missing_1555_bar"
        else:
            windows[row["date"]] = window
    if not windows:
        raise ValueError(f"No hay sesiones con barra de liquidación entre {start} y {end}")
    return replace(prepared, sessions=sessions, windows=windows)


def frozen_predictions(catalog, experiment_id, indicator):
    from lightgbm import Booster

    folder = study.study_path(catalog, experiment_id)
    manifest = artifacts.verify_bundle(folder, study.KIND, study.FILES)
    config = artifacts.load_json(folder / "config.json")
    report = artifacts.load_json(folder / "result.json")
    expected_dates = {name: list(labels.PARTITIONS[name]) for name in labels.REVIEW_PARTITIONS}
    label_manifest = labels.travel_path(catalog, experiment_id, propagate=True) / "manifest.json"
    if (config["model"]["class_weight"] != "balanced" or "resampling" in config
            or config["threshold"] != study.THRESHOLD or config["partitions"] != expected_dates
            or config["source_manifest_sha256"] != file_hash(label_manifest)):
        raise ValueError("Se requiere el modelo congelado con pesos por clase y sus etiquetas originales")
    columns = report["winner"]["features"].split(", ")
    matrix = features.build_features(indicator)
    archived_features = pd.read_parquet(folder / "features.parquet")[list(features.FEATURE_COLUMNS)]
    pd.testing.assert_frame_equal(matrix.loc[archived_features.index], archived_features, check_exact=True)
    booster = Booster(model_file=str(folder / multi.MODEL_FILE))
    scores = multi.score_feature_subset(booster, matrix, config["threshold"], columns)
    validation = pd.read_parquet(folder / "validation.parquet")
    pd.testing.assert_frame_equal(scores.loc[validation.index], validation[scores.columns], check_exact=False,
                                  rtol=1e-12, atol=1e-12)
    print("Modelo, variables y predicciones archivadas de validación verificados.", flush=True)
    return matrix, scores, validation.filtered_target, {
        "id": manifest["id"], "source_manifest_sha256": file_hash(folder / "manifest.json"),
        "booster_sha256": file_hash(folder / multi.MODEL_FILE), "selected_subset": report["winner"]["subset"],
        "feature_columns": columns, "threshold": config["threshold"], "class_weight": "balanced",
    }


def validate_execution(trades):
    if trades.empty:
        return
    ordered = trades.sort_values("entry_utc")
    if ordered.entry_utc.lt(ordered.exit_utc.shift()).any():
        raise ValueError("El replay produjo posiciones simultáneas")
    sessions = ordered.entry_utc.dt.tz_convert(mes_orb.NY)
    clock = sessions.dt.strftime("%H:%M")
    exits = ordered.exit_utc.dt.tz_convert(mes_orb.NY)
    if (not clock.between("10:00", "15:30").all() or exits.dt.strftime("%H:%M").gt("15:55").any()
            or not sessions.dt.date.eq(exits.dt.date).all() or not ordered.entry_utc.eq(ordered.signal_utc).all()):
        raise ValueError("El replay no respetó la siguiente apertura y el horario de ejecución")


def matched_control(runs, config, period):
    control_rules = config["rules"] | {"risk_points": [2, macd.Policy.max_entry_risk_points]}
    fields = ("experiment", "mode", "start_ny", "end_ny_exclusive", "dataset", "model", "assumptions")
    matches = [
        run for run in runs if run["status"] == "completed" and run["config"].get("period") == period
        and run["config"].get("rules") == control_rules
        and all(run["config"].get(key) == config[key] for key in fields)
    ]
    if len(matches) != 1:
        raise ValueError("Se requiere un único control archivado de 12 puntos con el mismo modelo, datos y costes")
    return matches[0]


def paired_risk_metrics(control, trades, scoped, equity):
    paired, comparison = fvab_diagnostics.compare(
        control, trades, scoped.sessions, equity, "max_risk_16_5",
        allow_multiple_trades=True, allow_multiple_control_trades=True,
    )
    core_metrics = ("trades", "net_profit_usd", "profit_factor", "max_drawdown_usd", "win_rate", "expectancy_usd")
    comparison["baseline"] = {key: control["metrics"][key] for key in core_metrics}
    group = paired.loc[paired.date.ne(DESIGN_SESSION)]
    comparison["excluding_design_session"] = {
        "baseline_usd": float(group.baseline.sum()), "variant_usd": float(group.variant.sum()),
        "delta_usd": float(group.delta_pnl_usd.sum()), "sessions": len(group),
    }
    return paired, comparison


def run_period(catalog, experiment_id, dataset, prepared, predictions, chart, name, metadata, model, context, *,
               higher_risk=False):
    first, last = labels.PARTITIONS[name]
    scoped = scoped_replay(prepared, first, last)
    directory = labels.bundle_path(catalog, experiment_id).parent / "backtests"
    quality = {
        "sessions": scoped.sessions, "eligible_sessions": len(scoped.windows),
        "excluded_sessions": dict(Counter(row["issue"] for row in scoped.sessions if row["issue"])),
    }
    limit = HIGHER_RISK_LIMIT if higher_risk else macd.Policy.max_entry_risk_points
    period = "exploración" if higher_risk and name == "Test reservado" else PERIODS[name]
    controls = catalog.runs(experiment_id) if higher_risk else ()
    for ticks in TICKS:
        assumptions = mes_orb.Assumptions(commission_per_side=.75, slippage_ticks=ticks)
        config = {
            "experiment": labels.STRATEGY, "mode": "historical_research", "period": period,
            "start_ny": first, "end_ny_exclusive": last, "dataset": metadata, "context": context,
            "assumptions": {"commission_per_side": assumptions.commission_per_side, "slippage_ticks": ticks,
                            "contracts": assumptions.contracts, "initial_equity": assumptions.initial_equity},
            "model": model, "rules": {
                "execution_mode": "single_timeframe", "indicator_minutes": 5, "execution_minutes": 5,
                "confidence_threshold": model["threshold"], "feature_columns": model["feature_columns"],
                "entry_start_ny": "10:00", "entry_end_inclusive_ny": "15:30", "session_close_ny": "15:55",
                "atr_wilder": 14, "atr_stop_multiple": 1.5, "risk_points": [2, limit], "reward_risk": 2,
                "trailing_stop": ml.TRAILING_STOP_RULES, "max_entries_per_session": None, "max_concurrent_positions": 1,
                "fill_policy": "next five-minute open; stop first in ambiguous OHLC; limit target at order price",
            },
        }
        if higher_risk:
            control = matched_control(controls, config, PERIODS[name])
            config["control_run_id"] = control["id"]
            config["design_session_ny"] = DESIGN_SESSION
        run_id = artifacts.digest(config)
        path = directory / run_id
        fresh = not path.exists()
        if fresh:
            start, end = map(date.fromisoformat, (first, last))
            signals, trades, equity = ml.replay(scoped, predictions, start, assumptions,
                                               max_entries=None, full_session=True, trailing_stop=True,
                                               max_entry_risk_points=limit)
            validate_execution(trades)
            metrics = artifacts.finance(trades, equity, signals, start, end, len(scoped.windows))
            by_day = pd.to_datetime(trades.entry_utc, utc=True).dt.tz_convert(mes_orb.NY).dt.strftime("%Y-%m-%d")
            daily = trades.groupby(by_day).net_usd.agg(["size", "sum"])
            metrics["trailing_stop"] = {
                "trades_with_adjustments": int(trades.trailing_stop_moves.gt(0).sum()),
                "trades_with_multiple_adjustments": int(trades.trailing_stop_moves.gt(1).sum()),
                "trailing_stop_exits": int(trades.reason.eq("trailing_stop").sum()),
            }
            metrics["session_activity"] = {
                "with_trades": len(daily), "with_reentries": int(daily["size"].gt(1).sum()),
                "max_trades_in_session": int(daily["size"].max()) if len(daily) else 0,
                "per_session": {day: {"trades": int(row["size"]), "net_usd": float(row["sum"])}
                                for day, row in daily.iterrows()},
            }
            metrics["diagnostics"] = {"entry_decisions": dict(Counter(signals.status)),
                                      "session_exclusions": quality["excluded_sessions"]}
            if higher_risk:
                paired, metrics["paired_risk_comparison"] = paired_risk_metrics(control, trades, scoped, equity)

            def extra(folder):
                chart.loc[chart.session.lt(last)].to_csv(folder / "indicator.csv")
                artifacts.dump(folder / "quality_report.json", quality)
                if higher_risk:
                    paired.to_csv(folder / "paired_sessions.csv", index=False)
                artifacts.dump(folder / "run_manifest.json", {
                    "run_id": run_id, "sha256": {file.name: file_hash(file) for file in sorted(folder.iterdir())},
                })

            extras = (*EXTRAS, "paired_sessions.csv") if higher_risk else EXTRAS
            run_mes_orb.publish_run(path, config, metrics, signals, trades, equity, extra=extra, extra_files=extras)
        fvab_diagnostics.verified_sessions({"id": run_id, "artifact_dir": path})
        catalog.import_run(experiment_id, path, dataset=dataset, period_class=period,
                           git_dirty=context["git_dirty"], executed_at=datetime.now(UTC).isoformat() if fresh else None)
        metrics = artifacts.load_json(path / "metrics.json")
        print(f"{name} | {ticks} ticks | {run_id[:10]} | {metrics['trades']} operaciones | "
              f"P&L {metrics['net_profit_usd']:+.2f} USD | drawdown {metrics['max_drawdown_usd']:.2f} USD", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--risk-16-5", action="store_true", help="Compara el máximo de 16,50 puntos con 12 puntos")
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    catalog = Catalog()
    experiment = next((item for item in catalog.experiments(include_archived=False)
                       if item["name"] == labels.STRATEGY), None)
    if experiment is None:
        parser.error("Falta el experimento con el modelo y las etiquetas archivados")
    experiment_id = experiment["id"]
    dataset, prepared, raw, snapshot = prepare_data(args.dataset, catalog, experiment_id)
    matrix, scores, validation_labels, model = frozen_predictions(catalog, experiment_id, prepared.indicator)
    indicator = prepared.indicator
    legacy = ml.features(indicator)
    predictions = indicator[["session", "bar_open_utc", "close", "atr"]].join(legacy).join(scores)
    chart = indicator.join(legacy).join(matrix[model["feature_columns"]]).join(scores)
    chart["target"] = validation_labels
    chart["decision"] = chart.pred_long.map({1: "LONG", 0: "FLAT"}).mask(chart.pred_short.eq(1), "SHORT")
    chart.loc[chart.confidence_rejected, "decision"] = "LOW_CONFIDENCE"
    decision_context = artifacts.code_context()
    for source in (__file__, features.__file__, profile.__file__, labels.__file__):
        decision_context["code_sha256"][Path(source).name] = file_hash(source)
    for name in PERIODS:
        first, last = labels.PARTITIONS[name]
        cutoff = pd.Timestamp(last, tz=mes_orb.NY).tz_convert("UTC")
        price_history = raw.loc[raw.bar_start_utc.lt(cutoff)]
        metadata = snapshot | {
            "start_ny": first, "end_ny_exclusive": last, "warmup_first_ny": labels.PARTITIONS["Entrenamiento"][0],
            "cutoff_read_utc": str(cutoff), "rows_including_warmup": len(price_history),
            "selected_bars_sha256": hashlib.sha256(pd.util.hash_pandas_object(price_history, index=False).to_numpy()).hexdigest(),
        }
        run_period(catalog, experiment_id, dataset, prepared, predictions, chart, name, metadata, model, decision_context,
                   higher_risk=args.risk_16_5)


if __name__ == "__main__":
    main()
