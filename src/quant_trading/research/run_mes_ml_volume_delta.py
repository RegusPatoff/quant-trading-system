"""Train and evaluate the MES VOLUME model with extrema labels and estimated volume delta."""

import argparse
from datetime import timedelta
import os
from pathlib import Path

import pandas as pd

from quant_trading.research import fvab_diagnostics, mes_ml_classifier as ml, mes_ml_extrema as extrema, mes_orb
from quant_trading.research import mes_ml_feature_engine as engine, mes_ml_multiclass as multi
from quant_trading.research import run_mes_holdout_2026 as holdout, run_mes_ml_classifier as runner
from quant_trading.research import run_mes_macd_mtf as archive
from quant_trading.research.catalog import Catalog, file_hash

NAME = "MES-ML-EXTREMA-VOLUME-DELTA-001"
BASE_RISK = 12
RISK15_NAME = f"{NAME}-RISK15"
ATR1_H5_NAME = f"{NAME}-ATR1-H5"
BASE_MODEL_ID = "5a84f6f13e803f12efd07fb7ac5b235bf927ad54799c3d562ab374f9c0ea4bf7"
PHASE_2026 = "retrospective_2026"
THRESHOLD = .65
TICKS = (0, 1, 2)
FEATURES = [*ml.FEATURE_COLUMNS, *engine.columns("VOLUME"), "volume_delta"]
LABEL_RULES = extrema.LABEL_RULES | {
    "version": "2.0.0", "exit": "initial stop, trailing stop or scheduled liquidation",
    "take_profit": None, "opposite_ml_exit": False, "contracts": 1,
}
RULES = archive.FULL_SESSION_RULES | {
    "execution_mode": "single_timeframe", "indicator_minutes": 5, "execution_minutes": 5,
    "atr_wilder": 14, "atr_stop_multiple": 1.5, "risk_points": [2, BASE_RISK], "reward_risk": None,
    "take_profit": None, "trailing_stop": ml.TRAILING_STOP_RULES,
    "opposite_ml_exit": True, "same_open_reversal": True, "max_entries_per_session": None,
    "max_concurrent_positions": 1, "maximum_gross_contracts": 2, "confidence_threshold": THRESHOLD,
    "feature_group": "VOLUME-DELTA", "feature_version": "1.0.0", "feature_columns": FEATURES,
    "label_rules": LABEL_RULES, "feature_rules": engine.RULES | {
        "volume_delta": "closed 5m OHLCV volume times sign(close - open), zero on ties",
    },
    "fill_policy": "next exact 5m open; an active opening stop has priority over an opposite prediction",
}
METRICS = ("net_profit_usd", "max_drawdown_usd", "trades", "profit_factor", "win_rate",
           "expectancy_usd", "eligible_sessions")
REPORT_FILES = ("runs.csv", "volume_comparisons.csv", "config.json")


def strategy_rules(risk_limit, atr1_h5=False):
    if atr1_h5:
        trailing = ml.TRAILING_STOP_RULES | {"first_adjustment": "entry_fill", "updates": "new favorable closing extreme"}
        return ATR1_H5_NAME, RULES | {
            "entry_start_ny": "10:00", "atr_stop_multiple": 1., "risk_points": [None, None],
            "trailing_stop": trailing,
            "label_rules": LABEL_RULES | {
                "version": "3.0.0", "atr_stop_multiple": 1., "max_entry_risk_points": None,
                "min_entry_risk_points": None, "wick_candidate_radius_bars": 2, "holding_bars": 5,
                "exit": "initial stop, trailing stop, next open after five complete bars or scheduled liquidation",
                "trailing_stop": trailing,
            },
        }
    if risk_limit == BASE_RISK:
        return NAME, RULES
    return RISK15_NAME, RULES | {
        "risk_points": [2, risk_limit], "label_rules": LABEL_RULES | {"max_entry_risk_points": risk_limit},
    }


def feature_matrix(market, metadata):
    start, end = (metadata[key] for key in ("start_ny", "end_ny_exclusive"))
    bars = market.indicator
    current = bars.loc[bars.session.between(start, end, inclusive="left")]
    values = ml.features(bars, feature_group="ALL", timeframe=5)
    return current[runner.META].join(values[FEATURES[:-1]]).join(engine.estimated_volume_delta(current)).dropna(
        subset=ml.FEATURE_COLUMNS,
    )


def phase_data(market, metadata, rules):
    matrix = feature_matrix(market, metadata)
    regular = market.indicator.loc[market.indicator.session.isin(market.windows)]
    label_rules = rules["label_rules"]
    risk_limit = rules["risk_points"][1]
    _, outcomes = ml.net_pnl_labels(
        market, matrix, full_session=True, trailing_stop=True, take_profit=False,
        max_entry_risk_points=BASE_RISK if risk_limit is None else risk_limit,
        label_horizon_bars=label_rules.get("holding_bars"),
    )
    target, events = extrema.label(matrix, regular, outcomes, wick_radius=label_rules["wick_candidate_radius_bars"])
    return matrix, target, events


def persist_phase(path, phase, model_id, sample, scores):
    matrix, target, events = sample
    report = runner.labeled_report(scores, target, events, None, multiclass=True)
    report["predictive_study"] = multi.predictive_study_metrics(target, scores)
    report["extrema_outcomes"] = events.groupby("direction").label_status.value_counts().unstack(fill_value=0).to_dict()
    candidates = events.loc[events.close_extremum_zone | events.wick_extremum]
    report["extrema_candidates"] = {}
    for side, direction in ml.SIDES.items():
        subset = candidates.loc[candidates.direction.eq(direction)]
        kept = int(subset.label_status.isin(("labeled_close", "labeled_wick")).sum())
        report["extrema_candidates"][side] = {"initial": len(subset), "kept": kept, "removed": len(subset) - kept}
    runner.persist_phase(path, phase, matrix, target, events, scores, report, model_id)


def train(output, market, metadata, context, name, rules):
    phase = "training"
    config = {"experiment": name, "training": metadata, "timeframe": 5, "class_order": multi.CLASSES,
              "features": FEATURES, "rules": rules, "class_weight": "balanced",
              "model_options": multi.MODEL_OPTIONS, "context": context}
    directory = output / "models" / runner.digest(config)

    def write(path):
        sample = phase_data(market, metadata, rules)
        matrix, target, _ = sample
        print(f"Etiquetas de entrenamiento: {target.value_counts().to_dict()}", flush=True)
        model = multi.fit_feature_subset(matrix, target, FEATURES, class_weight="balanced")
        model.booster_.save_model(str(path / multi.MODEL_FILE))
        booster = runner.load_model(path, ml.MULTICLASS_2R)
        scores = multi.score_feature_subset(booster, matrix, THRESHOLD, FEATURES)
        pd.testing.assert_frame_equal(scores, multi.score_feature_subset(model.booster_, matrix, THRESHOLD, FEATURES))
        persist_phase(path, phase, directory.name, sample, scores)
        runner.dump(path / "training.json", config | {"model_id": directory.name, "roundtrip_verified": True})

    runner.publish_bundle(directory, "training", (*runner.DATA_FILES, multi.MODEL_FILE, "training.json"), write)
    return directory


def predict(output, market, metadata, model, phase, context, rules):
    config = {"phase": phase, "dataset": metadata, "model_id": model.name, "context": context,
              "training_manifest_sha256": file_hash(model / "manifest.json")}
    directory = output / "predictions" / model.name / runner.digest(config)

    def write(path):
        sample = phase_data(market, metadata, rules)
        scores = multi.score_feature_subset(runner.load_model(model, ml.MULTICLASS_2R), sample[0], THRESHOLD, FEATURES)
        persist_phase(path, phase, model.name, sample, scores)
        runner.dump(path / "prediction_config.json", config)

    runner.publish_bundle(directory, "prediction", (*runner.DATA_FILES, "prediction_config.json"), write)
    return directory


def is_volume_reference(run):
    config = run["config"]
    return (config.get("candidate", {}).get("signal") == "VOLUME"
            or config.get("rules", {}).get("feature_group") in ("VOLUME", "VOLUME-VALUE"))


def volume_controls(runs, metadata, sessions, ticks):
    start, end = (metadata[key] for key in ("start_ny", "end_ny_exclusive"))
    for run in runs:
        config = run["config"]
        costs = config.get("assumptions", {})
        if (config.get("start_ny") == start and config.get("end_ny_exclusive") == end
                and config.get("dataset", {}).get("snapshot_report_sha256") == metadata["snapshot_report_sha256"]
                and config.get("rules", {}).get("execution_minutes") == 5
                and costs.get("slippage_ticks") == ticks and costs.get("commission_per_side") == .75
                and costs.get("exchange_fee_per_side", 0) == 0
                and run["metrics"].get("eligible_sessions") == sessions):
            yield run


def run_phase(catalog, output, experiment, dataset, market, metadata, phase, model, prediction, context, references, *,
              name, rules, require_controls=True, validation_protocol=None):
    reports = {"training": runner.load_json(model / "classification.json"),
               phase: runner.load_json(prediction / "classification.json")}
    archived = pd.read_parquet(prediction / "predictions.parquet")
    decisions = ["session", "bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS, *ml.DECISION_FIELDS,
                 "confidence_rejected"]
    start, end = (pd.Timestamp(metadata[key]).date() for key in ("start_ny", "end_ny_exclusive"))
    quality = {"sessions": market.sessions, "eligible_sessions": len(market.windows)}
    risk_limit = rules["risk_points"][1]
    paired_limits = name != NAME and require_controls
    for ticks in TICKS:
        assumptions = mes_orb.Assumptions(.75, ticks, contracts=2)
        costs = {"commission_per_side": .75, "exchange_fee_per_side": 0., "slippage_ticks": ticks,
                 "contracts": assumptions.contracts, "initial_equity": assumptions.initial_equity}
        controls = list(volume_controls(references, metadata, len(market.windows), ticks))
        best = max(controls, key=lambda run: run["metrics"]["net_profit_usd"], default=None)
        primary = best
        if paired_limits:
            baseline = [run for run in controls if run["config"].get("model_id") == BASE_MODEL_ID
                        and run["config"]["assumptions"] == costs and run["config"]["dataset"] == metadata]
            if len(baseline) != 1:
                raise ValueError(f"Falta el control de 12 puntos con el mismo dataset y costes para {phase}, {ticks} ticks")
            primary, = baseline
        config = {"experiment": name, "mode": "historical_research", "period": f"ml_{phase}", "dataset": metadata,
                  "start_ny": start.isoformat(), "end_ny_exclusive": end.isoformat(), "introduced_after_holdout": True,
                  "assumptions": costs, "rules": rules, "model_id": model.name, "prediction_id": prediction.name,
                  "training_manifest_sha256": file_hash(model / "manifest.json"),
                  "prediction_manifest_sha256": file_hash(prediction / "manifest.json"),
                  "classification_periods": sorted(reports), "context": context}
        if validation_protocol is not None:
            config["validation_protocol"] = validation_protocol
            config["classification_ranges"] = {"training": validation_protocol["training"],
                                                phase: [metadata["start_ny"], metadata["end_ny_exclusive"]]}
            config["comparison_status"] = "frozen_model_same_year" if primary else "no_archived_baseline"
        if primary:
            config["control_run_id"] = primary["id"]
        path = output / "runs" / "ML-EXTREMA-VOLUME-DELTA" / runner.digest(config)
        if not path.exists():
            signals, trades, equity = ml.replay(market, archived[decisions], start, assumptions, max_entries=None,
                                               full_session=True, trailing_stop=True, opposite_ml_exit=True,
                                               max_entry_risk_points=BASE_RISK if risk_limit is None else risk_limit,
                                               one_atr_uncapped=risk_limit is None)
            if (trades.entry_utc.iloc[1:].reset_index(drop=True) < trades.exit_utc.iloc[:-1].reset_index(drop=True)).any():
                raise ValueError("Se detectaron posiciones concurrentes")
            metrics = runner.finance(trades, equity, signals, start, end, len(market.windows))
            metrics["classification"] = reports
            metrics["exit_reasons"].update({reason: int(trades.reason.eq(reason).sum())
                                            for reason in ("trailing_stop", ml.OPPOSITE_ML_EXIT)})
            metrics["trailing_stop"] = {
                "trades_with_adjustments": int(trades.trailing_stop_moves.gt(0).sum()),
                "trades_with_multiple_adjustments": int(trades.trailing_stop_moves.gt(1).sum()),
                "total_adjustments": int(trades.trailing_stop_moves.sum()),
            }
            metrics["entry_decisions"] = {name: int(count) for name, count in signals.status.value_counts().items()}
            paired = None
            if paired_limits or (validation_protocol is not None and primary is not None):
                paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
                    primary, trades, market.sessions, equity, name, allow_multiple_trades=True,
                    allow_multiple_control_trades=True,
                )
                metrics["control_metrics"] = {key: primary["metrics"][key] for key in METRICS}
                metrics["directional_signals"] = int(signals.direction.ne(0).sum())
            chart = market.indicator[runner.META].join(
                archived[[*FEATURES, *ml.DECISION_FIELDS, *multi.SCORE_FIELDS, "target", "decision"]])
            archive.publish(path, config, metrics, signals, trades, equity, chart, quality, paired)
        fvab_diagnostics.verified_sessions({"id": path.name, "artifact_dir": path})
        catalog.import_run(experiment, path, dataset=dataset, period_class="exploración", git_dirty=context["git_dirty"])
        metrics = runner.load_json(path / "metrics.json")
        row = {"phase": phase, "ticks": ticks, "run_id": path.name, **{key: metrics[key] for key in METRICS},
               "long": metrics["long"], "short": metrics["short"], **metrics["exit_reasons"]}
        print(f"{phase} · {ticks} ticks · {row['trades']} operaciones · {row['net_profit_usd']:+.2f} USD · "
              f"DD {row['max_drawdown_usd']:.2f} · {path.name[:10]}", flush=True)
        if paired_limits:
            print(f"  Delta frente a 12 puntos: {row['net_profit_usd'] - primary['metrics']['net_profit_usd']:+.2f} USD",
                  flush=True)
        if name == ATR1_H5_NAME and best is not None:
            print(f"  Mejor control VOLUME: {best['metrics']['net_profit_usd']:+.2f} USD ({best['id'][:10]})"
                  f" · {len(controls)} controles comparables", flush=True)
        comparisons = [{"phase": phase, "ticks": ticks, "run_id": path.name, "control_id": control["id"],
                        "control_strategy": control["name"], "control_contracts": control["config"]["assumptions"]["contracts"],
                        **{f"control_{key}": control["metrics"].get(key) for key in METRICS},
                        "pnl_delta_usd": row["net_profit_usd"] - control["metrics"]["net_profit_usd"],
                        "drawdown_delta_usd": row["max_drawdown_usd"] - control["metrics"]["max_drawdown_usd"]}
                       for control in controls]
        yield row, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--risk-limit", type=int, choices=(BASE_RISK, 15), default=BASE_RISK)
    variants.add_argument("--atr1-h5", action="store_true", help="Stop de 1 ATR sin límite y etiquetas de cinco velas")
    args = parser.parse_args()
    if not args.dataset:
        parser.error("Se requiere --dataset o MES_PARQUET_DIR")
    catalog = Catalog()
    completed = [run for run in catalog.runs() if run["status"] == "completed"]
    name, rules = strategy_rules(args.risk_limit, args.atr1_h5)
    related = None
    if name == NAME:
        references = [run for run in completed if is_volume_reference(run)]
    else:
        references = [run for run in completed if run["name"] == NAME and run["config"].get("model_id") == BASE_MODEL_ID]
        if len(references) != len(TICKS) * (len(runner.EVALUATION) + 1):
            raise ValueError("Se requieren las nueve ejecuciones de 12 puntos del modelo de referencia")
        related = references[0]["experiment_id"]
        if args.atr1_h5:
            references += [run for run in completed if is_volume_reference(run) or run["name"] == RISK15_NAME]
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, runner.ROOT)
    end = holdout.coverage_end(snapshot["query"]["end"])
    context = runner.feature_context(runner.code_context())
    for source in (__file__, extrema.__file__, holdout.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    print(f"Preparando las etiquetas de entrenamiento de 2019–2022 · {name}.", flush=True)
    market, metadata = runner.prepare_phase("training", 5, dataset, quality, snapshot)
    model = train(output, market, metadata, context, name, rules)
    del market
    print(f"Modelo verificado: {model.name}", flush=True)
    experiment = next((row["id"] for row in catalog.experiments() if row["name"] == name), None)
    if experiment is None:
        variant = "1 ATR y etiquetas de 5 velas" if args.atr1_h5 else f"límite de {args.risk_limit} pt"
        experiment = catalog.create(name, f"MES LightGBM · extremos rentables y VOLUME con delta · {variant}",
                                    "Futuros CME",
                                    "Evaluar extremos rentables con un modelo direccional y trailing sin objetivo fijo.",
                                    instrument="MES", tags=("MES", "ML", "VOLUME", "extrema"), related_id=related)
    rows, comparisons = [], []
    for phase in (*runner.EVALUATION, PHASE_2026):
        print(f"Preparando {phase}.", flush=True)
        if phase == PHASE_2026:
            market, metadata = holdout.load_market(dataset, quality, snapshot, holdout.START, end,
                                                   holdout.START - timedelta(days=14))
        else:
            market, metadata = runner.prepare_phase(phase, 5, dataset, quality, snapshot)
        prediction = predict(output, market, metadata, model, phase, context, rules)
        for row, matched in run_phase(catalog, output, experiment, dataset, market, metadata, phase, model, prediction,
                                      context, references, name=name, rules=rules):
            rows.append(row)
            comparisons.extend(matched)

    config = {"experiment": name, "risk_limit_points": rules["risk_points"][1], "model_id": model.name,
              "runs": [row["run_id"] for row in rows],
              "control_ids": sorted({row["control_id"] for row in comparisons}), "snapshot": snapshot,
              "coverage_end_exclusive": end.isoformat(), "introduced_after_holdout": True}
    report = output / "volume_delta_study" / runner.digest(config)

    def write(path):
        pd.DataFrame(rows).to_csv(path / "runs.csv", index=False)
        pd.DataFrame(comparisons).to_csv(path / "volume_comparisons.csv", index=False)
        runner.dump(path / "config.json", config)

    runner.publish_bundle(report, "mes-volume-delta-results", REPORT_FILES, write)
    print(f"Informe verificado: {report}", flush=True)


if __name__ == "__main__":
    main()
