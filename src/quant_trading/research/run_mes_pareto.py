"""Local MES strategy search with chronological development and frozen finalists."""

import argparse
from dataclasses import asdict, dataclass, replace
from itertools import product
import os
from pathlib import Path

import pandas as pd

from quant_trading.research import fvab_diagnostics, mes_ml_classifier as ml, mes_ml_multiclass as multi, mes_orb
from quant_trading.research import run_mes_macd_mtf as archive, run_mes_ml_balanced as balanced
from quant_trading.research import run_mes_ml_classifier as runner, run_mes_ml_feature_ablation as ablation
from quant_trading.research import run_mes_ml_feature_study as study
from quant_trading.research.catalog import Catalog, file_hash

NAME = "MES-RESEARCH-PARETO-001"
DEVELOPMENT_START = "2020-01-01"
DEVELOPMENT_END = "2023-01-01"
SCREEN_TICKS = 2
MIN_TRADES_YEAR = 20
RULES = ("MACD_VALUE_BREAKOUT", "VALUE_REVERSION", "OPENING_RANGE_BREAKOUT")
RISK = {"indicator_minutes": 5, "execution_minutes": 5, "entry_start_ny": "10:00",
        "entry_end_inclusive_ny": "15:30", "session_close_ny": "15:55", "max_concurrent_positions": 1,
        "atr_stop_multiple": 1.5, "risk_points": [2, 12], "reward_risk": 2,
        "fill_policy": "next bar open after a closed signal; stops first in ambiguous bars; targets at limit"}
RULE_DEFINITIONS = {
    "MACD_VALUE_BREAKOUT": "MACD histogram crosses zero; the close is beyond the causal VAH/VAL",
    "VALUE_REVERSION": "price tests the causal VAL/VAH and closes back inside with matching candle body; "
                       "MACD histogram approaches zero from the corresponding side",
    "OPENING_RANGE_BREAKOUT": "first directional close beyond the completed 09:30–10:00 NY range",
}


@dataclass(frozen=True)
class Candidate:
    family: str
    signal: str
    direction: str
    min_score: float | None = None
    min_relative_volume: float | None = None
    trailing: bool = True
    max_entries: int | None = None

    @property
    def id(self):
        return runner.digest(asdict(self))[:12]


def rule_signals(matrix):
    """Use adjacent completed bars and pre-bar profile levels from the frozen feature archive."""
    adjacent = (matrix.session.eq(matrix.session.shift()) & matrix.segment.eq(matrix.segment.shift())
                & matrix.bar_open_utc.diff().eq(5 * mes_orb.MINUTE))
    hist = matrix.macd_diff
    prior = hist.shift().where(adjacent)
    at_vah = matrix.distance_vah_atr
    at_val = matrix.distance_val_atr
    val = matrix.close - at_val * matrix.atr
    vah = matrix.close - at_vah * matrix.atr
    opening = matrix.opening_range_position
    prev_opening = opening.shift().where(adjacent)
    return {
        RULES[0]: ((hist.gt(0) & prior.le(0) & at_vah.gt(0)).astype(int)
                   - (hist.lt(0) & prior.ge(0) & at_val.lt(0)).astype(int)),
        RULES[1]: ((matrix.low.le(val) & at_val.gt(0) & at_vah.le(0) & hist.lt(0) & hist.gt(prior)
                    & matrix.close.gt(matrix.open)).astype(int)
                   - (matrix.high.ge(vah) & at_vah.lt(0) & at_val.ge(0) & hist.gt(0) & hist.lt(prior)
                      & matrix.close.lt(matrix.open)).astype(int)),
        RULES[2]: ((opening.gt(1) & prev_opening.le(1)).astype(int)
                   - (opening.lt(0) & prev_opening.ge(0)).astype(int)),
    }


def action_scores(matrix, predictions, signals, candidate):
    if candidate.family == "ML":
        scores = multi.apply_confidence(predictions[candidate.signal], candidate.min_score)
        side = scores.pred_long - scores.pred_short
    else:
        side = signals[candidate.signal]
        if candidate.min_relative_volume is not None:
            side = side.where(matrix.relative_volume.ge(candidate.min_relative_volume), 0)
        scores = pd.DataFrame({"score_long": float("nan"), "score_short": float("nan")}, index=side.index)
    if candidate.direction != "both":
        side = side.where(side.eq(1 if candidate.direction == "long" else -1), 0)
    active = side.ne(0)
    scores = scores.assign(pred_long=side.eq(1).astype(int), pred_short=side.eq(-1).astype(int))
    fields = ["session", "bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS]
    return matrix.loc[active, fields].join(scores.loc[active, ml.DECISION_FIELDS])


def simulate(prepared, operative, candidate, start, ticks, *, screening=False):
    if screening:
        active = set(operative.session)
        prepared = replace(prepared, windows={day: window for day, window in prepared.windows.items() if day in active})
    return ml.replay(prepared, operative, pd.Timestamp(start).date(), mes_orb.Assumptions(.75, ticks),
                     max_entries=candidate.max_entries, full_session=True, trailing_stop=candidate.trailing)


def summarize_candidate(trades, equity):
    years = pd.to_datetime(trades.entry_utc, utc=True).dt.tz_convert(mes_orb.NY).dt.strftime("%Y")
    pnl, counts = trades.net_usd.groupby(years).sum(), years.value_counts()
    net = float(trades.net_usd.sum())
    drawdown = float(equity.drawdown_usd.max())
    return {"net_usd": net, "drawdown_usd": drawdown, "net_over_drawdown": net / max(drawdown, 1.),
            "positive_years": sum(float(pnl.get(year, 0.)) > 0 for year in ablation.YEARS),
            "min_trades_year": min(int(counts.get(year, 0)) for year in ablation.YEARS),
            "trades": len(trades), **{f"net_{year}": float(pnl.get(year, 0.)) for year in ablation.YEARS},
            **{f"trades_{year}": int(counts.get(year, 0)) for year in ablation.YEARS}}


def rank(row):
    return (row["min_trades_year"] >= MIN_TRADES_YEAR, row["positive_years"],
            row["net_over_drawdown"], row["net_usd"], -row["drawdown_usd"])


def frontier(rows):
    return [row for row in rows if not any(
        other["net_usd"] >= row["net_usd"] and other["drawdown_usd"] <= row["drawdown_usd"]
        and (other["net_usd"] > row["net_usd"] or other["drawdown_usd"] < row["drawdown_usd"]) for other in rows
    )]


def variants(models):
    directions = ("both", "long", "short")
    return [
        *(Candidate("ML", model, side, min_score=threshold)
          for model, side, threshold in product(models, directions, (.45, .55, .65))),
        *(Candidate("RULES", rule, side, min_relative_volume=volume)
          for rule, side, volume in product(RULES, directions, (None, 1.))),
    ]


def walk_forward(matrix, target, models):
    frames = {name: [] for name in models}
    for year in ablation.YEARS:
        past, current = matrix.session.lt(f"{year}-01-01"), matrix.session.str.startswith(year)
        for name, columns in models.items():
            model = multi.fit_feature_subset(matrix.loc[past], target.loc[past], columns, class_weight="balanced")
            scores = multi.score_feature_subset(model.booster_, matrix.loc[current], 0., columns)
            frames[name].append(scores)
        print(f"Predicciones walk-forward {year} · {int(current.sum())} velas", flush=True)
    return {name: pd.concat(parts) for name, parts in frames.items()}


def search(prepared, matrix, target, models, directory, config):
    def write(path):
        predictions = walk_forward(matrix, target, models)
        rules = rule_signals(matrix)
        dates = matrix.session.between(DEVELOPMENT_START, DEVELOPMENT_END, inclusive="left")
        current = matrix.loc[dates]
        signals = {name: signal.loc[dates] for name, signal in rules.items()}
        rows = []

        def evaluate(candidates, stage):
            for candidate in candidates:
                scores = action_scores(current, predictions, signals, candidate)
                _, trades, equity = simulate(prepared, scores, candidate, DEVELOPMENT_START,
                                             SCREEN_TICKS, screening=True)
                rows.append({"id": candidate.id, "stage": stage, "candidate": asdict(candidate),
                             **summarize_candidate(trades, equity)})
            print(f"{stage} · {len(rows)} candidatos evaluados", flush=True)

        grid = variants(models)
        evaluate([item for item in grid if item.family == "ML"], "barrido_ml")
        evaluate([item for item in grid if item.family == "RULES"], "barrido_reglas")
        refinements = []
        for family in ("ML", "RULES"):
            candidates = sorted((row for row in rows if row["candidate"]["family"] == family),
                                key=rank, reverse=True)[:3]
            for row in candidates:
                base = Candidate(**row["candidate"])
                refinements.extend(replace(base, trailing=trailing, max_entries=limit)
                                   for trailing, limit in ((False, None), (True, 2), (False, 2)))
        evaluate(refinements, "refinamiento")
        sampled = [row for row in rows if row["min_trades_year"] >= MIN_TRADES_YEAR]
        robust = [row for row in sampled if row["positive_years"] == len(ablation.YEARS)]
        viable = robust or [row for row in sampled if row["net_usd"] > 0] or sampled or rows
        pareto = frontier(viable)
        roles = {
            "BEST_ML": max((row for row in rows if row["candidate"]["family"] == "ML"), key=rank),
            "BEST_RULES": max((row for row in rows if row["candidate"]["family"] == "RULES"), key=rank),
            "MAX_PNL": max(pareto, key=lambda row: (row["net_usd"], -row["drawdown_usd"])),
            "MIN_DRAWDOWN": min(pareto, key=lambda row: (row["drawdown_usd"], -row["net_usd"])),
        }
        finalists = {}
        for role, row in roles.items():
            finalists.setdefault(row["id"], row | {"roles": []})["roles"].append(role)
        runner.dump(path / "selection.json", config | {"finalists": list(finalists.values()),
                    "candidates": len(rows), "profitable_each_year": len(robust),
                    "principle": "min 20 trades each year, positive years, net/max drawdown, net, lower drawdown"})
        table = pd.DataFrame([{**row, **row["candidate"], "pareto": row in pareto}
                              for row in sorted(rows, key=rank, reverse=True)])
        table.drop(columns="candidate").to_csv(path / "development.csv", index=False)

    runner.publish_bundle(directory, "mes-pareto-selection", ("selection.json", "development.csv"), write)
    return runner.load_json(directory / "selection.json")


def register(catalog, output, dataset, phase, prepared, metadata, candidate, roles, scores, control, provenance, context):
    ticks = control["config"]["assumptions"]["slippage_ticks"]
    name = f"{NAME}-{candidate.family}-{candidate.id}"
    spec = {"mode": "historical_research", "experiment": name, "period": f"ml_{phase}", "dataset": metadata,
            "start_ny": metadata["start_ny"], "end_ny_exclusive": metadata["end_ny_exclusive"], "context": context,
            "assumptions": control["config"]["assumptions"], "control_run_id": control["id"],
            "provenance": provenance, "roles": roles, "candidate": asdict(candidate),
            "rules": RISK | {"max_entries_per_session": candidate.max_entries,
                             "signal_definition": RULE_DEFINITIONS.get(candidate.signal, "balanced LightGBM, frozen 2R labels"),
                             "trailing_stop": ml.TRAILING_STOP_RULES if candidate.trailing else None}}
    path = output / "runs" / f"MP-{candidate.id}" / runner.digest(spec)
    fresh = not path.exists()
    if fresh:
        signals, trades, equity = simulate(prepared, scores, candidate, metadata["start_ny"], ticks)
        sessions = len(prepared.windows)
        metrics = runner.finance(trades, equity, signals, pd.Timestamp(metadata["start_ny"]).date(),
                                 pd.Timestamp(metadata["end_ny_exclusive"]).date(), sessions)
        paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
            control, trades, prepared.sessions, equity, candidate.family, allow_multiple_trades=True,
            allow_multiple_control_trades=True)
        quality = {"sessions": prepared.sessions, "eligible_sessions": sessions}
        indicator = prepared.indicator.join(scores[ml.DECISION_FIELDS])
        archive.publish(path, spec, metrics, signals, trades, equity, indicator, quality, paired)
    fvab_diagnostics.verified_sessions({"id": path.name, "artifact_dir": path})
    experiment = next((row["id"] for row in catalog.experiments() if row["name"] == name), None)
    if experiment is None:
        experiment = catalog.create(name, f"MES · {candidate.signal} · {candidate.direction}", "Futuros CME",
                                    "Finalista elegido en 2020–2022 por P&L y drawdown.",
                                    related_id=control["experiment_id"], tags=("MES", "Pareto", candidate.family),
                                    instrument="MES")
    runner.in_catalog(catalog, path, experiment, dataset, phase, context["git_dirty"], fresh)
    metrics = runner.load_json(path / "metrics.json")
    row = study.financial_row(phase, candidate.id, path, metrics)
    interval = metrics["paired_comparison"]["uncertainty"]["interval_95_usd"]
    row.update(family=candidate.family, signal=candidate.signal, direction=candidate.direction,
               control_net_usd=control["metrics"]["net_profit_usd"], phase=phase,
               delta_ci_low=interval[0] if interval else None, delta_ci_high=interval[1] if interval else None,
               by_year=metrics["breakdowns"].get("year", {}))
    return row


def evaluate(catalog, dataset, output, quality, snapshot, context, reference, selection, finalists, models, matrix, target):
    boosters, fitted = {}, {}
    for name in {item.signal for item in finalists if item.family == "ML"}:
        columns = models[name]
        model = multi.fit_feature_subset(matrix, target, columns, class_weight="balanced")
        model_dir = output / "pareto_models" / runner.digest({"selection": selection.name, "feature_set": name})

        def save(path):
            model.booster_.save_model(str(path / multi.MODEL_FILE))
            runner.dump(path / "config.json", {"feature_set": name, "features": columns, "selection": selection.name})

        runner.publish_bundle(model_dir, "mes-pareto-model", (multi.MODEL_FILE, "config.json"), save)
        boosters[name] = runner.load_model(model_dir, ml.MULTICLASS_2R)
        fitted[name] = {"id": model_dir.name, "manifest_sha256": file_hash(model_dir / "manifest.json")}
    rows = []
    for phase in runner.EVALUATION:
        prepared, metadata = runner.prepare_phase(phase, study.TIMEFRAME, dataset, quality, snapshot)
        controls = runner.matched_ml_runs(catalog, phase, metadata, study.TIMEFRAME, study.TICKS, None,
                                          strategy=multi.ALL_FEATURE_STUDY, model_id=reference.name)
        original = runner.archived_predictions(output, reference, controls)
        bars, _, _ = balanced.archived_frames(original, phase)
        signals = rule_signals(bars)
        predictions = {name: multi.score_feature_subset(model, bars, 0., models[name])
                       for name, model in boosters.items()}
        provenance = {"selection_id": selection.name, "selection_manifest_sha256": file_hash(selection / "manifest.json"),
                      "source_prediction_id": original.name,
                      "source_manifest_sha256": file_hash(original / "manifest.json")}
        for candidate, roles in finalists.items():
            operative = action_scores(bars, predictions, signals, candidate)
            source = provenance | {"refitted_model": fitted.get(candidate.signal)}
            for control in controls.values():
                row = register(catalog, output, dataset, phase, prepared, metadata, candidate, roles, operative,
                               control, source, context)
                print(f"{phase} · {candidate.family} · {candidate.id} · {row['slippage_ticks_per_side']} ticks · "
                      f"{row['net_profit_usd']:+,.2f} USD · DD {row['max_drawdown_usd']:,.2f} · {row['run_id'][:10]}",
                      flush=True)
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-model-id", required=True)
    parser.add_argument("--ablation-model-id", required=True)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    args = parser.parse_args()
    if not args.dataset or any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                               for value in (args.all_model_id, args.ablation_model_id)):
        parser.error("Indica el dataset local y los identificadores completos de ALL y ABLATION")
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, runner.ROOT)
    reference = output / "models" / args.all_model_id
    reduced = output / "models" / args.ablation_model_id
    all_info, reduced_info = (runner.model_info(path, study.TIMEFRAME) for path in (reference, reduced))
    if (all_info.get("comparison_variant") != multi.ALL_FEATURE_STUDY
            or reduced_info.get("comparison_variant") != multi.FEATURE_ABLATION
            or reduced_info["reference_model_id"] != reference.name or reduced_info["training"] != all_info["training"]):
        raise ValueError("ALL y ABLATION deben compartir exactamente el mismo entrenamiento")
    context = runner.feature_context(runner.code_context())
    for src in (__file__, ablation.__file__, balanced.__file__, study.__file__, archive.__file__):
        context["code_sha256"][Path(src).name] = file_hash(src)
    config = {"study": NAME, "dataset": snapshot, "reference_model_id": reference.name,
              "ablation_model_id": reduced.name, "training_sha256": file_hash(reference / "manifest.json"),
              "ablation_sha256": file_hash(reduced / "manifest.json"), "years": ablation.YEARS,
              "screening_slippage_ticks_per_side": SCREEN_TICKS, "risk": RISK, "context": context}
    prepared, metadata = runner.prepare_phase("training", study.TIMEFRAME, dataset, quality, snapshot)
    if metadata != all_info["training"]:
        raise ValueError("El snapshot difiere del entrenamiento archivado")
    matrix, target, _ = balanced.archived_frames(reference, "training")
    models = {name: multi.COMPARISON_FEATURES[f"{multi.FEATURE_STUDY}-{name}"][1]
              for name in ("BASE", "VOLUME", "ALL")} | {"ABLATION": reduced_info["features"]}
    selection = output / "pareto" / runner.digest(config)
    result = search(prepared, matrix, target, models, selection, config)
    rows = result["finalists"]
    print(f"{result['candidates']} candidatos · {result['profitable_each_year']} positivos cada año con muestra suficiente",
          flush=True)
    for row in rows:
        print(row, flush=True)
    del prepared
    finalists = {Candidate(**row["candidate"]): row["roles"] for row in rows}
    results = evaluate(Catalog(), dataset, output, quality, snapshot, context, reference, selection,
                       finalists, models, matrix, target)
    report = output / "pareto_results" / selection.name

    def write(path):
        pd.DataFrame(results).drop(columns="by_year").to_csv(path / "trading.csv", index=False)
        runner.dump(path / "trading.json", results)

    runner.publish_bundle(report, "mes-pareto-results", ("trading.csv", "trading.json"), write)
    print("RESULTADOS A 2 TICKS", flush=True)
    for row in results:
        if row["slippage_ticks_per_side"] == 2:
            print({key: row[key] for key in ("group", "phase", "net_profit_usd", "max_drawdown_usd", "trades",
                                             "profit_factor", "by_year", "delta_ci_low", "delta_ci_high",
                                             "top_5_winners_usd", "run_id")}, flush=True)
    print(f"Selección: {selection}\nInforme: {report}", flush=True)


if __name__ == "__main__":
    main()
