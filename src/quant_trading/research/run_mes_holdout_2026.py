"""Evaluate the historically positive active cohort on the explicitly released 2026 period."""

import argparse
from datetime import date, timedelta
from functools import partial
import hashlib
from pathlib import Path

import pandas as pd

from quant_trading.research import fvab_diagnostics, mes_macd_mtf as macd, mes_orb
from quant_trading.research import mes_local_extrema_features as local_features
from quant_trading.research import mes_ml_classifier as ml, mes_ml_multiclass as multi
from quant_trading.research import run_mes_local_extrema_backtest as local_backtest
from quant_trading.research import run_mes_local_extrema_study as local_study
from quant_trading.research import run_mes_ml_classifier as runner
from quant_trading.research import run_mes_ml_execution_research as execution, run_mes_pareto as pareto
from quant_trading.research import run_mes_volume_sizing as sizing
from quant_trading.research.catalog import Catalog, file_hash

NAME = "MES-HOLDOUT-2026"
START = date(2026, 1, 1)
YEAR_END = date(2027, 1, 1)
TICKS = 2
LOCAL = "MES-LOCAL-EXTREMA-001"
MODEL_FILES = (multi.MODEL_FILE, "config.json")
PRICE_FIELDS = ["session", "bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS]


def positive_cohort(runs):
    original = [r for r in runs if r["status"] == "completed" and not r["name"].startswith(NAME)
                and not r["config"].get("introduced_after_holdout")
                and r["config"]["end_ny_exclusive"] <= START.isoformat()]
    names = {r["name"] for r in original if r["metrics"].get("net_profit_usd", 0.) > 0}
    selected = {}
    for name in sorted(names):
        choices = [r for r in original if r["name"] == name and r["config"]["assumptions"]["slippage_ticks"] == TICKS]
        if name == LOCAL:
            choices = [r for r in choices if r["metrics"].get("net_profit_usd", 0.) > 0]
        if not choices:
            raise ValueError(f"Falta el control de 2 ticks de {name}")
        selected[name] = max(choices, key=lambda r: (r["config"]["end_ny_exclusive"], r["config"]["start_ny"],
                                                     r["id"]))
    return selected


def coverage_end(query_end_ns):
    cutoff = pd.Timestamp(query_end_ns, unit="ns", tz="UTC").tz_convert(mes_orb.NY)
    end = cutoff.date()
    if cutoff.hour >= 16:
        end += timedelta(days=1)
    return min(end, YEAR_END)


def load_market(dataset, quality, snapshot, start, end, warmup):
    if not warmup <= start < end <= YEAR_END:
        raise ValueError("Intervalo de datos inválido")
    first, last = (pd.Timestamp(day, tz=mes_orb.NY).tz_convert("UTC") for day in (warmup, end))
    raw = runner.databento_mes.load_mes_bars(first, last, directory=dataset)
    if raw.empty or not raw.bar_start_utc.between(first, last, inclusive="left").all():
        raise ValueError("Faltan barras o se leyeron datos fuera del intervalo")
    degraded = {row["date"] for row in quality.get("provider_non_available_dates", [])}
    market = macd.prepare(raw, warmup, start, end, 5, degraded, execution_minutes=5)
    market = local_backtest.scoped_replay(market, start.isoformat(), end.isoformat())
    metadata = snapshot | {"start_ny": start.isoformat(), "end_ny_exclusive": end.isoformat(),
                           "last_eligible_session_ny": max(market.windows), "warmup_first_utc": str(first),
                           "cutoff_read_utc": str(last), "rows": len(raw), "eligible_sessions": len(market.windows),
                           "selected_bars_sha256": hashlib.sha256(
                               pd.util.hash_pandas_object(raw, index=False).to_numpy().tobytes()).hexdigest()}
    return market, metadata


def market_matrix(market, start, end):
    values = ml.features(market.indicator, feature_group="ALL", timeframe=5)
    current = market.indicator.loc[market.indicator.session.between(start, end, inclusive="left")]
    return current[runner.META].join(values).dropna(subset=ml.FEATURE_COLUMNS)


def load_booster(catalog, output, reference, all_runs):
    config = reference["config"]
    if config.get("candidate", {}).get("family") == "RULES":
        return None, None, "rules"
    if "model" in config:
        root = all_runs[config.get("indicator_source", {}).get("run_id", reference["id"])]
        model = config["model"]
        folder = local_study.study_path(catalog, root["experiment_id"])
        runner.verify_bundle(folder, local_study.KIND, local_study.FILES)
        if (file_hash(folder / "manifest.json") != model["source_manifest_sha256"]
                or file_hash(folder / multi.MODEL_FILE) != model["booster_sha256"]):
            raise ValueError("El modelo local difiere del archivado")
        return runner.load_model(folder, ml.MULTICLASS_2R), model["feature_columns"], "local"
    if "model_id" in config:
        folder = output / "models" / config["model_id"]
        info = runner.model_info(folder, 5)
        if file_hash(folder / "manifest.json") != config["training_manifest_sha256"]:
            raise ValueError("El modelo de estudio difiere del registrado")
        columns = info["features"]
    else:
        model = config["provenance"].get("refitted_model") or config["provenance"]["original_model"]
        folder = output / "pareto_models" / model["id"]
        runner.verify_bundle(folder, "mes-pareto-model", MODEL_FILES)
        if file_hash(folder / "manifest.json") != model["manifest_sha256"]:
            raise ValueError("El modelo Pareto difiere del registrado")
        columns = runner.load_json(folder / "config.json")["features"]
    return runner.load_model(folder, ml.MULTICLASS_2R), columns, folder.name


def closed_signals(config, matrix, scores, table_rules, market):
    rules = config["rules"]
    candidate = config.get("candidate", {})
    if candidate.get("family") == "RULES":
        active = pareto.action_scores(matrix, {}, table_rules, pareto.Candidate(**candidate))
    else:
        threshold = rules.get("confidence_threshold", candidate.get("min_score"))
        accepted = multi.apply_confidence(scores, threshold)
        direction = accepted.pred_long - accepted.pred_short
        side = candidate.get("direction", "both")
        if side != "both":
            direction = direction.where(direction.eq(1 if side == "long" else -1), 0)
        eligible = direction.ne(0)
        active = matrix.loc[eligible, PRICE_FIELDS].join(accepted.loc[eligible, ml.DECISION_FIELDS])
    clock = active.index.tz_convert(mes_orb.NY).strftime("%H:%M")
    allowed = ((clock >= rules["entry_start_ny"]) & (clock <= rules["entry_end_inclusive_ny"])
               & active.session.isin(market.windows))
    return execution.entry_filter(active.loc[allowed], matrix, rules.get("entry_filter") or "all")


def verify_prior(operative, reference):
    expected = sizing.frozen_signals(reference)
    actual = operative.sort_index()
    pd.testing.assert_index_equal(actual.index.as_unit("ns"), expected.index.as_unit("ns"), check_names=False)
    sizing.same_values(actual[["atr", *ml.DECISION_FIELDS]], expected[["atr", *ml.DECISION_FIELDS]])


def ready_replay(reference, market, signals):
    config, rules = reference["config"], reference["config"]["rules"]
    costs = config["assumptions"]
    if (rules["execution_minutes"] != 5 or rules["indicator_minutes"] != 5
            or rules["session_close_ny"] != "15:55" or rules["risk_points"][0] != 2
            or costs.get("exchange_fee_per_side", 0.) != 0.):
        raise ValueError("Configuración de ejecución incompatible")
    trailing = rules.get("trailing_stop")
    if trailing and trailing != ml.TRAILING_STOP_RULES:
        raise ValueError("El trailing archivado no coincide con el motor")
    progress = rules.get("progress_exit_bars", 0)
    if progress and rules["progress_exit_min_r"] != .5:
        raise ValueError("La regla archivada de continuación no coincide con el motor")
    params = execution.Rules(stop_atr=rules["atr_stop_multiple"], max_risk_points=rules["risk_points"][1],
                             target_r=rules["reward_risk"], progress_bars=progress, trailing=bool(trailing))
    assumptions = mes_orb.Assumptions(costs["commission_per_side"], TICKS, costs["contracts"], costs["initial_equity"])
    return sizing.concurrent.replay_concurrent(
        market, signals, START, assumptions, position_limit=rules.get("max_concurrent_positions", 1),
        max_entries_per_session=rules["max_entries_per_session"], same_direction=True,
        policy_factory=partial(execution.ExecutionPolicy, rules=params),
    )


def local_inputs(market):
    indicator = market.indicator
    operative = indicator[PRICE_FIELDS[:4]].join(ml.features(indicator))
    return operative, local_features.build_features(indicator)


def publish(catalog, output, dataset, metadata, market, reference, signals, selection, context):
    name = f"{NAME}-{reference['name']}"
    original = reference["config"]
    config = {key: value for key, value in original.items() if key not in ("run_id", "indicator_source")}
    config.update(experiment=name, mode="historical_research", period="holdout_2026", holdout_2026=True,
                  source_experiment=reference["name"], control_run_id=reference["id"], context=context,
                  selection_id=selection.name, start_ny=metadata["start_ny"], end_ny_exclusive=metadata["end_ny_exclusive"],
                  dataset=metadata)
    directory = output / "runs" / f"H26-{runner.digest(reference['name'])[:10]}" / runner.digest(config)
    fresh = not directory.exists()
    if fresh:
        decisions, trades, equity = ready_replay(reference, market, signals)
        metrics = runner.finance(trades, equity, decisions, START, date.fromisoformat(metadata["end_ny_exclusive"]),
                                 len(market.windows))
        metrics["exit_reasons"].update({
            reason: int(trades.reason.eq(reason).sum()) for reason in ("trailing_stop", "no_progress")})
        metrics["source_period_net_usd"] = reference["metrics"]["net_profit_usd"]
        chart = market.indicator.join(signals[ml.DECISION_FIELDS])
        coverage = {"sessions": market.sessions, "eligible_sessions": len(market.windows)}
        sizing.archive.publish(directory, config, metrics, decisions, trades, equity, chart, coverage, None)
    fvab_diagnostics.verified_sessions({"id": directory.name, "artifact_dir": directory})
    experiment = next((row["id"] for row in catalog.experiments() if row["name"] == name), None)
    if experiment is None:
        experiment = catalog.create(name, reference["name"], "Futuros CME", "Evaluar el modelo y las reglas congeladas en 2026.",
                                    instrument="MES", tags=("MES", "2026", "holdout"), related_id=reference["experiment_id"])
    catalog.import_run(experiment, directory, dataset=dataset, period_class="out-of-sample",
                       git_dirty=context["git_dirty"])
    metrics = runner.load_json(directory / "metrics.json")
    return {"strategy": reference["name"], "run_id": directory.name, "reference_id": reference["id"],
            "schedule": reference["config"]["rules"]["entry_end_inclusive_ny"],
            "entry_filter": reference["config"]["rules"].get("entry_filter") or "all",
            **{key: metrics[key] for key in ("net_profit_usd", "trades", "profit_factor", "max_drawdown_usd")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    catalog = Catalog()
    archived = catalog.runs(include_archived=False)
    all_runs = {row["id"]: row for row in archived}
    cohort = positive_cohort(archived)
    if not cohort:
        raise ValueError("El catálogo activo carece de estrategias elegibles")
    dataset, output, quality, snapshot = runner.inspect_snapshot(args.dataset, runner.ROOT)
    end = coverage_end(snapshot["query"]["end"])
    if end <= START or any(ref["config"]["dataset"]["snapshot_report_sha256"] != snapshot["snapshot_report_sha256"]
                           for ref in cohort.values()):
        raise ValueError("Se requiere el mismo snapshot de referencia con cobertura de 2026")
    context = runner.feature_context(runner.code_context())
    for source in (__file__, execution.__file__, sizing.concurrent.__file__, sizing.__file__,
                   local_features.__file__, local_backtest.__file__, pareto.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    config = {"study": NAME, "cohort": {name: ref["id"] for name, ref in cohort.items()},
              "eligibility": "active and positive in at least one completed pre-2026 run",
              "slippage_ticks_per_side": TICKS, "start_ny": START.isoformat(), "end_ny_exclusive": end.isoformat(),
              "snapshot": snapshot, "context": context}
    selection = output / "holdout_selection" / runner.digest(config)
    runner.publish_bundle(selection, "mes-holdout-selection", ("config.json",),
                          lambda folder: runner.dump(folder / "config.json", config))
    print(f"{len(cohort)} configuraciones congeladas · corte NY exclusivo {end}", flush=True)

    prior, _ = runner.prepare_phase("diagnostic", 5, dataset, quality, snapshot)
    prior_matrix = market_matrix(prior, *runner.PARTITIONS["diagnostic"])
    local_start, local_end = date(2025, 3, 3), date(2025, 3, 17)
    local_prior, _ = load_market(dataset, quality, snapshot, local_start, local_end, date(2025, 1, 6))
    local_old, local_old_inputs = local_inputs(local_prior)
    prior_rules = pareto.rule_signals(prior_matrix)

    validated, scores_before = {}, {}
    for name, reference in cohort.items():
        model, columns, model_key = load_booster(catalog, output, reference, all_runs)
        source_market, source_matrix = (local_prior, local_old) if model_key == "local" else (prior, prior_matrix)
        inputs = local_old_inputs if model_key == "local" else prior_matrix
        if model is not None and model_key not in scores_before:
            scores_before[model_key] = multi.score_feature_subset(model, inputs, 0., columns)
        expected = closed_signals(reference["config"], source_matrix, scores_before.get(model_key), prior_rules, source_market)
        try:
            verify_prior(expected, reference)
        except AssertionError as error:
            raise ValueError(f"No se reprodujeron las señales históricas de {name}") from error
        validated[name] = model, columns, model_key
    print(f"Señales históricas verificadas para las {len(validated)} configuraciones.", flush=True)

    market, metadata = load_market(dataset, quality, snapshot, START, end, START - timedelta(days=14))
    matrix = market_matrix(market, START.isoformat(), end.isoformat())
    local_matrix, local_values = local_inputs(market)
    rule_signals = pareto.rule_signals(matrix)
    predictions, rows = {}, []
    for name, reference in cohort.items():
        model, columns, model_key = validated[name]
        chosen, inputs = (local_matrix, local_values) if model_key == "local" else (matrix, matrix)
        if model is not None and model_key not in predictions:
            predictions[model_key] = multi.score_feature_subset(model, inputs, 0., columns)
        signals = closed_signals(reference["config"], chosen, predictions.get(model_key), rule_signals, market)
        row = publish(catalog, output, dataset, metadata, market, reference, signals, selection, context)
        rows.append(row)
        print(f"{len(rows):2}/{len(cohort)} · {name} · {row['trades']} operaciones · "
              f"{row['net_profit_usd']:+,.2f} USD · {row['run_id'][:10]}", flush=True)
    ranking = pd.DataFrame(rows).sort_values(["net_profit_usd", "strategy"], ascending=[False, True])
    path = output / "holdout_2026" / selection.name

    def write(folder):
        ranking.to_csv(folder / "ranking.csv", index=False)
        runner.dump(folder / "coverage.json", metadata | {"strategies": len(rows), "slippage_ticks_per_side": TICKS,
                                                         "selection_id": selection.name})

    runner.publish_bundle(path, "mes-holdout-results", ("ranking.csv", "coverage.json"), write)
    print(f"Última sesión NY {metadata['last_eligible_session_ny']} · {len(market.windows)} sesiones.", flush=True)
    print(ranking.head(12).to_string(index=False), flush=True)
    print(f"Informe verificado: {path}", flush=True)


if __name__ == "__main__":
    main()
