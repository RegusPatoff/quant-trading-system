"""Iterate on causal entry filters and exit rules for the two frozen MES classifiers."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
from math import ceil
from pathlib import Path

import pandas as pd

from quant_trading.research import fvab_diagnostics, mes_ml_classifier as ml, mes_ml_multiclass as multi, mes_orb
from quant_trading.research import run_mes_ml_balanced as balanced, run_mes_ml_classifier as runner
from quant_trading.research import run_mes_pareto as pareto, run_mes_volume_sizing as sizing
from quant_trading.research.catalog import Catalog, file_hash

NAME = "MES-ML-EXECUTION-001"
ENTRY_FILTERS = ("all", "morning", "until_13", "afternoon", "with_vwap", "against_vwap", "ema_aligned",
                 "morning_vwap", "short_only")
ORIGINAL_THRESHOLDS = {"ALL": .55, "VOLUME": .65}
POSITIONS = CONTRACTS = 2


@dataclass(frozen=True)
class Rules:
    entry_filter: str = "all"
    stop_atr: float = 1.5
    max_risk_points: float = 12.
    target_r: float = 2.
    progress_bars: int = 0
    trailing: bool = False

    @property
    def id(self):
        return runner.digest(asdict(self))[:10]


class ExecutionPolicy(ml.TrailingStopPolicy):
    def __init__(self, opening, predictions, duration, *, rules):
        super().__init__(opening, predictions, max_entries=None, execution_duration=duration,
                         max_entry_risk_points=rules.max_risk_points)
        self.rules = rules
        self.stop_atr_multiple = rules.stop_atr

    def authorize(self, signal, stamp, opening, assumptions):
        position, status = super().authorize(signal, stamp, opening, assumptions)
        if position is not None and self.rules.target_r != 2.:
            ticks = ceil(self.rules.target_r * signal["effective_risk_points"] / mes_orb.TICK)
            target = position.entry + position.direction * ticks * mes_orb.TICK
            position = replace(position, target=target)
            signal["target"] = target
        return position, status

    def observe_execution(self, position, stamp, bar, event):
        if self.rules.trailing:
            super().observe_execution(position, stamp, bar, event)
        else:
            ml.DecisionPolicy.observe_execution(self, position, stamp, bar, event)

    def exit_intent(self, position, available):
        bars = self.rules.progress_bars
        risk = abs(position.entry - position.stop)
        if (bars and available >= position.entered_at + bars * self.execution_duration
                and available < self.liquidation_time and self.mfe < .5 * risk):
            return {"reason": "no_progress", "available": available, "preserve_open_protection": True}
        return None


def entry_filter(signals, features, name):
    if name == "all":
        return signals
    local = signals.index.tz_convert(mes_orb.NY)
    hour = local.hour
    side = signals.pred_long - signals.pred_short
    values = features.loc[signals.index].set_axis(signals.index)
    if name == "morning":
        keep = hour < 12
    elif name == "until_13":
        keep = hour < 13
    elif name == "afternoon":
        keep = hour >= 12
    elif name in ("with_vwap", "against_vwap", "morning_vwap"):
        relative = side * values.distance_vwap_atr
        keep = relative.lt(0) if name == "against_vwap" else relative.gt(0)
        if name == "morning_vwap":
            keep &= hour < 12
    elif name == "ema_aligned":
        keep = (side * values.price_vs_ema9).gt(0)
    elif name == "short_only":
        keep = side.eq(-1)
    else:
        raise ValueError(f"Filtro de entrada desconocido: {name}")
    return signals.loc[keep]


def replay(market, scores, features, rules, start, costs, *, screening=False):
    local = scores.index.tz_convert(mes_orb.NY)
    clock = local.hour * 60 + local.minute
    eligible = scores.session.isin(market.windows) & (clock >= 10 * 60) & (clock <= 15 * 60 + 30)
    selected = entry_filter(scores.loc[eligible], features, rules.entry_filter)
    if screening:
        active = set(selected.session)
        market = replace(market, windows={key: window for key, window in market.windows.items() if key in active})
    return sizing.concurrent.replay_concurrent(
        market, selected, start, costs, position_limit=POSITIONS, same_direction=True,
        policy_factory=partial(ExecutionPolicy, rules=rules),
    )


def development_rank(row, baseline):
    return (row["positive_years"] == 3 and row["drawdown_usd"] < baseline["drawdown_usd"],
            row["min_trades_year"] >= 15, row["positive_years"], row["net_over_drawdown"],
            row["net_usd"], -row["drawdown_usd"])


def study_family(family, market, scores, features):
    rows = {}
    original = Rules(trailing=family == "ALL")
    start = pd.Timestamp(pareto.DEVELOPMENT_START).date()
    costs = mes_orb.Assumptions(.75, 2, CONTRACTS)

    def measure(rules, stage):
        if rules not in rows:
            _, trades, equity = replay(market, scores, features, rules, start, costs, screening=True)
            rows[rules] = {"family": family, "stage": stage, "id": rules.id, **asdict(rules),
                           **pareto.summarize_candidate(trades, equity)}
        return rows[rules]

    base = measure(original, "original")
    entries = [replace(original, entry_filter=name) for name in ENTRY_FILTERS]
    for rules in entries:
        measure(rules, "entradas")
    rank = lambda rules: development_rank(rows[rules], base)
    best_entry = max(entries, key=rank)
    morning = replace(original, entry_filter="morning")
    changes = ({"stop_atr": 1.25}, {"max_risk_points": 8.}, {"target_r": 1.5},
               {"progress_bars": 6}, {"trailing": not original.trailing})
    print(f"{family} · mejor filtro en desarrollo: {best_entry.entry_filter}", flush=True)
    for rules in dict.fromkeys([best_entry, morning]):
        for change in changes:
            measure(replace(rules, **change), "protección")

    best_protection = max(rows, key=rank)
    for change in changes:
        measure(replace(best_protection, **change), "combinación")
    winner = max(rows, key=rank)
    finalists = {winner: ["desarrollo"]}
    finalists.setdefault(morning, []).append("mañana exploratoria")
    print(f"{family} · {len(rows)} variantes · ganador de desarrollo {asdict(winner)} · "
          f"P&L {rows[winner]['net_usd']:+,.2f} · DD {rows[winner]['drawdown_usd']:,.2f}", flush=True)
    return list(rows.values()), [{"family": family, "rules": asdict(rule), "roles": roles,
                                 "development": rows[rule]} for rule, roles in finalists.items()]


def screen(path, output, quality, snapshot, dataset, reference, config, columns):
    def write(folder):
        prepared, metadata = runner.prepare_phase("training", 5, dataset, quality, snapshot)
        if metadata != runner.model_info(reference, 5)["training"]:
            raise ValueError("Los datos de desarrollo difieren del entrenamiento archivado")
        matrix, target, _ = balanced.archived_frames(reference, "training")
        predictions = pareto.walk_forward(matrix, target, columns)
        features = matrix.loc[matrix.session.ge(pareto.DEVELOPMENT_START)]
        all_rows, finalists = [], []
        for family, threshold in ORIGINAL_THRESHOLDS.items():
            candidate = pareto.Candidate("ML", family, "both", min_score=threshold)
            scores = pareto.action_scores(features, predictions, {}, candidate)
            rows, choices = study_family(family, prepared, scores, features)
            all_rows.extend(rows)
            finalists.extend(choices)
        pd.DataFrame(all_rows).to_csv(folder / "development.csv", index=False)
        runner.dump(folder / "selection.json", config | {"finalists": finalists, "candidate_count": len(all_rows)})

    runner.publish_bundle(path, "mes-ml-execution-selection", ("development.csv", "selection.json"), write)
    return runner.load_json(path / "selection.json")


def matched_sized_run(catalog, family, source, sessions):
    prefix = sizing.ALL_NAME if family == "ALL" else sizing.NAME
    matches = [row for row in catalog.runs() if row["name"] == f"{prefix}-2POS-2MES"
               and row["status"] == "completed" and row["config"]["control_run_id"] == source["id"]]
    if len(matches) != 1:
        raise ValueError("Se requiere el control archivado de dos posiciones y dos MES")
    control, = matches
    rules, costs = control["config"]["rules"], control["config"]["assumptions"]
    if (costs != source["config"]["assumptions"] | {"contracts": CONTRACTS}
            or rules["max_concurrent_positions"] != POSITIONS or rules["simultaneous_direction"] != "same side"
            or fvab_diagnostics.verified_sessions(control)["sessions"] != sessions):
        raise ValueError("El control difiere en costes, concurrencia o sesiones")
    return control


def evaluate(catalog, output, controls, finalists, selection_path, context):
    rows = []
    all_sources = controls["ALL"]
    model = output / "models" / all_sources["validation", 2]["config"]["model_id"]
    for phase in runner.EVALUATION:
        archive = runner.archived_predictions(output, model, {
            ticks: source for (key, ticks), source in all_sources.items() if key == phase
        })
        features, _, _ = balanced.archived_frames(archive, phase)
        for family, family_controls in controls.items():
            market, _ = sizing.audit.archived_market(family_controls[phase, 2])
            signals = sizing.frozen_signals(family_controls[phase, 2])
            original = Rules(trailing=family == "ALL")
            start = pd.Timestamp(runner.PARTITIONS[phase][0]).date()
            for ticks in (0, 1, 2):
                source = family_controls[phase, ticks]
                pd.testing.assert_frame_equal(signals, sizing.frozen_signals(source), check_exact=True)
                if source["config"]["dataset"] != all_sources[phase, ticks]["config"]["dataset"]:
                    raise ValueError("ALL y VOLUME requieren la misma instantánea")
                comparator = matched_sized_run(catalog, family, source, market.sessions)
                costs = mes_orb.Assumptions(.75, ticks, CONTRACTS)
                base = replay(market, signals, features, original, start, costs)
                sizing.validate_reproduction(base, comparator, trailing_stop=original.trailing)
                for finalist in finalists:
                    if finalist["family"] != family:
                        continue
                    rules = Rules(**finalist["rules"])
                    result = replay(market, signals, features, rules, start, costs)
                    name = f"{NAME}-{family}-{rules.id}"
                    execution = {"entry_filter": rules.entry_filter, "atr_stop_multiple": rules.stop_atr,
                                 "risk_points": [2, rules.max_risk_points], "reward_risk": rules.target_r,
                                 "progress_exit_bars": rules.progress_bars, "progress_exit_min_r": .5,
                                 "trailing_stop": ml.TRAILING_STOP_RULES if rules.trailing else None,
                                 "selection_id": selection_path.name, "finalist_roles": finalist["roles"]}
                    row = sizing.publish(catalog, output, source, market, result, POSITIONS, CONTRACTS, context,
                                         comparison_control=comparator, execution_variant=(name, execution))
                    metrics = runner.load_json(Path(row["artifact_dir"]) / "metrics.json")
                    interval = metrics["paired_comparison"]["uncertainty"]["interval_95_usd"]
                    row.update(family=family, rules_id=rules.id, roles=", ".join(finalist["roles"]), **asdict(rules),
                               trade_count_before=comparator["metrics"]["trades"],
                               pnl_delta_usd=row["net_profit_usd"] - row["control_pnl_usd"],
                               dd_delta_usd=row["max_drawdown_usd"] - row["control_drawdown_usd"],
                               exit_no_progress=metrics["exit_reasons"]["no_progress"],
                               pnl_by_year=metrics["breakdowns"].get("year", {}),
                               delta_per_session_ci_low=interval[0] if interval else None,
                               delta_per_session_ci_high=interval[1] if interval else None)
                    rows.append(row)
                    print(f"{family} · {rules.id} · {phase} · {ticks} ticks · {row['trades']} operaciones · "
                          f"P&L {row['net_profit_usd']:+,.2f} · DD {row['max_drawdown_usd']:,.2f} · "
                          f"{row['run_id'][:10]}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-reference", required=True)
    parser.add_argument("--volume-reference", required=True)
    parser.add_argument("--resume-selection", metavar="SELECTION_ID")
    args = parser.parse_args()
    catalog = Catalog()
    archives = catalog.runs()
    references = {}
    for family, prefix, name in (("ALL", args.all_reference, multi.ALL_FEATURE_STUDY),
                                  ("VOLUME", args.volume_reference, sizing.SOURCE_NAME)):
        matches = [row for row in archives if row["id"].startswith(prefix) and row["name"] == name]
        if len(matches) != 1:
            parser.error(f"Indica el control original de {family}")
        references[family], = matches
    controls = {family: sizing.match_controls(catalog, run) for family, run in references.items()}
    output = runner.ROOT.resolve()
    dataset, output, quality, snapshot = runner.inspect_snapshot(references["ALL"]["dataset_dir"], output)
    model = output / "models" / references["ALL"]["config"]["model_id"]
    context = runner.feature_context(runner.code_context())
    for source in (__file__, balanced.__file__, sizing.__file__, sizing.audit.__file__,
                   sizing.concurrent.__file__, sizing.archive.__file__, pareto.__file__):
        context["code_sha256"][Path(source).name] = file_hash(source)
    columns = {family: multi.COMPARISON_FEATURES[f"{multi.FEATURE_STUDY}-{family}"][1]
               for family in references}
    config = {"study": NAME, "controls": {family: [row["id"] for row in runs.values()]
                                         for family, runs in controls.items()},
              "snapshot": snapshot, "context": context, "thresholds": ORIGINAL_THRESHOLDS,
              "development_years": pareto.ablation.YEARS, "positions": POSITIONS, "contracts": CONTRACTS,
              "morning_role": "exploratory; prior results examined"}
    selection_id = args.resume_selection or runner.digest(config)
    if len(selection_id) != 64 or any(char not in "0123456789abcdef" for char in selection_id):
        parser.error("Indica un identificador de selección completo")
    selection = output / "execution_screen" / selection_id
    if args.resume_selection:
        runner.verify_bundle(selection, "mes-ml-execution-selection", ("development.csv", "selection.json"))
        findings = runner.load_json(selection / "selection.json")
        old_context = findings["context"]
        hashes = context["code_sha256"]
        if (any(runner.digest(value) != runner.digest(findings.get(key)) for key, value in config.items()
                if key != "context")
                or any(old_context["code_sha256"].get(name) != digest for name, digest in hashes.items()
                       if name != Path(__file__).name)):
            raise ValueError("La selección archivada no coincide con los datos y el motor actuales")
        print(f"Selección de desarrollo verificada · {findings['candidate_count']} configuraciones", flush=True)
    else:
        findings = screen(selection, output, quality, snapshot, dataset, model, config, columns)
    rows = evaluate(catalog, output, controls, findings["finalists"], selection, context)
    result = output / "execution_research" / runner.digest({"selection": selection.name, "context": context})

    def write(folder):
        pd.DataFrame(rows).drop(columns="pnl_by_year").to_csv(folder / "trading.csv", index=False)
        runner.dump(folder / "trading.json", rows)

    runner.publish_bundle(result, "mes-ml-execution-results", ("trading.csv", "trading.json"), write)
    print(f"{findings['candidate_count']} configuraciones · {len(rows)} backtests finales", flush=True)
    for (family, rules_id), group in pd.DataFrame(rows).groupby(["family", "rules_id"]):
        chosen = group.loc[group.slippage_ticks_per_side.eq(2)]
        print(f"{family} {rules_id} · 6 P&L positivos {group.net_profit_usd.gt(0).all()} · "
              f"6 DD inferiores {group.dd_delta_usd.lt(0).all()} · {chosen.pnl_by_year.tolist()}", flush=True)
    print(f"Selección: {selection}\nInforme: {result}", flush=True)


if __name__ == "__main__":
    main()
