"""Compare higher entry thresholds on the frozen ALL and VOLUME 2-position, 2-MES variants."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from quant_trading.research import fvab_diagnostics, mes_ml_classifier as ml, mes_ml_multiclass as multi, mes_orb
from quant_trading.research import run_mes_ml_classifier as runner, run_mes_volume_sizing as sizing
from quant_trading.research.catalog import Catalog, file_hash

THRESHOLDS = {"ALL": (.55, .60), "VOLUME": (.65, .70)}
POSITIONS = CONTRACTS = 2


def threshold_signals(signals, threshold):
    directional_score = signals.score_long.where(signals.pred_long.eq(1), signals.score_short)
    return signals.loc[directional_score.ge(threshold)]


def all_reports(output, controls, threshold):
    model = output / "models" / controls["validation", 2]["config"]["model_id"]
    runner.model_info(model, 5)
    folders = {"training": model}
    for phase in runner.EVALUATION:
        pairs = {ticks: control for (key, ticks), control in controls.items() if key == phase}
        folders[phase] = runner.archived_predictions(output, model, pairs)
    reports, flags = {}, {}
    for phase, folder in folders.items():
        columns = ["target", "confidence", "predicted_class", "score_long", "score_short", "score_flat"]
        scored = pd.read_parquet(folder / "predictions.parquet", columns=columns)
        target = scored.pop("target")
        scored = multi.apply_confidence(scored, threshold)
        events = pd.read_parquet(folder / "label_events.parquet")
        report = runner.labeled_report(scored, target, events, None, multiclass=True)
        report["predictive_study"] = multi.predictive_study_metrics(target, scored)
        reports[phase] = report
        decision = scored.predicted_class.map({-1: "SHORT", 0: "FLAT", 1: "LONG"})
        flags[phase] = scored[["pred_long", "pred_short", "confidence_rejected"]].assign(
            decision=decision.mask(scored.confidence_rejected, "LOW_CONFIDENCE"),
        )
    return reports, flags


def higher_threshold_runs(catalog, output, reference, family, context):
    all_reference = family == "ALL"
    prefix = sizing.ALL_NAME if all_reference else sizing.NAME
    before, after = THRESHOLDS[family]
    controls = sizing.match_controls(catalog, reference)
    reports, flags = all_reports(output, controls, after) if all_reference else (None, None)
    archives = catalog.runs()
    rows = []
    for phase in runner.EVALUATION:
        source = controls[phase, 2]
        market, chart = sizing.audit.archived_market(source)
        signals = sizing.frozen_signals(source)
        selected = threshold_signals(signals, after)
        if all_reference:
            new_flags = flags[phase]
            expected = new_flags.loc[signals.index]
            expected_index = expected.index[expected.pred_long.ne(expected.pred_short)]
            pd.testing.assert_index_equal(selected.index.as_unit("ns"), expected_index.as_unit("ns"),
                                          check_names=False)
            chart = chart.assign(**{name: new_flags[name] for name in new_flags})
        else:
            chart = chart.copy()
            chart.loc[signals.index.difference(selected.index), ["pred_long", "pred_short"]] = 0
        market = replace(market, indicator=chart)
        for (key, ticks), control in controls.items():
            if key != phase:
                continue
            pd.testing.assert_frame_equal(signals, sizing.frozen_signals(control), check_exact=True)
            name = f"{prefix}-{POSITIONS}POS-{CONTRACTS}MES"
            candidates = [run for run in archives if run["name"] == name and run["status"] == "completed"
                          and run["config"]["control_run_id"] == control["id"]]
            if len(candidates) != 1:
                raise ValueError(f"Falta un control único para {family}, {phase} y {ticks} ticks")
            comparison, = candidates
            if (comparison["config"]["assumptions"] != control["config"]["assumptions"] | {"contracts": CONTRACTS}
                    or comparison["config"]["rules"]["max_concurrent_positions"] != POSITIONS
                    or comparison["config"]["rules"]["simultaneous_direction"] != "same side"
                    or fvab_diagnostics.verified_sessions(comparison)["sessions"] != market.sessions):
                raise ValueError("El control debe compartir los mismos costes, concurrencia y cobertura")
            costs = control["config"]["assumptions"]
            assumptions = mes_orb.Assumptions(costs["commission_per_side"], ticks, CONTRACTS, costs["initial_equity"])
            start = pd.Timestamp(control["config"]["start_ny"]).date()
            current = sizing.simulate(market, signals, assumptions, start, POSITIONS, trailing_stop=all_reference)
            sizing.validate_reproduction(current, comparison, trailing_stop=all_reference)
            revised = sizing.simulate(market, selected, assumptions, start, POSITIONS, trailing_stop=all_reference)
            row = sizing.publish(catalog, output, control, market, revised, POSITIONS, CONTRACTS, context,
                                 threshold=after, comparison_control=comparison, classification=reports)
            row.update(family=family, threshold_before=before, threshold_after=after,
                       signals_before=len(signals), signals_after=len(selected),
                       trades_before=comparison["metrics"]["trades"],
                       pnl_delta_usd=row["net_profit_usd"] - row["control_pnl_usd"],
                       drawdown_delta_usd=row["max_drawdown_usd"] - row["control_drawdown_usd"])
            rows.append(row)
            print(f"{family} · {phase} · {ticks} ticks · {row['trades_before']} → {row['trades']} operaciones · "
                  f"P&L {row['control_pnl_usd']:+,.2f} → {row['net_profit_usd']:+,.2f} USD · "
                  f"DD {row['control_drawdown_usd']:,.2f} → {row['max_drawdown_usd']:,.2f} USD · "
                  f"{row['run_id'][:10]}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-reference", required=True)
    parser.add_argument("--volume-reference", required=True)
    args = parser.parse_args()
    catalog = Catalog()
    runs = catalog.runs()
    references = {}
    for family, prefix, expected in (("ALL", args.all_reference, multi.ALL_FEATURE_STUDY),
                                     ("VOLUME", args.volume_reference, sizing.SOURCE_NAME)):
        matches = [run for run in runs if run["id"].startswith(prefix) and run["name"] == expected]
        if len(matches) != 1:
            parser.error(f"Indica un control original único para {family}")
        references[family] = matches[0]
    context = runner.code_context()
    for module in (sizing, sizing.audit, sizing.concurrent, sizing.archive, sizing.pareto):
        context["code_sha256"][Path(module.__file__).name] = file_hash(module.__file__)
    context["code_sha256"][Path(__file__).name] = file_hash(__file__)
    output = runner.ROOT.resolve()
    rows = [row for family, reference in references.items()
            for row in higher_threshold_runs(catalog, output, reference, family, context)]
    config = {"thresholds": THRESHOLDS, "positions": POSITIONS, "contracts": CONTRACTS,
              "controls": [row["control_id"] for row in rows], "context": context}
    directory = output / "sized_thresholds" / runner.digest(config)

    def write(path):
        runner.dump(path / "config.json", config)
        pd.DataFrame(rows).to_csv(path / "trading.csv", index=False)

    runner.publish_bundle(directory, "mes-sized-thresholds", ("config.json", "trading.csv"), write)
    print(f"Informe verificado: {directory}", flush=True)


if __name__ == "__main__":
    main()
