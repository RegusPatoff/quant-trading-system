"""Local Streamlit entry point for the experiment catalog."""

from collections import Counter, defaultdict
from datetime import datetime, time, timedelta
import sqlite3
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from quant_trading.research import mes_local_extrema, mes_ml_feature_engine
from quant_trading.research.catalog import Catalog, DECISIONS
from quant_trading.research.dashboard_data import (
    NY, candle_session, candle_window, comparison_differences, integrity_messages, missing_candles, ml_indicator_values,
    read_macd_indicator, read_ml_label_events, read_ml_training_predictions, read_run_events, read_table, regular_session_bounds, trade_statistics,
    validate_candle_identity,
)
from quant_trading.research.fvab_audit import DEFAULT_ROOT, aggregate
from quant_trading.research.fvab_diagnostics import EXPERIMENTS, ROOT as DIAGNOSTICS_ROOT
from quant_trading.research.mes_macd_mtf import BASE as MACD_BASE, STRATEGY as MACD, ZERO as MACD_ZERO
from quant_trading.research.mes_macd_mtf import MOMENTUM as MACD_MOMENTUM, VALUE as MACD_VALUE
from quant_trading.research.mes_macd_mtf import BASE_AUDIT as MACD_BASE_AUDIT, VALUE_AUDIT as MACD_VALUE_AUDIT
from quant_trading.research.mes_macd_mtf import VALUE_BREAKOUT as MACD_VALUE_BREAKOUT
from quant_trading.research.mes_macd_mtf import VALUE_BREAKOUT_MULTI_ENTRY as MACD_BREAKOUT_MULTI_ENTRY
from quant_trading.research.mes_macd_mtf import VALUE_BREAKOUT_MOMENTUM as MACD_BREAKOUT_MOMENTUM
from quant_trading.research.mes_macd_mtf import VALUE_BREAKOUT_ENTRY_STOP as MACD_BREAKOUT_ENTRY_STOP
from quant_trading.research.mes_macd_mtf import VALUE_BREAKOUT_TOUCH_STOP as MACD_BREAKOUT_TOUCH_STOP
from quant_trading.research.mes_ml_multiclass import FEATURE_STUDY_REFERENCES as ML_FEATURE_STUDY_REFERENCES
from quant_trading.research.mes_var import STRATEGY as VAR
from quant_trading.research.mes_var_experiments import VARIANTS as VAR_ABLATIONS
from quant_trading.research.mes_var_level_stop import STRATEGY as VAR_LEVEL_STOP
from quant_trading.research.run_mes_local_extrema_study import read_study, study_path
from quant_trading.research.volume_profile import expand_value_area, uniform_histogram

METRICS = {
    "net_profit_usd": "P&L neto", "gross_profit_usd": "P&L bruto", "trades": "Operaciones",
    "win_rate": "Acierto", "profit_factor": "Profit factor", "expectancy_usd": "Expectativa",
    "average_win_usd": "Ganancia media", "average_loss_usd": "Pérdida media",
    "max_drawdown_usd": "Drawdown máx.", "commissions_usd": "Comisiones",
    "modeled_slippage_usd": "Slippage modelado", "ending_equity_usd": "Capital final",
}
BLUE, GREEN, RED = "#3564da", "#07816f", "#c64857"
TARGET_MARKERS = {1: ("arrow-up", GREEN), -1: ("arrow-down", RED)}
TARGET_MARKER_SIZE = 15
TARGET_VIEWS = ("Todas", "Iniciales", "Conservadas", "Eliminadas")
TRAVEL_DESCRIPTIONS = {
    "kept": "Conservada", "low_travel": "Eliminada · Poco recorrido",
    "incomplete_window": "Sin evaluar · Ventana incompleta", "atr_unavailable": "Sin evaluar · ATR no disponible",
}
ML_CLASSIFIER = "MES-ML-CLASSIFIER-001"
ML_COMBINED = f"{ML_CLASSIFIER}-COMBINED"
ML_COMBINED_FEATURE = f"{ML_COMBINED}-FEATURE"
ML_NET_PNL = f"{ML_CLASSIFIER}-NET-PNL"
ML_NET_PNL_FULL_SESSION = f"{ML_NET_PNL}-FULL-SESSION"
ML_NET_PNL_TRAILING_STOP = f"{ML_NET_PNL_FULL_SESSION}-TRAILING-STOP"
ML_MULTICLASS_2R = "MES-ML-CLASSIFIER-001-MULTICLASS-2R"
ML_MULTICLASS_2R_MULTI_ENTRY = f"{ML_MULTICLASS_2R}-MULTI-ENTRY"
ML_MULTICLASS_2R_EXECUTION_AUDIT = f"{ML_MULTICLASS_2R}-EXECUTION-5M1M"
ML_MULTICLASS_2R_BALANCED = f"{ML_MULTICLASS_2R_MULTI_ENTRY}-BALANCED"
ML_MULTICLASS_2R_CONTEXT = f"{ML_MULTICLASS_2R_BALANCED}-CONTEXT"
ML_CAPPED_PROFILE = f"{ML_MULTICLASS_2R_BALANCED}-MACD-ATR-RSI14-PROFILE-DISTANCES-STOP-CAP12"
ML_CAPPED_PROFILE_SELECTED = f"{ML_CAPPED_PROFILE}-FEATURE-SELECTION"
ML_EXTREMA = "MES-ML-CLASSIFIER-001-EXTREMA-NET-PNL"
ML_VOLUME_DELTA = "MES-ML-EXTREMA-VOLUME-DELTA-001"
ML_VOLUME_DELTA_RISK15 = f"{ML_VOLUME_DELTA}-RISK15"
ML_VOLUME_DELTA_ATR1_H5 = f"{ML_VOLUME_DELTA}-ATR1-H5"
ML_EXPERIMENTS = {ML_CLASSIFIER, ML_COMBINED, ML_COMBINED_FEATURE, ML_NET_PNL, ML_NET_PNL_FULL_SESSION,
                  ML_NET_PNL_TRAILING_STOP, ML_MULTICLASS_2R, ML_MULTICLASS_2R_MULTI_ENTRY, ML_MULTICLASS_2R_BALANCED,
                  ML_MULTICLASS_2R_CONTEXT, ML_MULTICLASS_2R_EXECUTION_AUDIT, ML_CAPPED_PROFILE,
                  ML_CAPPED_PROFILE_SELECTED, ML_EXTREMA, ML_VOLUME_DELTA, ML_VOLUME_DELTA_RISK15, ML_VOLUME_DELTA_ATR1_H5,
                  *ML_FEATURE_STUDY_REFERENCES}
ML_EXPERIMENTS.update(mes_ml_feature_engine.experiment_name(group) for group in mes_ml_feature_engine.GROUPS)
VAR_EXPERIMENTS = {VAR, VAR_LEVEL_STOP, *(spec.name for spec in VAR_ABLATIONS.values())}
MACD_VALUE_EXPERIMENTS = {
    MACD_VALUE, MACD_VALUE_AUDIT, MACD_VALUE_BREAKOUT, MACD_BREAKOUT_MOMENTUM,
    MACD_BREAKOUT_ENTRY_STOP, MACD_BREAKOUT_TOUCH_STOP, MACD_BREAKOUT_MULTI_ENTRY,
}
MACD_EXPERIMENTS = {MACD, MACD_BASE, MACD_ZERO, MACD_MOMENTUM, MACD_BASE_AUDIT, *MACD_VALUE_EXPERIMENTS}


def chart(figure, height=340, ylabel=None, *, selection_key=None):
    figure.update_layout(
        height=height, template="plotly_white", margin=dict(l=14, r=16, t=24, b=14),
        colorway=[BLUE, GREEN, RED, "#8f63c8"], yaxis_title=ylabel,
        legend=dict(orientation="h"), hoverlabel=dict(namelength=-1),
    )
    if selection_key:
        figure.update_layout(clickmode="event+select")
        return st.plotly_chart(figure, width="stretch", key=selection_key, on_select="rerun", selection_mode="points")
    return st.plotly_chart(figure, width="stretch")


def ny_axis(timestamps):
    return pd.DatetimeIndex(timestamps).tz_convert(NY).tz_localize(None)


def render_value(key, value):
    if value is None:
        return "—"
    if key == "win_rate":
        return f"{value:.1%}"
    if key == "trades":
        return str(value)
    return f"{value:,.2f}" + (" USD" if key.endswith("_usd") else "")


def has_value_entry_filter(config):
    return any(key in config.get("rules", {}) for key in (
        "value_breakout_filter", "value_reversal_filter", "value_pre_cross_reversal_filter",
    ))


def run_timeframe(config):
    rules = config.get("rules", {})
    signal = rules.get("indicator_minutes", rules.get("signal_minutes"))
    execution = rules.get("execution_minutes")
    if signal and execution and signal != execution:
        return f"señal {signal} min · ejecución {execution} min"
    if execution:
        return f"{execution} min"
    if signal:
        return f"señal {signal} min"
    return None


def run_slippage_ticks(config):
    return config.get("assumptions", {}).get("slippage_ticks")


def run_period(config):
    try:
        start = datetime.fromisoformat(config.get("start_ny"))
        end = datetime.fromisoformat(config.get("end_ny_exclusive"))
    except (TypeError, ValueError):
        return None
    last_day = end.date()
    if end.time() == time.min:
        last_day -= timedelta(days=1)
    return f"{start.date()} → {last_day}"


def run_label(run):
    config = run["config"]
    period = run_period(config) or "Periodo desconocido"
    rules = config.get("rules", {})
    if rules.get("execution_mode") in {"single_timeframe", "execution_audit"}:
        ticks = run_slippage_ticks(config)
        cadence = run_timeframe(config)
        period = f"{cadence} · {ticks} {'tick' if ticks == 1 else 'ticks'}/lado · {period}"
    if config.get("experiment") == mes_local_extrema.STRATEGY and rules.get("risk_points"):
        limit = f"{rules['risk_points'][1]:g}".replace(".", ",")
        period += f" · riesgo máx. {limit} pt"
    if rules.get("concurrent_independent_positions"):
        period += " · concurrentes · sin filtro de riesgo"
        if rules.get("directional_entry_filters"):
            period += " · filtros LONG/SHORT"
        if config.get("feature_control_id"):
            period += f" · {len(rules['feature_columns'])} variables"
    if protocol := config.get("validation_protocol"):
        period += f" · {protocol['fold']}"
    return f"{run['name']} · {period} · {run['id'][:10]}"


def positive_net_run(run):
    net = run["metrics"].get("net_profit_usd")
    return run["status"] == "completed" and type(net) in (int, float) and net > 0


def run_performance(run):
    metrics = run["metrics"]
    drawdown = metrics.get("max_drawdown_usd")
    return metrics["net_profit_usd"], -drawdown if type(drawdown) in (int, float) else -float("inf")


def filter_explorer_runs(runs):
    timeframes = sorted({value for run in runs if (value := run_timeframe(run["config"])) is not None})
    slippages = sorted({value for run in runs if (value := run_slippage_ticks(run["config"])) is not None})
    periods = sorted({value for run in runs if (value := run_period(run["config"])) is not None}, reverse=True)
    timeframe_col, slip_col, period_col = st.columns(3)
    timeframe = timeframe_col.selectbox(
        "Temporalidad", [None, *timeframes], format_func=lambda value: value or "Todas",
        key="explorer_timeframe",
    )
    slippage = slip_col.selectbox(
        "Slippage (ticks/lado)", [None, *slippages],
        format_func=lambda value: "Todos" if value is None else str(value), key="explorer_slippage",
    )
    period = period_col.selectbox(
        "Periodo", [None, *periods], format_func=lambda value: value or "Todos", key="explorer_period",
    )
    groups = sorted({group for run in runs if (group := run["config"].get("rules", {}).get("feature_group"))})
    feature_group = st.selectbox("Grupo de variables", [None, *groups], format_func=lambda value: value or "Todos",
                                 key="explorer_feature_group") if groups else None
    return [run for run in runs
            if (timeframe is None or run_timeframe(run["config"]) == timeframe)
            and (slippage is None or run_slippage_ticks(run["config"]) == slippage)
            and (period is None or run_period(run["config"]) == period)
            and (feature_group is None or run["config"].get("rules", {}).get("feature_group") == feature_group)]


def explorer(catalog, experiments, matching_runs, visible_runs, empty_message):
    with st.expander("Crear hipótesis", expanded=not experiments):
        with st.form("new_experiment"):
            name = st.text_input("Nombre")
            left, right = st.columns(2)
            strategy = left.text_input("Estrategia")
            market = right.text_input("Mercado")
            instrument = left.text_input("Instrumento")
            tags = right.text_input("Etiquetas separadas por coma")
            hypothesis = st.text_area("Hipótesis")
            description = st.text_area("Descripción y objetivo")
            related = st.selectbox(
                "Experimento relacionado", [None, *[e["id"] for e in experiments]],
                format_func=lambda value: next((e["name"] for e in experiments if e["id"] == value), "Ninguno"),
            )
            if st.form_submit_button("Crear experimento", type="primary"):
                try:
                    catalog.create(name, strategy, market, hypothesis, description=description,
                                   instrument=instrument, tags=[tag.strip() for tag in tags.split(",") if tag.strip()],
                                   related_id=related)
                    st.rerun()
                except (ValueError, sqlite3.IntegrityError) as error:
                    st.error(str(error))
    if not experiments:
        st.info("Aún no hay experimentos en esta vista. Puedes crear una hipótesis arriba.")
        return None
    runs_by_experiment = defaultdict(list)
    for run in visible_runs:
        runs_by_experiment[run["experiment_id"]].append(run)
    completed_by_experiment = defaultdict(list)
    for run in matching_runs:
        if run["status"] == "completed" and type(run["metrics"].get("net_profit_usd")) in (int, float):
            completed_by_experiment[run["experiment_id"]].append(run)
    visible_experiments = []
    for experiment in experiments:
        runs = runs_by_experiment[experiment["id"]]
        best_run = max(completed_by_experiment[experiment["id"]], key=run_performance, default=None)
        visible_experiments.append(experiment | {
            "run_count": len(runs),
            "latest_execution": max((run["executed_at"] for run in runs if run["executed_at"]), default=None),
            "latest_registration": max((run["registered_at"] for run in runs), default=None),
            "best_run": best_run,
        })
    experiments = visible_experiments
    if any(experiment["run_count"] == 0 for experiment in experiments):
        if not st.checkbox("Mostrar fichas sin ejecuciones visibles"):
            experiments = [experiment for experiment in experiments if experiment["run_count"] > 0]
    if not experiments:
        st.info(empty_message)
        return None
    name_col, *filters = st.columns([2, 1, 1, 1])
    search = name_col.text_input("Buscar por nombre").strip().casefold()
    labels = [("strategy", "Estrategia"), ("market", "Mercado"), ("state", "Estado")]
    chosen = {field: col.multiselect(label, sorted({e[field] for e in experiments}))
              for col, (field, label) in zip(filters, labels, strict=True)}
    filtered = [e for e in experiments if search in e["name"].casefold()
                and all(not values or e[field] in values for field, values in chosen.items())]
    if not filtered:
        st.info("No hay experimentos con esos filtros.")
        return None
    filtered.sort(key=lambda item: (bool(item["latest_execution"]), item["latest_execution"]
                                    or item["latest_registration"] or ""), reverse=True)
    by_id = {e["id"]: e for e in filtered}
    latest = filtered[0]
    latest_seen = (latest["id"], latest["latest_execution"] or latest["latest_registration"])
    selected_key = "explorer_experiment"
    if (st.session_state.get("explorer_latest") != latest_seen
            or st.session_state.get(selected_key) not in by_id):
        st.session_state[selected_key] = latest["id"]
        st.session_state["explorer_latest"] = latest_seen
        st.session_state.pop("current_run", None)
    selected = st.selectbox("Abrir experimento", list(by_id), key=selected_key,
                            format_func=lambda key: by_id[key]["name"])
    experiment = by_id[selected]
    leader = max((e for e in filtered if e["best_run"] is not None),
                 key=lambda e: run_performance(e["best_run"]), default=None)
    leader_name = leader["name"] if leader is not None else None
    pnl_column = "Mejor P&L neto (USD)"
    drawdown_column = "Drawdown de esa ejecución (USD)"
    ticks_column = "Slippage (ticks/lado)"
    rows = []
    for e in filtered:
        best_run = e["best_run"] or {}
        metrics = best_run.get("metrics", {})
        config = best_run.get("config", {})
        rows.append({
            "Nombre": e["name"],
            pnl_column: metrics.get("net_profit_usd"),
            drawdown_column: metrics.get("max_drawdown_usd"),
            ticks_column: run_slippage_ticks(config),
            "Temporalidad": run_timeframe(config) or "—",
            "Periodo": run_period(config) or "—",
            "Estrategia": e["strategy"], "Mercado": e["market"],
            "Hipótesis": e["hypothesis"], "Estado": e["state"], "Runs": e["run_count"],
            "Última ejecución UTC": e["latest_execution"], "Etiquetas": ", ".join(e["tags"]),
        })
    table = pd.DataFrame(rows)

    def row_style(row):
        color = ""
        if row["Nombre"] == leader_name:
            color = "background-color: #dcfce7; color: #14532d; font-weight: 600"
        elif row["Nombre"] == experiment["name"]:
            color = "background-color: #dbeafe; color: #17365d; font-weight: 600"
        return [color] * len(row)

    styled = table.style.format(
        {pnl_column: "{:.2f}", drawdown_column: "{:.2f}", ticks_column: "{:.0f}"}, na_rep="—",
    ).apply(row_style, axis=1)
    st.dataframe(styled, width="stretch", hide_index=True)
    st.subheader(experiment["name"])
    st.write(experiment["hypothesis"])
    if experiment["description"]:
        st.write(experiment["description"])
    st.caption(f"ID del experimento · {experiment['id']}")
    with st.expander("Notas, conclusión y diario"):
        with st.form("research_" + experiment["id"]):
            notes = st.text_area("Notas del investigador", experiment["notes"])
            conclusions = st.text_area("Conclusiones", experiment["conclusions"])
            state = st.text_input("Estado", experiment["state"])
            decision = st.selectbox("Decisión", DECISIONS, index=DECISIONS.index(experiment["decision"]))
            if st.form_submit_button("Guardar notas y conclusión"):
                try:
                    catalog.update_research(experiment["id"], notes=notes, conclusions=conclusions,
                                            state=state, decision=decision)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
        with st.form("journal_" + experiment["id"], clear_on_submit=True):
            body = st.text_area("Nueva entrada del diario")
            if st.form_submit_button("Añadir al diario"):
                try:
                    catalog.append_note(experiment["id"], body)
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
        for entry in catalog.journal(experiment["id"]):
            st.caption(entry["created_at"])
            st.write(entry["body"])
    runs = runs_by_experiment[experiment["id"]]
    if not runs:
        st.info("Este experimento no tiene ejecuciones visibles.")
        return None
    runs.sort(key=lambda run: (bool(run["executed_at"]), run["executed_at"] or run["registered_at"]), reverse=True)
    st.dataframe(pd.DataFrame([{
        "Run": r["id"], "Inicio": r["config"].get("start_ny"), "Fin exclusivo": r["config"].get("end_ny_exclusive"),
        "Estado": r["status"], "Ejecución UTC": r["executed_at"], "Registro UTC": r["registered_at"],
        "Periodo": r["period_class"], "P&L neto USD": r["metrics"].get("net_profit_usd"),
    } for r in runs]), hide_index=True, width="stretch")
    mapping = {r["id"]: r for r in runs}
    return select_run(mapping, "Abrir ejecución")


def select_run(mapping, label):
    options = list(mapping)
    previous = st.session_state.get("current_run")
    identifier = st.selectbox(
        label, options, index=options.index(previous) if previous in mapping else 0, key=f"run_selector_{label}",
        format_func=lambda key: run_label(mapping[key]),
    )
    st.session_state["current_run"] = identifier
    return mapping[identifier]


def equity_charts(runs):
    equity_figure, drawdown_figure = go.Figure(), go.Figure()
    for run in runs:
        frame = read_table(run, "equity.csv", ("timestamp_utc",))
        local = ny_axis(frame["timestamp_utc"])
        label = run_label(run)
        equity_figure.add_scatter(x=local, y=frame["equity_usd"], name=label, mode="lines")
        drawdown_figure.add_scatter(x=local, y=frame["drawdown_usd"], name=label, mode="lines")
    for figure, title in ((equity_figure, "Equity · USD"), (drawdown_figure, "Drawdown · USD")):
        st.subheader(title)
        figure.update_xaxes(title="Hora de Nueva York")
        chart(figure)


def summary(run):
    st.header("Resumen")
    st.caption(run_label(run))
    st.code(run["id"], language=None)
    st.write(f"Estado de ejecución · {run['status']}")
    for message in integrity_messages(run):
        st.warning(message)
    if run["issue"]:
        st.warning(run["issue"])
    metrics, config = run["metrics"], run["config"]
    for keys in (("net_profit_usd", "trades", "win_rate", "max_drawdown_usd"),
                 ("profit_factor", "expectancy_usd", "ending_equity_usd", "gross_profit_usd")):
        for col, key in zip(st.columns(4), keys, strict=True):
            col.metric(METRICS[key], render_value(key, metrics.get(key)))
    if (count := metrics.get("trades")) is not None and count < 30:
        st.warning(f"Muestra de {count} operaciones. Úsala para inspección y diagnóstico.")
    rest = ("average_win_usd", "average_loss_usd", "commissions_usd", "modeled_slippage_usd")
    st.dataframe(pd.DataFrame([
        {"Métrica original": METRICS[key], "Valor": render_value(key, metrics.get(key))} for key in rest
    ] + [{"Métrica original": "Capital inicial",
          "Valor": render_value("initial_usd", config.get("assumptions", {}).get("initial_equity"))}]),
        hide_index=True, width="stretch")
    with st.expander("Parámetros, supuestos y procedencia"):
        git_dirty = run["git_dirty"]
        st.write("Estado Git · " + ("desconocido" if git_dirty is None else "con cambios" if git_dirty else "limpio"))
        if config.get("experiment") == "mes_orb_reference_v1":
            st.write("Rollover · la simulación exige un único contrato")
        st.json(config)
        if metrics.get("diagnostics"):
            st.json(metrics["diagnostics"])
    if run["status"] != "failed":
        equity_charts([run])
    if concurrent := metrics.get("concurrent"):
        with st.expander("Posiciones concurrentes"):
            st.caption(f"{concurrent['filled']} de {concurrent['signals']} señales ejecutadas. "
                       f"Máximo simultáneo de {concurrent['max_contracts']} contratos MES.")
            st.metric("Máximo riesgo inicial agregado", f"{concurrent['max_open_initial_risk_usd']:,.2f} USD")
            st.dataframe(pd.DataFrame.from_dict(concurrent["pnl_by_control_status"], orient="index"),
                         width="stretch")
    if comparison := metrics.get("directional_filter_comparison"):
        with st.expander("Comparación de filtros LONG/SHORT"):
            st.caption(f"Control {comparison['control_id'][:10]} · Eliminadas {comparison['removed_losers']} "
                       f"perdedoras y {comparison['removed_winners']} ganadoras.")
            keys = ("trades", "net_profit_usd", "profit_factor", "max_drawdown_usd")
            st.dataframe(pd.DataFrame([
                {"Métrica": METRICS[key], "Concurrente original": render_value(key, comparison["baseline"][key]),
                 "Con filtros LONG/SHORT": render_value(key, metrics[key])} for key in keys
            ]), hide_index=True, width="stretch")
    if comparison := metrics.get("feature_comparison"):
        with st.expander("Comparación del modelo de 9 y 12 variables"):
            control = concurrent["baseline"]
            keys = ("trades", "net_profit_usd", "profit_factor", "max_drawdown_usd")
            st.caption(f"Control {comparison['control_id'][:10]}")
            st.dataframe(pd.DataFrame([
                {"Métrica": METRICS[key], "9 variables": render_value(key, control[key]),
                 "12 variables": render_value(key, metrics[key])} for key in keys
            ]), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame.from_dict(comparison["trade_overlap"], orient="index"), width="stretch")
    if comparison := metrics.get("paired_risk_comparison"):
        with st.expander("Comparación con el límite de 12 puntos"):
            st.caption(f"Ejecución de control {comparison['control_id'][:10]}")
            keys = ("trades", "net_profit_usd", "profit_factor", "max_drawdown_usd", "win_rate", "expectancy_usd")
            st.dataframe(pd.DataFrame([
                {"Métrica": METRICS[key], "12 puntos": render_value(key, comparison["baseline"][key]),
                 "16,50 puntos": render_value(key, metrics[key])} for key in keys
            ]), hide_index=True, width="stretch")
            if config["period"] == "exploración":
                subset = comparison["excluding_design_session"]
                st.caption(f"Marzo se usa como diagnóstico. Sin el 3 de marzo, la diferencia de P&L es "
                           f"{subset['delta_usd']:+.2f} USD en {subset['sessions']} sesiones emparejadas.")
    if config.get("experiment") == "MES-FVAB-002-F1" and run["status"] == "completed":
        structural_signals(run)
    if config.get("experiment") in VAR_EXPERIMENTS and run["status"] == "completed":
        var_summary(run)
    if (config.get("experiment") in MACD_EXPERIMENTS or has_value_entry_filter(config)) and run["status"] == "completed":
        macd_summary(run)
    if is_ml_run(config) and run["status"] == "completed":
        ml_summary(run)


def is_ml_run(config):
    if config.get("holdout_2026"):
        return False
    return (config.get("experiment") in ML_EXPERIMENTS
            or config.get("rules", {}).get("feature_study") == "MES-ML-FEATURE-STUDY-001")


def ml_feature_study_summary(report):
    aggregates = {
        "F1 macro": "macro_f1", "F1 ponderado": "weighted_f1", "Accuracy": "accuracy",
        "Balanced accuracy": "balanced_accuracy", "Precisión direccional": "directional_precision",
        "Aciertos direccionales": "directional_correct", "Errores direccionales": "directional_incorrect",
        "Log loss": "log_loss", "Brier multiclase": "brier_multiclass",
    }
    arms = (("LightGBM", report["model"]), ("Siempre FLAT", report["always_flat"]))
    st.dataframe(pd.DataFrame([{"Modelo": name, **{label: scores[key] for label, key in aggregates.items()}}
                              for name, scores in arms]), hide_index=True, width="stretch")
    with st.expander("Clases, probabilidades y errores direccionales"):
        st.dataframe(pd.DataFrame([
            {"Modelo": name, "Clase": side, "Predicciones": scores["predictions"][side],
             "Precisión": metrics["precision"], "Recall": metrics["recall"], "F1": metrics["f1-score"],
             "Soporte": metrics["support"], "AUC ROC": scores["roc_auc_ovr"][side],
             "Average precision": scores["average_precision_ovr"][side]}
            for name, scores in arms for side, metrics in scores["per_class"].items()
        ]), hide_index=True, width="stretch")
        errors = {"long_instead_of_short": "LONG en vez de SHORT", "short_instead_of_long": "SHORT en vez de LONG",
                  "direction_instead_of_flat": "LONG/SHORT en vez de FLAT",
                  "flat_instead_of_direction": "FLAT en vez de LONG/SHORT"}
        st.dataframe(pd.DataFrame([{"Modelo": name, **{label: scores["errors"][key] for key, label in errors.items()}}
                                  for name, scores in arms]), hide_index=True, width="stretch")
        classes = ("SHORT", "FLAT", "LONG")
        st.markdown("**Matriz de confusión · Siempre FLAT**")
        st.dataframe(pd.DataFrame(report["always_flat"]["confusion_matrix"], index=[f"Real {c}" for c in classes],
                                  columns=[f"Decisión {c}" for c in classes]), width="stretch")


def ml_summary(run):
    metrics = run["metrics"]
    st.subheader("Clasificación LightGBM")
    rules = run["config"]["rules"]
    if group := rules.get("feature_group"):
        with st.expander(f"Variables del grupo {group}"):
            st.caption(f"FeatureEngine {rules['feature_version']} · orden de entrenamiento e inferencia")
            st.table(pd.DataFrame({"Variable": rules["feature_columns"]}))
    reports = metrics["classification"]
    names = {"training": "Entrenamiento · 2019–2022", "validation": "Validación temporal · 2023",
             "diagnostic": "Diagnóstico exploratorio · 2024–2025", "retrospective_2026": "Retrospectivo · 2026"}
    for phase, dates in run["config"].get("classification_ranges", {}).items():
        names[phase] = f"{'Entrenamiento' if phase == 'training' else 'Validación'} · {dates[0]} → {dates[1]} (fin exclusivo)"
    phases = list(reports)
    initial = phases.index("validation") if rules.get("feature_study") == "MES-ML-FEATURE-STUDY-001" else 0
    selection = st.selectbox("Partición de clasificación", phases, index=initial,
                             format_func=names.get, key="ml_partition")
    report = reports[selection]
    st.caption(f"Velas evaluadas · {report['rows_scored']:,} · Con etiqueta evaluable · {report['rows_labelable']:,}")
    if study := report.get("predictive_study"):
        ml_feature_study_summary(study)
    if "multiclass" in report:
        classes = ("SHORT", "FLAT", "LONG")
        results = report["multiclass"]
        confidence = metrics.get("confidence_selection", {}).get("threshold", rules.get("confidence_threshold"))
        st.metric("Umbral de confianza", f"{confidence:.0%}" if confidence is not None else "—")
        st.caption(f"{results['below_threshold']:,} predicciones direccionales por debajo del umbral en la partición")
        st.dataframe(pd.DataFrame(results["confusion_matrix"], index=[f"Real {c}" for c in classes],
                                  columns=[f"Decisión {c}" for c in classes]), width="stretch")
        st.dataframe(pd.DataFrame.from_dict(
            {name: results["classification_report"][name] for name in classes}, orient="index"
        ), width="stretch")
    else:
        for col, direction in zip(st.columns(2), ("long", "short"), strict=True):
            with col:
                st.markdown(f"**{direction.upper()}**")
                side = report[direction]
                scores = []
                for key, name in (("report", "LightGBM"), ("always_zero", "Siempre 0")):
                    for label in ("0", "1"):
                        row = side[key][label]
                        scores.append({"Modelo": name, "Clase": label, "Precisión": row["precision"],
                                       "Recall": row["recall"], "F1": row["f1-score"], "Soporte": int(row["support"])})
                st.dataframe(pd.DataFrame(scores), hide_index=True, width="stretch")
                st.markdown("**Matriz de confusión**")
                st.dataframe(pd.DataFrame(side["confusion_matrix"], index=["Real 0", "Real 1"],
                                          columns=["Predicho 0", "Predicho 1"]), width="stretch")
                positive_rate = side["positive_rate_binary"]
                rate = f"{positive_rate:.1%}" if positive_rate is not None else "—"
                st.caption(f"Positivos predichos en todas las velas · {side['predicted_positive_all']:,} · "
                           f"Tasa real en el subconjunto binario · {rate}")
                distribution = side["score_distribution"]
                edges = distribution["edges"]
                bins = [f"{left:.1f}–{right:.1f}" for left, right in zip(edges[:-1], edges[1:], strict=True)]
                chart(go.Figure(go.Bar(x=bins, y=distribution["counts"], name=direction.upper()))
                      .update_xaxes(title="Score ponderado"), 230, "Velas")
    st.markdown("**Decisiones en la secuencia completa**")
    st.dataframe(pd.DataFrame.from_dict(report["joint"]["label_vs_decision"], orient="index")
                 .rename(index={"-1": "Target SHORT", "0": "Target neutral", "1": "Target LONG",
                                "BOTH": "Ambos targets positivos"}), width="stretch")
    st.write(report["joint"]["decisions"])
    with st.expander("Etiquetado, conflictos y falsos positivos"):
        st.json({"counts": report["all_rows_target_counts"], "unlabelable_rows": report["unlabelable_rows"],
                 "events": report["label_events"], "boundaries": report["boundary_sensitivity"],
                 "opposite_targets": {side: report[side]["positive_with_opposite_target"] for side in ("long", "short")},
                 "without_matching_target": {side: report[side]["positive_without_matching_target"] for side in ("long", "short")}})
        if "extrema_outcomes" in report:
            st.dataframe(pd.DataFrame(report["extrema_outcomes"]).rename(columns={"1": "LONG", "-1": "SHORT"}),
                         width="stretch")
        if "extrema_candidates" in report:
            counts = pd.DataFrame(report["extrema_candidates"]).T.rename(
                index=str.upper, columns={"initial": "Iniciales", "kept": "Conservados", "removed": "Eliminados"},
            )
            st.dataframe(counts, width="stretch")
    with st.expander("Evolución mensual de las predicciones de esta ejecución"):
        predictions = read_macd_indicator(run).dropna(subset=["decision"]).copy()
        predictions["Mes NY"] = predictions.available_utc.dt.tz_convert(NY).dt.strftime("%Y-%m")
        monthly_predictions = pd.crosstab(predictions["Mes NY"], predictions.decision)
        chart(go.Figure([
            go.Bar(x=monthly_predictions.index, y=monthly_predictions[name], name=name)
            for name in ("LONG", "SHORT", "FLAT", "LOW_CONFIDENCE", "CONFLICT", "NEUTRAL") if name in monthly_predictions
        ]).update_layout(barmode="stack"), 290, "Predicciones")
    experiment = run["config"]["experiment"]
    combined = experiment in {ML_COMBINED, ML_COMBINED_FEATURE}
    control, variant = {
        ML_COMBINED: ("LightGBM original", "LightGBM con filtro combinado"),
        ML_COMBINED_FEATURE: ("COMBINED con 3 variables", "COMBINED con 4 variables"),
        ML_NET_PNL: ("LightGBM original con etiquetas de extremos", "LightGBM con etiquetas de P&L neto"),
        ML_NET_PNL_FULL_SESSION: ("NET-PNL de mañana", "NET-PNL de sesión ampliada"),
        ML_NET_PNL_TRAILING_STOP: ("NET-PNL de sesión ampliada", "NET-PNL con trailing stop"),
        ML_MULTICLASS_2R: ("Dos clasificadores con trailing stop", "Clasificador único con objetivo 2R"),
        ML_MULTICLASS_2R_MULTI_ENTRY: ("MULTICLASS-2R con una entrada por sesión", "MULTICLASS-2R con reentradas"),
        ML_MULTICLASS_2R_EXECUTION_AUDIT: ("MULTICLASS-2R, ejecución 5m", "MULTICLASS-2R, ejecución 1m"),
        ML_MULTICLASS_2R_BALANCED: ("MULTICLASS-2R con reentradas original", "Reentradas con clases balanceadas"),
        ML_MULTICLASS_2R_CONTEXT: ("Balanceado con 3 variables", "Balanceado con MACD/ATR y RSI14 (5 variables)"),
        ML_CAPPED_PROFILE: ("PROFILE-DISTANCES original", "PROFILE-DISTANCES con stop limitado"),
        ML_CAPPED_PROFILE_SELECTED: ("Stop limitado con todas las variables", "Stop limitado con variables seleccionadas"),
        ML_EXTREMA: ("PROFILE-DISTANCES original", "Extremos locales con filtro de P&L neto"),
    }.get(experiment, ("MACD-BASE", "LightGBM"))
    if experiment in ML_FEATURE_STUDY_REFERENCES:
        study_prefix = f"{ML_MULTICLASS_2R_BALANCED}-"
        control = ML_FEATURE_STUDY_REFERENCES[experiment].removeprefix(study_prefix)
        variant = experiment.removeprefix(study_prefix)
    if rules.get("feature_group"):
        variant = f"LightGBM · {rules['feature_group']}"
    if experiment == ML_VOLUME_DELTA_RISK15:
        control, variant = "VOLUME-DELTA · límite de 12 puntos", "VOLUME-DELTA · límite de 15 puntos"
    if experiment == ML_VOLUME_DELTA_ATR1_H5:
        control, variant = "VOLUME-DELTA · límite de 12 puntos", "VOLUME-DELTA · 1 ATR y etiquetas de cinco velas"
        if protocol := run["config"].get("validation_protocol"):
            control, variant = "Modelo fijo 2019–2022 · mismo año", f"ATR1-H5 · {protocol['fold']}"
    if rules.get("feature_study") == "MES-ML-FEATURE-STUDY-001":
        control = "ALL archivado" if rules.get("feature_group") == "ABLATION" else "PROFILE-DISTANCES archivada"
    if rules.get("position_model") == "independent stops and targets per entry":
        control = "ALL original · 1 posición · 1 MES"
        variant = f"ALL · {rules['max_concurrent_positions']} posiciones · {run['config']['assumptions']['contracts']} MES"
        if rules.get("threshold_comparison"):
            control = "ALL · umbral anterior · mismo tamaño y concurrencia"
            variant = f"ALL · umbral {rules['confidence_threshold']:.2f}"
        if rules.get("execution_rule_comparison"):
            control = "ALL · reglas anteriores · mismo tamaño y concurrencia"
            variant = "ALL · filtro y salidas del experimento"
    if rules.get("common_exit_comparison"):
        control = "Versión archivada"
        variant = f"Gestión común · {rules['hours_scenario']}"
    keys = ("net_profit_usd", "profit_factor", "max_drawdown_usd", "trades", "win_rate", "expectancy_usd")
    comparisons = [(variant, metrics)]
    paired = metrics.get("paired_comparison")
    if paired:
        st.subheader(f"Resultados de trading frente a {control}")
        comparisons.insert(0, (control, metrics["control_metrics"]))
    else:
        st.subheader("Resultados de trading")
    if "value_breakout_benchmark" in metrics:
        comparisons.append(("VALUE-BREAKOUT, señales 5m y ejecución 1m", metrics["value_breakout_benchmark"]))
    st.dataframe(pd.DataFrame([{"Estrategia": label, **{METRICS[k]: arm[k] for k in keys}}
                               for label, arm in comparisons]),
                 hide_index=True, width="stretch")
    if paired:
        st.caption(f"Control emparejado · {paired['control_id'][:10]} · "
                   f"{metrics['directional_signals']:,} señales direccionales y {metrics['accepted_entries']:,} entradas")
    elif control_id := run["config"].get("control_run_id"):
        st.caption(f"Mejor P&L de referencia VOLUME para el periodo y coste · {control_id[:10]}")
    if combined:
        st.metric("Señales rechazadas por el indicador combinado", metrics["entry_decisions"].get("combined_indicator_filter", 0))
    if "trailing_stop" in metrics:
        st.metric("Operaciones con más de un ajuste", metrics["trailing_stop"]["trades_with_multiple_adjustments"])
    if "execution_changes" in metrics:
        with st.expander("Cambios por resolución de ejecución"):
            st.json(metrics["execution_changes"])
    if "feature_selection" in metrics:
        study = metrics["feature_selection"]
        with st.expander("Selección de variables en 2021 y 2022"):
            st.write(f"Conjunto elegido · {study['selected']}")
            ranking = pd.DataFrame(study["candidates"])
            columns = ["macro_f1", "accuracy", "balanced_accuracy", "directional_precision"] if experiment == ML_EXTREMA else [
                "net_usd", "max_fold_drawdown_usd",
            ]
            st.dataframe(ranking[["feature_set", "columns", *columns]], hide_index=True, width="stretch")
    if "label_audit" in metrics:
        with st.expander("Auditoría de etiquetas por extremos"):
            audit = metrics["label_audit"]
            st.write(f"{audit['eligible_sessions']} sesiones elegibles · "
                     f"{audit['sessions_with_targets']} sesiones con etiquetas direccionales")
            st.dataframe(pd.DataFrame(audit["outcomes"]).fillna(0).astype(int), width="stretch")
    if experiment == ML_MULTICLASS_2R_MULTI_ENTRY:
        (additional, maximum) = st.columns(2)
        additional.metric("Entradas adicionales", metrics["additional_entries"]["additional_trades"])
        maximum.metric("Máximo de entradas por sesión", metrics["additional_entries"]["max_trades_per_session"])
    with st.expander("Rechazos, concentración y resultados por periodo"):
        st.json({"decisions": metrics["entry_decisions"], "top_winners_usd": metrics["top_winners_usd"],
                 "pnl_distribution_usd": metrics["pnl_distribution_usd"],
                 "duration_minutes": metrics["duration_distribution_minutes"],
                 "uncertainty": paired["uncertainty"] if paired else metrics.get("expectancy_uncertainty"),
                 "direction": metrics["breakdowns"].get("direction", {}),
                 "year": metrics["breakdowns"].get("year", {})})
        if metrics["monthly"]:
            st.dataframe(pd.DataFrame.from_dict(metrics["monthly"], orient="index"), width="stretch")
        trades = read_trades(run)
        if not trades.empty:
            gains = trades.loc[trades.net_usd.gt(0), "net_usd"]
            losses = trades.loc[trades.net_usd.lt(0), "net_usd"]
            distribution = go.Figure([go.Histogram(x=gains, name="Ganancias", marker_color=GREEN),
                                      go.Histogram(x=losses, name="Pérdidas", marker_color=RED)])
            chart(distribution.update_xaxes(title="P&L por operación (USD)"), 290, "Operaciones")


def paired_rule_comparison_view(comparison, *, title, variant):
    st.subheader(title)
    summary_rows = []
    for key, label in (("baseline", "Original"), ("variant", variant)):
        arm = comparison[key]
        summary_rows.append({
            "Variante": label, "P&L neto (USD)": arm["net_profit_usd"], "Profit factor": arm["profit_factor"],
            "Drawdown (USD)": arm["max_drawdown_usd"], "Operaciones": arm["trades"],
            "Operaciones por sesión elegible": arm["trades_per_eligible_session"],
            "Sesiones con operaciones": arm["traded_sessions"],
            "Operaciones por sesión operada": arm["trades_per_traded_session"],
            "Máximo por sesión": arm["max_trades_per_session"],
        })
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)
    hourly = []
    for hour, arms in sorted(comparison["by_entry_hour_ny"].items()):
        original = arms.get("baseline", {"trades": 0, "net_usd": 0.})
        current = arms.get("variant", {"trades": 0, "net_usd": 0.})
        hourly.append({"Hora de entrada NY": hour, "Operaciones original": original["trades"],
                       "P&L original (USD)": original["net_usd"], f"Operaciones · {variant}": current["trades"],
                       f"P&L · {variant} (USD)": current["net_usd"], "Diferencia (USD)": current["net_usd"] - original["net_usd"]})
    if hourly:
        st.dataframe(pd.DataFrame(hourly), width="stretch", hide_index=True)


def macd_summary(run):
    metrics = run["metrics"]
    experiment = run["config"]["experiment"]
    st.subheader("Señales y gestión MACD")
    for col, label, value in zip(
        st.columns(4), ("Sesiones elegibles", "Cruces detectados", "Señales rechazadas", "USD por sesión elegible"),
        (metrics["eligible_sessions"], metrics["signal_counts"]["detected"], metrics["signal_counts"]["rejected"],
         render_value("net_usd", metrics["net_usd_per_eligible_session"])), strict=True,
    ):
        col.metric(label, value)
    schedule = metrics.get("schedule_comparison")
    entry_policy = metrics.get("entry_policy_comparison")
    tuning = run["config"].get("design_optimization")
    if comparison := metrics.get("paired_comparison"):
        interval = comparison["uncertainty"]["interval_95_usd"]
        control = {MACD_VALUE_BREAKOUT: "VALUE", MACD_BREAKOUT_MOMENTUM: "VALUE-BREAKOUT",
                   MACD_BREAKOUT_ENTRY_STOP: "VALUE-BREAKOUT",
                   MACD_BREAKOUT_TOUCH_STOP: "BREAKEVEN-STOP por cierre",
                   MACD_BREAKOUT_MULTI_ENTRY: "VALUE-BREAKOUT"}.get(experiment, "BASE")
        if schedule:
            control = "MULTI-ENTRY original"
        if entry_policy:
            control = "MULTI-ENTRY-FULL-SESSION"
        if tuning:
            control = "PRE-CROSS"
        label = f"Delta frente a {control} {comparison['control_id'][:8]} · {comparison['mean_delta_usd_per_session']:+.2f} USD por sesión"
        if interval is not None:
            label += f" · IC 95 % [{interval[0]:+.2f}, {interval[1]:+.2f}]"
        st.caption(label)
    if schedule:
        paired_rule_comparison_view(schedule, title="Comparación de horarios", variant="Ampliado")
    if entry_policy:
        if tuning:
            paired_rule_comparison_view(entry_policy, title="Comparación del ajuste", variant="Calibrado")
        else:
            paired_rule_comparison_view(entry_policy, title="Comparación de reglas de entrada", variant="Reversión")
    if tuning:
        st.subheader(f"Sesión de diseño · {tuning['design_date_ny']}")
        st.dataframe(pd.DataFrame([
            {"Etapa": label, "Operaciones": tuning[key]["trades"], "Ganadoras": tuning[key]["winners"],
             "P&L neto (USD)": tuning[key]["net_usd"], "Drawdown (USD)": tuning[key]["drawdown_usd"]}
            for key, label in (("baseline", "PRE-CROSS"), ("entry_only", "Entradas"), ("selected", "Entradas y salidas"))
        ]), hide_index=True, width="stretch")
        remaining = metrics["excluding_design_day"]
        st.caption(f"Sin la sesión de diseño · PRE-CROSS {remaining['control_net_usd']:+,.2f} USD · "
                   f"Calibrado {remaining['variant_net_usd']:+,.2f} USD")
    if additional := metrics.get("additional_entries"):
        entries, pnl, sessions, maximum = st.columns(4)
        entries.metric("Operaciones adicionales", additional["additional_trades"])
        pnl.metric("P&L neto adicional", render_value("net_usd", additional["net_usd"]))
        sessions.metric("Sesiones con varias operaciones", additional["sessions_with_additional_trades"])
        maximum.metric("Máximo por sesión", additional["max_trades_per_session"])
    if momentum := metrics.get("momentum_comparison"):
        starts_at_fill = experiment == MACD_BREAKOUT_MOMENTUM
        activation = "Activas desde el fill" if starts_at_fill else "Alcanzaron +1R"
        for col, key, title in zip(
            st.columns(4), ("armed_trades", "closed_early", "stops_avoided", "targets_2r_missed"),
            (activation, "Cierres por momentum", "Stops evitados", "Objetivos 2R perdidos"), strict=True,
        ):
            col.metric(title, momentum[key])
        giveback = momentum["early_giveback_usd"]
        control = "VALUE-BREAKOUT" if starts_at_fill else "BASE"
        st.caption(f"Beneficio devuelto en las operaciones con cierre anticipado · "
                   f"{control} {giveback['base']:,.2f} USD · Momentum {giveback['variant']:,.2f} USD")
    if entry_stop := metrics.get("entry_stop_comparison"):
        for col, label, key in zip(st.columns(4), ("Stops movidos a entrada", "Salidas por el nuevo stop",
                                                   "Stops ATR evitados", "Objetivos 2R perdidos"),
                                   ("activated_trades", "entry_stop_exits", "initial_stops_avoided", "targets_2r_missed"),
                                   strict=True):
            col.metric(label, entry_stop[key])
    if run["config"]["experiment"] == MACD_VALUE:
        rejected, unavailable = st.columns(2)
        rejected.metric("Cruces rechazados por VAH/VAL", metrics["signal_counts"]["value_area_rejected"])
        unavailable.metric("Perfil previo indisponible", metrics["signal_counts"]["value_profile_unavailable"])
    if breakout := metrics.get("breakout_selection_changes"):
        rejected, skipped, replaced = st.columns(3)
        rejected.metric("Cruces sin cierre fuera", metrics["signal_counts"]["value_breakout_rejected"])
        skipped.metric("Sesiones descartadas frente a VALUE", breakout["control_only"])
        replaced.metric("Sesiones con otro cruce", breakout["different_signal"])
    if execution := metrics.get("execution_comparison"):
        st.subheader("Ejecución de 1 min frente a 5 min")
        differences = metrics["execution_changes"]
        st.metric("Δ neto frente a 5 min", render_value("net_usd", execution["net_delta_usd"]))
        if interval := execution["uncertainty"]["interval_95_usd"]:
            st.caption(f"Control {execution['control_id'][:10]} · IC 95 % [{interval[0]:+.2f}, {interval[1]:+.2f}] USD por sesión")
        st.dataframe(pd.DataFrame([differences]), hide_index=True, width="stretch")
        if slippage := metrics.get("slippage_changes"):
            st.write("Cambios frente al run de 0 ticks")
            st.dataframe(pd.DataFrame([slippage]), hide_index=True, width="stretch")
        if cohorts := metrics.get("value_cohorts"):
            st.subheader("TEST y BREAKOUT")
            st.caption("Drawdown por grupo calculado al cierre de las operaciones. Excursiones medias en puntos y R.")
            st.dataframe(pd.DataFrame(cohorts), hide_index=True, width="stretch")
            with st.expander("Grupos archivados con ejecución de 5 min"):
                st.dataframe(pd.DataFrame(metrics["archived_value_cohorts"]), hide_index=True, width="stretch")
    st.dataframe(pd.Series({
        "Expectativa · R": metrics["expectancy_r"], "MFE medio · puntos": metrics["mean_mfe_points"],
        "MAE medio · puntos": metrics["mean_mae_points"], "Duración media · min": metrics["average_duration_minutes"],
    }, name="Valor"))
    with st.expander("Estados de señales, salidas y desgloses"):
        st.dataframe(pd.Series(metrics["signals"], name="Señales"))
        st.dataframe(pd.Series(metrics["exit_reasons"], name="Salidas"))
        for field in ("year", "direction"):
            if grouped := metrics["breakdowns"].get(field):
                st.dataframe(pd.DataFrame.from_dict(grouped, orient="index"), width="stretch")
    trades = read_trades(run)
    if not trades.empty:
        st.subheader("Distribución del resultado neto en R")
        chart(go.Figure(go.Histogram(x=trades.net_r, marker_color=BLUE)).update_xaxes(title="R"),
              ylabel="Operaciones")


def var_summary(run):
    metrics = run["metrics"]
    st.subheader(f"Embudo y gestión {run['config']['experiment']}")
    if comparison := metrics.get("paired_comparison"):
        label = f"Delta frente a {comparison['control_id'][:8]} · {comparison['mean_delta_usd_per_session']:+.2f} USD por sesión"
        if interval := comparison["uncertainty"]["interval_95_usd"]:
            label += f" · IC 95 % [{interval[0]:+.2f}, {interval[1]:+.2f}]"
        st.caption(label)
    values = {
        "Sesiones elegibles": metrics["eligible_sessions"],
        "USD por sesión elegible": metrics["net_usd_per_eligible_session"],
        "Media R": metrics["expectancy_r"],
        "Duración media · min": metrics["average_duration_minutes"],
        "Stop inicial medio · ticks": metrics["mean_initial_risk_ticks"],
        "Operaciones que alcanzaron 1R": metrics["reach_one_r"],
        "MFE medio · puntos": metrics["mean_mfe_points"], "MAE medio · puntos": metrics["mean_mae_points"],
        "Devolución bruta · USD": metrics["giveback_usd"],
    }
    st.dataframe(pd.DataFrame(values.items(), columns=["Métrica", "Valor"]), hide_index=True, width="stretch")
    names = {
        "breakout_attempt": "Intentos de ruptura", "valid_rejections": "Rechazos válidos",
        "ambiguous_rejection": "Velas ambiguas", "confirmed": "Confirman",
        "confirmed_1": "Confirman en la primera", "confirmed_2": "Confirman en la segunda",
        "expired_setups": "Caducan", "pre_order_risk_rejections": "Riesgo previo a orden",
        "pre_order_cost_rejections": "Coste respecto al riesgo",
        "entry_order": "Órdenes", "entry_cancelled": "OPEN ausente", "entry_fill": "Fills",
        "risk_breach": "Incidentes de riesgo tras fill", "trailing_activated": "Trailing activado",
    }
    funnel_keys = ("breakout_attempt", "valid_rejections", "confirmed", "entry_order", "entry_fill")
    chart(go.Figure(go.Funnel(y=[names[key] for key in funnel_keys],
                              x=[metrics["funnel"][key] for key in funnel_keys])))
    with st.expander("Detalle del embudo y salidas"):
        st.dataframe(pd.Series({names[k]: v for k, v in metrics["funnel"].items()}, name="Cantidad"))
        st.dataframe(pd.Series(metrics["exit_reasons"], name="Motivos de salida"))
    breakdown = metrics.get("breakdowns", {})
    for field, label in (("year", "Año"), ("direction", "Dirección")):
        if field in breakdown:
            st.write(label)
            st.dataframe(pd.DataFrame.from_dict(breakdown[field], orient="index"), width="stretch")
    trades = read_trades(run)
    if not trades.empty:
        st.subheader("Distribución de la distancia al stop inicial")
        chart(go.Figure(go.Histogram(x=trades.initial_risk_ticks, marker_color=BLUE, xbins=dict(size=1)))
              .update_xaxes(title="Ticks"), ylabel="Operaciones")


def structural_signals(run):
    comparison = run["metrics"]["paired_comparison"]
    st.subheader("Autorización estructural F1")
    st.caption(f"Control {comparison['control_id'][:10]} · "
               f"Delta {comparison['mean_delta_usd_per_session']:+.3f} USD por sesión elegible")
    signals = read_table(run, "signals.csv", ("signal_utc",))
    view = st.radio("Señales para revisar", ("Todas", "Aceptadas", "Rechazadas"), horizontal=True)
    if view != "Todas":
        signals = signals.loc[signals.status.eq("filled") == (view == "Aceptadas")]
    columns = {
        "signal_utc": "Hora NY", "direction": "Dirección", "status": "Estado final",
        "gate_reference_price": "Precio de referencia", "gate_effective_fill": "Fill efectivo",
        "gate_risk_ticks": "Riesgo previsto · ticks", "gate_obstacle_price": "Obstáculo",
        "gate_obstacle_sources_json": "Fuentes", "gate_distance_ticks": "Distancia · ticks",
        "structural_room_r": "Espacio · R", "gate_previous_poc_ticks": "POC previo · ticks",
        "gate_current_poc_ticks": "POC actual · ticks", "gate_reasons_json": "Motivos estructurales",
        "execution_rejection": "Control de ejecución",
    }
    result = signals[list(columns)].copy()
    result["signal_utc"] = result.signal_utc.dt.tz_convert(NY).dt.strftime("%Y-%m-%d %H:%M")
    result["direction"] = result.direction.map({1: "LONG", -1: "SHORT"})
    st.dataframe(result.rename(columns=columns), hide_index=True, width="stretch")


def filtered_trades(trades, prefix):
    sides = st.multiselect("Dirección", [1, -1], format_func=lambda value: "Long" if value == 1 else "Short",
                           key=prefix + "_side")
    reasons = st.multiselect("Motivo de salida", sorted(trades["reason"].dropna().unique()),
                             key=prefix + "_reason")
    if sides:
        trades = trades.loc[trades["direction"].isin(sides)]
    if reasons:
        trades = trades.loc[trades["reason"].isin(reasons)]
    return trades


def read_trades(run):
    return read_table(run, "trades.csv", ("signal_utc", "entry_utc", "exit_utc"))


def trade_table(trades):
    displayed = trades[["signal_utc", "entry_utc", "exit_utc", "direction", "entry", "exit", "reason", "net_usd"]].copy()
    for name in ("signal", "entry", "exit"):
        displayed[name + "_utc"] = displayed[name + "_utc"].dt.tz_convert(NY).dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    displayed["direction"] = displayed["direction"].map({1: "Long", -1: "Short"})
    st.dataframe(displayed.rename(columns={
        "signal_utc": "Señal NY", "entry_utc": "Entrada NY", "exit_utc": "Salida NY",
        "direction": "Dirección", "entry": "Fill entrada", "exit": "Fill salida",
        "reason": "Motivo", "net_usd": "P&L neto USD",
    }), width="stretch", hide_index=True)


def statistics(run):
    st.header("Análisis de operaciones")
    trades = filtered_trades(read_trades(run), "stats")
    if trades.empty:
        st.info("La selección no contiene operaciones.")
        return
    trades, streaks = trade_statistics(trades)
    st.caption(f"Cálculos de visualización sobre {len(trades)} operaciones filtradas.")
    trade_table(trades)
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True)
    figure.add_bar(x=ny_axis(trades["exit_utc"]), y=trades["net_usd"], name="P&L neto", row=1, col=1,
                   marker_color=[GREEN if value >= 0 else RED for value in trades["net_usd"]])
    figure.add_scatter(x=ny_axis(trades["exit_utc"]), y=trades["cumulative_net_usd"],
                       name="P&L acumulado", mode="lines+markers", row=2, col=1)
    chart(figure, 460, "USD")
    if len(trades) >= 10:
        st.subheader("Distribución del P&L neto")
        chart(go.Figure(go.Histogram(x=trades["net_usd"])), ylabel="Operaciones")
    else:
        st.caption("Con menos de 10 operaciones, la tabla muestra cada resultado en lugar del histograma.")
    groupings = [("weekday", "Día de la semana"), ("entry_hour", "Hora de entrada NY")]
    if trades["exit_month"].nunique() >= 2:
        groupings.append(("exit_month", "Mes de salida NY"))
    for column, label in groupings:
        st.subheader(label)
        grouped = trades.groupby(column)["net_usd"].agg(Operaciones="size", PnL_neto_USD="sum").reset_index()
        st.dataframe(grouped.rename(columns={column: label}), width="stretch", hide_index=True)
    st.subheader("Rachas")
    st.dataframe(streaks, width="stretch", hide_index=True)


def ml_feature_details(row, features):
    details = []
    for name in features:
        value = getattr(row, name, None)
        if name == "volume_delta":
            delta = f"{value:+,.0f} contratos" if pd.notna(value) else "no disponible"
            details.append(f"Delta estimado: {delta}")
        else:
            details.append(f"{name}: {value:.8g}" if pd.notna(value) else f"{name}: no disponible")
    return details


def candle_volume_delta(bars):
    archived = bars.get("volume_delta")
    if archived is not None and archived.notna().all():
        return archived
    calculate = getattr(mes_ml_feature_engine, "estimated_volume_delta", None)
    if calculate is None:
        # A Streamlit rerun can keep an earlier import of the feature engine.
        direction = bars.close.gt(bars.open).astype(int) - bars.close.lt(bars.open).astype(int)
        estimated = (bars.volume * direction).rename("volume_delta")
    else:
        estimated = calculate(bars)
    return estimated if archived is None else archived.fillna(estimated)


def minute_candle_figure(bars, *, macd_panel=False, price_minutes=1, ml_panels=False, feature_columns=None):
    """Draw OHLC with a body and wick sized to the displayed price timeframe."""
    heights = [.59, .16, .25] if macd_panel else [.76, .24]
    specs = None
    if ml_panels:
        heights = [.36, .08, .13, .17, .14, .12]
        specs = [[{}], [{}], [{}], [{}], [{"secondary_y": True}], [{}]]
    figure = make_subplots(rows=len(heights), cols=1, shared_xaxes=True, row_heights=heights, specs=specs,
                           vertical_spacing=.025 if ml_panels else .045)
    times = ny_axis(bars["bar_start_utc"])
    candles = bars.itertuples(index=False)
    by_direction = {True: ([], [], [], []), False: ([], [], [], [])}
    hover_x, hover_y, hover_text = [], [], []
    half_width = pd.Timedelta(seconds=18 * price_minutes)
    for stamp, row in zip(times, candles, strict=True):
        opening, high, low, close = row.open, row.high, row.low, row.close
        wick_x, wick_y, body_x, body_y = by_direction[close >= opening]
        center = stamp.isoformat()
        wick_x.extend((center, center, None))
        wick_y.extend((low, high, None))
        left, right = (stamp - half_width).isoformat(), (stamp + half_width).isoformat()
        body_x.extend((left, right, right, left, left, None))
        body_y.extend((opening, opening, close, close, opening, None))
        hover_x.append(center)
        hover_y.append((opening + close) / 2)
        text = f"Apertura {opening:.2f}<br>Máximo {high:.2f}<br>Mínimo {low:.2f}<br>Cierre {close:.2f}"
        if feature_columns:
            available = getattr(row, "available_utc", None)
            confirmed = f" · {available.tz_convert(NY):%H:%M} NY" if pd.notna(available) else ""
            text += f"<br>Variables al cierre de esta vela{confirmed}<br>" + "<br>".join(ml_feature_details(row, feature_columns))
        hover_text.append(text)
    for direction, color in ((True, GREEN), (False, RED)):
        wick_x, wick_y, body_x, body_y = by_direction[direction]
        figure.add_scatter(x=wick_x, y=wick_y, mode="lines", line=dict(color=color, width=1),
                           hoverinfo="skip", showlegend=False)
        figure.add_scatter(x=body_x, y=body_y, mode="lines", line=dict(color=color, width=1.5),
                           fill="toself", fillcolor=color, opacity=0.72, hoverinfo="skip", showlegend=False)
    figure.add_scatter(x=hover_x, y=hover_y, text=hover_text, mode="markers",
                       marker=dict(size=10, opacity=0), showlegend=False,
                       hovertemplate="%{x|%H:%M} NY<br>%{text}<extra></extra>")
    delta = candle_volume_delta(bars)
    figure.add_bar(
        x=times, y=delta.tolist(), customdata=bars.volume.tolist(), width=36_000 * price_minutes,
        name="Delta estimado", showlegend=False,
        marker_color=[GREEN if value > 0 else RED if value < 0 else "#64748b" for value in delta],
        hovertemplate="%{x|%H:%M} NY<br>Delta estimado %{y:+,.0f} contratos"
                      "<br>Volumen total %{customdata:,.0f} contratos<extra></extra>",
        row=2, col=1,
    )
    figure.update_yaxes(title_text="Delta estimado", zeroline=True, zerolinecolor="#64748b", row=2, col=1)
    interval = pd.Timedelta(minutes=price_minutes)
    figure.update_xaxes(type="date", rangeslider_visible=False,
                        range=[(times[0] - interval).isoformat(), (times[-1] + interval).isoformat()])
    figure.update_xaxes(title_text="Hora de Nueva York", row=len(heights), col=1)
    return figure


def show_candle_chart(figure, height=650, *, selection_key=None):
    st.caption("Delta estimado por vela. El volumen total se asigna en positivo si el cierre supera la apertura, "
               "en negativo si cierra por debajo y en cero si son iguales.")
    return chart(figure, height, "Puntos de índice", selection_key=selection_key)


def candle_marker_gap(bars):
    return max(.50, .035 * (bars.high.max() - bars.low.min()))


def travel_target_candidates(bars):
    candidates = bars.loc[bars.target.isin([1, -1])].copy()
    if "travel_status" not in candidates:
        return candidates
    details = []
    for row in candidates.itertuples():
        side = "LONG" if row.target == 1 else "SHORT"
        description = f"{side} · {TRAVEL_DESCRIPTIONS.get(row.travel_status, 'Sin evaluar')}"
        if pd.notna(row.travel_net_atr):
            description += f"<br>Recorrido neto: {row.travel_net_points:.2f} pt ({row.travel_net_atr:.2f} ATR)"
        details.append(description)
    return candidates.assign(available_utc=candidates.index, target_detail=details,
                             target_kept=candidates.travel_status.eq("kept").fillna(False))


def add_target_filter_markers(figure, bars, candidates, display):
    gap = candle_marker_gap(bars)

    def add_layer(points, label, symbol, color, size, distance):
        if points.empty:
            return
        anchor = points.low.where(points.target.eq(1), points.high)
        detail = "target_detail" in points
        custom = list(zip(points.available_utc.astype(str), points.target_detail, strict=True)) if detail else None
        hover = "%{x|%H:%M} NY" + ("<br>%{customdata[1]}" if detail else "") + "<extra>%{fullData.name}</extra>"
        figure.add_scatter(
            x=ny_axis(points.bar_open_utc), y=anchor - distance * gap * points.target.astype(float),
            name=label, mode="markers", marker=dict(symbol=symbol, color=color, size=size),
            customdata=custom, hovertemplate=hover, row=1, col=1,
        )

    if display in ("Todas", "Iniciales"):
        for side, (symbol, color) in TARGET_MARKERS.items():
            direction = "LONG" if side == 1 else "SHORT"
            add_layer(candidates.loc[candidates.target.eq(side)], f"Iniciales · {direction}",
                      symbol, color, TARGET_MARKER_SIZE, 1)
    if "target_kept" not in candidates:
        return
    kept = candidates.target_kept
    for label, selected, symbol, color in (("Conservadas", kept, "circle", BLUE),
                                          ("Eliminadas", ~kept, "x", "#b45309")):
        if display in ("Todas", label):
            add_layer(candidates.loc[selected], label, symbol, color, 9, 2.25)


def add_local_extrema_markers(figure, bars, display):
    add_target_filter_markers(figure, bars, travel_target_candidates(bars), display)


def local_extrema_view(catalog, include_archived):
    st.header("Etiquetas de máximos y mínimos locales")
    experiment = next((row for row in catalog.experiments(include_archived=include_archived)
                       if row["name"] == mes_local_extrema.STRATEGY), None)
    if experiment is None:
        st.info("Aún no hay etiquetas de extremos para revisar.")
        return
    folder = mes_local_extrema.bundle_path(catalog, experiment["id"])
    if not (folder / "manifest.json").is_file():
        st.info("El etiquetado de este experimento está pendiente.")
        return
    config, bars, sessions = mes_local_extrema.read_review(catalog, experiment["id"])
    st.caption(f"{experiment['name']} · Velas de {config['timeframe']} minutos · Etiquetado retrospectivo")
    counts = sessions.loc[sessions.issue.isna()].groupby("partition").agg(
        sesiones=("date", "size"), LONG=("long", "sum"), SHORT=("short", "sum"), FLAT=("flat", "sum"),
        ambiguas=("ambiguous", "sum"), bordes=("block_edge", "sum"),
    )
    periods = pd.DataFrame.from_dict(config["partitions"], orient="index", columns=["Inicio", "Fin exclusivo"])
    counts = counts.astype("Int64")
    st.dataframe(periods.join(counts).rename_axis("Partición"), width="stretch")
    st.caption("El tramo de test queda reservado. Los extremos visibles se identifican con información posterior de la sesión.")
    propagated = (mes_local_extrema.travel_path(catalog, experiment["id"], propagate=True) / "manifest.json").is_file()
    base_filtered = (mes_local_extrema.travel_path(catalog, experiment["id"]) / "manifest.json").is_file()
    propagate = False
    if propagated:
        modes = ["Con propagación ±2 velas"]
        if base_filtered:
            modes.append("Solo pivotes")
        propagate = st.selectbox("Etiquetado", modes) == modes[0]
    travel_enabled = propagate or base_filtered
    if travel_enabled:
        bars, travel_counts = mes_local_extrema.read_travel(catalog, experiment["id"], propagate=propagate)
        travel_counts["eliminated"] = travel_counts.before - travel_counts.after
        st.subheader("Etiquetas antes y después del filtro")
        st.caption(f"Recorrido neto mínimo de 1 ATR14 en {mes_local_extrema.TRAVEL_WINDOW} velas desde la apertura siguiente, con 2 ticks "
                   "y 0,75 USD por lado. Las eliminadas incluyen las que quedaron sin evaluar.")
        columns = {"partition": "Partición", "direction": "Dirección"}
        if propagate:
            columns.update(original="Pivotes originales", added="Añadidas por propagación")
        columns.update(before="Iniciales", after="Conservadas", eliminated="Eliminadas",
                       low_travel="Poco recorrido", unavailable="Sin evaluar")
        if propagate:
            columns["added_kept"] = "Propagadas conservadas"
        st.dataframe(travel_counts[list(columns)].rename(columns=columns), hide_index=True, width="stretch")
    partition = st.selectbox("Partición", config["review_partitions"])
    available = bars.loc[bars.partition.eq(partition)]
    session = st.selectbox("Sesión", available.session.unique().tolist(), key=f"extrema_session_{partition}")
    shown = available.loc[available.session.eq(session)].copy()
    travel_display = "Iniciales"
    if travel_enabled:
        travel_display = st.radio("Etiquetas en el gráfico", TARGET_VIEWS, horizontal=True)
        shown["travel_description"] = shown.travel_status.map(TRAVEL_DESCRIPTIONS)
    figure = minute_candle_figure(shown.rename(columns={"bar_open_utc": "bar_start_utc"}), price_minutes=config["timeframe"])
    add_local_extrema_markers(figure, shown, travel_display)
    show_candle_chart(figure)
    points = shown.loc[shown.label_status.isin(["long", "short", "ambiguous", "propagation_conflict"])].copy()
    points["Vela NY"] = points.bar_open_utc.dt.tz_convert(NY).dt.strftime("%H:%M")
    points["Etiqueta"] = points.label_status.map({"long": "LONG", "short": "SHORT", "ambiguous": "Ambigua",
                                                  "propagation_conflict": "Solapamiento LONG/SHORT"})
    columns = {"Vela NY": "Vela NY", "Etiqueta": "Etiqueta", "low": "Mínimo", "high": "Máximo",
               "long_prominence": "Prominencia LONG", "short_prominence": "Prominencia SHORT"}
    if travel_enabled:
        columns.update(travel_description="Filtro", travel_entry="Apertura siguiente", travel_gross_points="Recorrido bruto (pt)",
                       pivot_atr="ATR14 (pt)", travel_net_points="Recorrido neto (pt)", travel_net_atr="Recorrido neto (ATR)")
    if propagate:
        points["pivot_ny"] = (points.pivot_available_utc.dt.tz_convert(NY)
                              - pd.Timedelta(minutes=config["timeframe"])).dt.strftime("%H:%M")
        columns.update(pivot_ny="Vela pivote NY", pivot_offset_bars="Desfase (velas)")
    st.dataframe(points[list(columns)].rename(columns=columns), hide_index=True, width="stretch")
    with st.expander("Cobertura por sesión"):
        st.dataframe(sessions.loc[sessions.partition.eq(partition)].drop(columns="partition"),
                     hide_index=True, width="stretch")
    if (study_path(catalog, experiment["id"]) / "manifest.json").is_file():
        with st.expander("Clasificadores · etiquetas filtradas"):
            resample_ready = (study_path(catalog, experiment["id"], resample=True) / "manifest.json").is_file()
            resample = resample_ready and st.selectbox(
                "Balanceo de clases", ("Sobremuestreo", "Pesos por clase"),
            ) == "Sobremuestreo"
            report, ranking = read_study(catalog, experiment["id"], resample=resample)
            winner = report["winner"]
            st.write(f"Mejor F1 macro en validación · {winner['subset']}")
            st.caption(f"{report['block_combinations']} combinaciones de bloques y una referencia histórica. "
                       f"Accuracy de predecir siempre FLAT · {report['flat_baseline']['accuracy']:.1%}.")
            for col, label, key in zip(
                st.columns(3), ("F1 macro", "Accuracy", "Precisión direccional"),
                ("macro_f1", "accuracy", "directional_precision"), strict=True,
            ):
                col.metric(label, f"{winner[key]:.2%}")
            if resample:
                comparison = report["weighted_comparison"]
                total = report["resampling"]["training_rows"]
                st.caption(f"Sobremuestreo en entrenamiento · {total:,} filas, incluidas repeticiones. "
                           f"Validación común a los dos métodos. "
                           f"F1 macro del mejor modelo con pesos · {comparison['winner']['macro_f1']:.3f}.")
            cols = {"rank": "Puesto", "subset": "Conjunto", "features": "Variables", "macro_f1": "F1 macro",
                    "accuracy": "Accuracy", "balanced_accuracy": "Accuracy equilibrada",
                    "directional_precision": "Precisión direccional", "coverage": "Cobertura",
                    "long_precision": "Precisión LONG", "short_precision": "Precisión SHORT",
                    "long_recall": "Recall LONG", "short_recall": "Recall SHORT",
                    "long_signals": "Señales LONG", "short_signals": "Señales SHORT"}
            st.dataframe(ranking[list(cols)].rename(columns=cols), hide_index=True, width="stretch")


def trade_fill_markers(figure, trades, *, directional, entry_sides=(1, -1), exits=True):
    entries = ((trades[trades.direction.eq(1)], "Entrada LONG", "triangle-up", GREEN),
               (trades[trades.direction.eq(-1)], "Entrada SHORT", "triangle-down", RED)) if directional else (
                   (trades, "Fill de entrada", "triangle-up", GREEN),)
    for (group, label, symbol, color), side in zip(entries, (1, -1)):
        if not group.empty and side in entry_sides:
            figure.add_scatter(x=ny_axis(group.entry_utc), y=group.entry.tolist(), name=label, mode="markers",
                               marker=dict(size=18, symbol=symbol, color=color, line=dict(color="white", width=1.5)),
                               row=1, col=1,
                               hovertemplate="%{x|%H:%M} NY<br>Fill %{y:.2f}<extra>%{fullData.name}</extra>")
    if exits and not trades.empty:
        figure.add_scatter(x=ny_axis(trades.exit_utc), y=trades.exit.tolist(), name="Fill de salida", mode="markers",
                           marker=dict(size=10, symbol="x", color=RED), row=1, col=1,
                           text=[f"{row.reason} · {row.net_usd:+.2f} USD netos" for row in trades.itertuples()],
                           hovertemplate="%{x|%H:%M} NY<br>Fill %{y:.2f}<br>%{text}<extra></extra>")


def add_session_profile(figure, bars, opening, *, minutes, tick):
    histogram = Counter()
    snapshots = []
    duration = pd.Timedelta(minutes=minutes)
    for index, stamp in enumerate(bars.bar_start_utc):
        if stamp != opening + index * duration:
            break
        histogram.update(uniform_histogram(bars.iloc[index:index + 1], tick))
        if histogram.total() > 0:
            profile = expand_value_area(histogram)
            snapshots.append((stamp + duration, profile.vah * tick, profile.val * tick, profile.poc * tick))
    if not snapshots:
        return
    times, vah, val, poc = zip(*snapshots, strict=True)
    for label, prices, color in (("VAH", vah, "#95aacd"), ("VAL", val, "#88b8af"), ("POC", poc, "#c3a669")):
        figure.add_scatter(x=ny_axis(times), y=prices, name=label, mode="lines", zorder=-1,
                           line=dict(color=color, width=1.5, shape="hv", dash="dot"), opacity=.8,
                           hovertemplate="%{x|%H:%M} NY<br>" + label + " %{y:,.2f}<extra></extra>", row=1, col=1)
    st.caption("VAH, VAL y POC del perfil acumulado de la sesión, disponibles al cierre de cada vela.")


def rejection_reason(status, direction):
    if status == "value_breakout_filter":
        return "El cierre no superó el VAH" if direction == 1 else "El cierre no perforó el VAL"
    if status == "value_reversal_filter":
        return "El mínimo no alcanzó el VAL" if direction == 1 else "El máximo no alcanzó el VAH"
    if status == "value_pre_cross_reversal_filter":
        return "El mínimo no perforó el VAL" if direction == 1 else "El máximo no superó el VAH"
    if status == "pre_cross_tuning_filter":
        return "Penetración del área de valor o retroceso del histograma insuficiente"
    return {
        "value_area_filter": "La vela no tocó el límite del área de valor",
        "value_profile_unavailable": "Perfil de volumen no disponible",
        "position_open": "Ya había una posición abierta",
        "training_no_execution": "Predicción de entrenamiento; sin ejecución operativa",
        "session_limit": "Límite de operaciones de la sesión alcanzado",
        "entry_risk": "Riesgo inicial fuera del rango permitido",
        "atr_warmup": "ATR aún no disponible",
        "missing_entry_bar": "Vela de ejecución no disponible",
        "incomplete_label_window": "Hueco durante la ventana de etiquetado",
        "histogram_filter": "Color del histograma fuera del filtro",
        "zero_line_filter": "MACD en el lado incorrecto de la línea cero",
    }.get(status, status)


def add_discarded_signal_markers(figure, signals, left, right):
    if not {"status", "signal_close", "direction"} <= set(signals):
        return None
    discarded = signals.loc[signals.signal_utc.between(left, right, inclusive="left")
                            & signals.status.notna() & signals.status.ne("filled")].sort_values("signal_utc")
    if discarded.empty:
        return None
    times = ny_axis(discarded.signal_utc)
    sides = discarded.direction.map({1: "LONG", -1: "SHORT"}).fillna("—")
    reasons = [rejection_reason(row.status, row.direction) for row in discarded.itertuples(index=False)]
    figure.add_scatter(x=times, y=discarded.signal_close.tolist(), name="Señales descartadas", mode="markers",
                       marker=dict(symbol="diamond-open", color="#87638d", size=11),
                       customdata=list(zip(sides, reasons, strict=True)), row=1, col=1,
                       hovertemplate="%{x|%H:%M} NY · %{customdata[0]}<br>%{customdata[1]}"
                                     "<br>Cierre %{y:,.2f}<extra></extra>")
    return pd.DataFrame({"Hora NY": times.strftime("%H:%M"), "Dirección": sides.tolist(),
                         "Cierre de señal": discarded.signal_close.tolist(), "Motivo": reasons})


def full_session_view(run, trades, *, is_macd):
    dates = trades.entry_utc.dt.tz_convert(NY).dt.date
    day = st.selectbox("Sesión NY", sorted(dates.unique()),
                       format_func=lambda value: value.strftime("%d/%m/%Y"), key="candle_session_date")
    trades = trades.loc[dates.eq(day)].sort_values("entry_utc")
    left, right = regular_session_bounds(day)
    first_trade = trades.iloc[0]
    if trades[["publisher_id", "instrument_id"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Las operaciones de la sesión pertenecen a distintos contratos")

    rules = run["config"].get("rules", {})
    native = is_macd and rules.get("execution_mode") == "single_timeframe"
    price_minutes = rules["execution_minutes"] if native else 1
    if is_macd:
        indicator = read_macd_indicator(run)
        indicator = indicator.loc[indicator.bar_open_utc.ge(left) & indicator.available_utc.le(right)]
    if native:
        price_bars = indicator.rename(columns={"bar_open_utc": "bar_start_utc"})
        if price_bars.empty:
            raise ValueError("El run carece de velas archivadas para esta sesión")
        validate_candle_identity(price_bars, first_trade)
        missing = missing_candles(price_bars, left, right, minutes=price_minutes)
    else:
        directory = st.text_input("Ruta alternativa del snapshot Parquet").strip() or None
        price_bars, missing = candle_session(run, first_trade, directory)
        if is_macd:
            indicator = indicator.loc[indicator.publisher_id.eq(first_trade.publisher_id)
                                      & indicator.instrument_id.eq(first_trade.instrument_id)]
    if missing:
        st.warning(f"Faltan {missing} velas de {price_minutes} min en la sesión regular.")
    count, pnl = st.columns(2)
    count.metric("Operaciones en la sesión", len(trades))
    pnl.metric("P&L neto de la sesión", render_value("net_profit_usd", trades.net_usd.sum()))
    st.caption(f"Sesión regular de 09:30 a 16:00 NY · Velas de {price_minutes} min")
    figure = minute_candle_figure(price_bars, macd_panel=is_macd, price_minutes=price_minutes)
    figure.update_xaxes(range=[stamp.isoformat() for stamp in ny_axis([
        left - pd.Timedelta(seconds=18 * price_minutes), right,
    ])])
    profile_bars, profile_minutes = price_bars, price_minutes
    if is_macd:
        profile_minutes = rules["indicator_minutes"]
        profile_bars = indicator.rename(columns={"bar_open_utc": "bar_start_utc"})
        add_macd_panel(figure, indicator, profile_minutes, native=native)
    add_session_profile(figure, profile_bars, left, minutes=profile_minutes, tick=rules.get("tick_points", .25))
    signals = read_table(run, "signals.csv", ("signal_utc",))
    if {"publisher_id", "instrument_id"} <= set(signals):
        signals = signals.loc[signals.publisher_id.eq(first_trade.publisher_id)
                              & signals.instrument_id.eq(first_trade.instrument_id)]
    discarded = add_discarded_signal_markers(figure, signals, left, right)
    trade_fill_markers(figure, trades, directional=True)
    show_candle_chart(figure, 850 if is_macd else 650)
    trade_table(trades)
    if discarded is not None:
        with st.expander(f"Señales descartadas ({len(discarded)})"):
            st.dataframe(discarded, hide_index=True, width="stretch")


def ml_visual_predictions(data, threshold):
    """Derive display decisions from scores without changing archived decisions."""
    if not 0 <= threshold <= 1:
        raise ValueError("El umbral visual debe estar entre 0 y 1")
    columns = ["score_short", "score_flat", "score_long"]
    visual = data.dropna(subset=columns).copy()
    scores = visual[columns]
    confidence = scores.max(axis=1)
    tied = scores.eq(confidence, axis=0).sum(axis=1).gt(1)
    winner = scores.idxmax(axis=1).map({"score_short": "SHORT", "score_flat": "FLAT", "score_long": "LONG"})
    winner = winner.mask(tied, "FLAT")
    visual["visual_winner"] = winner
    visual["visual_tied"] = tied
    visual["visual_confidence"] = confidence
    visual["visual_decision"] = winner.mask(winner.ne("FLAT") & confidence.lt(threshold), "LOW_CONFIDENCE")
    return visual


def ml_target_details(row, side, events, rules, features, visual_threshold):
    """Explain an archived label using its own hypothetical outcome and costs."""
    label_rules = rules.get("label_rules", {})
    criterion = label_rules.get("positive")
    strict_2r = criterion == "target_touch at 2R and net_usd > 0"
    swing_travel = label_rules.get("method") == "local_extrema_travel"
    details = ["Etiqueta retrospectiva; operación hipotética independiente"]
    if swing_travel:
        details = [f"Extremos locales con propagación ±2 velas y al menos "
                   f"{label_rules['min_net_travel_atr']:g} ATR de recorrido neto en {label_rules['window_bars']} velas."]
    elif strict_2r:
        details += ["Criterio: alcanzar el take-profit de 2R y P&L neto positivo",
                    "Umbral de etiqueta: 2R y P&L neto &gt; 0 USD"]
    elif criterion == "net_usd > 0":
        details += ["Criterio: operación hipotética rentable", "Umbral de etiqueta: P&L neto &gt; 0 USD"]
        if holding := label_rules.get("holding_bars"):
            details.append(f"Horizonte: {holding} velas completas, con stop y cierre de sesión activos")
    else:
        details.append("Criterio: etiqueta retrospectiva archivada; regla detallada no disponible en esta ejecución")
    event = events.get((row.available_utc, side))
    if event and event.get("label_status") in ("labeled_close", "labeled_wick"):
        shape = "Ventana de un extremo de cierre" if event["label_status"] == "labeled_close" else "Extremo de máximo/mínimo"
        if event["label_status"] == "labeled_wick" and label_rules.get("wick_candidate_radius_bars"):
            shape = "Ventana de un extremo de mecha"
        details.append(f"Origen de la etiqueta: {shape}")
    if event is not None and pd.notna(event.get("net_usd")):
        details.append(f"P&L hipotético neto: {event['net_usd']:+.2f} USD")
        if pd.notna(event.get("fees_usd")):
            details.append(f"Comisiones de la etiqueta: {event['fees_usd']:.2f} USD")
        for field, title in (("entry", "Entrada hipotética"), ("exit", "Salida hipotética")):
            if pd.notna(event.get(field)):
                details.append(f"{title}: {event[field]:.2f}")
        reason = event.get("reason", "No disponible")
        if reason == "label_horizon":
            reason = "apertura siguiente al horizonte de etiquetado"
        details.append(f"Motivo de salida: {reason}")
        opposite = events.get((row.available_utc, -side))
        if (strict_2r and opposite is not None and opposite.get("reason") == "target_touch"
                and pd.notna(opposite.get("net_usd")) and opposite["net_usd"] > 0):
            details.append(f"Ambas direcciones alcanzan 2R; elegida por mayor P&L neto "
                           f"(opuesta: {opposite['net_usd']:+.2f} USD)")
    elif not swing_travel:
        details.append("P&L hipotético: no disponible en los eventos archivados")
    if "slippage_ticks" in label_rules and "commission_per_side" in label_rules:
        details.append(f"Costes de etiquetado: {label_rules['slippage_ticks']} ticks y "
                       f"{label_rules['commission_per_side']:.2f} USD por lado")
    if "confidence_threshold" in rules:
        details.append(f"Umbral de confianza de la ejecución: {rules['confidence_threshold']:.1%} (no etiqueta targets)")
    if visual_threshold is not None:
        details.append(f"Umbral de confianza visual: {visual_threshold:.1%} (no etiqueta targets)")
    details.append(f"Variables de esta vela al cierre: {row.available_utc.tz_convert(NY):%H:%M} NY")
    details.extend(ml_feature_details(row, features))
    for name, title in (("macd", "MACD"), ("signal", "Signal SMA9"), ("rsi14", "RSI14 Wilder"), ("ema9", "EMA9 del precio")):
        value = getattr(row, name, None)
        if name not in features and pd.notna(value):
            details.append(f"{title}: {value:.8g}")
    return "<br>".join(details)


def ml_extrema_target_candidates(data, label_events, rules, features, threshold):
    events = label_events.set_index(["available_utc", "direction"]).to_dict("index")
    candles = {row.available_utc: row for row in data.itertuples()}
    extrema = label_events.close_extremum_zone | label_events.wick_extremum
    candidates = label_events.loc[extrema].merge(
        data[["available_utc", "bar_open_utc", "high", "low"]], on="available_utc", validate="many_to_one",
    )
    descriptions = {
        "labeled_close": "Conservada",
        "labeled_wick": "Conservada",
        "filtered_by_net_pnl": "Eliminada · P&L neto no positivo",
        "direction_conflict": "Eliminada · Conflicto con la dirección opuesta",
    }
    details = []
    for event in candidates.itertuples():
        side = "LONG" if event.direction == 1 else "SHORT"
        description = descriptions.get(event.label_status)
        if event.label_status == "unfillable":
            description = f"Sin evaluar · {rejection_reason(event.status, event.direction)}"
        detail = ml_target_details(candles[event.available_utc], event.direction, events, rules, features, threshold)
        details.append(f"{side} · {description}<br>{detail}")
    return candidates.assign(target=candidates.direction, target_detail=details,
                             target_kept=candidates.label_status.isin(("labeled_close", "labeled_wick")))


def ml_prediction_layers(figure, data, signals, shown, *, threshold=None, show_all=False,
                         label_events=None, rules=None, features=None, prediction_offset=2):
    reasons = signals.drop_duplicates("signal_utc").set_index("signal_utc")["status"]
    events = {} if label_events is None else label_events.set_index(["available_utc", "direction"]).to_dict("index")
    features = features if features is not None else [name for name in ("macd_diff", "rsi_change", "price_vs_ema9") if name in data]
    multiclass = "score_flat" in data
    if multiclass:
        if threshold is None:
            raise ValueError("Indica el umbral de confianza de la ejecución")
        visual = ml_visual_predictions(data, threshold)
    else:
        visual = data
    gap = candle_marker_gap(data)
    classes = [("long", 1), ("short", -1)]
    if multiclass and show_all:
        classes.append(("flat", 0))
    for name, side in classes:
        direction = name.upper()
        target_symbol, color = TARGET_MARKERS.get(side, (None, "#788392"))
        anchor = "low" if side == 1 else "high"
        if side and shown.get(f"target_{name}", False):
            column = f"target_{name}"
            historical = data.loc[data[column].eq(1) if column in data else data.target.eq(side)]
            if not historical.empty:
                hover = [(str(row.available_utc), ml_target_details(row, side, events, rules or {}, features, threshold))
                         for row in historical.itertuples()]
                figure.add_scatter(x=ny_axis(historical.bar_open_utc), y=(historical[anchor] - side * gap).tolist(),
                                   name=f"Target {direction} retrospectivo", mode="markers",
                                   marker=dict(color=color, size=TARGET_MARKER_SIZE, symbol=target_symbol),
                                   customdata=hover,
                                   hovertemplate=f"Target {direction} retrospectivo" + "<br>%{x|%H:%M} NY"
                                                 "<br>%{customdata[1]}<extra></extra>", row=1, col=1)
        if shown.get(f"prediction_{name}", name == "flat"):
            if multiclass:
                decision = "visual_winner" if show_all else "visual_decision"
                positive = visual.loc[visual[decision].eq(direction)]
            else:
                positive = visual.loc[visual[f"pred_{name}"].eq(1)]
            if not positive.empty:
                hover = []
                for row in positive.itertuples():
                    winner = row.visual_winner + (" (empate)" if row.visual_tied else "") if multiclass else "Modelos independientes"
                    archived_decision = getattr(row, "decision", direction)
                    visual_decision = row.visual_decision if multiclass else archived_decision
                    hover.append((str(row.available_utc), row.score_long, row.score_short,
                                  row.score_flat if multiclass else None, winner,
                                  visual_decision, archived_decision,
                                  reasons.get(row.available_utc, "Fuera de ventana de entrada"), row.close))
                details = "<br>Score LONG %{customdata[1]:.3f}<br>Score SHORT %{customdata[2]:.3f}"
                if multiclass:
                    details += "<br>Score FLAT %{customdata[3]:.3f}<br>Ganadora: %{customdata[4]}"
                    details += "<br>Con umbral visual: %{customdata[5]}"
                level = positive[anchor] - side * prediction_offset * gap if side else positive.close
                marker = dict(color=color, size=14, symbol="diamond-open", line=dict(width=2)) if side else dict(
                    color=color, size=10, symbol="x",
                )
                figure.add_scatter(x=ny_axis(positive.available_utc), y=level.tolist(),
                                   name=f"Predicción {direction}", mode="markers",
                                   marker=marker, customdata=hover,
                                   hovertemplate=f"Predicción {direction}" + " %{x|%H:%M} NY" + details
                                                 + "<br>Decisión archivada: %{customdata[6]}"
                                                 "<br>Estado histórico: %{customdata[7]}"
                                                 "<br>Cierre de señal: %{customdata[8]:.2f}<extra></extra>",
                                   row=1, col=1)
            if name != "flat":
                figure.add_scatter(x=ny_axis(data.available_utc), y=data[f"score_{name}"].tolist(),
                                   name=f"Score {direction}", mode="lines", line=dict(color=color, shape="hv"),
                                   row=3, col=1)
    if "score_flat" in data:
        figure.add_scatter(x=ny_axis(data.available_utc), y=data.score_flat.tolist(), name="Score FLAT",
                           mode="lines", line=dict(color="#788392", shape="hv"), row=3, col=1)
        figure.add_hline(y=threshold, line_dash="dot", line_color=BLUE,
                         annotation_text=f"Umbral visual {threshold:.1%}", row=3, col=1)
    figure.update_yaxes(title_text="Score" if "score_flat" in data else "Score ponderado", range=[0, 1], row=3, col=1)


def add_ml_indicator_panels(figure, data, minutes, *, native):
    """Display the strategy's indicators and archived features on synchronized axes."""
    timestamp = "bar_open_utc" if native else "available_utc"
    x = ny_axis(data[timestamp])
    opens = data.bar_open_utc.dt.tz_convert(NY).dt.strftime("%H:%M")
    closes = data.available_utc.dt.tz_convert(NY).dt.strftime("%H:%M")
    intervals = (opens + "–" + closes).tolist()
    hover = "Vela %{customdata} NY · valor al cierre<br>"
    figure.add_scatter(x=x, y=data.ema9, name="EMA9 del precio", mode="lines", line=dict(color="#a57619", shape="hv"),
                       customdata=intervals, hovertemplate=hover + "EMA9 %{y:.4f}<extra></extra>", row=1, col=1)
    for side, title, color, symbol in ((1, "Precio cruza sobre EMA9", GREEN, "triangle-up-open"),
                                       (-1, "Precio cruza bajo EMA9", RED, "triangle-down-open")):
        crosses = data.loc[data.ema9_cross.eq(side)]
        figure.add_scatter(x=ny_axis(crosses[timestamp]), y=crosses.close, name=title, mode="markers",
                           marker=dict(color=color, size=9, symbol=symbol),
                           customdata=(opens.loc[crosses.index] + "–" + closes.loc[crosses.index]).tolist(),
                           hovertemplate=hover + title + " · confirmado al cierre<extra></extra>", row=1, col=1)
    add_macd_panel(figure, data, minutes, native=native, row=4, histogram_label="macd_diff · MACD − Signal")
    figure.add_scatter(x=x, y=data.rsi14, name="RSI14 Wilder", mode="lines", line=dict(color=BLUE, shape="hv"),
                       customdata=intervals, hovertemplate=hover + "RSI14 %{y:.4f}<extra></extra>",
                       row=5, col=1, secondary_y=False)
    figure.add_bar(x=x, y=data.rsi_change, name="rsi_change · ΔRSI", opacity=.35,
                   marker_color=[GREEN if value > 0 else RED for value in data.rsi_change],
                   customdata=intervals, hovertemplate=hover + "rsi_change %{y:+.6f} puntos RSI<extra></extra>",
                   row=5, col=1, secondary_y=True)
    for level in (30, 50, 70):
        figure.add_hline(y=level, line_dash="dot", line_color="#94a3b8", row=5, col=1, secondary_y=False)
    figure.update_yaxes(title_text="RSI14", range=[0, 100], row=5, col=1, secondary_y=False)
    figure.update_yaxes(title_text="ΔRSI", zeroline=True, row=5, col=1, secondary_y=True)
    figure.add_scatter(x=x, y=data.price_vs_ema9, name="price_vs_ema9", mode="lines", line=dict(color="#8f63c8", shape="hv"),
                       customdata=intervals, hovertemplate=hover + "(close − EMA9) / close = %{y:.8f} (%{y:.4%})<extra></extra>",
                       row=6, col=1)
    figure.add_hline(y=0, line_dash="dot", line_color="#64748b", row=6, col=1)
    figure.update_yaxes(title_text="Distancia EMA9", tickformat=".2%", row=6, col=1)
    figure.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor")


def local_extrema_session_label_audit(candles, day):
    """Rebuild a session's candidates and travel outcomes with its archived history."""
    history = candles.loc[candles.session.le(day)].set_index("available_utc")[mes_local_extrema.BAR_COLUMNS]
    session = history.loc[history.session.eq(day)]
    pivots = mes_local_extrema.swing_labels(session)
    propagated = mes_local_extrema.propagate_targets(pivots)
    filtered = mes_local_extrema.filter_travel(history.assign(target=propagated.target))
    return filtered.loc[session.index]


def ml_candle_view(run):
    st.header("Velas y decisiones LightGBM")
    rules, config = run["config"]["rules"], run["config"]
    training_view = False
    training_candles = None
    if config.get("validation_protocol"):
        source = st.radio("Datos del modelo", ("Validación", "Entrenamiento"), horizontal=True,
                          key=f"ml_data_source_{run['id']}")
        training_view = source == "Entrenamiento"
        if training_view:
            training_candles, training = read_ml_training_predictions(run)
            config = config | {"start_ny": training["start_ny"], "end_ny_exclusive": training["end_ny_exclusive"]}
            run = run | {"label_phase": "training"}
            st.caption("Entrenamiento: etiquetas y predicciones dentro de muestra. No son resultados fuera de muestra. "
                       "Se muestran las variables archivadas; no se reinician indicadores al recortar una sesión.")
        else:
            st.caption(f"Validación posterior al entrenamiento · {config['start_ny']} → {config['end_ny_exclusive']} (fin exclusivo).")
    features = list(rules["feature_columns"])
    if "combined_indicator_weights" in rules and "combined_indicator" not in features:
        features.append("combined_indicator")
    minutes = rules.get("indicator_minutes", rules["execution_minutes"])
    if minutes != rules["execution_minutes"]:
        st.caption(f"Velas de señal y trailing de {minutes} minutos. Fills, stops y objetivos con barras de "
                   f"{rules['execution_minutes']} minuto.")
    archived_candles = training_candles if training_view else read_macd_indicator(run)
    candles = archived_candles
    local_extrema = config.get("experiment") == mes_local_extrema.STRATEGY
    if local_extrema:
        rules = rules | {"label_rules": mes_local_extrema.TRAVEL_RULES | {"method": "local_extrema_travel"}}
    indicators_ready = False
    if not training_view:
        try:
            candles = ml_indicator_values(candles)
            indicators_ready = True
        except ValueError as error:
            st.warning(f"Indicadores no disponibles: {error}. Se conserva el gráfico con los datos archivados.")
    candles = candles.loc[candles.session.between(config["start_ny"][:10], config["end_ny_exclusive"][:10], inclusive="left")]
    if candles.empty:
        st.info("La ejecución carece de velas en el periodo.")
        return
    trades = read_trades(run)
    if training_view:
        trades = trades.iloc[:0]
    view = st.radio("Ver", ("Sesión completa",) if training_view else ("Sesión completa", "Operaciones"),
                    horizontal=True, key=f"ml_candle_mode_{training_view}" if config.get("validation_protocol") else "ml_candle_mode")
    if view == "Operaciones":
        trades = filtered_trades(trades, "ml_candles")
        if trades.empty:
            st.info("La selección no contiene operaciones.")
            return
        index = st.selectbox("Operación", trades.index, key="ml_trade", format_func=lambda key: (
            f"{trades.at[key, 'entry_utc'].tz_convert(NY):%d/%m/%Y %H:%M} · {trades.at[key, 'net_usd']:+.2f} USD"))
        trades = trades.loc[[index]]
        trade = trades.iloc[0]
        day = str(trade.entry_utc.tz_convert(NY).date())
    else:
        day = st.selectbox("Sesión NY", sorted(candles.session.unique()),
                           key=f"ml_session_date_{training_view}" if config.get("validation_protocol") else "ml_session_date")
        trades = trades.loc[trades.entry_utc.dt.tz_convert(NY).dt.strftime("%Y-%m-%d").eq(day)]
    session_candles = candles.loc[candles.session.eq(day)]
    data = session_candles
    if view == "Operaciones":
        padding = pd.Timedelta(minutes=4 * minutes)
        data = data.loc[data.bar_open_utc.ge(pd.Timestamp(trade.indicator_open_utc) - padding)
                        & data.available_utc.le(trade.exit_utc + padding)]
    if data.empty:
        st.info("Faltan las velas archivadas de la selección.")
        return
    uses_delta = "volume_delta" in features
    data = data.assign(volume_delta=candle_volume_delta(data))
    if not uses_delta:
        features.append("volume_delta")
    delta_column = {"volume_delta": st.column_config.NumberColumn(
        "Delta estimado (contratos)",
        help=("Variable de entrada del modelo." if uses_delta else "Referencia visual para este modelo.")
        + " Se calcula con el volumen y el signo de cierre menos apertura.",
    )}
    signals = read_table(run, "signals.csv", ("signal_utc",))
    if training_view:
        signals = pd.DataFrame({"signal_utc": data.available_utc, "status": "training_no_execution"})
    signals = signals.loc[signals.signal_utc.isin(data.available_utc)]
    missing_features = [column for column in features if column not in signals and column in data]
    if missing_features:
        signals = signals.join(data.set_index("available_utc")[missing_features], on="signal_utc")
    threshold, show_all = None, False
    if "score_flat" in data:
        original_threshold = float(rules["confidence_threshold"])
        filter_area, threshold_area = st.columns(2)
        prediction_mode = filter_area.selectbox(
            "Predicciones a mostrar", ("Con filtro de confianza", "Todas (sin filtro de confianza)"),
            key=f"ml_prediction_mode_{run['id']}",
            help="Todas incluye LONG, SHORT y FLAT como clase ganadora, también por debajo del umbral.",
        )
        show_all = prediction_mode == "Todas (sin filtro de confianza)"
        threshold = threshold_area.number_input(
            "Umbral visual (%)", min_value=0., max_value=100., value=original_threshold * 100,
            step=1., format="%.1f", key=f"ml_visual_threshold_{run['id']}",
            help="Valor inicial: el umbral de esta ejecución. Afecta únicamente a la visualización.",
        ) / 100
        st.caption(f"Umbral de la ejecución: {original_threshold:.1%}. El umbral visual no recalcula operaciones ni métricas. "
                   + ("Se muestran todas las clases ganadoras, sin aplicar el filtro de confianza." if show_all else
                      "Se muestran LONG y SHORT cuando ganan y alcanzan el umbral visual."))
    target_area, model_area, trades_area = st.columns(3)
    controls = {}
    for area, widgets in (
        (target_area, (("target_long", "Target LONG", True), ("target_short", "Target SHORT", True))),
        (model_area, (("prediction_long", "Predicciones LONG", True), ("prediction_short", "Predicciones SHORT", True))),
        (trades_area, (("entry_long", "Entradas LONG", True), ("entry_short", "Entradas SHORT", True),
                       ("exits", "Salidas", True), ("stop", "Stop-loss", True), ("target", "Take-profit", True))),
    ):
        for key, label, default in widgets:
            controls[key] = (False if key == "target" and rules.get("take_profit", True) is None else
                             area.checkbox(label, value=default, key=f"ml_show_{key}"))
    if show_all:
        controls["prediction_flat"] = model_area.checkbox("Predicciones FLAT", value=True, key="ml_show_prediction_flat")
    show_targets = controls["target_long"] or controls["target_short"]
    target_candidates = None
    if show_targets and local_extrema:
        label_audit = local_extrema_session_label_audit(archived_candles, day)
        known = session_candles.set_index("available_utc").target.dropna()
        if known.empty:
            data = data.assign(target=label_audit.filtered_target.reindex(data.available_utc).array)
            st.caption("Targets retrospectivos reconstruidos para esta sesión con las velas archivadas.")
        if label_audit.filtered_target.reindex(known.index).eq(known).fillna(False).all():
            target_candidates = travel_target_candidates(label_audit.loc[label_audit.index.isin(data.available_utc)])
        else:
            st.warning("La reconstrucción del filtro difiere de las etiquetas archivadas. Se muestran las archivadas.")
    native_indicators = True
    if indicators_ready:
        alignment = st.radio("Alineación de indicadores", ("Vela del target", "Cierre (confirmación)"), horizontal=True,
                             key=f"ml_indicator_alignment_{run['id']}",
                             help="Vela del target coloca el valor en la apertura de su vela; se conoce al cierre indicado en el tooltip.")
        native_indicators = alignment == "Vela del target"
    label_events = None
    if show_targets and rules.get("label_rules", {}).get("method") in (
        "independent_hypothetical_entries", "local_extrema_then_simulated_net_pnl",
    ):
        try:
            label_events = read_ml_label_events(run, data.available_utc.min(), data.available_utc.max())
            if rules["label_rules"]["method"] == "local_extrema_then_simulated_net_pnl":
                target_candidates = ml_extrema_target_candidates(data, label_events, rules, features, threshold)
        except (OSError, ValueError, KeyError) as error:
            st.warning(f"No se pudo verificar el P&L de las etiquetas: {error}. Los targets mostrarán los datos disponibles.")
    marker_controls = controls.copy()
    if target_candidates is not None:
        target_view = target_area.radio("Etiquetas en el gráfico", TARGET_VIEWS, key=f"ml_target_display_{run['id']}")
        directions = [side for side, name in ((1, "long"), (-1, "short")) if controls[f"target_{name}"]]
        target_candidates = target_candidates.loc[target_candidates.target.isin(directions)]
        marker_controls.update(target_long=False, target_short=False)
    figure = minute_candle_figure(data.rename(columns={"bar_open_utc": "bar_start_utc"}),
                                 macd_panel=True, price_minutes=minutes, ml_panels=indicators_ready,
                                 feature_columns=features)
    if indicators_ready:
        add_ml_indicator_panels(figure, data, minutes, native=native_indicators)
    if target_candidates is not None:
        add_target_filter_markers(figure, data, target_candidates, target_view)
    ml_prediction_layers(figure, data, signals, marker_controls, threshold=threshold, show_all=show_all,
                         label_events=label_events, rules=rules, features=features,
                         prediction_offset=3.75 if target_candidates is not None else 2)
    sides = [side for side, name in ((1, "long"), (-1, "short")) if controls[f"entry_{name}"]]
    trade_fill_markers(figure, trades, directional=True, entry_sides=sides, exits=controls["exits"])
    for field, label, color in (("stop", "Stop-loss", RED), ("target", "Take-profit", GREEN)):
        if controls[field]:
            for position, row in enumerate(trades.itertuples(index=False)):
                updates = json.loads(row.trailing_stop_history) if field == "stop" and hasattr(row, "trailing_stop_history") else []
                times = [row.entry_utc, *(pd.Timestamp(stamp) for stamp, _ in updates), row.exit_utc]
                levels = [getattr(row, field), *(stop for _, stop in updates)]
                figure.add_scatter(x=ny_axis(times), y=[*levels, levels[-1]], name=label, legendgroup=field,
                                   showlegend=position == 0, mode="lines", line=dict(color=color, dash="dash", shape="hv"),
                                   row=1, col=1)
    selection = show_candle_chart(figure, 1250 if indicators_ready else 830,
                                 selection_key=f"ml_chart_{run['id']}_{day}_{view}_{native_indicators}")
    if target_candidates is not None:
        st.caption("Flechas para candidatos iniciales, círculos azules para conservados y cruces para eliminados.")
    else:
        st.caption("Flechas en la vela etiquetada, rombos en el cierre de confirmación y triángulos en el precio de entrada.")
    if indicators_ready:
        st.caption("MACD = EMA12 − EMA26; Signal = SMA9 del MACD; macd_diff = MACD − Signal. "
                   "RSI14 Wilder y rsi_change = RSI actual − anterior. price_vs_ema9 = (cierre − EMA9) / cierre. "
                   "Los cruces se confirman al cierre; los niveles RSI 30/50/70 son referencias visuales.")
    points = selection.selection.points if selection else []
    if points:
        point = points[-1]
        trace = figure.data[point["curve_number"]]
        stamp = pd.Timestamp(point["x"])
        stamp = stamp.tz_localize(NY) if stamp.tzinfo is None else stamp.tz_convert(NY)
        st.write(f"{trace.name or 'Vela'} · {stamp:%d/%m/%Y %H:%M} NY")
        name = trace.name or ""
        label_marker = name.startswith(("Target ", "Iniciales · ")) or name in ("Conservadas", "Eliminadas")
        if "customdata" in point and (label_marker or name.startswith("Predicción ")):
            custom = point["customdata"]
            available = pd.Timestamp(custom[0] if isinstance(custom, list) else custom)
            row = data.loc[data.available_utc.eq(available)]
            targets = [column for column in ("target", "target_long", "target_short") if column in row]
            score_columns = [column for column in ("score_long", "score_short", "score_flat") if column in row]
            detail_columns = ["available_utc", *targets, "decision", *features, *score_columns]
            if threshold is not None:
                row = ml_visual_predictions(row, threshold)
                detail_columns.extend(["visual_winner", "visual_decision"])
            st.dataframe(row[detail_columns], column_config=delta_column, hide_index=True, width="stretch")
            if isinstance(custom, list):
                st.write(custom[1].replace("<br>", "\n\n") if label_marker else custom[7])
            elif "score_flat" in data:
                st.write("Etiqueta de una operación hipotética que alcanzó el objetivo de 2R.")
            elif "target_long" in targets:
                st.write("Etiqueta de una operación hipotética con P&L neto positivo.")
            else:
                st.write("Etiqueta retrospectiva propagada desde un extremo aceptado por el movimiento futuro de diez cierres.")
        else:
            selected_trades = trades.loc[trades.entry_utc.eq(stamp) | trades.exit_utc.eq(stamp)]
            if not selected_trades.empty:
                trade_table(selected_trades)
            if (trace.name or "").startswith("Entrada "):
                entry_signal = signals.loc[signals.signal_utc.eq(stamp) & signals.status.eq("filled")]
                if not entry_signal.empty:
                    st.caption("Se ejecutó una sola predicción direccional, con la otra dirección en cero.")
                    st.dataframe(entry_signal[["decision", "pred_long", "pred_short", *features,
                                               "score_long", "score_short"]], column_config=delta_column,
                                 hide_index=True, width="stretch")
    with st.expander("Variables por vela, predicciones y targets", expanded=uses_delta):
        targets = [column for column in ("target", "target_long", "target_short") if column in data]
        scores = [column for column in ("score_long", "score_short", "score_flat", "confidence") if column in data]
        columns = ["bar_open_utc", "available_utc", *features, "pred_long", "pred_short", *scores, *targets, "decision"]
        display = data[columns].copy()
        indicator_columns = [column for column in ("macd", "signal", "cross", "rsi14", "ema9", "ema9_cross")
                             if column in data and column not in display]
        display = display.join(data[indicator_columns])
        if threshold is not None:
            visual = ml_visual_predictions(data, threshold)
            display = display.join(visual[["visual_winner", "visual_decision"]]).rename(columns={
                "visual_winner": "Ganadora sin filtro", "visual_decision": "Decisión con umbral visual",
            })
        display["Estado de ejecución"] = display.available_utc.map(signals.set_index("signal_utc").status)
        for name in ("bar_open_utc", "available_utc"):
            display[name] = display[name].dt.tz_convert(NY).dt.strftime("%H:%M:%S")
        st.dataframe(display, column_config=delta_column, hide_index=True, width="stretch")
    if not trades.empty:
        trade_table(trades)


def candle_view(run):
    strategy = run["config"].get("experiment")
    if is_ml_run(run["config"]) or strategy == mes_local_extrema.STRATEGY:
        ml_candle_view(run)
        return
    st.header("Visor de operaciones")
    is_var = strategy in VAR_EXPERIMENTS
    value_entry = has_value_entry_filter(run["config"])
    is_macd = strategy in MACD_EXPERIMENTS or value_entry
    views = ("Operaciones", "Sesión completa", "Setups descartados") if is_var else ("Operaciones", "Sesión completa")
    view = st.radio("Ver", views, horizontal=True, key="candle_view_mode")
    if view == "Setups descartados":
        var_discarded(run)
        return
    trades = read_trades(run)
    if view == "Operaciones":
        trades = filtered_trades(trades, "candles")
    if trades.empty:
        st.info("La selección no contiene operaciones.")
        return
    if view == "Sesión completa":
        full_session_view(run, trades, is_macd=is_macd)
        return
    trade_table(trades)
    def label(index):
        item = trades.loc[index]
        direction = "Long" if item["direction"] == 1 else "Short"
        return f"{item['entry_utc'].tz_convert(NY):%d/%m/%Y %H:%M} · {direction} · {item['net_usd']:+.2f} USD"
    trade = trades.loc[st.selectbox("Operación", trades.index, format_func=label)]
    signals = read_table(run, "signals.csv", ("signal_utc",))
    matched = signals.loc[(signals["signal_utc"] == trade["signal_utc"]) &
                          (signals["instrument_id"] == trade["instrument_id"]) &
                          (signals["publisher_id"] == trade["publisher_id"]) &
                          (signals["direction"] == trade["direction"])]
    signal = matched.iloc[0] if len(matched) == 1 else None
    rules = run["config"].get("rules", {})
    single_timeframe = is_macd and rules.get("execution_mode") == "single_timeframe"
    price_minutes = rules["execution_minutes"] if single_timeframe else 1
    if single_timeframe:
        width = pd.Timedelta(minutes=price_minutes)
        left = pd.Timestamp(trade.indicator_open_utc) - width
        right = trade.exit_utc + width
    else:
        directory = st.text_input("Ruta alternativa del snapshot Parquet").strip() or None
        price_bars, missing = candle_window(run, trade, signal, directory)
        if missing:
            st.warning(f"Faltan {missing} minutos en la ventana mostrada.")
        left = price_bars.bar_start_utc.min()
        right = price_bars.bar_start_utc.max() + pd.Timedelta(minutes=1)
    if is_macd:
        timeframe = rules["indicator_minutes"]
        native = False
        if timeframe > 1 and not single_timeframe:
            chart_timeframe = st.radio("Velas de precio", (1, timeframe),
                                       format_func=lambda size: "1 minuto" if size == 1 else f"{size} minutos (MACD)",
                                       horizontal=True)
            native = chart_timeframe == timeframe
        indicator = read_macd_indicator(run)
        visible = (indicator.bar_open_utc.ge(left) & indicator.available_utc.le(right)
                   & indicator.publisher_id.eq(trade.publisher_id) & indicator.instrument_id.eq(trade.instrument_id))
        indicator = indicator.loc[visible]
        if single_timeframe and indicator.empty:
            raise ValueError("El run no contiene velas de ejecución para esta operación.")
        if (single_timeframe or native) and not indicator.empty:
            price_bars = indicator.rename(columns={"bar_open_utc": "bar_start_utc"})
            price_minutes = timeframe
        elif native:
            st.info("La ventana solo contiene velas de precio de un minuto.")
            native = False
    figure = minute_candle_figure(price_bars, macd_panel=is_macd, price_minutes=price_minutes)
    if is_macd:
        macd_overlay(figure, indicator, trade, timeframe, price_minutes=price_minutes, native=native,
                     show_one_r=strategy == MACD_MOMENTUM)
    if signal is not None:
        figure.add_scatter(x=ny_axis([signal["signal_utc"]]), y=[signal["signal_close"]],
                           name="Señal confirmada", mode="markers", marker=dict(size=13, symbol="diamond", color=BLUE))
        for field, text in (("range_low", "Mínimo OR"), ("range_high", "Máximo OR"),
                            ("val", "VAL anterior"), ("vah", "VAH anterior"), ("poc", "POC anterior")):
            if field in signal and pd.notna(signal[field]):
                figure.add_hline(y=signal[field], annotation_text=text, line_dash="dot", line_color=BLUE, row=1, col=1)
        if rules.get("range_start") and rules.get("range_end"):
            entry_date = trade["entry_utc"].tz_convert(NY).date()
            figure.add_vrect(x0=f"{entry_date} {rules['range_start']}", x1=f"{entry_date} {rules['range_end']}",
                             fillcolor=BLUE, opacity=0.08, line_width=0, row=1, col=1)
        if is_var:
            rejection = pd.to_datetime(signal["rejection_bar_utc"], utc=True)
            confirmation = pd.to_datetime(signal["confirmation_bar_utc"], utc=True)
            var_overlay(figure, price_bars, json.loads(signal["frozen_profile_json"]), rejection, confirmation, trade)
        elif strategy in MACD_VALUE_EXPERIMENTS or value_entry:
            available = pd.Timestamp(signal["profile_available_utc"])
            for key, name, color in (("profile_vah", "VAH de la señal", BLUE), ("profile_val", "VAL de la señal", GREEN)):
                figure.add_scatter(x=ny_axis([available, signal["signal_utc"]]), y=[signal[key]] * 2,
                                   name=name, mode="lines", line=dict(color=color, dash="dash"), row=1, col=1)
            if pd.notna(trade.get("value_signal_class")):
                st.caption(f"Señal {trade['value_signal_class']} · niveles fijados al abrir la vela de señal de {timeframe} min")
        elif not is_macd and pd.notna(signal.get("reference_source")):
            fvab_002_overlay(figure, signal, trade, price_bars)
    else:
        st.warning("No se encontró una señal inequívoca para esta operación.")
    trade_fill_markers(figure, trades.loc[[trade.name]], directional=is_macd)
    if pd.notna(trade.get("invalidation_available_utc")):
        stamp = pd.to_datetime(trade["invalidation_available_utc"], utc=True)
        figure.add_scatter(x=ny_axis([stamp]), y=[trade["invalidation_close"]],
                           name="Invalidación confirmada", mode="markers",
                           marker=dict(size=13, symbol="diamond-open", color=RED))
    for field, text, color in (("stop", "Stop", RED), ("target", "Objetivo", GREEN)):
        if not (is_var or is_macd) and pd.notna(trade[field]):
            figure.add_hline(y=trade[field], annotation_text=text, line_dash="dash", line_color=color, row=1, col=1)
    st.caption("La señal se confirma al cierre. Su timestamp puede coincidir con la apertura de la siguiente vela de ejecución.")
    if is_var or is_macd:
        st.caption(f"Salida · {trade['reason']} · P&L neto {trade['net_usd']:+.2f} USD")
    show_candle_chart(figure, 850 if is_macd else 650)


def add_macd_panel(figure, data, timeframe, *, native, row=3, histogram_label="Histograma MACD"):
    timestamp = "bar_open_utc" if native else "available_utc"
    x = ny_axis(data[timestamp])
    opens = data.bar_open_utc.dt.tz_convert(NY).dt.strftime("%H:%M")
    closes = data.available_utc.dt.tz_convert(NY).dt.strftime("%H:%M")
    intervals = (opens + "–" + closes).tolist()
    candle_time = "Vela %{customdata} NY<br>"
    colors = {"AQUA": "#0cb9b0", "BLUE": "#3564da", "RED": "#dc4855", "MAROON": "#702744", "YELLOW": "#e7a829"}
    figure.add_bar(x=x, y=data.histogram, marker_color=data.histogram_state.map(colors).fillna("#cbd5e1").tolist(),
                   width=(timeframe if native else 1) * 39_000, name=histogram_label,
                   text=data.histogram_state, customdata=intervals,
                   hovertemplate=candle_time + "%{text} · Histograma %{y:.6f}<extra></extra>", row=row, col=1)
    for column, title, color in (("macd", "MACD", BLUE), ("signal", "Signal SMA 9", "#a57619")):
        figure.add_scatter(x=x, y=data[column], name=title, mode="lines",
                           line=dict(color=color, shape="linear" if native else "hv"), customdata=intervals,
                           hovertemplate=candle_time + f"{title} " + "%{y:.4f}<extra></extra>",
                           row=row, col=1)
    for side, title, color in ((1, "Cruce alcista", GREEN), (-1, "Cruce bajista", RED)):
        crosses = data.loc[data.cross.eq(side)]
        figure.add_scatter(x=ny_axis(crosses[timestamp]), y=crosses.signal.tolist(), name=title, mode="markers",
                           marker=dict(color=color, size=9, symbol="circle"),
                           customdata=(opens.loc[crosses.index] + "–" + closes.loc[crosses.index]).tolist(),
                           hovertemplate=candle_time + f"{title} confirmado al cierre" + "<extra></extra>",
                           row=row, col=1)
    figure.add_hline(y=0, line_dash="dot", line_color="#64748b", row=row, col=1)
    figure.update_yaxes(title_text=f"MACD · {timeframe} min", row=row, col=1)


def macd_overlay(figure, data, trade, timeframe, *, price_minutes, native, show_one_r):
    add_macd_panel(figure, data, timeframe, native=native)
    if show_one_r and pd.notna(armed := trade.get("momentum_armed_utc")):
        level = trade.entry + trade.direction * trade.initial_risk_points
        figure.add_scatter(x=ny_axis([pd.Timestamp(armed)]), y=[level], name="+1R observado", mode="markers",
                           marker=dict(symbol="diamond-open", color="#a57619", size=11), row=1, col=1)
    if pd.notna(momentum := trade.get("momentum_signal_utc")):
        confirmed = data.loc[data.available_utc.eq(pd.Timestamp(momentum))]
        figure.add_scatter(x=ny_axis(confirmed.available_utc), y=confirmed.histogram.tolist(),
                           name="Pérdida de momentum confirmada", mode="markers",
                           marker=dict(symbol="x", color="#a57619", size=10), row=3, col=1)
    start, available_at = ny_axis([pd.Timestamp(trade.indicator_open_utc), trade.signal_utc])
    figure.add_vrect(x0=start, x1=available_at, fillcolor=BLUE, opacity=.10, line_width=0, row=1, col=1)
    active_at = trade.get("entry_stop_active_utc")
    stop_until = pd.Timestamp(active_at) if pd.notna(active_at) else trade.exit_utc
    for key, label, color, end in (("stop", "Stop ATR", RED, stop_until), ("target", "Objetivo 2R", GREEN, trade.exit_utc)):
        figure.add_scatter(x=ny_axis([trade.entry_utc, end]), y=[trade[key]] * 2, name=label,
                           mode="lines", line=dict(color=color, dash="dash"))
    if pd.notna(active_at):
        figure.add_scatter(x=ny_axis([stop_until, trade.exit_utc]), y=[trade.active_stop_at_exit] * 2,
                           name="Stop al precio de entrada", mode="lines+markers", line=dict(color=RED, dash="dot"),
                           row=1, col=1)
    setup = data.loc[data.available_utc.eq(trade.signal_utc)]
    st.caption(
        "Cada punto se dibuja sobre su vela de precio. El valor del MACD se confirma al cierre."
        if native else f"Velas de precio de {price_minutes} min. El MACD de {timeframe} min se muestra al confirmarse."
    )
    with st.expander(f"Vela MACD de señal · {timeframe} min"):
        table = setup[["bar_open_utc", "available_utc", "open", "high", "low", "close", "macd", "signal",
                       "histogram", "histogram_state", "atr"]].copy()
        for col in ("bar_open_utc", "available_utc"):
            table[col] = table[col].dt.tz_convert(NY).dt.strftime("%H:%M NY")
        st.dataframe(table, hide_index=True, width="stretch")


def var_overlay(figure, bars, frozen, rejection, confirmation=None, trade=None):
    last = bars.bar_start_utc.iloc[-1]
    for level, color in (("vah", BLUE), ("val", GREEN)):
        figure.add_scatter(x=ny_axis([pd.Timestamp(frozen["available_utc"]), last]),
                           y=[frozen[level]] * 2, name=f"{level.upper()} actual congelado",
                           mode="lines", line=dict(color=color, dash="dot"))
    for value, label, color in ((rejection, "Vela de rechazo", "#b56a10"),
                                (confirmation, "Vela de confirmación", "#7752ae")):
        if value is not None:
            stamp = ny_axis([value])[0]
            figure.add_vrect(x0=stamp - pd.Timedelta(seconds=29), x1=stamp + pd.Timedelta(seconds=29),
                             fillcolor=color, opacity=.16, line_width=0, row=1, col=1)
            candle = bars.loc[bars.bar_start_utc.eq(value)]
            if not candle.empty:
                figure.add_scatter(x=[stamp], y=[candle.high.iloc[0]], name=label, mode="markers",
                                   marker=dict(color=color, size=10, symbol="diamond-open"))
    if trade is not None:
        updates = json.loads(trade["stop_updates_json"])
        trail_x = [pd.Timestamp(item["available_utc"]) for item in updates]
        initial_end = trail_x[0] if trail_x else trade.exit_utc
        figure.add_scatter(x=ny_axis([trade.entry_utc, initial_end]), y=[trade.stop] * 2,
                           name="Stop inicial", mode="lines", line=dict(color=RED, dash="dash"))
        if updates:
            trail_y = [item["stop"] for item in updates]
            figure.add_scatter(x=ny_axis([*trail_x, trade.exit_utc]), y=[*trail_y, trail_y[-1]],
                               name="Trailing stop", mode="lines+markers", line=dict(color=RED, shape="hv"))


def var_discarded(run):
    events = read_run_events(run)
    attempts = events.loc[events.event.eq("breakout_attempt") & events.setup_id.notna()]
    filled = events.loc[events.event.eq("entry_fill"), "setup_id"]
    attempts = attempts.loc[~attempts.setup_id.isin(filled)]
    if attempts.empty:
        st.info("Esta ejecución no contiene setups descartados.")
        return
    session = st.selectbox("Fecha NY", sorted(attempts.session.unique(), reverse=True))
    candidates = attempts.loc[attempts.session.eq(session)]
    candidate = candidates.loc[st.selectbox(
        "Ruptura observada", candidates.index,
        format_func=lambda index: (
            f"{candidates.at[index, 'timestamp_utc'].tz_convert(NY):%H:%M} · "
            f"{'LONG' if candidates.at[index, 'direction'] == 1 else 'SHORT'}"
        ),
    )]
    episode = events.loc[events.setup_id.eq(candidate.setup_id)]
    ambiguous = events.loc[events.event.eq("ambiguous_rejection") &
                           events.timestamp_utc.eq(candidate.timestamp_utc)]
    st.dataframe(pd.concat([episode, ambiguous]).dropna(axis=1, how="all"), hide_index=True, width="stretch")
    start = candidate.timestamp_utc - pd.Timedelta(minutes=1)
    end = min(episode.timestamp_utc.max(), start + pd.Timedelta(minutes=4))
    confirmed = episode.loc[episode.event.eq("confirmed"), "timestamp_utc"]
    directory = st.text_input("Ruta alternativa del snapshot Parquet").strip() or None
    bars, missing = candle_window(run, candidate.to_dict() | {"entry_utc": start, "exit_utc": end}, directory=directory)
    if missing:
        st.warning(f"Faltan {missing} minutos en la ventana mostrada.")
    figure = minute_candle_figure(bars)
    var_overlay(figure, bars, json.loads(candidate.frozen_profile_json), start,
                confirmed.iloc[0] - pd.Timedelta(minutes=1) if len(confirmed) else None)
    show_candle_chart(figure)


def fvab_002_overlay(figure, signal, trade, bars):
    for field, source, color, dash in (
        ("previous_profile_json", "Anterior", BLUE, "dot"),
        ("current_profile_json", "Actual congelado", GREEN, "dash"),
    ):
        if pd.notna(trade.get(field)):
            snapshot = json.loads(trade[field])
            for level in ("vah", "poc", "val"):
                figure.add_hline(y=snapshot[level], annotation_text=f"{level.upper()} · {source}",
                                 line_dash=dash, line_color=color, opacity=0.65, row=1, col=1)
    stages = (
        ("breakout_utc", "Ruptura", signal["reference_level"], BLUE),
        ("failure_utc", "Fallo", signal["failure_close"], "#b56a10"),
        ("signal_utc", "Confirmación", None, "#7752ae"),
    )
    for field, label, value, color in stages:
        stamp = pd.to_datetime(signal[field], utc=True)
        left, right = ny_axis([stamp - pd.Timedelta(minutes=5), stamp])
        figure.add_shape(type="rect", xref="x", yref="paper", x0=left, x1=right,
                         y0=0.975, y1=1, fillcolor=color, opacity=0.7, line_width=0)
        if value is not None:
            figure.add_scatter(x=ny_axis([stamp]), y=[value], name=f"{label} · cierre del bloque",
                               mode="markers", marker=dict(symbol="diamond-open", color=color, size=11))
    failure_close = pd.to_datetime(signal["failure_utc"], utc=True).tz_convert(NY)
    failure_start = failure_close - pd.Timedelta(minutes=5)
    st.caption(f"Bloques de 5 min · azul: ruptura · ámbar: fallo "
               f"({failure_start:%H:%M}–{failure_close:%H:%M} NY) · violeta: confirmación. "
               "Las velas se dibujan por minuto, en su hora de apertura.")
    with st.expander("Velas de un minuto del bloque de fallo"):
        utc_start, utc_end = failure_start.tz_convert("UTC"), failure_close.tz_convert("UTC")
        failure = bars.loc[bars["bar_start_utc"].between(utc_start, utc_end, inclusive="left"),
                           ["bar_start_ny", "open", "high", "low", "close"]].copy()
        failure["bar_start_ny"] = failure["bar_start_ny"].dt.strftime("%H:%M")
        st.dataframe(failure.rename(columns={"bar_start_ny": "Apertura NY"}), hide_index=True, width="stretch")
    rejected = []
    for field, name, symbol in (("level_touches_json", "Toque observado", "circle"),
                                ("rejection_levels_json", "Rechazo confirmado", "star")):
        if pd.isna(trade.get(field)):
            continue
        for level in json.loads(trade[field]):
            stamp = level["touch_utc"] if field == "level_touches_json" else trade["rejection_confirmed_utc"]
            sources = ", ".join(f"{item['source']} {item['level']}" for item in level["sources"])
            figure.add_scatter(x=ny_axis([pd.to_datetime(stamp, utc=True)]), y=[level["price"]],
                               name=name, text=[sources], mode="markers",
                               marker=dict(symbol=symbol, size=12, color=RED))
            if field == "rejection_levels_json":
                rejected.append(sources)
    st.caption(f"Nivel del setup · {signal['reference_source']} {signal['reference_level']:,.2f} · "
               f"Salida · {trade['reason']} · {trade['net_usd']:+.2f} USD")
    if rejected:
        st.caption("Rechazos confirmados · " + " / ".join(rejected))


def comparator(runs):
    st.header("Comparador")
    mapping = {run["id"]: run for run in runs if run["status"] == "completed"}
    selection = st.multiselect("Ejecuciones", list(mapping), format_func=lambda key: run_label(mapping[key]))
    if len(selection) < 2:
        st.info("Selecciona al menos dos ejecuciones completadas.")
        return
    chosen = [mapping[key] for key in selection]
    rows = []
    for run in chosen:
        config, metrics = run["config"], run["metrics"]
        dataset = config.get("dataset", {})
        rows.append({
            "Ejecución": run_label(run), "Estrategia": run["strategy"], "Inicio": config.get("start_ny"),
            "Fin exclusivo": config.get("end_ny_exclusive"),
            "Dataset": dataset.get("query", {}).get("dataset"),
            "Huella snapshot": dataset.get("snapshot_report_sha256"),
            "Contrato ID": dataset.get("instrument_id"),
            "Capital inicial": config.get("assumptions", {}).get("initial_equity"),
            "Parámetros": str(config.get("rules", {}) | config.get("assumptions", {})),
            **{METRICS[key]: metrics.get(key) for key in (
                "trades", "net_profit_usd", "win_rate", "profit_factor", "max_drawdown_usd",
                "expectancy_usd", "commissions_usd", "modeled_slippage_usd",
            )},
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    differences = comparison_differences(chosen)
    for name, difference in differences.items():
        st.warning(f"{name} · {difference}")
    if not differences.keys() & {"Periodo", "Instrumento o contrato", "Capital inicial"}:
        equity_charts(chosen)


def audit_view(run):
    st.header("Auditoría FVAB")
    root = Path(os.environ.get("FVAB_AUDIT_DIR", DEFAULT_ROOT)) / run["id"]
    versions = sorted(root.glob("*/operations.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not versions:
        st.info("Esta ejecución todavía no tiene una auditoría publicada.")
        return
    frame = pd.read_csv(
        versions[0], parse_dates=["entry_utc", "exit_utc"], date_format="ISO8601",
    )
    frame = filtered_trades(frame, "audit")
    if frame.empty:
        st.info("La selección no contiene operaciones.")
        return
    st.caption("MFE y MAE usan solo precios atribuibles a la posición. El minuto de salida puede tener extremos no observables antes del cierre.")
    groups = aggregate(frame)
    selected = st.selectbox("Agrupar por", groups.feature.unique(),
                            format_func=lambda value: value.replace("_", " ").capitalize())
    stats = groups.loc[groups.feature.eq(selected)]
    st.dataframe(stats.drop(columns="feature"), hide_index=True, width="stretch")
    colors = [GREEN if value >= 0 else RED for value in stats.mean_usd]
    chart(go.Figure(go.Bar(x=stats.group, y=stats.mean_usd, text=stats.trades,
                          marker_color=colors, hovertemplate="%{x}<br>Media: %{y:.2f} USD<br>n=%{text}<extra></extra>")),
          ylabel="P&L medio · USD")
    figure = go.Figure()
    for label, subset in frame.groupby(frame.net_usd.gt(0)):
        figure.add_scatter(x=subset.mfe_r, y=subset.mae_r, mode="markers",
                           marker=dict(color=GREEN if label else RED), name="Ganancia" if label else "Pérdida o cero",
                           customdata=subset[["session", "net_usd"]].to_numpy(),
                           hovertemplate="%{customdata[0]}<br>MFE %{x:.2f} R<br>MAE %{y:.2f} R<br>Neto %{customdata[1]:.2f} USD<extra></extra>")
    figure.update_xaxes(title="MFE · R")
    chart(figure, ylabel="MAE · R")
    st.subheader("Operaciones auditadas")
    st.dataframe(frame, hide_index=True, width="stretch")


def diagnostics_view(runs):
    st.header("Diagnóstico FVAB-002-F1")
    root = Path(os.environ.get("FVAB_DIAGNOSTICS_DIR", DIAGNOSTICS_ROOT))
    completed = {run["id"]: run for run in runs if run["status"] == "completed"}
    available = {key: run for key, run in completed.items() if (root / key / "coverage.json").is_file()}
    if not available:
        st.info("El catálogo aún no contiene un diagnóstico F1 publicado.")
        return
    choice = st.selectbox(
        "Baseline archivado", list(available),
        format_func=lambda key: (
            f"{run_label(available[key])} · {available[key]['config']['assumptions']['slippage_ticks']} ticks"
        ),
    )
    baseline = available[choice]
    folder = root / baseline["id"]
    coverage = json.loads((folder / "coverage.json").read_bytes())
    sessions = pd.DataFrame(coverage["sessions"])
    eligible = int(sessions.issue.isna().sum())
    funnel_tab, comparison_tab, timing_tab, exits_tab = st.tabs(
        ("Embudo y rechazos", "Comparación A–D", "Confirmación", "Excursiones y salidas"),
    )
    with funnel_tab:
        funnel_data = pd.read_csv(folder / "funnel.csv", keep_default_na=False)
        cols = st.columns(3)
        for col, label, field in zip(cols, ("Año", "Dirección", "Origen"),
                                     ("year", "direction", "reference_source"), strict=True):
            options = sorted(value for value in funnel_data[field].unique() if value)
            selection = col.multiselect(label, options, key=f"f1_funnel_{field}")
            if selection:
                funnel_data = funnel_data.loc[funnel_data[field].isin(selection)]
                if field == "year":
                    sessions = sessions.loc[sessions.date.str[:4].astype(int).isin(selection)]
        stages = funnel_data.groupby("stage")["count"].sum().reindex(
            ["Ruptura", "Fallo", "Confirmación", "Entrada"], fill_value=0,
        )
        st.metric("Sesiones elegibles en los años seleccionados", int(sessions.issue.isna().sum()))
        chart(go.Figure(go.Funnel(y=stages.index, x=stages, textinfo="value+percent previous")))
        reasons = funnel_data.loc[funnel_data.reason.ne("") & funnel_data.reason.ne("filled")]
        table = reasons.groupby(["stage", "reason"]).agg(
            observaciones=("count", "sum"),
            principal=("count", lambda counts: int(counts[reasons.loc[counts.index, "primary"]].sum())),
        ).reset_index()
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Una señal puede aparecer en varios motivos. Si el gate F1 bloquea la señal, el motor omite el control posterior de riesgo efectivo.")
        with st.expander("Desglose por año, dirección y origen"):
            st.dataframe(funnel_data, hide_index=True, width="stretch")
        cancellations = folder / "observations/setup_cancellations.csv"
        if cancellations.is_file():
            with st.expander("Caducidades, ambigüedad y cancelaciones antes de emitir señal"):
                events = pd.read_csv(cancellations)
                for _, field in zip(cols, ("year", "direction", "reference_source"), strict=True):
                    selection = st.session_state.get(f"f1_funnel_{field}")
                    if selection:
                        events = events.loc[events[field].isin(selection)]
                st.dataframe(events, hide_index=True, width="stretch")
        with st.expander("Sesiones excluidas por calendario, datos o contrato"):
            st.dataframe(sessions.issue.dropna().value_counts().rename("Sesiones"), width="stretch")
    with comparison_tab:
        comparison_b = json.loads((folder / "comparison_B.json").read_bytes())
        arms = {"A · F1 archivado": (baseline, {})}
        if comparison_b["variant_id"] in completed:
            arms["B · Sin F1, archivado"] = (completed[comparison_b["variant_id"]], comparison_b)
        labels = {"C": "C · Entrada tras fallo", "D": "D · Objetivo fijo 1,5R"}
        for arm, name in EXPERIMENTS.items():
            matches = [
                run for run in completed.values()
                if run["name"] == name and run["config"].get("control_run_id") == choice
            ]
            if matches:
                run = max(matches, key=lambda item: item["executed_at"] or item["registered_at"])
                arms[labels[arm]] = (run, run["metrics"]["paired_comparison"])
        st.caption("A y B son backtests archivados. C y D son simulaciones contrafactuales registradas por separado.")
        rows, years, directions = [], [], []
        for label, (run, pair) in arms.items():
            metrics = run["metrics"]
            rows.append({
                "Brazo": label, "USD por sesión": metrics["net_profit_usd"] / eligible,
                "Delta vs. A · USD/sesión": pair.get("mean_delta_usd_per_session"),
                "IC 95 %": str(pair.get("uncertainty", {}).get("interval_95_usd") or "—"),
                "Operaciones por sesión": metrics["trades"] / eligible,
                "Expectativa · R": metrics.get("expectancy_r"),
                **{METRICS[key]: metrics.get(key) for key in (
                    "trades", "net_profit_usd", "win_rate", "profit_factor", "max_drawdown_usd",
                    "expectancy_usd", "commissions_usd", "modeled_slippage_usd",
                )},
                "Tasas de mercado": metrics.get("exchange_fees_usd"),
            })
            trades = read_table(run, "trades.csv", ("entry_utc",))
            trades["Año"] = trades.entry_utc.dt.tz_convert(NY).dt.year
            trades["Dirección"] = trades.direction.map({1: "LONG", -1: "SHORT"})
            years.extend(dict(Brazo=label, Año=year, Operaciones=len(group), USD=group.net_usd.sum())
                         for year, group in trades.groupby("Año"))
            directions.extend(dict(Brazo=label, Año=year, Dirección=side, Operaciones=len(group),
                                   USD=group.net_usd.sum())
                              for (year, side), group in trades.groupby(["Año", "Dirección"]))
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.subheader("Resultados por año")
        st.dataframe(pd.DataFrame(years), hide_index=True, width="stretch")
        with st.expander("Desglose anual por dirección"):
            st.dataframe(pd.DataFrame(directions), hide_index=True, width="stretch")
        equity_charts([run | {"name": label} for label, (run, _) in arms.items()])
    with timing_tab:
        timing = pd.read_csv(folder / "timing.csv")
        st.caption("Precios estimados en el OPEN de cada minuto elegible, con el slippage configurado. El gate original decide con el cierre de la señal.")
        if "worse_entry_ticks" in timing:
            chart(go.Figure(go.Histogram(x=timing.worse_entry_ticks, marker_color=BLUE)),
                  ylabel="Fallos con dos precios observables")
        st.dataframe(timing, hide_index=True, width="stretch")
    with exits_tab:
        frame = pd.read_csv(folder / "excursions.csv")
        observed = folder / "observations/minute_touches.csv"
        if observed.is_file():
            touch = pd.read_csv(observed)
            for data in (frame, touch):
                data["entry_utc"] = pd.to_datetime(data["entry_utc"], utc=True, format="mixed")
            frame = frame.merge(touch.drop(columns=["session", "net_usd"]), on=["entry_utc", "direction"],
                                how="left", validate="one_to_one")
        touch_to_exit = "minutes_observed_touch_to_exit" if observed.is_file() else "minutes_touch_to_exit"
        st.caption("Las excursiones usan precios atribuibles a la posición durante el backtest A. La devolución se mide en bruto desde el MFE observable hasta el cierre.")
        if not frame.empty:
            chart(go.Figure([
                go.Histogram(x=frame.mfe_r, name="MFE", marker_color=GREEN, opacity=.65),
                go.Histogram(x=frame.mae_r, name="MAE", marker_color=RED, opacity=.65),
            ]).update_layout(barmode="overlay").update_xaxes(title="R"), ylabel="Operaciones")
            chart(go.Figure(go.Box(x=frame.reason, y=frame.giveback_gross_usd, marker_color=BLUE)),
                  ylabel="Beneficio devuelto · USD")
            reasons = frame.groupby("reason").agg(
                operaciones=("net_usd", "size"), usd_neto=("net_usd", "sum"),
                devolucion_media_usd=("giveback_gross_usd", "mean"),
                mediana_minutos_toque_salida=(touch_to_exit, "median"),
            )
            st.dataframe(reasons, width="stretch")
        if "structural_room_r" in frame:
            st.subheader("Espacio estructural al autorizar y P&L posterior")
            figure = go.Figure(go.Scatter(x=frame.structural_room_r, y=frame.net_usd, mode="markers"))
            chart(figure.update_xaxes(title="Espacio estructural · R"), ylabel="P&L neto · USD")
            st.caption("El primer toque en las barras de un minuto se fecha cuando es observable. Dentro de una barra, la secuencia exacta es desconocida.")
        st.dataframe(frame, hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Laboratorio cuantitativo", layout="wide")
    st.title("Laboratorio cuantitativo")
    catalog = Catalog()
    page = st.sidebar.radio("Vista", (
        "Explorador", "Resumen", "Estadística", "Velas", "Comparador", "Auditoría FVAB", "Diagnóstico F1", "Etiquetas",
    ))
    if page == "Explorador":
        st.header("Experimentos")
    if page != "Etiquetas":
        filter_area = st if page == "Explorador" else st.sidebar
        positive_only = filter_area.checkbox("Solo P&L neto positivo", value=True, key="positive_runs_only")
    include_archived = st.sidebar.checkbox("Mostrar archivados", key="include_archived")
    try:
        if page == "Etiquetas":
            local_extrema_view(catalog, include_archived)
            return
        matching_runs = catalog.runs(include_archived=include_archived)
        empty_message = "Aún no hay ejecuciones registradas."
        if page == "Explorador" and matching_runs:
            matching_runs = filter_explorer_runs(matching_runs)
            empty_message = "No hay ejecuciones para los filtros seleccionados."
        runs = [run for run in matching_runs if positive_net_run(run)] if positive_only else matching_runs
        if matching_runs and positive_only:
            empty_message = "No hay ejecuciones con P&L neto positivo."
        if page == "Explorador":
            experiments = catalog.experiments(include_archived=include_archived)
            if any(e["name"] == mes_local_extrema.STRATEGY and not e["run_count"] for e in experiments):
                st.info(f"{mes_local_extrema.STRATEGY} · Revisión de máximos y mínimos en la vista Etiquetas.")
            if run := explorer(catalog, experiments, matching_runs, runs, empty_message):
                summary(run)
        elif page == "Comparador":
            comparator(runs)
        elif page == "Diagnóstico F1":
            diagnostics_view(runs)
        else:
            if not runs:
                st.info(empty_message)
                return
            mapping = {run["id"]: run for run in runs}
            run = select_run(mapping, "Ejecución")
            {"Resumen": summary, "Estadística": statistics, "Velas": candle_view, "Auditoría FVAB": audit_view}[page](run)
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.warning(str(error))


if __name__ == "__main__":
    main()
