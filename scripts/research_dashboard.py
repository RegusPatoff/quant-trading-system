"""Local Streamlit entry point for the experiment catalog."""

import sqlite3
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from quant_trading.research.catalog import Catalog, DECISIONS
from quant_trading.research.dashboard_data import (
    NY, candle_window, comparison_differences, integrity_messages, read_macd_indicator, read_run_events,
    read_table, trade_statistics,
)
from quant_trading.research.fvab_audit import DEFAULT_ROOT, aggregate
from quant_trading.research.fvab_diagnostics import EXPERIMENTS, ROOT as DIAGNOSTICS_ROOT
from quant_trading.research.mes_macd_mtf import BASE as MACD_BASE, STRATEGY as MACD
from quant_trading.research.mes_var import STRATEGY as VAR
from quant_trading.research.mes_var_experiments import VARIANTS as VAR_ABLATIONS
from quant_trading.research.mes_var_level_stop import STRATEGY as VAR_LEVEL_STOP

METRICS = {
    "net_profit_usd": "P&L neto", "gross_profit_usd": "P&L bruto", "trades": "Operaciones",
    "win_rate": "Acierto", "profit_factor": "Profit factor", "expectancy_usd": "Expectativa",
    "average_win_usd": "Ganancia media", "average_loss_usd": "Pérdida media",
    "max_drawdown_usd": "Drawdown máx.", "commissions_usd": "Comisiones",
    "modeled_slippage_usd": "Slippage modelado", "ending_equity_usd": "Capital final",
}
BLUE, GREEN, RED = "#3564da", "#07816f", "#c64857"
VAR_EXPERIMENTS = {VAR, VAR_LEVEL_STOP, *(spec.name for spec in VAR_ABLATIONS.values())}


def chart(figure, height=340, ylabel=None):
    figure.update_layout(
        height=height, template="plotly_white", margin=dict(l=14, r=16, t=24, b=14),
        colorway=[BLUE, GREEN, RED, "#8f63c8"], yaxis_title=ylabel,
        legend=dict(orientation="h"), hoverlabel=dict(namelength=-1),
    )
    st.plotly_chart(figure, width="stretch")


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


def run_label(run):
    config = run["config"]
    start, end = config.get("start_ny"), config.get("end_ny_exclusive")
    period = f"{start[:10]} → {end[:10]}" if start and end else "Periodo desconocido"
    return f"{run['name']} · {period} · {run['id'][:10]}"


def explorer(catalog, experiments):
    st.header("Experimentos")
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
    table = pd.DataFrame([{
        "Nombre": e["name"], "Estrategia": e["strategy"], "Mercado": e["market"],
        "Hipótesis": e["hypothesis"], "Estado": e["state"], "Runs": e["run_count"],
        "Última ejecución UTC": e["latest_execution"], "Etiquetas": ", ".join(e["tags"]),
    } for e in filtered])
    active_name = experiment["name"]
    styled = table.style.apply(
        lambda row: ["background-color: #dbeafe; color: #17365d; font-weight: 600"
                     if row["Nombre"] == active_name else ""] * len(row), axis=1,
    )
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
    runs = catalog.runs(experiment["id"])
    if not runs:
        st.info("Este experimento aún no tiene ejecuciones.")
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
        label, options, index=options.index(previous) if previous in mapping else 0,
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
    if config.get("experiment") == "MES-FVAB-002-F1" and run["status"] == "completed":
        structural_signals(run)
    if config.get("experiment") in VAR_EXPERIMENTS and run["status"] == "completed":
        var_summary(run)
    if config.get("experiment") in {MACD, MACD_BASE} and run["status"] == "completed":
        macd_summary(run)


def macd_summary(run):
    metrics = run["metrics"]
    st.subheader("Señales y gestión MACD")
    for col, label, value in zip(
        st.columns(4), ("Sesiones elegibles", "Cruces detectados", "Señales rechazadas", "USD por sesión elegible"),
        (metrics["eligible_sessions"], metrics["signal_counts"]["detected"], metrics["signal_counts"]["rejected"],
         render_value("net_usd", metrics["net_usd_per_eligible_session"])), strict=True,
    ):
        col.metric(label, value)
    if comparison := metrics.get("paired_comparison"):
        interval = comparison["uncertainty"]["interval_95_usd"]
        label = f"Delta frente a BASE {comparison['control_id'][:8]} · {comparison['mean_delta_usd_per_session']:+.2f} USD por sesión"
        if interval is not None:
            label += f" · IC 95 % [{interval[0]:+.2f}, {interval[1]:+.2f}]"
        st.caption(label)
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


def minute_candle_figure(bars, *, macd_panel=False):
    """Draw OHLC with SVG lines so each minute has an explicit body and wick."""
    heights = [.59, .16, .25] if macd_panel else [.76, .24]
    figure = make_subplots(rows=len(heights), cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=.045)
    times = ny_axis(bars["bar_start_utc"])
    candles = bars[["open", "high", "low", "close"]].itertuples(index=False, name=None)
    by_direction = {True: ([], [], [], []), False: ([], [], [], [])}
    hover_x, hover_y, hover_text = [], [], []
    half_width = pd.Timedelta(seconds=18)
    for stamp, (opening, high, low, close) in zip(times, candles, strict=True):
        wick_x, wick_y, body_x, body_y = by_direction[close >= opening]
        center = stamp.isoformat()
        wick_x.extend((center, center, None))
        wick_y.extend((low, high, None))
        left, right = (stamp - half_width).isoformat(), (stamp + half_width).isoformat()
        body_x.extend((left, right, right, left, left, None))
        body_y.extend((opening, opening, close, close, opening, None))
        hover_x.append(center)
        hover_y.append((opening + close) / 2)
        hover_text.append(f"Apertura {opening:.2f}<br>Máximo {high:.2f}<br>Mínimo {low:.2f}<br>Cierre {close:.2f}")
    for direction, color in ((True, GREEN), (False, RED)):
        wick_x, wick_y, body_x, body_y = by_direction[direction]
        figure.add_scatter(x=wick_x, y=wick_y, mode="lines", line=dict(color=color, width=1),
                           hoverinfo="skip", showlegend=False)
        figure.add_scatter(x=body_x, y=body_y, mode="lines", line=dict(color=color, width=1.5),
                           fill="toself", fillcolor=color, opacity=0.72, hoverinfo="skip", showlegend=False)
    figure.add_scatter(x=hover_x, y=hover_y, text=hover_text, mode="markers",
                       marker=dict(size=10, opacity=0), showlegend=False,
                       hovertemplate="%{x|%H:%M} NY<br>%{text}<extra></extra>")
    direction = bars.close.gt(bars.open).astype(int) - bars.close.lt(bars.open).astype(int)
    delta = bars.volume * direction
    figure.add_bar(
        x=times, y=delta.tolist(), customdata=bars.volume.tolist(), width=36_000,
        name="Delta estimado", showlegend=False,
        marker_color=[GREEN if value > 0 else RED if value < 0 else "#64748b" for value in delta],
        hovertemplate="%{x|%H:%M} NY<br>Delta estimado %{y:+,.0f} contratos"
                      "<br>Volumen total %{customdata:,.0f} contratos<extra></extra>",
        row=2, col=1,
    )
    figure.update_yaxes(title_text="Delta estimado", zeroline=True, zerolinecolor="#64748b", row=2, col=1)
    minute = pd.Timedelta(minutes=1)
    figure.update_xaxes(type="date", rangeslider_visible=False,
                        range=[(times[0] - minute).isoformat(), (times[-1] + minute).isoformat()])
    figure.update_xaxes(title_text="Hora de Nueva York", row=len(heights), col=1)
    return figure


def show_candle_chart(figure, height=650):
    st.caption("Delta estimado por vela. El volumen total se asigna en positivo si el cierre supera la apertura, "
               "en negativo si cierra por debajo y en cero si son iguales.")
    chart(figure, height, "Puntos de índice")


def candle_view(run):
    st.header("Visor de operaciones")
    strategy = run["config"].get("experiment")
    is_var = strategy in VAR_EXPERIMENTS
    is_macd = strategy in {MACD, MACD_BASE}
    if is_var and st.radio("Ver", ("Operaciones", "Setups descartados"), horizontal=True) == "Setups descartados":
        var_discarded(run)
        return
    trades = filtered_trades(read_trades(run), "candles")
    if trades.empty:
        st.info("La selección no contiene operaciones.")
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
    directory = st.text_input("Ruta alternativa del snapshot Parquet").strip() or None
    bars, missing = candle_window(run, trade, signal, directory)
    if missing:
        st.warning(f"Faltan {missing} minutos en la ventana mostrada.")
    figure = minute_candle_figure(bars, macd_panel=is_macd)
    if is_macd:
        macd_overlay(figure, run, bars, trade)
    if signal is not None:
        figure.add_scatter(x=ny_axis([signal["signal_utc"]]), y=[signal["signal_close"]],
                           name="Señal confirmada", mode="markers", marker=dict(size=13, symbol="diamond", color=BLUE))
        for field, text in (("range_low", "Mínimo OR"), ("range_high", "Máximo OR"),
                            ("val", "VAL anterior"), ("vah", "VAH anterior"), ("poc", "POC anterior")):
            if field in signal and pd.notna(signal[field]):
                figure.add_hline(y=signal[field], annotation_text=text, line_dash="dot", line_color=BLUE, row=1, col=1)
        rules = run["config"].get("rules", {})
        if rules.get("range_start") and rules.get("range_end"):
            entry_date = trade["entry_utc"].tz_convert(NY).date()
            figure.add_vrect(x0=f"{entry_date} {rules['range_start']}", x1=f"{entry_date} {rules['range_end']}",
                             fillcolor=BLUE, opacity=0.08, line_width=0, row=1, col=1)
        if is_var:
            rejection = pd.to_datetime(signal["rejection_bar_utc"], utc=True)
            confirmation = pd.to_datetime(signal["confirmation_bar_utc"], utc=True)
            var_overlay(figure, bars, json.loads(signal["frozen_profile_json"]), rejection, confirmation, trade)
        elif pd.notna(signal.get("reference_source")):
            fvab_002_overlay(figure, signal, trade, bars)
    else:
        st.warning("No se encontró una señal inequívoca para esta operación.")
    for field, text, color in (("entry", "Fill de entrada", GREEN), ("exit", "Fill de salida", RED)):
        if is_macd and field == "entry":
            text = "Entrada LONG" if trade.direction == 1 else "Entrada SHORT"
        hover = {}
        if is_macd and field == "exit":
            hover = dict(text=[f"{trade['reason']} · {trade['net_usd']:+.2f} USD netos"],
                         hovertemplate="%{x|%H:%M} NY<br>Fill %{y:.2f}<br>%{text}<extra></extra>")
        figure.add_scatter(x=ny_axis([trade[field + "_utc"]]), y=[trade[field]], name=text,
                           mode="markers", marker=dict(size=10, symbol=(
                               "triangle-down" if is_macd and trade.direction == -1 else "triangle-up"
                           ) if field == "entry" else "x", color=color), **hover)
    if pd.notna(trade.get("invalidation_available_utc")):
        stamp = pd.to_datetime(trade["invalidation_available_utc"], utc=True)
        figure.add_scatter(x=ny_axis([stamp]), y=[trade["invalidation_close"]],
                           name="Invalidación confirmada", mode="markers",
                           marker=dict(size=13, symbol="diamond-open", color=RED))
    for field, text, color in (("stop", "Stop", RED), ("target", "Objetivo", GREEN)):
        if not (is_var or is_macd) and pd.notna(trade[field]):
            figure.add_hline(y=trade[field], annotation_text=text, line_dash="dash", line_color=color, row=1, col=1)
    st.caption("La señal se confirma al cierre. Su timestamp puede coincidir con la apertura modelada del minuto siguiente.")
    if is_var or is_macd:
        st.caption(f"Salida · {trade['reason']} · P&L neto {trade['net_usd']:+.2f} USD")
    show_candle_chart(figure, 850 if is_macd else 650)


def macd_overlay(figure, run, bars, trade):
    timeframe = run["config"]["rules"]["indicator_minutes"]
    data = read_macd_indicator(run)
    visible = (data.bar_open_utc.ge(bars.bar_start_utc.min())
               & data.available_utc.le(bars.bar_start_utc.max() + pd.Timedelta(minutes=1)))
    data = data.loc[visible & data.publisher_id.eq(trade.publisher_id) & data.instrument_id.eq(trade.instrument_id)]
    x = ny_axis(data.bar_open_utc)
    closes = data.available_utc.dt.tz_convert(NY).dt.strftime("%H:%M")
    candle_time = "Vela %{x|%H:%M}–%{customdata} NY<br>"
    colors = {"AQUA": "#0cb9b0", "BLUE": "#3564da", "RED": "#dc4855", "MAROON": "#702744", "YELLOW": "#e7a829"}
    figure.add_bar(x=x, y=data.histogram, marker_color=data.histogram_state.map(colors).fillna("#cbd5e1").tolist(),
                   width=timeframe * 39_000, name="Histograma MACD", text=data.histogram_state,
                   customdata=closes.tolist(),
                   hovertemplate=candle_time + "%{text} · Histograma %{y:.4f}<extra></extra>", row=3, col=1)
    for column, title, color in (("macd", "MACD", BLUE), ("signal", "Signal SMA 9", "#a57619")):
        figure.add_scatter(x=x, y=data[column], name=title, mode="lines", line=dict(color=color),
                           customdata=closes.tolist(),
                           hovertemplate=candle_time + f"{title} " + "%{y:.4f}<extra></extra>",
                           row=3, col=1)
    for side, title, color in ((1, "Cruce alcista", GREEN), (-1, "Cruce bajista", RED)):
        crosses = data.loc[data.cross.eq(side)]
        figure.add_scatter(x=ny_axis(crosses.bar_open_utc), y=crosses.signal.tolist(), name=title, mode="markers",
                           marker=dict(color=color, size=9, symbol="circle"),
                           customdata=closes.loc[crosses.index].tolist(),
                           hovertemplate=candle_time + f"{title} confirmado al cierre" + "<extra></extra>",
                           row=3, col=1)
    figure.add_hline(y=0, line_dash="dot", line_color="#64748b", row=3, col=1)
    figure.update_yaxes(title_text=f"MACD · {timeframe} min", row=3, col=1)
    start, available_at = ny_axis([pd.Timestamp(trade.indicator_open_utc), trade.signal_utc])
    figure.add_vrect(x0=start, x1=available_at, fillcolor=BLUE, opacity=.10, line_width=0, row=1, col=1)
    for key, label, color in (("stop", "Stop ATR", RED), ("target", "Objetivo 2R", GREEN)):
        figure.add_scatter(x=ny_axis([trade.entry_utc, trade.exit_utc]), y=[trade[key]] * 2, name=label,
                           mode="lines", line=dict(color=color, dash="dash"))
    setup = data.loc[data.available_utc.eq(trade.signal_utc)]
    st.caption("El MACD se dibuja en la apertura de cada vela. Su valor y el cruce se confirman al cierre.")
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
    experiments = catalog.experiments()
    page = st.sidebar.radio("Vista", (
        "Explorador", "Resumen", "Estadística", "Velas", "Comparador", "Auditoría FVAB", "Diagnóstico F1",
    ))
    try:
        if page == "Explorador":
            if run := explorer(catalog, experiments):
                summary(run)
        elif page == "Comparador":
            comparator(catalog.runs())
        elif page == "Diagnóstico F1":
            diagnostics_view(catalog.runs())
        else:
            runs = catalog.runs()
            if not runs:
                st.info("Registra una ejecución para consultar los resultados.")
                return
            mapping = {run["id"]: run for run in runs}
            run = select_run(mapping, "Ejecución")
            {"Resumen": summary, "Estadística": statistics, "Velas": candle_view, "Auditoría FVAB": audit_view}[page](run)
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.warning(str(error))


if __name__ == "__main__":
    main()
