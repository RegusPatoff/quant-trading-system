"""Run and register exploratory MES MACD/SMA backtests."""

import argparse
from collections import Counter
from datetime import UTC, date, datetime, timedelta
import hashlib
from importlib.metadata import version
import json
from math import isfinite
import os
from pathlib import Path
import platform

import pandas as pd

from quant_trading.data import databento_mes
from quant_trading.research import fvab_diagnostics, macd_value_audit, mes_fvab, mes_macd_mtf as macd, mes_orb, run_mes_fvab, run_mes_orb
from quant_trading.research import macd_pre_cross_tuning
from quant_trading.research.catalog import Catalog, file_hash
from quant_trading.research.dashboard_data import read_table
from quant_trading.research.registry import _git_context
from quant_trading.research import volume_profile


PERIODS = {
    "integration": ("2024-10-07", "2024-10-12"),
    "development": ("2019-05-06", "2024-01-01"),
    "diagnostic": ("2024-01-01", "2026-01-01"),
}
EXTRA = ("indicator.csv", "quality_report.json", "run_manifest.json")
WARMUP_DAYS = 14
BREAKOUT_EXECUTIONS = {"1m": (1, 1), "5m": (5, 5), "5m1m": (5, 1)}
BREAKOUT_RULES = {"long": "close > VAH", "short": "close < VAL"}
SESSION_ENTRY_LIMIT = "max_entries_per_session"
FULL_SESSION_RULES = {"entry_end_inclusive_ny": "15:30", "session_close_ny": "15:55"}
ENTRY_STOP_RULES = {"activation": "closed_bar_at_or_above_1r_favorable",
                    "effective_from": "next_bar_open", "level": "entry_fill"}


def register(catalog, *, base_only=False, zero_line=False, momentum_exit=False, value_area=False, value_breakout=False,
             breakout_momentum=False, breakout_entry_stop=False, entry_stop_on_touch=False, breakout_multi_entry=False,
             full_regular_session=False, reversal_variant=None):
    names = {row["name"]: row["id"] for row in catalog.experiments()}
    names.setdefault(macd.BASE, None)
    if not names[macd.BASE]:
        names[macd.BASE] = catalog.create(
            macd.BASE, "MACD MTF con ATR", "Futuros CME",
            "Cruces MACD/SMA y stop de ATR como control emparejado.",
            instrument="MES", state="EXPLORATORY", tags=("MACD", "MTF", "control"),
        )
    if entry_stop_on_touch:
        name = macd.VALUE_BREAKOUT_TOUCH_STOP
        if name not in names:
            names[name] = catalog.create(
                name, "MACD VALUE BREAKOUT con stop a entrada por toque de +1R", "Futuros CME",
                "Detectar el toque de +1R al cierre de la vela podría reducir pérdidas frente a exigir un cierre a +1R.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "breakout", "breakeven-stop"),
                related_id=names[macd.VALUE_BREAKOUT_ENTRY_STOP],
            )
        return {name: names[name]}
    if breakout_entry_stop:
        if macd.VALUE_BREAKOUT_ENTRY_STOP not in names:
            names[macd.VALUE_BREAKOUT_ENTRY_STOP] = catalog.create(
                macd.VALUE_BREAKOUT_ENTRY_STOP, "MACD VALUE BREAKOUT con stop al precio de entrada", "Futuros CME",
                "Tras cerrar a +1R, proteger la posición con un stop al precio de entrada podría mejorar VALUE BREAKOUT.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "breakout", "breakeven-stop"),
                related_id=names[macd.VALUE_BREAKOUT],
            )
        return {macd.VALUE_BREAKOUT_ENTRY_STOP: names[macd.VALUE_BREAKOUT_ENTRY_STOP]}
    if breakout_momentum:
        if macd.VALUE_BREAKOUT_MOMENTUM not in names:
            names[macd.VALUE_BREAKOUT_MOMENTUM] = catalog.create(
                macd.VALUE_BREAKOUT_MOMENTUM, "MACD VALUE BREAKOUT con salida de momentum de una vela", "Futuros CME",
                "Una pérdida de momentum desde el fill podría mejorar VALUE BREAKOUT en velas de cinco minutos.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "breakout", "momentum-exit"),
                related_id=names[macd.VALUE_BREAKOUT],
            )
        return {macd.VALUE_BREAKOUT_MOMENTUM: names[macd.VALUE_BREAKOUT_MOMENTUM]}
    if reversal_variant:
        name = reversal_variant
        if name not in names:
            hypothesis = "Evaluar entradas de reversión en los extremos del área de valor con las salidas de FULL-SESSION."
            reference = macd.VALUE_BREAKOUT_FULL_SESSION
            if name == macd.VALUE_PRE_CROSS_REVERSAL:
                hypothesis = "Evaluar entradas antes del cruce MACD tras perforar el área de valor."
            if name == macd.VALUE_PRE_CROSS_TUNED:
                hypothesis = "Calibrar entradas y salidas solo en 2024-01-02 y comparar el ajuste fijo con PRE-CROSS."
                reference = macd.VALUE_PRE_CROSS_REVERSAL
            names[name] = catalog.create(
                name, "MACD con rechazo de VAH/VAL y confirmación de una vela", "Futuros CME",
                hypothesis,
                instrument="MES", state="EXPLORATORY", tags=("MACD", "volume-profile", "reversal"),
                related_id=names[reference],
            )
        return {name: names[name]}
    if full_regular_session:
        name = macd.VALUE_BREAKOUT_FULL_SESSION
        if name not in names:
            names[name] = catalog.create(
                name, "MACD VALUE BREAKOUT MULTI-ENTRY con horario regular ampliado", "Futuros CME",
                "Evaluar el efecto de ampliar la ventana de entradas hasta las 15:30 NY y liquidar a las 15:55 NY.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "breakout"),
                related_id=names[macd.VALUE_BREAKOUT_MULTI_ENTRY],
            )
        return {name: names[name]}
    if breakout_multi_entry:
        name = macd.VALUE_BREAKOUT_MULTI_ENTRY
        if name not in names:
            names[name] = catalog.create(
                name, "MACD VALUE BREAKOUT sin límite de entradas por sesión", "Futuros CME",
                "Permitir nuevas entradas válidas después de cerrar una posición podría mejorar VALUE BREAKOUT.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "breakout"),
                related_id=names[macd.VALUE_BREAKOUT],
            )
        return {name: names[name]}
    if value_breakout:
        if macd.VALUE_BREAKOUT not in names:
            names[macd.VALUE_BREAKOUT] = catalog.create(
                macd.VALUE_BREAKOUT, "MACD VALUE con cierre fuera del área de valor", "Futuros CME",
                "Exigir que la vela del cruce cierre fuera del VAH o VAL actual podría mejorar VALUE.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "volume-profile", "breakout"), related_id=names[macd.VALUE],
            )
        return {macd.VALUE_BREAKOUT: names[macd.VALUE_BREAKOUT]}
    if value_area:
        if macd.VALUE not in names:
            names[macd.VALUE] = catalog.create(
                macd.VALUE, "MACD con filtro de área de valor actual", "Futuros CME",
                "Un cruce MACD que toca el límite del área de valor en su propia dirección podría mejorar BASE.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "volume-profile"), related_id=names[macd.BASE],
            )
        return {macd.VALUE: names[macd.VALUE]}
    if momentum_exit:
        if macd.MOMENTUM not in names:
            names[macd.MOMENTUM] = catalog.create(
                macd.MOMENTUM, "MACD con ATR y salida por pérdida de momentum", "Futuros CME",
                "Cerrar tras +1R y dos contracciones del histograma podría reducir el beneficio devuelto.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "momentum-exit"), related_id=names[macd.BASE],
            )
        return {macd.MOMENTUM: names[macd.MOMENTUM]}
    if zero_line:
        if macd.ZERO not in names:
            names[macd.ZERO] = catalog.create(
                macd.ZERO, "MACD con ATR y filtro de línea cero", "Futuros CME",
                "Exigir el signo del MACD en la dirección del cruce podría mejorar la expectativa neta de BASE.",
                instrument="MES", state="EXPLORATORY", tags=("MACD", "zero-line"), related_id=names[macd.BASE],
            )
        return {macd.ZERO: names[macd.ZERO]}
    if base_only:
        return {macd.BASE: names[macd.BASE]}
    if macd.STRATEGY not in names:
        names[macd.STRATEGY] = catalog.create(
            macd.STRATEGY, "MACD MTF con ATR", "Futuros CME",
            "Los estados AQUA y RED podrían seleccionar cruces MACD/SMA con mejor expectativa neta.",
            instrument="MES", state="EXPLORATORY", tags=("MACD", "MTF"), related_id=names[macd.BASE],
        )
    return {name: names[name] for name in (macd.BASE, macd.STRATEGY)}


def paired_controls(catalog, config, rules, assumptions_by_tick, *, name=macd.BASE):
    fields = ("period", "start_ny", "end_ny_exclusive", "dataset", "strategy_version", "engine_version", "dependencies")
    expected_rules = rules | {"histogram_filter": False}
    candidates = [row for row in catalog.runs() if row["name"] == name and row["status"] == "completed"
                  and row["config"]["rules"] == expected_rules
                  and all(row["config"][field] == config[field] for field in fields)]
    controls = {}
    for tick, assumptions in assumptions_by_tick.items():
        matches = [row for row in candidates if row["config"]["assumptions"] == assumptions]
        if len(matches) != 1:
            label = "BASE" if name == macd.BASE else name
            raise ValueError(f"Se requiere un único {label} archivado para {config['period']}, "
                             f"{rules['execution_minutes']} min y {tick} ticks. Coincidencias: {len(matches)}")
        controls[tick] = matches[0]
    return controls


def summarize(trades, equity, signals, start, end, eligible):
    result = run_mes_fvab.metrics_for(trades, equity, signals, start, end)
    result.update(
        eligible_sessions=eligible, net_usd_per_eligible_session=result["net_profit_usd"] / eligible if eligible else None,
        signal_counts={"detected": len(signals), "rejected": int(signals.status.ne("filled").sum())},
        **{f"mean_{key}": float(trades[key].mean()) if len(trades) else None
           for key in ("mfe_points", "mae_points", "mfe_r", "mae_r")},
        net_r_quantiles={name: float(trades.net_r.quantile(q)) for name, q in
                         (("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("max", 1))} if len(trades) else {},
    )
    result["exit_reasons"][macd.CROSS_EXIT] = int(trades.reason.eq(macd.CROSS_EXIT).sum())
    return result


def compare_momentum_trades(control, trades):
    timestamps = ("entry_utc", "exit_utc")
    keys = ["entry_utc", "direction", "entry", "stop", "target", "initial_risk_points", "contracts"]
    outcomes = ["exit_utc", "exit", "reason", "mfe_points", "gross_usd", "net_usd"]
    base = read_table(control, "trades.csv", timestamps)
    variant = trades.assign(**{field: pd.to_datetime(trades[field], utc=True) for field in timestamps})
    fields = [*keys, *outcomes]
    paired = base[fields].merge(variant[[*fields, *macd.MOMENTUM_TRADE_FIELDS]], on=keys,
                                suffixes=("_base", "_variant"), validate="one_to_one")
    if len(paired) != len(base) or len(paired) != len(variant):
        raise ValueError("MOMENTUM y BASE deben tener las mismas entradas, stops y objetivos")
    early = paired["reason_variant"].eq(macd.MOMENTUM_EXIT)
    if not paired.loc[early, "exit_utc_variant"].lt(paired.loc[early, "exit_utc_base"]).all():
        raise ValueError("Una salida de momentum debe preceder a la salida original")
    pd.testing.assert_frame_equal(paired.loc[~early, [f"{name}_base" for name in outcomes]].set_axis(outcomes, axis=1),
                                  paired.loc[~early, [f"{name}_variant" for name in outcomes]].set_axis(outcomes, axis=1),
                                  check_dtype=False)
    paired["closed_early"] = early
    paired["stop_avoided"] = early & paired.reason_base.eq("stop")
    paired["target_2r_missed"] = early & paired.reason_base.eq("target_touch")
    paired["net_delta_usd"] = paired.net_usd_variant - paired.net_usd_base
    for arm in ("base", "variant"):
        excursion = paired[f"mfe_points_{arm}"] * mes_orb.MULTIPLIER * paired.contracts
        paired[f"giveback_usd_{arm}"] = excursion - paired[f"gross_usd_{arm}"]
    summary = {"armed_trades": int(paired.momentum_armed_utc.notna().sum()),
               "closed_early": int(early.sum()), "stops_avoided": int(paired.stop_avoided.sum()),
               "targets_2r_missed": int(paired.target_2r_missed.sum()),
               "giveback_usd": {arm: float(paired[f"giveback_usd_{arm}"].sum()) for arm in ("base", "variant")},
               "early_giveback_usd": {arm: float(paired.loc[early, f"giveback_usd_{arm}"].sum())
                                      for arm in ("base", "variant")}}
    return paired, summary


def compare_entry_stop_trades(control, trades):
    timestamps = macd_value_audit.TIMES
    base = read_table(control, "trades.csv", timestamps)
    trades = trades.assign(**{field: pd.to_datetime(trades[field], utc=True) for field in timestamps})
    entries = ["signal_utc", "entry_utc", "direction", "entry", "stop", "target", "initial_risk_points", "contracts"]
    pd.testing.assert_frame_equal(trades[entries], base[entries], check_dtype=False)
    paired, _ = macd_value_audit.operation_pairs(base, trades)
    fields = macd.ENTRY_STOP_FIELDS
    if macd.ENTRY_STOP_TRIGGER_PRICE in trades:
        fields = [*fields, macd.ENTRY_STOP_TRIGGER_PRICE]
    extra = trades[fields].assign(date=macd_value_audit.session_dates(trades))
    paired = paired.merge(extra, on="date", validate="one_to_one")
    adjusted = paired.reason_variant.eq(macd.ENTRY_PRICE_STOP)
    if not paired.loc[adjusted, "exit_utc_variant"].le(paired.loc[adjusted, "exit_utc_control"]).all():
        raise ValueError("El stop al precio de entrada no puede retrasar la salida original")
    for field in ("exit_utc", "exit", "reason", "net_usd"):
        if not paired.loc[~adjusted, f"{field}_variant"].eq(paired.loc[~adjusted, f"{field}_control"]).all():
            raise ValueError("Una salida ajena al nuevo stop difiere del control")
    paired["initial_stop_avoided"] = adjusted & paired.reason_control.eq("stop")
    paired["target_2r_missed"] = adjusted & paired.reason_control.eq("target_touch")
    return paired, {"activated_trades": int(paired.entry_stop_active_utc.notna().sum()),
                    "entry_stop_exits": int(adjusted.sum()),
                    "initial_stops_avoided": int(paired.initial_stop_avoided.sum()),
                    "targets_2r_missed": int(paired.target_2r_missed.sum()),
                    "delta_by_original_exit_usd": paired.loc[adjusted].groupby("reason_control").delta_pnl_usd.sum().to_dict()}


def summarize_additional_entries(control, trades):
    original = read_table(control, "trades.csv", macd_value_audit.TIMES)
    variant = trades.assign(**{field: pd.to_datetime(trades[field], utc=True) for field in macd_value_audit.TIMES})
    session = macd_value_audit.session_dates(variant)
    additional = session.duplicated()
    fields = [*macd_value_audit.OPERATIONS, "stop", "target", "initial_risk_points", "contracts"]
    pd.testing.assert_frame_equal(original[fields].reset_index(drop=True),
                                  variant.loc[~additional, fields].reset_index(drop=True), check_dtype=False)
    return {"additional_trades": int(additional.sum()), "net_usd": float(variant.loc[additional, "net_usd"].sum()),
            "sessions_with_additional_trades": int(session[additional].nunique()),
            "max_trades_per_session": int(session.value_counts().max()) if len(session) else 0}


def summarize_paired_metrics(control_metrics, metrics, paired_sessions):
    by_hour = {}
    result = {"by_entry_hour_ny": by_hour}
    for arm, values in (("baseline", control_metrics), ("variant", metrics)):
        counts = paired_sessions[f"{arm}_trades"]
        active = int(counts.gt(0).sum())
        result[arm] = {key: values[key] for key in ("net_profit_usd", "profit_factor", "max_drawdown_usd", "trades")}
        result[arm].update(trades_per_eligible_session=float(counts.mean()), traded_sessions=active,
                           trades_per_traded_session=float(counts.sum() / active) if active else 0,
                           max_trades_per_session=int(counts.max()))
        for hour, bucket in values["breakdowns"].get("entry_hour_ny", {}).items():
            by_hour.setdefault(hour, {})[arm] = {key: bucket[key] for key in ("trades", "net_usd")}
    return result


def publish(path, scenario, metrics, signals, trades, equity, indicator, quality, paired, paired_trades=None, *, audit_tables=None):
    paired_tables = {name: table for name, table in (("paired_sessions.csv", paired), ("paired_trades.csv", paired_trades))
                     if table is not None} | (audit_tables or {})
    extra_files = (*EXTRA, *paired_tables)

    def extra(folder):
        indicator.to_csv(folder / "indicator.csv")
        (folder / "quality_report.json").write_text(json.dumps(quality, indent=2, allow_nan=False), encoding="utf-8")
        for name, table in paired_tables.items():
            table.to_csv(folder / name, index=False)
        manifest = {"run_id": path.name, "sha256": {p.name: file_hash(p) for p in sorted(folder.iterdir())}}
        (folder / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    run_mes_orb.publish_run(path, scenario, metrics, signals, trades, equity, extra_files=extra_files, extra=extra)
    manifest = json.loads((path / "run_manifest.json").read_bytes())
    expected = {"config.json", "metrics.json", "signals.csv", "trades.csv", "equity.csv", *extra_files} - {"run_manifest.json"}
    if (manifest["run_id"] != path.name or set(manifest["sha256"]) != expected
            or any(file_hash(path / name) != digest for name, digest in manifest["sha256"].items())):
        raise ValueError(f"El manifiesto difiere para {path.name}")


def value_rules(timeframe):
    return {"fraction": .70, "source": "current_session_before_signal_bar", "profile_minutes": timeframe,
            "profile_method": volume_profile.PROFILE_METHOD, "area_method": volume_profile.AREA_METHOD,
            "requires_complete_history": True}


PRE_CROSS_RULES = {"long": "low < VAL, close > open, histogram < 0 and rising",
                   "short": "high > VAH, close < open, histogram > 0 and falling",
                   "adjacent_bars_same_segment": True}


def run(start, end, dataset, output, catalog, *, period, timeframe=5, base_only=False, zero_line=False, momentum_exit=False,
        value_area=False, execution_audit=False, breakout_execution=None, breakout_momentum=False,
        breakout_entry_stop=False, entry_stop_on_touch=False, breakout_multi_entry=False,
        full_regular_session=False, reversal_max_bars=None, pre_cross_reversal=False,
        ticks=(2, 1, 0), commission=.75, fee=0., tuning_report=None):
    start, end = date.fromisoformat(str(start)), date.fromisoformat(str(end))
    if start >= end or end > date(2026, 1, 1):
        raise ValueError("Intervalo inválido o dentro de 2026 reservado")
    if not 1 <= timeframe <= 390 or not ticks or any(tick not in (0, 1, 2) for tick in ticks):
        raise ValueError("Temporalidad o escenario de slippage inválido")
    value_breakout = breakout_execution is not None
    if breakout_multi_entry and not value_breakout:
        raise ValueError("Indica una temporalidad VALUE BREAKOUT para usar varias entradas")
    if full_regular_session and (not breakout_multi_entry or breakout_execution != "5m"):
        raise ValueError("El horario ampliado requiere MULTI-ENTRY de 5 minutos")
    if reversal_max_bars is not None and (not full_regular_session or not isfinite(reversal_max_bars) or reversal_max_bars <= 0):
        raise ValueError("La reversión requiere la sesión ampliada y una proximidad positiva y finita")
    if pre_cross_reversal and (not full_regular_session or reversal_max_bars is not None):
        raise ValueError("La reversión anticipada requiere la sesión ampliada y se ejecuta sin umbral de proximidad")
    tuning = None
    if tuning_report is not None:
        if not pre_cross_reversal:
            raise ValueError("La calibración requiere PRE-CROSS")
        tuning = macd.PreCrossTuning(**tuning_report["selected"]["parameters"])
    reversal_variant = None
    reversal_filter = None
    if pre_cross_reversal:
        reversal_variant, reversal_filter = macd.VALUE_PRE_CROSS_REVERSAL, macd.PRE_CROSS_REVERSAL_FILTER
    elif reversal_max_bars is not None:
        reversal_variant, reversal_filter = macd.VALUE_REVERSAL, macd.REVERSAL_FILTER
    if tuning is not None:
        reversal_variant = macd.VALUE_PRE_CROSS_TUNED
    if sum((base_only, zero_line, momentum_exit, value_area, execution_audit, value_breakout,
            breakout_momentum, breakout_entry_stop, entry_stop_on_touch)) > 1:
        raise ValueError("Selecciona un único modo de estrategia")
    breakout_entry_stop = breakout_entry_stop or entry_stop_on_touch
    if execution_audit and (timeframe != 5 or 0 not in ticks):
        raise ValueError("La auditoría requiere señales de 5 minutos y el escenario de 0 ticks")
    if (breakout_momentum or breakout_entry_stop) and timeframe != 5:
        raise ValueError("La variante de gestión VALUE BREAKOUT requiere velas de 5 minutos")
    paired_arm = next((name for enabled, name in ((zero_line, macd.ZERO_FILTER), (momentum_exit, macd.MOMENTUM_EXIT),
                                                  (value_area, macd.VALUE_FILTER), (reversal_variant, reversal_filter),
                                                  (full_regular_session, "regular_session_schedule"),
                                                  (breakout_multi_entry, SESSION_ENTRY_LIMIT),
                                                  (value_breakout, macd.BREAKOUT_FILTER),
                                                  (breakout_momentum, macd.SINGLE_BAR_MOMENTUM_EXIT),
                                                  (breakout_entry_stop, macd.ENTRY_PRICE_STOP))
                       if enabled), None)
    single_timeframe = base_only or paired_arm is not None
    breakout_hybrid = breakout_execution == "5m1m"
    if value_breakout:
        if breakout_execution not in BREAKOUT_EXECUTIONS:
            raise ValueError("Configuración de ejecución BREAKOUT desconocida")
        timeframe, execution_minutes = BREAKOUT_EXECUTIONS[breakout_execution]
        single_timeframe = not breakout_hybrid
    else:
        execution_minutes = timeframe if single_timeframe else 1
    if single_timeframe and timeframe not in (1, 5):
        raise ValueError("La ejecución de una sola temporalidad requiere velas de 1 o 5 minutos")
    if not all(isfinite(x) and x >= 0 for x in (commission, fee)):
        raise ValueError("Los costes deben ser finitos y no negativos")
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if dataset == output or dataset in output.parents:
        raise ValueError("Guarda los resultados fuera del snapshot")
    quality_path = dataset / "quality.json"
    quality_source = json.loads(quality_path.read_bytes())
    query = quality_source["inventory"]["query"]
    if (query["dataset"], query["schema"], query["symbols"], quality_source.get("price_adjustment")) != (
        "GLBX.MDP3", "ohlcv-1m", ["MES.n.0"], "none",
    ):
        raise ValueError("Se requieren barras MES.n.0 OHLCV-1m sin ajuste")
    left, right = (pd.Timestamp(day, tz=mes_orb.NY) for day in (start, end))
    available = pd.Timestamp(query["start"], unit="ns", tz="UTC")
    if left < available or right.value > query["end"]:
        raise ValueError("El intervalo excede las fechas del Parquet")
    warmup = max(start - timedelta(days=WARMUP_DAYS), available.tz_convert(mes_orb.NY).date())
    first = max(pd.Timestamp(warmup, tz=mes_orb.NY), available)
    bars = databento_mes.load_mes_bars(first, right, directory=dataset)
    prepared = macd.prepare(bars, warmup, start, end, timeframe,
                            {row["date"] for row in quality_source.get("provider_non_available_dates", [])},
                            execution_minutes=execution_minutes, require_indicator_liquidation=execution_audit or breakout_hybrid)
    eligible = len(prepared.windows)
    if not eligible:
        raise ValueError("Intervalo sin sesiones elegibles de MES")
    commit, dirty = _git_context()
    rules = {
        "indicator_minutes": timeframe, "execution_minutes": execution_minutes, "ema_fast": 12, "ema_slow": 26,
        "signal_sma": 9, "atr_wilder": 14, "atr_stop_multiple": 1.5, "risk_points": [2, 12],
        "reward_risk": 2, "entry_start_ny": "10:00", "entry_end_inclusive_ny": "11:30",
        "session_close_ny": "12:00", SESSION_ENTRY_LIMIT: 1, "tick_points": mes_orb.TICK,
        "usd_per_point": mes_orb.MULTIPLIER, "warmup_calendar_days": WARMUP_DAYS,
        "indicator_session": "XNYS full session at 09:30–16:00 NY, CMES schedule, no extended hours",
        "rollover_policy": "reset on contract change or incomplete indicator data; exclude mixed sessions",
        "fill_policy": "next minute open; stop first in an ambiguous bar; target fills at limit",
    }
    if single_timeframe:
        rules["execution_mode"] = "single_timeframe"
        rules["fill_policy"] = "next execution bar open; stop first in an ambiguous bar; target fills at limit"
    if breakout_hybrid:
        rules["execution_mode"] = "execution_audit"
    if value_breakout or breakout_momentum or breakout_entry_stop:
        rules[macd.VALUE_FILTER] = value_rules(timeframe)
    if breakout_momentum or breakout_entry_stop or breakout_multi_entry:
        rules[macd.BREAKOUT_FILTER] = BREAKOUT_RULES
    config = {
        "strategy_version": macd.VERSION, "engine_version": mes_fvab.VERSION, "mode": "historical_research",
        "period": period, "start_ny": str(left), "end_ny_exclusive": str(right), "git_head": commit,
        "code_sha256": {Path(module).name: file_hash(module) for module in (
            __file__, macd.__file__, databento_mes.__file__, mes_fvab.__file__, mes_orb.__file__,
            run_mes_fvab.__file__, run_mes_orb.__file__, fvab_diagnostics.__file__,
        )},
        "dependencies": {"python": platform.python_version(), **{
            name: version(name) for name in ("pandas", "numpy", "pyarrow", "exchange-calendars", "tzdata")
        }},
        "dataset": {"query": query, "snapshot_report_sha256": file_hash(quality_path),
                    "selected_bars_sha256": hashlib.sha256(pd.util.hash_pandas_object(bars, index=False).to_numpy().tobytes()).hexdigest(),
                    "rows": len(bars), "price_adjustment": "none", "warmup_first_utc": str(first.tz_convert("UTC"))},
    }
    if value_area or execution_audit or value_breakout or breakout_momentum or breakout_entry_stop:
        config["code_sha256"][Path(volume_profile.__file__).name] = file_hash(volume_profile.__file__)
    if execution_audit or value_breakout or breakout_entry_stop:
        config["code_sha256"][Path(macd_value_audit.__file__).name] = file_hash(macd_value_audit.__file__)
    if tuning is not None:
        config["code_sha256"][Path(macd_pre_cross_tuning.__file__).name] = file_hash(macd_pre_cross_tuning.__file__)
        config["design_optimization"] = tuning_report
    quality = {"sessions": prepared.sessions, "eligible_sessions": eligible,
               "excluded_sessions": dict(Counter(s["issue"] for s in prepared.sessions if s["issue"])),
               "input_first_utc": str(bars.bar_start_utc.min()), "input_last_utc": str(bars.bar_start_utc.max())}
    execution_costs = {tick: mes_orb.Assumptions(commission + fee, tick) for tick in ticks}
    assumptions_by_tick = {tick: dict(commission_per_side=commission, exchange_fee_per_side=fee, slippage_ticks=tick,
                                      contracts=cost.contracts, initial_equity=cost.initial_equity)
                           for tick, cost in execution_costs.items()}
    if execution_audit:
        archived_rules = rules | {"execution_mode": "single_timeframe", "execution_minutes": 5,
                                  "fill_policy": "next execution bar open; stop first in an ambiguous bar; target fills at limit"}
        controls = {
            macd.BASE: paired_controls(catalog, config, archived_rules, assumptions_by_tick),
            macd.VALUE: paired_controls(catalog, config, archived_rules | {macd.VALUE_FILTER: value_rules(5)},
                                       assumptions_by_tick, name=macd.VALUE),
        }
        audit_rules = {"execution_mode": "execution_audit", "execution_minutes": 1, "fill_policy": rules["fill_policy"]}
        yield from macd_value_audit.run_audit(prepared, start, end, dataset, output, catalog, config, quality,
                                            audit_rules, controls, execution_costs, assumptions_by_tick,
                                            dirty=dirty, summarize=summarize, publish=publish)
        return
    control_name = (macd.VALUE_AUDIT if breakout_hybrid else macd.VALUE) if value_breakout else macd.BASE
    if breakout_momentum or breakout_entry_stop or breakout_multi_entry:
        control_name = macd.VALUE_BREAKOUT
    control_rules = rules
    if entry_stop_on_touch:
        control_name = macd.VALUE_BREAKOUT_ENTRY_STOP
        control_rules = rules | {macd.ENTRY_PRICE_STOP: ENTRY_STOP_RULES}
    if full_regular_session:
        control_name = macd.VALUE_BREAKOUT_MULTI_ENTRY
        control_rules = rules | {SESSION_ENTRY_LIMIT: None}
    if reversal_variant:
        control_name = macd.VALUE_BREAKOUT_FULL_SESSION
        control_rules = control_rules | FULL_SESSION_RULES
    if tuning is not None:
        control_name = macd.VALUE_PRE_CROSS_REVERSAL
        control_rules = {key: value for key, value in control_rules.items() if key != macd.BREAKOUT_FILTER}
        control_rules[macd.PRE_CROSS_REVERSAL_FILTER] = PRE_CROSS_RULES
    controls = paired_controls(catalog, config, control_rules, assumptions_by_tick, name=control_name) if paired_arm else {}
    experiments = register(catalog, base_only=base_only, zero_line=zero_line, momentum_exit=momentum_exit,
                           value_area=value_area, value_breakout=value_breakout, breakout_momentum=breakout_momentum,
                           breakout_entry_stop=breakout_entry_stop, entry_stop_on_touch=entry_stop_on_touch,
                           breakout_multi_entry=breakout_multi_entry, full_regular_session=full_regular_session,
                           reversal_variant=reversal_variant)
    for tick, assumptions in execution_costs.items():
        scenario_base = config | {"assumptions": assumptions_by_tick[tick]}
        baseline = controls.get(tick)
        for name in experiments:
            colored = name == macd.STRATEGY
            scenario = scenario_base | {"experiment": name, "rules": rules | {"histogram_filter": colored}}
            if zero_line:
                scenario["rules"][macd.ZERO_FILTER] = True
            if momentum_exit:
                scenario["rules"][macd.MOMENTUM_EXIT] = {"activation_r": 1, "histogram_contractions": 2, "latch": True}
            if value_area:
                scenario["rules"][macd.VALUE_FILTER] = value_rules(timeframe)
            if value_breakout:
                scenario["rules"][macd.BREAKOUT_FILTER] = BREAKOUT_RULES
            if breakout_multi_entry:
                scenario["rules"][SESSION_ENTRY_LIMIT] = None
            if full_regular_session:
                scenario["rules"].update(FULL_SESSION_RULES)
            if reversal_variant:
                del scenario["rules"][macd.BREAKOUT_FILTER]
            if pre_cross_reversal:
                scenario["rules"][macd.PRE_CROSS_REVERSAL_FILTER] = PRE_CROSS_RULES
                if tuning is not None:
                    scenario["rules"]["pre_cross_tuning"] = tuning_report["selected"]["parameters"]
                    scenario["rules"]["reward_risk"] = tuning.target_r
            elif reversal_max_bars is not None:
                scenario["rules"][macd.REVERSAL_FILTER] = {
                    "long": "low <= VAL, close > open, histogram < 0 and rising",
                    "short": "high >= VAH, close < open, histogram < 0 and bearish cross on current or previous bar",
                    "long_max_bars_to_zero": reversal_max_bars,
                    "long_distance": "-histogram / (histogram - previous_histogram)",
                    "adjacent_bars_same_segment": True,
                }
            if breakout_momentum:
                scenario["rules"][macd.SINGLE_BAR_MOMENTUM_EXIT] = {
                    "activation": "entry_fill", "confirmation_bars": 1,
                    "long": "histogram < previous", "short": "histogram > previous",
                }
            if breakout_entry_stop:
                scenario["rules"][macd.ENTRY_PRICE_STOP] = ENTRY_STOP_RULES
                if entry_stop_on_touch:
                    scenario["rules"][macd.ENTRY_PRICE_STOP] = ENTRY_STOP_RULES | {
                        "activation": "closed_bar_high_or_low_touched_1r_favorable",
                    }
            if baseline:
                scenario["control_run_id"] = baseline["id"]
            run_id = hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()
            path = output / name / run_id
            fresh = not path.exists()
            if fresh:
                try:
                    signals, trades, equity = macd.replay(prepared, start, assumptions, colored=colored,
                                                         zero_line=zero_line, momentum_exit=momentum_exit,
                                                         value_area=value_area, value_breakout=value_breakout,
                                                         audit_value_profile_minutes=5 if breakout_hybrid else None,
                                                         breakout_momentum=breakout_momentum,
                                                         breakout_entry_stop=breakout_entry_stop,
                                                         entry_stop_on_touch=entry_stop_on_touch,
                                                         breakout_multi_entry=breakout_multi_entry,
                                                         full_regular_session=full_regular_session,
                                                         reversal_max_bars=reversal_max_bars,
                                                         pre_cross_reversal=pre_cross_reversal, pre_cross_tuning=tuning)
                    trades["commission_usd"] = 2 * commission
                    trades["exchange_fee_usd"] = 2 * fee
                    metrics = summarize(trades, equity, signals, start, end, eligible)
                    metrics.update(commission_only_usd=float(trades.commission_usd.sum()),
                                   exchange_fees_usd=float(trades.exchange_fee_usd.sum()))
                    if abs(equity.equity_usd.iloc[-1] - assumptions.initial_equity - metrics["net_profit_usd"]) >= 1e-6:
                        raise ValueError("El P&L neto no reconcilia con el capital final")
                    paired = paired_trades = None
                    if baseline:
                        paired, metrics["paired_comparison"] = fvab_diagnostics.compare(
                            baseline, trades, prepared.sessions, equity, paired_arm or "histogram_filter",
                            allow_multiple_trades=breakout_multi_entry,
                            allow_multiple_control_trades=full_regular_session,
                        )
                    if zero_line:
                        metrics["signal_counts"]["zero_line_rejected"] = int(signals.status.eq(macd.ZERO_FILTER).sum())
                    if value_area:
                        metrics["signal_counts"].update(value_area_rejected=int(signals.status.eq(macd.VALUE_FILTER).sum()),
                                                        value_profile_unavailable=int(signals.status.eq(macd.VALUE_UNAVAILABLE).sum()))
                    if value_breakout:
                        filter_status = reversal_filter or macd.BREAKOUT_FILTER
                        rejected_metric = "value_reversal_rejected" if reversal_variant else "value_breakout_rejected"
                        metrics["signal_counts"].update(
                            {rejected_metric: int(signals.status.eq(filter_status).sum())},
                            value_profile_unavailable=int(signals.status.eq(macd.VALUE_UNAVAILABLE).sum()),
                        )
                        if full_regular_session:
                            comparison_key = "entry_policy_comparison" if reversal_variant else "schedule_comparison"
                            metrics[comparison_key] = summarize_paired_metrics(baseline["metrics"], metrics, paired)
                        elif breakout_multi_entry:
                            metrics["additional_entries"] = summarize_additional_entries(baseline, trades)
                        else:
                            archived_trades = read_table(baseline, "trades.csv", macd_value_audit.TIMES)
                            paired_trades, metrics["breakout_selection_changes"] = macd_value_audit.operation_pairs(archived_trades, trades)
                            metrics["breakout_selection_delta_usd"] = paired_trades.groupby("selection").delta_pnl_usd.sum().to_dict()
                    if momentum_exit or breakout_momentum:
                        paired_trades, metrics["momentum_comparison"] = compare_momentum_trades(baseline, trades)
                        metrics["exit_reasons"][macd.MOMENTUM_EXIT] = metrics["momentum_comparison"]["closed_early"]
                    if breakout_entry_stop:
                        paired_trades, metrics["entry_stop_comparison"] = compare_entry_stop_trades(baseline, trades)
                        metrics["exit_reasons"][macd.ENTRY_PRICE_STOP] = metrics["entry_stop_comparison"]["entry_stop_exits"]
                    if tuning is not None:
                        unaffected = paired.loc[paired.date.ne(tuning_report["design_date_ny"])]
                        metrics["excluding_design_day"] = {
                            "control_net_usd": float(unaffected.baseline.sum()),
                            "variant_net_usd": float(unaffected.variant.sum()),
                        }
                        metrics["exit_reasons"][macd.ENTRY_PRICE_STOP] = int(trades.reason.eq(macd.ENTRY_PRICE_STOP).sum())
                    publish(path, scenario, metrics, signals, trades, equity, prepared.indicator, quality, paired, paired_trades)
                except (OSError, ValueError, KeyError, AssertionError) as error:
                    catalog.record_failure(experiments[name], scenario, str(error), dataset=dataset,
                                           period_class="exploración", git_dirty=dirty)
                    raise
            else:
                verified = {"id": run_id, "artifact_dir": path}
                fvab_diagnostics.verified_sessions(verified)
            catalog.import_run(experiments[name], path, dataset=dataset, period_class="exploración",
                               executed_at=datetime.now(UTC).isoformat() if fresh else None, git_dirty=dirty)
            if not colored and not single_timeframe and not value_breakout:
                baseline = {"id": run_id, "artifact_dir": path,
                            "fingerprints": {name: file_hash(path / name) for name in ("trades.csv",)}}
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=PERIODS, required=True)
    parser.add_argument("--dataset", type=Path, default=os.environ.get("MES_PARQUET_DIR"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/mes_macd_mtf_001"))
    parser.add_argument("--catalog", type=Path)
    timeframe = parser.add_mutually_exclusive_group()
    timeframe.add_argument("--timeframe", type=int, default=5, help="Minutos del indicador en el ensayo MTF")
    timeframe.add_argument("--base-timeframe", type=int, choices=(1, 5),
                           help="Ejecuta solo BASE y usa esta resolución para toda la operativa")
    timeframe.add_argument("--zero-line-timeframe", type=int, choices=(1, 5),
                           help="Ejecuta el filtro de línea cero frente al BASE archivado de esta resolución")
    timeframe.add_argument("--momentum-exit-timeframe", type=int, choices=(1, 5),
                           help="Ejecuta la salida por pérdida de momentum frente al BASE archivado")
    timeframe.add_argument("--value-timeframe", type=int, choices=(1, 5),
                           help="Ejecuta el filtro de área de valor actual frente al BASE archivado")
    timeframe.add_argument("--audit-value-execution", action="store_true",
                           help="Audita BASE y VALUE con indicador de 5m y ejecución de 1m")
    timeframe.add_argument("--value-breakout-execution", choices=BREAKOUT_EXECUTIONS,
                           help="Exige cierre fuera del área y compara con VALUE archivado")
    timeframe.add_argument("--value-breakout-multi-entry", choices=BREAKOUT_EXECUTIONS,
                           help="Permite varias entradas por sesión y compara con VALUE BREAKOUT archivado")
    timeframe.add_argument("--value-breakout-full-session", action="store_true",
                           help="Prueba MULTI-ENTRY de 5m con entradas hasta las 15:30 y cierre a las 15:55 NY")
    timeframe.add_argument("--value-reversal", action="store_true",
                           help="Prueba la reversión MACD de 5m contra VALUE BREAKOUT MULTI-ENTRY FULL-SESSION")
    timeframe.add_argument("--value-pre-cross-reversal", action="store_true",
                           help="Prueba la reversión anticipada de 5m con histograma acercándose a cero en ambos lados")
    timeframe.add_argument("--value-pre-cross-tuned", action="store_true",
                           help="Ajusta PRE-CROSS solo en 2024-01-02 y aplica los parámetros fijos al periodo pedido")
    parser.add_argument("--max-bars-to-zero", type=float,
                        help="Máximo para distancia a cero / incremento reciente del histograma LONG (por defecto: 1)")
    timeframe.add_argument("--value-breakout-momentum-exit", action="store_true",
                           help="Prueba la salida de una vela frente a VALUE BREAKOUT íntegro de 5m")
    timeframe.add_argument("--value-breakout-breakeven-stop", action="store_true",
                           help="Mueve el stop a la entrada tras un cierre a +1R y compara con VALUE BREAKOUT íntegro de 5m")
    timeframe.add_argument("--value-breakout-breakeven-stop-touch", action="store_true",
                           help="Mueve el stop si una vela cerrada tocó +1R y compara con BREAKEVEN-STOP por cierre")
    parser.add_argument("--ticks", nargs="+", type=int, choices=(2, 1, 0), default=(2, 1, 0))
    parser.add_argument("--commission", type=float, default=.75)
    parser.add_argument("--fee", type=float, default=0.)
    args = parser.parse_args()
    if args.max_bars_to_zero is not None and not args.value_reversal:
        parser.error("--max-bars-to-zero requiere --value-reversal")
    catalog = Catalog(args.catalog)
    dataset = args.dataset
    tuning_report = None
    if args.value_pre_cross_tuned:
        controls = [row for row in catalog.runs() if row["name"] == macd.VALUE_PRE_CROSS_REVERSAL
                    and row["status"] == "completed" and row["config"]["period"] == "diagnostic"
                    and row["config"]["assumptions"]["slippage_ticks"] == macd_pre_cross_tuning.DESIGN_TICKS
                    and row["config"]["assumptions"]["commission_per_side"] == args.commission
                    and row["config"]["assumptions"]["exchange_fee_per_side"] == args.fee]
        if len(controls) != 1:
            parser.error("Se requiere un único PRE-CROSS diagnóstico archivado con los costes del diseño")
        tuning_report = macd_pre_cross_tuning.calibrate(controls[0])
        dataset = dataset or controls[0]["dataset_dir"]
    if dataset is None:
        source = next((row for row in catalog.runs() if row["id"].startswith("9510e8a0")), None)
        dataset = source["dataset_dir"] if source else None
    if dataset is None:
        parser.error("Indica --dataset o MES_PARQUET_DIR")
    pre_cross = args.value_pre_cross_reversal or args.value_pre_cross_tuned
    full_session = args.value_breakout_full_session or args.value_reversal or pre_cross
    multi_timeframe = "5m" if full_session else args.value_breakout_multi_entry
    proximity = args.max_bars_to_zero if args.max_bars_to_zero is not None else macd.DEFAULT_BARS_TO_ZERO
    for path in run(*PERIODS[args.period], dataset, args.output, catalog, period=args.period,
                    timeframe=(args.value_timeframe or args.momentum_exit_timeframe or args.zero_line_timeframe
                               or args.base_timeframe or args.timeframe),
                    base_only=args.base_timeframe is not None, zero_line=args.zero_line_timeframe is not None,
                    momentum_exit=args.momentum_exit_timeframe is not None, value_area=args.value_timeframe is not None,
                    execution_audit=args.audit_value_execution,
                    breakout_execution=multi_timeframe or args.value_breakout_execution,
                    breakout_multi_entry=multi_timeframe is not None, full_regular_session=full_session,
                    reversal_max_bars=proximity if args.value_reversal else None,
                    pre_cross_reversal=pre_cross, tuning_report=tuning_report,
                    breakout_momentum=args.value_breakout_momentum_exit,
                    breakout_entry_stop=args.value_breakout_breakeven_stop,
                    entry_stop_on_touch=args.value_breakout_breakeven_stop_touch,
                    ticks=args.ticks, commission=args.commission, fee=args.fee):
        print(path, flush=True)


if __name__ == "__main__":
    main()
