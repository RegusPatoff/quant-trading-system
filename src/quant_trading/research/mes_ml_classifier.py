"""Causal MES features, independent LightGBM classifiers and replay adapter."""

from collections import Counter
from dataclasses import dataclass, replace
import json
from math import floor, isfinite

import numpy as np
import pandas as pd

from quant_trading.research import mes_fvab, mes_macd_mtf as macd, mes_orb

STRATEGY = "MES-ML-CLASSIFIER-001"
COMBINED_STRATEGY = f"{STRATEGY}-COMBINED"
COMBINED_FEATURE_STRATEGY = f"{COMBINED_STRATEGY}-FEATURE"
NET_PNL_STRATEGY = f"{STRATEGY}-NET-PNL"
NET_PNL_FULL_SESSION = f"{NET_PNL_STRATEGY}-FULL-SESSION"
NET_PNL_TRAILING_STOP = f"{NET_PNL_FULL_SESSION}-TRAILING-STOP"
MULTICLASS_2R = "MES-ML-CLASSIFIER-001-MULTICLASS-2R"
MULTICLASS_2R_MULTI_ENTRY = f"{MULTICLASS_2R}-MULTI-ENTRY"
MULTICLASS_2R_EXECUTION_AUDIT = f"{MULTICLASS_2R}-EXECUTION-5M1M"
FEATURE_VERSION = "1.0.0"
FEATURE_COLUMNS = ["macd_diff", "rsi_change", "price_vs_ema9"]
COMBINED_FEATURE_COLUMNS = [*FEATURE_COLUMNS, "combined_indicator"]
COMBINED_FEATURE_VERSION = "1.1.0"
COMBINED_WEIGHTS = {"macd_diff": .5, "rsi_change": .3, "price_vs_ema9": .2}
COMBINED_REJECTION = "combined_indicator_filter"
FEATURE_RULES = {"ema_fast": 12, "ema_slow": 26, "signal_sma": 9, "rsi_wilder": 14, "ema_price": 9,
                 "seed_ema": "first close", "seed_rsi": "mean of first 14 changes",
                 "flat_rsi": 50, "reset": "existing MACD segments"}
MODEL_OPTIONS = {"long": {"class_weight": {0: 1, 1: 10}, "random_state": 42, "verbosity": -1, "n_jobs": 1},
                 "short": {"class_weight": {0: 1, 1: 5}, "random_state": 42, "verbosity": -1, "n_jobs": 1}}
SIDES = {"long": 1, "short": -1}
MODEL_FILES = {"long": "model_long.txt", "short": "model_short.txt"}
NET_PNL_TARGETS = ["target_long", "target_short"]
NET_PNL_LABEL_RULES = {
    "method": "independent_hypothetical_entries",
    "version": "1.0.0",
    "entry": "next exact execution bar open in the existing entry window",
    "exit": "existing ML stop, target, gap and scheduled liquidation",
    "positive": "net_usd > 0",
    "commission_per_side": .75,
    "slippage_ticks": 2,
}
FULL_SESSION_LABEL_RULES = NET_PNL_LABEL_RULES | {
    "entry_end_minutes_after_open": int(macd.FULL_SESSION_CUTOFF / mes_orb.MINUTE),
    "liquidation_minutes_after_open": int(macd.FULL_SESSION_LIQUIDATION / mes_orb.MINUTE),
}
TRAILING_STOP_RULES = {"activation_r": 1.0, "distance_r": 1.0, "price": "5m_close", "effective": "next_bar_open"}
PNL_LABEL_SCHEMAS = {
    NET_PNL_STRATEGY: NET_PNL_LABEL_RULES,
    NET_PNL_FULL_SESSION: FULL_SESSION_LABEL_RULES,
    NET_PNL_TRAILING_STOP: FULL_SESSION_LABEL_RULES | {"trailing_stop": TRAILING_STOP_RULES},
    MULTICLASS_2R: FULL_SESSION_LABEL_RULES | {
        "trailing_stop": TRAILING_STOP_RULES,
        "positive": "target_touch at 2R and net_usd > 0",
        "both_positive": "higher net_usd, FLAT on tie",
    },
}
TRAILING_STOP_STRATEGIES = {NET_PNL_TRAILING_STOP, MULTICLASS_2R}
FULL_SESSION_STRATEGIES = {NET_PNL_FULL_SESSION, *TRAILING_STOP_STRATEGIES}
TRAILING_TRADE_FIELDS = ["active_stop_at_exit", "trailing_stop_moves", "trailing_stop_history"]
STOP_CAP_POINTS = 12.
CAPPED_2R_LABEL_RULES = PNL_LABEL_SCHEMAS[MULTICLASS_2R] | {
    "initial_stop_cap_points": STOP_CAP_POINTS,
    "risk_distance": "min(tick-rounded 1.5 ATR14, 12 points); reject below 2 points",
}
DECISION_FIELDS = ["pred_long", "pred_short", "score_long", "score_short"]
SIGNAL_FIELDS = ["signal_utc", "indicator_open_utc", "direction", "signal_close", "atr", "stop_distance",
                 "estimated_risk_points", "effective_risk_points", "stop", "target", "status",
                 "publisher_id", "instrument_id", "contract_symbol", *FEATURE_COLUMNS, *DECISION_FIELDS]


def rsi_wilder(close, periods=14):
    changes = close.diff()
    if len(close) <= periods:
        return pd.Series(np.nan, index=close.index, dtype=float)
    averages = []
    for direction in (1, -1):
        piece = (direction * changes).clip(lower=0)
        seed = piece.iloc[periods:].copy()
        seed.iloc[0] = piece.iloc[1:periods + 1].mean()
        averages.append(seed.ewm(alpha=1 / periods, adjust=False).mean())
    gain, loss = averages
    total = gain + loss
    return (100 * gain.div(total)).where(total.ne(0), 50.).reindex(close.index)


def features(indicator, *, combined_feature=False, feature_group=None, timeframe=None):
    """The archived indicator is already causal and segmented by contract and gap."""
    if feature_group is not None:
        from quant_trading.research.mes_ml_feature_engine import build_features

        if combined_feature:
            raise ValueError("El indicador combinado no pertenece a los grupos de variables")
        return build_features(indicator, feature_group, timeframe)
    values = []
    for _, bars in indicator.groupby("segment", sort=False):
        close = bars.close
        ema = close.ewm(span=9, adjust=False).mean()
        values.append(pd.DataFrame({"macd_diff": bars.histogram, "rsi_change": rsi_wilder(close).diff(),
                                    "price_vs_ema9": (close - ema) / close}, index=bars.index))
    if not values:
        columns = COMBINED_FEATURE_COLUMNS if combined_feature else FEATURE_COLUMNS
        return pd.DataFrame(index=indicator.index, columns=columns, dtype=float)
    result = pd.concat(values).reindex(indicator.index)
    if combined_feature:
        result["combined_indicator"] = combined_indicator(result)
    return result


def binary_rows(target, side):
    if isinstance(target, pd.DataFrame):
        column = target["target_long" if side == 1 else "target_short"]
        selected = column.notna()
        return selected, column.loc[selected].astype(int)
    selected = target.isin((0, side))
    return selected, target.loc[selected].eq(side).astype(int)


def fit_models(frame, target, *, feature_columns=FEATURE_COLUMNS):
    from lightgbm import LGBMClassifier

    models = {}
    for name, side in SIDES.items():
        selected, binary = binary_rows(target.reindex(frame.index), side)
        if binary.nunique() != 2:
            raise ValueError(f"El entrenamiento {name.upper()} necesita ambas clases: {binary.value_counts().to_dict()}")
        if binary.sum() < 20:
            raise ValueError(f"Solo hay {binary.sum()} positivos {name.upper()} en entrenamiento")
        models[name] = LGBMClassifier(**MODEL_OPTIONS[name]).fit(frame.loc[selected, feature_columns], binary)
    return models


def infer(models, frame, *, feature_columns=FEATURE_COLUMNS):
    x = frame.loc[:, feature_columns]
    if x.empty:
        return pd.DataFrame(index=x.index, columns=DECISION_FIELDS)
    predictions = pd.DataFrame(index=x.index)
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            predictions[f"pred_{name}"] = model.predict(x, validate_features=True)
            predictions[f"score_{name}"] = model.predict_proba(x, validate_features=True)[:, 1]
        else:
            if model.feature_name() != feature_columns:
                raise ValueError("Las columnas del modelo guardado difieren del FeatureEngine")
            scores = model.predict(x, num_threads=1, validate_features=True)
            predictions[f"pred_{name}"] = (scores > .5).astype(int)
            predictions[f"score_{name}"] = scores
    return predictions.reindex(columns=DECISION_FIELDS)


def load_models(directory):
    from lightgbm import Booster

    return {name: Booster(model_file=str(directory / filename)) for name, filename in MODEL_FILES.items()}


def decision(pred_long, pred_short):
    if pred_long and pred_short:
        return "CONFLICT", 0
    if pred_long:
        return "LONG", 1
    if pred_short:
        return "SHORT", -1
    return "NEUTRAL", 0


def combined_indicator(values):
    weights = COMBINED_WEIGHTS
    return (weights["macd_diff"] * values.macd_diff + weights["rsi_change"] * values.rsi_change
            + weights["price_vs_ema9"] * values.price_vs_ema9)


def classify_metrics(predictions, target):
    from sklearn.metrics import classification_report, confusion_matrix

    target = target.reindex(predictions.index)
    joint_target = target
    categories = ["-1", "0", "1"]
    if isinstance(target, pd.DataFrame):
        long, short = target.target_long, target.target_short
        both_positive = (long.eq(1) & short.eq(1)).fillna(False)
        joint_target = (long - short).astype("string").mask(both_positive, "BOTH")
        categories.append("BOTH")
    result = {"rows_scored": len(predictions), "rows_labelable": int(joint_target.notna().sum()),
              "true_counts": {key: int(joint_target.astype("string").eq(key).sum()) for key in categories}}
    for name, side in SIDES.items():
        selected, binary = binary_rows(target, side)
        flags = predictions[f"pred_{name}"]
        predicted = flags.loc[selected]
        if isinstance(target, pd.DataFrame):
            column = target[f"target_{name}"]
            other = target["target_short" if name == "long" else "target_long"]
            opposite = column.eq(0) & other.eq(1)
            unmatched = column.eq(0)
        else:
            opposite = target.eq(-side)
            unmatched = target.notna() & target.ne(side)
        bins, edges = np.histogram(predictions[f"score_{name}"], bins=np.linspace(0, 1, 11))
        result[name] = {
            "report": classification_report(binary, predicted, labels=[0, 1], zero_division=0, output_dict=True),
            "always_zero": classification_report(binary, np.zeros(len(binary), dtype=int),
                                                 labels=[0, 1], zero_division=0, output_dict=True),
            "confusion_matrix": confusion_matrix(binary, predicted, labels=[0, 1]).tolist(),
            "predicted_positive_binary": int(predicted.sum()), "predicted_positive_all": int(flags.sum()),
            "positive_rate_binary": float(binary.mean()) if len(binary) else None,
            "positive_with_opposite_target": int((flags.eq(1) & opposite).sum()),
            "positive_without_matching_target": int((flags.eq(1) & unmatched).sum()),
            "score_distribution": {"counts": bins.tolist(), "edges": edges.tolist()},
        }
    decisions = pd.Series([decision(a, b)[0] for a, b in zip(predictions.pred_long, predictions.pred_short, strict=True)],
                          index=predictions.index, dtype=str)
    result["joint"] = {"decisions": {name: int(decisions.eq(name).sum()) for name in ("LONG", "SHORT", "CONFLICT", "NEUTRAL")},
                       "label_vs_decision": pd.crosstab(joint_target.astype("string"), decisions)
                       .reindex(index=categories, columns=["LONG", "SHORT", "CONFLICT", "NEUTRAL"], fill_value=0)
                       .to_dict(orient="index")}
    return result


@dataclass(frozen=True)
class Prediction:
    bar_open_utc: pd.Timestamp
    close: float
    atr: float
    macd_diff: float
    rsi_change: float
    price_vs_ema9: float
    pred_long: int
    pred_short: int
    score_long: float
    score_short: float
    confidence_rejected: bool = False


class DecisionPolicy(macd.Policy):
    def __init__(self, opening, predictions, max_entries, *, combined=False, full_session=False):
        super().__init__(opening, pd.DataFrame(), False,
                         entry_cutoff=macd.FULL_SESSION_CUTOFF if full_session else macd.ENTRY_CUTOFF,
                         liquidation=macd.FULL_SESSION_LIQUIDATION if full_session else macd.LIQUIDATION)
        fields = ["bar_open_utc", "close", "atr", *FEATURE_COLUMNS, *DECISION_FIELDS]
        if "confidence_rejected" in predictions:
            fields.append("confidence_rejected")
        self.predictions = {stamp: Prediction(*row) for stamp, row in
                            zip(predictions.index, predictions[fields].itertuples(index=False, name=None), strict=True)}
        self.max_entries = max_entries
        self.fills = 0
        self.combined = combined

    def proposal(self, stamp, prediction):
        label, side = decision(prediction.pred_long, prediction.pred_short)
        if prediction.confidence_rejected:
            label = "LOW_CONFIDENCE"
        signal = {"signal_utc": stamp, "breakout_utc": stamp, "indicator_open_utc": prediction.bar_open_utc,
                  "signal_close": prediction.close, "atr": prediction.atr, "decision": label, "direction": side,
                  **{key: getattr(prediction, key) for key in (*FEATURE_COLUMNS, *DECISION_FIELDS)}}
        if self.combined:
            signal["combined_indicator"] = combined_indicator(prediction)
        return signal

    def observe(self, stamp, bar):
        row = self.predictions.get(stamp)
        return self.proposal(stamp, row) if row is not None and self.in_entry_window(stamp) else None

    @staticmethod
    def prediction_rejection(signal):
        if not signal["direction"]:
            return signal["decision"].lower()
        if signal["direction"] * signal.get("combined_indicator", 0.) < 0:
            return COMBINED_REJECTION
        return None

    def request(self, signal, assumptions):
        if rejection := self.prediction_rejection(signal):
            return rejection
        if self.max_entries is not None and self.fills >= self.max_entries:
            return "session_limit"
        return super().request(signal, assumptions)

    def authorize(self, signal, stamp, opening, assumptions):
        position, status = super().authorize(signal, stamp, opening, assumptions)
        self.fills += int(position is not None)
        return position, status

    def trade_details(self, trade, signal, intent):
        fields = [*FEATURE_COLUMNS, *DECISION_FIELDS]
        if self.combined:
            fields.append("combined_indicator")
        return super().trade_details(trade, signal, intent) | {key: signal[key] for key in fields}


class TrailingStopPolicy(DecisionPolicy):
    breakeven_first = False

    def __init__(self, opening, predictions, max_entries, *, execution_duration=mes_fvab.FIVE, indicator_closes=None,
                 max_entry_risk_points=macd.Policy.max_entry_risk_points):
        super().__init__(opening, predictions, max_entries, full_session=True)
        self.execution_duration = execution_duration
        self.indicator_closes = indicator_closes
        self.max_entry_risk_points = max_entry_risk_points
        self.active_stop = None
        self.stop_history = []
        self.best_trailing_close = None

    def authorize(self, signal, stamp, opening, assumptions):
        position, status = super().authorize(signal, stamp, opening, assumptions)
        if position is not None:
            self.active_stop = position.stop
            self.stop_history = []
            self.best_trailing_close = None
        return position, status

    def protection(self, position):
        return replace(position, stop=self.active_stop)

    def observe_execution(self, position, stamp, bar, event):
        super().observe_execution(position, stamp, bar, event)
        available = stamp + self.execution_duration
        if event is not None or available >= self.liquidation_time:
            return
        confirmed_close = bar.close if self.indicator_closes is None else self.indicator_closes.get(available)
        if confirmed_close is None:
            return
        side = position.direction
        risk = abs(position.entry - position.stop)
        if side * (confirmed_close - position.entry) < TRAILING_STOP_RULES["activation_r"] * risk:
            return
        raw_stop = confirmed_close - side * TRAILING_STOP_RULES["distance_r"] * risk
        if self.breakeven_first:
            previous = self.best_trailing_close
            if previous is not None and side * (confirmed_close - previous) <= 0:
                return
            self.best_trailing_close = confirmed_close
            if previous is None:
                raw_stop = position.entry
        stop = side * floor(side * raw_stop / mes_orb.TICK) * mes_orb.TICK
        if side * (stop - self.active_stop) > 0:
            self.active_stop = stop
            self.stop_history.append((available.isoformat(), stop))

    def trade_details(self, trade, signal, intent):
        return super().trade_details(trade, signal, intent) | {
            "active_stop_at_exit": self.active_stop,
            "trailing_stop_moves": len(self.stop_history),
            "trailing_stop_history": json.dumps(self.stop_history),
        }


OPPOSITE_ML_EXIT = "opposite_ml_signal"


class TargetlessTrailingStopPolicy(TrailingStopPolicy):
    def __init__(self, *args, opposite_ml_exit=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.opposite_ml_exit = opposite_ml_exit

    def authorize(self, signal, stamp, opening, assumptions):
        position, status = super().authorize(signal, stamp, opening, assumptions)
        if position is not None:
            signal["target"] = None
            position = replace(position, target=None)
        return position, status

    def exit_intent(self, position, available):
        if not self.opposite_ml_exit or not position.entered_at < available < self.liquidation_time:
            return None
        prediction = self.predictions.get(available)
        if prediction is not None and not prediction.confidence_rejected:
            _, direction = decision(prediction.pred_long, prediction.pred_short)
            if direction == -position.direction:
                return {"reason": OPPOSITE_ML_EXIT, "available": available, "preserve_open_protection": True}
        return None


LABEL_HORIZON_EXIT = "label_horizon"


class OneAtrTrailingStopPolicy(TargetlessTrailingStopPolicy):
    stop_atr_multiple = 1.
    breakeven_first = True

    def __init__(self, *args, label_horizon_bars=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.label_horizon_bars = label_horizon_bars

    def request(self, signal, assumptions):
        atr = signal["atr"]
        if signal["direction"] and (pd.isna(atr) or not isfinite(atr) or atr <= 0):
            return "atr_warmup"
        status = super().request(signal, assumptions)
        return "authorized" if status == "entry_risk" else status

    def exit_intent(self, position, available):
        if self.label_horizon_bars is not None:
            due = position.entered_at + self.label_horizon_bars * self.execution_duration
            if due <= available < self.liquidation_time:
                return {"reason": LABEL_HORIZON_EXIT, "available": available, "preserve_open_protection": True}
        return super().exit_intent(position, available)


class CappedTrailingStopPolicy(TrailingStopPolicy):
    def request(self, signal, assumptions):
        status = super().request(signal, assumptions)
        if status == "entry_risk" and signal["stop_distance"] > STOP_CAP_POINTS:
            signal.update(stop_distance=STOP_CAP_POINTS, estimated_risk_points=STOP_CAP_POINTS)
            return "authorized"
        return status


def net_pnl_labels(prepared, matrix, *, full_session=False, trailing_stop=False, capped_stop=False, take_profit=True,
                   max_entry_risk_points=macd.Policy.max_entry_risk_points, label_horizon_bars=None):
    """Replay one independent hypothetical entry per direction on each eligible bar."""
    targets = pd.DataFrame(pd.NA, index=matrix.index, columns=NET_PNL_TARGETS, dtype="Int8")
    assumptions = mes_orb.Assumptions(NET_PNL_LABEL_RULES["commission_per_side"], NET_PNL_LABEL_RULES["slippage_ticks"])
    cash = assumptions.initial_equity
    duration = prepared.execution_duration
    if capped_stop and not trailing_stop:
        raise ValueError("El stop limitado requiere la política con trailing")
    if not take_profit and (not trailing_stop or capped_stop):
        raise ValueError("Las etiquetas sin objetivo requieren el trailing original")
    if label_horizon_bars is not None and (
        type(label_horizon_bars) is not int or label_horizon_bars <= 0 or take_profit or not trailing_stop
        or capped_stop or max_entry_risk_points != macd.Policy.max_entry_risk_points
    ):
        raise ValueError("El horizonte de etiquetado requiere el stop de 1 ATR sin límites y trailing")
    if max_entry_risk_points != macd.Policy.max_entry_risk_points and (
        not trailing_stop or capped_stop or not isfinite(max_entry_risk_points) or max_entry_risk_points < 2
    ):
        raise ValueError("El límite de riesgo alternativo requiere trailing y un máximo válido")
    if trailing_stop and (not full_session or duration != mes_fvab.FIVE):
        raise ValueError("El trailing stop requiere la sesión ampliada de 5 minutos")
    trade_columns = ["entry_utc", "exit_utc", "entry", "exit", "reason", "net_usd", "fees_usd",
                     "slippage_usd", "ambiguous_intrabar"]
    if trailing_stop:
        trade_columns.extend(TRAILING_TRADE_FIELDS)
    if capped_stop or label_horizon_bars is not None:
        trade_columns.extend(("stop", "target", "initial_risk_points"))
    events = []
    policy_class = CappedTrailingStopPolicy if capped_stop else TrailingStopPolicy
    if not take_profit:
        policy_class = TargetlessTrailingStopPolicy
    policy_options = {}
    if label_horizon_bars is not None:
        policy_class = OneAtrTrailingStopPolicy
        policy_options["label_horizon_bars"] = label_horizon_bars
    for session, candidates in matrix.groupby("session", sort=False):
        if session not in prepared.windows:
            continue
        opening, bars, identity = prepared.windows[session]
        cutoff = macd.FULL_SESSION_CUTOFF if full_session else macd.ENTRY_CUTOFF
        candidates = candidates.loc[opening + macd.ENTRY_START:opening + cutoff]
        if candidates.empty:
            continue
        liquidation = opening + (macd.FULL_SESSION_LIQUIDATION if full_session else macd.LIQUIDATION)
        if full_session and liquidation not in bars.index:
            raise ValueError(f"Falta la vela de liquidación de las 15:55 NY para {session}")
        through_exit = bars.index.searchsorted(liquidation)
        bars = bars.iloc[:through_exit + 1]
        for direction, side in SIDES.items():
            scored = candidates.assign(
                pred_long=int(side == 1), pred_short=int(side == -1),
                score_long=float(side == 1), score_short=float(side == -1),
            )
            policy = (policy_class(opening, scored, max_entries=len(scored),
                                   max_entry_risk_points=max_entry_risk_points, **policy_options) if trailing_stop else
                      DecisionPolicy(opening, scored, max_entries=len(scored), full_session=full_session))
            for stamp in candidates.index:
                # Isolate one proposal while retaining the original liquidation and protection rules.
                if stamp not in bars.index or stamp - duration not in bars.index:
                    events.append({"available_utc": stamp, "direction": side, "status": "missing_entry_bar"})
                    continue
                signals, trades, _, _ = mes_fvab.simulate_session(
                    bars.loc[stamp - duration:], opening, identity, assumptions, cash, cash, Counter(),
                    policy=policy, bar_duration=duration, entry_cutoff=stamp,
                    liquidation_time=policy.liquidation_time, stop_after_trade=True,
                )
                event = {"available_utc": stamp, "direction": side, "status": signals[0]["status"]}
                if trades:
                    trade, = trades
                    incomplete = False
                    if label_horizon_bars is not None:
                        required = pd.date_range(trade["entry_utc"], trade["exit_utc"], freq=duration, inclusive="left")
                        incomplete = (trade["reason"] == "critical_gap" or not required.isin(bars.index).all()
                                      or trade["exit_utc"] > trade["entry_utc"] + label_horizon_bars * duration)
                    if incomplete:
                        event["status"] = "incomplete_label_window"
                    else:
                        targets.at[stamp, f"target_{direction}"] = int(trade["net_usd"] > 0)
                        event.update({key: trade[key] for key in trade_columns})
                events.append(event)
    columns = ["available_utc", "direction", "status", *trade_columns]
    return targets, pd.DataFrame(events, columns=columns)


def replay(prepared, scored, start, assumptions, *, max_entries=1, combined=False, full_session=False,
           trailing_stop=False, execution_audit=False, capped_stop=False,
           max_entry_risk_points=macd.Policy.max_entry_risk_points, opposite_ml_exit=False, one_atr_uncapped=False):
    if max_entries is not None and (type(max_entries) is not int or max_entries < 1):
        raise ValueError("El máximo de operaciones por sesión debe ser un entero positivo o None")
    if {"target", *NET_PNL_TARGETS}.intersection(scored.columns):
        raise ValueError("El replay acepta únicamente predicciones causales")
    duration = prepared.execution_duration
    if capped_stop and (not trailing_stop or execution_audit):
        raise ValueError("El stop limitado requiere la política con trailing de la sesión ampliada")
    if max_entry_risk_points != macd.Policy.max_entry_risk_points and (
        not trailing_stop or capped_stop or not isfinite(max_entry_risk_points) or max_entry_risk_points < 2
    ):
        raise ValueError("El límite de riesgo alternativo requiere trailing y un máximo válido")
    if execution_audit and (not full_session or not trailing_stop or max_entries != 1 or combined
                            or duration != mes_orb.MINUTE or prepared.indicator.empty
                            or not (prepared.indicator.index - prepared.indicator.bar_open_utc).eq(mes_fvab.FIVE).all()):
        raise ValueError("La auditoría requiere velas de señal de 5 minutos, ejecución de 1 minuto y una entrada por sesión")
    if trailing_stop and (not full_session or combined or (duration != mes_fvab.FIVE and not execution_audit)):
        raise ValueError("El trailing stop requiere la sesión ampliada de 5 minutos y las variables originales")
    if opposite_ml_exit and (not trailing_stop or capped_stop or execution_audit):
        raise ValueError("La salida por señal contraria requiere el trailing de 5 minutos sin objetivo fijo")
    if one_atr_uncapped and (not opposite_ml_exit or max_entry_risk_points != macd.Policy.max_entry_risk_points):
        raise ValueError("El stop de 1 ATR sin límite requiere la ejecución con salida por señal contraria")
    indicator_closes = prepared.indicator.close.to_dict() if execution_audit else None
    initial = cash = assumptions.initial_equity
    signals, trades = [], []
    equity = [{"timestamp_utc": pd.Timestamp(start, tz=mes_orb.NY).tz_convert("UTC"),
               "equity_usd": initial, "realized_net_usd": 0.}]
    groups = dict(iter(scored.groupby("session", sort=False)))
    counts = Counter()
    policy_class = CappedTrailingStopPolicy if capped_stop else TrailingStopPolicy
    policy_options = {}
    if opposite_ml_exit:
        policy_class = OneAtrTrailingStopPolicy if one_atr_uncapped else TargetlessTrailingStopPolicy
        policy_options["opposite_ml_exit"] = True
    for day, (opening, bars, identity) in prepared.windows.items():
        predictions = groups.get(day, scored.iloc[:0])
        policy = (policy_class(opening, predictions, max_entries, execution_duration=duration,
                               indicator_closes=indicator_closes,
                               max_entry_risk_points=max_entry_risk_points, **policy_options) if trailing_stop else
                  DecisionPolicy(opening, predictions, max_entries, combined=combined, full_session=full_session))
        if full_session and policy.liquidation_time not in bars.index:
            raise ValueError(f"Falta la vela de liquidación de las 15:55 NY para {day}")
        proposals, fills, marks, cash = mes_fvab.simulate_session(
            bars, opening, identity, assumptions, cash, initial, counts, policy=policy,
            bar_duration=duration, allow_reentry=max_entries != 1,
            entry_cutoff=policy.entry_cutoff, liquidation_time=policy.liquidation_time,
        )
        seen = {row["signal_utc"] for row in proposals}
        for stamp, prediction in policy.predictions.items():
            if stamp in seen or not policy.in_entry_window(stamp):
                continue
            proposal = policy.proposal(stamp, prediction)
            status = policy.prediction_rejection(proposal)
            if status is None:
                if any(row["entry_utc"] < stamp <= row["exit_utc"] for row in fills):
                    status = "position_open"
                elif max_entries is not None and sum(row["entry_utc"] <= stamp for row in fills) >= max_entries:
                    status = "session_limit"
                else:
                    status = "missing_entry_bar"
            proposals.append(proposal | identity | {"status": status})
        signals.extend(sorted(proposals, key=lambda row: row["signal_utc"]))
        trades.extend(fills)
        equity.extend(marks)
    curve = pd.DataFrame(equity)
    peak = curve.equity_usd.cummax()
    curve["drawdown_usd"] = peak - curve.equity_usd
    curve["drawdown_pct"] = 100 * curve.drawdown_usd / peak
    extra = ["combined_indicator"] if combined else []
    trade_fields = [*macd.TRADE_FIELDS, *FEATURE_COLUMNS, *DECISION_FIELDS, *extra]
    if trailing_stop:
        trade_fields.extend(TRAILING_TRADE_FIELDS)
    return (pd.DataFrame(signals, columns=[*SIGNAL_FIELDS, "decision", *extra]),
            pd.DataFrame(trades, columns=trade_fields), curve)
