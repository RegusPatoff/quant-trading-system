"""Isolated entry and management hypotheses for the archived VAR baseline."""

from dataclasses import dataclass

from quant_trading.research import mes_var
from quant_trading.research.mes_orb import MINUTE, MULTIPLIER, TICK


NO_CONTINUATION = "NO_CONTINUATION"
MAX_COST_SHARE = .25
CONTINUATION_MINUTES = 5
MIN_CONTINUATION_R = .25


class FirstConfirmation(mes_var.Policy):
    confirmation_bars = 1


class CostRisk(mes_var.Policy):
    def entry_rejection(self, risk, assumptions):
        reason = super().entry_rejection(risk, assumptions)
        if reason:
            return reason
        costs = 2 * assumptions.contracts * (assumptions.commission_per_side
                                             + assumptions.slippage_ticks * TICK * MULTIPLIER)
        risk_usd = risk * MULTIPLIER * assumptions.contracts
        if costs > MAX_COST_SHARE * risk_usd:
            self.counts["pre_order_cost_rejections"] += 1
            return "entry_cost_risk"
        return None


class Continuation(mes_var.Policy):
    def observe_execution(self, position, stamp, bar, event):
        super().observe_execution(position, stamp, bar, event)
        available = stamp + MINUTE
        if event or self.pending or available != position.entered_at + CONTINUATION_MINUTES * MINUTE:
            return
        risk = self.trade_signal["effective_risk_points"]
        exit_triggered = self.mfe < MIN_CONTINUATION_R * risk
        self.position_log("continuation_check", available, mfe_points=self.mfe, risk_points=risk,
                          exit_triggered=exit_triggered)
        if exit_triggered:
            self.request_exit(available, NO_CONTINUATION)


@dataclass(frozen=True)
class Variant:
    name: str
    policy: type[mes_var.Policy]
    description: str
    rules: dict


VARIANTS = {
    "A": Variant("MES-VAR-001-FIRST-CONFIRM", FirstConfirmation,
                 "Caducar el setup si la primera vela posterior no confirma.",
                 {"confirmation_bars": FirstConfirmation.confirmation_bars}),
    "B": Variant("MES-VAR-001-COST-RISK", CostRisk,
                 "Limitar el coste estimado de ida y vuelta al 25 % del riesgo inicial estimado.",
                 {"max_round_trip_cost_to_estimated_risk": MAX_COST_SHARE}),
    "C": Variant("MES-VAR-001-NO-CONTINUATION", Continuation,
                 "Cerrar en la apertura siguiente si cinco minutos completos no alcanzan 0,25R.",
                 {"continuation_minutes": CONTINUATION_MINUTES, "continuation_min_mfe_r": MIN_CONTINUATION_R}),
}
VERSION = "1.1.0"
BASELINES = {
    "integration": ("5f0c4fd1", "d03c7afb", "4beb04a5"),
    "development": ("0c47ed5d", "8d40e5b3", "582b51a3"),
    "diagnostic": ("1bddc98c", "e15a4a8e", "9fd6e943"),
}


class PolicyFactory(mes_var.PolicyFactory):
    def __init__(self, variant):
        super().__init__()
        self.policy = VARIANTS[variant].policy

    def __call__(self, minutes, opening, levels, counts):
        return self.policy(minutes, opening, levels, counts, self.events, self.snapshots)


def archived_controls(catalog, period, ticks):
    runs = catalog.runs()
    result = {}
    for tick in ticks:
        prefix = BASELINES[period][tick]
        matches = [row for row in runs if row["status"] == "completed" and row["name"] == mes_var.STRATEGY
                   and row["id"].startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Se esperaba un control VAR archivado para {period}, {tick} ticks")
        result[tick] = matches[0]
    return result
