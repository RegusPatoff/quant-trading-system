"""MES-VAR-001 with an initial stop anchored to the frozen value-area edge."""

from quant_trading.research import mes_var
from quant_trading.research.mes_orb import TICK


STRATEGY = "MES-VAR-001-LEVEL-STOP"
VERSION = "1.1.0"


class Policy(mes_var.Policy):
    def process_confirmation(self, stamp, bar):
        signal = super().process_confirmation(stamp, bar)
        if signal is not None:
            # The rejection fixes the reference level before either decision bar closes.
            signal["stop"] = signal["reference_level"] - signal["direction"] * 2 * TICK
        return signal


class PolicyFactory(mes_var.PolicyFactory):
    def __call__(self, minutes, opening, levels, counts):
        return Policy(minutes, opening, levels, counts, self.events, self.snapshots)
