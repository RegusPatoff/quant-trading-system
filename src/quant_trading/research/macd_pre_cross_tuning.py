"""Two-stage calibration confined to the illustrated PRE-CROSS session."""

from dataclasses import asdict, replace
from datetime import date
from itertools import product

from quant_trading.research import mes_macd_mtf as macd, mes_orb
from quant_trading.research.dashboard_data import read_macd_indicator, read_table, regular_session_bounds

DESIGN_DAY = date(2024, 1, 2)
DESIGN_TICKS = 2
PENETRATION_ATR = (0., .25, .5, 1.)
HISTOGRAM_RETRACEMENT = (0., .05, .10, .20, .30)
TARGET_R = (1., 1.5, 2., 2.5, 3.)
BREAKEVEN_R = (None, 1., 1.5)


def evaluate(prepared, costs, tuning):
    _, trades, equity = macd.replay(
        prepared, DESIGN_DAY, costs, colored=False, value_breakout=True, breakout_multi_entry=True,
        full_regular_session=True, pre_cross_reversal=True, pre_cross_tuning=tuning,
    )
    return {"parameters": asdict(tuning) if tuning is not None else asdict(macd.PreCrossTuning()),
            "net_usd": float(trades.net_usd.sum()), "drawdown_usd": float(equity.drawdown_usd.max()),
            "trades": len(trades), "winners": int(trades.net_usd.gt(0).sum())}


def select_best(results, reference):
    eligible = [row for row in results if row["drawdown_usd"] <= reference["drawdown_usd"] and row["trades"]]
    return max(eligible, key=lambda row: (row["net_usd"], -row["drawdown_usd"], -row["trades"]))


def optimize(prepared, costs):
    baseline = evaluate(prepared, costs, None)
    entries = [evaluate(prepared, costs, macd.PreCrossTuning(penetration, retracement))
               for penetration, retracement in product(PENETRATION_ATR, HISTOGRAM_RETRACEMENT)]
    best_entries = select_best(entries, baseline)
    parameters = macd.PreCrossTuning(**best_entries["parameters"])
    exits = [evaluate(prepared, costs, replace(parameters, target_r=target, breakeven_r=breakeven))
             for target, breakeven in product(TARGET_R, BREAKEVEN_R)]
    best_exits = select_best(exits, best_entries)
    return {"baseline": baseline, "entry_only": best_entries, "selected": best_exits,
            "entry_trials": entries, "exit_trials": exits}


def calibrate(control):
    assumptions = control["config"]["assumptions"]
    if assumptions["slippage_ticks"] != DESIGN_TICKS:
        raise ValueError("La calibración requiere el control archivado de 2 ticks")
    costs = mes_orb.Assumptions(assumptions["commission_per_side"] + assumptions["exchange_fee_per_side"],
                               DESIGN_TICKS, assumptions["contracts"], assumptions["initial_equity"])
    indicator = read_macd_indicator(control).set_index("available_utc")
    indicator = indicator.loc[indicator.session.eq(DESIGN_DAY.isoformat())]
    opening, end = regular_session_bounds(DESIGN_DAY)
    if indicator.empty or indicator.index[-1] != end:
        raise ValueError("Faltan las velas archivadas de la sesión de diseño")
    bars = indicator.set_index("bar_open_utc")
    identity = bars.iloc[0][["publisher_id", "instrument_id", "contract_symbol"]].to_dict()
    prepared = macd.Prepared([], {DESIGN_DAY.isoformat(): (opening, bars, identity)}, indicator, 5 * mes_orb.MINUTE)
    result = optimize(prepared, costs)
    archived = read_table(control, "trades.csv", ("entry_utc",))
    session = archived.loc[archived.entry_utc.between(opening, end, inclusive="left")]
    if (result["baseline"]["net_usd"] != session.net_usd.sum()
            or result["baseline"]["trades"] != len(session)):
        raise ValueError("La sesión de diseño difiere del resultado archivado")
    return result | {"design_date_ny": DESIGN_DAY.isoformat(), "slippage_ticks": DESIGN_TICKS,
                     "design_control_run_id": control["id"],
                     "selection": "max net P&L subject to no increase in drawdown at each stage"}
