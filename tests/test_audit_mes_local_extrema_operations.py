import pandas as pd

from quant_trading.research import audit_mes_local_extrema_operations as audit


def test_oracle_chooses_best_compatible_set_instead_of_largest_trade():
    base = pd.Timestamp("2025-02-18 15:00", tz="UTC")
    offsets = pd.to_timedelta([0, 5, 10, 15], unit="min")
    first, midway, third, last = base + offsets
    outcomes = pd.DataFrame({
        "signal_utc": [first, first + pd.Timedelta(minutes=1), midway, third],
        "entry_utc": [first, first + pd.Timedelta(minutes=1), midway, third],
        "exit_utc": [midway, third, third, last],
        "net_usd": [50., 90., 55., -25.], "isolated_status": "filled",
    })
    assert audit.oracle_selection(outcomes) == (105., (first, midway))


def test_pareto_keeps_pnl_drawdown_tradeoff_without_promoting_no_trades():
    rows = pd.DataFrame({
        "key": ["high_pnl", "lower_drawdown", "dominated", "idle"],
        "full_trades": [5, 3, 4, 0], "full_net_usd": [100., 75., 50., 0.],
        "full_drawdown_usd": [20., 5., 25., 0.],
    })
    assert audit.pareto_front(rows).key.tolist() == ["high_pnl", "lower_drawdown"]
