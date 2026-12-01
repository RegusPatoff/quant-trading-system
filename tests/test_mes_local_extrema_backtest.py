import pandas as pd
import pytest

from quant_trading.research import (
    mes_macd_mtf as macd, mes_ml_classifier as ml, mes_orb, run_mes_local_extrema_backtest as backtest,
)


def test_scope_marks_missing_liquidation_without_mutating_other_periods():
    openings = {day: pd.Timestamp(f"{day} 09:30", tz="America/New_York").tz_convert("UTC")
                for day in ("2025-02-28", "2025-03-03", "2025-03-04")}
    sessions = [{"date": day, "issue": None} for day in openings]
    windows = {
        day: (opening, pd.DataFrame(index=[opening + macd.FULL_SESSION_LIQUIDATION]), {})
        for day, opening in openings.items()
    }
    windows["2025-03-03"] = (openings["2025-03-03"], pd.DataFrame(), {})
    prepared = macd.Prepared(sessions, windows, pd.DataFrame())
    scoped = backtest.scoped_replay(prepared, "2025-03-03", "2025-03-17")
    assert list(scoped.windows) == ["2025-03-04"]
    assert scoped.sessions[0] == {"date": "2025-03-03", "issue": "missing_1555_bar"}
    assert all(row["issue"] is None for row in prepared.sessions)


def test_execution_check_allows_same_open_reentry_and_rejects_overlaps():
    entries = pd.to_datetime(["2025-03-10T14:00Z", "2025-03-10T14:05Z"])
    exits = pd.to_datetime(["2025-03-10T14:05Z", "2025-03-10T19:55Z"])
    trades = pd.DataFrame({"signal_utc": entries, "entry_utc": entries, "exit_utc": exits})
    backtest.validate_execution(trades)
    trades.loc[0, "exit_utc"] = pd.Timestamp("2025-03-10T14:06Z")
    with pytest.raises(ValueError, match="simultáneas"):
        backtest.validate_execution(trades)


@pytest.mark.parametrize("side", [-1, 1])
def test_higher_risk_limit_admits_16_5_without_capping_or_changing_slippage(side):
    stamp = pd.Timestamp("2025-03-03 19:45", tz="UTC")
    empty = pd.DataFrame(columns=["bar_open_utc", "close", "atr", *ml.FEATURE_COLUMNS, *ml.DECISION_FIELDS])
    baseline = ml.TrailingStopPolicy(stamp, empty, None)
    variant = ml.TrailingStopPolicy(stamp, empty, None, max_entry_risk_points=16.5)
    assumptions = mes_orb.Assumptions(.75, 2)
    signal = {"direction": side, "atr": 10.843013774052261, "signal_utc": stamp}
    assert baseline.request(signal.copy(), assumptions) == "entry_risk"
    assert variant.request(signal, assumptions) == "authorized"
    assert signal["stop_distance"] == 16.5
    position, status = variant.authorize(signal, stamp, 5925.5, assumptions)
    assert status == "filled"
    assert position.entry == 5925.5 + side * .5
    assert position.stop == position.entry - side * 16.5
    assert position.target == position.entry + side * 33.
    assert variant.request(signal | {"atr": 11.1}, assumptions) == "entry_risk"
