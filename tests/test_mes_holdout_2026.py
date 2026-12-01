from datetime import date

import pandas as pd

from quant_trading.research import audit_mes_holdout_2026 as audit, run_mes_holdout_2026 as holdout


def test_holdout_uses_only_complete_dates_within_2026():
    before_close = pd.Timestamp("2026-10-30 19:59:00Z").value
    after_close = pd.Timestamp("2026-10-30 20:00:00Z").value
    assert holdout.coverage_end(before_close) == date(2026, 10, 30)
    assert holdout.coverage_end(after_close) == date(2026, 10, 31)
    assert holdout.coverage_end(pd.Timestamp("2027-02-01 00:00Z").value) == date(2027, 1, 1)


def test_holdout_cohort_uses_previous_positives_before_reading_holdout():
    def row(name, identifier, end, ticks, net):
        return {"name": name, "id": identifier, "status": "completed", "metrics": {"net_profit_usd": net},
                "config": {"start_ny": "2024-01-01", "end_ny_exclusive": end, "assumptions": {"slippage_ticks": ticks}}}

    zero_tick_gain = row("A", "a0", "2026-01-01", 0, 25)
    matched = row("A", "a2", "2026-01-01", 2, -3)
    later_variant = row("C", "c2", "2026-01-01", 2, 80)
    later_variant["config"]["introduced_after_holdout"] = True
    rows = [zero_tick_gain, matched, row("B", "b2", "2026-01-01", 2, -5),
            row("B", "bnew", "2026-10-01", 2, 20), later_variant]
    assert holdout.positive_cohort(rows) == {"A": matched}


def test_trade_pairing_counts_changed_exits_and_displaced_opportunities():
    times = pd.date_range("2026-02-02 15:00Z", periods=3, freq="5min")
    duration = pd.Timedelta(minutes=5)

    def positions(stamps, net, reason, bars):
        return pd.DataFrame({"signal_utc": stamps, "direction": -1, "entry_utc": stamps,
                             "exit_utc": stamps + bars * duration, "entry": 100, "net_usd": net, "reason": reason,
                             "mfe_r": 0., "mae_r": 0., "net_r": 0.})

    base = positions(times[:2], [100, -20], ["target_touch", "stop"], 10)
    variant = positions(times[::2], [-15, 25], ["no_progress", "target_touch"], 6)
    result = audit.pair_summary(audit.pair_rows(base, variant))
    assert result["delta_usd"] == -70
    assert result["matched_pnl_delta"] == -115
    assert result["base_only_net"] == -20
    assert result["variant_only_net"] == 25
    assert result["target_lost_by_early_exit"] == 1
