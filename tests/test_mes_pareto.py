import pandas as pd

from quant_trading.research import mes_macd_mtf as macd, mes_orb, run_mes_pareto as pareto


def example_bars():
    starts = pd.to_datetime(
        ["2022-01-03 15:00Z", "2022-01-03 15:05Z", "2022-01-03 15:15Z", "2022-01-04 15:00Z",
         "2022-01-04 15:05Z"],
        utc=True,
    )
    return pd.DataFrame(
        {"bar_open_utc": starts, "session": ["2022-01-03"] * 3 + ["2022-01-04"] * 2,
         "segment": 1, "macd_diff": [-1., 1., -1., -.6, -.3], "atr": 2.,
         "distance_vah_atr": [-1., .5, -3., -2., -2.], "distance_val_atr": [1., 2.5, -.5, 1., 1.],
         "opening_range_position": [.5, 1.2, -.2, .5, .5], "open": [100., 100., 99., 99., 98.],
         "high": [103., 106., 102., 102., 103.], "low": [98., 99., 95., 98., 96.],
         "close": [100., 105., 98., 100., 101.], "relative_volume": [.5, .75, 1.2, .8, 1.2],
         "rsi_change": 0., "price_vs_ema9": 0.}, index=starts + pd.Timedelta(minutes=5),
    )


def test_rules_use_adjacent_bars_and_causal_profile_inputs():
    bars = example_bars()
    rules = pareto.rule_signals(bars)
    assert rules["MACD_VALUE_BREAKOUT"].tolist() == [0, 1, 0, 0, 0]
    assert rules["OPENING_RANGE_BREAKOUT"].tolist() == [0, 1, 0, 0, 0]
    assert rules["VALUE_REVERSION"].tolist() == [0, 0, 0, 0, 1]
    prefix = pareto.rule_signals(bars.iloc[:-1])
    for name in pareto.RULES:
        pd.testing.assert_series_equal(prefix[name], rules[name].iloc[:-1])


def test_candidate_only_emits_the_requested_direction_and_volume():
    bars = example_bars()
    signals = pareto.rule_signals(bars)
    base = pareto.Candidate("RULES", "MACD_VALUE_BREAKOUT", "both")
    assert pareto.action_scores(bars, {}, signals, base).index.tolist() == [bars.index[1]]
    for candidate in (pareto.replace(base, direction="short"), pareto.replace(base, min_relative_volume=1.)):
        assert pareto.action_scores(bars, {}, signals, candidate).empty


def test_pareto_keeps_tradeoffs_and_rejects_dominated_outcomes():
    low_drawdown = {"net_usd": 50., "drawdown_usd": 10.}
    high_pnl = {"net_usd": 100., "drawdown_usd": 20.}
    dominated = {"net_usd": 90., "drawdown_usd": 20.}
    assert pareto.frontier([low_drawdown, high_pnl, dominated]) == [low_drawdown, high_pnl]


def test_screening_excludes_only_idle_sessions_and_preserves_drawdown():
    signals = example_bars()
    executions = {}
    for day in ("2022-01-03", "2022-01-04"):
        open_ny = pd.Timestamp(f"{day} 09:30", tz=mes_orb.NY).tz_convert("UTC")
        minutes = pd.date_range(open_ny, periods=78, freq="5min")
        prices = pd.DataFrame({"open": 100., "high": 100., "low": 100., "close": 100., "volume": 8},
                              index=minutes)
        executions[day] = open_ny, prices, {"publisher_id": 1, "instrument_id": 10, "contract_symbol": "MESH2"}
    prepared = macd.Prepared([{"date": day, "issue": None} for day in executions], executions,
                             pd.DataFrame(), pd.Timedelta(minutes=5))
    direction = pareto.rule_signals(signals)
    candidate = pareto.Candidate("RULES", "MACD_VALUE_BREAKOUT", "both")
    operative = pareto.action_scores(signals, {}, direction, candidate)
    _, trades, equity = pareto.simulate(prepared, operative, candidate, "2022-01-03", 2)
    _, screened, screened_equity = pareto.simulate(prepared, operative, candidate, "2022-01-03", 2, screening=True)
    assert len(trades) == 1
    pd.testing.assert_frame_equal(trades, screened)
    assert equity.drawdown_usd.max() == screened_equity.drawdown_usd.max()
