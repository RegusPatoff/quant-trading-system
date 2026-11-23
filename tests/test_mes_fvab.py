from collections import Counter
from fractions import Fraction
import json
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("exchange_calendars")

from quant_trading.research import mes_fvab as fvab, mes_orb
from quant_trading.research.volume_profile import build_profile, expand_value_area, uniform_histogram

START = pd.Timestamp("2024-10-07T13:30Z")
MINUTE = pd.Timedelta(minutes=1)
COSTS = mes_orb.Assumptions(0.75)


def profile_bars(rows):
    return pd.DataFrame(rows, columns=["low", "high", "volume"])


def test_integer_distribution_and_contiguous_value_area():
    frame = profile_bars([(100, 100.50, 8), (100.50, 100.50, 5), (101, 101, 0)])
    histogram = uniform_histogram(frame)
    assert histogram == {400: 3, 401: 3, 402: 7, 404: 0}
    profile = build_profile(frame)
    assert (profile.poc, profile.val, profile.vah) == (402, 401, 402)
    assert profile.volume == 13 and profile.coverage == Fraction(10, 13)
    assert sum(profile.histogram.values()) == frame.volume.sum()
    assert all(isinstance(value, int) for value in profile.histogram.values())
    assert expand_value_area({1: 5, 3: 5}).poc == 1
    assert expand_value_area({1: 1, 2: 3, 3: 1}).val == 1
    assert expand_value_area({1: 2, 4: 3, 7: 2}).vah == 4


def test_edge_profiles():
    profile = build_profile(profile_bars([(100, 100, 10)]))
    assert (profile.poc, profile.vah, profile.val, profile.coverage) == (400, 400, 400, 1)
    for rows in ([], [(100, 100, 0)]):
        with pytest.raises(ValueError, match="positive total"):
            build_profile(profile_bars(rows))
    with pytest.raises(ValueError, match="Unaligned"):
        build_profile(profile_bars([(100.01, 100.25, 5)]))


def machine():
    return fvab.Setups(110, 100, START, START + 120 * MINUTE, Counter())


def observe(state, slot, *, high=110, low=100, close=105):
    return state.observe(START + slot * 5 * MINUTE, SimpleNamespace(high=high, low=low, close=close))


@pytest.mark.parametrize("direction,extreme,expected_stop", [(-1, {"high": 114}, 114.5), (1, {"low": 96}, 95.5)])
def test_same_bar_confirmation_and_no_duplicate(direction, extreme, expected_stop):
    state = machine()
    signal = observe(state, 1, **extreme)
    assert signal["direction"] == direction and signal["stop"] == expected_stop
    assert signal["breakout_utc"] == signal["signal_utc"]
    assert observe(state, 2, **extreme) is None


def test_fourth_bar_confirms_and_fifth_does_not():
    for slot in (4, 5):
        state = machine()
        for current in range(1, slot):
            assert observe(state, current, high=114, close=111) is None
        signal = observe(state, slot, high=115, close=109.75)
        if slot == 4:
            assert signal["setup_bars"] == 4 and signal["stop"] == 115.5
        else:
            assert signal is None and state.counts["expired_setups"] == 1
            assert observe(state, 6) is None
            assert observe(state, 7, high=114)["direction"] == -1


def test_threshold_ambiguity_gap_and_cutoff():
    state = machine()
    assert observe(state, 1, high=110.25) is None
    assert observe(state, 2, high=110.5, close=110) is None
    assert observe(state, 3, high=112, low=98) is None
    assert state.counts["ambiguous_breakout_bars"] == 1
    assert observe(state, 5, high=114) is None
    assert observe(state, 23) is None
    assert observe(state, 24, high=114) is not None
    assert observe(state, 25, low=95) is None


def test_fill_risk_and_protection():
    state = machine()
    signal = observe(state, 1, high=114)
    stamp = signal["signal_utc"]
    for execution, price, reason in ((stamp - MINUTE, 108, "missing_entry_bar"),
                                     (stamp + MINUTE, 108, "missing_entry_bar"),
                                     (stamp, 112, "entry_risk"), (stamp, 98, "entry_risk"),
                                     (stamp, 116, "entry_risk")):
        assert fvab.authorize(signal, execution, price, COSTS) == (None, reason)
    position, status = fvab.authorize(signal, stamp, 109, COSTS)
    assert status == "filled" and (position.entry, position.stop, position.target) == (108.75, 114.5, 100)
    noon = START + 150 * MINUTE
    both = SimpleNamespace(open=109, high=115, low=99)
    event = fvab.exit_event(position, stamp, both, noon, False)
    assert event == (114.5, stamp + MINUTE, "stop", True)
    gap = SimpleNamespace(open=116, high=117, low=115)
    assert fvab.exit_event(position, stamp, gap, noon, False) == (116, stamp, "stop", False)
    target = SimpleNamespace(open=108, high=109, low=100)
    signal.update(publisher_id=1, instrument_id=42, contract_symbol=None)
    outcome = fvab._finish(position, fvab.exit_event(position, stamp, target, noon, False), COSTS, signal)
    assert outcome["gross_usd"] == 43.75 and outcome["net_usd"] == 42.25
    assert outcome["slippage_usd"] == 1.25 and outcome["fees_usd"] == 1.5
    assert outcome["net_r"] == pytest.approx(42.25 / 28.75)
    assert fvab.exit_event(position, noon, both, noon, False)[2] == "session_close"
    assert fvab.exit_event(position, stamp + 2 * MINUTE, both, noon, True)[2] == "critical_gap"


def session(date, *, contract=42, price=105, breakout=False):
    start = pd.Timestamp(f"{date} 09:30", tz=fvab.NY).tz_convert("UTC")
    frame = pd.DataFrame({
        "bar_start_utc": pd.date_range(start, periods=390, freq="min"),
        "publisher_id": 1, "instrument_id": contract, "open": float(price), "high": float(price),
        "low": float(price), "close": float(price), "volume": 1,
    })
    if breakout:
        frame.loc[4, ["high", "low", "close"]] = [110, 104.75, 104.75]
        frame.loc[5, ["high", "close", "low"]] = [111, 104, 99]
    frame["bar_start_ny"] = frame["bar_start_utc"].dt.tz_convert(fvab.NY)
    return frame


def test_prior_profile_uses_friday_no_future_prices_and_one_trade():
    friday = session("2024-10-04")
    monday = session("2024-10-07", breakout=True)
    monday.loc[30, ["low", "close"]] = [96, 104.75]
    data = pd.concat([friday, monday], ignore_index=True)
    signals, trades, equity, profiles, quality, _ = fvab.simulate(data, "2024-10-07", "2024-10-08", COSTS)
    assert len(signals) == len(trades) == 1
    assert signals.iloc[0].reference_date == "2024-10-04" and signals.iloc[0].vah == 105
    trade = trades.iloc[0]
    assert trade.entry_utc == START + 5 * MINUTE and trade.reason == "stop"
    assert equity.iloc[-1].equity_usd - 100000 == trade.net_usd
    changed = data.copy()
    changed.loc[700:, ["open", "high", "low", "close"]] = 200
    actual = fvab.simulate(changed, "2024-10-07", "2024-10-08", COSTS)
    pd.testing.assert_frame_equal(signals, actual[0])
    pd.testing.assert_frame_equal(trades, actual[1])
    assert profiles.valid.all() and quality[0]["issue"] is None


def test_missing_entry_bar_and_profile_and_contract_exclusions():
    friday, monday = session("2024-10-04"), session("2024-10-07", breakout=True)
    def run(first, second):
        return fvab.simulate(pd.concat([first, second], ignore_index=True), "2024-10-07", "2024-10-08", COSTS)
    signals, trades, *_ = run(friday, monday.drop(5))
    assert trades.empty and signals.iloc[0].status == "missing_entry_bar"
    assert run(friday.drop(300), monday)[4][0]["issue"] == "no_previous_valid_profile"
    assert run(friday, monday.assign(instrument_id=44))[4][0]["issue"] == "reference_contract_mismatch"
    monday.loc[200:, "instrument_id"] = 44
    assert run(friday, monday)[4][0]["issue"] == "intraday_rollover"


def test_calendar_dst_holiday_and_early_close():
    result = {str(day.date()): (stamp, issue) for day, stamp, issue in
              fvab.calendar_sessions("2024-11-01", "2024-12-01")}
    assert result["2024-11-01"][0].hour == 13
    assert result["2024-11-04"][0].hour == 14
    assert result["2024-11-03"][1] == "weekend"
    assert result["2024-11-28"][1] == "equity_holiday"
    assert result["2024-11-29"][1] == "equity_short_session"


def test_mandatory_exit_and_data_gap_do_not_carry_position():
    friday, monday = session("2024-10-04"), session("2024-10-07", breakout=True)
    monday.loc[5, ["high", "low", "close"]] = [105, 105, 105]

    def run(current):
        return fvab.simulate(pd.concat([friday, current]), "2024-10-07", "2024-10-08", COSTS)

    scheduled = run(monday)[1].iloc[0]
    assert scheduled.exit_utc == START + 150 * MINUTE and scheduled.reason == "session_close"
    gap = run(monday.drop(6))[1].iloc[0]
    assert gap.exit_utc == START + 7 * MINUTE and gap.reason == "critical_gap"
    with pytest.raises(ValueError, match="No same-session price"):
        run(monday.iloc[:150])


@pytest.mark.parametrize("risk,accepted", [(3.75, False), (4, True), (16, True), (16.25, False)])
def test_effective_risk_boundaries(risk, accepted):
    signal = {"direction": 1, "signal_utc": START + 5 * MINUTE, "stop": 100}
    position, _ = fvab.authorize(signal, signal["signal_utc"], 100 + risk - 0.25, COSTS)
    assert bool(position) == accepted


def test_reproducible_registered_output(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from quant_trading.research import run_mes_fvab
    from quant_trading.research.catalog import Catalog, file_hash

    bars = pd.concat([session("2024-10-04"), session("2024-10-07", breakout=True)], ignore_index=True)
    monkeypatch.setattr(run_mes_fvab.databento_mes, "load_mes_bars", lambda *args, **kwargs: bars)
    source = tmp_path / "data"
    source.mkdir()
    query = dict(dataset="GLBX.MDP3", schema="ohlcv-1m", symbols=["MES.n.0"],
                 start=pd.Timestamp("2024-10-01T00:00Z").value, end=pd.Timestamp("2024-11-01T00:00Z").value)
    (source / "quality.json").write_text(json.dumps({
        "inventory": {"query": query}, "price_adjustment": "none",
    }))
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    args = ("2024-10-07", "2024-10-08", source, tmp_path / "runs", catalog)
    first = run_mes_fvab.run_scenarios(*args, commission=0.75)
    hashes = {path: file_hash(path / "trades.csv") for path in first}
    assert run_mes_fvab.run_scenarios(*args, commission=0.75) == first
    assert len(set(first)) == len(catalog.runs()) == 3
    assert all(file_hash(path / "trades.csv") == hashes[path] for path in first)
    assert all(run["metrics"]["trades"] == 1 for run in catalog.runs())
