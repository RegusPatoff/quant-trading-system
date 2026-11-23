from collections import Counter
import json
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")

from quant_trading.research import mes_fvab as engine, mes_fvab_002 as strategy, mes_orb

START = pd.Timestamp("2024-10-07T13:30Z")
MINUTE = pd.Timedelta(minutes=1)
LEVELS = dict(vah=110, val=90, poc=100, reference_date="2024-10-04", instrument_id=42,
              publisher_id=1, contract_symbol=None)


def minutes():
    return pd.DataFrame(dict(open=100., high=100., low=100., close=100., volume=1),
                        index=pd.date_range(START, periods=390, freq="min"))


def test_causal_profile_and_missing_coverage():
    raw = minutes()
    raw.iloc[30:, :4] = 200
    raw.iloc[30:, 4] = 10
    profile = strategy.CumulativeProfile(raw, START)
    assert profile.at(START + 25 * MINUTE) is None
    first = profile.at(START + 30 * MINUTE)
    second = profile.at(START + 35 * MINUTE)
    assert (first.poc, first.val, first.vah) == (100, 100, 100)
    assert second.vah > first.vah and profile.at(first.available) is first
    assert sum(profile.histogram.values()) == 80
    assert strategy.CumulativeProfile(raw.drop(raw.index[20]), START).at(second.available) is None


def bar(opening, high, low, close):
    return SimpleNamespace(open=opening, high=high, low=low, close=close)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("source", ["PREVIOUS", "CURRENT"])
def test_both_setup_sources_and_directional_confirmation(direction, source):
    policy = strategy.PolicyFactory()(minutes(), START, LEVELS, Counter())
    opening = 100 if source == "CURRENT" else (110 if direction == -1 else 90)
    start_slot = 7 if source == "CURRENT" else 1
    if source == "CURRENT":
        for slot in range(1, start_slot):
            assert policy.observe(START + slot * 5 * MINUTE, bar(100, 100, 100, 100)) is None
    breakout = START + start_slot * 5 * MINUTE
    high, low = (opening + 3.25, opening - .25) if direction == -1 else (opening + .25, opening - 3.25)
    assert policy.observe(breakout, bar(opening, high, low, opening + direction * .25)) is None
    assert policy.active.failure == breakout
    assert policy.active.snapshot.source == source
    reference_snapshot = policy.active.snapshot
    assert policy.observe(breakout + 5 * MINUTE, bar(opening, high, low, opening + direction * .25)) is None
    signal = policy.observe(breakout + 10 * MINUTE,
                            bar(opening, max(high, opening + .5), min(low, opening - .5), opening + direction * .5))
    assert signal["direction"] == direction and signal["reference_source"] == source
    assert signal["stop"] == opening - direction * 3.75
    assert json.loads(signal["reference_profile_json"]) == reference_snapshot.record()
    assert reference_snapshot.available <= breakout - 5 * MINUTE


def test_expiration_conflict_and_extreme_before_confirmation():
    policy = strategy.PolicyFactory()(minutes(), START, LEVELS, Counter())
    assert policy.observe(START + 5 * MINUTE, bar(100, 120, 80, 100)) is None
    assert policy.events[-1]["event"] == "ambiguous_breakout"
    assert policy.observe(START + 10 * MINUTE, bar(100, 108, 92, 100)) is None
    assert policy.observe(START + 15 * MINUTE, bar(110, 112, 106, 109)) is None
    assert policy.observe(START + 20 * MINUTE, bar(109, 113, 105, 108)) is None
    assert policy.observe(START + 25 * MINUTE, bar(109, 114, 105, 107)) is None
    assert policy.active is None and policy.events[-1]["reason"] == "directional_confirmation_expired"
    assert policy.observe(START + 30 * MINUTE, bar(109, 115, 105, 107)) is None


def test_previous_wins_same_direction_conflict_and_expired_failure_does_not_restart():
    raw = minutes()
    raw.iloc[:, :4] = 110
    policy = strategy.PolicyFactory()(raw, START, LEVELS, Counter())
    for slot in range(1, 7):
        policy.observe(START + slot * 5 * MINUTE, bar(110, 110, 110, 110))
    for slot in range(7, 11):
        assert policy.observe(START + slot * 5 * MINUTE, bar(111, 114, 111, 112)) is None
    started = next(event for event in policy.events if event["event"] == "breakout")
    assert started["reference_source"] == "PREVIOUS"
    assert json.loads(started["simultaneous_sources"]) == ["PREVIOUS", "CURRENT"]
    assert policy.events[-1]["reason"] == "failure_expired"
    assert policy.observe(START + 55 * MINUTE, bar(111, 114, 108, 109)) is None
    assert len([event for event in policy.events if event["event"] == "breakout" and event["direction"] == -1]) == 1


def test_fill_snapshot_frozen_and_fixed_target_opt_in():
    raw = minutes()
    start = START + 30 * MINUTE
    raw.iloc[30:, :4] = 120
    policy = strategy.PolicyFactory(True)(raw, START, LEVELS, Counter())
    signal = dict(signal_utc=start, breakout_utc=start - 10 * MINUTE,
                  direction=-1, stop=114, reference_level=110, reference_source="PREVIOUS")
    position, status = policy.authorize(signal, start, 108, mes_orb.Assumptions(.75, 2))
    assert status == "filled" and position.target == 97.75
    assert json.loads(signal["current_profile_json"])["poc"] == 100
    prior_levels = dict(policy.rejection.levels)
    policy.update_profile(start + 120 * MINUTE)
    assert policy.profile.at(start + 120 * MINUTE).poc == 120
    assert policy.rejection.levels == prior_levels
    position, status = policy.authorize(signal, start + MINUTE, 108, mes_orb.Assumptions(.75, 2))
    assert position is None and status == "missing_entry_bar"


@pytest.mark.parametrize("direction,edge", [(-1, "val"), (1, "vah")])
@pytest.mark.parametrize("source", ["PREVIOUS", "CURRENT"])
@pytest.mark.parametrize("level", ["poc", "edge"])
def test_favorable_levels_require_touch_and_opposing_close(direction, edge, source, level):
    if direction == -1:
        snapshot = strategy.Snapshot(source, START, 110, 90, 95)
    else:
        snapshot = strategy.Snapshot(source, START, 110, 90, 105)
    selected = getattr(snapshot, edge if level == "edge" else "poc")
    levels = strategy.frozen_levels((snapshot,), direction, 100)
    watcher = strategy.LevelRejection(levels, direction)
    first = START + 5 * MINUTE
    hit = bar(selected - direction, max(selected - direction, selected), min(selected - direction, selected), selected)
    reached, rejected = watcher.observe(first, hit)
    assert selected in reached and not rejected
    following = bar(selected, selected + 1, selected - 1, selected - direction)
    _, rejected = watcher.observe(first + 5 * MINUTE, following)
    assert selected in rejected
    assert watcher.detail(selected)["sources"][0]["source"] == source


def test_multiple_touches_keep_aliases_and_simultaneous_rejections():
    prev = strategy.Snapshot("PREVIOUS", START, 110, 90, 95)
    current = strategy.Snapshot("CURRENT", START, 110, 90, 97)
    levels = strategy.frozen_levels((prev, current), -1, 100)
    assert len(levels[90]) == 2
    watcher = strategy.LevelRejection(levels, -1)
    reached, rejected = watcher.observe(START + 5 * MINUTE, bar(98, 100, 89, 99))
    assert set(reached) == set(rejected) == {90, 95, 97}


@pytest.mark.parametrize("mirror", [1, -1])
@pytest.mark.parametrize("stop_first", [False, True])
def test_replay_costs_stop_priority_no_reentry_and_snapshot(mirror, stop_first):
    raw = minutes()
    raw.iloc[0:5, :4] = [110, 113.25, 109, 109.5]
    raw.iloc[5:10, :4] = [109.5, 111, 107, 107.75]
    raw.iloc[10:15, :4] = [108, 115 if stop_first else 109, 100, 108.5]
    raw.iloc[15, :4] = 108.75
    if mirror == -1:
        raw[["open", "high", "low", "close"]] = 200 - raw[["open", "low", "high", "close"]].to_numpy()
    counts = Counter()
    factory = strategy.PolicyFactory()
    signals, trades, equity, cash = engine.simulate_session(
        raw, START, LEVELS, mes_orb.Assumptions(.75, 1), 100000, 100000, counts,
        policy=factory(raw, START, LEVELS, counts),
    )
    signal, = signals
    trade, = trades
    assert trade["direction"] == -mirror
    assert trade["entry_utc"] == signal["signal_utc"] == START + 10 * MINUTE
    assert trade["target"] is None and trade["fees_usd"] == 1.5 and trade["slippage_usd"] == 2.5
    assert trade["current_profile_json"] is None
    assert abs(trade["entry"] - trade["stop"]) == 6
    assert trade["reason"] == ("stop" if stop_first else strategy.SHORT_EXIT if mirror == 1 else strategy.LONG_EXIT)
    assert trade["net_usd"] == -1.5 + 5 * trade["direction"] * (trade["exit"] - trade["entry"])
    assert equity[-1]["equity_usd"] == cash == 100000 + trade["net_usd"]
    if not stop_first:
        assert trade["exit_utc"] == START + 15 * MINUTE
        assert trade["trigger_source"] == "PREVIOUS_POC"
        assert trade["trigger_minutes_touch_to_confirmation"] == 0


def test_no_confirmation_uses_failure_close_and_only_the_known_extreme():
    from quant_trading.research.fvab_diagnostics import Factory

    raw = minutes()
    raw.iloc[:5, :4] = [110, 114, 108, 109]
    raw.iloc[5, :4] = [109, 121, 108, 109]
    counts = Counter()
    factory = Factory(0, "C")
    signals, trades, *_ = engine.simulate_session(
        raw, START, LEVELS, mes_orb.Assumptions(.75, 0), 100000, 100000, counts,
        policy=factory(raw, START, LEVELS, counts),
    )
    signal, = signals
    trade, = trades
    assert signal["signal_utc"] == signal["failure_utc"] == trade["entry_utc"] == START + 5 * MINUTE
    assert trade["stop"] == 114.5
    assert trade["reason"] == "stop"


def test_fixed_target_ablation_ignores_level_rejection():
    from quant_trading.research.fvab_diagnostics import Factory

    raw = minutes()
    raw.iloc[:5, :4] = [110, 113.25, 109, 109.5]
    raw.iloc[5:10, :4] = [109.5, 111, 107, 107.75]
    raw.iloc[10:15, :4] = [108, 109, 100, 108.5]
    raw.iloc[15, :4] = [108.75, 109, 98, 108.75]
    counts = Counter()
    factory = Factory(0, "D")
    signals, trades, *_ = engine.simulate_session(
        raw, START, LEVELS, mes_orb.Assumptions(.75, 0), 100000, 100000, counts,
        policy=factory(raw, START, LEVELS, counts),
    )
    signal, = signals
    trade, = trades
    assert signal["signal_utc"] == START + 10 * MINUTE
    assert trade["target"] == 99.25
    assert trade["reason"] == "target_touch"
    assert trade["exit"] == trade["target"]


@pytest.mark.parametrize("reason", ["stop", "session_close"])
def test_diagnostic_first_touch_excludes_ambiguous_and_closed_minute_extremes(reason):
    from quant_trading.research.fvab_diagnostic_observations import minute_touches

    raw = minutes().iloc[:4].copy()
    raw.iloc[0, :4] = [100, 101, 97, 99]
    raw.iloc[1, :4] = [96, 106, 85, 101]
    raw.iloc[2, :4] = [100, 102, 80, 80]
    levels = [{"price": value, "sources": []} for value in (97, 96, 89)]
    trade = SimpleNamespace(
        direction=-1, entry_utc=START, exit_utc=START + 2 * MINUTE, stop=105,
        reason=reason, candidate_levels_json=json.dumps(levels),
    )
    observed = minute_touches(trade, raw)
    assert [row["price"] for row in observed] == ([97, 96] if reason == "stop" else [97, 96, 89])
    assert observed[0]["observed_by_utc"] == (START + MINUTE).isoformat()
    assert observed[1]["observed_by_utc"] == (START + (1 if reason == "stop" else 2) * MINUTE).isoformat()


def test_policy_reserves_2026_before_opening_dataset(tmp_path):
    pytest.importorskip("pyarrow")
    from quant_trading.research.run_mes_fvab import run_scenarios

    with pytest.raises(ValueError, match="reserved"):
        run_scenarios("2026-01-01", "2026-01-03", tmp_path / "absent", tmp_path, None,
                      commission=.75, fvab002=True)
