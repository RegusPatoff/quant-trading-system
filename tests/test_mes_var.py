from collections import Counter
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("exchange_calendars")

from quant_trading.research import mes_fvab, mes_orb, mes_var


START = pd.Timestamp("2024-10-07T13:30Z")
M = mes_orb.MINUTE
OHLC = list(mes_var.OHLC)
IDENTITY = dict(publisher_id=1, instrument_id=42, contract_symbol=None)
SHORT_REJECTION = [100., 100.5, 99.5, 99.75]
SHORT_CONFIRM = [99.75, 100., 98.75, 99.]


def bars(start=START):
    return pd.DataFrame(dict(open=100., high=100., low=100., close=100., volume=8),
                        index=pd.date_range(start, periods=390, freq="min"))


def mirror(raw, side):
    if side == 1:
        raw[OHLC] = 200 - raw[["open", "low", "high", "close"]].to_numpy()


def scenario(side=-1, confirmation_minute=1):
    raw = bars()
    raw.loc[START + 30 * M, OHLC] = SHORT_REJECTION
    raw.loc[START + (30 + confirmation_minute) * M, OHLC] = SHORT_CONFIRM
    raw.loc[START + (31 + confirmation_minute) * M, OHLC] = [99., 99.5, 98.5, 99.]
    mirror(raw, side)
    return raw


def replay(raw, slippage=0, factory=None):
    counts, factory = Counter(), factory or mes_var.PolicyFactory()
    policy = factory(raw, START, IDENTITY, counts)
    signals, trades, equity, cash = mes_fvab.simulate_session(
        raw, START, IDENTITY, mes_orb.Assumptions(.75, slippage), 100000, 100000, counts, policy=policy,
    )
    return signals, trades, equity, cash, factory.events


def as_bar(prices):
    return SimpleNamespace(**dict(zip(OHLC, prices, strict=True)))


def full_input(raw, contract=42):
    frame = raw.rename_axis("bar_start_utc").reset_index()
    return frame.assign(bar_start_ny=frame.bar_start_utc.dt.tz_convert(mes_orb.NY), publisher_id=1,
                        instrument_id=contract, contract_symbol=None)


def test_snapshot_uses_only_completed_minutes_and_retains_contract():
    raw = bars()
    raw.loc[START + 29 * M, OHLC + ["volume"]] = [101, 101, 101, 101, 200]
    raw.loc[START + 30 * M, OHLC + ["volume"]] = [110, 110, 110, 110, 5000]
    profile = mes_var.MinuteProfile(raw, START, IDENTITY)
    assert profile.at(START + 29 * M) is None
    first = profile.at(START + 30 * M)
    assert first["poc"] < 110
    assert first["last_bar_start_utc"] == (START + 29 * M).isoformat()
    assert first["instrument_id"] == 42
    assert profile.at(START + 31 * M)["poc"] == 110
    assert first["poc"] < 110


@pytest.mark.parametrize("day,utc_hour", [("2024-03-08", 14), ("2024-03-11", 13),
                                         ("2024-11-01", 13), ("2024-11-04", 14)])
def test_calendar_uses_ny_dst(day, utc_hour):
    opening = next(mes_fvab.calendar_sessions(day, (pd.Timestamp(day) + pd.Timedelta(days=1)).date()))[1]
    assert (opening.hour, opening.minute) == (utc_hour, 30)
    assert (opening + 30 * M).tz_convert(mes_orb.NY).strftime("%H:%M") == "10:00"


@pytest.mark.parametrize("missing_at", [10, 29])
def test_incomplete_warmup_blocks_session(missing_at):
    raw = full_input(scenario().drop(START + missing_at * M))
    signals, trades, _, _, sessions, _ = mes_fvab.simulate(
        raw, date(2024, 10, 7), date(2024, 10, 8), mes_orb.Assumptions(.75, 0),
        policy_factory=mes_var.PolicyFactory(), current_session=True,
    )
    assert signals.empty and trades.empty
    assert sessions[0]["issue"] == "incomplete_current_profile_warmup"


def test_daily_rollover_resets_profile_and_intraday_rollover_excludes():
    raw = scenario()
    other_day = raw.set_axis(raw.index + pd.Timedelta(days=1))
    mixed_day = full_input(other_day.set_axis(other_day.index + pd.Timedelta(days=1)), 46)
    mixed_day.loc[mixed_day.index[200:], "instrument_id"] = 47
    frame = pd.concat([full_input(raw, 42), full_input(other_day, 43), mixed_day])
    factory = mes_var.PolicyFactory()
    _, trades, _, _, sessions, _ = mes_fvab.simulate(
        frame, date(2024, 10, 7), date(2024, 10, 10), mes_orb.Assumptions(.75, 0),
        policy_factory=factory, current_session=True,
    )
    assert trades.instrument_id.tolist() == [42, 43]
    assert [row["issue"] for row in sessions] == [None, None, "intraday_rollover"]
    assert {item["instrument_id"] for item in factory.snapshots} == {42, 43}


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("offset", [1, 2])
def test_directional_confirmation_first_or_second_minute_and_first_open(side, offset):
    raw = scenario(side, offset)
    signals, trades, _, _, events = replay(raw)
    signal, = signals
    trade, = trades
    assert signal["direction"] == side and signal["confirmation_number"] == offset
    assert signal["signal_utc"] == signal["order_utc"] == trade["entry_utc"] == START + (31 + offset) * M
    assert trade["entry"] == 100 + side
    assert trade["stop"] == 100 - side
    snapshot = json.loads(trade["frozen_profile_json"])
    assert snapshot["available_utc"] == (START + 30 * M).isoformat()
    assert snapshot["vah"] == snapshot["val"] == 100
    names = [row["event"] for row in events if row["setup_id"] == signal["setup_id"]]
    assert names.index("entry_authorization") < names.index("entry_order") < names.index("entry_fill")
    assert names.index("entry_fill") < names.index("stop_activated")


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("bad,reason", [
    ([99.75, 100., 98.75, 99.5], "rejection_extreme"),
    ([99.25, 100., 98.75, 99.], "body_ratio"),
    ([100., 100., 98., 99.], "close_location"),
    ([98.75, 100., 98.75, 99.], "direction"),
    ([99., 99., 99., 99.], "zero_range"),
])
def test_confirmation_failure_reasons_symmetric(side, bad, reason):
    raw = bars()
    raw.iloc[30:32, :4] = [SHORT_REJECTION, bad]
    mirror(raw, side)
    _, _, _, _, events = replay(raw)
    check = next(row for row in events if row["event"] == "confirmation_check")
    assert check["direction"] == side
    assert reason in json.loads(check["failures_json"])
    assert not check["confirmed"]


@pytest.mark.parametrize("bad,attempt", [([100., 100.25, 99.75, 99.75], False),
                                          ([100., 100.5, 99.75, 100.], True)])
def test_rejection_requires_both_breakout_and_return(bad, attempt):
    raw = bars()
    raw.iloc[30, :4] = bad
    _, trades, _, _, events = replay(raw)
    observed = [row for row in events if row["event"] == "breakout_attempt"]
    assert bool(observed) == attempt
    assert not trades and all(not row["failure_ok"] for row in observed)


@pytest.mark.parametrize("side", [-1, 1])
def test_stop_uses_confirmation_adverse_extreme(side):
    raw = scenario()
    raw.iloc[31, :4] = [100.5, 101., 98.5, 99.]
    mirror(raw, side)
    _, trades, *_ = replay(raw)
    assert trades[0]["stop"] == 100 - 1.5 * side


@pytest.mark.parametrize("side", [-1, 1])
def test_structural_stop_includes_intermediate_bar_and_excludes_fill_bar(side):
    raw = scenario(confirmation_minute=2)
    raw.iloc[31, :4] = [100., 102.5, 99.5, 100.25]
    raw.iloc[33, :4] = [98.75, 104., 98.25, 100.25]
    mirror(raw, side)

    signals, trades, _, _, events = replay(raw, slippage=1)

    signal, = signals
    trade, = trades
    assert signal["confirmation_number"] == 2
    assert signal["stop"] == 100 - 3 * side
    assert signal["estimated_risk_points"] == 4.25
    assert trade["entry"] == 100 + 1.5 * side
    assert trade["initial_risk_points"] == 4.5
    assert trade["entry_utc"] == START + 33 * M
    assert trade["reason"] == "stop" and trade["exit_utc"] == START + 34 * M
    assert trade["exit"] == 100 - 3.25 * side
    protection, = [event for event in events if event["event"] == "stop_activated"]
    assert protection["timestamp_utc"] == trade["entry_utc"]
    assert protection["stop"] == trade["stop"] == trade["active_stop_at_exit"]


@pytest.mark.parametrize("side", [-1, 1])
def test_level_stop_is_anchored_to_frozen_edge_and_recalculates_r(side):
    from quant_trading.research import mes_var_level_stop

    raw = scenario()
    raw.iloc[31, :4] = [100.5, 101., 98.5, 99.]
    raw.iloc[32, :4] = [99., 100., 97.5, 98.]
    raw.iloc[33, :4] = [98., 99., 97.5, 98.75]
    mirror(raw, side)
    baseline, original, *_ = replay(raw)
    signals, trades, *_ = replay(raw, factory=mes_var_level_stop.PolicyFactory())
    assert signals[0]["signal_utc"] == baseline[0]["signal_utc"]
    assert signals[0]["reference_level"] == baseline[0]["reference_level"] == 100
    assert original[0]["initial_risk_points"] == 2.5
    trade, = trades
    assert trade["stop"] == 100 - .5 * side
    assert trade["initial_risk_points"] == 1.5
    assert trade["trailing_activated_utc"] == START + 33 * M
    assert trade["reason"] == "trailing_stop"


@pytest.mark.parametrize("side", [-1, 1])
def test_first_confirmation_expires_and_allows_a_fresh_setup(side):
    from quant_trading.research.mes_var_experiments import PolicyFactory

    raw = scenario(confirmation_minute=2)
    raw.iloc[40:43, :4] = [SHORT_REJECTION, SHORT_CONFIRM, [99., 99.5, 98.5, 99.]]
    mirror(raw, side)
    original, *_ = replay(raw)
    signals, trades, _, _, events = replay(raw, factory=PolicyFactory("A"))
    first, = original
    signal, = signals
    assert first["confirmation_number"] == 2
    assert signal["confirmation_number"] == 1
    assert signal["rejection_bar_utc"] == START + 40 * M
    assert trades[0]["entry_utc"] == START + 42 * M
    rejected, = [row for row in events if row["setup_id"] == first["setup_id"] and row["event"] == "setup_cancelled"]
    assert rejected["reason"] == "confirmation_expired" and rejected["timestamp_utc"] == START + 32 * M


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("risk,status", [(5., "entry_cost_risk"), (5.25, "authorized"), (6.25, "entry_risk")])
def test_cost_risk_filter_uses_estimated_risk_and_round_trip_cost(side, risk, status):
    from quant_trading.research.mes_var_experiments import PolicyFactory

    counts = Counter()
    policy = PolicyFactory("B")(bars(), START, IDENTITY, counts)
    estimated = 100 + side * .50
    signal = dict(setup_id="b", direction=side, signal_utc=START + 32 * M, signal_close=100,
                  stop=estimated - side * risk)
    assert policy.request(signal, mes_orb.Assumptions(.75, 2)) == status
    assert signal["estimated_risk_points"] == risk
    assert ("order_utc" in signal) == (status == "authorized")
    assert counts["pre_order_cost_rejections"] == int(status == "entry_cost_risk")
    assert counts["pre_order_risk_rejections"] == int(status == "entry_risk")


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("outcome", ["time_exit", "continued", "invalidation", "gap"])
def test_continuation_at_five_completed_minutes_respects_protection(side, outcome):
    from quant_trading.research.mes_var_experiments import NO_CONTINUATION, PolicyFactory

    raw = scenario()
    raw.iloc[32:37, :4] = [99., 99.25, 98.75, 99.]
    raw.iloc[37, :4] = [99.25, 99.25, 98.25, 99.]
    if outcome == "continued":
        raw.iloc[36, raw.columns.get_loc("low")] = 98.50
    elif outcome == "invalidation":
        raw.iloc[36, :4] = [99., 100.50, 98.75, 100.25]
    elif outcome == "gap":
        raw.iloc[37, :4] = [101.25, 102., 101.25, 101.75]
    mirror(raw, side)

    _, trades, _, _, events = replay(raw, factory=PolicyFactory("C"))
    trade, = trades
    if outcome == "continued":
        assert trade["reason"] != NO_CONTINUATION
        assert trade["exit_utc"] > START + 37 * M
    else:
        assert trade["exit_utc"] == START + 37 * M
    if outcome == "time_exit":
        assert trade["reason"] == NO_CONTINUATION
        assert trade["exit"] == 100 + .75 * side
    elif outcome == "gap":
        assert trade["reason"] == "stop" and trade["exit_request_reason"] == NO_CONTINUATION
        assert trade["exit"] == 100 - 1.25 * side
    elif outcome == "invalidation":
        assert trade["reason"] == ("VAH_INVALIDATION" if side == -1 else "VAL_INVALIDATION")
    checks = [row for row in events if row["event"] == "continuation_check"]
    if outcome == "invalidation":
        assert not checks
    else:
        check, = checks
        assert check["timestamp_utc"] == START + 37 * M
        assert check["exit_triggered"] == (outcome != "continued")


def test_ambiguous_and_expired_setups_cannot_signal():
    raw = bars()
    raw.iloc[:30, :4] = [100., 101., 99., 100.]
    policy = mes_var.PolicyFactory()(raw, START, IDENTITY, Counter())
    at = START + 30 * M
    profile = policy.profile.at(at)
    assert profile["vah"] > profile["val"]
    both = as_bar([100, profile["vah"] + .5, profile["val"] - .5,
                   (profile["val"] + profile["vah"]) / 2])
    assert policy.observe(at + M, both) is None
    assert policy.events[-1]["event"] == "ambiguous_rejection"
    assert policy.active is None
    raw = scenario(confirmation_minute=3)
    signals, _, _, _, events = replay(raw)
    assert not signals
    assert any(row.get("reason") == "confirmation_expired" for row in events)


def test_gap_cancels_confirmation_and_stale_profile():
    raw = scenario(confirmation_minute=2).drop(START + 31 * M)
    signals, trades, _, _, events = replay(raw)
    assert not signals and not trades
    assert any(row.get("reason") == "missing_confirmation_minute" for row in events)


def test_missing_fill_bar_cancels_order_without_sliding_to_later_open():
    raw = scenario().drop(START + 32 * M)
    signals, trades, _, _, events = replay(raw)
    assert signals[0]["status"] == "missing_entry_bar"
    assert not trades
    assert sum(row["event"] == "entry_cancelled" for row in events) == 1


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("risk,allow", [(.75, False), (1., True), (6., True), (6.25, False)])
def test_pre_order_risk_from_close_and_not_from_open(side, risk, allow):
    policy = mes_var.PolicyFactory()(bars(), START, IDENTITY, Counter())
    estimated_entry = 100 + side * mes_orb.TICK
    signal = dict(setup_id="s", direction=side, signal_utc=START + 32 * M, signal_close=100.,
                  stop=estimated_entry - side * risk)
    assert (policy.request(signal, mes_orb.Assumptions(.75, 1)) == "authorized") == allow
    assert signal["estimated_entry"] == estimated_entry
    assert signal["estimated_risk_points"] == risk
    assert ("order_utc" in signal) == allow


@pytest.mark.parametrize("opening,bound", [(94.75, "above_max"), (100.25, "below_min")])
def test_filled_risk_breach_closed_at_next_open(opening, bound):
    raw = scenario()
    raw.iloc[32, :4] = [opening, opening, opening, opening]
    raw.iloc[33, :4] = [100., 104., 95., 96.]
    signals, trades, _, _, events = replay(raw)
    trade, = trades
    assert signals[0]["status"] == "filled" and trade["risk_breach"]
    assert trade["estimated_risk_points"] == 2
    assert trade["reason"] == mes_var.EMERGENCY and trade["exit_utc"] == START + 33 * M
    assert trade["exit"] == 100
    assert any(row["event"] == "risk_breach" and row["reason"] == bound for row in events)


@pytest.mark.parametrize("side", [-1, 1])
def test_stop_gap_with_slippage_has_priority_over_pending_risk_emergency(side):
    raw = scenario()
    raw.iloc[32, :4] = [95., 95.5, 94.75, 95.25]
    raw.iloc[33, :4] = [102., 103., 101.5, 102.5]
    mirror(raw, side)

    signals, trades, _, _, _ = replay(raw, slippage=2)

    signal, = signals
    trade, = trades
    assert signal["status"] == "filled" and signal["estimated_risk_points"] == 2.5
    assert trade["initial_risk_points"] == 6.5 and trade["risk_breach"]
    assert trade["exit_request_reason"] == mes_var.EMERGENCY
    assert trade["exit_utc"] == START + 33 * M and trade["reason"] == "stop"
    assert trade["stop"] == trade["active_stop_at_exit"] == 100 - side
    assert trade["exit"] == 100 - 2.5 * side
    assert trade["slippage_usd"] == 5 and trade["net_usd"] == -41.5


def test_stop_active_on_fill_and_beats_intraminute_invalidation():
    raw = scenario()
    raw.iloc[32, :4] = [99., 102., 95., 101.5]
    _, trades, _, _, events = replay(raw, 1)
    trade, = trades
    assert trade["reason"] == "stop" and trade["exit"] == 101.25
    assert trade["entry"] == 98.75 and trade["effective_risk_points"] == 2.25
    assert trade["mfe_points"] == 0
    assert not any(row["event"] == "exit_requested" for row in events)
    assert trade["fees_usd"] == 1.5 and trade["slippage_usd"] == 2.5
    assert trade["net_usd"] == trade["gross_usd"] - 1.5


@pytest.mark.parametrize("side,reason", [(-1, "VAH_INVALIDATION"), (1, "VAL_INVALIDATION")])
@pytest.mark.parametrize("gap", [False, True])
def test_strict_invalidation_and_protected_next_open(side, reason, gap):
    raw = scenario()
    raw.iloc[33, :4] = [99., 100., 99., 100.]
    raw.iloc[34, :4] = [100., 100.5, 99.75, 100.25]
    opening = 101.5 if gap else 100.5
    raw.iloc[35, :4] = [opening, 103., 98., 101.]
    mirror(raw, side)
    _, trades, _, _, _ = replay(raw)
    trade, = trades
    assert trade["exit_request_reason"] == reason
    assert trade["exit_request_utc"] == trade["exit_utc"] == START + 35 * M
    assert trade["reason"] == ("stop" if gap else reason)
    assert trade["exit"] == 100 - side * (opening - 100)


@pytest.mark.parametrize("side", [-1, 1])
def test_trailing_at_one_r_is_effective_on_following_bar(side):
    raw = scenario()
    raw.iloc[32, :4] = [99., 100.5, 97.25, 98.]
    raw.iloc[33, :4] = [98., 100.5, 97., 98.]
    raw.iloc[34, :4] = [98., 99.5, 97.5, 99.]
    mirror(raw, side)
    _, trades, _, _, _ = replay(raw)
    trade, = trades
    assert trade["trailing_activated_utc"] == START + 34 * M
    assert trade["reason"] == "trailing_stop" and trade["exit_utc"] == START + 35 * M
    assert trade["exit"] == 100 + 1.5 * side
    assert trade["mfe_points"] == 2


@pytest.mark.parametrize("side", [-1, 1])
def test_trailing_can_only_move_in_protective_direction(side):
    raw = scenario()
    raw.iloc[32, :4] = [99., 100.5, 97., 97.5]
    raw.iloc[33, :4] = [97.5, 98., 96., 97.]
    raw.iloc[34, :4] = [97., 97.25, 96.5, 97.]
    raw.iloc[35, :4] = [97., 98., 97., 97.5]
    mirror(raw, side)
    _, trades, *_ = replay(raw)
    updates = json.loads(trades[0]["stop_updates_json"])
    assert len(updates) == 2
    assert side * (updates[1]["stop"] - updates[0]["stop"]) > 0


def test_at_most_one_trade_and_flat_at_noon():
    raw = scenario()
    raw.iloc[60:62, :4] = [SHORT_REJECTION, SHORT_CONFIRM]
    _, trades, equity, cash, events = replay(raw)
    trade, = trades
    assert trade["reason"] == "session_close" and trade["exit_utc"] == START + 150 * M
    assert sum(row["event"] == "entry_order" for row in events) == 1
    assert equity[-1]["equity_usd"] == cash == 100000 + trade["net_usd"]


def test_no_decision_changes_when_future_bar_is_replaced():
    raw = scenario()
    later = raw.copy()
    later.iloc[40:, :4] = [140., 141., 139., 140.]
    assert replay(raw)[0] == replay(later)[0]


def test_reserved_period_rejected_before_snapshot_access(tmp_path):
    from quant_trading.research.run_mes_var import run

    with pytest.raises(ValueError, match="2026"):
        list(run("2026-01-01", "2026-01-03", tmp_path / "missing", tmp_path, None, period="reserved"))


@pytest.mark.parametrize("side", [-1, 1])
def test_confirmation_includes_exact_body_and_close_boundaries(side):
    raw = scenario()
    raw.iloc[31, :4] = [100., 100.75, 98.25, 99.]
    mirror(raw, side)
    signals, *_ = replay(raw)
    assert signals[0]["status"] == "filled"


@pytest.mark.parametrize("rejection_minute,should_fill", [(118, True), (119, False)])
def test_entry_cutoff_includes_exact_open_but_never_a_later_one(rejection_minute, should_fill):
    raw = bars()
    raw.iloc[rejection_minute:rejection_minute + 3, :4] = [
        SHORT_REJECTION, SHORT_CONFIRM, [99., 99.5, 98.5, 99.],
    ]
    _, trades, *_ = replay(raw)
    assert bool(trades) == should_fill
    if should_fill:
        assert trades[0]["entry_utc"] == START + 120 * M


@pytest.fixture
def synthetic_run(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from quant_trading.research import run_mes_var
    from quant_trading.research.catalog import Catalog

    minutes = scenario()
    minutes.iloc[30, :4] = [100., 100.5, 100., 100.]
    minutes.iloc[31:34, :4] = [SHORT_REJECTION, SHORT_CONFIRM, [99., 99.5, 98.5, 99.]]
    raw = full_input(minutes)
    monkeypatch.setattr(run_mes_var.databento_mes, "load_mes_bars", lambda *args, **kwargs: raw)
    catalog = Catalog(tmp_path / "catalog.sqlite3")
    dataset = tmp_path / "snapshot"
    dataset.mkdir()
    query = dict(dataset="GLBX.MDP3", schema="ohlcv-1m", symbols=["MES.n.0"],
                 start=(START - 2 * 1440 * M).value, end=(START + 2 * 1440 * M).value)
    (dataset / "quality.json").write_text(json.dumps({"inventory": {"query": query}, "price_adjustment": "none"}))
    first = next(run_mes_var.run("2024-10-07", "2024-10-08", dataset, tmp_path / "first", catalog,
                                period="integration", ticks=(2,)))
    return catalog, dataset, first, raw


def test_run_publishes_and_reproduces_synthetic_artifacts_without_duplicate_catalog_run(synthetic_run, tmp_path):
    from quant_trading.research import run_mes_var
    from quant_trading.research.catalog import file_hash

    catalog, dataset, first, _ = synthetic_run
    second = next(run_mes_var.run("2024-10-07", "2024-10-08", dataset, tmp_path / "replay", catalog,
                                 period="integration", ticks=(2,)))
    assert first.name == second.name
    first_hashes = {file.name: file_hash(file) for file in first.iterdir()}
    assert first_hashes == {file.name: file_hash(file) for file in second.iterdir()}
    experiment, = catalog.experiments()
    run, = catalog.runs()
    assert experiment["name"] == "MES-VAR-001" and experiment["state"] == "EXPLORATORY"
    assert run["id"] == first.name and run["metrics"]["trades"] == 1
    assert run["artifact_dir"] == first
    assert set(run_mes_var.EXTRA).issubset(first_hashes)


def test_level_stop_runner_registers_a_distinct_child_with_the_same_dataset(synthetic_run, tmp_path):
    from quant_trading.research import mes_var_level_stop, run_mes_var
    from quant_trading.research.catalog import file_hash

    catalog, dataset, first, _ = synthetic_run
    hashes = {file.name: file_hash(file) for file in first.iterdir()}
    second = next(run_mes_var.run("2024-10-07", "2024-10-08", dataset, tmp_path / "level", catalog,
                                 period="integration", ticks=(2,), level_stop=True))
    assert first.name != second.name
    experiments = {item["name"]: item for item in catalog.experiments()}
    assert experiments[mes_var_level_stop.STRATEGY]["related_id"] == experiments[mes_var.STRATEGY]["id"]
    runs = {item["name"]: item["config"] for item in catalog.runs()}
    assert runs[mes_var_level_stop.STRATEGY]["dataset"] == runs[mes_var.STRATEGY]["dataset"]
    assert runs[mes_var_level_stop.STRATEGY]["strategy_version"] == "1.1.0"
    assert {file.name: file_hash(file) for file in first.iterdir()} == hashes


def test_ablations_register_independent_runs_and_pair_the_original_session(synthetic_run, tmp_path):
    from quant_trading.research import mes_var_experiments, run_mes_var
    from quant_trading.research.catalog import file_hash

    catalog, dataset, original, _ = synthetic_run
    control, = catalog.runs()
    fingerprints = {file.name: file_hash(file) for file in original.iterdir()}
    for arm in mes_var_experiments.VARIANTS:
        replay = next(run_mes_var.run("2024-10-07", "2024-10-08", dataset, tmp_path / arm, catalog,
                                      period="integration", ticks=(2,), variant=arm, controls={2: control}))
        assert (replay / "paired_sessions.csv").is_file()
        run = next(row for row in catalog.runs() if row["id"] == replay.name)
        assert run["metrics"]["paired_comparison"]["eligible_sessions"] == 1
        assert run["config"]["control_run_id"] == original.name
    assert len(catalog.runs()) == 4
    assert {file.name: file_hash(file) for file in original.iterdir()} == fingerprints


def test_dashboard_can_show_var_trade_and_discarded_setup(synthetic_run, monkeypatch):
    pytest.importorskip("plotly")
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    from quant_trading.research import dashboard_data

    catalog, _, _, raw = synthetic_run
    raw = raw.copy()
    raw.loc[raw.bar_start_utc.eq(START + 29 * M), ["high", "close"]] = 100.25
    monkeypatch.setenv("QUANT_CATALOG", str(catalog.path))
    monkeypatch.setattr(dashboard_data, "load_mes_bars",
                        lambda start, end, **kwargs: raw.loc[raw.bar_start_utc.between(start, end, inclusive="left")])
    app = app_test.from_file(str(Path(__file__).resolve().parents[1] / "scripts/research_dashboard.py")).run()
    app.checkbox(key="positive_runs_only").uncheck().run()
    assert not app.exception and any("Embudo" in header.value for header in app.subheader)
    app.sidebar.radio[0].set_value("Velas").run()
    assert not app.exception and len(app.get("plotly_chart")) == 1
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    volume, = [trace for trace in spec["data"] if trace["type"] == "bar"]
    assert volume["xaxis"] == "x2" and volume["yaxis"] == "y2"
    assert spec["layout"]["xaxis"]["matches"] == "x2"
    assert set(volume["y"]) == {-8, 0, 8} and set(volume["customdata"]) == {8}
    next(radio for radio in app.radio if radio.label == "Ver").set_value("Setups descartados").run()
    assert not app.exception and not app.warning and len(app.get("plotly_chart")) == 1
    spec = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert any(trace["type"] == "bar" and trace["yaxis"] == "y2" for trace in spec["data"])
