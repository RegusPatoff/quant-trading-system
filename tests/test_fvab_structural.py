from collections import Counter
import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from quant_trading.research.fvab_structural import PolicyFactory, RoomFilter
from quant_trading.research import fvab_structural
from quant_trading.research.catalog import file_hash
from quant_trading.research.mes_fvab_002 import Snapshot
from quant_trading.research.mes_orb import Assumptions

STAMP = pd.Timestamp("2024-01-04T16:00Z")


def signal(direction=-1, close=100, stop=None):
    return dict(direction=direction, signal_close=close, signal_utc=STAMP,
                breakout_utc=STAMP - pd.Timedelta(minutes=10),
                stop=stop if stop is not None else close - direction * 4)


def profile(poc, *, source="PREVIOUS", vah=115, val=85, stamp=STAMP):
    return Snapshot(source, stamp, vah, val, poc)


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("source", ["PREVIOUS", "CURRENT"])
@pytest.mark.parametrize("position,proximity", [(.25, True), (.50, False)])
def test_poc_proximity_is_absolute_and_strict(direction, source, position, proximity):
    poc = 100 - direction * position
    snapshots = {source: profile(poc, source=source)}
    result = RoomFilter().evaluate(signal(direction), snapshots.get("PREVIOUS"), snapshots.get("CURRENT"), 0)
    assert ("POC_PROXIMITY" in json.loads(result["gate_reasons_json"])) == proximity
    assert result[f"gate_{source.lower()}_poc_ticks"] == position / .25


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("distance,reason", [(3.75, "INSUFFICIENT_STRUCTURAL_ROOM"), (4, "authorized"), (4.25, "authorized")])
def test_ratio_integer_ticks_mirror_and_duplicate_obstacles(direction, distance, reason):
    price = 100 + direction * distance
    result = RoomFilter().evaluate(signal(direction), profile(price), profile(price, source="CURRENT"), 0)
    assert result["gate_primary"] == reason
    assert result["gate_risk_ticks"] == 16 and result["gate_distance_ticks"] == distance / .25
    assert result["structural_room_r"] == distance / 4
    assert json.loads(result["gate_obstacle_sources_json"]) == ["PREVIOUS_POC", "CURRENT_POC"]


def test_unverifiable_future_and_multiple_causes():
    gate = RoomFilter()
    result = gate.evaluate(signal(), profile(101, val=100), None, 0)
    assert result["gate_primary"] == "NO_VERIFIABLE_FAVORABLE_LEVEL"
    assert RoomFilter(require_favorable_level=False).evaluate(signal(), profile(101, val=100), None, 0)[
        "gate_primary"] == "authorized"
    with pytest.raises(ValueError, match="noncausal"):
        gate.evaluate(signal(), profile(96, stamp=STAMP + pd.Timedelta(minutes=1)), None, 0)
    blocked = gate.evaluate(signal(), profile(99.75), None, 0)
    assert json.loads(blocked["gate_reasons_json"]) == ["POC_PROXIMITY", "INSUFFICIENT_STRUCTURAL_ROOM"]


def test_estimate_is_fixed_before_open_and_original_risk_check_is_separate():
    start = STAMP - pd.Timedelta(minutes=20)
    bars = pd.DataFrame(dict(open=100., high=100., low=100., close=100., volume=1),
                        index=pd.date_range(start, periods=30, freq="min"))
    levels = dict(vah=105, val=85, poc=92, reference_date="2024-01-03")
    factory = PolicyFactory(2)
    policy = factory(bars, start, levels, Counter())
    draft = signal(stop=105) | {"reference_source": "PREVIOUS", "reference_level": 105}
    draft.update(policy.gate.evaluate(draft, policy.prior, None, 2))
    assert draft["gate_reference_price"] == 99.5
    original_decision = draft.copy()
    position, status = policy.authorize(draft, STAMP, 101, Assumptions(.75, 2))
    assert status == "filled" and position.entry == draft["gate_effective_fill"] == 100.5
    assert draft["gate_reference_price"] == original_decision["gate_reference_price"]
    assert draft["gate_distance_ticks"] == original_decision["gate_distance_ticks"]
    position, status = policy.authorize(original_decision, STAMP, 104, Assumptions(.75, 2))
    assert position is None and status == original_decision["execution_rejection"] == "entry_risk"
    blocked = signal() | policy.gate.evaluate(signal(), profile(99.5), None, 2)
    position, status = policy.authorize(blocked, STAMP, None, Assumptions(.75, 2))
    assert position is None and status == "POC_PROXIMITY" and "gate_effective_fill" not in blocked


def test_pairing_keeps_rejected_signal_replacement_and_zero_session(tmp_path, monkeypatch):
    identity = {"publisher_id": 1, "instrument_id": 42}
    original = signal() | identity | {
        "failure_utc": STAMP - pd.Timedelta(minutes=5), "failure_close": 101,
        "reference_source": "PREVIOUS", "reference_level": 102,
        "reference_profile_json": "{}", "setup_bars": 3,
    }
    second = original | {"signal_utc": STAMP + pd.Timedelta(minutes=10)}
    baseline_signals = pd.DataFrame([original])
    baseline_trades = pd.DataFrame([original | {
        "entry_utc": STAMP, "net_usd": -21.5, "gross_usd": -20, "fees_usd": 1.5, "slippage_usd": 0,
    }])
    signals = pd.DataFrame([
        original | {"gate_primary": "POC_PROXIMITY", "gate_reasons_json": '["POC_PROXIMITY"]'},
        second | {"gate_primary": "authorized", "gate_reasons_json": "[]"},
    ]).assign(execution_rejection=None)
    trades = pd.DataFrame([second | {"entry_utc": second["signal_utc"], "net_usd": -6.5}])
    sessions = [{"date": "2024-01-04", "issue": None}, {"date": "2024-01-05", "issue": None}]
    quality = tmp_path / "quality_report.json"
    quality.write_text(json.dumps({"sessions": sessions}))
    (tmp_path / "run_manifest.json").write_text(json.dumps({
        "run_id": "old", "sha256": {quality.name: file_hash(quality)},
    }))
    monkeypatch.setattr(fvab_structural, "read_table", lambda _, key, stamps:
                        baseline_signals if key == "signals.csv" else baseline_trades)
    daily, rejected, metrics = fvab_structural.compare(
        {"id": "old", "artifact_dir": tmp_path}, signals, trades, sessions, [],
    )
    assert list(daily.delta_pnl_usd) == [15, 0]
    assert metrics["mean_delta_usd_per_session"] == 7.5
    assert metrics["baseline_signal_rejection_rate"] == 1
    assert metrics["replacement_trades"] == 1 and metrics["replacement_net_usd"] == -6.5
    assert len(rejected) == 1 and list(signals.also_in_baseline) == [True, False]
