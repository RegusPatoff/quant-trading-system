import json

import pandas as pd
import pytest

from quant_trading.research import dashboard_data, run_mes_common_exits as common
from quant_trading.research.catalog import file_hash


def test_continuous_drawdown_carries_previous_peak_between_periods():
    rows = [{"net_profit_usd": 2.}, {"net_profit_usd": -2.}]
    curves = [pd.DataFrame({"equity_usd": [100., 110., 102.]}),
              pd.DataFrame({"equity_usd": [100., 95., 98.]})]
    assert common.combine_periods(rows, curves) == (0., 13.)


def test_common_exit_signature_ignores_schedule_variants_but_keeps_non_time_filters():
    source = {"name": "SOURCE", "config": {"model_id": "model-id"}}
    rules = {"max_entries_per_session": 2, "max_concurrent_positions": 1,
             "risk_points": [2, 12], "confidence_threshold": .65}
    full = {"config": {"rules": rules, "assumptions": {"contracts": 2}}}
    reduced = {"config": {"rules": rules | {"risk_points": [2, 12.], "entry_filter": "morning"},
                          "assumptions": {"contracts": 2}}}
    assert common.signature(full, source) == common.signature(reduced, source)
    reduced["config"]["rules"]["entry_filter"] = "with_vwap"
    assert common.signature(full, source) != common.signature(reduced, source)


def test_chart_reference_can_use_another_artifact_directory_but_is_verified(tmp_path):
    original = tmp_path / "original" / "runs" / "A" / "source"
    replay = tmp_path / "comparison" / "runs" / "B" / "variant"
    original.mkdir(parents=True)
    replay.mkdir(parents=True)
    chart = original / "indicator.csv"
    chart.write_text("available_utc,bar_open_utc\n2024-01-02T15:05:00Z,2024-01-02T15:00:00Z\n", encoding="utf-8")
    manifest = original / "run_manifest.json"
    manifest.write_text(json.dumps({"run_id": "source", "sha256": {"indicator.csv": file_hash(chart)}}),
                        encoding="utf-8")
    run = {"artifact_dir": replay, "id": "variant", "config": {"indicator_source": {
        "run_id": "source", "directory": original.relative_to(tmp_path).as_posix(),
        "manifest_sha256": file_hash(manifest),
    }}}
    assert dashboard_data.read_macd_indicator(run).available_utc.iloc[0] == pd.Timestamp("2024-01-02T15:05:00Z")
    chart.write_text("modified", encoding="utf-8")
    with pytest.raises(ValueError, match="difiere"):
        dashboard_data.read_macd_indicator(run)
