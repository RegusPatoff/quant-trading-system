import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("zstandard")

from quant_trading.data.databento_mes import import_batch, inspect_batch, load_mes_bars


def test_import_audit_and_filtered_read(tmp_path, monkeypatch):
    source = tmp_path / "original"
    source.mkdir()
    destination = tmp_path / "parquet"
    metadata = {
        "query": {
            "dataset": "GLBX.MDP3", "symbols": ["MES.n.0"], "stype_in": "continuous",
            "schema": "ohlcv-1m", "encoding": "csv", "compression": "zstd",
            "start": pd.Timestamp("2024-10-01", tz="UTC").value,
            "end": pd.Timestamp("2024-12-01", tz="UTC").value,
        },
        "customizations": {"pretty_px": True, "pretty_ts": True},
    }
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    columns = ["ts_event", "open", "high", "low", "close", "volume", "instrument_id", "symbol"]
    rows = [
        ("2024-10-07T14:01:00Z", 5800, 5801, 5802, 5800, -1, 100, "MESZ4"),
        ("2024-10-07T14:00:00Z", 5800, 5801, 5799, 5800, 10, 100, "MESZ4"),
        ("2024-10-07T14:01:00Z", 5800, 5801, 5802, 5800, -1, 100, "MESZ4"),
    ]
    pd.DataFrame(rows, columns=columns).to_csv(source / "not-a-date.csv.zst", index=False)
    rows = [("2024-11-04T14:00:00Z", 5800, 5801, 5799, 5800, 0, 200, "MESH5")]
    pd.DataFrame(rows, columns=columns).to_csv(source / "second.csv.zst", index=False)
    assert len(inspect_batch(source)["csv_headers"]) == 2

    report = import_batch(source, destination)
    assert report["rows"] == 4
    assert report["duplicate_timestamp_rows_beyond_first"] == 1
    assert report["invalid_prices"] == 2
    assert report["negative_volume"] == 2
    assert report["zero_volume"] == 1
    assert len(report["rollovers"]) == 1
    assert import_batch(source, destination)["rows"] == 4
    assert len(list(destination.rglob("*.parquet"))) == 2

    monkeypatch.setenv("MES_PARQUET_DIR", str(destination))
    october = load_mes_bars("2024-10-07T10:00-04:00", "2024-10-07T14:01Z")
    assert len(october) == 1
    assert october.iloc[0]["bar_start_ny"].hour == 10
    assert october.iloc[0]["contract_symbol"] == "MESZ4"
    assert october.iloc[0]["instrument_id"] == 100
    bars = load_mes_bars("2024-10-01", "2024-12-01", "Europe/Madrid")
    assert bars["ts_event"].is_monotonic_increasing
    assert bars.iloc[-1]["bar_start_ny"].hour == 9
    assert bars.iloc[-1]["bar_start_local"].hour == 15
    assert (bars["bar_end_utc"] - bars["bar_start_utc"]).eq(pd.Timedelta(minutes=1)).all()
    assert bars["contract_changed"].fillna(False).tolist() == [False, False, False, True]
    with pytest.raises(ValueError, match="earlier"):
        load_mes_bars("2024-10-01", "2024-10-01")
