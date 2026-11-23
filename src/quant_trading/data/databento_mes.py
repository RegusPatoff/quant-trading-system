"""Ingest the local Databento MES continuous OHLCV-1m batch export."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


MINUTE = pd.Timedelta(minutes=1)
NY = "America/New_York"
PRICE = ["open", "high", "low", "close"]
REQUIRED = {"ts_event", "volume", *PRICE}
FORMAT_VERSION = 2


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read(path, **options):
    return pd.read_csv(path, compression="zstd", dtype="string", **options)


def inspect_batch(source: Path) -> dict:
    """Inventory compressed files and read their headers and batch metadata."""
    source = Path(source)
    files = sorted(source.rglob("*.csv.zst"))
    if not files:
        raise ValueError(f"No CSV.ZST files found in {source}")
    metadata = _json(source / "metadata.json")
    query = metadata["query"]
    expected = {
        "dataset": "GLBX.MDP3", "symbols": ["MES.n.0"], "stype_in": "continuous",
        "schema": "ohlcv-1m", "encoding": "csv", "compression": "zstd",
    }
    for key, value in expected.items():
        if query.get(key) != value:
            raise ValueError(f"Unexpected Databento query field: {key}")
    headers = {file.relative_to(source).as_posix(): list(_read(file, nrows=0)) for file in files}
    for name, columns in headers.items():
        if missing := REQUIRED.difference(columns):
            raise ValueError(f"{name}: missing required columns {sorted(missing)}")
    manifest_path = source / "manifest.json"
    manifest_files = []
    if manifest_path.is_file():
        for entry in _json(manifest_path)["files"]:
            manifest_files.append({key: entry[key] for key in ("filename", "size", "hash")})
    return {
        "query": query,
        "customizations": metadata["customizations"],
        "csv_headers": headers,
        "auxiliary_files": sorted(
            file.relative_to(source).as_posix() for file in source.rglob("*")
            if file.is_file() and file not in files
        ),
        "manifest_files": manifest_files,
    }


def _normalize(raw, pretty_px, pretty_ts):
    frame = raw.copy()
    frame["ts_event"] = pd.to_datetime(
        raw["ts_event"] if pretty_ts else pd.to_numeric(raw["ts_event"], errors="coerce"),
        utc=True, errors="coerce", **({"format": "ISO8601"} if pretty_ts else {"unit": "ns"}),
    ).astype("datetime64[ns, UTC]")
    frame["bar_start_utc"] = frame["ts_event"]
    frame["bar_end_utc"] = frame["ts_event"] + MINUTE
    for name in PRICE:
        frame[name] = pd.to_numeric(raw[name], errors="coerce").astype("float64")
        if not pretty_px:
            frame[name] /= 1_000_000_000
    for name in ("volume", "instrument_id", "publisher_id", "rtype"):
        if name in frame:
            # Preserve integer values exactly, including negative volumes for audit.
            integer_text = raw[name].where(raw[name].str.fullmatch(r"[+-]?\d+"))
            frame[name] = integer_text.astype("Int64")
    if "symbol" in raw:
        frame["contract_symbol"] = raw["symbol"].where(
            raw["symbol"].str.fullmatch(r"MES[HMUZ]\d{1,4}")
        )
    return frame.sort_values("ts_event", kind="stable", ignore_index=True)


def _quality(raw, frame):
    prices = frame[PRICE]
    invalid_prices = (
        ~np.isfinite(prices).all(axis=1) | prices.le(0).any(axis=1)
        | prices.mul(4).mod(1).ne(0).any(axis=1)
        | (prices["low"] > prices[["open", "close", "high"]].min(axis=1))
        | (prices["high"] < prices[["open", "close", "low"]].max(axis=1))
    )
    return {
        "source_nulls": raw.isna().sum().astype(int).to_dict(),
        "normalized_nulls": frame.isna().sum().astype(int).to_dict(),
        "invalid_prices": int(invalid_prices.sum()),
        "negative_volume": int(frame["volume"].lt(0).sum()),
        "zero_volume": int(frame["volume"].eq(0).sum()),
        "invalid_volume": int(frame["volume"].isna().sum()),
        "duplicate_timestamp_rows_beyond_first": int(frame["ts_event"].duplicated().sum()),
        "off_minute_rows": int(frame["ts_event"].ne(frame["ts_event"].dt.floor("min")).sum()),
    }


def _rollovers(frame, previous):
    identity = pd.Series(pd.NA, index=frame.index, dtype="string")
    if "instrument_id" in frame:
        identity = "id:" + frame["instrument_id"].astype("string")
    if "contract_symbol" in frame:
        identity = ("symbol:" + frame["contract_symbol"]).fillna(identity)
    prior = identity.shift()
    if not frame.empty:
        prior.iloc[0] = previous
    comparable = prior.notna() & identity.notna() & (
        prior.str.startswith("id:") == identity.str.startswith("id:")
    ).fillna(False)
    frame["contract_changed"] = identity.ne(prior).where(comparable).astype("boolean")
    events = [
        {"timestamp": str(frame.at[index, "ts_event"]), "from": prior[index], "to": identity[index]}
        for index in frame.index[frame["contract_changed"].fillna(False)]
    ]
    return events, (identity.iloc[-1] if not identity.empty else previous)


def _coverage(start, end, observed):
    minutes = pd.date_range(start, end, freq="min", inclusive="left")
    local = minutes.tz_convert(NY)
    weekday = local.day_of_week
    local_minute = local.hour * 60 + local.minute
    regular_halt = (weekday < 5) & (local_minute >= 975) & (local_minute < 990)
    expected = (
        ((weekday < 4) & (local.hour != 17))
        | ((weekday == 4) & (local.hour < 17))
        | ((weekday == 6) & (local.hour >= 18))
    ) & ~regular_halt
    absent = ~minutes.isin(observed)
    candidates = minutes[expected & absent]
    boundaries = np.flatnonzero(np.diff(candidates.asi8) != MINUTE.value) + 1
    gaps = [
        {"start_utc": str(run[0]), "end_utc_exclusive": str(run[-1] + MINUTE), "minutes": len(run)}
        for run in np.split(candidates, boundaries) if len(run) >= 5
    ]
    observed_days = set(pd.DatetimeIndex(observed).floor("D"))
    missing_days = minutes[absent].floor("D").unique().difference(observed_days)
    expected_days = set(minutes[expected].floor("D"))
    return {
        "absent_minutes_in_regular_closures": int((absent & ~expected).sum()),
        "absent_minutes_in_usual_session": len(candidates),
        "utc_dates_without_bars": [
            {"date": str(day.date()), "usual_session_on_date": day in expected_days}
            for day in missing_days
        ],
        "usual_session_gaps_at_least_5_minutes": gaps,
    }


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_batch(source: Path, destination: Path) -> dict:
    """Publish a complete immutable snapshot, or reuse a matching snapshot."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents:
        raise ValueError("Use a destination outside the original batch directory")
    if any((path / ".git").exists() for path in (destination, *destination.parents)):
        raise ValueError("Store the Parquet snapshot outside Git")
    inventory = inspect_batch(source)
    names = [*inventory["csv_headers"], *inventory["auxiliary_files"]]
    hashes = {name: _sha256(source / name) for name in names}
    manifest_files = inventory["manifest_files"]
    if manifest_files:
        declared = {entry["filename"]: entry for entry in manifest_files}
        actual_csvs = set(inventory["csv_headers"])
        if {name for name in declared if name.endswith(".csv.zst")} != actual_csvs:
            raise ValueError("The manifest and the local CSV inventory differ")
        for name, entry in declared.items():
            if (
                name not in hashes or entry["hash"] != f"sha256:{hashes[name]}"
                or entry["size"] != (source / name).stat().st_size
            ):
                raise ValueError(f"File missing or inconsistent with manifest: {name}")
    report_path = destination / "quality.json"
    if destination.exists():
        if report_path.is_file():
            report = _json(report_path)
            if (
                report["format_version"] == FORMAT_VERSION and report["source_sha256"] == hashes
                and all((destination / name).is_file() for name in report["partitions"])
            ):
                return report
        raise FileExistsError(f"Choose a new snapshot directory: {destination}")

    query, options = inventory["query"], inventory["customizations"]
    start, end = (pd.Timestamp(query[key], unit="ns", tz="UTC") for key in ("start", "end"))
    report = {
        "format_version": FORMAT_VERSION, "inventory": inventory, "source_sha256": hashes,
        "versions": {name: version(name) for name in ("pandas", "pyarrow", "zstandard", "numpy")},
        "partition_timezone": "UTC", "price_adjustment": "none",
        "coverage_model": "NY weekly schedule, 17:00–18:00 and 16:15–16:30 breaks; no holiday calendar",
        "manifest_files_verified": len(manifest_files),
        "csv_file_count": len(inventory["csv_headers"]), "rows": 0,
        "partitions": [], "files": {}, "rollovers": [], "reference_week": {},
    }
    counts, nulls, raw_nulls, years, symbols = (Counter() for _ in range(5))
    timestamps = []
    previous = pd.NA
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".mes-") as temporary:
        snapshot = Path(temporary) / "snapshot"
        snapshot.mkdir()
        # Order the monthly exports by their first data row, then sort every file.
        first_rows = {
            name: _normalize(_read(source / name, nrows=1), options["pretty_px"], options["pretty_ts"])
            ["ts_event"].min()
            for name in inventory["csv_headers"]
        }
        for name in sorted(first_rows, key=lambda item: (pd.isna(first_rows[item]), first_rows[item])):
            raw = _read(source / name)
            frame = _normalize(raw, options["pretty_px"], options["pretty_ts"])
            quality = _quality(raw, frame)
            report["files"][name] = quality | {"rows": len(frame)}
            raw_nulls.update(quality["source_nulls"])
            nulls.update(quality["normalized_nulls"])
            counts.update({key: value for key, value in quality.items() if isinstance(value, int)})
            if frame.empty:
                continue
            stamps = frame["ts_event"]
            if stamps.isna().any() or (stamps < start).any() or (stamps >= end).any():
                raise ValueError(f"{name}: invalid or out-of-range timestamp; snapshot not published")
            if timestamps and stamps.iloc[0] <= timestamps[-1][-1]:
                raise ValueError(f"{name}: overlapping source files; snapshot not published")
            timestamps.append(pd.DatetimeIndex(stamps))
            changes, previous = _rollovers(frame, previous)
            report["rollovers"].extend(changes)
            report["rows"] += len(frame)
            years.update(stamps.dt.year.value_counts().to_dict())
            if "symbol" in frame:
                symbols.update(frame["symbol"].value_counts().to_dict())
            for (year, month), group in frame.groupby([stamps.dt.year, stamps.dt.month]):
                directory = snapshot / f"year={year:04d}" / f"month={month:02d}"
                directory.mkdir(parents=True, exist_ok=True)
                file = directory / f"part-{len(report['partitions']):03d}.parquet"
                group.to_parquet(file, index=False, compression="zstd")
                report["partitions"].append(file.relative_to(snapshot).as_posix())
        if not timestamps:
            raise ValueError("The batch contains no bars")
        observed = timestamps[0].append(timestamps[1:])
        report.update(
            first_timestamp_utc=str(observed.min()), last_timestamp_utc=str(observed.max()),
            bars_per_year={str(year): count for year, count in sorted(years.items())},
            source_symbols=dict(symbols),
            unresolved_contract_rows=nulls.get("contract_symbol", report["rows"]),
            normalized_nulls=dict(nulls), source_nulls=dict(raw_nulls), **counts,
        )
        report["coverage"] = _coverage(start, end, observed)
        if (source / "condition.json").is_file():
            conditions = _json(source / "condition.json")
            report["provider_daily_conditions"] = dict(Counter(
                item["condition"] for item in conditions
            ))
            report["provider_non_available_dates"] = [
                {"date": item["date"], "condition": item["condition"]}
                for item in conditions if item["condition"] != "available"
            ]
        week = load_mes_bars("2024-10-07", "2024-10-12", NY, directory=snapshot)
        report["reference_week"] = {
            "rows": len(week), "first_utc": str(week["bar_start_utc"].min()),
            "last_utc": str(week["bar_start_utc"].max()),
            "min_low": float(week["low"].min()) if len(week) else None,
            "max_high": float(week["high"].max()) if len(week) else None,
            "instrument_ids": sorted(int(item) for item in week.get("instrument_id", pd.Series()).dropna().unique()),
            "contract_symbols": sorted(week.get("contract_symbol", pd.Series()).dropna().unique()),
            "all_bars_one_minute": bool(len(week) and
                (week["bar_end_utc"] - week["bar_start_utc"]).eq(MINUTE).all()),
        }
        (snapshot / "quality.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        snapshot.rename(destination)
    return report


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("Invalid interval bound")
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def load_mes_bars(start, end, timezone="UTC", *, directory=None) -> pd.DataFrame:
    """Load UTC bar starts in [start, end); naive bounds mean UTC."""
    root = directory or os.environ.get("MES_PARQUET_DIR")
    if not root:
        raise ValueError("Set MES_PARQUET_DIR or pass directory")
    left, right = _utc(start), _utc(end)
    if left >= right:
        raise ValueError("start must be earlier than end")
    dataset = ds.dataset(root, format="parquet", partitioning="hive", exclude_invalid_files=True)
    year, month = ds.field("year"), ds.field("month")
    months = ((year > left.year) | ((year == left.year) & (month >= left.month))) & (
        (year < right.year) | ((year == right.year) & (month <= right.month))
    )
    stamp = ds.field("bar_start_utc")
    frame = dataset.to_table(
        columns=[name for name in dataset.schema.names if name not in {"year", "month"}],
        filter=months & (stamp >= left) & (stamp < right),
    ).to_pandas()
    frame = frame.sort_values("bar_start_utc", kind="stable", ignore_index=True)
    frame["bar_start_ny"] = frame["bar_start_utc"].dt.tz_convert(NY)
    frame["bar_end_ny"] = frame["bar_end_utc"].dt.tz_convert(NY)
    if timezone not in ("UTC", NY):
        frame["bar_start_local"] = frame["bar_start_utc"].dt.tz_convert(timezone)
        frame["bar_end_local"] = frame["bar_end_utc"].dt.tz_convert(timezone)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("inspect", "import"):
        action = commands.add_parser(command)
        action.add_argument("source", type=Path)
        if command == "import":
            action.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        print(json.dumps(inspect_batch(args.source), indent=2))
    else:
        report = import_batch(args.source, args.destination)
        print(f"{report['rows']:,} bars. Report: {args.destination / 'quality.json'}")


if __name__ == "__main__":
    main()
