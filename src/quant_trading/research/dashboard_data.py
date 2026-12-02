"""Read-only data adapters for the experiment dashboard."""

import json
import os
from pathlib import Path

import pandas as pd

from quant_trading.data.databento_mes import load_mes_bars
from quant_trading.research.catalog import ARTIFACTS, file_hash
from quant_trading.research import mes_macd_mtf, mes_ml_classifier

NY = "America/New_York"


def read_table(run, name, timestamps):
    directory = run["artifact_dir"]
    if not directory or name not in ARTIFACTS:
        raise ValueError("El run no tiene ese artefacto")
    path = directory / name
    if not path.is_file():
        raise ValueError(f"Falta {name}")
    if file_hash(path) != run["fingerprints"].get(name):
        raise ValueError(f"{name} difiere del original registrado")
    frame = pd.read_csv(path)
    for column in timestamps:
        frame[column] = pd.to_datetime(frame[column], utc=True, format="mixed")
    return frame


def read_run_events(run):
    folder = run["artifact_dir"]
    manifest = json.loads((folder / "run_manifest.json").read_bytes())
    path = folder / "events.csv"
    if manifest["run_id"] != run["id"] or file_hash(path) != manifest["sha256"]["events.csv"]:
        raise ValueError("El archivo de eventos difiere del manifiesto")
    events = pd.read_csv(path)
    events["timestamp_utc"] = pd.to_datetime(events["timestamp_utc"], utc=True, format="mixed")
    return events


def read_macd_indicator(run):
    folder = run["artifact_dir"]
    identifier = run["id"]
    reference = run.get("config", {}).get("indicator_source")
    if reference:
        root = folder.resolve().parents[3]
        folder = (root / reference["directory"]).resolve()
        identifier = reference["run_id"]
        if not folder.is_relative_to(root) or file_hash(folder / "run_manifest.json") != reference["manifest_sha256"]:
            raise ValueError("La referencia al gráfico archivado difiere del manifiesto")
    manifest = json.loads((folder / "run_manifest.json").read_bytes())
    path = folder / "indicator.csv"
    if manifest["run_id"] != identifier or file_hash(path) != manifest["sha256"]["indicator.csv"]:
        raise ValueError("El archivo MACD difiere del manifiesto")
    indicator = pd.read_csv(path)
    for col in ("available_utc", "bar_open_utc"):
        indicator[col] = pd.to_datetime(indicator[col], utc=True, format="mixed")
    return indicator


def read_ml_training_predictions(run):
    """Read the training observations linked to a completed validation run."""
    config = run["config"]
    model_id = config["model_id"]
    if len(model_id) != 64 or any(c not in "0123456789abcdef" for c in model_id):
        raise ValueError("Identificador de entrenamiento no válido")
    directory = Path(run["artifact_dir"]).resolve().parents[2] / "models" / model_id
    manifest_path = directory / "manifest.json"
    if file_hash(manifest_path) != config["training_manifest_sha256"]:
        raise ValueError("El entrenamiento difiere del manifiesto registrado")
    manifest = json.loads(manifest_path.read_bytes())
    if manifest.get("type") != "training" or manifest.get("id") != model_id:
        raise ValueError("El archivo no corresponde al entrenamiento")
    for name in ("predictions.parquet", "training.json"):
        if file_hash(directory / name) != manifest["sha256"].get(name):
            raise ValueError(f"{name} difiere del entrenamiento archivado")
    info = json.loads((directory / "training.json").read_bytes())
    data = pd.read_parquet(directory / "predictions.parquet").reset_index()
    if (info["model_id"] != model_id or not data.period.eq("training").all()
            or not data.model_id.eq(model_id).all()):
        raise ValueError("Las observaciones no corresponden al modelo de entrenamiento")
    return data, info["training"]


def read_ml_label_events(run, left, right):
    """Read hypothetical label outcomes from the prediction bundle linked to a run."""
    config = run["config"]
    identifiers = [config.get(name, "") for name in ("model_id", "prediction_id")]
    if any(len(value) != 64 or any(c not in "0123456789abcdef" for c in value) for value in identifiers):
        raise ValueError("Falta una referencia válida al archivo de etiquetas ML")
    root = Path(run["artifact_dir"]).resolve().parents[2]
    training = run.get("label_phase") == "training"
    directory = root / "models" / identifiers[0] if training else root / "predictions" / identifiers[0] / identifiers[1]
    manifest_path = directory / "manifest.json"
    if file_hash(manifest_path) != config.get("training_manifest_sha256" if training else "prediction_manifest_sha256"):
        raise ValueError("El manifiesto de etiquetas ML difiere del registrado por la ejecución")
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest.get("id") != identifiers[0 if training else 1]
            or manifest.get("type") != ("training" if training else "prediction")):
        raise ValueError("El archivo de etiquetas ML no corresponde a las predicciones")
    config_name = "training.json" if training else "prediction_config.json"
    for name in ("label_events.parquet", config_name):
        if file_hash(directory / name) != manifest["sha256"].get(name):
            raise ValueError(f"{name} difiere del manifiesto de etiquetas ML")
    prediction = json.loads((directory / config_name).read_bytes())
    phase = "training" if training else config["period"].removeprefix("ml_")
    if (prediction.get("model_id") != identifiers[0] or (not training and (
            prediction.get("phase") != phase or prediction.get("dataset") != config["dataset"]))):
        raise ValueError("Las etiquetas ML no corresponden al modelo, periodo y dataset de la ejecución")
    events = pd.read_parquet(directory / "label_events.parquet", filters=[
        ("available_utc", ">=", pd.Timestamp(left).to_pydatetime()),
        ("available_utc", "<=", pd.Timestamp(right).to_pydatetime()),
    ])
    events["available_utc"] = pd.to_datetime(events.available_utc, utc=True)
    if (events.duplicated(["available_utc", "direction"]).any()
            or not events.period.eq(phase).all()):
        raise ValueError("El archivo de etiquetas ML contiene eventos ambiguos o de otra partición")
    return events


def ml_indicator_values(indicator):
    """Reconstruct display indicators over full archived segments, before slicing a session."""
    required = {"segment", "available_utc", "open", "high", "low", "close", *mes_ml_classifier.FEATURE_COLUMNS}
    if not required.issubset(indicator):
        raise ValueError("Faltan velas, segmentos o variables archivadas para reconstruir los indicadores ML")
    if indicator.empty or indicator.available_utc.duplicated().any() or not indicator.available_utc.is_monotonic_increasing:
        raise ValueError("Los indicadores ML requieren velas ordenadas con timestamps únicos")
    frames = []
    for _, bars in indicator.groupby("segment", sort=False):
        values = mes_macd_mtf.indicators(bars).assign(
            ema9=bars.close.ewm(span=9, adjust=False).mean(), rsi14=mes_ml_classifier.rsi_wilder(bars.close),
        )
        distance = bars.close - values.ema9
        previous = distance.shift()
        values["ema9_cross"] = (distance.gt(0) & previous.le(0)).astype(int) - (distance.lt(0) & previous.ge(0)).astype(int)
        calculated = {"macd_diff": values.histogram, "rsi_change": values.rsi14.diff(),
                      "price_vs_ema9": distance / bars.close}
        values["macd_atr"] = (values.macd / values.atr).where(values.atr.gt(0))
        for name in ("macd_atr", "rsi14"):
            if name in bars:
                calculated[name] = values[name]
        for name, computed in calculated.items():
            known = bars[name].notna()
            if not (computed.loc[known] - bars.loc[known, name]).abs().le(1e-9 + 1e-7 * bars.loc[known, name].abs()).all():
                raise ValueError(f"El indicador reconstruido no coincide con {name}; revisa el calentamiento y los segmentos")
        frames.append(values)
    return pd.concat(frames).reindex(indicator.index)


def integrity_messages(run):
    if run["artifact_dir"] is None:
        return ["Sin archivos de resultados"]
    messages = [
        f"Falta {name}" for name in ARTIFACTS if not (run["artifact_dir"] / name).is_file()
    ]
    for name in ("config.json", "metrics.json"):
        path = run["artifact_dir"] / name
        if path.is_file() and file_hash(path) != run["fingerprints"].get(name):
            messages.append(f"{name} difiere de la copia original del catálogo")
    return messages


def comparison_differences(runs):
    def values(run):
        config, dataset = run["config"], run["config"].get("dataset", {})
        assumptions = config.get("assumptions", {})
        contracts = dataset.get("contracts_including_warmup")
        if contracts is None and dataset.get("publisher_id") is not None and dataset.get("instrument_id") is not None:
            contracts = [{"publisher_id": dataset["publisher_id"], "instrument_id": dataset["instrument_id"]}]
        return {
            "Periodo": (config.get("start_ny"), config.get("end_ny_exclusive")),
            "Instrumento o contrato": (run["instrument"] or None, contracts),
            "Dataset": dataset.get("snapshot_report_sha256"),
            "Capital inicial": assumptions.get("initial_equity"),
            "Costes": (assumptions.get("commission_per_side"), assumptions.get("slippage_ticks"),
                       assumptions.get("exchange_fee_per_side", 0)),
            "Reglas": config.get("rules"),
            "Versión del motor": (config.get("experiment"), config.get("engine_version") or
                                  config.get("code_sha256", {}).get("mes_orb.py")),
        }

    rows = [values(run) for run in runs]
    if not rows:
        return {}
    differences = {}
    for key in rows[0]:
        options = [row[key] for row in rows]
        if any(item is None or (isinstance(item, tuple) and None in item) for item in options):
            differences[key] = "información incompleta"
        elif any(item != options[0] for item in options[1:]):
            differences[key] = "valores distintos"
    return differences


def trade_statistics(trades):
    """Display-only aggregates for the current trade selection."""
    trades = trades.sort_values(["exit_utc", "entry_utc"], kind="stable").copy()
    local = trades["entry_utc"].dt.tz_convert(NY)
    trades["weekday"] = local.dt.day_of_week.map(
        dict(enumerate(("Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo")))
    )
    trades["entry_hour"] = local.dt.strftime("%H:00")
    trades["exit_month"] = trades["exit_utc"].dt.tz_convert(NY).dt.strftime("%Y-%m")
    trades["cumulative_net_usd"] = trades["net_usd"].cumsum()
    result = trades["net_usd"].map(lambda value: "Ganadora" if value > 0 else "Perdedora" if value < 0 else "Neutra")
    streaks = result.groupby(result.ne(result.shift()).cumsum()).agg(["first", "size"])
    return trades, streaks.rename(columns={"first": "Resultado", "size": "Longitud"})


def regular_session_bounds(day):
    return tuple(pd.Timestamp(f"{day} {clock}", tz=NY).tz_convert("UTC") for clock in ("09:30", "16:00"))


def _verified_snapshot(run, directory):
    path = directory or run["dataset_dir"] or os.environ.get("MES_PARQUET_DIR")
    if not path:
        raise ValueError("Indica la ruta del snapshot Parquet")
    if run["config"].get("dataset", {}).get("query", {}).get("symbols") != ["MES.n.0"]:
        raise ValueError("Este visor de velas admite los snapshots MES de Databento")
    path = Path(path)
    quality = path / "quality.json"
    if not quality.is_file():
        raise ValueError("Falta quality.json en el snapshot Parquet")
    expected = run["config"].get("dataset", {}).get("snapshot_report_sha256")
    if expected is None or file_hash(quality) != expected:
        raise ValueError("No se puede verificar que el snapshot corresponda al run")
    return path


def _load_candles(path, trade, left, right):
    bars = load_mes_bars(left, right, directory=path)
    if bars.empty:
        raise ValueError("El snapshot carece de velas en el intervalo solicitado")
    validate_candle_identity(bars, trade)
    return bars, missing_candles(bars, left, right, minutes=1)


def validate_candle_identity(bars, trade):
    for key in ("publisher_id", "instrument_id"):
        if key not in bars or pd.isna(trade.get(key)) or not bars[key].eq(trade[key]).fillna(False).all():
            raise ValueError("Las velas incluyen una identidad de contrato ausente o distinta")
    if bars["bar_start_utc"].duplicated().any():
        raise ValueError("Hay timestamps duplicados en el intervalo de velas")


def missing_candles(bars, left, right, *, minutes):
    expected = pd.date_range(left.floor("min"), right.ceil("min"), freq=f"{minutes}min", inclusive="left")
    return len(expected.difference(bars["bar_start_utc"]))


def candle_session(run, trade, directory=None):
    path = _verified_snapshot(run, directory)
    left, right = regular_session_bounds(trade["entry_utc"].tz_convert(NY).date())
    return _load_candles(path, trade, left, right)


def candle_window(run, trade, signal=None, directory=None):
    path = _verified_snapshot(run, directory)
    entry, exit_at = trade["entry_utc"], trade["exit_utc"]
    signal_at = signal["signal_utc"] if signal is not None else entry
    if signal is not None:
        if pd.notna(signal.get("indicator_open_utc")):
            signal_at = pd.to_datetime(signal["indicator_open_utc"], utc=True)
        elif pd.notna(signal.get("rejection_bar_utc")):
            signal_at = pd.to_datetime(signal["rejection_bar_utc"], utc=True)
        elif pd.notna(signal.get("breakout_utc")) and "reference_source" in signal:
            signal_at = pd.to_datetime(signal["breakout_utc"], utc=True) - pd.Timedelta(minutes=5)
    rules = run["config"].get("rules", {})
    market_date = entry.tz_convert(NY).date()
    range_start = pd.Timestamp(f"{market_date} {rules['range_start']}", tz=NY).tz_convert("UTC") if rules.get("range_start") else None
    left = min(entry, signal_at, range_start or entry) - pd.Timedelta(minutes=5)
    right = max(entry, exit_at) + pd.Timedelta(minutes=6)
    return _load_candles(path, trade, left, right)
