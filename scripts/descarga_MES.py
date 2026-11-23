
import os
from pathlib import Path

import databento as db

DATASET = "GLBX.MDP3"
SYMBOL = "MES.n.0"
START = "2019-05-06"
END = "2026-11-01"

MAX_COST_USD = 12.00


def main():
    key = os.environ.get("DATABENTO_API_KEY")

    if not key:
        raise SystemExit("Falta DATABENTO_API_KEY")

    client = db.Historical(key=key)

    # 1. Consultar coste antes de comprar
    cost = client.metadata.get_cost(
        dataset=DATASET,
        symbols=SYMBOL,
        stype_in="continuous",
        schema="ohlcv-1m",
        start=START,
        end=END,
    )

    print(f"Periodo: {START} a {END} UTC")
    print(f"Coste estimado: {cost:.2f} USD")

    if cost > MAX_COST_USD:
        raise SystemExit(
            "El coste supera el límite establecido."
        )

    # 2. Confirmación explícita
    answer = input(
        "Escribe DESCARGAR para solicitar "
        "la compra de estos datos: "
    )

    if answer != "DESCARGAR":
        print("Solicitud cancelada.")
        return

    # 3. Enviar solicitud de descarga
    job = client.batch.submit_job(
        dataset=DATASET,
        symbols=SYMBOL,
        stype_in="continuous",
        schema="ohlcv-1m",
        start=START,
        end=END,
        encoding="csv",
        compression="zstd",
        pretty_px=True,
        pretty_ts=True,
        map_symbols=True,
        split_duration="month",
    )

    job_id = job["id"]
    print(f"Solicitud registrada: {job_id}")

    Path("mes_job_id.txt").write_text(
        job_id, encoding="utf-8"
    )

    print("Busca el trabajo en el Download Center.")


if __name__ == "__main__":
    main()
