
import os

import databento as db
from databento.common.error import BentoClientError


PERIODS = (
    ("2019-2025", "2019-05-06", "2026-01-01"),
    ("2026 parcial", "2026-01-01", "2026-11-01"),
    ("2019-2026 parcial", "2019-05-06", "2026-11-01"),
)


def main() -> None:
    key = os.environ.get("DATABENTO_API_KEY", "").strip()

    if len(key) != 32 or not key.startswith("db-") or ":" in key or any(
        character.isspace() for character in key
    ):
        raise SystemExit(
            "DATABENTO_API_KEY debe contener la clave completa de Databento "
            "(32 caracteres, empieza por db-)."
        )

    client = db.Historical(key=key)

    for name, start, end in PERIODS:
        try:
            cost = client.metadata.get_cost(
                dataset="GLBX.MDP3",
                symbols="MES.n.0",
                stype_in="continuous",
                schema="ohlcv-1m",
                start=start,
                end=end,
            )
        except BentoClientError as error:
            raise SystemExit(
                f"Databento devolvió HTTP {error.http_status} para {name}. "
                "Comprueba la clave, los permisos y los parámetros."
            ) from None

        print(f"{name} [{start}, {end}) UTC: {cost:.2f} USD")


if __name__ == "__main__":
    main()
