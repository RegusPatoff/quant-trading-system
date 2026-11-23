
import os
import databento as db

client = db.Historical(
    key=os.environ["DATABENTO_API_KEY"]
)

jobs = client.batch.list_jobs()

if not jobs:
    print("No hay trabajos Batch registrados.")
else:
    print(f"Trabajos encontrados: {len(jobs)}")
    for job in jobs[-5:]:
        print(
            f"ID: {job['id']} | "
            f"Estado: {job['state']} | "
            f"Fecha: {job['ts_received']}"
        )
