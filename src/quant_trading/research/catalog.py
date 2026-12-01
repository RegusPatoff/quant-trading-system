"""SQLite catalog for local research hypotheses and immutable run records."""

from contextlib import closing, contextmanager
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

ARTIFACTS = ("config.json", "metrics.json", "signals.csv", "trades.csv", "equity.csv")
PERIODS = ("exploración", "entrenamiento", "validación", "out-of-sample")
DECISIONS = ("pendiente", "continuar", "descartar", "revisar")
MIGRATIONS = (
    """
    CREATE TABLE experiments (
        id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
        description TEXT NOT NULL, hypothesis TEXT NOT NULL, strategy TEXT NOT NULL,
        market TEXT NOT NULL, instrument TEXT NOT NULL, created_at TEXT NOT NULL,
        tags TEXT NOT NULL, state TEXT NOT NULL, notes TEXT NOT NULL,
        conclusions TEXT NOT NULL, decision TEXT NOT NULL,
        related_id TEXT REFERENCES experiments(id)
    );
    CREATE TABLE journal (
        id INTEGER PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
        created_at TEXT NOT NULL, body TEXT NOT NULL
    );
    CREATE TABLE runs (
        id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
        registered_at TEXT NOT NULL, executed_at TEXT, period_class TEXT, git_dirty INTEGER,
        status TEXT NOT NULL CHECK(status IN ('completed','failed','incomplete')),
        artifact_dir TEXT, dataset_dir TEXT, config TEXT NOT NULL,
        metrics TEXT NOT NULL, fingerprints TEXT NOT NULL, issue TEXT
    );
    CREATE INDEX runs_by_experiment ON runs(experiment_id, registered_at);
    """,
    """
    ALTER TABLE experiments ADD COLUMN archived_at TEXT;
    ALTER TABLE runs ADD COLUMN archived_at TEXT;
    """,
)


def _now():
    return datetime.now(UTC).isoformat()


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Catalog:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("QUANT_CATALOG", "artifacts/research.sqlite3")).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection(write=True) as db:
            current = db.execute("PRAGMA user_version").fetchone()[0]
            if current > len(MIGRATIONS):
                raise ValueError("El catálogo requiere una versión más reciente del código")
            for number, migration in enumerate(MIGRATIONS[current:], start=current + 1):
                for statement in migration.split(";"):
                    if statement.strip():
                        db.execute(statement)
                db.execute(f"PRAGMA user_version = {number}")

    @contextmanager
    def _connection(self, write=False):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    def create(self, name, strategy, market, hypothesis, *, instrument="", description="",
               tags=(), state="exploratorio", related_id=None):
        required = [value.strip() for value in (name, strategy, market, hypothesis, state)]
        if not all(required):
            raise ValueError("Nombre, estrategia, mercado, hipótesis y estado son obligatorios")
        name, strategy, market, hypothesis, state = required
        identifier = uuid4().hex
        with self._connection(write=True) as db:
            db.execute(
                "INSERT INTO experiments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                (identifier, name, description, hypothesis, strategy, market, instrument, _now(),
                 _dump(list(tags)), state, "", "", "pendiente", related_id),
            )
        return identifier

    def experiments(self, *, include_archived=True):
        run_filter = "" if include_archived else "AND r.archived_at IS NULL"
        experiment_filter = "" if include_archived else "WHERE e.archived_at IS NULL"
        with self._connection() as db:
            rows = db.execute(f"""
                SELECT e.*, COUNT(r.id) AS run_count,
                       MAX(r.executed_at) AS latest_execution,
                       MAX(r.registered_at) AS latest_registration
                FROM experiments e LEFT JOIN runs r ON r.experiment_id = e.id {run_filter}
                {experiment_filter}
                GROUP BY e.id ORDER BY e.name
                """).fetchall()
        return [dict(row) | {"tags": json.loads(row["tags"])} for row in rows]

    def archive_all(self):
        """Hide current research records in one transaction, preserving their identities."""
        archived_at = _now()
        with self._connection(write=True) as db:
            experiments = db.execute("UPDATE experiments SET archived_at=? WHERE archived_at IS NULL",
                                     (archived_at,)).rowcount
            runs = db.execute("UPDATE runs SET archived_at=? WHERE archived_at IS NULL", (archived_at,)).rowcount
        return experiments, runs

    def update_research(self, experiment_id, *, notes, conclusions, decision, state):
        if decision not in DECISIONS or not state.strip():
            raise ValueError("Decisión o estado de investigación inválido")
        with self._connection(write=True) as db:
            db.execute(
                "UPDATE experiments SET notes=?, conclusions=?, decision=?, state=? WHERE id=?",
                (notes, conclusions, decision, state.strip(), experiment_id),
            )

    def append_note(self, experiment_id, body):
        if not body.strip():
            raise ValueError("La entrada del diario está vacía")
        with self._connection(write=True) as db:
            db.execute("INSERT INTO journal(experiment_id, created_at, body) VALUES (?,?,?)",
                       (experiment_id, _now(), body.strip()))

    def journal(self, experiment_id):
        with self._connection() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM journal WHERE experiment_id=? ORDER BY id DESC", (experiment_id,),
            )]

    def _path_reference(self, path):
        if path is None:
            return None
        absolute = Path(path).resolve()
        try:
            return os.path.relpath(absolute, self.path.parent)
        except ValueError:  # Windows volumes differ.
            return str(absolute)

    def _record(self, identifier, experiment_id, config, metrics, fingerprints, *,
                status, period_class, executed_at, git_dirty, artifact_dir, dataset_dir, issue):
        if period_class is not None and period_class not in PERIODS:
            raise ValueError("Clasificación de periodo desconocida")
        payload = tuple(_dump(value) for value in (config, metrics, fingerprints))
        with self._connection(write=True) as db:
            existing = db.execute("SELECT * FROM runs WHERE id=?", (identifier,)).fetchone()
            if existing is not None:
                if existing["experiment_id"] != experiment_id:
                    raise ValueError("El run ya pertenece a otro experimento")
                if tuple(existing[key] for key in ("config", "metrics", "fingerprints")) != payload:
                    raise ValueError("El run ya existe con archivos o resultados distintos")
                return identifier
            db.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                (identifier, experiment_id, _now(), executed_at, period_class, git_dirty, status,
                 self._path_reference(artifact_dir), self._path_reference(dataset_dir), *payload, issue),
            )
            db.execute("UPDATE experiments SET archived_at=NULL WHERE id=? AND archived_at IS NOT NULL",
                       (experiment_id,))
        return identifier

    def import_run(self, experiment_id, directory, *, dataset=None, period_class=None,
                   executed_at=None, git_dirty=None):
        """Read an existing artifact bundle without modifying it."""
        directory = Path(directory).resolve()
        fingerprints = {name: file_hash(directory / name) for name in ARTIFACTS if (directory / name).is_file()}
        config = json.loads((directory / "config.json").read_bytes())
        identifier = config.get("run_id")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("config.json no contiene un run_id")
        metrics = json.loads((directory / "metrics.json").read_bytes()) if "metrics.json" in fingerprints else {}
        if metrics.get("run_id", identifier) != identifier:
            raise ValueError("config.json y metrics.json declaran distintos run_id")
        if any(file_hash(directory / name) != digest for name, digest in fingerprints.items()):
            raise ValueError("Los artefactos cambiaron durante la importación")
        missing = sorted(set(ARTIFACTS) - fingerprints.keys())
        config_meta = config.get("dataset", {})
        snapshot = config_meta.get("snapshot_report_sha256")
        if dataset and snapshot and (Path(dataset) / "quality.json").is_file():
            if file_hash(Path(dataset) / "quality.json") != snapshot:
                raise ValueError("La huella del snapshot Parquet difiere de la registrada")
        return self._record(
            identifier, experiment_id, config, metrics, fingerprints,
            status="incomplete" if missing else "completed", period_class=period_class,
            executed_at=executed_at, git_dirty=git_dirty, artifact_dir=directory, dataset_dir=dataset,
            issue="Faltaban al registrar: " + ", ".join(missing) if missing else None,
        )

    def record_failure(self, experiment_id, config, issue, *, dataset=None, period_class=None, git_dirty=None):
        return self._record(
            "failed-" + uuid4().hex, experiment_id, config, {}, {}, status="failed", issue=issue,
            period_class=period_class, executed_at=_now(), git_dirty=git_dirty,
            artifact_dir=None, dataset_dir=dataset,
        )

    def runs(self, experiment_id=None, *, include_archived=True):
        query = "SELECT r.*, e.name, e.strategy, e.market, e.instrument FROM runs r JOIN experiments e ON e.id=r.experiment_id"
        where = []
        if not include_archived:
            where.extend(("r.archived_at IS NULL", "e.archived_at IS NULL"))
        if experiment_id is not None:
            where.append("r.experiment_id=?")
        if where:
            query += " WHERE " + " AND ".join(where)
        with self._connection() as db:
            rows = db.execute(query + " ORDER BY r.registered_at DESC, r.id",
                              () if experiment_id is None else (experiment_id,)).fetchall()
        result = []
        for row in rows:
            run = dict(row)
            for key in ("config", "metrics", "fingerprints"):
                run[key] = json.loads(run[key])
            for key in ("artifact_dir", "dataset_dir"):
                if run[key] is not None:
                    run[key] = self.path.parent / run[key]
            result.append(run)
        return result

    def backup(self, destination):
        destination = Path(destination).resolve()
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb"):
            pass
        with self._connection() as source, closing(sqlite3.connect(destination)) as target:
            source.backup(target)
