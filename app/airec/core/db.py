"""SQLite storage for ASR jobs.

Replaces per-job JSON metadata with a single WAL database so job state survives
process restarts and crashes without losing in-flight work.  One connection per
process, WAL mode, synchronous=NORMAL — a good trade-off for a single-writer
desktop queue.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from airec.glossary.store import GlossaryStore

log = logging.getLogger(__name__)

SCHEMA_VERSION = 7

# All Job dataclass fields that are persisted, in column order.
JOB_COLUMNS = (
    "id",
    "filename",
    "status",
    "progress",
    "phase",
    "created_at",
    "started_at",
    "finished_at",
    "model",
    "duration_s",
    "elapsed_s",
    "rtf",
    "segments",
    "size_bytes",
    "audio_format",
    "text",
    "text_plain",
    "text_speakers",
    "summary_text",
    "error",
    "result_file",
    "source_path",
    "summary",
    "paused",
    "stages",
    # Per-job override of the diarization hyperparameter group ("" = use the
    # global setting) — added in schema v5.
    "diarize_profile",
    # Absolute path of the original file outside the job folder ("": the
    # original location is unknown) — added in schema v6.  The job no longer
    # keeps a copy of the source file, so restarts read from this location.
    "original_path",
    # Per-job override of the summary glossary source ("" = use the global
    # setting; "none", "all" or "set:<id>") — added in schema v7.
    "summary_glossary",
)

# Columns that may be missing in databases created by older releases.
# CREATE TABLE IF NOT EXISTS never alters an existing table, so every new
# column must be added explicitly here as well as to CREATE_JOBS_TABLE.
JOB_COLUMN_MIGRATIONS: dict[str, str] = {
    "source_path": "TEXT",
    "summary": "TEXT",
    "segment_count": "INTEGER NOT NULL DEFAULT 0",
    "paused": "INTEGER NOT NULL DEFAULT 0",
    "stages": "TEXT",
    # Saved text of each stage: plain transcript, transcript with speakers,
    # rendered summary (see Job fields of the same names).
    "text_plain": "TEXT",
    "text_speakers": "TEXT",
    "summary_text": "TEXT",
    # Per-job diarization profile override ("" = use the global setting).
    "diarize_profile": "TEXT NOT NULL DEFAULT ''",
    # Absolute path of the original file outside the job folder (schema v6).
    "original_path": "TEXT",
    # Per-job summary glossary override ("" = use the global setting).
    "summary_glossary": "TEXT NOT NULL DEFAULT ''",
}

CREATE_JOBS_TABLE = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0.0,
    phase TEXT NOT NULL DEFAULT 'В очереди',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    model TEXT NOT NULL DEFAULT '',
    duration_s REAL,
    elapsed_s REAL,
    rtf REAL,
    segments TEXT,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    audio_format TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    text_plain TEXT,
    text_speakers TEXT,
    summary_text TEXT,
    error TEXT,
    result_file TEXT,
    source_path TEXT,
    summary TEXT,
    paused INTEGER NOT NULL DEFAULT 0,
    segment_count INTEGER NOT NULL DEFAULT 0,
    stages TEXT,
    diarize_profile TEXT NOT NULL DEFAULT '',
    original_path TEXT,
    summary_glossary TEXT NOT NULL DEFAULT ''
);
"""

CREATE_META_TABLE = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class Database:
    """Thread-safe SQLite wrapper for job persistence."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = self._open_with_retry()

    def _open_with_retry(self) -> sqlite3.Connection:
        """Открыть базу, выждав кратковременную блокировку чужого процесса.

        Второе ядро на той же папке данных (перезапуск оболочки, dev-запуск)
        может держать файл — без повтора старт падал «database is locked».
        """
        for attempt in range(3):
            conn = self._connect()
            try:
                self._init_schema(conn)
                # Словарь терминов живёт в той же базе; таблицы создаются
                # идемпотентно при первом открытии.
                self._glossary = GlossaryStore(conn, self._lock)
            except sqlite3.OperationalError as exc:
                conn.close()
                if attempt == 2 or "locked" not in str(exc).lower():
                    raise
                time.sleep(2.0 * (attempt + 1))
            else:
                return conn
        raise RuntimeError("unreachable")  # pragma: no cover

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._path), isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        with self._lock:
            conn.execute(CREATE_META_TABLE)
            conn.execute(CREATE_JOBS_TABLE)
            self._migrate_jobs_table(conn)
            # Record schema version so migrations can be added later.
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(SCHEMA_VERSION),),
            )
            log.info("SQLite job store initialised at %s (schema v%s)", self._path, SCHEMA_VERSION)

    def _migrate_jobs_table(self, conn: sqlite3.Connection) -> None:
        """Add columns introduced after the table was first created."""
        existing = {
            row["name"] for row in conn.execute("PRAGMA table_info(jobs)")
        }
        for column, definition in JOB_COLUMN_MIGRATIONS.items():
            if column in existing:
                continue
            conn.execute(f"ALTER TABLE jobs ADD COLUMN {column} {definition}")
            log.info("migrated jobs table: added column %s", column)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @property
    def glossary(self) -> GlossaryStore:
        """Хранилище словаря терминов (общее соединение и блокировка)."""
        return self._glossary

    # ------------------------------------------------------------------ #
    # Jobs
    # ------------------------------------------------------------------ #
    def upsert_job(self, job: dict[str, Any]) -> None:
        """Insert or replace a job row from a Job.asdict()-style mapping."""
        values: list[Any] = []
        for column in JOB_COLUMNS:
            value = job.get(column)
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False)
            values.append(value)
        columns = ", ".join(JOB_COLUMNS)
        placeholders = ", ".join("?" for _ in JOB_COLUMNS)
        with self._lock:
            self._conn.execute(
                f"""
                INSERT INTO jobs ({columns})
                VALUES ({placeholders})
                ON CONFLICT(id) DO UPDATE SET
                    filename=excluded.filename,
                    status=excluded.status,
                    progress=excluded.progress,
                    phase=excluded.phase,
                    created_at=excluded.created_at,
                    started_at=excluded.started_at,
                    finished_at=excluded.finished_at,
                    model=excluded.model,
                    duration_s=excluded.duration_s,
                    elapsed_s=excluded.elapsed_s,
                    rtf=excluded.rtf,
                    segments=excluded.segments,
                    size_bytes=excluded.size_bytes,
                    audio_format=excluded.audio_format,
                    text=excluded.text,
                    text_plain=excluded.text_plain,
                    text_speakers=excluded.text_speakers,
                    summary_text=excluded.summary_text,
                    error=excluded.error,
                    result_file=excluded.result_file,
                    source_path=excluded.source_path,
                    summary=excluded.summary,
                    paused=excluded.paused,
                    segment_count=excluded.segment_count,
                    stages=excluded.stages,
                    diarize_profile=excluded.diarize_profile,
                    original_path=excluded.original_path,
                    summary_glossary=excluded.summary_glossary
                """,
                values,
            )

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        for json_column in ("segments", "summary", "stages"):
            if data.get(json_column):
                try:
                    data[json_column] = json.loads(data[json_column])
                except (TypeError, ValueError):
                    data[json_column] = [] if json_column == "segments" else None
            else:
                data[json_column] = [] if json_column == "segments" else None
        data["paused"] = bool(data.get("paused"))
        return data

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_dict(row) for row in rows]

    def delete_job(self, job_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))

    def active_jobs(self) -> list[dict[str, Any]]:
        """Jobs that were queued/running when the process stopped."""
        placeholders = ",".join("?" for _ in ("queued", "running"))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM jobs WHERE status IN ({placeholders})",
                ("queued", "running"),
            ).fetchall()
            return [self._row_to_dict(row) for row in rows]
