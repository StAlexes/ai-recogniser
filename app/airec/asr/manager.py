"""ASR job queue backed by SQLite.

State lives in ``data/airec_jobs.sqlite`` (WAL mode) so jobs survive process
restarts and crashes.  In-flight futures remain in memory (process-local); on
startup any jobs left ``queued``/``running`` are marked ``error`` with a clear
message so the user can re-upload them.

Per-job result folders (``data/results/<job_id>/`` with ``job.json`` and
``transcript.txt``) are kept for compatibility; ``job.json`` is now written as a
side-effect of the SQLite upsert so existing tooling keeps working.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from airec.asr import ffmpeg_runtime
from airec.asr.audio import (
    SUPPORTED_EXTENSIONS,
    AudioError,
    encode_review_mp3,
    wav_duration,
)
from airec.asr.diarization import DiarizationCancelled, DiarizationError
from airec.asr.diarization_profiles import (
    DiarizationProfiles,
    load_diarization_profiles,
    profiles_file_exists,
)
from airec.asr.export import (
    EXPORT_CONTENT_TYPES,
    EXPORT_DOWNLOAD_NAMES,
    EXPORT_EXTENSIONS,
    NOISE_LABEL,
    export_txt,
    format_summary,
)
from airec.asr.service import (
    AsrError,
    TranscriptionResult,
    diarize_transcription,
    transcribe,
)
from airec.asr.vad import DEFAULT_MIN_SILENCE_MS, DEFAULT_SPEECH_PAD_MS, DEFAULT_THRESHOLD
from airec.core.config import Settings
from airec.core.db import Database
from airec.core.paths import AppPaths
from airec.glossary.store import GlossarySourceError

log = logging.getLogger(__name__)

JOB_SCHEMA = 1
MAX_INPUT_BYTES = 4 * 1024 * 1024 * 1024
ACTIVE_STATUSES = {"queued", "running"}
# subprocess без мигающего окна консоли (Windows).
CREATE_NO_WINDOW = 0x08000000
# Side-car отчёт режима проверки спикеров (data/results/<id>/…).
REVIEW_FILE_NAME = "diarization_review.json"
REVIEW_VERSION = 1

Transcriber = Callable[..., TranscriptionResult]
SummaryRunner = Callable[[str, Callable[[float, str], None]], dict[str, Any]]


class JobValidationError(ValueError):
    """The uploaded input is not a supported audio/video file."""


class JobCancelled(RuntimeError):
    """Raised inside a worker when the user cancels its job."""


class JobNotFinished(ValueError):
    """The requested result exists only for a finished job."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _safe_name(name: str) -> str:
    candidate = Path(name or "audio").name.strip()
    if candidate in {"", ".", ".."}:
        return "audio"
    return candidate


STAGE_KEYS = ("recognition", "diarization", "summary")
STAGE_LABELS = {
    "recognition": "Распознавание",
    "diarization": "Диаризация",
    "summary": "Саммаризация",
}

# Status values used by per-stage progress bars in the UI.
STAGE_PENDING = "pending"
STAGE_RUNNING = "running"
STAGE_DONE = "done"
STAGE_ERROR = "error"
STAGE_SKIPPED = "skipped"


def _stage(
    status: str = STAGE_PENDING,
    phase: str = "Ожидает",
    progress: float = 0.0,
    elapsed_s: float | None = None,
    started_at: str | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "phase": phase,
        "progress": progress,
        "elapsed_s": elapsed_s,
        # ISO-время старта этапа: пока этап идёт, UI считает живой счётчик
        # прошедшего времени от этого момента (elapsed_s заполняется только по
        # завершении).
        "started_at": started_at,
    }


def default_stages() -> dict[str, dict[str, Any]]:
    return {
        "recognition": _stage(),
        "diarization": _stage(),
        "summary": _stage(phase="Не запрошено"),
    }


@dataclass
class Job:
    id: str
    filename: str
    status: str = "queued"
    progress: float = 0.0
    phase: str = "В очереди"
    created_at: str = field(default_factory=utc_now)
    started_at: str | None = None
    finished_at: str | None = None
    model: str = ""
    duration_s: float | None = None
    elapsed_s: float | None = None
    rtf: float | None = None
    segments: list[dict[str, Any]] = field(default_factory=list)
    size_bytes: int = 0
    audio_format: str = ""
    text: str = ""
    error: str | None = None
    result_file: str | None = None
    source_path: str | None = None
    # Absolute path of the original file outside the job folder ("" = the
    # original location is unknown, e.g. a browser upload without full path).
    original_path: str = ""
    summary: dict[str, Any] | None = None
    # Saved text of every finished stage, so the UI can switch between the
    # plain transcript, the speaker-attributed one and the summary without
    # rebuilding them from (already replaced) segments.
    text_plain: str = ""
    text_speakers: str = ""
    summary_text: str = ""
    paused: bool = False
    stages: dict[str, dict[str, Any]] = field(default_factory=default_stages)
    # Переопределение группы гиперпараметров диаризации на задании ("": брать
    # глобальный профиль из настроек).
    diarize_profile: str = ""
    # Переопределение источника терминов саммари на задании ("": брать
    # глобальный вариант из настроек; "none", "all" или "set:<id>").
    summary_glossary: str = ""
    # Автоконвейер (диаризация/саммари, очередь которых поставил распознаватель)
    # ещё не докрутился: уведомление о завершении задачи уходит только после
    # последнего этапа, а не сразу после распознавания.
    pipeline_active: bool = False

    def __post_init__(self) -> None:
        """Keep stage data complete for jobs restored from older releases."""
        if not isinstance(self.stages, dict):
            self.stages = default_stages()
            if self.status == "done":
                self.stages["recognition"].update(
                    status="done", phase="Готово", progress=1.0
                )
                self.stages["diarization"].update(
                    status="skipped",
                    phase="Нет данных о спикерах",
                    progress=0.0,
                )
            elif self.status == "error":
                self.stages["recognition"].update(
                    status="error",
                    phase="Задача завершилась с ошибкой",
                    progress=0.0,
                )
            return
        for key, value in default_stages().items():
            current = self.stages.get(key)
            if not isinstance(current, dict):
                self.stages[key] = value
            else:
                self.stages[key] = {**value, **current}

    def total_elapsed_s(self) -> float | None:
        """Сумма длительностей завершённых этапов задачи.

        ``None`` — ни один этап ещё не завершён (или задача в очереди).
        """
        total = 0.0
        any_done = False
        for stage in self.stages.values():
            elapsed = stage.get("elapsed_s")
            if stage.get("status") == STAGE_DONE and isinstance(elapsed, (int, float)):
                total += float(elapsed)
                any_done = True
        return round(total, 3) if any_done else None

    def as_dict_summary(self) -> dict[str, Any]:
        data = asdict(self)
        # The queue list must stay light: no transcript texts, no segments.
        for key in ("text", "text_plain", "text_speakers", "summary_text"):
            data.pop(key, None)
        data.pop("result_file", None)
        data["segment_count"] = len(self.segments)
        data.pop("segments", None)
        # Общее время задачи: сумма длительностей всех завершённых этапов
        # (распознавание + диаризация + саммаризация), а не только распознавания.
        data["total_elapsed_s"] = self.total_elapsed_s()
        return data

    def detail(self) -> dict[str, Any]:
        data = asdict(self)
        # Token timestamps are an internal channel between the recognition
        # and diarization stages; they must not leak into API responses.
        data["segments"] = [
            {key: value for key, value in segment.items() if key not in ("token_times", "tokens")}
            for segment in self.segments
        ]
        data["total_elapsed_s"] = self.total_elapsed_s()
        data["result_url"] = (
            f"/api/v1/jobs/{self.id}/result" if self.status == "done" else None
        )
        return data

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Job:
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in payload.items() if key in known})


class JobManager:
    def __init__(
        self,
        paths: AppPaths,
        settings_provider: Callable[[], Settings],
        *,
        transcriber: Transcriber = transcribe,
        summary_runner: SummaryRunner | None = None,
    ) -> None:
        self._paths = paths
        self._settings = settings_provider
        self._transcriber = transcriber
        self._summary_runner = summary_runner
        self._jobs: dict[str, Job] = {}
        self._futures: dict[str, Future[None]] = {}
        self._summary_futures: dict[str, Future[None]] = {}
        # Снимки словаря терминов на момент старта саммари (job_id →
        # {"source", "label", "entries"}): правки словаря во время работы
        # на текущий запуск не влияют.
        self._summary_glossary: dict[str, dict[str, Any]] = {}
        self._stage_futures: dict[tuple[str, str], Future[None]] = {}
        self._stage_started: dict[tuple[str, str], float] = {}
        self._run_tokens: dict[str, int] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._stage_tokens: dict[tuple[str, str], int] = {}
        self._stage_events: dict[tuple[str, str], threading.Event] = {}
        self._run_seq = 0
        self._lock = threading.RLock()
        # Один пул на распознавание и диаризацию; сколько задач реально
        # выполняется одновременно, решает диспетчер очереди
        # (настройка ``max_concurrent_jobs``), а не размер пула.
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="airec-asr")
        self._summary_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="airec-summary"
        )
        self._ffmpeg = ffmpeg_runtime.find_ffmpeg(paths)
        self._ffmpeg_lock = threading.Lock()
        self._db = Database(paths.data / "airec_jobs.sqlite")
        self._load_existing()

    def set_summary_runner(self, runner: SummaryRunner | None) -> None:
        """Attach the LLM-backed summary implementation after app startup."""
        self._summary_runner = runner

    def _load_profiles(self) -> DiarizationProfiles:
        """Свежее чтение внешнего YAML/JSON-файла групп перед стадией.

        Файл перечитывается на каждом запуске стадии, поэтому правки
        гиперпараметров применяются без перезапуска программы; кэш загрузчика
        сам отслеживает mtime, так что чтение дешёвое.
        """
        return load_diarization_profiles(self._paths.data)

    def _effective_vad_overrides(self) -> tuple[float, int, float, int]:
        """(threshold, min_speech_ms, min_silence_ms, speech_pad_ms) для стадии.

        Калиброванная секция ``vad`` из внешнего файла перекрывает встроенные
        значения (threshold/min_speech, которых в настройках не было); когда
        файла нет, действуют прежние дефолты Silero.
        """
        if profiles_file_exists(self._paths.data):
            vad = self._load_profiles().vad
            return (
                vad.threshold,
                vad.min_speech_duration_ms,
                float(vad.min_silence_duration_ms),
                float(vad.speech_pad_ms),
            )
        return (
            DEFAULT_THRESHOLD,
            250,
            DEFAULT_MIN_SILENCE_MS,
            DEFAULT_SPEECH_PAD_MS,
        )

    def _resolve_ffmpeg(
        self,
        source: Path,
        *,
        progress: Callable[[float, str], None] | None = None,
        cancel: Callable[[], None] | None = None,
    ) -> str | None:
        """Return an ffmpeg path, downloading the LGPL runtime on first use.

        PCM WAV input never needs ffmpeg (onnx-asr resamples it itself), so the
        runtime is only fetched when a compressed/video file is queued.  The
        download is verified (size + SHA-256) and unpacked into the data dir.
        """
        cached = self._ffmpeg
        if cached and Path(cached).is_file():
            return cached
        found = ffmpeg_runtime.find_ffmpeg(self._paths)
        if found is not None:
            self._ffmpeg = str(found)
            return self._ffmpeg
        if source.suffix.lower() == ".wav":
            return None
        with self._ffmpeg_lock:
            found = ffmpeg_runtime.find_ffmpeg(self._paths)
            if found is None:
                log.info("ffmpeg not found; downloading the LGPL runtime")
                try:
                    found = ffmpeg_runtime.ensure_ffmpeg(
                        self._paths, progress=progress, cancel=cancel
                    )
                except Exception as exc:
                    log.exception("cannot install ffmpeg runtime")
                    raise AudioError(
                        f"Не удалось скачать ffmpeg для чтения mp3 и видео: {exc}. "
                        "Проверьте подключение к сети или положите ffmpeg.exe в папку bin "
                        "рядом с программой."
                    ) from exc
            self._ffmpeg = str(found)
            return self._ffmpeg

    @property
    def results_dir(self) -> Path:
        return self._paths.results

    @property
    def max_input_bytes(self) -> int:
        return MAX_INPUT_BYTES

    def _begin_run(self, job_id: str, source: Path, work_dir: Path) -> Future[None]:
        """Start a worker with a fresh generation token (caller holds the lock)."""
        self._run_seq += 1
        token = self._run_seq
        self._run_tokens[job_id] = token
        self._cancel_events[job_id] = threading.Event()
        future = self._executor.submit(
            self._run_and_dispatch, job_id, source, work_dir, token
        )
        self._futures[job_id] = future
        return future

    def _run_and_dispatch(
        self, job_id: str, source: Path, work_dir: Path, token: int
    ) -> None:
        """Run the job, then let the queue fill the freed slot."""
        try:
            self._run(job_id, source, work_dir, token)
        finally:
            with self._lock:
                self._futures.pop(job_id, None)
            self.dispatch_queue()

    def _token_current(self, job_id: str, token: int) -> bool:
        return self._run_tokens.get(job_id) == token

    def _cancel_requested(self, job_id: str) -> bool:
        event = self._cancel_events.get(job_id)
        return event is not None and event.is_set()

    def _new_stage_token(self, job_id: str, stage: str) -> int:
        """Create a fresh generation token for an independent stage."""
        self._run_seq += 1
        token = self._run_seq
        self._stage_tokens[(job_id, stage)] = token
        self._stage_events[(job_id, stage)] = threading.Event()
        return token

    def _stage_token_current(self, job_id: str, stage: str, token: int) -> bool:
        if stage == "recognition":
            return self._token_current(job_id, token)
        return self._stage_tokens.get((job_id, stage)) == token

    def _stage_cancel_requested(self, job_id: str, stage: str) -> bool:
        if stage == "recognition":
            return self._cancel_requested(job_id)
        event = self._stage_events.get((job_id, stage))
        return event is not None and event.is_set()

    def _stop_stage_worker(self, job_id: str, stage: str) -> None:
        """Invalidate a stage token and ask its worker to stop (caller holds lock)."""
        if stage == "recognition":
            event = self._cancel_events.get(job_id)
            if event is not None:
                event.set()
            future = self._futures.pop(job_id, None)
            if future is not None:
                future.cancel()
            return
        self._stage_tokens[(job_id, stage)] = -1
        event = self._stage_events.get((job_id, stage))
        if event is not None:
            event.set()
        future = self._stage_futures.pop((job_id, stage), None)
        if future is not None:
            future.cancel()

    def _stored_source(self, job: Job) -> Path | None:
        """Первый существующий файл из исходного расположения и рабочей копии.

        Оригинал проверяется первым: рабочая копия в temp исчезает сразу после
        завершения задачи, а исходное расположение стабильно.
        """
        candidates: list[Path] = []
        if job.original_path:
            candidates.append(Path(job.original_path))
        if job.source_path:
            candidates.append(Path(job.source_path))
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    def _source_for_job(self, job: Job) -> Path:
        """Return the file a (re)start reads from: the temp work copy, the
        original location, or the normalized WAV kept in the job folder."""
        source = self._stored_source(job)
        if source is not None:
            return source
        # Temp-копия исходника удаляется после завершения задачи, а оригинал
        # мог быть перемещён; нормализованный WAV, сохранённый успешным
        # прогоном, — это ровно то аудио, которое слушали модели, поэтому
        # стадии перезапускаются и по нему.
        stored_wav = self._job_dir(job.id) / "normalized-16k-mono.wav"
        if stored_wav.is_file():
            return stored_wav
        if job.source_path or job.original_path:
            # The job keeps no copy of the source any more; when the original
            # is gone, restarting is impossible — say so clearly.
            hint = job.original_path or job.source_path or job.filename
            raise FileNotFoundError(
                f"Исходный файл перемещён или удалён: {hint}. "
                "Добавьте файл в очередь заново, чтобы повторить задачу."
            )
        raise FileNotFoundError(f"Исходный файл задачи не найден: {job.filename}")

    def source_file(self, job_id: str) -> Path:
        """Best available copy of the original file (for playback in review).

        Raises ``FileNotFoundError`` when the job is unknown or its source is
        gone — the API layer maps these to 404/409.
        """
        job = self.get(job_id)
        if job is None:
            raise FileNotFoundError(f"Задача {job_id} не найдена.")
        source = self._stored_source(job)
        if source is None:
            raise FileNotFoundError(
                f"Исходный файл задачи недоступен: {job.original_path or job.filename}"
            )
        return source

    def _purge_source_copies(self, job: Job) -> bool:
        """Удалить копию исходника из папки задачи (поведение до 0.4.4).

        Копии next к результатам забивали диск; после перехода на хранение
        пути до исходника старые копии удаляются при загрузке задач.
        """
        if not job.source_path:
            return False
        path = Path(job.source_path)
        try:
            inside = self._job_dir(job.id).resolve() in path.resolve().parents
        except OSError:
            return False
        if not inside:
            return False
        try:
            path.unlink(missing_ok=True)
        except OSError:
            log.warning("cannot remove the old source copy %s", path)
            return False
        job.source_path = None
        log.info("removed the stored source copy for job %s", job.id)
        return True

    def _job_dir(self, job_id: str) -> Path:
        return self._paths.results / job_id

    def _job_meta_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    def _stage_file_path(self, job_id: str, name: str) -> Path:
        return self._job_dir(job_id) / name

    def _invalidate_summary(self, job: Job) -> None:
        """Drop a stored summary and its file; the transcript it was based on changed."""
        job.summary = None
        job.summary_text = ""
        try:
            self._stage_file_path(job.id, "summary.md").unlink(missing_ok=True)
        except OSError:
            log.exception("cannot remove stale summary.md for %s", job.id)

    def result_dir(self, job_id: str) -> Path:
        """Return the per-job result folder, creating it when needed."""
        directory = self._job_dir(job_id)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    # ------------------------------------------------------------------ #
    # Per-stage progress
    # ------------------------------------------------------------------ #
    def _set_stage(
        self,
        job: Job,
        stage: str,
        *,
        status: str | None = None,
        phase: str | None = None,
        progress: float | None = None,
        finished: bool = False,
        glossary: dict[str, Any] | None = None,
    ) -> None:
        """Update one stage in-place; caller holds the lock."""
        if stage not in STAGE_KEYS:
            return
        current = job.stages.setdefault(stage, _stage())
        if glossary is not None:
            # Отчёт о применённом словаре терминов (метка в UI этапа
            # саммари): источник и название приходят на старте, число
            # переданных терминов — после успешного завершения.
            current["glossary"] = glossary
        if status is not None:
            previous = current.get("status")
            current["status"] = status
            if status == STAGE_RUNNING and previous != STAGE_RUNNING:
                # Таймер ставится один раз при входе в «running»; тики прогресса
                # приходят с тем же статусом и не должны его перезапускать,
                # иначе elapsed_s измеряет лишь хвост этапа.
                current["elapsed_s"] = None
                current["started_at"] = utc_now()
                self._stage_started[(job.id, stage)] = time.perf_counter()
            elif status in {STAGE_DONE, STAGE_ERROR, STAGE_SKIPPED}:
                started = self._stage_started.pop((job.id, stage), None)
                if started is not None and current.get("elapsed_s") is None:
                    current["elapsed_s"] = round(max(time.perf_counter() - started, 0.0), 3)
                current["started_at"] = None
        if phase is not None:
            current["phase"] = phase
        if progress is not None:
            current["progress"] = max(0.0, min(float(progress), 1.0))
        if finished:
            current["progress"] = 1.0
            started = self._stage_started.pop((job.id, stage), None)
            if started is not None and current.get("elapsed_s") is None:
                current["elapsed_s"] = round(max(time.perf_counter() - started, 0.0), 3)
            current["started_at"] = None

    def _update_stage(
        self,
        job_id: str,
        stage: str,
        *,
        status: str | None = None,
        phase: str | None = None,
        progress: float | None = None,
        finished: bool = False,
        persist: bool = True,
        token: int | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if token is not None and not self._stage_token_current(job_id, stage, token):
                return
            self._set_stage(
                job,
                stage,
                status=status,
                phase=phase,
                progress=progress,
                finished=finished,
            )
            if persist:
                try:
                    self._db.upsert_job(asdict(job))
                except OSError:
                    log.exception("cannot persist stage %s for job %s", stage, job_id)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def _persist(self, job: Job) -> None:
        """Write job state to SQLite and keep job.json in sync."""
        self._db.upsert_job(asdict(job))
        self._write_job_json(job)

    def _write_job_json(self, job: Job) -> None:
        """Side-car JSON for external tooling; best-effort, never fatal."""
        try:
            directory = self._job_dir(job.id)
            directory.mkdir(parents=True, exist_ok=True)
            target = self._job_meta_path(job.id)
            tmp = target.with_suffix(".json.tmp")
            payload = json.dumps(asdict(job), ensure_ascii=False, indent=2)
            with tmp.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except OSError:
            log.exception("cannot write side-car job.json for %s", job.id)

    def _load_existing(self) -> None:
        """Load jobs from SQLite; migrate legacy job.json files on first run."""
        db_jobs = self._db.list_jobs()
        if db_jobs:
            for row in db_jobs:
                self._rehydrate(row)
            return

        # First run with SQLite: migrate any legacy per-job job.json files.
        if not self.results_dir.exists():
            return
        migrated = 0
        for directory in sorted(self.results_dir.iterdir(), reverse=True):
            if not directory.is_dir():
                continue
            meta = directory / "job.json"
            if not meta.is_file():
                continue
            try:
                payload = json.loads(meta.read_text(encoding="utf-8-sig"))
                job = Job.from_dict(payload)
            except (OSError, ValueError, TypeError) as exc:
                log.warning("cannot read legacy job metadata %s: %s", meta, exc)
                continue
            if job.status in ACTIVE_STATUSES:
                job.status = "error"
                job.phase = "Прервано"
                job.error = (
                    "Задача была прервана при закрытии приложения. Запустите её снова."
                )
                job.finished_at = utc_now()
            self._db.upsert_job(asdict(job))
            self._write_job_json(job)
            self._rehydrate(asdict(job))
            migrated += 1
        if migrated:
            log.info("migrated %d legacy job.json files to SQLite", migrated)

    def _rehydrate(self, row: dict[str, Any]) -> None:
        """Add a job row from SQLite into the in-memory index (metadata only)."""
        segments = row.get("segments")
        if isinstance(segments, str):
            try:
                segments = json.loads(segments)
            except (TypeError, ValueError):
                segments = []
        elif not isinstance(segments, list):
            segments = []
        row["segments"] = segments
        job = Job.from_dict(row)
        changed = self._backfill_stage_texts(job)
        if self._recover_interrupted(job):
            changed = True
        if self._purge_source_copies(job):
            changed = True
        if changed:
            try:
                self._db.upsert_job(asdict(job))
                self._write_job_json(job)
            except OSError:
                log.exception("cannot persist recovered job %s", job.id)
        with self._lock:
            self._jobs[job.id] = job

    @staticmethod
    def _backfill_stage_texts(job: Job) -> bool:
        """Rebuild per-stage texts for jobs created by older releases."""
        changed = False
        if not job.text_plain and job.text:
            # Old jobs only kept the raw text; the formatted stage-1
            # transcript cannot be recovered, so show the raw one.
            job.text_plain = job.text
            changed = True
        if not job.text_speakers and any(
            segment.get("speaker") for segment in job.segments
        ):
            job.text_speakers = export_txt(job.segments)
            changed = True
        if job.summary is not None and not job.summary_text:
            job.summary_text = format_summary(job.summary, title=job.filename)
            changed = True
        return changed

    @staticmethod
    def _recover_interrupted(job: Job) -> bool:
        """Reset stages that were left running when the previous process died."""
        changed = False
        if job.status in ACTIVE_STATUSES:
            job.status = "error"
            job.phase = "Ошибка"
            job.finished_at = utc_now()
            job.error = (
                "Задача была прервана при закрытии приложения. Запустите её снова."
            )
            changed = True
            for key in ("recognition", "diarization"):
                stage = job.stages[key]
                if stage["status"] == STAGE_RUNNING:
                    stage.update(
                        status=STAGE_ERROR, phase="Прервано", progress=1.0, started_at=None
                    )
                    changed = True
                elif stage["status"] == STAGE_PENDING:
                    stage.update(
                        status=STAGE_SKIPPED,
                        phase="Не выполнялась",
                        progress=0.0,
                        started_at=None,
                    )
                    changed = True
            if job.stages["summary"]["status"] in {STAGE_RUNNING, STAGE_PENDING}:
                job.stages["summary"].update(
                    status=STAGE_SKIPPED,
                    phase="Нет результата",
                    progress=0.0,
                    started_at=None,
                )
                changed = True
            return changed

        if job.status == "done":
            for key in ("recognition", "diarization"):
                stage = job.stages[key]
                if stage["status"] == STAGE_RUNNING:
                    stage.update(
                        status=STAGE_DONE, phase="Готово", progress=1.0, started_at=None
                    )
                    changed = True
            summary = job.stages["summary"]
            if summary["status"] == STAGE_RUNNING and job.summary is None:
                summary.update(
                    status=STAGE_ERROR,
                    phase="Саммаризация прервана при закрытии приложения.",
                    progress=1.0,
                    started_at=None,
                )
                changed = True
        return changed

    # ------------------------------------------------------------------ #
    # Submission
    # ------------------------------------------------------------------ #
    def submit(
        self,
        uploaded: Path,
        original_name: str,
        model_id: str,
        diarize_profile: str = "",
        original_path: str | Path | None = None,
        move_uploaded: bool = True,
    ) -> Job:
        filename = _safe_name(original_name)
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise JobValidationError(
                "Неподдерживаемый формат файла. Используйте mp3, mp4, m4a, wav, "
                "flac, ogg, opus, wmv, mkv, mov, webm или avi."
            )
        if not uploaded.is_file():
            raise JobValidationError("Загруженный файл не найден.")
        size = uploaded.stat().st_size
        if size <= 0:
            raise JobValidationError("Файл пуст.")
        if size > MAX_INPUT_BYTES:
            raise JobValidationError("Файл больше 4 ГБ.")

        job_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
        work_dir = self._paths.temp / "jobs" / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        if move_uploaded:
            # Upload goes to a temp folder owned by the job; a local file
            # queued by path stays where it is and is read from that spot.
            source = work_dir / f"input{suffix}"
            shutil.move(str(uploaded), source)
        else:
            source = uploaded

        # The job keeps only the path of the original file, not a copy: copies
        # quickly filled the disk.  When the original disappears (moved or
        # deleted), restarts fail with a clear error instead.
        resolved_original = ""
        if original_path:
            resolved = Path(original_path).expanduser()
            try:
                resolved_original = str(resolved.resolve())
            except OSError:
                resolved_original = str(resolved)
        elif not move_uploaded:
            resolved_original = str(source.resolve())

        job = Job(
            id=job_id,
            filename=filename,
            model=model_id,
            size_bytes=size,
            audio_format=suffix.lstrip("."),
            source_path=str(source),
            original_path=resolved_original,
            diarize_profile=diarize_profile or "",
        )
        settings = self._settings()
        self._set_stage(
            job,
            "diarization",
            status=STAGE_PENDING if settings.diarize_enabled else STAGE_SKIPPED,
            phase="Ожидает" if settings.diarize_enabled else "Отключена в настройках",
        )
        if settings.summarize_enabled:
            self._set_stage(
                job,
                "summary",
                status=STAGE_PENDING,
                phase="Ожидает распознавания",
                progress=0.0,
            )
        if not settings.recognize_immediately:
            job.paused = True
            job.phase = "Ожидает запуска"
            self._set_stage(job, "recognition", phase="Ожидает запуска")
        with self._lock:
            self._jobs[job.id] = job
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist new job %s", job.id)
        if not job.paused:
            # Задача встаёт в общую очередь: диспетчер запустит её, когда
            # освободится слот (настройка ``max_concurrent_jobs``).
            self.dispatch_queue()
        # Длительность известна почти сразу (заголовок WAV или ffmpeg-метаданные),
        # а не только после распознавания — щупаем в фоне, чтобы не тормозить add.
        threading.Thread(
            target=self._probe_duration,
            args=(job.id, source),
            daemon=True,
            name=f"duration-{job.id}",
        ).start()
        return job

    def _probe_duration(self, job_id: str, source: Path) -> None:
        """Заполнить ``duration_s`` сразу после добавления файла.

        WAV — из заголовка, остальное — из метаданных ffmpeg (быстрое чтение,
        без конвертации).  Фон в фоне: неудача или недоступный ffmpeg не
        ломают добавление — длительность появится после распознавания, как
        раньше.
        """
        duration = None
        if source.suffix.lower() == ".wav":
            duration = wav_duration(source)
        if duration is None:
            duration = self._probe_duration_ffmpeg(source)
        if duration is None or duration <= 0:
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.duration_s is not None:
                return
            job.duration_s = round(duration, 3)
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist duration for %s", job_id)

    def _probe_duration_ffmpeg(self, source: Path) -> float | None:
        """Длительность из метаданных ffmpeg (``Duration: HH:MM:SS.ms``)."""
        found = ffmpeg_runtime.find_ffmpeg(self._paths)
        if found is None:
            return None
        try:
            completed = subprocess.run(
                [
                    str(found),
                    "-nostdin",
                    "-hide_banner",
                    "-i",
                    str(source),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=30,
                creationflags=CREATE_NO_WINDOW,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            log.warning("cannot probe duration of %s", source, exc_info=True)
            return None
        match = re.search(
            r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
            completed.stderr.decode("utf-8", errors="replace"),
        )
        if match is None:
            return None
        hours, minutes, seconds = match.groups()
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    # ------------------------------------------------------------------ #
    # Задачи из live-сессий (распознавание в реальном времени)
    # ------------------------------------------------------------------ #
    def vad_overrides(self) -> tuple[float, int, float, int]:
        """Публичный доступ к калиброванным VAD-опциям (для live-сессий)."""
        return self._effective_vad_overrides()

    def create_live_job(
        self,
        *,
        recording: Path | None,
        filename: str,
        model_id: str,
        duration_s: float,
        elapsed_s: float,
        segments: list[dict[str, Any]],
        text: str,
    ) -> Job:
        """Создать задачу из live-сессии: распознавание уже готово.

        Запись кладётся в рабочую папку задачи, как загруженный файл, под
        реальным контейнером (MP3 обычный случай, WAV — fallback без ffmpeg);
        этап распознавания отмечается готовым, диаризация и саммаризация
        идут по обычным правилам автоконвейера (настройки «Диаризация» и
        «Автоматически запускать суммаризацию»).
        """
        settings = self._settings()
        job_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
        work_dir = self._paths.temp / "jobs" / job_id
        work_dir.mkdir(parents=True, exist_ok=True)
        source: Path | None = None
        if recording is not None:
            # Формат задачи — суффикс записи: MP3-запись, переименованная в
            # input.wav, показывалась в UI как «Wav», хотя контейнер MP3.
            source = work_dir / f"input{recording.suffix.lower() or '.wav'}"
            shutil.move(str(recording), source)
        job = Job(
            id=job_id,
            filename=_safe_name(filename),
            model=model_id,
            status="done",
            phase="Готово",
            progress=1.0,
            size_bytes=source.stat().st_size if source else 0,
            audio_format=source.suffix.lstrip(".").lower() if source else "",
            duration_s=round(duration_s, 3) if duration_s > 0 else None,
            elapsed_s=round(elapsed_s, 3) if elapsed_s > 0 else None,
            rtf=round(duration_s / elapsed_s, 2) if elapsed_s > 0 and duration_s > 0 else None,
            segments=list(segments),
            text=text,
            source_path=str(source) if source else None,
        )
        transcript_text = export_txt(list(segments)) or text
        transcript_path = self._job_dir(job_id) / "transcript.txt"
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        transcript_path.write_text(transcript_text + "\n", encoding="utf-8", newline="\n")
        job.result_file = str(transcript_path)
        # Этап 1 — готовый простой транскрипт; диаризация перепишет в
        # text_speakers, когда (и если) запустится автоконвейером.
        job.text_plain = transcript_text
        job.text_speakers = ""
        job.summary_text = ""
        self._set_stage(job, "recognition", status=STAGE_DONE, phase="Готово", finished=True)
        job.stages["recognition"]["elapsed_s"] = round(elapsed_s, 3) if elapsed_s > 0 else None
        auto_diarize = False
        if settings.diarize_enabled and segments:
            auto_diarize = True
            self._set_stage(
                job,
                "diarization",
                status=STAGE_PENDING,
                phase="Ожидает запуска",
                progress=0.0,
            )
        elif not settings.diarize_enabled:
            self._set_stage(
                job,
                "diarization",
                status=STAGE_SKIPPED,
                phase="Отключена в настройках",
                progress=0.0,
            )
        else:
            self._set_stage(
                job,
                "diarization",
                status=STAGE_SKIPPED,
                phase="Нет сегментов",
                progress=0.0,
            )
        has_text = bool(text.strip())
        auto_summary = False
        if settings.summarize_enabled and has_text:
            if self._summary_runner is None:
                self._set_stage(
                    job,
                    "summary",
                    status=STAGE_ERROR,
                    phase=(
                        "Саммари не настроено. Выберите провайдера и "
                        "модель в настройках саммари."
                    ),
                    progress=1.0,
                )
            else:
                auto_summary = True
                self._set_stage(
                    job,
                    "summary",
                    status=STAGE_PENDING,
                    phase="Ожидает диаризации" if auto_diarize else "Ожидает запуска",
                    progress=0.0,
                )
        elif has_text:
            self._set_stage(
                job,
                "summary",
                status=STAGE_PENDING,
                phase="Можно запросить",
                progress=0.0,
            )
        else:
            self._set_stage(
                job,
                "summary",
                status=STAGE_SKIPPED,
                phase="Нет текста",
                progress=0.0,
            )
        job.pipeline_active = auto_diarize or auto_summary
        with self._lock:
            self._jobs[job.id] = job
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist live job %s", job.id)
        if auto_diarize:
            try:
                self._start_diarization(job_id, auto=True)
            except Exception as exc:  # keep transcript; summary can still run
                log.exception("cannot queue diarization for live job %s", job_id)
                self.fail_diarization(job_id, f"Диаризация: {exc}")
                if auto_summary:
                    try:
                        self._start_summary(job_id, auto=True)
                    except Exception:
                        log.exception("cannot auto-start summary for live job %s", job_id)
                        self._pipeline_finished(job_id)
                else:
                    self._pipeline_finished(job_id)
        elif auto_summary:
            try:
                self._start_summary(job_id, auto=True)
            except Exception:
                log.exception("cannot auto-start summary for live job %s", job_id)
                self._pipeline_finished(job_id)
        log.info("live job created: %s (%s)", job.id, job.filename)
        return job

    def _prepare_run_source(self, job: Job) -> tuple[Path, Path]:
        """Вернуть ``(исходник, рабочая папка)`` для запуска задачи."""
        work_dir = self._paths.temp / "jobs" / job.id
        work_dir.mkdir(parents=True, exist_ok=True)
        candidates = [path for path in work_dir.glob("input.*") if path.is_file()]
        if candidates:
            return candidates[0], work_dir
        stored = self._stored_source(job)
        if stored is None:
            hint = job.original_path or job.filename
            raise FileNotFoundError(
                f"Исходный файл перемещён или удалён: {hint}. "
                "Добавьте файл в очередь заново."
            )
        source = work_dir / f"input{stored.suffix}"
        shutil.copy2(stored, source)
        return source, work_dir

    def start(self, job_id: str) -> Job:
        """Start a job that was queued but not auto-started.

        Jobs are paused when ``recognize_immediately`` is disabled.  Calling
        this for a job that is already scheduled is a no-op.  Задача встаёт
        в общую очередь: слот освобождается — диспетчер её запускает.
        """
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            if job.status != "queued":
                raise ValueError(
                    f"Запустить можно только задачу в очереди (статус '{job.status}')."
                )
            if not job.paused:
                return job

            # Подготовка здесь — и валидация (нет исходника — понятная ошибка),
            # и прогрев: диспетчер найдёт уже скопированный input.* и не будет
            # копировать файл второй раз.
            self._prepare_run_source(job)
            job.paused = False
            job.phase = "В очереди"
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist started job %s", job.id)
        self.dispatch_queue()
        log.info("job %s started manually", job_id)
        return job

    def dispatch_queue(self) -> None:
        """Запустить ожидающие задачи в порядке очереди в пределах лимита.

        Лимит — настройка ``max_concurrent_jobs`` (по умолчанию 1: задачи
        выполняются строго по одной).  Занятый слот — задача со статусом
        ``running`` либо уже поставленная воркеру (future в ``_futures``):
        между постановкой и стартом воркера статус ещё ``queued``.
        """
        try:
            limit = max(1, int(self._settings().max_concurrent_jobs))
        except Exception:  # settings provider is user code; never break the queue
            log.exception("cannot read max_concurrent_jobs; assuming 1")
            limit = 1
        started = 0
        while True:
            with self._lock:
                busy = sum(
                    1
                    for job_id, job in self._jobs.items()
                    if job.status == "running"
                    or (
                        job.status == "queued"
                        and not job.paused
                        and job_id in self._futures
                    )
                )
                if busy >= limit:
                    break
                job = min(
                    (
                        item
                        for item in self._jobs.values()
                        if item.status == "queued"
                        and not item.paused
                        and item.id not in self._futures
                    ),
                    key=lambda item: (item.created_at, item.id),
                    default=None,
                )
                if job is None:
                    break
                try:
                    source, work_dir = self._prepare_run_source(job)
                except Exception as exc:
                    log.exception("cannot prepare source for %s", job.id)
                    job.status = "error"
                    job.phase = "Ошибка"
                    job.error = str(exc)
                    job.finished_at = utc_now()
                    try:
                        self._persist(job)
                    except OSError:
                        log.exception("cannot persist failed job %s", job.id)
                    continue
                job.paused = False
                self._begin_run(job.id, source, work_dir)
            started += 1
        if started:
            log.info("queue dispatched %d job(s) (limit %d)", started, limit)

    # ------------------------------------------------------------------ #
    # Cancel / retry
    # ------------------------------------------------------------------ #
    def cancel(self, job_id: str) -> None:
        """Отменить задачу (queued или running)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            if job.status not in ACTIVE_STATUSES:
                raise ValueError(
                    f"Нельзя отменить задачу со статусом '{job.status}'."
                )
            event = self._cancel_events.get(job_id)
            if event is not None:
                event.set()
            self._stop_stage_worker(job_id, "diarization")
            self._stop_stage_worker(job_id, "summary")
            future = self._futures.pop(job_id, None)
            was_cancelled = False
            if future is not None:
                was_cancelled = future.cancel()
            job.status = "cancelled"
            job.phase = "Отменено"
            job.finished_at = utc_now()
            job.error = "Задача отменена пользователем."
            if job.stages["recognition"]["status"] in {STAGE_RUNNING, STAGE_PENDING}:
                self._set_stage(
                    job,
                    "recognition",
                    status=STAGE_SKIPPED,
                    phase="Отменено",
                    progress=0.0,
                )
            if job.stages["diarization"]["status"] in {STAGE_RUNNING, STAGE_PENDING}:
                self._set_stage(
                    job,
                    "diarization",
                    status=STAGE_SKIPPED,
                    phase="Отменено",
                    progress=0.0,
                )
            if job.stages["summary"]["status"] in {STAGE_RUNNING, STAGE_PENDING}:
                self._set_stage(
                    job,
                    "summary",
                    status=STAGE_SKIPPED,
                    phase="Отменено",
                    progress=0.0,
                )
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist cancelled job %s", job_id)
            # A running worker cleans its own temporary directory in ``_run``;
            # deleting it here used to race with ffmpeg/ASR and produce a
            # spurious "job failed" state after the user had cancelled.
            if future is None or was_cancelled or future.done():
                jobs_temp = self._paths.temp / "jobs"
                for work_dir in jobs_temp.glob(f"{job_id}*"):
                    if work_dir.is_dir():
                        self._cleanup_source(work_dir)
        # Слот освободился — очередь продолжает работу.
        self.dispatch_queue()

    def retry(self, job_id: str) -> Job:
        """Restart the *same* task after an error or cancellation.

        The job id is preserved so the UI, notifications and result folder keep
        pointing at the same item.  A fresh generation token prevents the old
        (possibly still stopping) worker from overwriting the new run.
        """
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            if job.status not in {"error", "cancelled"}:
                raise ValueError(
                    f"Повтор доступен только для задач со статусом 'error' или "
                    f"'cancelled', получено '{job.status}'."
                )
            if self._stored_source(job) is None:
                hint = job.original_path or job.filename
                raise FileNotFoundError(
                    f"Исходный файл перемещён или удалён: {hint}. "
                    "Добавьте файл в очередь заново, чтобы повторить задачу."
                )
        log.info("job %s retried in place", job_id)
        return self.restart_recognition(job_id)

    # ------------------------------------------------------------------ #
    # Worker
    # ------------------------------------------------------------------ #
    def _run(self, job_id: str, source: Path, work_dir: Path, token: int) -> None:
        settings = self._settings()
        with self._lock:
            if not self._token_current(job_id, token):
                self._cleanup_source(work_dir)
                return
            job = self._jobs.get(job_id)
            if job is None or job.status == "cancelled":
                self._cleanup_source(work_dir)
                return
            job.status = "running"
            job.phase = "Запуск"
            job.started_at = utc_now()
            job.progress = 0.02
            self._set_stage(
                job, "recognition", status=STAGE_RUNNING, phase="Запуск", progress=0.02
            )
            if settings.diarize_enabled:
                self._set_stage(
                    job,
                    "diarization",
                    status=STAGE_PENDING,
                    phase="Ожидает распознавания",
                    progress=0.0,
                )
            else:
                self._set_stage(
                    job,
                    "diarization",
                    status=STAGE_SKIPPED,
                    phase="Отключена в настройках",
                    progress=0.0,
                )
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist started job %s", job.id)

        def check_cancel() -> None:
            if not self._token_current(job_id, token) or self._cancel_requested(job_id):
                raise JobCancelled()

        def progress(value: float, phase: str) -> None:
            check_cancel()
            with self._lock:
                current = self._jobs.get(job_id)
                if (
                    current is None
                    or current.status == "cancelled"
                    or not self._token_current(job_id, token)
                ):
                    raise JobCancelled()
                current.progress = max(current.progress, min(max(value, 0.0), 0.99))
                current.phase = phase
                try:
                    self._db.upsert_job(asdict(current))
                except OSError:
                    log.exception("cannot persist progress for job %s", job_id)

        def stage_progress(stage: str, value: float, phase: str) -> None:
            check_cancel()
            self._update_stage(
                job_id,
                stage,
                status=STAGE_RUNNING,
                progress=value,
                phase=phase,
                token=token,
            )

        try:
            ffmpeg = self._resolve_ffmpeg(source, progress=progress, cancel=check_cancel)
            vad_threshold, vad_min_speech_ms, vad_min_silence_ms, vad_speech_pad_ms = (
                self._effective_vad_overrides()
            )
            result = self._transcriber(
                source,
                model_id=job.model,
                cpu_threads=settings.cpu_threads,
                ffmpeg=ffmpeg,
                work_dir=work_dir,
                progress=progress,
                stage_progress=stage_progress,
                vad_enabled=settings.vad_enabled,
                vad_model=settings.vad_model,
                vad_max_segment_s=settings.vad_max_segment_s,
                vad_min_silence_ms=vad_min_silence_ms,
                vad_speech_pad_ms=vad_speech_pad_ms,
                vad_threshold=vad_threshold,
                vad_min_speech_duration_ms=vad_min_speech_ms,
                asr_language=settings.asr_language,
                # Diarization is an independent stage; the recognition worker
                # must never block on it so it can be stopped/restarted alone.
                diarize_enabled=False,
                diarize_model=settings.diarize_model,
                diarize_model_path=settings.diarize_model_path,
                models_dir=self._paths.models,
            )
            segment_payload = [asdict(segment) for segment in result.segments]
            transcript_text = export_txt(segment_payload) or result.text
            transcript_path = self._job_dir(job_id) / "transcript.txt"
            auto_diarize = False
            auto_summary = False
            stale = False
            with self._lock:
                job = self._jobs.get(job_id)
                if (
                    job is None
                    or job.status == "cancelled"
                    or not self._token_current(job_id, token)
                ):
                    stale = True
                else:
                    transcript_path.parent.mkdir(parents=True, exist_ok=True)
                    transcript_path.write_text(
                        transcript_text + "\n", encoding="utf-8", newline="\n"
                    )
                    job.status = "done"
                    job.phase = "Готово"
                    job.progress = 1.0
                    job.finished_at = utc_now()
                    job.text = result.text
                    job.duration_s = result.duration_s
                    job.elapsed_s = result.elapsed_s
                    job.rtf = result.rtf
                    job.segments = segment_payload
                    job.result_file = str(transcript_path)
                    # Stage 1 result: the plain transcript, saved as its own
                    # file and field so diarization cannot overwrite it.
                    job.text_plain = transcript_text
                    job.text_speakers = ""
                    job.summary_text = ""
                    for stale_name in ("transcript_speakers.txt", "summary.md"):
                        try:
                            self._stage_file_path(job_id, stale_name).unlink(
                                missing_ok=True
                            )
                        except OSError:
                            log.exception("cannot remove stale %s for %s", stale_name, job_id)
                    self._set_stage(
                        job,
                        "recognition",
                        status=STAGE_DONE,
                        phase="Готово",
                        progress=1.0,
                        finished=True,
                    )
                    if settings.diarize_enabled and result.segments:
                        auto_diarize = True
                        self._set_stage(
                            job,
                            "diarization",
                            status=STAGE_PENDING,
                            phase="Ожидает запуска",
                            progress=0.0,
                        )
                    elif not settings.diarize_enabled:
                        self._set_stage(
                            job,
                            "diarization",
                            status=STAGE_SKIPPED,
                            phase="Отключена в настройках",
                            progress=0.0,
                        )
                    else:
                        self._set_stage(
                            job,
                            "diarization",
                            status=STAGE_SKIPPED,
                            phase="Нет сегментов",
                            progress=0.0,
                        )

                    has_text = bool(result.text.strip())
                    if settings.summarize_enabled and has_text:
                        if self._summary_runner is None:
                            self._set_stage(
                                job,
                                "summary",
                                status=STAGE_ERROR,
                                phase=(
                                    "Саммари не настроено. Выберите провайдера и "
                                    "модель в настройках саммари."
                                ),
                                progress=1.0,
                            )
                        else:
                            auto_summary = True
                            self._set_stage(
                                job,
                                "summary",
                                status=STAGE_PENDING,
                                phase=(
                                    "Ожидает диаризации"
                                    if auto_diarize
                                    else "Ожидает запуска"
                                ),
                                progress=0.0,
                            )
                    elif has_text:
                        self._set_stage(
                            job,
                            "summary",
                            status=STAGE_PENDING,
                            phase="Можно запросить",
                            progress=0.0,
                        )
                    else:
                        self._set_stage(
                            job,
                            "summary",
                            status=STAGE_SKIPPED,
                            phase="Нет текста",
                            progress=0.0,
                        )
                    # Автоконвейер продолжается — тост о завершении уйдёт
                    # после последнего его этапа (см. pipeline_active).
                    job.pipeline_active = auto_diarize or auto_summary
                    try:
                        self._persist(job)
                    except OSError:
                        log.exception("cannot persist finished job %s", job.id)
            if stale:
                self._cleanup_source(work_dir)
                return
            # Компактный MP3 для прослушивания в проверке спикеров: оригинал —
            # часто видеофайл на сотни мегабайт или контейнер, который WebView2
            # не проигрывает.  Кодируем ДО запуска диаризации и очистки
            # temp-папки: и диаризация, и кодек читают один и тот же source.
            self._make_review_audio(job_id, source, ffmpeg)
            # Нормализованный WAV — в папку задачи: из него работают
            # перезапуски стадий после чистки temp-копии исходника.
            self._store_normalized_audio(job_id, work_dir)
            # Рабочая папка удаляется сразу, только когда диаризации не будет:
            # если источник — temp-копия файла в этой папке (загрузка в окне,
            # live-сессия), воркер диаризации читает именно его, и очистку
            # выполняет он по завершении этапа (раньше папка удалялась сразу
            # после запуска этапа, и диаризация на загруженных файлах ловила
            # «ffmpeg не смог прочитать файл: No such file or directory»).
            defer_cleanup = auto_diarize and source.parent == work_dir
            if not settings.keep_extracted_audio and not defer_cleanup:
                self._cleanup_source(work_dir)
            if auto_diarize:
                try:
                    self._start_diarization(
                        job_id,
                        auto=True,
                        source_dir=work_dir if defer_cleanup else None,
                    )
                except Exception as exc:  # keep transcript; summary can still run
                    log.exception("cannot queue diarization for %s", job_id)
                    self.fail_diarization(job_id, f"Диаризация: {exc}")
                    if auto_summary:
                        self._start_summary(job_id, auto=True)
                    else:
                        self._pipeline_finished(job_id)
            elif auto_summary:
                self._start_summary(job_id, auto=True)
        except JobCancelled:
            log.info("job %s stopped after cancellation", job_id)
            self._cleanup_source(work_dir)
        except Exception as exc:  # worker boundary: never let a job kill the queue
            message = (
                str(exc)
                if isinstance(exc, (AsrError, AudioError))
                else f"Ошибка обработки: {exc}"
            )
            log.exception("job %s failed: %s", job_id, exc)
            stale = False
            with self._lock:
                job = self._jobs.get(job_id)
                if (
                    job is None
                    or job.status == "cancelled"
                    or not self._token_current(job_id, token)
                ):
                    stale = True
                else:
                    job.status = "error"
                    job.phase = "Ошибка"
                    job.progress = 1.0
                    job.error = message
                    job.finished_at = utc_now()
                    # Ошибка распознавания — конец задачи: уведомление уходит
                    # сейчас, ждать автоконвейер нечего.
                    job.pipeline_active = False
                    self._set_stage(
                        job,
                        "recognition",
                        status=STAGE_ERROR,
                        phase="Ошибка",
                        progress=1.0,
                    )
                    if job.stages["diarization"]["status"] == STAGE_RUNNING:
                        self._set_stage(
                            job,
                            "diarization",
                            status=STAGE_ERROR,
                            phase="Прервано",
                            progress=1.0,
                        )
                    elif job.stages["diarization"]["status"] == STAGE_PENDING:
                        self._set_stage(
                            job,
                            "diarization",
                            status=STAGE_SKIPPED,
                            phase="Не выполнялась",
                            progress=0.0,
                        )
                    if job.stages["summary"]["status"] == STAGE_PENDING:
                        self._set_stage(
                            job,
                            "summary",
                            status=STAGE_SKIPPED,
                            phase="Нет результата",
                            progress=0.0,
                        )
                    try:
                        self._persist(job)
                    except OSError:
                        log.exception("cannot persist failed job %s", job.id)
            if stale:
                self._cleanup_source(work_dir)
                return
            if not settings.keep_extracted_audio:
                self._cleanup_source(work_dir)

    @staticmethod
    def _cleanup_source(work_dir: Path) -> None:
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
        except OSError:
            log.warning("cannot remove temporary job directory %s", work_dir)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            # Prefer the authoritative SQLite state, merged with in-memory jobs
            # (freshly submitted ones that may not be committed yet).
            rows = self._db.list_jobs()
            jobs = [Job.from_dict(row) for row in rows]
            for job in self._jobs.values():
                if job.id not in {j.id for j in jobs}:
                    jobs.append(job)
            jobs.sort(key=lambda item: item.created_at, reverse=True)
            return [job.as_dict_summary() for job in jobs]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return job
            row = self._db.get_job(job_id)
            if row is None:
                return None
            job = Job.from_dict(row)
            self._jobs[job.id] = job
            return job

    def result_path(self, job_id: str) -> Path | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                job = self.get(job_id)
            if job is None or job.status != "done" or not job.result_file:
                return None
            path = Path(job.result_file)
            return path if path.is_file() else None

    def _review_audio_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "review.mp3"

    def _make_review_audio(self, job_id: str, source: Path, ffmpeg: str | None) -> None:
        """Encode the compact MP3 for the review player.

        Best effort: any failure (no ffmpeg, exotic input, disk error) is
        logged and the player falls back to the original file.
        """
        try:
            encode_review_mp3(source, self._review_audio_path(job_id), ffmpeg=ffmpeg)
        except Exception:
            log.exception("cannot encode review audio for %s", job_id)

    def _store_normalized_audio(self, job_id: str, work_dir: Path) -> None:
        """Keep the normalized WAV in the job folder for stage restarts.

        Best effort, как и _make_review_audio: без сохранённого аудио
        перезапуск стадий на загруженных файлах упирается в «Исходный файл
        перемещён или удалён» (temp-копия чистится после задачи).
        """
        src = work_dir / "normalized-16k-mono.wav"
        if not src.is_file():
            return
        dst = self._job_dir(job_id) / "normalized-16k-mono.wav"
        try:
            shutil.move(str(src), str(dst))
        except OSError:
            log.exception("cannot store normalized audio for %s", job_id)

    def ensure_review_audio(self, job_id: str) -> Path | None:
        """Return the review MP3, encoding it on demand for older jobs.

        Jobs recognised before the review player existed have no MP3 yet; the
        first open of the review mode converts once and the copy is cached in
        the job's results folder.  ``None`` means "serve the original file".
        """
        path = self._review_audio_path(job_id)
        if path.is_file():
            return path
        if self.get(job_id) is None:
            return None
        try:
            source = self.source_file(job_id)
        except FileNotFoundError:
            return None
        try:
            ffmpeg = self._resolve_ffmpeg(source)
        except AudioError:
            log.exception("cannot resolve ffmpeg for review audio of %s", job_id)
            return None
        self._make_review_audio(job_id, source, ffmpeg)
        return path if path.is_file() else None

    def export_result(
        self, job_id: str, format: str, view: str | None = None
    ) -> tuple[Path, str, str]:
        """Export a finished job in *format*.

        Returns ``(file_path, download_name, content_type)``.  The exported
        file is written to the job's results folder next to ``transcript.txt``.
        *view* selects the saved result: "summary", "diarization" or the
        default plain transcript ("recognition"/None).
        """
        job = self._finished_job(job_id)
        content = self._export_content(job, format, view=view)

        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(job.filename).stem or "transcript"
        ext = EXPORT_DOWNLOAD_NAMES[format]
        out_path = job_dir / f"{stem}{ext}"
        out_path.write_text(content, encoding="utf-8", newline="\n")
        return out_path, EXPORT_DOWNLOAD_NAMES[format], EXPORT_CONTENT_TYPES[format]

    def _finished_job(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise FileNotFoundError("Задача не найдена.")
            if job.status != "done":
                raise JobNotFinished(
                    "Задача ещё не завершена."
                )
            return job

    def _export_content(
        self, job: Job, format: str, view: str | None = None
    ) -> str:
        from airec.asr.export import export, format_summary

        view = view or "recognition"
        if view == "summary":
            if job.summary is None:
                raise FileNotFoundError(f"У задачи нет саммари: {job.id}")
            # The saved summary is a text document, not a segment export.
            if format == "json":
                return json.dumps(
                    job.summary or {}, ensure_ascii=False, indent=2
                )
            return format_summary(job.summary, title=job.filename)
        if view == "review":
            # Отчёт режима проверки — всегда JSON (формат отчёта фиксирован).
            stored = self.load_review(job.id)
            report = (
                stored
                if stored is not None
                else self._review_report(job, [])
            )
            return json.dumps(report, ensure_ascii=False, indent=2)
        if view == "diarization":
            segments = [
                {**segment, "speaker": segment.get("speaker") or "Спикер ?"}
                for segment in (job.segments or [])
                if segment.get("text", "").strip()
            ]
        else:
            segments = job.segments or []
        return export(
            segments,
            format,
            metadata={
                "job_id": job.id,
                "filename": job.filename,
                "model": job.model,
                "duration_s": job.duration_s,
                "speaker_count": len(
                    {s.get("speaker") for s in segments if s.get("speaker")}
                ),
                "summary": job.summary,
            },
        )

    def save_result(
        self,
        job_id: str,
        target: Path,
        format: str | None = None,
        view: str | None = None,
    ) -> Path:
        """Write the shown result to an arbitrary user-chosen path.

        When *format* is omitted it is inferred from the target extension; a
        directory target gets a sensible default file name.  *view* selects
        the saved result: "summary", "diarization" or the plain transcript.
        """
        job = self._finished_job(job_id)
        target = Path(target).expanduser()
        if target.is_dir():
            stem = Path(job.filename).stem or "transcript"
            target = target / f"{stem}{EXPORT_EXTENSIONS.get(format or 'txt', '.txt')}"
        suffix = target.suffix.lower().lstrip(".")
        if format is None:
            format = suffix if suffix in EXPORT_EXTENSIONS else "txt"
        if format not in EXPORT_EXTENSIONS:
            raise ValueError(f"Неизвестный формат экспорта: {format}")
        if format is not None:
            # The UI/dialog may leave a different extension (for example the
            # user picked "all files" or typed .txt while SRT is selected).
            target = target.with_suffix(EXPORT_EXTENSIONS[format])
        content = self._export_content(job, format, view=view)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        log.info("job %s saved as %s (%s)", job_id, target, EXPORT_DOWNLOAD_NAMES[format])
        return target

    # ------------------------------------------------------------------ #
    # Speaker review (диагностический режим проверки спикеров)
    # ------------------------------------------------------------------ #
    def review_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / REVIEW_FILE_NAME

    def load_review(self, job_id: str) -> dict[str, Any] | None:
        """Stored review report, or ``None`` when the user has not saved one."""
        self._finished_job(job_id)
        path = self.review_path(job_id)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.exception("cannot read review file for %s", job_id)
            return None
        return payload if isinstance(payload, dict) else None

    def save_review(
        self,
        job_id: str,
        corrections: list[dict[str, Any]],
        speaker_names: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Validate *corrections*/*speaker_names* against the job and store it.

        Принимаются только исправления ({index, correct, comment}) и имена
        спикеров ({метка: имя}); остальное (исходная разметка, статистика,
        снимок настроек) досчитывается от задачи — системная разметка в
        job.segments не меняется.  ``speaker_names=None`` оставляет прежние
        имена, словарь — заменяет (пустое значение убирает имя).
        """
        job = self._finished_job(job_id)
        existing = self.load_review(job_id)
        created_at = (
            existing.get("created_at")
            if isinstance(existing, dict) and existing.get("created_at")
            else utc_now()
        )
        previous_names = (
            existing.get("speaker_names")
            if isinstance(existing, dict) and isinstance(existing.get("speaker_names"), dict)
            else {}
        )
        previous_corrections = (
            {
                c["index"]: c["correct"]
                for c in existing.get("corrections", [])
                if isinstance(c, dict) and "index" in c and "correct" in c
            }
            if isinstance(existing, dict)
            else {}
        )
        report = self._review_report(job, corrections, speaker_names, previous_names)
        report["created_at"] = created_at
        report["updated_at"] = utc_now()

        path = self.review_path(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        os.replace(tmp, path)
        log.info(
            "review saved for %s: %d correction(s), %d name(s)",
            job_id,
            len(report["corrections"]),
            len(report["speaker_names"]),
        )
        corrections_map = {c["index"]: c["correct"] for c in report["corrections"]}
        # Имена и исправления применяются атомарно: текст с диаризацией
        # строится заново из исходной разметки + исправлений (объединения
        # реплик) + имён.  Раньше ветка изменившихся имён пересобирала
        # текст без исправлений — объединённые реплики оставались под
        # старой меткой, и выглядело это как «имена не применились».
        #
        # Перегенерация саммари запускается только когда имена или
        # исправления реально изменились: повторное сохранение без правок
        # (зашёл в проверку спикеров и вышел) саммари не трогает.  Готовое
        # саммари при этом не сбрасывается — старый результат виден, пока
        # идёт перегенерация, и подменяется только готовым новым.
        changed = (
            report["speaker_names"] != previous_names
            or corrections_map != previous_corrections
        )
        self._apply_speaker_names(
            job_id,
            report["speaker_names"],
            corrections_map,
            rerun_summary=changed,
        )
        return report

    def _apply_speaker_names(
        self,
        job_id: str,
        names: dict[str, str],
        corrections: dict[int, str] | None = None,
        *,
        rerun_summary: bool = True,
    ) -> None:
        """Перерисовать текст с диаризацией под правкой; саммари не стираем.

        Имена и исправления — слой отображения поверх системных меток:
        сегменты не трогаем, но text_speakers, transcript_speakers.txt и
        вход саммаризации меняются.  *corrections* — позиция фрагмента с
        текстом (та же нумерация, что в отчёте проверки) → правильная метка.
        *rerun_summary=True* ставит готовое саммари на перегенерацию — без
        сброса: старый результат виден, пока идёт перегенерация, и
        подменяется только готовым новым.  False — не трогает саммари
        (правки не меняли вход саммаризации).
        """
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None or current.status != "done":
                return
            # Позиции фрагментов с текстом — тот же список, что в отчёте.
            fragment_indices = [
                index
                for index, segment in enumerate(current.segments)
                if str(segment.get("text", "")).strip()
            ]
            overrides = {
                fragment_indices[position]: correct
                for position, correct in (corrections or {}).items()
                if 0 <= position < len(fragment_indices)
            }
            display = [
                dict(segment, speaker=overrides[index])
                if index in overrides
                else segment
                for index, segment in enumerate(current.segments)
            ]
            speakers = {s.get("speaker") for s in display if s.get("speaker")}
            speakers_text = (
                export_txt(display, speaker_names=names) if speakers else ""
            )
            current.text_speakers = speakers_text if speakers else ""
            if speakers:
                speakers_path = self._stage_file_path(job_id, "transcript_speakers.txt")
                speakers_path.parent.mkdir(parents=True, exist_ok=True)
                speakers_path.write_text(speakers_text + "\n", encoding="utf-8", newline="\n")
            if rerun_summary and current.summary is not None:
                # Вход саммаризации изменился — перегенерировать.  Готовое
                # саммари остаётся: сброс только после готовности нового.
                settings = self._settings()
                if settings.summarize_enabled and current.text.strip():
                    self._set_stage(
                        current,
                        "summary",
                        status=STAGE_PENDING,
                        phase="Ожидает запуска",
                        progress=0.0,
                    )
            try:
                self._persist(current)
            except OSError:
                log.exception("cannot persist speaker names for %s", job_id)
        # Текст обновлён — саммаризация, поставленная в очередь этим же
        # сохранением, обязана перезапуститься на этой версии; иначе она
        # навсегда остаётся в «Ожидает запуска».
        self._maybe_auto_summary(job_id)

    def _review_report(
        self,
        job: Job,
        corrections: list[dict[str, Any]],
        speaker_names: dict[str, str] | None = None,
        previous_names: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the full report: system labels + user corrections + stats.

        Фрагменты — сегменты с непустым текстом, в порядке задачи; *index*
        в исправлении — позиция в этом списке (UI показывает тот же список).
        """
        fragments = [
            (index, segment)
            for index, segment in enumerate(job.segments)
            if str(segment.get("text", "")).strip()
        ]
        labels: dict[int, str] = {}
        for position, (_index, segment) in enumerate(fragments):
            speaker = segment.get("speaker")
            labels[position] = str(speaker) if speaker else ""

        known = {label for label in labels.values() if label}

        def _next_label(current: set[str]) -> str:
            """Следующий свободный номер: «Спикер N+1» по максимуму введённого."""
            numbers = [
                int(match.group(1))
                for label in current
                if (match := re.fullmatch(r"Спикер (\d+)", label)) is not None
            ]
            return f"Спикер {max(numbers, default=0) + 1}"

        validated: list[dict[str, Any]] = []
        seen: set[int] = set()
        for correction in corrections:
            if not isinstance(correction, dict):
                raise ValueError("Каждое исправление должно быть объектом.")
            position = correction.get("index")
            correct = str(correction.get("correct", "")).strip()
            if not isinstance(position, int) or position < 0 or position >= len(fragments):
                raise ValueError(f"Неизвестный номер отрывка: {position!r}")
            if position in seen:
                raise ValueError(f"Отрывок {position} указан дважды.")
            seen.add(position)
            if not correct:
                raise ValueError("Не указан правильный спикер.")
            # «Шум» — псевдоспикер из режима проверки: реплика не принадлежит
            # отдельному человеку и в тексте прицепится к соседним спикерам.
            if (
                correct not in known
                and correct != _next_label(known)
                and correct != NOISE_LABEL
            ):
                raise ValueError(
                    f"Спикер «{correct}» не входит в разметку задачи "
                    f"(новым может быть только «{_next_label(known)}»)."
                )
            # Введённая метка сразу действительна и для следующих исправлений.
            known.add(correct)
            segment = fragments[position][1]
            validated.append(
                {
                    "index": position,
                    "start_s": segment.get("start_s"),
                    "end_s": segment.get("end_s"),
                    "text": str(segment.get("text", "")).strip(),
                    "assigned": labels[position],
                    "correct": correct,
                    "comment": str(correction.get("comment", "")).strip(),
                }
            )

        corrected_labels = dict(labels)
        for correction in validated:
            corrected_labels[correction["index"]] = correction["correct"]

        # Имена спикеров: слой отображения поверх меток.  Ключ — метка,
        # присутствующая в разметке задачи или введённая исправлениями;
        # пустое значение убирает имя.  None = оставить прежние имена.
        allowed_labels = {
            label for label in labels.values() if label
        } | {correction["correct"] for correction in validated}
        merged_names: dict[str, str] = {}
        source_names = (
            dict(previous_names or {}) if speaker_names is None else dict(speaker_names)
        )
        for key, value in source_names.items():
            label = str(key).strip()
            name = str(value).strip()
            if not name:
                continue
            if label not in allowed_labels:
                raise ValueError(f"Неизвестный спикер: {label!r}")
            if len(name) > 64:
                raise ValueError(f"Имя спикера слишком длинное: {name[:20]}…")
            merged_names[label] = name

        def _counts(source: dict[int, str]) -> dict[str, int]:
            counts: dict[str, int] = {}
            for label in source.values():
                if label:
                    counts[label] = counts.get(label, 0) + 1
            return dict(sorted(counts.items()))

        return {
            "version": REVIEW_VERSION,
            "job": {
                "id": job.id,
                "filename": job.filename,
                "audio_format": job.audio_format,
                "duration_s": job.duration_s,
                "model": job.model,
                "diarize_profile": job.diarize_profile,
            },
            "settings": self._review_settings_snapshot(job),
            "speaker_names": merged_names,
            "original_labels": [
                {
                    "index": position,
                    "start_s": segment.get("start_s"),
                    "end_s": segment.get("end_s"),
                    "text": str(segment.get("text", "")).strip(),
                    "speaker": labels[position],
                }
                for position, (_index, segment) in enumerate(fragments)
            ],
            "corrections": validated,
            "stats": {
                "fragments": len(fragments),
                "corrected": len(validated),
                "speaker_counts_original": _counts(labels),
                "speaker_counts_corrected": _counts(corrected_labels),
            },
        }

    def _review_settings_snapshot(self, job: Job) -> dict[str, Any]:
        """Значения активной группы диаризации на момент сохранения отчёта.

        Настройки могли измениться после запуска стадии, поэтому снимок —
        «текущие значения», а не гарантированно те, что работали в задаче.
        """
        settings = self._settings()
        engine = "pyannote" if settings.diarize_model == "pyannote-segmentation-3.0" else "wespeaker"
        profile_id = job.diarize_profile or settings.diarize_profile
        snapshot: dict[str, Any] = {
            "engine": engine,
            "diarize_model": settings.diarize_model,
            "profile_id": profile_id,
        }
        try:
            profiles = load_diarization_profiles(self._paths.data)
            group = (
                profiles.pyannote_group(profile_id or None)
                if engine == "pyannote"
                else profiles.wespeaker_group(profile_id or None)
            )
            snapshot["group"] = group.model_dump()
        except (KeyError, OSError):
            log.warning("cannot snapshot diarization profile %r for review", profile_id)
            snapshot["group"] = None
        return snapshot

    # ------------------------------------------------------------------ #
    # Independent stages: recognition / diarization / summary
    # ------------------------------------------------------------------ #
    def set_diarize_profile(self, job_id: str, profile: str) -> Job:
        """Сохранить переопределение группы гиперпараметров на задании.

        Пустая строка возвращает задание к глобальному профилю из настроек.
        Выбор применяется при следующем запуске/перезапуске диаризации.
        """
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            job.diarize_profile = (profile or "").strip()
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist diarize_profile for %s", job_id)
            return job

    @property
    def glossary(self) -> Any:
        """Хранилище словаря терминов (общая база с задачами)."""
        return self._db.glossary

    @staticmethod
    def _validate_glossary_override(value: str) -> str:
        """Нормализовать переопределение словаря саммари на задании."""
        cleaned = (value or "").strip()
        if cleaned in {"", "none", "all"} or cleaned.startswith("set:"):
            return cleaned
        raise ValueError(
            "Неизвестный вариант словаря саммари. Доступно: \"\" (как в "
            "настройках), \"none\", \"all\", \"set:<id>\"."
        )

    def set_summary_glossary(self, job_id: str, value: str) -> Job:
        """Сохранить переопределение словаря терминов на задании.

        Пустая строка возвращает задание к глобальному варианту из настроек.
        Выбор применяется при следующем запуске/перезапуске саммари.
        """
        cleaned = self._validate_glossary_override(value)
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            job.summary_glossary = cleaned
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist summary_glossary for %s", job_id)
            return job

    def take_summary_glossary(self, job_id: str) -> dict[str, Any] | None:
        """Забрать снимок словаря, приготовленный при старте саммари.

        ``None`` — снимка нет (например, раннер вызван вне обычного
        цикла stages); тогда api-слой строит его сам из текущего словаря.
        """
        with self._lock:
            return self._summary_glossary.pop(job_id, None)

    def start_stage(
        self,
        job_id: str,
        stage: str,
        *,
        diarize_profile: str | None = None,
        summary_glossary: str | None = None,
    ) -> Job:
        """Start one stage without touching the others where possible.

        *diarize_profile* — переопределение группы гиперпараметров на задании
        (учитывается только для стадии диаризации).
        *summary_glossary* — переопределение словаря терминов на задании
        (учитывается только для стадии саммари).
        """
        if stage not in STAGE_KEYS:
            raise ValueError(f"Неизвестный этап: {stage}")
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            if diarize_profile is not None and stage == "diarization":
                job.diarize_profile = diarize_profile
            if summary_glossary is not None and stage == "summary":
                job.summary_glossary = self._validate_glossary_override(
                    summary_glossary
                )
            if stage == "recognition":
                if job.status in ACTIVE_STATUSES:
                    if job.status == "queued" and job.paused:
                        return self.start(job_id)
                    raise ValueError("Распознавание уже выполняется.")
                if job.status == "done":
                    raise ValueError(
                        "Распознавание уже выполнено. Используйте перезапуск."
                    )
                return self.restart_recognition(job_id)
            if stage == "diarization":
                return self._start_diarization(job_id)
            return self._start_summary(job_id)

    def stop_stage(self, job_id: str, stage: str) -> Job:
        """Stop one stage; the rest of the job stays intact."""
        if stage not in STAGE_KEYS:
            raise ValueError(f"Неизвестный этап: {stage}")
        if stage == "recognition":
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    raise KeyError("Задача не найдена.")
                if job.status not in ACTIVE_STATUSES:
                    raise ValueError("Распознавание сейчас не выполняется.")
            self.cancel(job_id)
            with self._lock:
                return self._jobs[job_id]
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            status = str(job.stages[stage].get("status", ""))
            if status not in {STAGE_RUNNING, STAGE_PENDING}:
                raise ValueError("Этот этап сейчас не выполняется.")
            self._stop_stage_worker(job_id, stage)
            self._set_stage(
                job,
                stage,
                status=STAGE_SKIPPED,
                phase="Остановлено пользователем",
                progress=0.0,
            )
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist stopped stage %s for %s", stage, job_id)
            stopped = job
        # Diarization and summary are independent: stopping the speaker stage
        # must not leave an auto-summary waiting forever.
        if stage == "diarization":
            self._maybe_auto_summary(job_id)
        return stopped

    def restart_stage(
        self,
        job_id: str,
        stage: str,
        *,
        diarize_profile: str | None = None,
        summary_glossary: str | None = None,
    ) -> Job:
        """Stop a stage (if needed) and start it again with a new token.

        *diarize_profile* — новое переопределение группы гиперпараметров на
        задании (только для стадии диаризации; ``None`` — оставить прежнее).
        *summary_glossary* — новое переопределение словаря терминов на
        задании (только для стадии саммари; ``None`` — оставить прежнее).
        """
        if stage not in STAGE_KEYS:
            raise ValueError(f"Неизвестный этап: {stage}")
        if stage == "recognition":
            return self.restart_recognition(job_id)
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            if diarize_profile is not None and stage == "diarization":
                job.diarize_profile = diarize_profile
            if summary_glossary is not None and stage == "summary":
                job.summary_glossary = self._validate_glossary_override(
                    summary_glossary
                )
            self._stop_stage_worker(job_id, stage)
            # Mark the old generation as stopped before _start_* validates
            # that the stage is not running.
            if job.stages[stage]["status"] == STAGE_RUNNING:
                self._set_stage(
                    job,
                    stage,
                    status=STAGE_SKIPPED,
                    phase="Перезапуск",
                    progress=0.0,
                )
                try:
                    self._persist(job)
                except OSError:
                    log.exception(
                        "cannot persist restart of stage %s for %s", stage, job_id
                    )
        if stage == "diarization":
            # Разметка изменится: отчёт проверки (исправления и имена)
            # описывал старые фрагменты — оставлять его значит подсунуть
            # новые индексы под старые правки.  Начинаем проверку заново.
            self._reset_review(job_id)
            return self._start_diarization(job_id)
        return self._start_summary(job_id)

    def _reset_review(self, job_id: str) -> None:
        """Удалить отчёт проверки (создаётся заново после перезапуска)."""
        path = self.review_path(job_id)
        try:
            path.unlink()
        except FileNotFoundError:
            return
        except OSError:
            log.exception("cannot reset review for %s", job_id)
            return
        log.info("review reset for %s (diarization restart)", job_id)

    def restart_recognition(self, job_id: str) -> Job:
        """Reset and re-run recognition in place, preserving the job id."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            source = self._source_for_job(job)
            self._stop_stage_worker(job_id, "recognition")
            self._stop_stage_worker(job_id, "diarization")
            self._stop_stage_worker(job_id, "summary")

            settings = self._settings()
            work_dir = (
                self._paths.temp
                / "jobs"
                / f"{job_id}-restart-{uuid.uuid4().hex[:8]}"
            )
            work_dir.mkdir(parents=True, exist_ok=True)
            run_source = work_dir / f"input{source.suffix}"
            try:
                shutil.copy2(source, run_source)
            except OSError as exc:
                # The file vanished between the existence check and the copy
                # (network drive, USB stick, antivirus quarantine).
                hint = job.original_path or job.filename
                raise FileNotFoundError(
                    f"Исходный файл перемещён или удалён: {hint}. "
                    "Добавьте файл в очередь заново, чтобы повторить задачу."
                ) from exc

            job.status = "queued"
            job.progress = 0.0
            job.phase = "В очереди"
            job.started_at = None
            job.finished_at = None
            # duration_s не сбрасываем: файл тот же, длительность уже известна.
            job.elapsed_s = None
            job.rtf = None
            job.text = ""
            job.error = None
            job.result_file = None
            job.summary = None
            job.paused = False
            job.segments = []
            # A fresh run discards the stage texts and files of the old one.
            job.text_plain = ""
            job.text_speakers = ""
            job.summary_text = ""
            for stale_name in ("transcript_speakers.txt", "summary.md"):
                try:
                    self._stage_file_path(job_id, stale_name).unlink(missing_ok=True)
                except OSError:
                    log.exception("cannot remove stale %s for %s", stale_name, job_id)
            job.stages = default_stages()
            for key in [key for key in self._stage_started if key[0] == job_id]:
                self._stage_started.pop(key, None)
            self._set_stage(
                job,
                "diarization",
                status=STAGE_PENDING if settings.diarize_enabled else STAGE_SKIPPED,
                phase="Ожидает" if settings.diarize_enabled else "Отключена в настройках",
            )
            if settings.summarize_enabled:
                self._set_stage(
                    job,
                    "summary",
                    status=STAGE_PENDING,
                    phase="Ожидает распознавания",
                    progress=0.0,
                )
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist restarted job %s", job.id)
            self._begin_run(job.id, run_source, work_dir)
            log.info("job %s recognition restarted", job_id)
            return job

    # ------------------------------------------------------------------ #
    # Diarization stage
    # ------------------------------------------------------------------ #
    def _start_diarization(
        self,
        job_id: str,
        *,
        auto: bool = False,
        source_dir: Path | None = None,
    ) -> Job:
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            if job.status != "done":
                raise ValueError("Диаризация доступна только после распознавания.")
            if not job.segments:
                raise ValueError("Нет сегментов для диаризации.")
            if job.stages["diarization"]["status"] == STAGE_RUNNING:
                raise ValueError("Диаризация уже выполняется.")
            source = self._source_for_job(job)
            self._stop_stage_worker(job_id, "diarization")
            # Speaker labels change the transcript, so an old summary is stale.
            summarize_enabled = self._settings().summarize_enabled
            has_text = bool(job.text.strip())
            summary_stage = job.stages["summary"]
            summary_status = str(summary_stage.get("status", ""))
            summary_phase = str(summary_stage.get("phase", ""))
            stale_summary = (
                job.summary is not None
                or summary_status in {STAGE_RUNNING, STAGE_DONE, STAGE_ERROR}
                or (summary_status == STAGE_PENDING and summary_phase.startswith("Ожидает"))
            )
            self._stop_stage_worker(job_id, "summary")
            if summarize_enabled and has_text:
                self._invalidate_summary(job)
                self._set_stage(
                    job,
                    "summary",
                    status=STAGE_PENDING,
                    phase="Ожидает диаризации",
                    progress=0.0,
                )
            elif stale_summary:
                self._invalidate_summary(job)
                self._set_stage(
                    job,
                    "summary",
                    status=STAGE_SKIPPED,
                    phase="Отключена в настройках",
                    progress=0.0,
                )
            token = self._new_stage_token(job_id, "diarization")
            self._set_stage(
                job,
                "diarization",
                status=STAGE_RUNNING,
                phase="Подготовка",
                progress=0.02,
            )
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist diarization start for %s", job_id)
        work_dir = self._paths.temp / "jobs" / f"{job_id}-diarization-{token}"
        try:
            future = self._executor.submit(
                self._run_diarization, job_id, source, work_dir, token, source_dir
            )
        except RuntimeError as exc:
            self.fail_diarization(job_id, f"Не удалось запустить диаризацию: {exc}")
            return job
        with self._lock:
            self._stage_futures[(job_id, "diarization")] = future
        log.info("job %s diarization %s", job_id, "auto-started" if auto else "started")
        return job

    def _run_diarization(
        self,
        job_id: str,
        source: Path,
        work_dir: Path,
        token: int,
        source_dir: Path | None = None,
    ) -> None:
        settings = self._settings()

        def check_cancel() -> None:
            if (
                not self._stage_token_current(job_id, "diarization", token)
                or self._stage_cancel_requested(job_id, "diarization")
            ):
                raise DiarizationCancelled()

        def progress(value: float, phase: str) -> None:
            check_cancel()
            self._update_stage(
                job_id,
                "diarization",
                status=STAGE_RUNNING,
                progress=value,
                phase=phase,
                token=token,
            )

        try:
            job = self.get(job_id)
            if job is None:
                return
            # Группа гиперпараметров: переопределение на задании приоритетнее
            # глобального профиля из настроек; файл перечитывается свежим.
            profiles = self._load_profiles()
            profile_id = job.diarize_profile or settings.diarize_profile
            segments = diarize_transcription(
                source,
                list(job.segments),
                cpu_threads=settings.cpu_threads,
                ffmpeg=self._resolve_ffmpeg(source, cancel=check_cancel),
                work_dir=work_dir,
                stage_progress=lambda _stage, value, phase: progress(value, phase),
                cancel=check_cancel,
                diarize_model=settings.diarize_model,
                diarize_model_path=settings.diarize_model_path,
                diarize_profile=profile_id,
                profiles=profiles,
                models_dir=self._paths.models,
            )
            payload = [asdict(segment) for segment in segments]
            speakers = {segment.speaker for segment in segments if segment.speaker}
            speakers_path = self._stage_file_path(job_id, "transcript_speakers.txt")
            stale = False
            with self._lock:
                current = self._jobs.get(job_id)
                if (
                    current is None
                    or current.status != "done"
                    or not self._stage_token_current(job_id, "diarization", token)
                ):
                    stale = True
                else:
                    current.segments = payload
                    # Stage 2 result: the speaker-attributed transcript.  The
                    # plain transcript.txt stays as the stage-1 artefact; the
                    # downloadable result always points at the newest file.
                    speakers_text = export_txt(payload) or current.text
                    current.text_speakers = speakers_text if speakers else ""
                    self._invalidate_summary(current)
                    if speakers:
                        speakers_path.parent.mkdir(parents=True, exist_ok=True)
                        speakers_path.write_text(
                            speakers_text + "\n",
                            encoding="utf-8",
                            newline="\n",
                        )
                        current.result_file = str(speakers_path)
                    self._set_stage(
                        current,
                        "diarization",
                        status=STAGE_DONE if speakers else STAGE_SKIPPED,
                        phase=(
                            f"Найдено спикеров: {len(speakers)}"
                            if speakers
                            else "Спикеры не найдены"
                        ),
                        progress=1.0,
                        finished=True,
                    )
                    if settings.summarize_enabled and current.text.strip():
                        self._set_stage(
                            current,
                            "summary",
                            status=STAGE_PENDING,
                            phase="Ожидает запуска",
                            progress=0.0,
                        )
                    elif str(current.stages["summary"].get("phase", "")).startswith(
                        "Ожидает"
                    ):
                        self._set_stage(
                            current,
                            "summary",
                            status=STAGE_SKIPPED,
                            phase="Отключена в настройках",
                            progress=0.0,
                        )
                    try:
                        self._persist(current)
                    except OSError:
                        log.exception("cannot persist diarization for %s", job_id)
            if stale:
                return
            self._maybe_auto_summary(job_id)
        except DiarizationCancelled:
            log.info("diarization stopped for job %s", job_id)
            # Пользователь остановил этап вручную — конвейер закончен,
            # уведомление о завершении больше не ждём.
            self._pipeline_finished(job_id)
        except DiarizationError as exc:
            log.warning("diarization failed for job %s: %s", job_id, exc)
            self.fail_diarization(job_id, f"Диаризация: {exc}")
            self._maybe_auto_summary(job_id)
        except Exception as exc:
            log.exception("unexpected diarization failure for job %s", job_id)
            self.fail_diarization(job_id, f"Диаризация: {exc}")
            self._maybe_auto_summary(job_id)
        finally:
            if not settings.keep_extracted_audio:
                self._cleanup_source(work_dir)
                # Папка с temp-копией источника (см. defer_cleanup в runner):
                # пока этап читал файл, удалять её было нельзя.
                if source_dir is not None:
                    self._cleanup_source(source_dir)

    def fail_diarization(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                return
            self._set_stage(
                job,
                "diarization",
                status=STAGE_ERROR,
                phase=error[:200] or "Ошибка диаризации",
                progress=1.0,
            )
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist diarization error for %s", job_id)

    def _pipeline_finished(self, job_id: str) -> None:
        """Автоконвейер задачи закончен — разрешить уведомление о завершении.

        Снимает ``pipeline_active``, на который смотрит shell-наблюдатель
        уведомлений: тост уходит только когда ни один этап автоконвейера
        (диаризация/саммари, запущенные распознавателем) не ждёт своей очереди.
        """
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is not None:
                job.pipeline_active = False

    def _maybe_auto_summary(self, job_id: str) -> None:
        settings = self._settings()
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None or job.status != "done" or not job.text.strip():
                if job is not None:
                    job.pipeline_active = False
                return
            if not settings.summarize_enabled:
                job.pipeline_active = False
                return
            summary_stage = job.stages["summary"]
            if summary_stage["status"] in {STAGE_RUNNING, STAGE_DONE}:
                job.pipeline_active = False
                return
            # Only continue a summary that was explicitly queued by the
            # pipeline.  A stage stopped by the user or failed on its own must
            # not be restarted behind their back.
            if not str(summary_stage.get("phase", "")).startswith("Ожидает"):
                job.pipeline_active = False
                return
        try:
            self._start_summary(job_id, auto=True)
        except Exception:
            log.exception("cannot auto-start summary for %s", job_id)
            self._pipeline_finished(job_id)
            return
        # Саммаризация могла не стартовать (например, движок саммари исчез
        # из настроек, пока шёл конвейер) — тогда конвейер закончен.
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is not None and job.stages["summary"]["status"] != STAGE_RUNNING:
                job.pipeline_active = False

    # ------------------------------------------------------------------ #
    # Summary stage
    # ------------------------------------------------------------------ #
    def _start_summary(self, job_id: str, *, auto: bool = False) -> Job:
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                raise KeyError("Задача не найдена.")
            if job.status != "done":
                raise ValueError("Саммаризация доступна только после распознавания.")
            if not job.text.strip():
                raise ValueError("Транскрипт пуст.")
            if job.stages["summary"]["status"] == STAGE_RUNNING:
                raise ValueError("Саммаризация уже выполняется.")
            self._stop_stage_worker(job_id, "summary")
            if self._summary_runner is None:
                # Саммари не настроено, но готовый результат не стираем —
                # пользователь мог просто временно убрать провайдера.
                self._set_stage(
                    job,
                    "summary",
                    status=STAGE_ERROR,
                    phase=(
                        "Саммари не настроено. Выберите провайдера и модель "
                        "в настройках саммари."
                    ),
                    progress=1.0,
                )
                try:
                    self._persist(job)
                except OSError:
                    log.exception("cannot persist missing LLM state for %s", job_id)
                return job
            token = self._new_stage_token(job_id, "summary")
            # Снимок словаря на момент постановки этапа: правки словаря,
            # пока саммари стоит в очереди или выполняется, на него не влияют.
            source = (
                job.summary_glossary or self._settings().summary_glossary or "none"
            ).strip()
            try:
                entries = self.glossary.snapshot(source)
                label = self.glossary.label_for(source)
            except GlossarySourceError as exc:
                self._set_stage(
                    job,
                    "summary",
                    status=STAGE_ERROR,
                    phase=str(exc)[:200],
                    progress=1.0,
                )
                try:
                    self._persist(job)
                except OSError:
                    log.exception("cannot persist glossary error for %s", job_id)
                return job
            self._summary_glossary[job_id] = {
                "source": source,
                "label": label,
                "entries": entries,
            }
            # Готовое саммари не сбрасываем на старте: старый результат
            # остаётся виден, пока идёт перегенерация, и подменяется только
            # готовым новым (finish_summary) — при ошибке или отмене он
            # вообще никуда не девается.
            self._set_stage(
                job,
                "summary",
                status=STAGE_RUNNING,
                phase="Подготовка текста",
                progress=0.02,
                glossary={
                    "source": source,
                    "label": label,
                    "total": len(entries),
                },
            )
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist summary start for %s", job_id)
        try:
            future = self._summary_executor.submit(self._run_summary, job_id, token)
        except RuntimeError as exc:
            self.fail_summary(job_id, f"Не удалось запустить саммаризацию: {exc}")
            return job
        with self._lock:
            self._summary_futures[job_id] = future
            self._stage_futures[(job_id, "summary")] = future
        log.info("job %s summary %s", job_id, "auto-started" if auto else "started")
        return job

    def _run_summary(self, job_id: str, token: int) -> None:
        runner = self._summary_runner
        if runner is None:
            return

        def progress(value: float, phase: str) -> None:
            if (
                not self._stage_token_current(job_id, "summary", token)
                or self._stage_cancel_requested(job_id, "summary")
            ):
                raise JobCancelled()
            self._update_stage(
                job_id,
                "summary",
                status=STAGE_RUNNING,
                progress=value,
                phase=phase,
                token=token,
            )

        try:
            summary = runner(job_id, progress)
        except JobCancelled:
            return
        except Exception as exc:  # summary errors must not fail the transcript
            log.exception("summary failed for job %s", job_id)
            with self._lock:
                job = self._jobs.get(job_id)
                if (
                    job is not None
                    and job.status == "done"
                    and self._stage_token_current(job_id, "summary", token)
                ):
                    self.fail_summary(job_id, f"Саммаризация: {exc}")
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if (
                job is not None
                and job.status == "done"
                and self._stage_token_current(job_id, "summary", token)
            ):
                self.finish_summary(job_id, summary)

    def begin_summary(self, job_id: str) -> None:
        self._update_stage(
            job_id,
            "summary",
            status=STAGE_RUNNING,
            phase="Подготовка текста",
            progress=0.02,
        )

    def update_summary(self, job_id: str, progress: float, phase: str) -> None:
        self._update_stage(
            job_id,
            "summary",
            status=STAGE_RUNNING,
            progress=progress,
            phase=phase,
        )

    def finish_summary(self, job_id: str, summary: dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id) or self.get(job_id)
            if job is None:
                return
            # Отчёт о словаре — служебный ключ рантайма: в готовое саммари
            # и summary.md он не попадает, остаётся меткой этапа в UI.
            glossary_info = summary.pop("_glossary", None)
            job.summary = summary
            # Stage 3 result: the rendered summary text, also saved as
            # summary.md next to the transcript files.
            job.summary_text = format_summary(summary, title=job.filename)
            # Последний этап автоконвейера отработал — уведомление о
            # завершении задачи можно отправлять.
            job.pipeline_active = False
            self._set_stage(
                job,
                "summary",
                status=STAGE_DONE,
                phase="Готово",
                progress=1.0,
                finished=True,
                glossary=glossary_info,
            )
            try:
                self._persist(job)
            except OSError:
                log.exception("cannot persist summary for job %s", job.id)
            try:
                summary_path = self._stage_file_path(job_id, "summary.md")
                summary_path.parent.mkdir(parents=True, exist_ok=True)
                summary_path.write_text(
                    job.summary_text + "\n", encoding="utf-8", newline="\n"
                )
            except OSError:
                log.exception("cannot write summary.md for job %s", job_id)

    def fail_summary(self, job_id: str, error: str) -> None:
        self._update_stage(
            job_id,
            "summary",
            status=STAGE_ERROR,
            phase=error[:200] or "Ошибка",
            progress=1.0,
        )
        # job.json (side-car) синхронизируем сразу: без этого в файле
        # навсегда остаётся «running» с момента старта, хотя в БД и UI
        # давно ошибка (finish_summary пишет его через _persist).
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                self._write_job_json(job)
        self._pipeline_finished(job_id)

    def shutdown(self) -> None:
        self._summary_executor.shutdown(wait=False, cancel_futures=True)
        self._executor.shutdown(wait=False, cancel_futures=True)
        try:
            self._db.close()
        except Exception:  # never crash the shell on shutdown
            log.exception("cannot close job database")
