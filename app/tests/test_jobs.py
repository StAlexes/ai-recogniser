from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from airec.api.app import create_app
from airec.asr import manager as manager_module
from airec.asr.manager import Job, JobManager, JobValidationError
from airec.asr.service import TranscriptionResult
from airec.asr.vad import SpeechSegment
from airec.core.config import Settings
from airec.core.paths import AppPaths

TOKEN = "test-token"


def paths_for(tmp_path: Path) -> AppPaths:
    paths = AppPaths(
        root=tmp_path,
        data=tmp_path,
        models=tmp_path / "models",
        cache=tmp_path / "cache",
        logs=tmp_path / "logs",
        results=tmp_path / "results",
        temp=tmp_path / "temp",
        bin=tmp_path / "bin",
        ui=tmp_path / "ui-dist",
    )
    paths.ensure()
    return paths


def fake_transcriber(source: Path, **kwargs: object) -> TranscriptionResult:
    assert source.is_file()
    progress = kwargs["progress"]
    assert callable(progress)
    progress(0.5, "Распознавание")
    time.sleep(1.0)  # keep job running long enough to cancel
    return TranscriptionResult(
        text="Привет, это тестовая расшифровка.",
        model_id=str(kwargs["model_id"]),
        duration_s=12.0,
        elapsed_s=1.1,
        rtf=10.9,
        segments=(
            SpeechSegment(0.0, 6.0, "Привет, это"),
            SpeechSegment(6.0, 12.0, "тестовая расшифровка."),
        ),
    )


def wait_done(manager: JobManager, job_id: str, timeout: float = 5.0) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        assert job is not None
        if job.status in {"done", "error"}:
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def wait_source_gone(manager: JobManager, job_id: str, timeout: float = 5.0) -> None:
    """Дождаться фоновой чистки temp-папки задачи.

    Статус ``done`` ставится до удаления рабочей папки (housekeeping идёт
    после), а тесты перезапуска проверяют именно поведение «после чистки» —
    без ожидания гонка с воркером делает проверку мерцающей.
    """
    job = manager.get(job_id)
    assert job is not None
    work_dir = manager._paths.temp / "jobs" / job_id
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and work_dir.exists():
        time.sleep(0.02)
    assert not work_dir.exists()


def test_manager_transcribes_and_persists(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_done(manager, job.id)

    assert finished.status == "done"
    assert finished.text == "Привет, это тестовая расшифровка."
    assert finished.rtf == 10.9
    assert len(finished.segments) == 2
    assert finished.stages["recognition"]["status"] == "done"
    assert finished.stages["recognition"]["progress"] == 1.0
    assert finished.stages["diarization"]["status"] == "skipped"
    assert finished.stages["summary"]["status"] == "pending"
    assert finished.text_plain == "Привет, это тестовая расшифровка."
    assert finished.text_speakers == ""
    assert finished.detail()["segments"][0]["text"] == "Привет, это"
    assert finished.detail()["result_url"] == f"/api/v1/jobs/{job.id}/result"
    assert finished.detail()["text_plain"] == finished.text_plain
    result = manager.result_path(job.id)
    assert result is not None
    assert result.read_text(encoding="utf-8").startswith("Привет")
    summary = manager.list()[0]
    assert "text" not in summary
    assert "text_plain" not in summary
    assert "text_speakers" not in summary
    assert "summary_text" not in summary
    assert "result_file" not in summary
    assert "segments" not in summary
    assert summary["segment_count"] == 2
    # Общее время задачи: сумма завершённых этапов (здесь — распознавание).
    assert summary["total_elapsed_s"] == finished.stages["recognition"]["elapsed_s"]

    manager.shutdown()
    restored = JobManager(paths, lambda: Settings())
    restored_job = restored.get(job.id)
    assert restored_job is not None
    assert restored_job.status == "done"
    assert restored_job.text == finished.text
    assert restored_job.text_plain == finished.text_plain
    assert len(restored_job.segments) == 2
    assert restored_job.segments[0]["text"] == "Привет, это"
    assert restored_job.stages["recognition"]["status"] == "done"
    assert restored.result_path(job.id) is not None
    restored.shutdown()


def test_manager_accepts_wmv(tmp_path: Path) -> None:
    # WMV проходит белый список и конвейер; фейковый транскрайбер подменяет
    # и конвертацию в WAV (реальный путь тестируется через ffmpeg), поэтому
    # разрешение ffmpeg тоже отключаем — без него менеджер тянет загрузку
    # рантайма из сети.
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    manager._resolve_ffmpeg = lambda source, progress=None, cancel=None: None
    upload = tmp_path / "meeting.wmv"
    upload.write_bytes(b"ASF mock video payload")

    job = manager.submit(upload, "meeting.wmv", "gigaam-v3-e2e-ctc")
    finished = wait_done(manager, job.id)

    assert finished.status == "done"
    assert finished.text == "Привет, это тестовая расшифровка."
    assert manager.get(job.id).filename == "meeting.wmv"
    manager.shutdown()


def test_manager_starts_paused_job_manually(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    settings = Settings(recognize_immediately=False)
    manager = JobManager(paths, lambda: settings, transcriber=fake_transcriber)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    assert job.status == "queued"
    assert job.paused is True

    started = manager.start(job.id)
    assert started.paused is False
    finished = wait_done(manager, job.id)
    assert finished.status == "done"
    manager.shutdown()


def test_manager_cancel_queued_job(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    # Wait until running, then cancel.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if manager.get(job.id).status == "running":
            break
        time.sleep(0.02)
    manager.cancel(job.id)

    cancelled = manager.get(job.id)
    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert cancelled.phase != ""
    assert "отмен" in (cancelled.error or "").lower()
    manager.shutdown()


def test_manager_cancel_non_active_job_raises(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_done(manager, job.id)

    with pytest.raises(ValueError):
        manager.cancel(finished.id)
    manager.shutdown()


def test_manager_retry_error_job(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_done(manager, job.id)
    assert finished.status == "done"

    # Повтор выполненной задачи должен быть ошибкой (не error/cancelled).
    with pytest.raises(ValueError):
        manager.retry(finished.id)

    # Повтор отмененной задачи — ок (файл остаётся на исходном месте).
    # Имитируем реальную загрузку: multipart-копия в temp + оригинал у пользователя.
    original2 = tmp_path / "meeting2.wav"
    original2.write_bytes(b"RIFF....WAVEfmt ")
    upload_copy = tmp_path / "uploads" / "meeting2.wav"
    upload_copy.parent.mkdir(exist_ok=True)
    upload_copy.write_bytes(b"RIFF....WAVEfmt ")
    job2 = manager.submit(
        upload_copy, "meeting2.wav", "gigaam-v3-e2e-ctc", original_path=original2
    )
    manager.cancel(job2.id)

    retried = manager.retry(job2.id)
    assert retried.id == job2.id
    assert retried.filename == "meeting2.wav"
    assert retried.status in {"queued", "running"}

    retried_done = wait_done(manager, retried.id)
    assert retried_done.status == "done"
    assert retried_done.text == "Привет, это тестовая расшифровка."
    manager.shutdown()


def test_manager_auto_summary(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)

    def summary_runner(
        job_id: str, progress: Callable[[float, str], None]
    ) -> dict[str, object]:
        assert job_id
        progress(0.5, "Саммаризация")
        return {"tl_dr": "Короткое содержание.", "topics": ["тест"]}

    settings = Settings(summarize_enabled=True)
    manager = JobManager(
        paths,
        lambda: settings,
        transcriber=fake_transcriber,
        summary_runner=summary_runner,
    )
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    deadline = time.monotonic() + 5.0
    finished = manager.get(job.id)
    while time.monotonic() < deadline:
        finished = manager.get(job.id)
        assert finished is not None
        if finished.stages["summary"]["status"] in {"done", "error"}:
            break
        time.sleep(0.02)
    assert finished is not None
    assert finished.status == "done"
    assert finished.stages["summary"]["status"] == "done", finished.stages["summary"]
    assert finished.summary == {"tl_dr": "Короткое содержание.", "topics": ["тест"]}
    # Stage 3 result: rendered text kept in the job and on disk.
    assert finished.summary_text.startswith("# Саммари — meeting.wav")
    assert "Короткое содержание." in finished.summary_text
    summary_file = paths.results / job.id / "summary.md"
    assert summary_file.is_file()
    assert "Короткое содержание." in summary_file.read_text(encoding="utf-8")
    assert finished.text == "Привет, это тестовая расшифровка."
    # Общее время: сумма завершённых этапов (распознавание + саммаризация).
    detail = finished.detail()
    expected_total = (
        finished.stages["recognition"]["elapsed_s"]
        + finished.stages["summary"]["elapsed_s"]
    )
    assert detail["total_elapsed_s"] == pytest.approx(expected_total, abs=1e-6)
    manager.shutdown()


def test_manager_custom_prompt_freeform_summary(tmp_path: Path) -> None:
    """Кастомный промпт: свободный текст вместо JSON-схемы."""
    paths = paths_for(tmp_path)

    def summary_runner(
        job_id: str, progress: Callable[[float, str], None]
    ) -> dict[str, object]:
        assert job_id
        progress(0.5, "Саммаризация")
        # Как реальные провайдеры при instructions != "": свободный текст.
        return {
            "tl_dr": "# Итоги встречи\n\n1. Решение А\n2. Решение Б\n\n| Задача | Срок |\n|---|---|",
            "custom": True,
        }

    settings = Settings(summarize_enabled=True)
    manager = JobManager(
        paths,
        lambda: settings,
        transcriber=fake_transcriber,
        summary_runner=summary_runner,
    )
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    deadline = time.monotonic() + 5.0
    finished = manager.get(job.id)
    while time.monotonic() < deadline:
        finished = manager.get(job.id)
        assert finished is not None
        if finished.stages["summary"]["status"] in {"done", "error"}:
            break
        time.sleep(0.02)
    assert finished is not None
    assert finished.status == "done"
    assert finished.stages["summary"]["status"] == "done", finished.stages["summary"]
    # Свободный текст сохранён как есть, без перестройки в схему.
    assert finished.summary is not None
    assert finished.summary.get("custom") is True
    assert "# Итоги встречи" in finished.summary_text
    assert "| Задача | Срок |" in finished.summary_text
    summary_file = paths.results / job.id / "summary.md"
    assert summary_file.is_file()
    content = summary_file.read_text(encoding="utf-8")
    assert "1. Решение А" in content
    assert "| Задача | Срок |" in content
    manager.shutdown()


def test_stage_texts_saved_per_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every finished stage keeps its own text: plain, speakers and summary."""
    paths = paths_for(tmp_path)
    settings = Settings(diarize_enabled=True)
    manager = JobManager(paths, lambda: settings, transcriber=fake_transcriber)

    def fake_diarize(_source: Path, _segments: list, **_kwargs: object):
        return [
            SpeechSegment(0.0, 6.0, "Привет, это", speaker="Спикер 1"),
            SpeechSegment(6.0, 12.0, "тестовая расшифровка.", speaker="Спикер 2"),
        ]

    monkeypatch.setattr(
        "airec.asr.manager.diarize_transcription", fake_diarize
    )
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        current = manager.get(job.id)
        assert current is not None
        if current.stages["diarization"]["status"] in {"done", "error", "skipped"}:
            break
        time.sleep(0.02)
    finished = manager.get(job.id)
    assert finished is not None
    assert finished.stages["diarization"]["status"] == "done", finished.stages

    # Stage 1: plain transcript, untouched by diarization.
    assert finished.text_plain == "Привет, это тестовая расшифровка."
    job_dir = paths.results / job.id
    assert (job_dir / "transcript.txt").read_text(encoding="utf-8").startswith("Привет")
    # Stage 2: speaker-attributed transcript in its own file, and the
    # downloadable result now points at it.
    assert finished.text_speakers == (
        "[00:00–00:06] Спикер 1: Привет, это\n[00:06–00:12] Спикер 2: тестовая расшифровка."
    )
    speakers_file = job_dir / "transcript_speakers.txt"
    assert speakers_file.is_file()
    assert "Спикер 1" in speakers_file.read_text(encoding="utf-8")
    assert finished.result_file == str(speakers_file)
    assert manager.result_path(job.id) == speakers_file
    manager.shutdown()


def test_legacy_job_gets_stage_texts_backfilled(tmp_path: Path) -> None:
    """Jobs saved by older releases get their stage texts rebuilt on load."""
    paths = paths_for(tmp_path)
    job = Job(
        id="20260101-000000-legacy1",
        filename="old.wav",
        status="done",
        text="Привет, это тестовая расшифровка.",
    )
    job.segments = [
        {"start_s": 0.0, "end_s": 6.0, "text": "Привет, это", "speaker": "Спикер 1"},
        {
            "start_s": 6.0,
            "end_s": 12.0,
            "text": "тестовая расшифровка.",
            "speaker": "Спикер 2",
        },
    ]
    job.summary = {"tl_dr": "Краткое содержание встречи."}
    directory = paths.results / job.id
    directory.mkdir(parents=True)
    (directory / "job.json").write_text(
        json.dumps(asdict(job), ensure_ascii=False),
        encoding="utf-8",
    )

    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    restored = manager.get(job.id)
    assert restored is not None
    assert restored.text_plain == job.text
    assert restored.text_speakers.startswith("[00:00–00:06] Спикер 1:")
    assert "Краткое содержание встречи." in restored.summary_text
    # The rebuilt texts must survive a restart.
    manager.shutdown()
    reopened = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    again = reopened.get(job.id)
    assert again is not None
    assert again.text_speakers == restored.text_speakers
    assert again.summary_text == restored.summary_text
    reopened.shutdown()


def test_manager_auto_summary_without_llm_keeps_transcript(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    settings = Settings(summarize_enabled=True)
    manager = JobManager(paths, lambda: settings, transcriber=fake_transcriber)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_done(manager, job.id)
    assert finished.status == "done"
    assert finished.stages["summary"]["status"] == "error"
    assert "Саммари не настроено" in finished.stages["summary"]["phase"]
    assert finished.text == "Привет, это тестовая расшифровка."
    manager.shutdown()


def test_interrupted_summary_is_recovered(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_done(manager, job.id)
    finished.stages["summary"].update(
        status="running", phase="Саммаризация", progress=0.5
    )
    manager._persist(finished)
    manager.shutdown()

    restored_manager = JobManager(
        paths, lambda: Settings(), transcriber=fake_transcriber
    )
    restored = restored_manager.get(job.id)
    assert restored is not None
    assert restored.status == "done"
    assert restored.stages["summary"]["status"] == "error"
    assert "прервана" in restored.stages["summary"]["phase"]
    restored_manager.shutdown()


def test_manager_rejects_unsupported_extension(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    upload = tmp_path / "notes.txt"
    upload.write_text("no audio", encoding="utf-8")
    with pytest.raises(JobValidationError):
        manager.submit(upload, "notes.txt", "gigaam-v3-e2e-ctc")
    manager.shutdown()


def test_interrupted_job_is_marked_as_error(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    job = Job(id="20260101-000000-deadbeef", filename="old.wav", status="running")
    directory = paths.results / job.id
    directory.mkdir(parents=True)
    (directory / "job.json").write_text(
        json.dumps(asdict(job), ensure_ascii=False),
        encoding="utf-8",
    )

    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    restored = manager.get(job.id)
    assert restored is not None
    assert restored.status == "error"
    assert "прервана" in (restored.error or "")
    manager.shutdown()


def test_upload_endpoint_with_fake_worker(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    settings = Settings()
    app = create_app(settings=settings, paths=paths, token=TOKEN, auth_enabled=True, port=12345)
    app.state.jobs.shutdown()
    app.state.jobs = JobManager(paths, lambda: app.state.settings, transcriber=fake_transcriber)

    with TestClient(app) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        response = client.post(
            "/api/v1/jobs",
            headers=headers,
            files={"file": ("meeting.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )
        assert response.status_code == 202
        job_id = response.json()["id"]

        detail = None
        for _ in range(100):
            detail = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
            if detail["status"] in {"done", "error"}:
                break
            time.sleep(0.02)
        assert detail is not None
        assert detail["status"] == "done", detail
        assert "тестовая" in detail["text"]

        result = client.get(f"/api/v1/jobs/{job_id}/result", headers=headers)
        assert result.status_code == 200
        assert "тестовая" in result.text
        assert "attachment" in result.headers["content-disposition"]

        text = client.get(f"/api/v1/jobs/{job_id}/text", headers=headers)
        assert text.text == detail["text"]

        target = tmp_path / "saved" / "meeting.srt"
        saved = client.post(
            f"/api/v1/jobs/{job_id}/save",
            headers=headers,
            json={"path": str(target)},
        )
        assert saved.status_code == 200, saved.text
        assert target.is_file()
        assert "-->" in target.read_text(encoding="utf-8")
        assert saved.json()["name"] == "meeting.srt"


def test_submit_keeps_original_path_instead_of_copy(tmp_path: Path) -> None:
    """Копия исходника больше не хранится: только путь до оригинала."""
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    original = tmp_path / "source_meeting.wav"
    original.write_bytes(b"RIFF....WAVEfmt ")
    upload_copy = tmp_path / "uploads" / "source_meeting.wav"
    upload_copy.parent.mkdir(exist_ok=True)
    upload_copy.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(
        upload_copy, "source_meeting.wav", "gigaam-v3-e2e-ctc", original_path=original
    )
    finished = wait_done(manager, job.id)

    assert finished.status == "done"
    # Копия в папке задачи не создаётся; сохраняется исходное расположение.
    stored = list((paths.results / job.id).glob("source*"))
    assert stored == []
    assert finished.original_path == str(original.resolve())
    detail = finished.detail()
    assert detail["original_path"] == str(original.resolve())

    # После завершения work-dir очищается, перезапуск читает исходник с места.
    manager.restart_recognition(job.id)
    retried = wait_done(manager, job.id)
    assert retried.status == "done"
    assert original.is_file()  # исходник не был ни перемещён, ни изменён
    manager.shutdown()


def test_restart_fails_clearly_when_original_is_gone(tmp_path: Path) -> None:
    """Исходник удалён — понятная ошибка вместо тихого падения."""
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    original = tmp_path / "meeting.wav"
    original.write_bytes(b"RIFF....WAVEfmt ")
    upload_copy = tmp_path / "uploads" / "meeting.wav"
    upload_copy.parent.mkdir(exist_ok=True)
    upload_copy.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(
        upload_copy, "meeting.wav", "gigaam-v3-e2e-ctc", original_path=original
    )
    finished = wait_done(manager, job.id)
    assert finished.status == "done"

    original.unlink()
    wait_source_gone(manager, job.id)
    with pytest.raises(FileNotFoundError, match="перемещён или удалён"):
        manager.restart_recognition(job.id)

    # Путь неизвестен вовсе — тоже понятная ошибка (после чистки work-dir).
    upload3 = tmp_path / "uploads" / "anon.wav"
    upload3.write_bytes(b"RIFF....WAVEfmt ")
    job_no_path = manager.submit(upload3, "anon.wav", "gigaam-v3-e2e-ctc")
    done = wait_done(manager, job_no_path.id)
    wait_source_gone(manager, done.id)
    with pytest.raises(FileNotFoundError, match="перемещён или удалён"):
        manager.restart_recognition(done.id)
    manager.shutdown()


def test_from_paths_endpoint_queues_local_files(tmp_path: Path) -> None:
    """Native-dialog endpoint: очередь по абсолютным путям без копирования."""
    paths = paths_for(tmp_path)
    settings = Settings()
    app = create_app(settings=settings, paths=paths, token=TOKEN, auth_enabled=True, port=12345)
    app.state.jobs.shutdown()
    app.state.jobs = JobManager(paths, lambda: app.state.settings, transcriber=fake_transcriber)

    with TestClient(app) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        good = tmp_path / "local.wav"
        good.write_bytes(b"RIFF....WAVEfmt ")
        bad = tmp_path / "notes.txt"
        bad.write_text("не аудио", encoding="utf-8")

        response = client.post(
            "/api/v1/jobs/from-paths",
            headers=headers,
            json={"paths": [str(good), str(bad), str(tmp_path / "missing.wav")]},
        )
        assert response.status_code == 202, response.text
        payload = response.json()
        assert len(payload["items"]) == 1
        assert payload["items"][0]["original_path"] == str(good.resolve())
        assert len(payload["errors"]) == 2

        for _ in range(100):
            detail = client.get(
                f"/api/v1/jobs/{payload['items'][0]['id']}", headers=headers
            ).json()
            if detail["status"] in {"done", "error"}:
                break
            time.sleep(0.02)
        assert detail["status"] == "done", detail
        assert good.is_file()


def test_reveal_source_endpoint(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    settings = Settings()
    app = create_app(settings=settings, paths=paths, token=TOKEN, auth_enabled=True, port=12345)
    app.state.jobs.shutdown()
    app.state.jobs = JobManager(paths, lambda: app.state.settings, transcriber=fake_transcriber)

    with TestClient(app) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        # Неизвестная задача — 404.
        assert (
            client.post("/api/v1/jobs/missing/reveal-source", headers=headers).status_code
            == 404
        )

        original = tmp_path / "meeting.wav"
        original.write_bytes(b"RIFF....WAVEfmt ")
        upload_copy = tmp_path / "uploads" / "meeting.wav"
        upload_copy.parent.mkdir(exist_ok=True)
        upload_copy.write_bytes(b"RIFF....WAVEfmt ")
        queued = client.post(
            "/api/v1/jobs",
            headers=headers,
            files={"file": ("meeting.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )
        assert queued.status_code == 202, queued.text
        job_id = queued.json()["id"]
        for _ in range(100):
            detail = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
            if detail["status"] in {"done", "error"}:
                break
            time.sleep(0.02)
        # Файлы исчезли (multipart-загрузка не знает исходного расположения,
        # temp-копия вычищена) — endpoint отвечает 409, а не падает.
        import shutil as _shutil

        for work_dir in (paths.temp / "jobs").glob(f"{job_id}*"):
            _shutil.rmtree(work_dir, ignore_errors=True)
        response = client.post(f"/api/v1/jobs/{job_id}/reveal-source", headers=headers)
        assert response.status_code == 409


def test_save_and_export_respect_view(tmp_path: Path) -> None:
    """«Сохранить как» пишет тот вид, который открыт в интерфейсе."""
    paths = paths_for(tmp_path)

    def summary_runner(
        job_id: str, progress: Callable[[float, str], None]
    ) -> dict[str, object]:
        assert job_id
        progress(0.5, "Саммаризация")
        return {"tl_dr": "Короткое содержание.", "topics": ["тест"]}

    settings = Settings(summarize_enabled=True)
    app = create_app(settings=settings, paths=paths, token=TOKEN, auth_enabled=True, port=12345)
    app.state.jobs.shutdown()
    app.state.jobs = JobManager(
        paths,
        lambda: app.state.settings,
        transcriber=fake_transcriber,
        summary_runner=summary_runner,
    )

    with TestClient(app) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        response = client.post(
            "/api/v1/jobs",
            headers=headers,
            files={"file": ("meeting.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )
        assert response.status_code == 202
        job_id = response.json()["id"]
        for _ in range(100):
            detail = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
            if detail["status"] in {"done", "error"} and detail["stages"]["summary"][
                "status"
            ] in {"done", "error", "skipped"}:
                break
            time.sleep(0.02)
        assert detail["status"] == "done", detail
        assert detail["stages"]["summary"]["status"] == "done", detail["stages"]

        # summary: текст саммари вместо сегментов; json — структура саммари.
        summary_md = client.get(
            f"/api/v1/jobs/{job_id}/export", headers=headers, params={"format": "md", "view": "summary"}
        )
        assert summary_md.status_code == 200
        assert "Саммари" in summary_md.text
        assert "Короткое содержание." in summary_md.text
        summary_json = client.get(
            f"/api/v1/jobs/{job_id}/export", headers=headers, params={"format": "json", "view": "summary"}
        )
        assert summary_json.status_code == 200
        assert "tl_dr" in summary_json.text

        # recognition (по умолчанию) — сегменты без спикеров.
        plain = client.get(f"/api/v1/jobs/{job_id}/export", headers=headers, params={"format": "txt"})
        assert plain.status_code == 200
        assert "тестовая" in plain.text
        assert "[" not in plain.text  # без диаризации нет меток спикеров/времени

        # save с view=summary в пользовательский путь.
        target = tmp_path / "saved" / "meeting.md"
        saved = client.post(
            f"/api/v1/jobs/{job_id}/save",
            headers=headers,
            json={"path": str(target), "format": "md", "view": "summary"},
        )
        assert saved.status_code == 200, saved.text
        assert "Саммари" in target.read_text(encoding="utf-8")


def wait_stage(
    manager: JobManager,
    job_id: str,
    stage: str,
    statuses: set[str],
    timeout: float = 5.0,
) -> Job:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        assert job is not None
        if job.stages[stage]["status"] in statuses:
            return job
        time.sleep(0.02)
    raise AssertionError(f"stage {stage} did not reach {statuses}")


def test_stage_controls_restart_diarization_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = paths_for(tmp_path)
    diarize_calls: list[int] = []
    summary_calls: list[str] = []
    summary_started = threading.Event()
    release_summary = threading.Event()

    def fake_diarize(source: Path, segments: list[dict[str, object]], **kwargs: object):
        assert source.is_file()
        diarize_calls.append(len(segments))
        stage_progress = kwargs["stage_progress"]
        assert callable(stage_progress)
        stage_progress("diarization", 0.5, "Спикеры")
        return tuple(
            SpeechSegment(
                float(segment["start_s"]),
                float(segment["end_s"]),
                str(segment["text"]),
                speaker="S1",
            )
            for segment in segments
        )

    def summary_runner(
        job_id: str, progress: Callable[[float, str], None]
    ) -> dict[str, object]:
        summary_calls.append(job_id)
        progress(0.4, "Саммаризация")
        if len(summary_calls) == 1:
            summary_started.set()
            assert release_summary.wait(5)
        return {"tl_dr": "Готовое саммари."}

    monkeypatch.setattr("airec.asr.manager.diarize_transcription", fake_diarize)
    settings = Settings(diarize_enabled=False, summarize_enabled=False)
    manager = JobManager(
        paths,
        lambda: settings,
        transcriber=fake_transcriber,
        summary_runner=summary_runner,
    )
    original = tmp_path / "meeting.wav"
    original.write_bytes(b"RIFF....WAVEfmt ")
    upload = tmp_path / "uploads" / "meeting.wav"
    upload.parent.mkdir(exist_ok=True)
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(
        upload, "meeting.wav", "gigaam-v3-e2e-ctc", original_path=original
    )
    wait_done(manager, job.id)

    manager.start_stage(job.id, "diarization")
    diarized = wait_stage(manager, job.id, "diarization", {"done", "error"})
    assert diarized.stages["diarization"]["status"] == "done"
    assert diarized.segments[0]["speaker"] == "S1"
    assert diarize_calls == [2]

    manager.restart_stage(job.id, "diarization")
    wait_stage(manager, job.id, "diarization", {"done", "error"})
    assert diarize_calls == [2, 2]
    assert manager.get(job.id).id == job.id  # type: ignore[union-attr]

    manager.start_stage(job.id, "summary")
    assert summary_started.wait(2)
    manager.stop_stage(job.id, "summary")
    stopped = manager.get(job.id)
    assert stopped is not None
    assert stopped.stages["summary"]["status"] == "skipped"
    release_summary.set()
    time.sleep(0.15)
    stopped = manager.get(job.id)
    assert stopped is not None
    assert stopped.summary is None

    manager.restart_stage(job.id, "summary")
    finished = wait_stage(manager, job.id, "summary", {"done", "error"})
    assert finished.stages["summary"]["status"] == "done"
    assert finished.summary == {"tl_dr": "Готовое саммари."}
    assert summary_calls == [job.id, job.id]
    manager.shutdown()


def test_auto_diarization_runs_before_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = paths_for(tmp_path)
    summary_speakers: list[str | None] = []

    def fake_diarize(source: Path, segments: list[dict[str, object]], **kwargs: object):
        stage_progress = kwargs["stage_progress"]
        assert callable(stage_progress)
        stage_progress("diarization", 0.5, "Спикеры")
        return tuple(
            SpeechSegment(
                float(segment["start_s"]),
                float(segment["end_s"]),
                str(segment["text"]),
                speaker="S1",
            )
            for segment in segments
        )

    def summary_runner(
        job_id: str, progress: Callable[[float, str], None]
    ) -> dict[str, object]:
        progress(1.0, "Готово")
        job = manager.get(job_id)
        assert job is not None
        summary_speakers.append(job.segments[0].get("speaker"))
        return {"tl_dr": "Саммари после спикеров."}

    monkeypatch.setattr("airec.asr.manager.diarize_transcription", fake_diarize)
    settings = Settings(diarize_enabled=True, summarize_enabled=True)
    manager = JobManager(
        paths,
        lambda: settings,
        transcriber=fake_transcriber,
        summary_runner=summary_runner,
    )
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_stage(manager, job.id, "summary", {"done", "error"})
    assert finished.stages["diarization"]["status"] == "done"
    assert finished.stages["summary"]["status"] == "done"
    assert summary_speakers == ["S1"]
    manager.shutdown()


def test_pipeline_active_until_last_auto_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Флаг автоконвейера живёт до конца последнего этапа (тост ждёт его)."""
    seen: dict[str, bool] = {}

    def fake_diarize(source: Path, segments: list[dict[str, object]], **kwargs: object):
        # Распознавание уже закончилось, диаризация ещё идёт: конвейер активен.
        job = manager.get(source.parent.name)
        assert job is not None
        seen["during_diarization"] = job.pipeline_active
        return segments

    def summary_runner(
        job_id: str, progress: Callable[[float, str], None]
    ) -> dict[str, object]:
        job = manager.get(job_id)
        assert job is not None
        seen["during_summary"] = job.pipeline_active
        return {"tl_dr": "Готово."}

    monkeypatch.setattr("airec.asr.manager.diarize_transcription", fake_diarize)
    settings = Settings(diarize_enabled=True, summarize_enabled=True)
    manager = JobManager(
        paths_for(tmp_path),
        lambda: settings,
        transcriber=fake_transcriber,
        summary_runner=summary_runner,
    )
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_stage(manager, job.id, "summary", {"done", "error"})
    assert finished.stages["summary"]["status"] == "done"
    assert seen == {"during_diarization": True, "during_summary": True}
    assert finished.pipeline_active is False
    manager.shutdown()


def test_pipeline_inactive_without_auto_stages(tmp_path: Path) -> None:
    """Без диаризации и саммари тост о завершении уходит сразу."""
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    upload = tmp_path / "note.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "note.wav", "gigaam-v3-e2e-ctc")
    finished = wait_stage(manager, job.id, "recognition", {"done", "error"})
    assert finished.status == "done"
    assert finished.pipeline_active is False
    manager.shutdown()


def test_recognition_stage_restart_keeps_job_id(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    original = tmp_path / "meeting.wav"
    original.write_bytes(b"RIFF....WAVEfmt ")
    upload_copy = tmp_path / "uploads" / "meeting.wav"
    upload_copy.parent.mkdir(exist_ok=True)
    upload_copy.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(
        upload_copy, "meeting.wav", "gigaam-v3-e2e-ctc", original_path=original
    )
    wait_done(manager, job.id)

    restarted = manager.restart_stage(job.id, "recognition")
    assert restarted.id == job.id
    assert restarted.status in {"queued", "running"}
    finished = wait_done(manager, job.id)
    assert finished.status == "done"
    assert finished.text == "Привет, это тестовая расшифровка."
    manager.shutdown()


def test_stage_action_endpoint(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    settings = Settings()

    def summary_runner(
        job_id: str, progress: Callable[[float, str], None]
    ) -> dict[str, object]:
        progress(1.0, "Готово")
        return {"tl_dr": f"Саммари для {job_id}"}

    app = create_app(
        settings=settings, paths=paths, token=TOKEN, auth_enabled=True, port=12345
    )
    app.state.jobs.shutdown()
    app.state.jobs = JobManager(
        paths,
        lambda: app.state.settings,
        transcriber=fake_transcriber,
        summary_runner=summary_runner,
    )

    with TestClient(app) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        response = client.post(
            "/api/v1/jobs",
            headers=headers,
            files={"file": ("meeting.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )
        assert response.status_code == 202
        job_id = response.json()["id"]
        for _ in range(100):
            detail = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
            if detail["status"] == "done":
                break
            time.sleep(0.02)
        assert detail["status"] == "done", detail

        started = client.post(
            f"/api/v1/jobs/{job_id}/stages/summary/start", headers=headers
        )
        assert started.status_code == 200, started.text
        for _ in range(100):
            detail = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()
            if detail["stages"]["summary"]["status"] in {"done", "error"}:
                break
            time.sleep(0.02)
        assert detail["stages"]["summary"]["status"] == "done", detail
        assert detail["summary"]["tl_dr"] == f"Саммари для {job_id}"


def test_update_stage_accepts_stage_token(tmp_path: Path) -> None:
    """Промежуточные проценты этапов доходят до stages.

    Раньше ``_update_stage`` сверял токен этапа с токеном ЗАДАЧИ и молча
    отбрасывал все тики прогресса диаризации/саммаризации — на экране
    оставались только 2% и 100%.
    """
    paths = paths_for(tmp_path)
    manager = JobManager(
        paths, lambda: Settings(recognize_immediately=False), transcriber=fake_transcriber
    )
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")
    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")

    token = manager._new_stage_token(job.id, "diarization")
    manager._update_stage(
        job.id,
        "diarization",
        status="running",
        progress=0.45,
        phase="Эмбеддинги спикеров",
        token=token,
    )
    stage = manager.get(job.id).stages["diarization"]
    assert stage["progress"] == 0.45
    assert stage["phase"] == "Эмбеддинги спикеров"
    manager.shutdown()


def test_queue_runs_one_job_at_a_time(tmp_path: Path) -> None:
    """Очередь — очередь: вторая задача ждёт freed слота (лимит 1 по умолчанию)."""
    paths = paths_for(tmp_path)
    gate = threading.Event()
    lock = threading.Lock()
    running: list[str] = []

    def gating_transcriber(source: Path, **kwargs: object) -> TranscriptionResult:
        with lock:
            running.append(source.parent.name)
        gate.wait(5)
        with lock:
            running.remove(source.parent.name)
        return TranscriptionResult(
            text="ок", model_id="m", duration_s=1.0, elapsed_s=0.1, rtf=1.0
        )

    manager = JobManager(paths, lambda: Settings(), transcriber=gating_transcriber)
    a = tmp_path / "a.wav"
    a.write_bytes(b"RIFF....WAVEfmt ")
    b = tmp_path / "b.wav"
    b.write_bytes(b"RIFF....WAVEfmt ")
    job_a = manager.submit(a, "a.wav", "m", move_uploaded=False)
    job_b = manager.submit(b, "b.wav", "m", move_uploaded=False)

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not running:
        time.sleep(0.02)
    assert running == [job_a.id], running
    # Вторая задача уже разобрана диспетчером, но ждёт свободного слота.
    assert manager.get(job_a.id).status == "running"
    assert manager.get(job_b.id).status == "queued"
    assert manager.get(job_b.id).paused is False

    gate.set()
    wait_done(manager, job_a.id)
    wait_done(manager, job_b.id)
    manager.shutdown()


def test_queue_respects_concurrency_setting(tmp_path: Path) -> None:
    """Лимит из настроек: две задачи идут параллельно при max_concurrent_jobs=2."""
    paths = paths_for(tmp_path)
    gate = threading.Event()
    lock = threading.Lock()
    running: list[str] = []

    def gating_transcriber(source: Path, **kwargs: object) -> TranscriptionResult:
        with lock:
            running.append(source.parent.name)
        gate.wait(5)
        with lock:
            running.remove(source.parent.name)
        return TranscriptionResult(
            text="ок", model_id="m", duration_s=1.0, elapsed_s=0.1, rtf=1.0
        )

    manager = JobManager(
        paths, lambda: Settings(max_concurrent_jobs=2), transcriber=gating_transcriber
    )
    a = tmp_path / "a.wav"
    a.write_bytes(b"RIFF....WAVEfmt ")
    b = tmp_path / "b.wav"
    b.write_bytes(b"RIFF....WAVEfmt ")
    job_a = manager.submit(a, "a.wav", "m", move_uploaded=False)
    job_b = manager.submit(b, "b.wav", "m", move_uploaded=False)

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and len(running) < 2:
        time.sleep(0.02)
    assert sorted(running) == sorted([job_a.id, job_b.id]), running

    gate.set()
    wait_done(manager, job_a.id)
    wait_done(manager, job_b.id)
    manager.shutdown()


def test_duration_known_before_recognition(tmp_path: Path) -> None:
    """Длительность WAV читается из заголовка при добавлении, а не после прогона."""
    paths = paths_for(tmp_path)
    manager = JobManager(
        paths, lambda: Settings(recognize_immediately=False), transcriber=fake_transcriber
    )
    import wave as wave_mod

    wav = tmp_path / "tone.wav"
    with wave_mod.open(str(wav), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(8000)
        fh.writeframes(b"\x00\x00" * 8000)  # ровно 1 секунда
    job = manager.submit(wav, "tone.wav", "m", move_uploaded=False)

    deadline = time.monotonic() + 5
    current = manager.get(job.id)
    while time.monotonic() < deadline:
        current = manager.get(job.id)
        if current.duration_s is not None:
            break
        time.sleep(0.02)
    assert current.duration_s is not None
    assert abs(current.duration_s - 1.0) < 0.05
    # Задача по-прежнему ждёт запуска: проб длительности ничего не стартовал.
    assert current.status == "queued"
    manager.shutdown()


def test_manager_creates_review_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # После распознавания готовится компактный MP3 для плеера проверки.
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)
    encoded: list[Path] = []

    def fake_encode(source: Path, destination: Path, *, ffmpeg: str | None) -> Path:
        encoded.append(destination)
        destination.write_bytes(b"mp3")
        return destination

    monkeypatch.setattr(manager_module, "encode_review_mp3", fake_encode)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_done(manager, job.id)

    assert finished.status == "done"
    # Кодирование уходит после отметки "done" (параллельно диаризации) —
    # ждём его завершения, а не полагаемся на мгновенность.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not encoded:
        time.sleep(0.02)
    assert encoded == [paths.results / job.id / "review.mp3"]
    assert encoded[0].is_file()
    manager.shutdown()


def test_manager_review_audio_failure_is_not_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from airec.asr.audio import AudioError

    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=fake_transcriber)

    def bad_encode(source: Path, destination: Path, *, ffmpeg: str | None) -> Path:
        raise AudioError("ffmpeg сломался")

    monkeypatch.setattr(manager_module, "encode_review_mp3", bad_encode)
    upload = tmp_path / "meeting.wav"
    upload.write_bytes(b"RIFF....WAVEfmt ")

    job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
    finished = wait_done(manager, job.id)

    # Ошибка кодирования не валит задачу — плеер уйдёт в запасной путь.
    assert finished.status == "done"
    assert not (paths.results / job.id / "review.mp3").is_file()
    manager.shutdown()
