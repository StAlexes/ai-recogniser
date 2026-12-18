"""Режим проверки спикеров: отчёт diarization_review.json и эндпоинты."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from airec.api.app import create_app
from airec.asr.manager import REVIEW_FILE_NAME, Job
from airec.core.config import Settings
from airec.core.paths import AppPaths

TOKEN = "test-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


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


def make_done_job(tmp_path: Path, paths: AppPaths) -> Job:
    """Завершённая задача с двумя спикерами; исходник лежит рядом."""
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"RIFF....WAVEfmt ")
    job = Job(
        id="20260101-000000-review1",
        filename="meeting.wav",
        status="done",
        text="Фрагмент один Фрагмент два Фрагмент три",
        original_path=str(source),
    )
    job.segments = [
        {"start_s": 0.0, "end_s": 6.0, "text": "Фрагмент один", "speaker": "Спикер 1"},
        {"start_s": 6.0, "end_s": 12.0, "text": "Фрагмент два", "speaker": "Спикер 2"},
        {"start_s": 12.0, "end_s": 18.0, "text": "Фрагмент три", "speaker": "Спикер 1"},
        # Фрагмент без текста в отчёт не попадает (его не видно в UI).
        {"start_s": 18.0, "end_s": 20.0, "text": "  ", "speaker": "Спикер 1"},
    ]
    directory = paths.results / job.id
    directory.mkdir(parents=True)
    (directory / "job.json").write_text(
        json.dumps(asdict(job), ensure_ascii=False),
        encoding="utf-8",
    )
    return job


@pytest.fixture()
def client(tmp_path: Path) -> tuple[TestClient, Path]:
    paths = paths_for(tmp_path)
    make_done_job(tmp_path, paths)
    app = create_app(
        settings=Settings(), paths=paths, token=TOKEN, auth_enabled=True, port=12345
    )
    with TestClient(app) as test_client:
        yield test_client, tmp_path


def test_review_404_before_first_save(client: tuple[TestClient, Path]) -> None:
    test_client, _tmp_path = client
    job_id = "20260101-000000-review1"
    assert (
        test_client.get(f"/api/v1/jobs/{job_id}/review", headers=HEADERS).status_code
        == 404
    )


def test_review_roundtrip(client: tuple[TestClient, Path]) -> None:
    test_client, tmp_path = client
    job_id = "20260101-000000-review1"
    url = f"/api/v1/jobs/{job_id}/review"

    saved = test_client.put(
        url,
        headers=HEADERS,
        json={
            "corrections": [
                {"index": 1, "correct": "Спикер 1", "comment": "это тот же голос"}
            ]
        },
    )
    assert saved.status_code == 200, saved.text
    report = saved.json()

    # Исправление заполнено данными задачи: сервер, а не UI, знает метку.
    assert report["corrections"] == [
        {
            "index": 1,
            "start_s": 6.0,
            "end_s": 12.0,
            "text": "Фрагмент два",
            "assigned": "Спикер 2",
            "correct": "Спикер 1",
            "comment": "это тот же голос",
        }
    ]
    assert report["version"] == 1
    assert report["job"]["filename"] == "meeting.wav"
    # Фрагмент без текста не входит в исходную разметку.
    assert len(report["original_labels"]) == 3
    assert report["stats"]["fragments"] == 3
    assert report["stats"]["corrected"] == 1
    assert report["stats"]["speaker_counts_original"] == {"Спикер 1": 2, "Спикер 2": 1}
    assert report["stats"]["speaker_counts_corrected"] == {"Спикер 1": 3}
    # Снимок настроек: активный движок и его группа гиперпараметров.
    assert report["settings"]["engine"] == "pyannote"
    assert report["settings"]["group"] is not None
    assert report["settings"]["group"]["id"] == "meeting"

    assert (tmp_path / "results" / job_id / REVIEW_FILE_NAME).is_file()

    loaded = test_client.get(url, headers=HEADERS)
    assert loaded.status_code == 200
    assert loaded.json() == report


def test_review_speaker_names_roundtrip(client: tuple[TestClient, Path]) -> None:
    """Имена спикеров сохраняются в отчёте и попадают в текст с диаризацией.

    Сценарий пользователя: послушал отрывки спикера, написал имя — имя
    подставляется в text_speakers/transcript_speakers.txt и уходит в саммари.
    """
    test_client, tmp_path = client
    job_id = "20260101-000000-review1"
    url = f"/api/v1/jobs/{job_id}/review"

    saved = test_client.put(
        url,
        headers=HEADERS,
        json={
            "corrections": [],
            "speaker_names": {"Спикер 2": "Елена Михайловна"},
        },
    )
    assert saved.status_code == 200, saved.text
    report = saved.json()
    assert report["speaker_names"] == {"Спикер 2": "Елена Михайловна"}

    loaded = test_client.get(url, headers=HEADERS)
    assert loaded.status_code == 200
    assert loaded.json()["speaker_names"] == {"Спикер 2": "Елена Михайловна"}

    # Имя подставлено в отображаемый текст (метка системной разметки не тронута).
    detail = test_client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS).json()
    assert "Елена Михайловна" in detail["text_speakers"]
    assert "[00:06" in detail["text_speakers"]

    # Файл результата перезаписан с именем.
    speakers_file = tmp_path / "results" / job_id / "transcript_speakers.txt"
    assert "Елена Михайловна" in speakers_file.read_text(encoding="utf-8")

    # Повторное сохранение только исправлений не стирает имена.
    again = test_client.put(
        url,
        headers=HEADERS,
        json={"corrections": [{"index": 0, "correct": "Спикер 2"}]},
    )
    assert again.status_code == 200
    assert again.json()["speaker_names"] == {"Спикер 2": "Елена Михайловна"}

    # Имя неизвестного спикера отклоняется.
    bad = test_client.put(
        url,
        headers=HEADERS,
        json={"corrections": [], "speaker_names": {"Спикер 9": "Кто-то"}},
    )
    assert bad.status_code == 400

    # Пустое значение убирает имя.
    cleared = test_client.put(
        url,
        headers=HEADERS,
        json={"corrections": [], "speaker_names": {"Спикер 2": ""}},
    )
    assert cleared.status_code == 200
    assert cleared.json()["speaker_names"] == {}


def test_review_created_at_stable_across_saves(
    client: tuple[TestClient, Path],
) -> None:
    test_client, _tmp_path = client
    url = "/api/v1/jobs/20260101-000000-review1/review"
    first = test_client.put(url, headers=HEADERS, json={"corrections": []}).json()
    second = test_client.put(
        url,
        headers=HEADERS,
        json={"corrections": [{"index": 0, "correct": "Спикер 2"}]},
    ).json()
    assert first["created_at"] == second["created_at"]
    assert second["corrections"][0]["assigned"] == "Спикер 1"


def test_review_validates_corrections(client: tuple[TestClient, Path]) -> None:
    test_client, _tmp_path = client
    url = "/api/v1/jobs/20260101-000000-review1/review"

    # Номер вне списка фрагментов (в списке три фрагмента).
    assert (
        test_client.put(
            url, headers=HEADERS, json={"corrections": [{"index": 9, "correct": "Спикер 1"}]}
        ).status_code
        == 400
    )
    # Спикер, которого нет в разметке, и не следующий новый номер.
    assert (
        test_client.put(
            url, headers=HEADERS, json={"corrections": [{"index": 0, "correct": "Спикер 7"}]}
        ).status_code
        == 400
    )
    # Дубликат фрагмента.
    assert (
        test_client.put(
            url,
            headers=HEADERS,
            json={
                "corrections": [
                    {"index": 0, "correct": "Спикер 2"},
                    {"index": 0, "correct": "Спикер 1"},
                ]
            },
        ).status_code
        == 400
    )
    # Пустой правильный спикер отсекается валидацией схемы.
    assert (
        test_client.put(
            url, headers=HEADERS, json={"corrections": [{"index": 0, "correct": ""}]}
        ).status_code
        == 422
    )
    # Новый спикер — только следующий по номеру.
    ok = test_client.put(
        url, headers=HEADERS, json={"corrections": [{"index": 2, "correct": "Спикер 3"}]}
    )
    assert ok.status_code == 200
    assert ok.json()["stats"]["speaker_counts_corrected"] == {
        "Спикер 1": 1,
        "Спикер 2": 1,
        "Спикер 3": 1,
    }
    # Введённая метка действительна и для следующих исправлений.
    ok = test_client.put(
        url,
        headers=HEADERS,
        json={
            "corrections": [
                {"index": 2, "correct": "Спикер 3"},
                {"index": 1, "correct": "Спикер 3"},
            ]
        },
    )
    assert ok.status_code == 200
    assert ok.json()["stats"]["speaker_counts_corrected"] == {
        "Спикер 1": 1,
        "Спикер 3": 2,
    }


def test_review_unknown_job_is_404(client: tuple[TestClient, Path]) -> None:
    test_client, _tmp_path = client
    assert (
        test_client.put(
            "/api/v1/jobs/unknown/review", headers=HEADERS, json={"corrections": []}
        ).status_code
        == 404
    )


def test_review_export_via_save_and_export(
    client: tuple[TestClient, Path],
) -> None:
    test_client, tmp_path = client
    job_id = "20260101-000000-review1"
    test_client.put(
        f"/api/v1/jobs/{job_id}/review",
        headers=HEADERS,
        json={"corrections": [{"index": 1, "correct": "Спикер 1"}]},
    )

    target = tmp_path / "out" / "review.json"
    saved = test_client.post(
        f"/api/v1/jobs/{job_id}/save",
        headers=HEADERS,
        json={"path": str(target), "view": "review"},
    )
    assert saved.status_code == 200, saved.text
    exported = json.loads(target.read_text(encoding="utf-8"))
    assert exported["stats"]["corrected"] == 1

    response = test_client.get(
        f"/api/v1/jobs/{job_id}/export", params={"view": "review", "format": "json"},
        headers=HEADERS,
    )
    assert response.status_code == 200
    assert json.loads(response.text)["stats"]["corrected"] == 1


def test_audio_endpoint_serves_source(
    client: tuple[TestClient, Path],
) -> None:
    test_client, tmp_path = client
    job_id = "20260101-000000-review1"
    response = test_client.get(f"/api/v1/jobs/{job_id}/audio", headers=HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content.startswith(b"RIFF")

    (tmp_path / "meeting.wav").unlink()
    missing = test_client.get(f"/api/v1/jobs/{job_id}/audio", headers=HEADERS)
    assert missing.status_code == 409

    unknown = test_client.get("/api/v1/jobs/unknown/audio", headers=HEADERS)
    assert unknown.status_code == 404


def test_review_requires_finished_job(tmp_path: Path) -> None:
    """Для выполняющейся задачи отчёт недоступен — разметка ещё меняется."""
    paths = paths_for(tmp_path)
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"RIFF....WAVEfmt ")
    job = Job(
        id="20260101-000000-review2",
        filename="meeting.wav",
        status="running",
        original_path=str(source),
    )
    job.segments = [
        {"start_s": 0.0, "end_s": 6.0, "text": "Фрагмент один", "speaker": "Спикер 1"}
    ]
    directory = paths.results / job.id
    directory.mkdir(parents=True)
    (directory / "job.json").write_text(
        json.dumps(asdict(job), ensure_ascii=False), encoding="utf-8"
    )
    app = create_app(
        settings=Settings(), paths=paths, token=TOKEN, auth_enabled=True, port=12345
    )
    with TestClient(app) as test_client:
        assert (
            test_client.get(
                f"/api/v1/jobs/{job.id}/review", headers=HEADERS
            ).status_code
            == 409
        )
        assert (
            test_client.put(
                f"/api/v1/jobs/{job.id}/review",
                headers=HEADERS,
                json={"corrections": []},
            ).status_code
            == 409
        )
        # Аудио доступно и до завершения — по нему можно проверять.
        assert (
            test_client.get(f"/api/v1/jobs/{job.id}/audio", headers=HEADERS).status_code
            == 200
        )


def test_review_corrections_reach_text_speakers(
    client: tuple[TestClient, Path],
) -> None:
    """Исправления (не только имена) попадают в text_speakers.

    Правка «фрагмент два — Спикер 1» переставляет реплику в тексте: метки
    в отчёте — слой отображения, и расшифровка обязана её отражать.
    """
    test_client, _tmp_path = client
    job_id = "20260101-000000-review1"
    saved = test_client.put(
        f"/api/v1/jobs/{job_id}/review",
        headers=HEADERS,
        json={"corrections": [{"index": 1, "correct": "Спикер 1"}]},
    )
    assert saved.status_code == 200, saved.text

    detail = test_client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS).json()
    text = detail["text_speakers"]
    assert "Фрагмент один" in text and "Фрагмент два" in text
    # Метка «Спикер 2» исчезла: единственный её фрагмент переклеен.
    assert "Спикер 2" not in text
    # Реплики одного спикера склеились в одну строку с общим интервалом.
    assert "Фрагмент один Фрагмент два Фрагмент три" in text


def test_review_names_and_corrections_apply_together(
    client: tuple[TestClient, Path],
) -> None:
    """Имена и объединения реплик применяются одним сохранением.

    Раньше ветка изменившихся имён пересобирала текст без исправлений:
    объединённые реплики оставались под старой меткой и выглядели как
    «имена не применились».  Текст обязан строиться из исходной
    разметки + исправлений + имён.
    """
    test_client, _tmp_path = client
    job_id = "20260101-000000-review1"
    saved = test_client.put(
        f"/api/v1/jobs/{job_id}/review",
        headers=HEADERS,
        json={
            "corrections": [{"index": 1, "correct": "Спикер 1"}],
            "speaker_names": {"Спикер 1": "Игорь"},
        },
    )
    assert saved.status_code == 200, saved.text

    detail = test_client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS).json()
    text = detail["text_speakers"]
    # Имя подставлено вместо метки, метки в тексте больше нет.
    assert "Игорь:" in text
    assert "Спикер" not in text
    # Объединение реплик применилось тем же сохранением: три фрагмента
    # одного спикера — одна строка с общим интервалом.
    assert "Фрагмент один Фрагмент два Фрагмент три" in text


def test_review_noise_mark_reaches_text(
    client: tuple[TestClient, Path],
) -> None:
    """Пометка «Шум» — псевдоспикер: реплика прицепляется к соседям.

    Средний фрагмент помечен шумом; зазоры до обоих соседей равны, поэтому
    его текст уходит к предыдущей строке и дальше склеивается с ней в одну
    реплику.  Строки «Шум» в тексте нет.
    """
    test_client, _tmp_path = client
    job_id = "20260101-000000-review1"
    saved = test_client.put(
        f"/api/v1/jobs/{job_id}/review",
        headers=HEADERS,
        json={"corrections": [{"index": 1, "correct": "Шум"}]},
    )
    assert saved.status_code == 200, saved.text

    report = saved.json()
    assert report["stats"]["speaker_counts_corrected"]["Шум"] == 1

    detail = test_client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS).json()
    text = detail["text_speakers"]
    lines = text.splitlines()
    # Шум прицепился к предыдущей строке (зазоры равны — побеждает
    # предыдущий сосед); «Фрагмент три» отстоит на 6 с — отдельная строка.
    assert lines[0].endswith("Фрагмент один Фрагмент два")
    assert "Фрагмент три" in lines[1]
    assert "Шум" not in text


def test_review_save_keeps_summary(tmp_path: Path) -> None:
    """Сохранение проверки спикеров не уничтожает готовое саммари.

    Без правок саммари не трогается вовсе (перегенерации нет).  При
    изменении имён готовый результат остаётся виден, пока идёт
    перегенерация, и подменяется только готовым новым; при ошибке или
    отмене перегенерации старое саммари вообще никуда не девается.
    Текст с диаризацией при этом перестраивается под новые имена.
    """
    paths = paths_for(tmp_path)
    make_done_job(tmp_path, paths)
    app = create_app(
        settings=Settings(summarize_enabled=True),
        paths=paths,
        token=TOKEN,
        auth_enabled=True,
        port=12345,
    )
    with TestClient(app) as test_client:
        job_id = "20260101-000000-review1"
        url = f"/api/v1/jobs/{job_id}/review"
        manager = test_client.app.state.jobs

        calls: list[str] = []
        release = threading.Event()

        def fake_runner(job: str, progress: Any) -> dict[str, Any]:
            calls.append(job)
            release.wait(timeout=5)
            return {"key_points": ["новое саммари"]}

        manager.set_summary_runner(fake_runner)

        # Первое сохранение фиксирует отчёт (правок нет).
        payload = {"corrections": [], "speaker_names": {}}
        assert test_client.put(url, headers=HEADERS, json=payload).status_code == 200

        # Появилось готовое саммари (суммаризация отработала после проверки).
        with manager._lock:
            job = manager._jobs[job_id]
            job.summary = {"key_points": ["пункт"]}
            job.summary_text = "Готовое саммари"
            job.stages["summary"].update(status="done", phase="Готово", progress=1.0)

        # Тот же отчёт сохраняется повторно (вышел из проверки, ничего не
        # меняя): саммари на месте, перегенерация не запускалась.
        assert test_client.put(url, headers=HEADERS, json=payload).status_code == 200
        detail = test_client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS).json()
        assert detail["summary"] == {"key_points": ["пункт"]}
        assert detail["summary_text"] == "Готовое саммари"
        assert detail["stages"]["summary"]["status"] == "done"
        assert calls == []

        # Изменившиеся имена: текст перестраивается, саммари остаётся, пока
        # идёт перегенерация.
        changed = test_client.put(
            url,
            headers=HEADERS,
            json={"corrections": [], "speaker_names": {"Спикер 1": "Елена"}},
        )
        assert changed.status_code == 200
        detail = test_client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS).json()
        assert "Елена:" in detail["text_speakers"]
        assert calls == [job_id]  # перегенерация запущена именно изменением
        assert detail["summary"] == {"key_points": ["пункт"]}  # старое видно
        assert detail["stages"]["summary"]["status"] == "running"

        # Перегенерация завершилась — только теперь саммари подменяется.
        release.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            detail = test_client.get(f"/api/v1/jobs/{job_id}", headers=HEADERS).json()
            if detail["stages"]["summary"]["status"] == "done":
                break
            time.sleep(0.05)
        assert detail["stages"]["summary"]["status"] == "done"
        assert detail["summary"] == {"key_points": ["новое саммари"]}


def test_review_reset_on_diarization_restart(
    client: tuple[TestClient, Path],
) -> None:
    """Перезапуск диаризации сбрасывает отчёт: индексы правок были
    привязаны к старым фрагментам и на новой разметке врали бы."""
    test_client, _tmp_path = client
    job_id = "20260101-000000-review1"
    test_client.put(
        f"/api/v1/jobs/{job_id}/review", headers=HEADERS, json={"corrections": []}
    )
    manager = test_client.app.state.jobs
    assert manager.load_review(job_id) is not None
    manager._reset_review(job_id)
    assert manager.load_review(job_id) is None
