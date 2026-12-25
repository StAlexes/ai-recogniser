from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from airec.api.app import create_app
from airec.core.config import Settings
from airec.core.paths import AppPaths
from airec.version import __version__

TOKEN = "test-token"


def make_client(tmp_path: Path, ui_dir: Path | None = None) -> TestClient:
    monkeypatch_paths = AppPaths(
        root=tmp_path,
        data=tmp_path,
        models=tmp_path / "models",
        cache=tmp_path / "cache",
        logs=tmp_path / "logs",
        results=tmp_path / "results",
        temp=tmp_path / "temp",
        bin=tmp_path / "bin",
        ui=ui_dir or (tmp_path / "ui-dist"),
    )
    monkeypatch_paths.ensure()
    app = create_app(
        settings=Settings(),
        paths=monkeypatch_paths,
        token=TOKEN,
        auth_enabled=True,
        port=12345,
    )
    return TestClient(app)


def test_health_requires_token(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        assert client.get("/api/v1/health").status_code == 401
        response = client.get("/api/v1/health", headers={"Authorization": f"Bearer {TOKEN}"})
        assert response.status_code == 200
        assert response.json()["version"] == __version__
        assert response.json()["status"] == "ok"


def test_healthz_is_public(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        assert client.get("/healthz").json() == {"status": "ok"}


def test_static_ui_is_public_but_api_is_not(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        assert client.get("/").status_code == 200
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/api/v1/settings").status_code == 401


def test_settings_update_persists(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        current = client.get("/api/v1/settings", headers=headers).json()
        current["theme"] = "dark"
        current["close_to_tray"] = False

        response = client.put("/api/v1/settings", json=current, headers=headers)
        assert response.status_code == 200
        assert response.json()["theme"] == "dark"
        assert (tmp_path / "config.json").exists()


def test_jobs_empty_and_upload_validation(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        assert client.get("/api/v1/jobs", headers=headers).json()["total"] == 0
        assert client.post("/api/v1/jobs", headers=headers).status_code == 422
        response = client.post(
            "/api/v1/jobs",
            headers=headers,
            files={"file": ("notes.txt", b"not audio", "text/plain")},
        )
        assert response.status_code == 400
        assert "формат" in response.json()["detail"]
        # WMV принимается наравне с аудио- и видеофайлами.
        response = client.post(
            "/api/v1/jobs",
            headers=headers,
            files={"file": ("clip.wmv", b"ASF mock video payload", "video/x-ms-wmv")},
        )
        assert response.status_code == 202
        assert response.json()["filename"] == "clip.wmv"


def test_glossary_crud_and_sets(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        # Записи: создание, дубли, редактирование.
        created = client.post(
            "/api/v1/glossary/entries",
            headers=headers,
            json={"term": "CAD", "variants": ["кад", "кэд"], "note": "САПР"},
        )
        assert created.status_code == 200
        entry = created.json()
        assert entry["variants"] == ["кад", "кэд"]
        assert client.post(
            "/api/v1/glossary/entries",
            headers=headers,
            json={"term": "cad"},
        ).status_code == 409
        updated = client.put(
            f"/api/v1/glossary/entries/{entry['id']}",
            headers=headers,
            json={"term": "CAD", "variants": ["кад"], "note": ""},
        )
        assert updated.status_code == 200
        assert updated.json()["variants"] == ["кад"]
        # Комплекты: состав, удаление комплекта не удаляет термины.
        term2 = client.post(
            "/api/v1/glossary/entries", headers=headers, json={"term": "SAP"}
        ).json()
        created_set = client.post(
            "/api/v1/glossary/sets",
            headers=headers,
            json={"name": "Проектирование", "entry_ids": [entry["id"], term2["id"]]},
        )
        assert created_set.status_code == 200
        glossary_set = created_set.json()
        assert sorted(glossary_set["entry_ids"]) == sorted([entry["id"], term2["id"]])
        items = client.get("/api/v1/glossary/entries", headers=headers).json()["items"]
        assert len(items) == 2
        assert client.delete(
            f"/api/v1/glossary/sets/{glossary_set['id']}", headers=headers
        ).status_code == 200
        assert len(client.get("/api/v1/glossary/entries", headers=headers).json()["items"]) == 2
        # Несуществующие ссылки и записи.
        assert client.post(
            "/api/v1/glossary/sets",
            headers=headers,
            json={"name": "Пусто", "entry_ids": ["missing"]},
        ).status_code == 400
        assert (
            client.delete("/api/v1/glossary/entries/missing", headers=headers).status_code
            == 404
        )


def test_glossary_settings_validation(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        current = client.get("/api/v1/settings", headers=headers).json()
        current["summary_glossary"] = "all"
        assert client.put("/api/v1/settings", json=current, headers=headers).status_code == 200
        current["summary_glossary"] = "banana"
        assert client.put("/api/v1/settings", json=current, headers=headers).status_code == 422


def test_summarize_preview_includes_glossary(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        client.post(
            "/api/v1/glossary/entries",
            headers=headers,
            json={"term": "CAD", "variants": ["кад"], "note": "САПР"},
        )
        client.put(
            "/api/v1/settings",
            headers=headers,
            json={**client.get("/api/v1/settings", headers=headers).json(),
                  "summary_glossary": "all"},
        )

        preview = client.post("/api/v1/llm/summarize-preview", headers=headers)
        assert preview.status_code == 200
        data = preview.json()
        assert data["glossary"]["source"] == "all"
        assert data["glossary"]["label"] == "Весь словарь"
        assert data["glossary"]["total"] == 1
        assert data["glossary"]["passed"] == 1
        user_message = data["messages"][-1]["content"]
        assert "CAD" in user_message
        assert "«кад»" in user_message

        # Выбранный источник «none»: справочника в промпте нет.
        client.put(
            "/api/v1/settings",
            headers=headers,
            json={**client.get("/api/v1/settings", headers=headers).json(),
                  "summary_glossary": "none"},
        )
        preview = client.post("/api/v1/llm/summarize-preview", headers=headers)
        data = preview.json()
        assert data["glossary"]["total"] == 0
        assert all("CAD" not in m["content"] for m in data["messages"])


def test_job_result_endpoints_require_ready_job(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        assert client.get("/api/v1/jobs/missing", headers=headers).status_code == 404
        assert client.get("/api/v1/jobs/missing/result", headers=headers).status_code == 404


def test_job_audio_prefers_review_mp3(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        upload = client.post(
            "/api/v1/jobs",
            headers=headers,
            files={"file": ("meeting.wav", b"RIFF....WAVEfmt ", "audio/wav")},
        )
        assert upload.status_code == 202
        job_id = upload.json()["id"]
        manager = client.app.state.jobs
        # Без конвертации (ffmpeg=None) кодирование падает — тест детерминирован.
        manager._resolve_ffmpeg = lambda source, progress=None, cancel=None: None

        # Запасной путь: MP3 ещё нет — отдаётся оригинал.
        fallback = client.get(f"/api/v1/jobs/{job_id}/audio", headers=headers)
        assert fallback.status_code == 200
        assert fallback.headers["content-type"].startswith("audio/wav")
        assert fallback.content == b"RIFF....WAVEfmt "

        # Готовый MP3 (создан после распознавания или лениво) — приоритет.
        review = manager._review_audio_path(job_id)
        review.parent.mkdir(parents=True, exist_ok=True)
        review.write_bytes(b"ID3 review mp3")
        response = client.get(f"/api/v1/jobs/{job_id}/audio", headers=headers)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("audio/mpeg")
        assert response.content == b"ID3 review mp3"


def test_models_catalog(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        response = client.get("/api/v1/models", headers={"Authorization": f"Bearer {TOKEN}"})
        assert response.status_code == 200
        ids = {item["id"] for item in response.json()["items"]}
        # GigaAM v4 — новая линейка по умолчанию; v3 остаётся для совместимости.
        assert "gigaam-v4-e2e-ctc" in ids
        assert "gigaam-v4-e2e-rnnt" in ids
        assert "gigaam-multilingual-v2-e2e-rnnt" in ids
        assert "gigaam-v3-e2e-ctc" in ids
        assert "gigaam-vad" in ids


def test_llm_devices_parses_list_devices_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /llm/devices парсит вывод llama-server --list-devices."""
    from airec.api import llm as llm_api

    captured_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        captured_cmds.append(cmd)
        return SimpleNamespace(
            stdout="Available devices:\n  Vulkan0: AMD Radeon 780M Graphics (16286 MiB, 15472 MiB free)\n  Vulkan1: Some Other GPU (8192 MiB, 8000 MiB free)\n",
            stderr="",
            returncode=0,
        )

    monkeypatch.setattr(llm_api.subprocess, "run", fake_run)
    monkeypatch.setattr(
        llm_api,
        "find_llama_server",
        lambda paths, custom=None, *, device="cpu": Path("C:/fake/llama-server.exe"),
    )

    with make_client(tmp_path) as client:
        response = client.get(
            "/api/v1/llm/devices", headers={"Authorization": f"Bearer {TOKEN}"}
        )

    assert response.status_code == 200
    devices = response.json()["devices"]
    assert devices == [
        {
            "id": "Vulkan0",
            "name": "AMD Radeon 780M Graphics",
            "memory": "16286 MiB, 15472 MiB free",
        },
        {"id": "Vulkan1", "name": "Some Other GPU", "memory": "8192 MiB, 8000 MiB free"},
    ]
    assert captured_cmds[0][1:] == ["--list-devices"]


def test_llm_devices_empty_when_no_runtime(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        response = client.get(
            "/api/v1/llm/devices", headers={"Authorization": f"Bearer {TOKEN}"}
        )
    assert response.status_code == 200
    assert response.json() == {"devices": []}


def test_spa_fallback_does_not_capture_api(tmp_path: Path) -> None:
    ui = tmp_path / "ui"
    ui.mkdir()
    (ui / "index.html").write_text("<html>ui-shell</html>", encoding="utf-8")

    with make_client(tmp_path, ui_dir=ui) as client:
        assert client.get("/queue").text == "<html>ui-shell</html>"
        assert client.get("/api/nope", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 404


def test_external_models_check_endpoint(tmp_path: Path) -> None:
    """Кнопка «Проверить доступ»: маршрут жив, недоступный сервер → ok=false."""
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with make_client(tmp_path) as client:
        current = client.get("/api/v1/settings", headers=headers).json()
        current["llm_provider"] = "external"
        current["external_llm_base_url"] = "http://127.0.0.1:1"
        current["llm_model"] = "bonsai-2.5:27b-mtp"
        updated = client.put("/api/v1/settings", json=current, headers=headers)
        assert updated.status_code == 200

        response = client.get("/api/v1/llm/external-models", headers=headers)
        assert response.status_code == 200
        payload = response.json()
        assert payload["ok"] is False
        assert payload["error"]


def test_glossary_import_xlsx(tmp_path: Path) -> None:
    from test_glossary import make_xlsx

    sheet_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        # Заголовок пропускается, дубликат обновляется, а не дублируется.
        data = make_xlsx(
            [
                ["Термин", "Варианты", "Пояснение"],
                ["CAD", "кад, кэд", "САПР"],
                ["CAD", "кад", ""],
            ]
        )
        response = client.post(
            "/api/v1/glossary/import",
            headers=headers,
            files={"file": ("terms.xlsx", data, sheet_type)},
        )
        assert response.status_code == 200
        report = response.json()
        assert report["added"] == 1
        assert report["updated"] == 1
        assert report["errors"] == []
        items = client.get("/api/v1/glossary/entries", headers=headers).json()["items"]
        assert len(items) == 1
        assert items[0]["term"] == "CAD"
        assert items[0]["variants"] == ["кад"]

        # Не Excel по расширению — понятная ошибка.
        response = client.post(
            "/api/v1/glossary/import",
            headers=headers,
            files={"file": ("terms.xls", b"old format", "application/vnd.ms-excel")},
        )
        assert response.status_code == 400
        assert ".xlsx" in response.json()["detail"]

        # Битый файл с правильным расширением — тоже понятная ошибка.
        response = client.post(
            "/api/v1/glossary/import",
            headers=headers,
            files={"file": ("broken.xlsx", b"not a zip", sheet_type)},
        )
        assert response.status_code == 400
        assert "прочитать" in response.json()["detail"]


def test_reveal_data_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from airec.api import system as system_api

    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        opened: list[str] = []
        monkeypatch.setattr(
            system_api.os, "startfile", lambda path: opened.append(str(path))
        )

        response = client.post("/api/v1/reveal-data", headers=headers)

        assert response.status_code == 200
        # В тестовой конфигурации папка данных — сам tmp_path.
        assert response.json()["path"] == str(tmp_path)
        assert opened == [str(tmp_path)]
