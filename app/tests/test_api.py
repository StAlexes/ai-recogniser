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


def test_rag_is_disabled_cleanly(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        current = client.get("/api/v1/settings", headers=headers).json()
        current["rag_enabled"] = False
        assert client.put("/api/v1/settings", json=current, headers=headers).status_code == 200

        status = client.get("/api/v1/rag/status", headers=headers)
        assert status.status_code == 200
        assert status.json()["enabled"] is False
        assert status.json()["reachable"] is False
        assert client.get("/api/v1/rag/search?q=test", headers=headers).status_code == 409


def test_job_result_endpoints_require_ready_job(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        headers = {"Authorization": f"Bearer {TOKEN}"}
        assert client.get("/api/v1/jobs/missing", headers=headers).status_code == 404
        assert client.get("/api/v1/jobs/missing/result", headers=headers).status_code == 404


def test_models_catalog(tmp_path: Path) -> None:
    with make_client(tmp_path) as client:
        response = client.get("/api/v1/models", headers={"Authorization": f"Bearer {TOKEN}"})
        assert response.status_code == 200
        ids = {item["id"] for item in response.json()["items"]}
        assert "gigaam-v3-e2e-ctc" in ids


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
