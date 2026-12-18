"""System endpoints: health, version, diarization profiles."""

from __future__ import annotations

import os
import platform
import sys
import time

from fastapi import APIRouter, HTTPException, Request

from airec import __version__
from airec.asr.diarization_profiles import load_diarization_profiles
from airec.core.paths import AppPaths

router = APIRouter(prefix="/api/v1", tags=["system"])


@router.get("/health")
def health(request: Request) -> dict[str, object]:
    paths: AppPaths = request.app.state.paths
    started = float(request.app.state.started_at)
    return {
        "status": "ok",
        "version": __version__,
        "pid": request.app.state.pid,
        "port": request.app.state.port,
        "uptime_s": round(time.time() - started, 1),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "portable": paths.portable,
        "data_dir": str(paths.data),
        "ui_built": paths.ui.exists(),
    }


@router.post("/reveal-data")
def reveal_data_folder(request: Request) -> dict[str, object]:
    """Open the data folder in Explorer (local desktop app only)."""
    paths: AppPaths = request.app.state.paths
    try:
        if os.name == "nt":
            os.startfile(str(paths.data))  # type: ignore[attr-defined]
        else:
            raise OSError("Папку можно открыть только в Windows")
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Не удалось открыть папку: {exc}"
        ) from exc
    return {"path": str(paths.data)}


@router.get("/diarization-profiles")
def diarization_profiles(request: Request) -> dict[str, object]:
    """Активные группы гиперпараметров диаризации (свежее чтение YAML-файла).

    Возвращает список групп для обоих движков + калибровки VAD/GigaAM: UI
    строит по нему выпадающие списки в настройках и на странице задачи.  Файл
    перечитывается при каждом обращении, поэтому правки видны сразу.
    """
    profiles = load_diarization_profiles(request.app.state.paths.data)
    return {
        "pyannote": [group.model_dump() for group in profiles.pyannote],
        "wespeaker": [group.model_dump() for group in profiles.wespeaker],
        "vad": profiles.vad.model_dump(),
        "gigaam": profiles.gigaam.model_dump(),
    }
