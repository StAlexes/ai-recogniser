"""Распознавание в реальном времени: live-сессии с микрофона.

Одна активная сессия на ядро: старт, пауза/продолжение, остановка. Остановка
финализирует сессию (VAD закрывает последний отрезок, хвост распознаётся) и
создаёт обычную задачу в очереди — с готовым транскриптом, сжатой MP3-записью
и диаризацией/саммаризацией по обычным правилам автоконвейера. Состояние
сессии включает индикатор входа (``level``) и программное усиление
(``gain``, POST /gain).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from airec.asr.live import LiveError, LiveSessionManager

router = APIRouter(prefix="/api/v1/live", tags=["live"])


def _manager(request: Request) -> LiveSessionManager:
    manager: LiveSessionManager | None = getattr(request.app.state, "live", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Режим реального времени недоступен.")
    return manager


def _conflict(exc: LiveError) -> HTTPException:
    return HTTPException(status_code=409, detail=str(exc))


@router.get("/current")
def current(request: Request) -> dict[str, Any]:
    """Текущее состояние live-режима (idle или активная сессия)."""
    return _manager(request).state()


@router.post("/start")
def start(request: Request) -> dict[str, Any]:
    try:
        return _manager(request).start()
    except LiveError as exc:
        raise _conflict(exc) from exc


@router.post("/pause")
def pause(request: Request) -> dict[str, Any]:
    try:
        return _manager(request).pause()
    except LiveError as exc:
        raise _conflict(exc) from exc


@router.post("/resume")
def resume(request: Request) -> dict[str, Any]:
    try:
        return _manager(request).resume()
    except LiveError as exc:
        raise _conflict(exc) from exc


@router.post("/gain")
def gain(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    """Программное усиление микрофона (0..2), действует и на уровень."""
    try:
        return _manager(request).set_gain(payload.get("gain"))
    except LiveError as exc:
        raise _conflict(exc) from exc


@router.post("/stop")
def stop(request: Request) -> dict[str, Any]:
    """Остановить сессию и создать задачу в очереди с её результатом."""
    manager = _manager(request)
    try:
        state, recording, segments = manager.stop()
    except LiveError as exc:
        raise _conflict(exc) from exc
    job = None
    if recording is not None or segments:
        settings = request.app.state.settings
        duration = float(state.get("elapsed_s") or 0.0)
        compute = float(state.get("compute_seconds") or 0.0)
        suffix = recording.suffix.lower() if recording is not None else ".wav"
        job = request.app.state.jobs.create_live_job(
            recording=recording,
            filename=f"Запись с микрофона {datetime.now():%Y-%m-%d %H-%M-%S}{suffix}",
            model_id=str(state.get("model") or settings.asr_model),
            duration_s=duration,
            elapsed_s=compute,
            segments=[segment.as_dict() for segment in segments],
            text=str(state.get("text") or ""),
        )
        manager.set_last_job(job.id)
        # Состояние собрано до set_last_job — без этого ответ уносил бы
        # предыдущий (обычно пустой) last_job_id, и карточка задачи на
        # закладке не появлялась.
        state["last_job_id"] = job.id
    return {"job_id": job.id if job else None, **state, "status": "idle"}


@router.post("/discard")
def discard(request: Request) -> dict[str, Any]:
    """Остановить сессию без создания задачи."""
    try:
        return _manager(request).discard()
    except LiveError as exc:
        raise _conflict(exc) from exc
