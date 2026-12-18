"""Словарь терминов: CRUD записей и комплектов.

Словарь — локальная замена прежней интеграции RAG: термины и сокращения,
которые подсказываются модели саммари.  Хранилище — общая SQLite-база
(см. :mod:`airec.glossary.store`); этот модуль только валидирует запросы
и мапит ошибки хранилища в HTTP-ответы.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from airec.glossary.store import (
    GlossaryDuplicateError,
    GlossaryError,
    GlossaryStore,
    GlossaryValidationError,
)
from airec.glossary.xlsx import read_xlsx_rows

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/glossary", tags=["glossary"])


class GlossaryEntryRequest(BaseModel):
    """Термин: каноническое написание + варианты распознавания."""

    term: str = Field(min_length=1, max_length=200)
    variants: list[str] = Field(default_factory=list, max_length=20)
    note: str = Field(default="", max_length=1000)


class GlossarySetRequest(BaseModel):
    """Комплект: название и состав (список id терминов)."""

    name: str = Field(min_length=1, max_length=100)
    entry_ids: list[str] = Field(default_factory=list)


def _store(request: Request) -> GlossaryStore:
    return request.app.state.jobs.glossary


def _http_error(exc: GlossaryError) -> HTTPException:
    if isinstance(exc, GlossaryDuplicateError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, GlossaryValidationError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/entries")
def list_entries(request: Request) -> dict[str, Any]:
    return {"items": _store(request).list_entries()}


@router.post("/entries")
def create_entry(request: Request, payload: GlossaryEntryRequest) -> dict[str, Any]:
    try:
        return _store(request).create_entry(
            payload.term, payload.variants, payload.note
        )
    except GlossaryDuplicateError as exc:
        raise _http_error(exc) from exc
    except GlossaryValidationError as exc:
        raise _http_error(exc) from exc


@router.put("/entries/{entry_id}")
def update_entry(
    request: Request, entry_id: str, payload: GlossaryEntryRequest
) -> dict[str, Any]:
    try:
        return _store(request).update_entry(
            entry_id, payload.term, payload.variants, payload.note
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    except GlossaryDuplicateError as exc:
        raise _http_error(exc) from exc
    except GlossaryValidationError as exc:
        raise _http_error(exc) from exc


@router.delete("/entries/{entry_id}")
def delete_entry(request: Request, entry_id: str) -> dict[str, Any]:
    try:
        _store(request).delete_entry(entry_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    return {"id": entry_id, "deleted": True}


@router.post("/import")
async def import_entries(
    request: Request, file: Annotated[UploadFile, File()]
) -> dict[str, Any]:
    """Импорт терминов из Excel (.xlsx): термин | варианты | пояснение.

    Первый лист, первая колонка — написание, вторая — варианты распознавания
    (через запятую/точку с запятой), третья — пояснение.  Строка-заголовок
    («Термин»/«Term») распознаётся и пропускается.
    """
    filename = (file.filename or "").lower()
    if not filename.endswith((".xlsx", ".xlsm")):
        raise HTTPException(
            status_code=400,
            detail="Нужен файл Excel (.xlsx). Старый формат .xls пересохраните: "
            "Файл → Сохранить как → Книга Excel (.xlsx).",
        )
    data = await file.read()
    try:
        rows = read_xlsx_rows(data)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Не удалось прочитать файл: {exc}. Проверьте, что это книга Excel (.xlsx).",
        ) from exc
    try:
        return _store(request).import_rows(rows)
    except GlossaryValidationError as exc:
        raise _http_error(exc) from exc


@router.get("/sets")
def list_sets(request: Request) -> dict[str, Any]:
    return {"items": _store(request).list_sets()}


@router.post("/sets")
def create_set(request: Request, payload: GlossarySetRequest) -> dict[str, Any]:
    try:
        return _store(request).create_set(payload.name, payload.entry_ids)
    except GlossaryDuplicateError as exc:
        raise _http_error(exc) from exc
    except GlossaryValidationError as exc:
        raise _http_error(exc) from exc


@router.put("/sets/{set_id}")
def update_set(
    request: Request, set_id: str, payload: GlossarySetRequest
) -> dict[str, Any]:
    try:
        return _store(request).update_set(set_id, payload.name, payload.entry_ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    except GlossaryDuplicateError as exc:
        raise _http_error(exc) from exc
    except GlossaryValidationError as exc:
        raise _http_error(exc) from exc


@router.delete("/sets/{set_id}")
def delete_set(request: Request, set_id: str) -> dict[str, Any]:
    try:
        _store(request).delete_set(set_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    return {"id": set_id, "deleted": True}
