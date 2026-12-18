"""SQLite-хранилище словаря терминов.

Живёт в той же базе, что и задачи (одно соединение, WAL): словарь —
пользовательские данные, которые должны переживать перезапуск так же, как
задачи.  Таблицы создаются идемпотентно, миграция отдельных колонок не нужна.

Структура:
- ``glossary_entries`` — термины: каноническое написание (term), варианты
  распознавания («как может звучать», например «кад» для CAD) и пояснение.
- ``glossary_sets`` — комплекты под узкие темы (именованные наборы терминов).
- ``glossary_set_entries`` — связь многие-ко-многим: термин может входить в
  несколько комплектов, удаление комплекта не удаляет термины.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from typing import Any

log = logging.getLogger(__name__)

MAX_TERM_CHARS = 200
MAX_VARIANTS = 20
MAX_VARIANT_CHARS = 200
MAX_NOTE_CHARS = 1000
MAX_SET_NAME_CHARS = 100
MAX_IMPORT_ROWS = 2000

# Разделители вариантов в одной ячейке Excel: запятая, точка с запятой,
# перенос строки или вертикальная черта.
_IMPORT_VARIANT_SPLIT = re.compile(r"[;,\n|]+")
_IMPORT_HEADERS = {"термин", "термины", "term"}

CREATE_GLOSSARY_TABLES = """
CREATE TABLE IF NOT EXISTS glossary_entries (
    id TEXT PRIMARY KEY,
    term TEXT NOT NULL,
    variants TEXT NOT NULL DEFAULT '[]',
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS glossary_sets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS glossary_set_entries (
    set_id TEXT NOT NULL REFERENCES glossary_sets(id) ON DELETE CASCADE,
    entry_id TEXT NOT NULL REFERENCES glossary_entries(id) ON DELETE CASCADE,
    PRIMARY KEY (set_id, entry_id)
);
"""


class GlossaryError(ValueError):
    """Базовая ошибка словаря (валидация, дубли, отсутствующие ссылки)."""


class GlossaryValidationError(GlossaryError):
    """Некорректные данные записи или комплекта."""


class GlossaryDuplicateError(GlossaryError):
    """Термин с таким написанием уже есть в словаре."""


class GlossarySourceError(GlossaryError):
    """Выбранный источник терминов (комплект) не существует."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _clean_text(value: Any, *, field: str, max_chars: int) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise GlossaryValidationError(f"Поле «{field}» должно быть строкой.")
    cleaned = " ".join(value.split())
    if len(cleaned) > max_chars:
        raise GlossaryValidationError(
            f"Поле «{field}» длиннее {max_chars} символов."
        )
    return cleaned


def _clean_variants(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise GlossaryValidationError(
            "Варианты распознавания должны быть списком строк."
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for variant in value:
        text = _clean_text(variant, field="вариант", max_chars=MAX_VARIANT_CHARS)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    if len(cleaned) > MAX_VARIANTS:
        raise GlossaryValidationError(
            f"Вариантов распознавания не больше {MAX_VARIANTS}."
        )
    return cleaned


class GlossaryStore:
    """CRUD над общим SQLite-соединением (блокировка — как у Database)."""

    def __init__(self, connection: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn = connection
        self._lock = lock
        with self._lock:
            self._conn.executescript(CREATE_GLOSSARY_TABLES)

    # ------------------------------------------------------------------ #
    # Записи
    # ------------------------------------------------------------------ #
    @staticmethod
    def _entry_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        try:
            data["variants"] = json.loads(data.get("variants") or "[]")
        except (TypeError, ValueError):
            data["variants"] = []
        return data

    def _entry_by_id(self, entry_id: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT * FROM glossary_entries WHERE id = ?", (entry_id,)
        ).fetchone()
        if row is None:
            raise KeyError("Термин не найден.")
        return row

    def list_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM glossary_entries ORDER BY term COLLATE NOCASE"
            ).fetchall()
            return [self._entry_row_to_dict(row) for row in rows]

    def create_entry(self, term: str, variants: Any, note: str) -> dict[str, Any]:
        term = _clean_text(term, field="термин", max_chars=MAX_TERM_CHARS)
        if not term:
            raise GlossaryValidationError("Термин не может быть пустым.")
        variants = _clean_variants(variants)
        note = _clean_text(note, field="пояснение", max_chars=MAX_NOTE_CHARS)
        now = _utc_now()
        with self._lock:
            duplicate = self._conn.execute(
                "SELECT id FROM glossary_entries WHERE term = ? COLLATE NOCASE",
                (term,),
            ).fetchone()
            if duplicate is not None:
                raise GlossaryDuplicateError(
                    f"Термин «{term}» уже есть в словаре."
                )
            entry_id = uuid.uuid4().hex
            self._conn.execute(
                "INSERT INTO glossary_entries (id, term, variants, note, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (entry_id, term, json.dumps(variants, ensure_ascii=False), note, now, now),
            )
            return self._entry_row_to_dict(self._entry_by_id(entry_id))

    def update_entry(
        self, entry_id: str, term: str, variants: Any, note: str
    ) -> dict[str, Any]:
        term = _clean_text(term, field="термин", max_chars=MAX_TERM_CHARS)
        if not term:
            raise GlossaryValidationError("Термин не может быть пустым.")
        variants = _clean_variants(variants)
        note = _clean_text(note, field="пояснение", max_chars=MAX_NOTE_CHARS)
        with self._lock:
            self._entry_by_id(entry_id)
            duplicate = self._conn.execute(
                "SELECT id FROM glossary_entries WHERE term = ? COLLATE NOCASE AND id != ?",
                (term, entry_id),
            ).fetchone()
            if duplicate is not None:
                raise GlossaryDuplicateError(f"Термин «{term}» уже есть в словаре.")
            self._conn.execute(
                "UPDATE glossary_entries SET term = ?, variants = ?, note = ?, updated_at = ? "
                "WHERE id = ?",
                (
                    term,
                    json.dumps(variants, ensure_ascii=False),
                    note,
                    _utc_now(),
                    entry_id,
                ),
            )
            return self._entry_row_to_dict(self._entry_by_id(entry_id))

    def delete_entry(self, entry_id: str) -> None:
        with self._lock:
            self._entry_by_id(entry_id)
            # Связи с комплектами удаляются каскадом (foreign_keys=ON).
            self._conn.execute("DELETE FROM glossary_entries WHERE id = ?", (entry_id,))

    def import_rows(self, rows: list[list[str]]) -> dict[str, Any]:
        """Импорт терминов из таблицы Excel: термин | варианты | пояснение.

        Варианты в одной ячейке разделяются запятыми, точками с запятой,
        переносами строк или «|».  Существующие термины (без учёта регистра)
        обновляются — повторный импорт исправленного файла не плодит дубли,
        но перезаписывает правки, сделанные в приложении.  Ошибки отдельных
        строк не прерывают импорт: они возвращаются в отчёте с номерами
        строк Excel.
        """
        report: dict[str, Any] = {"added": 0, "updated": 0, "skipped": 0, "errors": []}
        if rows and rows[0] and rows[0][0].strip().casefold() in _IMPORT_HEADERS:
            rows = rows[1:]
            start_row = 2
        else:
            start_row = 1
        if len(rows) > MAX_IMPORT_ROWS:
            raise GlossaryValidationError(
                f"В файле больше {MAX_IMPORT_ROWS} строк — разбейте импорт на части."
            )
        with self._lock:
            for offset, row in enumerate(rows):
                excel_row = start_row + offset
                term = row[0].strip() if row else ""
                if not term:
                    if any(cell.strip() for cell in row[1:2]):
                        report["errors"].append(
                            {"row": excel_row, "error": "Нет термина в первой колонке."}
                        )
                    else:
                        report["skipped"] += 1
                    continue
                variants_raw = row[1] if len(row) > 1 else ""
                note = row[2] if len(row) > 2 else ""
                variants = [
                    variant.strip()
                    for variant in _IMPORT_VARIANT_SPLIT.split(variants_raw)
                    if variant.strip()
                ]
                existing = self._conn.execute(
                    "SELECT id FROM glossary_entries WHERE term = ? COLLATE NOCASE",
                    (term,),
                ).fetchone()
                try:
                    if existing is None:
                        self.create_entry(term, variants, note)
                        report["added"] += 1
                    else:
                        self.update_entry(existing["id"], term, variants, note)
                        report["updated"] += 1
                except GlossaryError as exc:
                    report["errors"].append({"row": excel_row, "error": str(exc)})
        return report

    # ------------------------------------------------------------------ #
    # Комплекты
    # ------------------------------------------------------------------ #
    def list_sets(self) -> list[dict[str, Any]]:
        with self._lock:
            sets = self._conn.execute(
                "SELECT * FROM glossary_sets ORDER BY name COLLATE NOCASE"
            ).fetchall()
            links = self._conn.execute(
                "SELECT set_id, entry_id FROM glossary_set_entries"
            ).fetchall()
        by_set: dict[str, list[str]] = {}
        for link in links:
            by_set.setdefault(link["set_id"], []).append(link["entry_id"])
        result = []
        for row in sets:
            data = dict(row)
            data["entry_ids"] = by_set.get(data["id"], [])
            result.append(data)
        return result

    def _set_by_id(self, set_id: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT * FROM glossary_sets WHERE id = ?", (set_id,)
        ).fetchone()
        if row is None:
            raise KeyError("Комплект не найден.")
        return row

    def _clean_entry_ids(self, entry_ids: Any) -> list[str]:
        if entry_ids is None:
            return []
        if not isinstance(entry_ids, list) or not all(isinstance(v, str) for v in entry_ids):
            raise GlossaryValidationError("Состав комплекта — список id терминов.")
        unique: list[str] = []
        seen: set[str] = set()
        for entry_id in entry_ids:
            if entry_id in seen:
                continue
            seen.add(entry_id)
            unique.append(entry_id)
        return unique

    def _require_entries(self, entry_ids: list[str]) -> None:
        """Все id состава должны существовать — проверяем до изменений."""
        for entry_id in entry_ids:
            exists = self._conn.execute(
                "SELECT 1 FROM glossary_entries WHERE id = ?", (entry_id,)
            ).fetchone()
            if exists is None:
                raise GlossaryValidationError(
                    "В составе комплекта есть несуществующий термин."
                )

    def _replace_membership(self, set_id: str, entry_ids: list[str]) -> None:
        """Атомарная замена состава комплекта; caller держит блокировку."""
        self._require_entries(entry_ids)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                "DELETE FROM glossary_set_entries WHERE set_id = ?", (set_id,)
            )
            for entry_id in entry_ids:
                exists = self._conn.execute(
                    "SELECT 1 FROM glossary_entries WHERE id = ?", (entry_id,)
                ).fetchone()
                if exists is None:
                    raise GlossaryValidationError(
                        "В составе комплекта есть несуществующий термин."
                    )
                self._conn.execute(
                    "INSERT OR IGNORE INTO glossary_set_entries (set_id, entry_id) "
                    "VALUES (?, ?)",
                    (set_id, entry_id),
                )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def create_set(self, name: str, entry_ids: Any = None) -> dict[str, Any]:
        name = _clean_text(name, field="название", max_chars=MAX_SET_NAME_CHARS)
        if not name:
            raise GlossaryValidationError("Название комплекта не может быть пустым.")
        cleaned_ids = self._clean_entry_ids(entry_ids)
        set_id = uuid.uuid4().hex
        now = _utc_now()
        with self._lock:
            duplicate = self._conn.execute(
                "SELECT id FROM glossary_sets WHERE name = ? COLLATE NOCASE", (name,)
            ).fetchone()
            if duplicate is not None:
                raise GlossaryDuplicateError(f"Комплект «{name}» уже есть.")
            self._conn.execute(
                "INSERT INTO glossary_sets (id, name, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (set_id, name, now, now),
            )
            self._replace_membership(set_id, cleaned_ids)
            return dict(self._set_by_id(set_id)) | {"entry_ids": cleaned_ids}

    def update_set(self, set_id: str, name: str, entry_ids: Any = None) -> dict[str, Any]:
        name = _clean_text(name, field="название", max_chars=MAX_SET_NAME_CHARS)
        if not name:
            raise GlossaryValidationError("Название комплекта не может быть пустым.")
        cleaned_ids = self._clean_entry_ids(entry_ids)
        with self._lock:
            self._set_by_id(set_id)
            duplicate = self._conn.execute(
                "SELECT id FROM glossary_sets WHERE name = ? COLLATE NOCASE AND id != ?",
                (name, set_id),
            ).fetchone()
            if duplicate is not None:
                raise GlossaryDuplicateError(f"Комплект «{name}» уже есть.")
            self._conn.execute(
                "UPDATE glossary_sets SET name = ?, updated_at = ? WHERE id = ?",
                (name, _utc_now(), set_id),
            )
            self._replace_membership(set_id, cleaned_ids)
            return dict(self._set_by_id(set_id)) | {"entry_ids": cleaned_ids}

    def delete_set(self, set_id: str) -> None:
        with self._lock:
            self._set_by_id(set_id)
            # Сами термины остаются; связи уходят каскадом.
            self._conn.execute("DELETE FROM glossary_sets WHERE id = ?", (set_id,))

    # ------------------------------------------------------------------ #
    # Снимок для саммари
    # ------------------------------------------------------------------ #
    def entries_for_set(self, set_id: str) -> list[dict[str, Any]]:
        """Термины комплекта; отсутствующий комплект — ошибка, не пустота.

        ``GlossarySourceError`` — выбранный источник саммари удалён (это
        конфигурация, а не CRUD-запрос), ``KeyError`` остаётся для CRUD.
        """
        with self._lock:
            if self._conn.execute(
                "SELECT 1 FROM glossary_sets WHERE id = ?", (set_id,)
            ).fetchone() is None:
                raise GlossarySourceError(
                    "Выбранный комплект словаря удалён — выберите другой "
                    "в настройках саммари или на задании."
                )
            rows = self._conn.execute(
                "SELECT e.* FROM glossary_entries e "
                "JOIN glossary_set_entries l ON l.entry_id = e.id "
                "WHERE l.set_id = ? ORDER BY e.term COLLATE NOCASE",
                (set_id,),
            ).fetchall()
            return [self._entry_row_to_dict(row) for row in rows]

    def snapshot(self, source: str) -> list[dict[str, Any]]:
        """Термины для выбранного источника ("all", "none", "set:<id>", "")."""
        source = (source or "").strip()
        if source == "all":
            return self.list_entries()
        if source.startswith("set:"):
            return self.entries_for_set(source[4:].strip())
        return []

    def label_for(self, source: str) -> str:
        """Человекочитаемое название источника (для отчёта в UI)."""
        source = (source or "").strip()
        if source == "all":
            return "Весь словарь"
        if source.startswith("set:"):
            set_id = source[4:].strip()
            with self._lock:
                row = self._conn.execute(
                    "SELECT name FROM glossary_sets WHERE id = ?", (set_id,)
                ).fetchone()
            if row is None:
                raise GlossarySourceError(
                    "Выбранный комплект словаря удалён — выберите другой "
                    "в настройках саммари или на задании."
                )
            return f"Комплект «{row['name']}»"
        return "Без словаря"
