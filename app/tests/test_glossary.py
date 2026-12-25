"""Словарь терминов: хранилище, отбор, передача в саммари и импорт из Excel."""

from __future__ import annotations

import io
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from airec.asr.manager import JobManager
from airec.asr.service import TranscriptionResult
from airec.asr.vad import SpeechSegment
from airec.core.config import Settings
from airec.core.db import Database
from airec.core.paths import AppPaths
from airec.glossary.select import (
    entry_matches_text,
    render_glossary_block,
    select_entries,
)
from airec.glossary.store import (
    GlossaryDuplicateError,
    GlossarySourceError,
    GlossaryStore,
    GlossaryValidationError,
)
from airec.glossary.xlsx import read_xlsx_rows
from airec.llm.providers import LLMProvider
from airec.llm.summary import Summarizer


# --------------------------------------------------------------------------- #
# Хранилище
# --------------------------------------------------------------------------- #
def make_store(tmp_path: Path) -> GlossaryStore:
    return Database(tmp_path / "glossary-test.sqlite").glossary


def test_entry_crud_and_duplicates(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    entry = store.create_entry("CAD", ["кад", "кэд"], "САПР")
    assert entry["term"] == "CAD"
    assert entry["variants"] == ["кад", "кэд"]

    # Дубликат без учёта регистра.
    with pytest.raises(GlossaryDuplicateError):
        store.create_entry("cad", [], "")

    updated = store.update_entry(entry["id"], "CAD", ["кад"], "")
    assert updated["variants"] == ["кад"]

    store.delete_entry(entry["id"])
    with pytest.raises(KeyError):
        store.update_entry(entry["id"], "CAD", [], "")


def test_entry_validation(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    with pytest.raises(GlossaryValidationError):
        store.create_entry("   ", [], "")
    with pytest.raises(GlossaryValidationError):
        store.create_entry("x" * 201, [], "")
    with pytest.raises(GlossaryValidationError):
        store.create_entry("CAD", [f"вариант-{i}" for i in range(21)], "")


def test_sets_membership_and_cascade(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    cad = store.create_entry("CAD", ["кад"], "")
    sap = store.create_entry("SAP", [], "")

    created = store.create_set("Проектирование", [cad["id"], sap["id"]])
    assert set(created["entry_ids"]) == {cad["id"], sap["id"]}

    # Состав заменяется атомарно; повторные id схлопываются.
    updated = store.update_set(created["id"], "Проектирование", [cad["id"], cad["id"]])
    assert updated["entry_ids"] == [cad["id"]]

    # Несуществующий термин в составе — ошибка, состав не меняется.
    with pytest.raises(GlossaryValidationError):
        store.update_set(created["id"], "Проектирование", ["missing"])

    # Удаление комплекта не удаляет термины.
    store.delete_set(created["id"])
    assert len(store.list_entries()) == 2

    # Удаление термина убирает его из всех комплектов.
    store2 = make_store(tmp_path / "second")
    e1 = store2.create_entry("A", [], "")
    e2 = store2.create_entry("B", [], "")
    s = store2.create_set("S", [e1["id"], e2["id"]])
    store2.delete_entry(e1["id"])
    assert store2.list_sets()[0]["entry_ids"] == [e2["id"]]
    assert s["name"] == "S"


def test_snapshot_and_labels(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    entry = store.create_entry("CAD", ["кад"], "")
    created_set = store.create_set("Узкая тема", [entry["id"]])

    assert [e["id"] for e in store.snapshot("all")] == [entry["id"]]
    assert store.snapshot("none") == []
    assert [e["id"] for e in store.snapshot(f"set:{created_set['id']}")] == [entry["id"]]
    assert store.snapshot("") == []

    assert store.label_for("all") == "Весь словарь"
    assert store.label_for("none") == "Без словаря"
    assert store.label_for(f"set:{created_set['id']}") == "Комплект «Узкая тема»"

    store.delete_set(created_set["id"])
    with pytest.raises(GlossarySourceError):
        store.label_for(f"set:{created_set['id']}")


# --------------------------------------------------------------------------- #
# Отбор терминов
# --------------------------------------------------------------------------- #
def test_entry_matches_word_prefix_and_case() -> None:
    entry = {"term": "CAD", "variants": ["кад"], "note": ""}
    assert entry_matches_text(entry, "Обсудили кад и сроки.")
    assert entry_matches_text(entry, "Обсудили КАДом автоматизацию.")
    assert entry_matches_text(entry, "Обсудили CAD-систему.")
    # Префиксное совпадение: «кадры» тоже ловится — лишний термин в
    # подсказке безвреден, пропущенное совпадение дороже.
    assert entry_matches_text(entry, "Обсудили кадры и сроки.")
    # Левая граница: внутри другого слова совпадения нет.
    assert not entry_matches_text(entry, "Обсудили суперкад.")
    assert not entry_matches_text(entry, "Просто встреча.")


def test_render_block_includes_variants_and_note() -> None:
    block = render_glossary_block(
        [{"term": "CAD", "variants": ["кад"], "note": "САПР"}]
    )
    assert "CAD" in block
    assert "«кад»" in block
    assert "САПР" in block
    assert "Справочник терминов" in block
    assert render_glossary_block([]) == ""


def test_select_respects_budget_and_order() -> None:
    entries = [
        {"term": "AAA", "variants": [], "note": ""},
        {"term": "BBB", "variants": [], "note": ""},
        {"term": "CCC", "variants": [], "note": ""},
    ]
    text = "Тут упоминается BBB и CCC."
    # Щедрый бюджет: все совпавшие, в порядке словаря.
    selected = select_entries(entries, text, budget_tokens=10_000)
    assert [e["term"] for e in selected] == ["BBB", "CCC"]
    # Крошечный бюджет: влезает только первый совпавший.
    selected = select_entries(entries, text, budget_tokens=60)
    assert [e["term"] for e in selected] == ["BBB"]
    # Ни одного совпадения — пустой отбор.
    assert select_entries(entries, "Совсем другой текст.", budget_tokens=10_000) == []


# --------------------------------------------------------------------------- #
# Summarizer: передача справочника
# --------------------------------------------------------------------------- #
class _GlossaryCaptureProvider(LLMProvider):
    """Запоминает glossary каждого вызова и отдаёт заглушку саммари."""

    def __init__(self) -> None:
        self.glossaries: list[str] = []

    def summarize(
        self,
        text: str,
        *,
        language: str = "ru",
        instructions: str = "",
        freeform: bool | None = None,
        glossary: str = "",
    ) -> dict[str, Any]:
        self.glossaries.append(glossary)
        return {"tl_dr": "итог", "custom": True}

    def ask(self, question: str, *, context: str, language: str = "ru") -> str:
        return "ответ"

    def health(self) -> dict[str, Any]:
        return {"available": True}


def test_full_glossary_passed_when_fits() -> None:
    provider = _GlossaryCaptureProvider()
    summarizer = Summarizer(
        provider,
        glossary=[{"term": "CAD", "variants": ["кад"], "note": "САПР"}],
    )
    result = summarizer.summarize("Обсудили кад и сроки.", ctx_size=8192)
    # Блок один — один вызов, справочник передан целиком.
    assert len(provider.glossaries) == 1
    assert "CAD" in provider.glossaries[0]
    assert "«кад»" in provider.glossaries[0]
    assert result["_glossary"] == {
        "total": 1,
        "passed": 1,
        "partial": False,
        "mode": "full",
    }


def test_glossary_selection_when_over_budget() -> None:
    entries = [
        {"term": f"TERM{index:03d}", "variants": [], "note": "x" * 40}
        for index in range(40)
    ]
    provider = _GlossaryCaptureProvider()
    summarizer = Summarizer(provider, glossary=entries)
    result = summarizer.summarize("Обсудили TERM007 и сроки.", ctx_size=512)
    info = result["_glossary"]
    assert info["total"] == 40
    # Словарь не влез в бюджет (512/8 = 64 токена): передан только совпавший.
    assert info["partial"] is True
    assert info["mode"] == "select"
    assert "TERM007" in provider.glossaries[0]
    assert "TERM039" not in provider.glossaries[0]


def test_no_glossary_no_report_key() -> None:
    provider = _GlossaryCaptureProvider()
    summarizer = Summarizer(provider)
    result = summarizer.summarize("Короткий текст.", ctx_size=8192)
    assert "_glossary" not in result
    assert provider.glossaries == [""]


# --------------------------------------------------------------------------- #
# Менеджер: снимок словаря на старте саммари
# --------------------------------------------------------------------------- #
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


def instant_transcriber(source: Path, **kwargs: object) -> TranscriptionResult:
    progress = kwargs["progress"]
    assert callable(progress)
    progress(0.5, "Распознавание")
    return TranscriptionResult(
        text="Обсудили кад и сроки проекта.",
        model_id=str(kwargs["model_id"]),
        duration_s=1.0,
        elapsed_s=0.1,
        rtf=10.0,
        segments=(SpeechSegment(0.0, 1.0, "Обсудили кад и сроки проекта."),),
    )


def wait_summary_done(
    manager: JobManager, job_id: str, timeout: float = 5.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        assert job is not None
        status = job.stages["summary"]["status"]
        if status in {"done", "error"}:
            return job.stages["summary"]
        time.sleep(0.02)
    raise AssertionError("summary stage did not finish")


def test_summary_snapshot_takes_glossary_override(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    captured: dict[str, Any] = {}

    def runner(job_id: str, progress: Callable[[float, str], None]) -> dict[str, Any]:
        captured["snapshot"] = manager.take_summary_glossary(job_id)
        progress(0.5, "Саммаризация")
        return {"tl_dr": "Готово."}

    manager = JobManager(
        paths,
        lambda: Settings(),
        transcriber=instant_transcriber,
        summary_runner=runner,
    )
    try:
        cad = manager.glossary.create_entry("CAD", ["кад"], "")
        created_set = manager.glossary.create_set("Проектирование", [cad["id"]])

        upload = tmp_path / "meeting.wav"
        upload.write_bytes(b"RIFF....WAVEfmt ")
        job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            current = manager.get(job.id)
            if current is not None and current.status == "done":
                break
            time.sleep(0.02)

        # Переопределение на задании: только комплект.
        manager.start_stage(job.id, "summary", summary_glossary=f"set:{created_set['id']}")
        stage = wait_summary_done(manager, job.id)
        assert stage["status"] == "done", stage
        snapshot = captured["snapshot"]
        assert snapshot["source"] == f"set:{created_set['id']}"
        assert snapshot["label"] == "Комплект «Проектирование»"
        assert [e["id"] for e in snapshot["entries"]] == [cad["id"]]
        # Метка этапа показывает источник уже на старте.
        assert stage["glossary"]["label"] == "Комплект «Проектирование»"
        # Переопределение сохранилось на задании.
        assert manager.get(job.id).summary_glossary == f"set:{created_set['id']}"
    finally:
        manager.shutdown()


def test_summary_unknown_set_fails_with_clear_message(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)

    def runner(job_id: str, progress: Callable[[float, str], None]) -> dict[str, Any]:
        progress(0.5, "Саммаризация")
        return {"tl_dr": "Готово."}

    manager = JobManager(
        paths,
        lambda: Settings(),
        transcriber=instant_transcriber,
        summary_runner=runner,
    )
    try:
        created_set = manager.glossary.create_set("Одноразовый", [])

        upload = tmp_path / "meeting.wav"
        upload.write_bytes(b"RIFF....WAVEfmt ")
        job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            current = manager.get(job.id)
            if current is not None and current.status == "done":
                break
            time.sleep(0.02)

        manager.glossary.delete_set(created_set["id"])
        manager.start_stage(job.id, "summary", summary_glossary=f"set:{created_set['id']}")
        stage = wait_summary_done(manager, job.id)
        assert stage["status"] == "error", stage
        assert "удалён" in stage["phase"]
    finally:
        manager.shutdown()


def test_summary_glossary_override_validation(tmp_path: Path) -> None:
    paths = paths_for(tmp_path)
    manager = JobManager(paths, lambda: Settings(), transcriber=instant_transcriber)
    try:
        upload = tmp_path / "meeting.wav"
        upload.write_bytes(b"RIFF....WAVEfmt ")
        job = manager.submit(upload, "meeting.wav", "gigaam-v3-e2e-ctc")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            current = manager.get(job.id)
            if current is not None and current.status == "done":
                break
            time.sleep(0.02)

        with pytest.raises(ValueError):
            manager.set_summary_glossary(job.id, "banana")
        updated = manager.set_summary_glossary(job.id, "none")
        assert updated.summary_glossary == "none"
        updated = manager.set_summary_glossary(job.id, "")
        assert updated.summary_glossary == ""
    finally:
        manager.shutdown()


# --------------------------------------------------------------------------- #
# Импорт из Excel
# --------------------------------------------------------------------------- #
MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def make_xlsx(rows: list[list[Any]]) -> bytes:
    """Минимальная xlsx-книга: sharedStrings + один лист.

    None — пропущенная ячейка (проверяет восстановление колонок по ссылкам),
    int — числовая ячейка, str — текстовая.
    """
    strings: list[str] = []

    def sid(value: str) -> int:
        if value not in strings:
            strings.append(value)
        return strings.index(value)

    sheet_rows: list[str] = []
    for r, row in enumerate(rows, start=1):
        cells: list[str] = []
        for c, value in enumerate(row):
            ref = f"{chr(65 + c)}{r}"
            if value is None:
                continue
            if isinstance(value, int):
                cells.append(f'<c r="{ref}"><v>{value}</v></c>')
            else:
                cells.append(f'<c r="{ref}" t="s"><v>{sid(value)}</v></c>')
        sheet_rows.append(f'<row r="{r}">{"".join(cells)}</row>')

    parts = {
        "[Content_Types].xml": (
            '<?xml version="1.0"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
            "</Types>"
        ),
        "xl/workbook.xml": (
            '<?xml version="1.0"?>'
            f'<workbook xmlns="{MAIN_NS}" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Лист1" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/></Relationships>'
        ),
        "xl/worksheets/sheet1.xml": (
            '<?xml version="1.0"?>'
            f'<worksheet xmlns="{MAIN_NS}">'
            f'<sheetData>{"".join(sheet_rows)}</sheetData></worksheet>'
        ),
        "xl/sharedStrings.xml": (
            '<?xml version="1.0"?>'
            f'<sst xmlns="{MAIN_NS}" count="{len(strings)}" uniqueCount="{len(strings)}">'
            + "".join(f"<si><t>{s}</t></si>" for s in strings)
            + "</sst>"
        ),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in parts.items():
            zf.writestr(name, content)
    return buffer.getvalue()


def test_import_rows_from_xlsx(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    rows = read_xlsx_rows(
        make_xlsx(
            [
                ["Термин", "Варианты", "Пояснение"],
                ["CAD", "кад, кэд", "САПР"],
                # Пустая первая колонка с текстом рядом — ошибка строки.
                [None, "лишний текст", ""],
                # Полностью пустая строка — пропуск.
                [None, None, None],
                ["SAP", "", ""],
                # Числовая ячейка-пояснение и варианты через перенос строки.
                ["ERP-123", "erp\nеrp", 45],
            ]
        )
    )
    report = store.import_rows(rows)

    assert report["added"] == 3
    assert report["updated"] == 0
    assert report["skipped"] == 1
    assert report["errors"] == [{"row": 3, "error": "Нет термина в первой колонке."}]

    by_term = {entry["term"]: entry for entry in store.list_entries()}
    assert by_term["CAD"]["variants"] == ["кад", "кэд"]
    assert by_term["CAD"]["note"] == "САПР"
    assert by_term["SAP"]["variants"] == []
    assert by_term["ERP-123"]["variants"] == ["erp", "еrp"]
    assert by_term["ERP-123"]["note"] == "45"


def test_import_rows_updates_existing_terms(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    first = read_xlsx_rows(make_xlsx([["CAD", "кад", "черновик"]]))
    assert store.import_rows(first)["added"] == 1

    second = read_xlsx_rows(make_xlsx([["Термин"], ["CAD", "кад; кэд", "САПР"]]))
    report = store.import_rows(second)

    assert report == {"added": 0, "updated": 1, "skipped": 0, "errors": []}
    entry = next(item for item in store.list_entries() if item["term"] == "CAD")
    assert entry["variants"] == ["кад", "кэд"]
    assert entry["note"] == "САПР"


def test_import_rows_validation_errors_do_not_stop_import(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    rows = read_xlsx_rows(
        make_xlsx(
            [
                ["OK", "вариант", ""],
                ["x" * 201, "", ""],  # слишком длинный термин
                ["Годен", "", ""],
            ]
        )
    )
    report = store.import_rows(rows)

    assert report["added"] == 2
    assert len(report["errors"]) == 1
    assert report["errors"][0]["row"] == 2
    assert "длиннее" in report["errors"][0]["error"]


def test_import_rows_too_many(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    rows = [[f"T{i}"] for i in range(2001)]
    with pytest.raises(GlossaryValidationError):
        store.import_rows(rows)
