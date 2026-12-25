"""Минимальный читатель .xlsx — первый лист, значения ячеек как строки.

Формат xlsx — это zip с XML, поэтому для простых таблиц «термин | варианты |
пояснение» хватает stdlib (zipfile + ElementTree): не тянем openpyxl в
поставку и не трогаем PyInstaller spec.  Поддержано то, что Excel и
LibreOffice реально пишут в таких таблицах: общие строки (sharedStrings),
inline-строки, числа и пропущенные пустые ячейки (колонки восстанавливаются
по ссылкам вида ``C5``).
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

_NUMBER_CLEAN = re.compile(r"^(-?\d+)\.0+$")
_COLUMN_RE = re.compile(r"^[A-Za-z]+")


def _q(tag: str) -> str:
    return f"{{{MAIN_NS}}}{tag}"


def _column_index(cell: ET.Element) -> int:
    """0-based номер колонки из ссылки ячейки («C5» → 2); без ссылки — конец."""
    match = _COLUMN_RE.match(cell.get("r") or "")
    if match is None:
        return -1
    index = 0
    for char in match.group(0).upper():
        index = index * 26 + (ord(char) - 64)
    return index - 1


def _cell_text(cell: ET.Element, shared: list[str]) -> str:
    """Значение ячейки: общие/inline строки, формульные и числовые значения."""
    if cell.get("t") == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(_q("t")))
    value = cell.find(_q("v"))
    raw = (value.text or "").strip() if value is not None else ""
    if raw == "":
        return ""
    if cell.get("t") == "s":
        try:
            return shared[int(raw)]
        except (ValueError, IndexError):
            return ""
    # Число «45.0» из float-форматирования оставляем как «45».
    return _NUMBER_CLEAN.sub(r"\1", raw)


def _first_sheet_path(zf: zipfile.ZipFile) -> str:
    """Путь к XML первого листа через отношения книги (порядок как в UI)."""
    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    sheet = workbook.find(f"{_q('sheets')}/{_q('sheet')}")
    if sheet is None:
        raise ValueError("в книге нет листов")
    rid = sheet.get(f"{{{REL_NS}}}id")
    if not rid:
        raise ValueError("у листа нет ссылки на содержимое")
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    for rel in rels.findall(f"{{{PKG_REL_NS}}}Relationship"):
        if rel.get("Id") == rid:
            target = (rel.get("Target") or "").lstrip("/")
            if target.startswith("xl/"):
                return target
            return f"xl/{target}"
    raise ValueError("лист не найден в отношениях книги")


def read_xlsx_rows(data: bytes) -> list[list[str]]:
    """Строки первого листа как списки текстов; пустые ячейки — «»."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            shared: list[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                shared = [
                    "".join(t.text or "" for t in si.iter(_q("t")))
                    for si in root.findall(_q("si"))
                ]
            sheet = ET.fromstring(zf.read(_first_sheet_path(zf)))
            rows: list[list[str]] = []
            for row in sheet.iter(_q("row")):
                cells: list[str] = []
                for cell in row.findall(_q("c")):
                    index = _column_index(cell)
                    if index < 0:
                        index = len(cells)
                    while len(cells) < index:
                        cells.append("")
                    text = _cell_text(cell, shared)
                    if len(cells) == index:
                        cells.append(text)
                    else:
                        cells[index] = text
                rows.append(cells)
            return rows
    except (zipfile.BadZipFile, KeyError, ET.ParseError, ValueError) as exc:
        raise ValueError(f"не удалось прочитать xlsx: {exc}") from exc
