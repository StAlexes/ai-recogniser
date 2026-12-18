"""Локальный словарь терминов — подсказка для LLM-саммаризации.

Заменяет прежнюю интеграцию RAG (внешний сервис ragkb): теперь это
встроенное хранилище терминов, сокращений и названий, которое передаётся
модели саммари как справочные данные.
"""

from airec.glossary.select import render_glossary_block, select_entries
from airec.glossary.store import (
    GlossaryDuplicateError,
    GlossaryError,
    GlossarySourceError,
    GlossaryValidationError,
    GlossaryStore,
)

__all__ = [
    "GlossaryDuplicateError",
    "GlossaryError",
    "GlossarySourceError",
    "GlossaryStore",
    "GlossaryValidationError",
    "render_glossary_block",
    "select_entries",
]
