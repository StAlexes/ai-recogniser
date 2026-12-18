"""Map-reduce summarisation and Q&A over transcripts.

The transcript (possibly long) is split into blocks of ~N tokens; each block is
summarised independently (map), then the block summaries are merged into one
final structured summary (reduce).  This keeps context within the model's
context window even for hour-long recordings.

Размер блоков считается в токенах (консервативная эвристика
:func:`airec.llm.providers.estimate_tokens`), а не в символах: у GGUF-моделей
русский транскрипт с таймкодами стоит ~0.8 токена на символ, и прежняя оценка
«2 символа на токен» систематически переполняла контекст.  Если блок всё же не
влез (HTTP 400 exceed_context_size), он делится пополам и повторяется, поэтому
саммари гарантированно досчитывается при любом «Размере контекста».

The user-defined summary prompt (``Settings.summary_prompt``) replaces the
built-in task and unlocks free-form output: the model may use sections, lists
and tables as the user's instructions demand.  The built-in prompt keeps the
structured JSON schema (``custom`` flag marks free-form results).

Optional glossary: ``Summarizer`` takes a snapshot of glossary entries; each
call gets a "Справочник терминов" block before the text.  If the whole glossary
fits the glossary budget (a fraction of the context window), it is passed in
full; otherwise entries are filtered deterministically by word-prefix matches
against the block text, and the result reports how many of the total entries
were actually passed (``result["_glossary"]``).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from airec.glossary.select import render_glossary_block, select_entries
from airec.llm.providers import (
    SUMMARY_SCHEMA,
    LLMContextOverflow,
    LLMError,
    LLMOutputTruncated,
    LLMProvider,
    estimate_tokens,
)

log = logging.getLogger(__name__)

# Kept for backwards compatibility: the canonical schema now lives in
# providers.py next to the prompt builder that uses it.
__all__ = ["MAX_BLOCK_TOKENS", "SUMMARY_SCHEMA", "Summarizer", "estimate_tokens"]

# Абсолютный потолок одного map-блока в токенах.  Реальный бюджет блока
# считается от контекста модели (для внешнего сервера — автоопределение по
# метаданным, сейчас 131k): при большом контексте потолок делает вызовы
# крупными, но обозримыми (32k токенов — несколько минут генерации на GPU);
# обрезка/переполнение ловится shrink-retry, поэтому завышение безопасно.
MAX_BLOCK_TOKENS = 32768
# Ниже этого блока не мельчаем даже при крошечном ctx: лучше один чуть
# переполненный вызов (его подхватит shrink-retry), чем сотни огрызков.
MIN_BLOCK_TOKENS = 768
# Резерв на ответ модели: map-фрагмент с кастомной инструкцией — целый
# протокол с разделами и таблицей задач (при 512 контекст кончался после
# «Участников» и фрагменты уходили в reduce обрезанными), финальный reduce —
# полный структурированный JSON.  Резерв — эвристика для бюджета блока:
# недобор ловит shrink-retry по finish_reason=length.
MAP_OUTPUT_RESERVE_TOKENS = 1280
FINAL_OUTPUT_RESERVE_TOKENS = 1100
MIN_BLOCK_CHARS = 1200  # сколько сырого текста берём в запасной путь map-шага

# Бюджет блока справочника терминов в промпте: доля контекста с потолком.
# При ctx 8192 это 1024 токена (~сотня терминов), при большом внешнем
# контексте потолок не даёт справочнику съесть место встречи.
GLOSSARY_MAX_TOKENS = 2000
GLOSSARY_MIN_TOKENS = 256


def _glossary_budget(ctx_size: int) -> int:
    return min(GLOSSARY_MAX_TOKENS, max(GLOSSARY_MIN_TOKENS, ctx_size // 8))

# Резка по границам предложений с сохранением знаков (? и ! не превращаются
# в точки — прежний replace портил вопросительные предложения в тексте).
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


def _map_scaffold_tokens(instructions: str) -> int:
    """Число токенов фиксированной части map-промпта (всё, кроме блока).

    Кастомная инструкция вшивается в каждый фрагмент, поэтому вычитается из
    бюджета каждого блока.
    """
    if instructions.strip():
        sample = _custom_block_prompt(instructions, "", 0, 1)
    else:
        sample = _block_summary_prompt("", 0, 1)
    return estimate_tokens(sample)


def _split_into_blocks(text: str, max_tokens: int) -> list[str]:
    """Split *text* into blocks of at most *max_tokens* (estimated) each.

    Резка по границам предложений; одно предложение длиннее бюджета
    становится отдельным блоком (его поймает shrink-retry map-шага).
    """
    if not text:
        return []
    if estimate_tokens(text) <= max_tokens:
        return [text]

    blocks: list[str] = []
    current = ""
    for sentence in _SENTENCE_RE.split(text.strip()):
        candidate = f"{current} {sentence}".strip() if current else sentence
        if current and estimate_tokens(candidate) > max_tokens:
            blocks.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        blocks.append(current)
    return blocks


def _split_text_for_retry(text: str) -> list[str]:
    """Половины блока для повторной обработки при переполнении контекста."""
    sentences = _SENTENCE_RE.split(text.strip())
    if len(sentences) < 2:
        # Одна фраза длиннее бюджета: режем по ближайшему к середине пробелу.
        cut = text.rfind(" ", 0, len(text) // 2)
        if cut <= 0:
            cut = len(text) // 2
        return [part.strip() for part in (text[:cut], text[cut:]) if part.strip()]
    half = max(1, len(sentences) // 2)
    return [" ".join(sentences[:half]).strip(), " ".join(sentences[half:]).strip()]


def _block_summary_prompt(block: str, index: int, total: int) -> str:
    return (
        f"Фрагмент {index + 1} из {total} транскрибированной встречи.\n"
        "Составь краткое содержание фрагмента: ключевые факты, решения, задачи, "
        "вопросы и риски. Пиши на русском языке, не выдумывай фактов.\n\n"
        f"Текст фрагмента:\n---\n{block}\n---\n\nВерни краткое резюме фрагмента (абзац)."
    )


def _custom_block_prompt(
    instructions: str, block: str, index: int, total: int
) -> str:
    """Map-prompt for a custom summary prompt: единый стиль всех фрагментов."""
    return (
        f"Фрагмент {index + 1} из {total} транскрибированной встречи.\n\n"
        f"Инструкция пользователя:\n---\n{instructions}\n---\n\n"
        f"Текст фрагмента:\n---\n{block}\n---\n\n"
        "Обработай фрагмент по инструкции. Ответ — только результат, без "
        "преамбулы."
    )


def _reduce_prompt(
    block_summaries: list[str], *, instructions: str = ""
) -> str:
    joined = "\n\n".join(f"[{i+1}] {s}" for i, s in enumerate(block_summaries))
    if instructions.strip():
        return (
            "Ниже результаты обработки фрагментов одной встречи "
            "(порядковый номер фрагмента указан в квадратных скобках).\n\n"
            f"Инструкция пользователя:\n---\n{instructions.strip()}\n---\n\n"
            f"Результаты фрагментов:\n---\n{joined}\n---\n\n"
            "Объедини их в единый итоговый ответ по инструкции пользователя. "
            "Таймкоды фрагментов при необходимости замени на их примерное "
            "время от начала встречи. Ответ — только итоговый результат."
        )
    return (
        "Ниже несколько кратких резюме фрагментов одной и той же встречи. "
        "Сложи их в одно структурированное саммари всей встречи. "
        "Пиши на русском языке. Не выдумывай фактов.\n"
        "Каждое решение и каждую задачу привяжи к примерному таймкоду "
        "(порядковый номер фрагмента, где оно упомянуто).\n\n"
        f"Резюме фрагментов:\n---\n{joined}\n---\n\n"
        f"Верни строго JSON со схемой:\n{SUMMARY_SCHEMA}"
    )


class Summarizer:
    """Map-reduce summarisation over a transcript using an LLM provider."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        instructions: str = "",
        glossary: list[dict[str, Any]] | None = None,
    ) -> None:
        self.provider = provider
        # Кастомный промпт читается из настроек при каждом запуске саммари
        # (api/llm.py создаёт Summarizer заново), поэтому правки применяются
        # без перезапуска приложения.
        self.instructions = (instructions or "").strip()
        # Термины — снимок словаря на момент старта саммари (готовит менеджер
        # заданий): правки словаря во время работы на запуск не влияют.
        self.glossary: list[dict[str, Any]] = list(glossary or [])
        self._glossary_state: dict[str, Any] = {}

    def _init_glossary_state(self, ctx_size: int) -> None:
        """Бюджет и режим передачи справочника для одного запуска саммари."""
        budget = _glossary_budget(ctx_size)
        full = render_glossary_block(self.glossary)
        full_tokens = estimate_tokens(full)
        self._glossary_state = {
            "total": len(self.glossary),
            "budget": budget,
            "full": full,
            "full_tokens": full_tokens,
            # Полный словарь — пока он помещается в бюджет; иначе отбор.
            "mode": "full" if full_tokens <= budget else "select",
            "min_passed": len(self.glossary),
            "max_passed": len(self.glossary),
        }

    def _glossary_scaffold_tokens(self) -> int:
        """Худший объём справочника в одном вызове (для бюджета блоков)."""
        state = self._glossary_state
        if not state.get("total"):
            return 0
        return min(state["budget"], state["full_tokens"])

    def _glossary_for(self, text: str) -> str:
        """Блок справочника для конкретного вызова (весь или отобранный)."""
        state = self._glossary_state
        if not state.get("total"):
            return ""
        if state["mode"] == "full":
            block = state["full"]
            passed = state["total"]
        else:
            entries = select_entries(
                self.glossary, text, budget_tokens=state["budget"]
            )
            block = render_glossary_block(entries)
            passed = len(entries)
        state["min_passed"] = min(state["min_passed"], passed)
        state["max_passed"] = max(state["max_passed"], passed)
        return block

    def _glossary_info(self) -> dict[str, Any] | None:
        """Отчёт о переданных терминах (для метки этапа саммари в UI)."""
        state = self._glossary_state
        if not state.get("total"):
            return None
        return {
            "total": state["total"],
            "passed": state["min_passed"],
            "partial": state["min_passed"] < state["total"],
            "mode": state["mode"],
        }

    def summarize(
        self,
        text: str,
        *,
        language: str = "ru",
        progress: Callable[[float, str], None] | None = None,
        ctx_size: int = 4096,
    ) -> dict[str, Any]:
        """Return structured summary dict for *text*.

        *ctx_size* — контекст модели (настройка ``llm_ctx_size``): размер
        блока, резерв на ответ и иерархия reduce подстраиваются под него.
        """
        notify = progress or (lambda _value, _phase: None)
        custom = bool(self.instructions)
        self._init_glossary_state(ctx_size)
        # Бюджет блока: контекст минус резерв на ответ модели минус «каркас»
        # map-промпта (инструкция пользователя вшивается в каждый фрагмент)
        # минус худший объём справочника терминов в вызове.
        block_tokens = min(
            MAX_BLOCK_TOKENS,
            max(
                MIN_BLOCK_TOKENS,
                ctx_size
                - MAP_OUTPUT_RESERVE_TOKENS
                - _map_scaffold_tokens(self.instructions)
                - self._glossary_scaffold_tokens(),
            ),
        )
        blocks = _split_into_blocks(text, max_tokens=block_tokens)
        log.info(
            "summarising %d chars in %d block(s) (block budget %d tokens, ctx %d)",
            len(text), len(blocks), block_tokens, ctx_size,
        )
        notify(0.05, "Подготовка текста")

        if len(blocks) == 1:
            notify(0.25, "Генерация саммари")
            try:
                result = self.provider.summarize(
                    text,
                    language=language,
                    instructions=self.instructions,
                    glossary=self._glossary_for(text),
                )
                info = self._glossary_info()
                if info is not None:
                    result["_glossary"] = info
                notify(1.0, "Готово")
                return result
            except LLMContextOverflow:
                # Целый текст не влез в контекст: вкатываемся в map-конвейер
                # с половинным бюджетом вместо того, чтобы ронять стадию.
                blocks = _split_into_blocks(text, max_tokens=block_tokens // 2)
                if len(blocks) <= 1:
                    raise
                log.info(
                    "single-block summary overflowed; retrying as %d blocks",
                    len(blocks),
                )
                notify(0.1, "Текст не влез в контекст — обрабатываю по частям")

        # Map: обработка фрагментов.  С кастомным промптом каждый фрагмент
        # обрабатывается по инструкции пользователя с её же оформлением;
        # встроенный путь сохраняет прежний фиксированный промпт.
        block_summaries: list[str] = []
        failed = 0
        total = len(blocks)
        for index, block in enumerate(blocks):
            notify(0.1 + 0.7 * (index / max(total, 1)), f"Фрагмент {index + 1} из {total}")
            try:
                block_text = self._map_step(
                    block, index, total, custom=custom, language=language
                )
            except LLMError as exc:
                # Сбой одного фрагмента не роняет стадию (запасной путь —
                # сырой текст), но если не прошёл ни один — честная ошибка:
                # «саммари» из сырого транскрипта пользователю не нужно.
                failed += 1
                if failed == total:
                    raise LLMError(
                        f"Не удалось обработать ни один фрагмент транскрипта: {exc}"
                    ) from exc
                log.warning("map block %d failed (%s); using raw text", index, exc)
                block_text = block[:MIN_BLOCK_CHARS]
            block_summaries.append(block_text)

        # Reduce: объединение в итоговый ответ.
        notify(0.85, "Объединение фрагментов")
        result = self._reduce(
            block_summaries,
            language=language,
            custom=custom,
            ctx_size=ctx_size,
        )
        info = self._glossary_info()
        if info is not None:
            result["_glossary"] = info
        notify(1.0, "Готово")
        return result

    def _map_step(
        self, block: str, index: int, total: int, *, custom: bool, language: str
    ) -> str:
        """Резюме одного фрагмента; при переполнении контекста или обрезке
        ответа лимитом генерации — пополам.

        Рекурсия ограничена числом предложений в блоке: переполнившая часть
        делится на две и обрабатывается отдельно, результаты склеиваются.
        """
        map_text = (
            _custom_block_prompt(self.instructions, block, index, total)
            if custom
            else _block_summary_prompt(block, index, total)
        )
        try:
            summary = self.provider.summarize(
                map_text,
                language=language,
                # Инструкция уже вшита в map-промпт; свободный режим
                # включается явно, чтобы провайдер не навязывал JSON-схему
                # (она сломала бы оформление из промпта пользователя).
                instructions="",
                freeform=True if custom else None,
                # Отбор по тексту самого фрагмента: у каждого блока свой
                # набор терминов (пересчитывается и при повторах).
                glossary=self._glossary_for(block),
            )
        except (LLMContextOverflow, LLMOutputTruncated):
            parts = _split_text_for_retry(block)
            if len(parts) < 2:
                raise
            log.info(
                "map block %d overflowed or was truncated; retrying as %d parts",
                index,
                len(parts),
            )
            texts = [
                self._map_step(part, index, total, custom=custom, language=language)
                for part in parts
            ]
            return " ".join(t for t in texts if t)
        return summary.get("tl_dr", "") if isinstance(summary, dict) else str(summary)

    def _reduce(
        self,
        block_summaries: list[str],
        *,
        language: str,
        custom: bool,
        ctx_size: int,
    ) -> dict[str, Any]:
        """Merge block summaries into the final result.

        При переполнении контекста слияние идёт иерархически: группы
        промежуточных резюме сливаются в черновики, затем черновики — в
        итог.  Сбой самого последнего вызова не роняет стадию: после
        минут работы лучше выдать черновик, чем ошибку.
        """
        # Токен-бюджет промпта reduce: контекст минус резерв на итоговый
        # JSON.  Каркас (инструкции и формат) считается на примере одного
        # пустого резюме; содержимое групп не должно выталкивать промпт
        # за бюджет.
        limit = ctx_size - FINAL_OUTPUT_RESERVE_TOKENS
        scaffold_tokens = estimate_tokens(
            _reduce_prompt([""], instructions=self.instructions)
        ) + self._glossary_scaffold_tokens()
        content_tokens = max(300, limit - scaffold_tokens)

        summaries = list(block_summaries)
        for _round in range(6):  # защитный предел иерархии слияний
            sizes = [estimate_tokens(s) for s in summaries]
            joined_tokens = sum(sizes) + 5 * len(summaries) + scaffold_tokens
            if len(summaries) <= 1 or joined_tokens <= limit:
                break
            max_tokens_of = max(sizes)
            if content_tokens < 2 * max_tokens_of + 10:
                # Даже пара сводок не влезает: ужимаем их для промежуточного
                # слияния — слитый ответ модели короче входа.
                summaries = [
                    s[: max(200, content_tokens // 2)] for s in summaries
                ]
                continue
            k = max(2, min(len(summaries), content_tokens // (max_tokens_of + 5)))
            groups = [summaries[i : i + k] for i in range(0, len(summaries), k)]
            log.info(
                "reduce: %d summaries -> %d intermediate merges (k=%d)",
                len(summaries),
                len(groups),
                k,
            )
            merged = [
                self._merge_group(
                    group, language=language, custom=custom
                ).get("tl_dr", "")
                for group in groups
            ]
            # Гарантия прогресса: результат раунда обязан быть короче входа,
            # иначе иерархия не сойдётся (сбой merge вернул сырой текст).
            if sum(len(m) for m in merged) >= sum(len(s) for s in summaries):
                limit_chars = max(200, content_tokens // len(groups))
                merged = [m[:limit_chars] for m in merged]
            summaries = merged

        # Обрезанный финальный ответ (finish_reason=length) — контекст
        # кончился на середине протокола/JSON: ужимаем фрагменты и повторяем,
        # прежде чем отдавать черновик из сырых кусков.
        final_exc: LLMError | None = None
        for _attempt in range(3):
            try:
                return self.provider.summarize(
                    _reduce_prompt(summaries, instructions=self.instructions),
                    language=language,
                    # Промпт уже содержит инструкцию и формат ответа;
                    # freeform=True удерживает свободный режим и для
                    # встроенного reduce-текста.
                    instructions="",
                    freeform=True if custom else None,
                    # Термины отбираются по сводкам фрагментов: в итоговый
                    # вызов уходят те, что реально упоминаются.
                    glossary=self._glossary_for("\n\n".join(summaries)),
                )
            except LLMOutputTruncated as exc:
                final_exc = exc
                log.warning(
                    "final reduce hit the generation limit (attempt %d); "
                    "shrinking fragments",
                    _attempt + 1,
                )
                keep = max(200, max((len(s) for s in summaries), default=0) // 2)
                summaries = [s[:keep] for s in summaries]
            except LLMError as exc:
                final_exc = exc
                break
        # Финальный сбой после всех map-работ: отдаём лучший черновик.
        assert final_exc is not None  # цикл либо вернул результат, либо заполнил
        if len(block_summaries) <= 1:
            raise final_exc
        log.warning("final reduce failed (%s); salvaging drafts", final_exc)
        joined = "\n\n".join(
            f"[{i + 1}] {s}" for i, s in enumerate(block_summaries)
        )
        return {
            "tl_dr": (
                "Саммари собрано из фрагментов (итоговое объединение не "
                f"удалось: {final_exc}):\n\n{joined}"
            ),
            "custom": custom,
        }

    def _merge_group(
        self,
        group: list[str],
        *,
        language: str,
        custom: bool,
    ) -> dict[str, Any]:
        try:
            return self.provider.summarize(
                _reduce_prompt(group, instructions=self.instructions),
                language=language,
                instructions="",
                freeform=True if custom else None,
                glossary=self._glossary_for("\n\n".join(group)),
            )
        except LLMError as exc:
            log.warning("intermediate merge failed (%s); keeping raw", exc)
            return {"tl_dr": "\n\n".join(group)}

    def ask(self, question: str, *, context: str, language: str = "ru") -> str:
        """Answer *question* using *context* (the full transcript)."""
        return self.provider.ask(question, context=context, language=language)
