from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from airec.api import llm as llm_api
from airec.core.config import Settings
from airec.llm import providers as providers_mod
from airec.llm.providers import (
    DEFAULT_SUMMARY_TASK,
    SUMMARY_JSON_SCHEMA,
    ExternalProvider,
    LlamaCppProvider,
    LLMContextOverflow,
    LLMError,
    LLMOutputTruncated,
    _normalize_summary,
    _parse_json_strict,
    _server_cmd,
    _summary_messages,
    _summary_response_format,
    estimate_tokens,
)
from airec.llm.summary import MAX_BLOCK_TOKENS, Summarizer, _split_into_blocks


def test_summary_runner_uses_custom_llama_server_without_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = SimpleNamespace(
        text="Текст встречи.",
        text_speakers="",
        summary_glossary="",
    )
    app = SimpleNamespace(
        state=SimpleNamespace(
            jobs=SimpleNamespace(
                get=lambda _job_id: job,
                # Снимок уже приготовлен менеджером — запасной путь не нужен.
                take_summary_glossary=lambda _job_id: {
                    "source": "none",
                    "label": "Без словаря",
                    "entries": [],
                },
            ),
            settings=Settings(
                llm_provider="llamacpp-local",
                llm_server_path=r"C:\tools\llama-server.exe",
            ),
            paths=SimpleNamespace(models=tmp_path / "models"),
        )
    )
    custom = tmp_path / "llama-server.exe"
    custom.write_bytes(b"exe")
    seen: list[str | None] = []

    def fake_find(
        _paths: object, custom: str | None = None, *, device: str = "cpu"
    ) -> Path | None:
        seen.append(custom)
        return Path(custom) if custom else None

    monkeypatch.setattr(llm_api, "find_llama_server", fake_find)
    monkeypatch.setattr(
        llm_api,
        "ensure_runtime",
        lambda *_args, **_kwargs: pytest.fail("runtime download must be skipped"),
    )
    monkeypatch.setattr(
        llm_api,
        "_summarize_text",
        lambda _app, text, _progress, glossary_snapshot=None: {"tl_dr": text},
    )

    result = llm_api.make_summary_runner(app)("job-1", lambda _value, _phase: None)

    assert result == {"tl_dr": "Текст встречи."}
    assert seen == [r"C:\tools\llama-server.exe"]


# -------------------------------------------------------------------------- #
# Кастомный промпт саммаризации
# -------------------------------------------------------------------------- #
class _FakeProvider:
    """Запоминает messages и возвращает ответ как реальный провайдер."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def summarize(
        self,
        text: str,
        *,
        language: str = "ru",
        instructions: str = "",
        freeform: bool | None = None,
        glossary: str = "",
    ) -> dict[str, object]:
        self.calls.append(
            _summary_messages(
                text, instructions=instructions, freeform=freeform, glossary=glossary
            )
        )
        if instructions.strip() or freeform:
            # Кастомный промпт / свободный режим: текст, как реальные провайдеры.
            return {"tl_dr": f"custom:{text[:50]}", "custom": True}
        return {
            "tl_dr": text[:50],
            "topics": [],
            "decisions": [],
            "action_items": [],
            "questions_open": [],
            "risks": [],
            "quotes": [],
        }

    def ask(self, question: str, *, context: str, language: str = "ru") -> str:
        return "ответ"

    def health(self) -> dict[str, object]:
        return {"available": True}


class TestSummaryPromptMessages:
    def test_default_instructions_when_empty(self) -> None:
        messages = _summary_messages("Текст", instructions="")
        system = messages[0]["content"]
        user = messages[1]["content"]
        assert system == (
            "Ты — ассистент по саммари встреч. Пиши на русском языке. "
            "Не выдумывай фактов, которых нет в тексте. "
            "Ответ строго в формате JSON без markdown-блоков."
        )
        assert DEFAULT_SUMMARY_TASK in user
        assert '"tl_dr"' in user
        assert "Верни JSON строго со схемой" in user

    def test_custom_instructions_replace_task_drop_schema(self) -> None:
        messages = _summary_messages(
            "Текст", instructions="Делай саммари в стиле телеграм-канала."
        )
        system = messages[0]["content"]
        user = messages[1]["content"]
        # Кастомная инструкция заменяет стандартную задачу и снимает
        # JSON-ограничения: модель отвечает свободным текстом по правилам
        # пользователя (разделы, списки, таблицы).
        assert "Делай саммари в стиле телеграм-канала." in user
        assert DEFAULT_SUMMARY_TASK not in user
        assert "Верни JSON строго со схемой" not in user
        assert '"tl_dr"' not in user
        assert "строго в формате JSON" not in system
        assert "оформи ответ читаемым текстом" in system

    def test_schema_is_never_user_controlled(self) -> None:
        # Без кастомного промпта схема приписывается приложением и сохраняет
        # ключи результата.
        messages = _summary_messages("Текст", instructions="")
        user = messages[1]["content"]
        assert '"tl_dr"' in user and "quotes" in user


class TestSummarizerCustomPrompt:
    def test_instructions_passed_to_single_block(self) -> None:
        provider = _FakeProvider()
        summarizer = Summarizer(provider, instructions="Подчёркивай сроки.")
        summarizer.summarize("Короткий текст встречи.")
        assert len(provider.calls) == 1
        user = provider.calls[0][1]["content"]
        assert "Подчёркивай сроки." in user
        assert "Короткий текст встречи." in user

    def test_instructions_passed_to_map_and_reduce(self) -> None:
        provider = _FakeProvider()
        summarizer = Summarizer(provider, instructions="Подчёркивай сроки.")
        long_text = ". ".join(f"Предложение номер {i} про проект" for i in range(400))
        summarizer.summarize(long_text)
        # map-вызовы (инструкция внутри map-промпта) + reduce-вызов
        assert len(provider.calls) >= 3
        for messages in provider.calls:
            assert "Подчёркивай сроки." in messages[1]["content"]

    def test_map_and_reduce_use_freeform_mode(self) -> None:
        # Длинный транскрипт с кастомным промптом: map- и reduce-вызовы идут
        # в свободном режиме (freeform=True) — провайдер не навязывает схему.
        seen_freeform: list[bool | None] = []

        class _FreeformProvider(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                seen_freeform.append(freeform)
                return super().summarize(
                    text,
                    language=language,
                    instructions=instructions,
                    freeform=freeform,
                    glossary=glossary,
                )

        provider = _FreeformProvider()
        summarizer = Summarizer(provider, instructions="Подчёркивай сроки.")
        long_text = ". ".join(f"Предложение номер {i} про проект" for i in range(400))
        result = summarizer.summarize(long_text)
        assert len(seen_freeform) >= 3
        assert all(flag is True for flag in seen_freeform)
        assert result.get("custom") is True

    def test_blank_instructions_use_default(self) -> None:
        provider = _FakeProvider()
        summarizer = Summarizer(provider, instructions="   \n  ")
        summarizer.summarize("Короткий текст встречи.")
        user = provider.calls[0][1]["content"]
        assert DEFAULT_SUMMARY_TASK in user

    def test_settings_prompt_reaches_summarizer(self, tmp_path: Path) -> None:
        # _summarize_text прокидывает settings.summary_prompt в Summarizer.
        captured: dict[str, object] = {}

        class _CaptureProvider(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                captured["instructions"] = instructions
                return super().summarize(
                    text,
                    language=language,
                    instructions=instructions,
                    freeform=freeform,
                    glossary=glossary,
                )

        app = SimpleNamespace(
            state=SimpleNamespace(
                settings=Settings(
                    llm_provider="external",
                    llm_model="test-model",
                    summary_prompt="Кастомный промпт из настроек.",
                ),
                paths=SimpleNamespace(models=tmp_path / "models"),
            )
        )
        monkey_target = SimpleNamespace(state=app.state)
        monkeypatch = pytest.MonkeyPatch()
        try:
            monkeypatch.setattr(llm_api, "_provider", lambda _app, _s: _CaptureProvider())
            llm_api._summarize_text(monkey_target, "Текст встречи.", lambda _v, _p: None)
        finally:
            monkeypatch.undo()
        assert captured["instructions"] == "Кастомный промпт из настроек."


class TestProviderSummarizeSignatures:
    def test_llamacpp_summarize_accepts_instructions(self, monkeypatch) -> None:
        provider = LlamaCppProvider(model="whatever.gguf")
        seen: dict[str, object] = {}

        def fake_chat(
            messages, *, temperature: float = 0.2, response_format=None
        ) -> tuple[str, str | None]:
            seen["messages"] = messages
            seen["response_format"] = response_format
            return "Саммари свободным текстом по промпту.", "stop"

        monkeypatch.setattr(provider, "_chat_ex", fake_chat)
        provider._ensure_running = lambda: None  # type: ignore[method-assign]
        result = provider.summarize("Текст", instructions="Мой промпт.")
        # Кастомный промпт: свободный текст, без навязанной схемы.
        assert result["tl_dr"] == "Саммари свободным текстом по промпту."
        assert result["custom"] is True
        assert seen["response_format"] is None
        user = seen["messages"][1]["content"]
        assert "Мой промпт." in user and "Текст" in user
        assert '"tl_dr"' not in user

    def test_external_summarize_accepts_instructions(self, monkeypatch) -> None:
        provider = ExternalProvider(
            base_url="http://127.0.0.1:11434", model="gemma3:4b"
        )
        seen: dict[str, object] = {}

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            seen["messages"] = json["messages"]
            seen["response_format"] = json.get("response_format")

            class _Resp:
                status_code = 200

                def json(self) -> dict[str, object]:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": "Свободный текст саммари."
                                }
                            }
                        ]
                    }

            return _Resp()

        monkeypatch.setattr(provider._client, "post", fake_post)
        result = provider.summarize("Текст", instructions="Мой промпт.")
        assert result["tl_dr"] == "Свободный текст саммари."
        assert result["custom"] is True
        assert seen["response_format"] is None
        user = seen["messages"][1]["content"]
        assert "Мой промпт." in user and "Текст" in user


class TestParseJsonStrict:
    def test_tolerates_fences_and_preamble(self) -> None:
        raw = 'Вот результат:\n```json\n{"tl_dr": "ok"}\n```'
        assert _parse_json_strict(raw) == {"tl_dr": "ok"}

    def test_raises_on_garbage(self) -> None:
        with pytest.raises(json.JSONDecodeError):
            _parse_json_strict("модель вернула вовсе не JSON")


# -------------------------------------------------------------------------- #
# Защита от невалидного JSON модели (T-lite рвёт ключи: "time  code")
# -------------------------------------------------------------------------- #
class TestNormalizeSummary:
    def test_broken_time_code_key_is_repaired(self) -> None:
        # Реальный сбой T-lite: ключ "time  code" (двойной пробел) валиден для
        # json, но терялся в UI.  Нормализация возвращает каноническое имя.
        raw = {
            "tl_dr": "ок",
            "decisions": [{"formulation": "решение", "time  code": "05:10"}],
            "action_items": [
                {"owner": "Иван", "deadline": "пт", "formulation": "задача", "time_code": "07:00"}
            ],
            "quotes": [{"quote": "цитата", "time  code": "09:00", "speaker": "Спикер 1"}],
        }
        result = _normalize_summary(raw)
        assert result["decisions"][0]["timecode"] == "05:10"
        assert result["action_items"][0]["timecode"] == "07:00"
        assert result["quotes"][0]["timecode"] == "09:00"

    def test_aliases_map_to_canonical_keys(self) -> None:
        raw = {
            "summary": "кратко",
            "open_questions": ["вопрос"],
            "tasks": [{"formulation": "задача", "timecode": "01:00"}],
        }
        result = _normalize_summary(raw)
        assert result["tl_dr"] == "кратко"
        assert result["questions_open"] == ["вопрос"]
        assert result["action_items"][0]["formulation"] == "задача"

    def test_string_instead_of_array(self) -> None:
        result = _normalize_summary({"risks": "один риск"})
        assert result["risks"] == ["один риск"]

    def test_always_has_all_schema_keys(self) -> None:
        result = _normalize_summary({"tl_dr": "только текст"})
        for key in (
            "tl_dr", "topics", "decisions", "action_items",
            "questions_open", "risks", "quotes",
        ):
            assert key in result

    def test_unknown_keys_dropped(self) -> None:
        result = _normalize_summary({"tl_dr": "текст", "hallucination": "лишнее"})
        assert "hallucination" not in result


class TestResponseFormat:
    def test_response_format_carries_schema(self) -> None:
        rf = _summary_response_format()
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["schema"] is SUMMARY_JSON_SCHEMA
        # Все ключи схемы обязательны — грамматика не даст их пропустить.
        assert set(SUMMARY_JSON_SCHEMA["required"]) == {
            "tl_dr", "topics", "decisions", "action_items",
            "questions_open", "risks", "quotes",
        }

    def test_llamacpp_sends_response_format(self, monkeypatch) -> None:
        provider = LlamaCppProvider(model="whatever.gguf")
        captured: dict[str, object] = {}

        def fake_post(url, *, json=None, **_kwargs):
            captured["payload"] = json

            class _Resp:
                status_code = 200

                def json(self) -> dict[str, object]:
                    import json as _json

                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": _json.dumps(
                                        {
                                            "tl_dr": "ок",
                                            "topics": [],
                                            "decisions": [],
                                            "action_items": [],
                                            "questions_open": [],
                                            "risks": [],
                                            "quotes": [],
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            }
                        ]
                    }

            return _Resp()

        monkeypatch.setattr(provider._client, "post", fake_post)
        provider._ensure_running = lambda: None  # type: ignore[method-assign]
        result = provider.summarize("Текст")
        assert result["tl_dr"] == "ок"
        payload = captured["payload"]
        assert payload["response_format"]["type"] == "json_schema"
        assert payload["response_format"]["json_schema"]["schema"]["type"] == "object"

    def test_llamacpp_invalid_json_raises_llmerror_with_excerpt(
        self, monkeypatch
    ) -> None:
        provider = LlamaCppProvider(model="whatever.gguf")

        def fake_post(url, *, json=None, **_kwargs):
            class _Resp:
                status_code = 200

                def json(self) -> dict[str, object]:
                    return {
                        "choices": [{"message": {"content": "совсем не JSON ответ"}}]
                    }

            return _Resp()

        monkeypatch.setattr(provider._client, "post", fake_post)
        provider._ensure_running = lambda: None  # type: ignore[method-assign]
        with pytest.raises(LLMError, match="неожиданном формате"):
            provider.summarize("Текст")

    def test_external_retries_without_response_format_on_400(self, monkeypatch) -> None:
        provider = ExternalProvider(
            base_url="http://127.0.0.1:11434", model="old-ollama"
        )
        calls: list[dict[str, object]] = []

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            # Копия: _chat мутирует payload (pop response_format) между вызовами.
            calls.append(dict(json))
            if "response_format" in json:
                # Старый сервер не знает json_schema.
                class _Bad:
                    status_code = 400

                    text = "response_format not supported"

                    def json(self):  # pragma: no cover - not reached
                        return {}

                return _Bad()

            class _Resp:
                status_code = 200

                def json(self) -> dict[str, object]:
                    import json as _json

                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": _json.dumps(
                                        {
                                            "tl_dr": "ок",
                                            "topics": [],
                                            "decisions": [],
                                            "action_items": [],
                                            "questions_open": [],
                                            "risks": [],
                                            "quotes": [],
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            }
                        ]
                    }

            return _Resp()

        monkeypatch.setattr(provider._client, "post", fake_post)
        result = provider.summarize("Текст")
        assert result["tl_dr"] == "ок"
        assert len(calls) == 2
        assert "response_format" in calls[0]
        assert "response_format" not in calls[1]

    def test_external_retries_once_on_invalid_json(self, monkeypatch) -> None:
        provider = ExternalProvider(
            base_url="http://127.0.0.1:11434", model="gemma3:4b"
        )
        attempts: list[list[dict[str, str]]] = []

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            import json as _json

            attempts.append(json["messages"])
            if len(attempts) == 1:

                class _Broken:
                    status_code = 200

                    def json(self) -> dict[str, object]:
                        return {
                            "choices": [
                                {"message": {"content": "Список решений: да; нет."}}
                            ]
                        }

                return _Broken()

            class _Fixed:
                status_code = 200

                def json(self) -> dict[str, object]:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "content": _json.dumps(
                                        {
                                            "tl_dr": "исправлено",
                                            "topics": [],
                                            "decisions": [],
                                            "action_items": [],
                                            "questions_open": [],
                                            "risks": [],
                                            "quotes": [],
                                        },
                                        ensure_ascii=False,
                                    )
                                }
                            }
                        ]
                    }

            return _Fixed()

        monkeypatch.setattr(provider._client, "post", fake_post)
        result = provider.summarize("Текст")
        assert result["tl_dr"] == "исправлено"
        assert len(attempts) == 2
        # Повтор содержит поправку и черновик предыдущего ответа.
        assert attempts[1][-1]["role"] == "user"
        assert "не является валидным JSON" in attempts[1][-1]["content"]

    def test_external_truncated_response_raises(self, monkeypatch) -> None:
        """finish_reason=length не протекает как «валидный» ответ: провайдер
        бросает LLMOutputTruncated, и map-этап ужимает фрагмент заново."""
        provider = ExternalProvider(base_url="http://127.0.0.1:11434", model="q")

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            class _Resp:
                status_code = 200

                def json(self) -> dict[str, object]:
                    return {
                        "choices": [
                            {
                                "message": {"content": "## 1. Участники\n- Игорь"},
                                "finish_reason": "length",
                            }
                        ]
                    }

            return _Resp()

        monkeypatch.setattr(provider._client, "post", fake_post)
        with pytest.raises(LLMOutputTruncated, match="лимитом генерации"):
            provider.summarize("Текст", freeform=True)

    def test_llamacpp_truncated_response_raises(self, monkeypatch) -> None:
        """Локальный провайдер тоже различает естественный конец и обрезку."""
        provider = LlamaCppProvider(model="whatever.gguf")

        def fake_post(url, *, json=None, **_kwargs):
            class _Resp:
                status_code = 200

                def json(self) -> dict[str, object]:
                    return {
                        "choices": [
                            {
                                "message": {"content": '{"tl_dr": "об"},'},
                                "finish_reason": "length",
                            }
                        ]
                    }

            return _Resp()

        monkeypatch.setattr(provider._client, "post", fake_post)
        provider._ensure_running = lambda: None  # type: ignore[method-assign]
        with pytest.raises(LLMOutputTruncated, match="лимитом генерации"):
            provider.summarize("Текст")


class TestContextDetection:
    def _provider_with_models(
        self, monkeypatch: Any, payload: Any, model: str = "qwen4-35b-ru"
    ) -> ExternalProvider:
        provider = ExternalProvider(base_url="http://127.0.0.1:11434", model=model)

        class _Resp:
            status_code = 200

            def json(self) -> Any:
                return payload

        def fake_get(url, *, timeout=None, **_kwargs):
            return _Resp()

        monkeypatch.setattr(provider._client, "get", fake_get)
        return provider

    def test_reads_llamaswap_meta_for_unloaded_model(self, monkeypatch) -> None:
        """Выгруженная модель отдаёт контекст в meta.llamaswap.context_length.

        Раньше у выгруженных моделей метаданные были пустыми, клиент держал
        устаревший ручной ctx (4096 при реальных 131072) и резал транскрипт
        на мелкие фрагменты.
        """
        provider = self._provider_with_models(
            monkeypatch,
            {
                "object": "list",
                "data": [
                    {
                        "id": "qwen4-35b-ru",
                        "meta": {"llamaswap": {"context_length": 131072}},
                    },
                ],
            },
        )
        assert provider.detect_context_length() == 131072

    def test_reads_direct_context_fields(self, monkeypatch) -> None:
        provider = self._provider_with_models(
            monkeypatch,
            {"data": [{"id": "m", "context_length": 8192, "context_window": 4096}]},
            model="m",
        )
        # Прямое поле сильнее вторичного context_window.
        assert provider.detect_context_length() == 8192

    def test_unknown_model_or_garbage_returns_none(self, monkeypatch) -> None:
        provider = self._provider_with_models(
            monkeypatch,
            {"data": [{"id": "other", "context_length": "много"}]},
        )
        assert provider.detect_context_length() is None

    def test_effective_ctx_prefers_server_metadata(self) -> None:
        class _Detected:
            @staticmethod
            def detect_context_length() -> int | None:
                return 131072

        settings = Settings(llm_ctx_size=4096, llm_model="qwen4-35b-ru")
        assert llm_api._effective_ctx_size(_Detected(), settings) == 131072

    def test_effective_ctx_falls_back_to_settings(self) -> None:
        class _Silent:
            @staticmethod
            def detect_context_length() -> int | None:
                return None

        class _Plain:
            pass

        settings = Settings(llm_ctx_size=4096)
        assert llm_api._effective_ctx_size(_Silent(), settings) == 4096
        assert llm_api._effective_ctx_size(_Plain(), settings) == 4096


class TestMapPhaseSalvage:
    def test_map_block_failure_does_not_kill_stage(self) -> None:
        # Фрагмент с ошибкой превращается в сырой текст, reduce всё равно
        # собирает итоговое саммари.
        calls: list[str] = []

        class _FlakyProvider(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                calls.append(text)
                if len(calls) == 2:
                    raise LLMError("модель ответила в неожиданном формате: Expecting ':'")
                return super().summarize(
                    text, language=language, instructions=instructions, freeform=freeform,
                    glossary=glossary,
                )

        summarizer = Summarizer(_FlakyProvider())
        long_text = ". ".join(f"Предложение номер {i} про проект" for i in range(400))
        result = summarizer.summarize(long_text)
        assert "tl_dr" in result
        # Текст упавшего фрагмента дошёл до reduce сырым текстом (fallback).
        assert any("Предложение номер" in call for call in calls)


# -------------------------------------------------------------------------- #
# Переполнение контекста: блок делится пополам, стадия не падает
# -------------------------------------------------------------------------- #
class TestOverflowShrinkRetry:
    def test_map_block_overflow_is_split_and_retried(self) -> None:
        """Переполнившийся map-блок делится пополам, обе части обрабатываются,
        стадия завершается саммари, а не ошибкой."""
        calls: list[str] = []

        class _OverflowProvider(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                calls.append(text)
                if "Фрагмент" in text and len(text) > 3000:
                    raise LLMContextOverflow(
                        "request (4807 tokens) exceeds the available context size (4096)"
                    )
                return super().summarize(
                    text, language=language, instructions=instructions, freeform=freeform,
                    glossary=glossary,
                )

        summarizer = Summarizer(_OverflowProvider())
        long_text = ". ".join(f"Предложение номер {i} про проект" for i in range(400))
        result = summarizer.summarize(long_text, ctx_size=4096)
        assert "tl_dr" in result
        # Были и переполнившиеся вызовы, и успешные повторные — мельче.
        assert any(len(t) > 3000 for t in calls)
        assert any(0 < len(t) <= 3000 for t in calls)

    def test_map_block_truncated_is_split_and_retried(self) -> None:
        """Map-блок, оборванный лимитом генерации (finish_reason=length),
        делится пополам и обрабатывается заново — фрагменты не уходят в
        reduce обрезанными («в фрагментах остались только Участники»)."""
        calls: list[str] = []

        class _TruncatingProvider(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                calls.append(text)
                if "Фрагмент" in text and len(text) > 3000:
                    raise LLMOutputTruncated(
                        "модель оборвала ответ лимитом генерации"
                    )
                return super().summarize(
                    text, language=language, instructions=instructions, freeform=freeform,
                    glossary=glossary,
                )

        summarizer = Summarizer(_TruncatingProvider())
        long_text = ". ".join(f"Предложение номер {i} про проект" for i in range(400))
        result = summarizer.summarize(long_text, ctx_size=4096)
        assert "tl_dr" in result
        # Обрезавшиеся вызовы были, и успешные повторные — мельче — тоже.
        assert any(len(t) > 3000 for t in calls)
        assert any(0 < len(t) <= 3000 for t in calls)

    def test_final_reduce_truncation_shrinks_and_retries(self) -> None:
        """Финальный reduce, оборванный лимитом генерации, повторяется на
        ужатых фрагментах вместо отдачи черновика из сырых кусков."""
        reduce_calls: list[str] = []

        class _TruncatingReduce(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                if text.startswith("Ниже несколько"):
                    reduce_calls.append(text)
                    if len(reduce_calls) == 1:
                        raise LLMOutputTruncated("обрыв финального ответа")
                return {"tl_dr": "итог", "custom": True}

        summarizer = Summarizer(_TruncatingReduce())
        blocks = ["Фрагмент " + "т" * 1200 for _ in range(3)]
        result = summarizer._reduce(
            blocks, language="ru", custom=False, ctx_size=8192
        )
        assert result["tl_dr"] == "итог"
        assert len(reduce_calls) == 2
        # Повтор шёл на ужатых фрагментах.
        assert len(reduce_calls[1]) < len(reduce_calls[0])

    def test_single_block_overflow_falls_back_to_map(self) -> None:
        """Текст чуть больше бюджета: одиночный вызов переполнился — стадия
        автоматически переходит на map-конвейер, а не роняется."""
        calls: list[str] = []

        class _OverflowProvider(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                calls.append(text)
                if len(calls) == 1:
                    raise LLMContextOverflow("request exceeds the available context size")
                return super().summarize(
                    text, language=language, instructions=instructions, freeform=freeform,
                    glossary=glossary,
                )

        summarizer = Summarizer(_OverflowProvider())
        text = ". ".join(f"Предложение номер {i} про встречу" for i in range(200))
        result = summarizer.summarize(text, ctx_size=8192)
        assert "tl_dr" in result
        # Первый вызов был одиночным, затем пошли map-фрагменты.
        assert not calls[0].startswith("Фрагмент")
        assert any(call.startswith("Фрагмент") for call in calls)

    def test_all_map_blocks_failed_raises_honestly(self) -> None:
        """Ни один фрагмент не прошёл — стадия падает с ошибкой, а не
        возвращает «саммари» из сырого транскрипта."""
        calls: list[str] = []

        class _AllFail(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                calls.append(text)
                if "Фрагмент" in text:
                    raise LLMError("внешний LLM вернул HTTP 502")
                return super().summarize(
                    text, language=language, instructions=instructions, freeform=freeform,
                    glossary=glossary,
                )

        summarizer = Summarizer(_AllFail())
        long_text = ". ".join(f"Предложение номер {i} про проект" for i in range(400))
        with pytest.raises(LLMError, match="ни один фрагмент"):
            summarizer.summarize(long_text, ctx_size=4096)
        # Reduce при этом не вызывался: все вызовы — map-промпты.
        assert calls and all(call.startswith("Фрагмент") for call in calls)


# -------------------------------------------------------------------------- #
# Бюджет контекста: сплит, иерархический reduce, salvage
# -------------------------------------------------------------------------- #
class TestTokenEstimate:
    def test_cyrillic_and_digits_cost_more_than_latin(self) -> None:
        latin = "a" * 100
        cyrillic = "а" * 100  # сто кириллических «а»
        digits = "1" * 100
        assert estimate_tokens(cyrillic) > estimate_tokens(latin)
        assert estimate_tokens(digits) > estimate_tokens(latin)

    def test_matches_measured_transcript_density(self) -> None:
        # Замер на реальной встрече (02.11): промпт из 5548 символов занял
        # 4807 токенов при ctx 4096 — ~0.8 токена на символ.  Оценка обязана
        # быть того же порядка и консервативной (не занижать).
        text = "[12:34] Спикер 1: Обсудили бюджет проекта и сроки. " * 80
        per_char = estimate_tokens(text) / len(text)
        assert 0.6 <= per_char <= 1.2, per_char

    def test_empty_text_is_zero(self) -> None:
        assert estimate_tokens("") == 0


class TestContextBudget:
    def test_split_respects_reduced_budget(self) -> None:
        # При меньшем бюджете сплит даёт больше блоков, каждый — в бюджете.
        text = ". ".join(f"Предложение номер {i} про проект" for i in range(400))
        default = _split_into_blocks(text, max_tokens=MAX_BLOCK_TOKENS)
        tight = _split_into_blocks(text, max_tokens=700)
        assert len(tight) > len(default)
        assert all(estimate_tokens(block) <= 700 for block in tight)

    def test_split_preserves_question_and_exclamation_marks(self) -> None:
        # Прежний сплит заменял ? и ! на точки и портил текст реплик.
        text = " ".join(
            f"Утверждение номер {i} записано. Как быть с проектом {i}? "
            f"Наконец-то решили {i}!" for i in range(300)
        )
        blocks = _split_into_blocks(text, max_tokens=600)
        assert len(blocks) > 1
        joined = " ".join(blocks)
        assert "?" in joined and "!" in joined
        assert ". Как быть" in joined

    def test_custom_prompt_shrinks_block_budget(self) -> None:
        # Длинная инструкция вшивается в каждый map-промпт: блоки должны
        # стать мельче, иначе промпт не влезает в контекст (баг 0.4.6).
        class _CaptureProvider(_FakeProvider):
            def __init__(self) -> None:
                super().__init__()
                self.map_texts: list[str] = []

            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                self.calls.append(
                    _summary_messages(text, instructions=instructions, freeform=freeform)
                )
                if "Фрагмент" in text:
                    self.map_texts.append(text)
                return super().summarize(
                    text, language=language, instructions=instructions, freeform=freeform,
                    glossary=glossary,
                )

        provider = _CaptureProvider()
        long_instructions = "Инструкция. " * 90  # ~990 символов, как у пользователя
        summarizer = Summarizer(provider, instructions=long_instructions)
        text = ". ".join(f"Предложение номер {i} map-текст про проект" for i in range(400))
        summarizer.summarize(text, ctx_size=4096)
        assert provider.map_texts
        # Инвариант фикса: целый map-промпт (инструкция + блок) укладывается
        # в токен-бюджет контекста (ctx минус резерв на ответ модели).
        from airec.llm.summary import MAP_OUTPUT_RESERVE_TOKENS, _map_scaffold_tokens

        budget = 4096 - MAP_OUTPUT_RESERVE_TOKENS
        for map_text in provider.map_texts:
            assert estimate_tokens(map_text) <= budget, estimate_tokens(map_text)
        # И при этом блоки реально мельчали: вычет каркаса сработал.
        assert _map_scaffold_tokens(long_instructions) > 600

    def test_reduce_overflows_into_intermediate_merges(self) -> None:
        # 4 «протокола» фрагментов не влезают в reduce при ctx 4096:
        # слияние идёт группами, финальный вызов получает короткий список.
        class _SizedProvider(_FakeProvider):
            def __init__(self) -> None:
                super().__init__()
                self.reduce_calls: list[str] = []

            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                if text.startswith("Ниже результаты"):
                    self.reduce_calls.append(text)
                return super().summarize(
                    text, language=language, instructions=instructions, freeform=freeform,
                    glossary=glossary,
                )

        provider = _SizedProvider()
        summarizer = Summarizer(provider, instructions="Протокол. " * 100)
        long_summary = "Пункт протокола. " * 120  # ~2200 символов
        result = summarizer._reduce(
            [long_summary] * 4, language="ru", custom=True, ctx_size=4096
        )
        assert "tl_dr" in result
        # Был хотя бы один промежуточный merge, финальный промпт — в бюджете.
        assert len(provider.reduce_calls) >= 2

    def test_final_reduce_failure_salvages_drafts(self) -> None:
        # Финальный reduce упал — стадия всё равно возвращает черновики.
        class _FailingReduceProvider(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                if text.startswith("Ниже результаты"):
                    raise LLMError("HTTP 400: exceed_context_size_error")
                return super().summarize(
                    text, language=language, instructions=instructions, freeform=freeform,
                    glossary=glossary,
                )

        summarizer = Summarizer(_FailingReduceProvider(), instructions="Инструкция.")
        result = summarizer._reduce(
            ["Резюме один.", "Резюме два."], language="ru", custom=True, ctx_size=4096
        )
        assert result["custom"] is True
        assert "Резюме один." in result["tl_dr"]

    def test_single_block_failure_still_raises(self) -> None:
        # Без map-работ salvage не имеет смысла: ошибка поднимается дальше.
        class _AlwaysFails(_FakeProvider):
            def summarize(
                self,
                text: str,
                *,
                language: str = "ru",
                instructions: str = "",
                freeform: bool | None = None,
                glossary: str = "",
            ) -> dict[str, object]:
                raise LLMError("boom")

        summarizer = Summarizer(_AlwaysFails())
        with pytest.raises(LLMError):
            summarizer._reduce(["Один."], language="ru", custom=False, ctx_size=4096)


# -------------------------------------------------------------------------- #
# GPU (Vulkan): команда llama-server и откат на CPU
# -------------------------------------------------------------------------- #


class TestServerCmdGpuFlags:
    def test_cpu_device_has_no_gpu_flags(self) -> None:
        cmd = _server_cmd(
            binary="llama-server.exe",
            model="model.gguf",
            ctx_size=4096,
            threads=8,
            port=8765,
            device="cpu",
            gpu_device="Vulkan0",
            gpu_layers=99,
        )
        joined = " ".join(cmd)
        assert "--n-gpu-layers" not in joined
        assert "--device" not in joined
        assert cmd[-1] == "8765"

    def test_vulkan_device_adds_gpu_layers_and_adapter(self) -> None:
        cmd = _server_cmd(
            binary="llama-server.exe",
            model="model.gguf",
            ctx_size=4096,
            threads=8,
            port=8765,
            device="vulkan",
            gpu_device="Vulkan0",
            gpu_layers=33,
        )
        joined = " ".join(cmd)
        assert "--n-gpu-layers 33" in joined
        assert "--device Vulkan0" in joined

    def test_vulkan_without_adapter_omits_device_flag(self) -> None:
        cmd = _server_cmd(
            binary="llama-server.exe",
            model="model.gguf",
            ctx_size=4096,
            threads=8,
            port=8765,
            device="vulkan",
            gpu_device="  ",
            gpu_layers=99,
        )
        joined = " ".join(cmd)
        assert "--n-gpu-layers 99" in joined
        assert "--device" not in joined

    def test_gpu_layers_clamped_to_bounds(self) -> None:
        cmd = _server_cmd(
            binary="b",
            model="m",
            ctx_size=4096,
            threads=1,
            port=1,
            device="vulkan",
            gpu_layers=1000,
        )
        assert "--n-gpu-layers" in cmd
        assert str(cmd[cmd.index("--n-gpu-layers") + 1]) == "99"


class TestVulkanFallbackToCpu:
    def test_failed_vulkan_start_falls_back_to_cpu(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = tmp_path / "model.gguf"
        model.write_bytes(b"gguf")
        provider = LlamaCppProvider(
            model=model, device="vulkan", gpu_device="Vulkan0"
        )
        started_with: list[dict[str, object]] = []

        def fake_start() -> None:
            started_with.append({"device": provider.device, "gpu": provider.gpu_device})
            if provider.device == "vulkan":
                raise LLMError("Vulkan runtime startup failed")

        monkeypatch.setattr(provider, "_start_server", fake_start)
        monkeypatch.setattr(
            provider, "_resolve_binary", lambda: "llama-server.exe"
        )
        provider._ensure_running()

        assert [s["device"] for s in started_with] == ["vulkan", "cpu"]
        # После отката адаптер сброшен: CPU-сборка его не понимает.
        assert provider.device == "cpu"
        assert provider.gpu_device == ""

    def test_cpu_failure_is_not_swallowed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = tmp_path / "model.gguf"
        model.write_bytes(b"gguf")
        provider = LlamaCppProvider(model=model, device="cpu")
        attempts: list[str] = []

        def fake_start() -> None:
            attempts.append(provider.device)
            raise LLMError("llama-server не стал доступен")

        monkeypatch.setattr(provider, "_start_server", fake_start)
        with pytest.raises(LLMError):
            provider._ensure_running()
        assert attempts == ["cpu"]

    def test_vulkan_fallback_restores_device_after_total_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = tmp_path / "model.gguf"
        model.write_bytes(b"gguf")
        provider = LlamaCppProvider(
            model=model, device="vulkan", gpu_device="Vulkan0"
        )

        def fake_start() -> None:
            raise LLMError("no luck")

        monkeypatch.setattr(provider, "_start_server", fake_start)
        with pytest.raises(LLMError, match=r"no luck.+CPU"):
            provider._ensure_running()
        # Настройки восстановлены: следующая задача снова попробует Vulkan
        # с выбранным пользователем адаптером.
        assert provider.device == "vulkan"
        assert provider.gpu_device == "Vulkan0"


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, object] | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = ""

    def json(self) -> dict[str, object]:
        return self._payload


class TestLoopbackProxyImmunity:
    """llama-server слушает 127.0.0.1, поэтому системный прокси не должен
    вмешиваться: иначе health-проба рвёт соединение (WinError 10054) и саммари
    падает с первого раза."""

    def test_client_ignores_environment_proxy(self, tmp_path: Path) -> None:
        provider = LlamaCppProvider(model=tmp_path / "model.gguf")
        try:
            assert provider._client.trust_env is False
        finally:
            provider._client.close()

    def test_start_server_tolerates_reset_connections(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        model = tmp_path / "model.gguf"
        model.write_bytes(b"gguf")
        provider = LlamaCppProvider(model=model)
        monkeypatch.setattr(provider, "_resolve_binary", lambda: "llama-server.exe")

        class FakeProcess:
            returncode = 0

            def poll(self) -> None:
                return None

        monkeypatch.setattr(providers_mod.subprocess, "Popen", lambda *a, **k: FakeProcess())
        monkeypatch.setattr(providers_mod.time, "sleep", lambda _s: None)

        calls = {"n": 0}

        class FakeClient:
            def get(self, *a, **k):
                calls["n"] += 1
                # Первая проба — сервер уже слушает, но сбросил соединение
                # (как делал прокси); вторая — штатный ответ 200.
                if calls["n"] == 1:
                    raise httpx.ReadError("connection reset by peer")
                return _FakeResponse(200)

        monkeypatch.setattr(provider, "_client", FakeClient())

        # ReadError не должен пробрасываться наружу: ждём до 200.
        provider._start_server()
        assert calls["n"] == 2

    def test_chat_reports_transport_failure_as_llm_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = LlamaCppProvider(model=tmp_path / "model.gguf")
        monkeypatch.setattr(provider, "_ensure_running", lambda: None)

        class FakeClient:
            def post(self, *a, **k):
                raise httpx.ReadError("connection reset")

        monkeypatch.setattr(provider, "_client", FakeClient())

        with pytest.raises(LLMError, match="Связь с движком саммари потеряна"):
            provider._chat([{"role": "user", "content": "привет"}])


class TestExternalProviderExtras:
    """Варианты модели внешнего сервера (extra_body) и проверка доступа."""

    def test_extra_body_goes_to_payload_top_level(self, monkeypatch) -> None:
        provider = ExternalProvider(
            base_url="http://127.0.0.1:8000",
            model="qwen4-35b",
            extra_body={"reasoning_effort": "low"},
        )
        captured: list[dict[str, object]] = []

        import json as _json

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            captured.append(dict(json))

            class _Resp:
                status_code = 200

                def json(self) -> dict[str, object]:
                    return {
                        "choices": [
                            {"message": {"content": _json.dumps(
                                {
                                    "tl_dr": "ок",
                                    "topics": [],
                                    "decisions": [],
                                    "action_items": [],
                                    "questions_open": [],
                                    "risks": [],
                                    "quotes": [],
                                },
                                ensure_ascii=False,
                            )}}
                        ]
                    }

            return _Resp()

        monkeypatch.setattr(provider._client, "post", fake_post)
        provider.summarize("Текст")
        assert captured[0]["reasoning_effort"] == "low"
        assert captured[0]["model"] == "qwen4-35b"

    def test_base_url_tolerates_v1_suffix(self) -> None:
        provider = ExternalProvider(
            base_url="http://100.64.0.1:8000/v1/", model="m"
        )
        assert provider.base_url == "http://100.64.0.1:8000"

    def test_health_lists_models(self, monkeypatch) -> None:
        provider = ExternalProvider(
            base_url="http://127.0.0.1:8000", model="bonsai-2.5:27b-mtp"
        )

        def fake_get(url, *, timeout=None, **_kwargs):
            class _Resp:
                status_code = 200

                def json(self) -> dict[str, object]:
                    return {
                        "data": [
                            {"id": "bonsai-2.5:27b-mtp"},
                            {"id": "qwen4-35b-uncensored"},
                        ]
                    }

            return _Resp()

        monkeypatch.setattr(provider._client, "get", fake_get)
        health = provider.health()
        assert health["available"] is True
        assert health["models"] == ["bonsai-2.5:27b-mtp", "qwen4-35b-uncensored"]
        provider.close()

    def test_health_reports_http_error(self, monkeypatch) -> None:
        provider = ExternalProvider(
            base_url="http://127.0.0.1:8000", model="m"
        )

        def fake_get(url, *, timeout=None, **_kwargs):
            class _Resp:
                status_code = 401
                text = "Unauthorized"

            return _Resp()

        monkeypatch.setattr(provider._client, "get", fake_get)
        health = provider.health()
        assert health["available"] is False
        assert "401" in health["error"]


class _SummaryOkResponse:
    """Штатный 200-ответ со структурированным саммари (для тестов ретраев)."""

    status_code = 200

    def json(self) -> dict[str, object]:
        import json as _json

        return {
            "choices": [
                {
                    "message": {
                        "content": _json.dumps(
                            {
                                "tl_dr": "ок",
                                "topics": [],
                                "decisions": [],
                                "action_items": [],
                                "questions_open": [],
                                "risks": [],
                                "quotes": [],
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }


class TestExternalTransientRetry:
    """Шлюз перед сервером саммари рвёт долгие запросы (HTTP 502/503/504 —
    например, таймаут proxy_read_timeout ~80 с на ai-server), а сам сервер
    бывает недоступен в момент перезапуска.  Один повтор спасает от разовых
    сбоев; устойчивая ошибка уходит в стадию читаемым текстом."""

    def test_502_is_retried_once_then_succeeds(self, monkeypatch) -> None:
        provider = ExternalProvider(base_url="http://127.0.0.1:8000", model="m")
        monkeypatch.setattr(providers_mod.time, "sleep", lambda _s: None)
        attempts: list[int] = []

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            attempts.append(1)
            if len(attempts) == 1:

                class _Bad:
                    status_code = 502
                    text = ""

                    def json(self) -> dict[str, object]:
                        return {}

                return _Bad()
            return _SummaryOkResponse()

        monkeypatch.setattr(provider._client, "post", fake_post)
        result = provider.summarize("Текст")
        assert result["tl_dr"] == "ок"
        assert len(attempts) == 2

    def test_502_twice_fails_with_gateway_hint(self, monkeypatch) -> None:
        provider = ExternalProvider(base_url="http://127.0.0.1:8000", model="m")
        monkeypatch.setattr(providers_mod.time, "sleep", lambda _s: None)

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            class _Bad:
                status_code = 502
                text = ""

                def json(self) -> dict[str, object]:
                    return {}

            return _Bad()

        monkeypatch.setattr(provider._client, "post", fake_post)
        with pytest.raises(LLMError, match="шлюз"):
            provider.summarize("Текст")

    def test_read_timeout_is_retried_and_wrapped(self, monkeypatch) -> None:
        provider = ExternalProvider(base_url="http://127.0.0.1:8000", model="m")
        monkeypatch.setattr(providers_mod.time, "sleep", lambda _s: None)
        attempts: list[int] = []

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise httpx.ReadTimeout("timed out")
            return _SummaryOkResponse()

        monkeypatch.setattr(provider._client, "post", fake_post)
        result = provider.summarize("Текст")
        assert result["tl_dr"] == "ок"
        assert len(attempts) == 2

    def test_persistent_transport_failure_is_readable(self, monkeypatch) -> None:
        provider = ExternalProvider(base_url="http://127.0.0.1:8000", model="m")
        monkeypatch.setattr(providers_mod.time, "sleep", lambda _s: None)

        def fake_post(url, *, json=None, headers=None, **_kwargs):
            raise httpx.ConnectError("connection refused")

        monkeypatch.setattr(provider._client, "post", fake_post)
        with pytest.raises(LLMError, match="не ответил"):
            provider.summarize("Текст")


class TestExternalProxyBypass:
    """Приватные внешние серверы не должны уходить в системный прокси.

    httpx с trust_env=True на Windows подхватывает прокси из реестра (WinINET):
    включённый Hiddify уводит запросы к Tailscale-адресу в туннель, где они
    висят до таймаута.
    """

    @staticmethod
    def _captured_trust_env(
        monkeypatch: pytest.MonkeyPatch, base_url: str
    ) -> bool | None:
        captured: dict[str, bool | None] = {}
        real_client = providers_mod.httpx.Client

        def spy(*args: Any, **kwargs: Any) -> Any:
            captured["trust_env"] = kwargs.get("trust_env")
            return real_client(*args, **kwargs)

        monkeypatch.setattr(providers_mod.httpx, "Client", spy)
        provider = ExternalProvider(base_url=base_url, model="m")
        provider.close()
        return captured["trust_env"]

    def test_tailscale_cgnat_host_bypasses_system_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self._captured_trust_env(monkeypatch, "http://100.87.226.34:8817/v1") is False

    def test_lan_host_bypasses_system_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self._captured_trust_env(monkeypatch, "http://192.168.1.10:8080/v1") is False

    def test_loopback_bypasses_system_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self._captured_trust_env(monkeypatch, "http://127.0.0.1:8000") is False

    def test_public_host_keeps_system_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert self._captured_trust_env(monkeypatch, "https://api.example.com/v1") is True


class TestCheckExternalModelsEndpoint:
    """Эндпоинт «Проверить доступ» (GET /api/v1/llm/external-models)."""

    @staticmethod
    def _stub_models_server() -> tuple[Any, int]:
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps(
                    {"data": [{"id": "bonsai-2.5:27b-mtp"}, {"id": "qwen4-35b"}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, server.server_address[1]

    def test_lists_models_from_server(self) -> None:
        server, port = self._stub_models_server()
        try:
            settings = Settings(
                llm_provider="external",
                external_llm_base_url=f"http://127.0.0.1:{port}",
                llm_model="bonsai-2.5:27b-mtp",
            )
            request = SimpleNamespace(
                app=SimpleNamespace(state=SimpleNamespace(settings=settings))
            )
            result = llm_api.check_external_models(request)
            assert result["ok"] is True
            assert result["models"] == ["bonsai-2.5:27b-mtp", "qwen4-35b"]
        finally:
            server.shutdown()
            server.server_close()

    def test_reports_unreachable_server(self) -> None:
        settings = Settings(
            llm_provider="external",
            external_llm_base_url="http://127.0.0.1:1",  # ничего не слушает
            llm_model="m",
        )
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(settings=settings))
        )
        result = llm_api.check_external_models(request)
        assert result["ok"] is False
        assert result["error"]

    def test_local_provider_is_reported(self) -> None:
        settings = Settings(llm_provider="llamacpp-local")
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(settings=settings))
        )
        result = llm_api.check_external_models(request)
        assert result["ok"] is False
        assert "локальный" in result["error"]
