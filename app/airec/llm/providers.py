"""LLM providers: local llama-server, ollama, external OpenAI-compatible.

All providers implement :class:`LLMProvider`.  The default provider is
``llamacpp-local`` which spawns ``llama-server.exe`` as a child process on
``127.0.0.1`` and talks to its OpenAI-compatible HTTP API.  External providers
(ollama / external) are used only when explicitly enabled by the user
(ADR-008).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from airec.llm.runtime import find_llama_server

log = logging.getLogger(__name__)

DEFAULT_LLAMA_SERVER_PORT = 11435  # avoid clash with ollama's 11434
LLAMA_SERVER_STARTUP_TIMEOUT_S = 180.0
LLAMA_SERVER_REQUEST_TIMEOUT_S = 600.0
# Пауза перед единственным повтором запроса к внешнему LLM при транзиентном
# сбое (HTTP 502/503/504, таймаут, обрыв соединения).
EXTERNAL_RETRY_PAUSE_S = 3.0

# Canonical JSON schema of the summary result.  It is always appended to the
# prompt by the app and is never under the user's control, so the parsed
# result keeps its shape (the UI and exports depend on these keys).
SUMMARY_SCHEMA = """{
  "tl_dr": "строка, 3-5 предложений",
  "topics": ["тема 1", "тема 2"],
  "decisions": [{"formulation": "строка", "timecode": "MM:SS"}],
  "action_items": [
    {"owner": "строка", "deadline": "строка", "formulation": "строка", "timecode": "MM:SS"}
  ],
  "questions_open": ["вопрос 1"],
  "risks": ["риск 1"],
  "quotes": [{"quote": "цитата", "timecode": "MM:SS", "speaker": "Спикер N"}]
}"""

# Machine-readable form of SUMMARY_SCHEMA.  It is sent to llama-server as a
# ``response_format`` JSON-schema constraint: the model output is then produced
# under a GBNF grammar and cannot be malformed JSON (T-lite/Qwen3 occasionally
# break a key name mid-object, e.g. "time  code", which used to fail the whole
# summary stage with JSONDecodeError).
SUMMARY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tl_dr": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "formulation": {"type": "string"},
                    "timecode": {
                        "type": "string",
                        "pattern": "^[0-9]{1,2}:[0-9]{2}$",
                        "description": "MM:SS от начала записи",
                    },
                },
                "required": ["formulation", "timecode"],
            },
        },
        "action_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "owner": {"type": "string"},
                    "deadline": {"type": "string"},
                    "formulation": {"type": "string"},
                    "timecode": {
                        "type": "string",
                        "pattern": "^[0-9]{1,2}:[0-9]{2}$",
                        "description": "MM:SS от начала записи",
                    },
                },
                "required": ["owner", "deadline", "formulation", "timecode"],
            },
        },
        "questions_open": {"type": "array", "items": {"type": "string"}},
        "risks": {"type": "array", "items": {"type": "string"}},
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quote": {"type": "string"},
                    "timecode": {
                        "type": "string",
                        "pattern": "^[0-9]{1,2}:[0-9]{2}$",
                        "description": "MM:SS от начала записи",
                    },
                    "speaker": {"type": "string"},
                },
                "required": ["quote", "timecode", "speaker"],
            },
        },
    },
    "required": [
        "tl_dr",
        "topics",
        "decisions",
        "action_items",
        "questions_open",
        "risks",
        "quotes",
    ],
}

DEFAULT_SUMMARY_SYSTEM = (
    "Ты — ассистент по саммари встреч. Пиши на русском языке. "
    "Не выдумывай фактов, которых нет в тексте. "
    "Ответ строго в формате JSON без markdown-блоков."
)

# Системный промпт для кастомной инструкции: модель отвечает свободным
# текстом по правилам пользователя, поэтому требование JSON снимается.
DEFAULT_SUMMARY_SYSTEM_FREEFORM = (
    "Ты — ассистент по саммари встреч. Пиши на русском языке. "
    "Не выдумывай фактов, которых нет в тексте. "
    "Следуй инструкции пользователя: оформи ответ читаемым текстом, "
    "можно с разделами, списками и таблицами."
)

DEFAULT_SUMMARY_TASK = (
    "Проанализируй транскрибированную речь ниже и составь структурированное "
    "саммари. Каждое решение и каждую задачу привяжи к таймкоду (начало фрагмента), "
    "где оно упомянуто. Если информации недостаточно, оставь поле пустым."
)


def _summary_response_format() -> dict[str, Any]:
    """OpenAI-style response_format constraining output to SUMMARY_JSON_SCHEMA."""
    return {
        "type": "json_schema",
        "json_schema": {"name": "summary", "schema": SUMMARY_JSON_SCHEMA},
    }


def _summary_messages(
    text: str,
    *,
    instructions: str = "",
    freeform: bool | None = None,
    glossary: str = "",
) -> list[dict[str, str]]:
    """Build chat messages for a summary request.

    *instructions* — необязательная инструкция пользователя (настройка
    ``summary_prompt``).  Кастомная инструкция заменяет стандартную задачу и
    снимает JSON-ограничения: модель отвечает свободным текстом по правилам
    пользователя (разделы, списки, таблицы), поэтому ``response_format`` и
    «Верни JSON строго со схемой» в этом режиме не применяются.

    *freeform* — явное переключение режима для map/reduce-вызовов, где
    инструкция уже вшита в *text*: ``True`` принудительно снимает JSON-режим,
    ``None`` выводит его из наличия *instructions*.

    *glossary* — готовый блок справочника терминов (см.
    :mod:`airec.glossary.select`); подставляется перед текстом в обоих
    режимах как справочные данные, не как инструкция пользователя.
    """
    use_freeform = bool(instructions.strip()) if freeform is None else freeform
    block = glossary.strip()
    glossary_prefix = (
        f"{block}\n\n" if block else ""
    )
    if use_freeform:
        head = instructions.strip()
        user = (
            glossary_prefix
            + (f"{head}\n\n" if head else "")
            + "Текст:\n---\n" + text + "\n---\n"
        )
        return [
            {"role": "system", "content": DEFAULT_SUMMARY_SYSTEM_FREEFORM},
            {"role": "user", "content": user},
        ]
    user = (
        glossary_prefix
        + f"{DEFAULT_SUMMARY_TASK}\n\n"
        "Текст:\n---\n" + text + "\n---\n\n"
        "Верни JSON строго со схемой ниже, без лишних ключей и markdown:\n"
        f"{SUMMARY_SCHEMA}\n"
    )
    return [
        {"role": "system", "content": DEFAULT_SUMMARY_SYSTEM},
        {"role": "user", "content": user},
    ]


class LLMError(RuntimeError):
    """LLM provider error."""


class LLMContextOverflow(LLMError):
    """Промпт не влез в контекст модели (HTTP 400 exceed_context_size).

    Отдельный подкласс нужен, чтобы саммаризатор мог отреагировать
    автоматически (разделить блок и повторить), а не ронять стадию.
    """


class LLMOutputTruncated(LLMError):
    """Ответ модели оборван лимитом генерации (finish_reason=length).

    Симптом «в фрагментах саммари остались только первые разделы»: контекст
    кончился на середине ответа, и обрезанный текст молча уходил в reduce.
    Ловится map/reduce-этапами саммари — блок ужимается и обрабатывается
    заново.
    """


# ---------------------------------------------------------------------- #
# Оценка числа токенов
# ---------------------------------------------------------------------- #
# У GGUF-моделей (T-lite/Qwen и т.п.) русский транскрипт с таймкодами стоит
# заметно дороже, чем предполагала прежняя константа CHARS_PER_TOKEN=2.0:
# замер на реальной встрече дал ~0.8 токена на символ (промпт из 5548
# символов занял 4807 токенов при ctx 4096).  Оценка ниже намеренно
# консервативна: лучше нарезать больше мелких блоков, чем переполнить
# контекст.  Остаточная погрешность ловится shrink-retry в summary.py.
_TOKEN_WEIGHT_CYRILLIC = 0.9
_TOKEN_WEIGHT_DIGIT = 0.9
_TOKEN_WEIGHT_LATIN = 0.4
_TOKEN_WEIGHT_SPACE = 0.3
_TOKEN_WEIGHT_PUNCT = 0.5
_TOKEN_WEIGHT_OTHER = 0.7
# Сверху накидываем запас: у разных GGUF-токенизаторов плотность гуляет.
_TOKEN_SAFETY_FACTOR = 1.1


def _char_token_weight(ch: str) -> float:
    code = ord(ch)
    if 0x0400 <= code <= 0x04FF:  # кириллица
        return _TOKEN_WEIGHT_CYRILLIC
    if ch.isdigit():
        return _TOKEN_WEIGHT_DIGIT
    if ch.isalpha():
        return _TOKEN_WEIGHT_LATIN
    if ch.isspace():
        return _TOKEN_WEIGHT_SPACE
    if ch.isprintable():
        return _TOKEN_WEIGHT_PUNCT
    return _TOKEN_WEIGHT_OTHER


def estimate_tokens(text: str) -> int:
    """Консервативная оценка числа токенов в *text* (без загрузки токенизатора).

    Калибровка — по замеру реального транскрипта совещания: кириллица и
    цифры (таймкоды, даты) стоят дорого, латиница дёшево.  Завышение на
    ~10-30% безопасно: блоки получаются чуть мельче, но переполнений нет.
    """
    if not text:
        return 0
    total = 0.0
    for ch in text:
        total += _char_token_weight(ch)
    return max(1, int(total * _TOKEN_SAFETY_FACTOR))


class LLMProvider(ABC):
    """LLM provider interface."""

    @abstractmethod
    def summarize(
        self,
        text: str,
        *,
        language: str = "ru",
        instructions: str = "",
        freeform: bool | None = None,
        glossary: str = "",
    ) -> dict[str, Any]:
        """Produce structured summary of *text*.

        *instructions* — необязательная инструкция пользователя (кастомный
        промпт из настроек); она заменяет встроенную задачу и отвечает
        свободным текстом (``custom: True``), без навязанной JSON-схемы.
        *freeform* — явное переключение свободного режима для map/reduce,
        где инструкция уже вшита в *text*.
        *glossary* — готовый блок справочника терминов перед текстом.
        """
        ...

    @abstractmethod
    def ask(self, question: str, *, context: str, language: str = "ru") -> str:
        """Answer *question* using *context* with citations."""
        ...

    @abstractmethod
    def health(self) -> dict[str, Any]:
        """Provider health / availability."""
        ...


def _normalize_summary(obj: Any) -> dict[str, Any]:
    """Bring a model-returned summary to the canonical key shape.

    Модели иногда искажают имена ключей ("time  code", "actionitems") и
    возвращают строки вместо массивов.  Нормализация чинит известные
    искажения, чтобы UI и экспорт видели ровно поля схемы.
    """
    if not isinstance(obj, dict):
        return {}
    canonical = {
        "tl_dr": "tl_dr",
        "tldr": "tl_dr",
        "tl;dr": "tl_dr",
        "summary": "tl_dr",
        "topics": "topics",
        "theme": "topics",
        "decisions": "decisions",
        "action_items": "action_items",
        "actionitems": "action_items",
        "action items": "action_items",
        "tasks": "action_items",
        "questions_open": "questions_open",
        "open_questions": "questions_open",
        "questions": "questions_open",
        "risks": "risks",
        "quotes": "quotes",
        "quote": "quotes",
    }
    key_fix = {
        "formulation": "formulation",
        "timecode": "timecode",
        "time code": "timecode",
        "time_code": "timecode",
        "owner": "owner",
        "deadline": "deadline",
        "quote": "quote",
        "speaker": "speaker",
    }

    def fix_item(item: Any, fields: tuple[str, ...]) -> dict[str, Any] | None:
        if not isinstance(item, dict):
            return None
        fixed: dict[str, Any] = {}
        for key, value in item.items():
            # Схлопываем пробелы: T-lite рвёт "timecode" на "time  code".
            norm = " ".join(key.split()).lower()
            norm = key_fix.get(norm, norm)
            fixed[norm] = value
        return {field: fixed.get(field, "") for field in fields}

    result: dict[str, Any] = {}
    for key, value in obj.items():
        norm = key.strip().lower()
        target = canonical.get(norm)
        if target is None:
            continue
        if target == "tl_dr" and isinstance(value, str):
            result[target] = value
        elif target in {"topics", "questions_open", "risks"}:
            if isinstance(value, str) and value.strip():
                result[target] = [value.strip()]
            elif isinstance(value, list):
                result[target] = [str(item) for item in value]
            else:
                result[target] = []
        elif target == "decisions":
            items = value if isinstance(value, list) else [value]
            result[target] = [
                fixed
                for fixed in (fix_item(item, ("formulation", "timecode")) for item in items)
                if fixed is not None
            ]
        elif target == "action_items":
            items = value if isinstance(value, list) else [value]
            result[target] = [
                fixed
                for fixed in (
                    fix_item(item, ("owner", "deadline", "formulation", "timecode"))
                    for item in items
                )
                if fixed is not None
            ]
        elif target == "quotes":
            items = value if isinstance(value, list) else [value]
            result[target] = [
                fixed
                for fixed in (
                    fix_item(item, ("quote", "timecode", "speaker")) for item in items
                )
                if fixed is not None
            ]
    # Все ключи схемы должны присутствовать (пусть и пустыми).
    for key in ("tl_dr", "topics", "decisions", "action_items", "questions_open", "risks", "quotes"):
        result.setdefault(key, [] if key != "tl_dr" else "")
    return result


def _parse_json_strict(text: str) -> dict[str, Any]:
    """Parse JSON from model output, tolerating fences and short preambles."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```", 2)[1] if "```" in cleaned[3:] else cleaned
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Small local models sometimes add "Вот результат:" before the JSON.
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _server_cmd(
    *,
    binary: str,
    model: str,
    ctx_size: int,
    threads: int,
    port: int,
    device: str = "cpu",
    gpu_device: str = "",
    gpu_layers: int = 99,
) -> list[str]:
    """Build the llama-server command line (pure function, testable).

    При ``device="vulkan"`` модель выгружается на GPU (``--n-gpu-layers``);
    ``gpu_device`` выбирает конкретный адаптер (iGPU/dGPU), пусто —
    llama-server сам выбирает быстрейший.
    """
    cmd = [
        binary,
        "--model", model,
        "--ctx-size", str(ctx_size),
        "--threads", str(threads),
        # Summaries do not need a long chain of thought.  Disabling it
        # keeps CPU-only generation several times faster and avoids
        # models that emit reasoning_content but no final JSON.
        "--reasoning", "off",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if device == "vulkan":
        cmd += ["--n-gpu-layers", str(max(0, min(int(gpu_layers), 99)))]
        if gpu_device.strip():
            cmd += ["--device", gpu_device.strip()]
    return cmd


class LlamaCppProvider(LLMProvider):
    """Local ``llama-server`` provider.

    Spawns ``llama-server.exe`` from ``paths.bin`` (or PATH) as a child process
    on loopback and talks to its OpenAI-compatible ``/v1/chat/completions``
    endpoint.  The process is terminated when the provider is closed.
    """

    def __init__(
        self,
        *,
        model: str | Path,
        ctx_size: int = 4096,
        threads: int = 0,
        port: int = DEFAULT_LLAMA_SERVER_PORT,
        binary: str | Path | None = None,
        device: str = "cpu",
        gpu_device: str = "",
        gpu_layers: int = 99,
    ) -> None:
        self.model = str(model)
        self.ctx_size = ctx_size
        self.threads = threads or os.cpu_count() or 4
        self.port = port
        self.binary = Path(binary) if binary else None
        self.device = "vulkan" if device == "vulkan" else "cpu"
        self.gpu_device = gpu_device.strip()
        self.gpu_layers = max(0, min(int(gpu_layers), 99))
        self._process: subprocess.Popen[bytes] | None = None
        self._base_url = f"http://127.0.0.1:{port}"
        # trust_env=False: llama-server живёт на loopback, а системный прокси
        # (HTTP_PROXY) рвёт соединение к 127.0.0.1 (WinError 10054) — из-за
        # этого health-проба падала и саммари не запускалось с первого раза.
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=LLAMA_SERVER_REQUEST_TIMEOUT_S,
            trust_env=False,
        )
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def _resolve_binary(self) -> str:
        found = find_llama_server(custom=self.binary, device=self.device)
        if found is not None:
            return str(found)
        if self.device == "vulkan":
            # Строгий поиск: сюда попадаем, только если Vulkan-сборки нет
            # вообще (в т.ч. в кастомном пути).  CPU-сборка подменой не
            # стала бы: она молча игнорирует --n-gpu-layers.
            raise LLMError(
                "Модуль для видеокарты не установлен. Он скачается "
                "автоматически при первом запуске саммари на видеокарте — "
                "либо скачайте «Саммари на видеокарте (llama.cpp)» в менеджере моделей."
            )
        raise LLMError(
            "Программа саммари не найдена. Скачайте её в менеджере моделей "
            "(«Программа для саммари») или укажите путь в настройках."
        )

    def _start_server(self) -> None:
        """Spawn llama-server and wait for its health endpoint."""
        binary = self._resolve_binary()
        cmd = _server_cmd(
            binary=binary,
            model=self.model,
            ctx_size=self.ctx_size,
            threads=self.threads,
            port=self.port,
            device=self.device,
            gpu_device=self.gpu_device,
            gpu_layers=self.gpu_layers,
        )
        log.info("starting llama-server (%s): %s", self.device, " ".join(cmd))
        # Never pipe llama-server output: it logs continuously and an
        # unread pipe would eventually block the server.  Logs are not
        # needed for normal operation; startup failures are reported by
        # the exit code and the health probe below.
        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=0x08000000 if os.name == "nt" else 0,  # CREATE_NO_WINDOW
        )
        # Wait for /v1/models to become available.
        deadline = time.monotonic() + LLAMA_SERVER_STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise LLMError(
                    "llama-server завершился при старте "
                    f"(код {self._process.returncode}). Проверьте, что "
                    "программа llama.cpp и модель совместимы."
                )
            try:
                resp = self._client.get("/v1/models", timeout=3.0)
                if resp.status_code == 200:
                    log.info("llama-server ready on port %s (%s)", self.port, self.device)
                    return
            except httpx.HTTPError:
                # ConnectError/TimeoutException пока сервер поднимается, а
                # ReadError/RemoteProtocolError — сервер уже слушает, но сбросил
                # соединение (или вмешался прокси).  Любая транспортная ошибка
                # здесь означает «ещё не готов»: ждём дальше, а не падаем.
                pass
            time.sleep(0.5)
        raise LLMError(f"llama-server не стал доступен за {LLAMA_SERVER_STARTUP_TIMEOUT_S} с")

    def _ensure_running(self) -> None:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return
            model_path = Path(self.model)
            if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
                raise LLMError(
                    "Модель для саммари не скачана. Откройте менеджер "
                    "моделей, скачайте модель и выберите её в настройках."
                )
            # Помним исходный выбор: после неудачного отката настройки
            # провайдера должны остаться как задал пользователь.
            original_device, original_gpu = self.device, self.gpu_device
            try:
                self._start_server()
                return
            except LLMError as exc:
                if self.device != "vulkan":
                    raise
                # GPU-старт может не удаться на машине без драйверов Vulkan
                # или с несовместимым адаптером.  Один откат на CPU спасает
                # саммари: лучше медленнее, чем никак.
                log.warning(
                    "llama-server не запустился с Vulkan (%s); повтор на CPU", exc
                )
                self.device = "cpu"
                self.gpu_device = ""
                try:
                    self._start_server()
                    log.info("llama-server работает на CPU после отката с Vulkan")
                except LLMError as cpu_exc:
                    self.device, self.gpu_device = original_device, original_gpu
                    raise LLMError(
                        f"{exc} Откат на CPU тоже не удался: {cpu_exc}"
                    ) from cpu_exc

    def close(self) -> None:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill()
            self._process = None

    # ------------------------------------------------------------------ #
    # LLMProvider
    # ------------------------------------------------------------------ #
    def health(self) -> dict[str, Any]:
        try:
            self._ensure_running()
            resp = self._client.get("/v1/models", timeout=5.0)
            return {
                "provider": "llamacpp-local",
                "available": resp.status_code == 200,
                "model": self.model,
                "port": self.port,
            }
        except Exception as exc:  # provider boundary
            return {
                "provider": "llamacpp-local",
                "available": False,
                "model": self.model,
                "error": str(exc),
            }

    def _chat_ex(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[str, str | None]:
        """Post /v1/chat/completions; вернуть (текст, finish_reason).

        *finish_reason* == ``length`` означает, что генерация оборвалась
        лимитом контекста/токенов, а не закончилась естественно — ответ
        недописан.
        """
        self._ensure_running()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if response_format is not None:
            # llama-server converts a JSON schema into a GBNF grammar: the
            # output is guaranteed to be valid JSON of this shape.
            payload["response_format"] = response_format
        try:
            resp = self._client.post(
                "/v1/chat/completions", json=payload, timeout=LLAMA_SERVER_REQUEST_TIMEOUT_S
            )
        except httpx.HTTPError as exc:
            # Транспортный сбой (сервер упал, соединение сброшено).  Отдаём
            # понятную ошибку вместо сырого «[WinError 10054]…», которую UI
            # показывал в плашке этапа саммаризации.
            raise LLMError(
                f"Связь с движком саммари потеряна ({exc}). "
                "Повторите запуск этапа — модель будет запущена заново."
            ) from exc
        if resp.status_code != 200:
            if resp.status_code == 400 and "exceed_context_size" in resp.text:
                raise LLMContextOverflow(
                    "Инструкция для саммари не влезла в контекст модели. "
                    "Увеличьте «Размер контекста» в настройках саммари "
                    f"(сейчас {self.ctx_size}) — для длинных встреч "
                    "рекомендуется 8192."
                )
            raise LLMError(f"llama-server вернул HTTP {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        choice = data["choices"][0]
        return choice["message"]["content"], choice.get("finish_reason")

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        content, _finish_reason = self._chat_ex(
            messages, temperature=temperature, response_format=response_format
        )
        return content

    def summarize(
        self,
        text: str,
        *,
        language: str = "ru",
        instructions: str = "",
        freeform: bool | None = None,
        glossary: str = "",
    ) -> dict[str, Any]:
        messages = _summary_messages(
            text, instructions=instructions, freeform=freeform, glossary=glossary
        )
        # Кастомный промпт отвечает свободным текстом: грамматика JSON-схемы
        # физически не позволяет модели оформить саммари разделами/таблицами,
        # поэтому ограничение включается только для встроенного промпта.
        custom = bool(instructions.strip()) or bool(freeform)
        content, finish_reason = self._chat_ex(
            messages,
            temperature=0.2,
            response_format=None if custom else _summary_response_format(),
        )
        if finish_reason == "length":
            # Ответ оборван лимитом генерации: свободный текст недописан,
            # JSON невалиден.  Наверху блок ужимают и обрабатывают заново.
            raise LLMOutputTruncated(
                "модель оборвала ответ лимитом генерации (finish_reason=length)"
            )
        if custom:
            # Свободный текст — результат как есть, UI рендерит его без схемы.
            return {"tl_dr": content.strip(), "custom": True}
        try:
            parsed = _parse_json_strict(content)
        except json.JSONDecodeError as exc:
            # Грамматика делает это практически невозможным; остаётся на случай
            # несовместимого llama-server (без поддержки json_schema).
            raise LLMError(
                "модель ответила в неожиданном формате: "
                f"{exc}; начало ответа: {content[:200]!r}"
            ) from exc
        return _normalize_summary(parsed)

    def ask(self, question: str, *, context: str, language: str = "ru") -> str:
        system = (
            "Ты отвечаешь на вопросы по транскрибированной встрече. "
            "Пиши на русском языке. Используй только информацию из контекста. "
            "Если в контексте нет ответа, скажи, что информации недостаточно. "
            "Ссылайся на таймкоды фрагментов, где найдена информация. "
            "Не выдумывай факты."
        )
        user = (
            "Контекст:\n---\n" + context + "\n---\n\n"
            "Вопрос: " + question + "\n"
        )
        return self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )


def _external_http_error(resp: Any) -> str:
    """Читаемое сообщение об HTTP-ошибке внешнего провайдера."""
    text = str(getattr(resp, "text", "") or "")
    detail = f"внешний LLM вернул HTTP {resp.status_code}: {text[:500]}"
    if resp.status_code in {502, 503, 504}:
        detail += (
            ". Если повторяется — шлюз перед сервером саммари (прокси) рвёт "
            "долгие запросы: проверьте таймауты прокси на сервере."
        )
    return detail


# Адреса, которые не стоит отправлять через системный прокси: локальные и
# приватные серверы обычно доступны напрямую, а системный прокси (Hiddify и
# т.п.) такие адреса либо не маршрутизирует, либо рвёт долгие ответы
# (наблюдалось: HTTP 502 с пустым телом через ~80 с на каждый запрос).
_SYSTEM_PROXY_BYPASS_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")
)


def _host_bypasses_system_proxy(host: str) -> bool:
    """True, если запросы к ``host`` должны идти напрямую, минуя системный прокси.

    httpx с ``trust_env=True`` подхватывает прокси из переменных окружения, а на
    Windows — ещё и из реестра (настройки WinINET), которых у пользователя может
    не быть «в видно»: включённый Hiddify/Clash молча уводит запросы к локальному
    или Tailscale-серверу в туннель.  Для приватных адресов прокси-обход
    безопасен (см. тот же фикс для локального движка в 0.4.9).
    """
    if host in {"localhost", "::1"}:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if addr.is_loopback or addr.is_link_local:
        return True
    if addr.version == 4:
        return any(addr in net for net in _SYSTEM_PROXY_BYPASS_NETWORKS)
    return addr.is_private  # IPv6: ULA fc00::/7 и прочие приватные диапазоны


class ExternalProvider(LLMProvider):
    """External OpenAI-compatible provider (ollama / openai / YandexGPT / ...).

    Used only when explicitly enabled by the user.  No child process is spawned.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: int = 300,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        base_url = base_url.rstrip("/")
        # Терпимость к адресу с /v1 на конце: клиент сам добавляет /v1/...
        if base_url.endswith("/v1"):
            base_url = base_url[: -len("/v1")]
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        # Варианты модели внешнего сервера (chat_template_kwargs /
        # reasoning_effort у vLLM) уходят в payload верхним уровнем.
        self.extra_body = dict(extra_body) if extra_body else {}
        # Приватный адрес внешнего сервера не должен уходить в системный
        # прокси: httpx с trust_env=True на Windows подхватывает его из
        # реестра, и запросы к такому серверу ломаются (см.
        # _host_bypasses_system_proxy).
        host = (urlparse(self.base_url).hostname or "").lower()
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout_s,
            trust_env=not _host_bypasses_system_proxy(host),
        )

    def close(self) -> None:
        """Release the HTTP connection pool (probe providers are short-lived)."""
        self._client.close()

    def detect_context_length(self) -> int | None:
        """Реальный контекст модели по метаданным сервера (/v1/models).

        llama-swap отдаёт context_length на каждой модели, в том числе для
        выгруженной (``meta.llamaswap.context_length`` — раньше у выгруженных
        моделей поля были пустыми, поэтому метаданным нельзя было доверять и
        их кэшировали).  Перечитывается при каждом запуске саммари; None —
        сервер ничего не сообщил (старый Ollama и т.п.): наверху используется
        ручная настройка «Размер контекста».
        """

        def _pick(entry: Any) -> int | None:
            if not isinstance(entry, dict):
                return None
            meta = entry.get("meta")
            swap = meta.get("llamaswap") if isinstance(meta, dict) else None
            for value in (
                entry.get("context_length"),
                entry.get("context_window"),
                swap.get("context_length") if isinstance(swap, dict) else None,
            ):
                try:
                    parsed = int(value)
                except (TypeError, ValueError):
                    continue
                if parsed > 0:
                    return parsed
            return None

        try:
            resp = self._client.get("/v1/models", timeout=10.0)
            if resp.status_code != 200:
                return None
            data = resp.json()
        except Exception:  # provider boundary — сбой сети не должен ронять саммари
            log.debug("cannot fetch model metadata for ctx detection", exc_info=True)
            return None
        try:
            entries = data.get("data", [])
        except AttributeError:
            return None
        for item in entries:
            if str(item.get("id", "")).strip() == self.model:
                detected = _pick(item)
                if detected:
                    return detected
        return None

    def health(self) -> dict[str, Any]:
        try:
            resp = self._client.get("/v1/models", timeout=10.0)
            if resp.status_code != 200:
                return {
                    "provider": "external",
                    "available": False,
                    "model": self.model,
                    "base_url": self.base_url,
                    "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
                }
            models: list[str] = []
            try:
                data = resp.json()
                for item in data.get("data", []):
                    model_id = str(item.get("id", "")).strip()
                    if model_id:
                        models.append(model_id)
            except ValueError:  # not JSON — сервер без /v1/models
                log.warning("external provider returned non-JSON model list")
            return {
                "provider": "external",
                "available": True,
                "model": self.model,
                "base_url": self.base_url,
                "models": models,
            }
        except Exception as exc:  # provider boundary
            return {
                "provider": "external",
                "available": False,
                "model": self.model,
                "base_url": self.base_url,
                "error": str(exc),
            }

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post_chat_once(self, payload: dict[str, Any], headers: dict[str, str]) -> Any:
        """Один POST к /v1/chat/completions; транспортные ошибки — в LLMError."""
        try:
            return self._client.post("/v1/chat/completions", json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMError(
                f"внешний LLM не ответил ({exc}). Проверьте адрес и доступность "
                "сервера саммари."
            ) from exc

    def _chat_ex(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[str, str | None]:
        """Post /v1/chat/completions; вернуть (текст, finish_reason)."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if self.extra_body:
            # Варианты модели внешнего сервера: reasoning_effort,
            # chat_template_kwargs и т.п. — верхним уровнем payload.
            payload.update(self.extra_body)
        if response_format is not None:
            # Не все OpenAI-совместимые серверы поддерживают json_schema;
            # невалидный JSON у внешних провайдеров ловит retry ниже.
            payload["response_format"] = response_format
        headers = self._headers()
        try:
            resp = self._post_chat_once(payload, headers)
        except LLMError:
            # Один повтор: длинная генерация могла попасть на перезапуск
            # сервера или короткий сбой сети (VPN/Tailscale).
            log.warning("внешний LLM не ответил; повтор через %g с", EXTERNAL_RETRY_PAUSE_S)
            time.sleep(EXTERNAL_RETRY_PAUSE_S)
            resp = self._post_chat_once(payload, headers)
        if resp.status_code in {502, 503, 504}:
            # Шлюз перед сервером (nginx/прокси) рвёт долгие генерации
            # (таймаут proxy_read_timeout ~80 с): один повтор, прежде чем
            # ронять стадию.
            log.warning(
                "внешний LLM вернул HTTP %s; повтор через %g с",
                resp.status_code,
                EXTERNAL_RETRY_PAUSE_S,
            )
            time.sleep(EXTERNAL_RETRY_PAUSE_S)
            resp = self._post_chat_once(payload, headers)
        if resp.status_code != 200:
            # Некоторые серверы (старые ollama) не знают response_format —
            # повторяем без ограничения, парсинг подстрахует нормализация.
            if response_format is not None and resp.status_code in {400, 404, 422}:
                log.warning(
                    "провайдер не принял response_format (HTTP %s); повтор без него",
                    resp.status_code,
                )
                payload.pop("response_format")
                resp = self._post_chat_once(payload, headers)
                if resp.status_code != 200:
                    raise LLMError(_external_http_error(resp))
            else:
                raise LLMError(_external_http_error(resp))
        data = resp.json()
        choice = data["choices"][0]
        return choice["message"]["content"], choice.get("finish_reason")

    def _chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.2,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        content, _finish_reason = self._chat_ex(
            messages, temperature=temperature, response_format=response_format
        )
        return content

    def summarize(
        self,
        text: str,
        *,
        language: str = "ru",
        instructions: str = "",
        freeform: bool | None = None,
        glossary: str = "",
    ) -> dict[str, Any]:
        messages = _summary_messages(
            text, instructions=instructions, freeform=freeform, glossary=glossary
        )
        # Кастомный промпт отвечает свободным текстом: json_schema ломает
        # оформление из промпта (разделы/таблицы), ограничение — только для
        # встроенного промпта.
        custom = bool(instructions.strip()) or bool(freeform)
        content, finish_reason = self._chat_ex(
            messages,
            temperature=0.2,
            response_format=None if custom else _summary_response_format(),
        )
        if finish_reason == "length":
            # Ответ оборван лимитом генерации: свободный текст недописан,
            # JSON невалиден.  Наверху блок ужимают и обрабатывают заново.
            raise LLMOutputTruncated(
                "модель оборвала ответ лимитом генерации (finish_reason=length)"
            )
        if custom:
            # Свободный текст без JSON-ретрая: ответ как есть.
            return {"tl_dr": content.strip(), "custom": True}
        try:
            parsed = _parse_json_strict(content)
        except json.JSONDecodeError as exc:
            # Модели без грамматического ограничения иногда ломают JSON
            # (T-lite/Qwen3: "time  code", обрыв на середине).  Одна попытка
            # с явной поправкой почти всегда даёт валидный ответ.
            log.warning("invalid JSON from LLM (%s); retrying with correction", exc)
            retry_messages = [
                *messages,
                {"role": "assistant", "content": content[:2000]},
                {
                    "role": "user",
                    "content": (
                        "Твой предыдущий ответ не является валидным JSON "
                        f"({exc}). Верни ответ заново: только JSON, точно по "
                        "схеме, без markdown и пояснений."
                    ),
                },
            ]
            retry_content = self._chat(retry_messages, temperature=0.2)
            try:
                parsed = _parse_json_strict(retry_content)
            except json.JSONDecodeError as retry_exc:
                raise LLMError(
                    "модель ответила в неожиданном формате дважды: "
                    f"{retry_exc}; начало ответа: {retry_content[:200]!r}"
                ) from retry_exc
        return _normalize_summary(parsed)

    def ask(self, question: str, *, context: str, language: str = "ru") -> str:
        system = (
            "Ты отвечаешь на вопросы по транскрибированной встрече. "
            "Пиши на русском языке. Используй только информацию из контекста. "
            "Ссылайся на таймкоды. Не выдумывай факты."
        )
        user = "Контекст:\n---\n" + context + "\n---\n\nВопрос: " + question + "\n"
        return self._chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
        )


def create_provider(
    kind: str = "llamacpp-local",
    *,
    model: str = "auto",
    base_url: str = "http://127.0.0.1:11434",
    api_key: str | None = None,
    ctx_size: int = 4096,
    threads: int = 0,
    port: int = DEFAULT_LLAMA_SERVER_PORT,
    binary: str | Path | None = None,
    device: str = "cpu",
    gpu_device: str = "",
    gpu_layers: int = 99,
    timeout_s: int = 300,
    extra_body: dict[str, Any] | None = None,
) -> LLMProvider:
    """Factory for LLM providers."""
    if kind == "llamacpp-local":
        return LlamaCppProvider(
            model=model,
            ctx_size=ctx_size,
            threads=threads,
            port=port,
            binary=binary,
            device=device,
            gpu_device=gpu_device,
            gpu_layers=gpu_layers,
        )
    if kind in {"ollama", "external"}:
        return ExternalProvider(
            base_url=base_url,
            model=model,
            api_key=api_key,
            timeout_s=timeout_s,
            extra_body=extra_body,
        )
    raise LLMError(f"Неизвестный провайдер LLM: {kind}")
