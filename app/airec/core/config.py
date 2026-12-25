"""User settings stored as JSON next to the application data."""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

log = logging.getLogger(__name__)

Theme = Literal["system", "light", "dark"]
LlmProvider = Literal["llamacpp-local", "ollama", "external"]


class Settings(BaseModel):
    """Persisted user settings. Unknown keys are ignored for forward compatibility."""

    model_config = ConfigDict(extra="ignore")

    schema_version: int = 1

    theme: Theme = "system"
    notifications: bool = True
    close_to_tray: bool = True
    context_menu_enabled: bool = True

    keep_extracted_audio: bool = False

    # GigaAM v4 e2e CTC — модель по умолчанию (Zapformer, RU/EN, пунктуация и
    # нормализация «из коробки», int8 ~250 МБ).  RNN-T («максимальное
    # качество») и Multilingual v2 (21 язык) — варианты в каталоге моделей.
    asr_model: str = "gigaam-v4-e2e-ctc"
    # Язык распознавания для моделей GigaAM Multilingual v2: "auto" (определять
    # автоматически), один язык ("ru") или пара ("ru-en").  Для остальных
    # моделей настройка не используется.
    asr_language: str = "auto"
    llm_model: str = "auto"
    # Последняя модель на каждого провайдера саммари: при переключении
    # «Где считать саммари» UI возвращает каждому провайдеру его собственное
    # значение, а не наследует чужое (GGUF-файл не имеет смысла для внешнего
    # сервера, как и имя сетевой модели для встроенного движка).
    llm_model_by_provider: dict[str, str] = Field(default_factory=dict)
    cpu_threads: int = Field(default=0, ge=0, le=256)
    external_llm_base_url: str = "http://127.0.0.1:11434"
    external_llm_api_key: str = ""
    # Доп. параметры тела запроса (варианты модели внешнего сервера):
    # JSON-объект, ключи которого попадают в payload /v1/chat/completions
    # верхним уровнем.  Примеры: {"reasoning_effort": "low"} или
    # {"chat_template_kwargs": {"enable_thinking": false}} (vLLM).
    external_llm_extra_body: str = ""
    # Таймаут одного запроса к внешнему API: саммари длинной записи через
    # TailScale может генерироваться несколько минут.
    external_llm_timeout_s: int = Field(default=600, ge=30, le=3600)
    llm_provider: LlmProvider = "llamacpp-local"
    # Optional path to llama-server.exe (or the folder containing it).  Empty
    # means: use the downloaded runtime, bin next to the app, or PATH.
    llm_server_path: str = ""
    # Контекст llama-server в токенах.  8192 — комфортный минимум для
    # часовых встреч: при 4096 саммари работает (блоки мельчают
    # автоматически), но в 2 раза больше вызовов.  Существующие настройки
    # не мигрируем: уменьшенный блок сам подстраивается под любой ctx.
    llm_ctx_size: int = Field(default=8192, ge=512, le=131072)
    llm_threads: int = Field(default=0, ge=0, le=256)
    # Устройство вычислений для llama-server: ``cpu`` или ``vulkan`` (GPU —
    # дискретный или интегрированный; Vulkan-сборка скачивается отдельно).
    llm_device: str = "cpu"
    # Конкретный Vulkan-адаптер (например ``Vulkan0``); пусто — llama-server
    # сам выбирает быстрейший доступный.  Игнорируется при llm_device=cpu.
    llm_gpu_device: str = ""
    # Слои GGUF-модели, выгружаемые на GPU при llm_device=vulkan
    # (99 — все; меньше — частичная выгрузка при нехватке видеопамяти).
    llm_gpu_layers: int = Field(default=99, ge=0, le=99)
    # Run the summary stage automatically after each successful transcription.
    # Disabled by default because it requires a local LLM runtime + GGUF model.
    summarize_enabled: bool = False

    # Дополнительная инструкция пользователя для саммаризации.  Пусто —
    # встроенный промпт.  Кастомный текст заменяет стандартную задачу и снимает
    # JSON-ограничения: модель отвечает свободным текстом по правилам
    # пользователя (разделы, списки, таблицы).
    summary_prompt: str = ""

    # Какой словарь терминов подсказывать модели саммари: "all" — весь
    # справочник, "none" — без подсказок, "set:<id>" — конкретный комплект.
    # Отдельное задание может переопределить это значение
    # (колонка jobs.summary_glossary).
    summary_glossary: str = "all"

    # Long recordings are split into speech segments by a voice activity
    # detector.  The default is the GigaAM VAD (the detector of the GigaAM v4
    # pipeline itself); Silero VAD v5 stays available as a choice and is used
    # automatically when the GigaAM VAD cannot be loaded.  The segment cap is
    # deliberately far below GigaAM's positional limit (~400 s for v4).
    vad_enabled: bool = True
    vad_model: str = "gigaam-vad"
    vad_max_segment_s: int = Field(default=30, ge=5, le=120)

    # Speaker diarization: label VAD segments with speaker names (optional,
    # disabled by default).  ``diarize_model`` is a manifest id; the default
    # pyannote-segmentation-3.0 runs end-to-end speaker segmentation, the
    # WeSpeaker entries use embeddings + cosine clustering.  ``diarize_model_path``
    # is an optional local ONNX folder that overrides it (advanced/offline use).
    diarize_enabled: bool = False
    diarize_model: str = "pyannote-segmentation-3.0"
    diarize_model_path: str = ""
    # Группа гиперпараметров диаризации («Совещание», «Интервью», «Конференция»):
    # ID группы из диаризационного YAML-конфига; каждое задание может
    # переопределить её своим значением (колонка jobs.diarize_profile).
    diarize_profile: str = "meeting"

    # Automatically start recognition when a file is added via drag-drop or
    # context menu.  When disabled, files are queued but not started until the
    # user clicks "Распознать".
    recognize_immediately: bool = True

    # Очередь выполняет задачи в порядке добавления; сколько из них может
    # работать одновременно — эта настройка.  По умолчанию 1: строго по
    # очереди.  Больше 1 имеет смысл на быстрых CPU (каждая задача держит
    # свой ASR-воркер).
    max_concurrent_jobs: int = Field(default=1, ge=1, le=4)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_fields(cls, data: Any) -> Any:
        """Старые конфиги: поля, удалённые в 0.4.26, и мёртвые псевдонимы."""
        if not isinstance(data, dict):
            return data
        # max_parallel_jobs → max_concurrent_jobs (лимит очереди теперь 1–4)
        if "max_concurrent_jobs" not in data and "max_parallel_jobs" in data:
            try:
                legacy = int(data["max_parallel_jobs"])  # type: ignore[arg-type]
            except (TypeError, ValueError):
                legacy = 1
            data["max_concurrent_jobs"] = max(1, min(4, legacy))
        data.pop("max_parallel_jobs", None)
        # external_llm_enabled → llm_provider: флаг включал внешний режим
        # поверх llamacpp-local; теперь выбор — одним полем llm_provider.
        if data.pop("external_llm_enabled", False) and (
            data.get("llm_provider", "llamacpp-local") == "llamacpp-local"
        ):
            data["llm_provider"] = "external"
        if data.get("llm_provider") == "openai-compatible":
            data["llm_provider"] = "external"
        # Каталог диаризации сокращён до связки PyAnnote + WeSpeaker (0.4.31):
        # выбранные ранее модели из манифеста удалены — возвращаем дефолт,
        # иначе _resolve_diarization не найдёт repo для загрузки весов.
        if data.get("diarize_model") in {
            "wespeaker-voxceleb-campplus",
            "wespeaker-voxceleb-ecapa-tdnn512",
            "wespeaker-voxceleb-resnet293-LM",
        }:
            data["diarize_model"] = "pyannote-segmentation-3.0"
        # Дефолтная ASR-модель переехала на GigaAM v4: у кого в настройках
        # остался старый дефолт v3 — переводим на v4, осознанный выбор другой
        # модели не трогаем.
        if data.get("asr_model") == "gigaam-v3-e2e-ctc":
            data["asr_model"] = "gigaam-v4-e2e-ctc"
        return data

    @model_validator(mode="after")
    def _migrate_legacy_diarization_path(self) -> Settings:
        """Old configs only had ``diarize_model_path``; keep them working."""
        if self.diarize_model_path and "diarize_model" not in self.model_fields_set:
            self.diarize_model = "custom"
        return self

    @model_validator(mode="after")
    def _validate_external_extra_body(self) -> Settings:
        """Доп. тело запроса к внешнему API должен быть JSON-объектом."""
        text = self.external_llm_extra_body.strip()
        if not text:
            return self
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Доп. параметры запроса — не JSON: {exc}. Пример: "
                '{"reasoning_effort": "low"}'
            ) from exc
        if not isinstance(parsed, dict):
            raise ValueError(
                "Доп. параметры запроса должны быть JSON-объектом, например "
                '{"reasoning_effort": "low"}'
            )
        return self

    @model_validator(mode="after")
    def _validate_summary_glossary(self) -> Settings:
        """Вариант словаря саммари: "all", "none" или "set:<id>"."""
        value = self.summary_glossary.strip()
        if value in {"", "none", "all"} or value.startswith("set:"):
            self.summary_glossary = value or "none"
            return self
        raise ValueError(
            "Словарь саммари: ожидается \"all\", \"none\" или \"set:<id>\"."
        )


def load_settings(path: Path) -> Settings:
    """Read settings, falling back to defaults and preserving a corrupt file."""
    if not path.exists():
        return Settings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return Settings.model_validate(raw)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        backup = path.with_name(f"config.broken-{datetime.now(UTC):%Y%m%d-%H%M%S}.json")
        try:
            shutil.copy2(path, backup)
        except OSError:
            log.exception("cannot back up broken config")
        log.warning("settings are broken (%s); using defaults, backup: %s", exc, backup)
        return Settings()


def save_settings(path: Path, settings: Settings) -> None:
    """Atomically write settings so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    payload = json.dumps(settings.model_dump(), ensure_ascii=False, indent=2)
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
