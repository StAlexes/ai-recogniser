"""LLM endpoints: summarise and ask over transcription jobs."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from airec.asr.manager import JobManager
from airec.core.config import Settings
from airec.glossary.store import GlossarySourceError
from airec.llm.providers import LLMError, create_provider
from airec.llm.runtime import ensure_runtime, find_llama_server
from airec.llm.summary import Summarizer, _glossary_budget

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/llm", tags=["llm"])

# Provider is created lazily per request (llama-server child process is
# spawned on first use).  Kept on app.state so it persists across requests.
PROVIDER_STATE_KEY = "llm_provider"


def _manager(request: Request) -> JobManager:
    return request.app.state.jobs


def _app_of(target: Any) -> Any:
    """Accept either a FastAPI Request or the application itself."""
    return getattr(target, "app", target)


def _resolve_llm_model(target: Any, settings: Settings) -> str:
    """Resolve a GGUF name from Settings to the real file in ``models/``."""
    models_dir = Path(_app_of(target).state.paths.models)
    value = (settings.llm_model or "").strip()
    if value and value != "auto":
        candidate = Path(value)
        if candidate.is_file():
            return str(candidate)
        if not candidate.is_absolute():
            direct = models_dir / value
            if direct.is_file():
                return str(direct)
            matches = sorted(models_dir.rglob(value))
            if matches:
                return str(matches[0])
        return value

    matches = sorted(models_dir.rglob("*.gguf"))
    if matches:
        return str(matches[0])
    return ""


def _provider_binary(app: Any, settings: Settings) -> Path | None:
    """Explicit llama-server path from settings, or the app's bin folder."""
    if settings.llm_server_path.strip():
        return Path(settings.llm_server_path).expanduser()
    return Path(app.state.paths.bin)


def _external_extra_body(settings: Settings) -> dict[str, Any]:
    """Доп. параметры запроса (варианты модели) из настроек — JSON-объект."""
    text = settings.external_llm_extra_body.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(
            f"Доп. параметры запроса — не JSON: {exc}. Пример: "
            '{"reasoning_effort": "low"}'
        ) from exc
    if not isinstance(parsed, dict):
        raise LLMError(
            "Доп. параметры запроса должны быть JSON-объектом, например "
            '{"reasoning_effort": "low"}'
        )
    return parsed


def _provider(target: Any, settings: Settings) -> Any:
    app = _app_of(target)
    kind = settings.llm_provider
    local_model = (
        _resolve_llm_model(app, settings)
        if kind == "llamacpp-local"
        else settings.llm_model
    )
    device = settings.llm_device if kind == "llamacpp-local" else "cpu"
    extra_body = _external_extra_body(settings) if kind == "external" else {}
    signature = (
        kind,
        local_model,
        settings.external_llm_base_url,
        settings.external_llm_api_key,
        settings.external_llm_extra_body,
        settings.external_llm_timeout_s,
        settings.llm_server_path,
        settings.llm_ctx_size,
        settings.llm_threads,
        device,
        settings.llm_gpu_device,
        settings.llm_gpu_layers,
    )
    cached = getattr(app.state, PROVIDER_STATE_KEY, None)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == signature:
        return cached[1]
    if cached is not None:
        old = cached[1] if isinstance(cached, tuple) else cached
        close = getattr(old, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover - best effort cleanup
                log.debug("cannot close previous LLM provider", exc_info=True)
    provider = create_provider(
        kind=kind,
        model=local_model,
        base_url=settings.external_llm_base_url,
        api_key=settings.external_llm_api_key or None,
        ctx_size=settings.llm_ctx_size,
        threads=settings.llm_threads,
        binary=_provider_binary(app, settings) if kind == "llamacpp-local" else None,
        device=device,
        gpu_device=settings.llm_gpu_device,
        gpu_layers=settings.llm_gpu_layers,
        timeout_s=settings.external_llm_timeout_s,
        extra_body=extra_body,
    )
    setattr(app.state, PROVIDER_STATE_KEY, (signature, provider))
    return provider


def _warn_provider_model_mismatch(settings: Settings) -> None:
    """Log a hint when ollama/external gets a local GGUF filename.

    Первопричина 404 «model not found» в логах: пользователь выбирает
    провайдера ollama, а в ``llm_model`` остаётся имя скачанного GGUF-файла
    (например ``T-lite-it-2.1-Q4_K_M.gguf``).  Ollama ждёт имя установленной
    модели (``ollama list``), а GGUF-файлы — это провайдер llamacpp-local.
    """
    kind = settings.llm_provider
    if kind in {"ollama", "openai-compatible", "external"}:
        model = (settings.llm_model or "").strip()
        if model.lower().endswith(".gguf"):
            log.warning(
                "провайдер %s получил имя GGUF-файла %r: ollama ждёт имя модели "
                "из `ollama list`, а GGUF-файлы предназначены для провайдера "
                "llamacpp-local (менеджер моделей)",
                kind,
                model,
            )


def _effective_ctx_size(provider: Any, settings: Any) -> int:
    """Контекст для нарезки блоков саммари: метаданные сервера важнее настройки.

    Раньше выгруженные модели отдавали пустые метаданные, и клиент доверял
    ручной настройке «Размер контекста» — у внешнего сервера она легко
    отставала от реальности (qwen4-35b-ru: настройка 4096, сервер 131072).
    Теперь llama-swap всегда заполняет context_length в /v1/models —
    перечитываем при каждом запуске саммари; настройка остаётся запасным
    путём, если сервер ничего не сообщил.
    """
    ctx_size = settings.llm_ctx_size
    detect = getattr(provider, "detect_context_length", None)
    if callable(detect):
        detected = detect()
        if detected and detected != ctx_size:
            log.info(
                "контекст модели %s по метаданным сервера: %d (настройка: %d)",
                settings.llm_model,
                detected,
                ctx_size,
            )
            return detected
    return ctx_size


def _summarize_text(
    target: Any,
    text: str,
    progress: Any,
    glossary_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the summarizer for *text* using the configured LLM provider.

    *glossary_snapshot* — снимок словаря терминов, приготовленный менеджером
    на момент старта этапа (``{"source", "label", "entries"}``).  ``None``
    означает запуск в обход менеджера: справочник не передаётся.
    """
    app = _app_of(target)
    settings = app.state.settings
    kind = settings.llm_provider
    if kind == "llamacpp-local" and not _resolve_llm_model(app, settings):
        raise LLMError(
            "Модель для саммари не скачана. Откройте менеджер моделей, "
            "скачайте модель и выберите её в настройках."
        )
    if kind in {"external", "ollama"}:
        model = (settings.llm_model or "").strip()
        if model in {"", "auto"}:
            raise LLMError(
                "Для внешнего сервера укажите модель в настройках — имя из "
                "списка сервера (например bonsai-2.5:27b-mtp). Кнопка "
                "«Проверить» покажет доступные модели."
            )
    _warn_provider_model_mismatch(settings)
    provider = _provider(app, settings)
    entries = (glossary_snapshot or {}).get("entries") or []
    summarizer = Summarizer(
        provider, instructions=settings.summary_prompt, glossary=entries
    )
    result = summarizer.summarize(
        text, progress=progress, ctx_size=_effective_ctx_size(provider, settings)
    )
    info = result.get("_glossary")
    if isinstance(info, dict) and glossary_snapshot is not None:
        info["source"] = glossary_snapshot.get("source", "none")
        info["label"] = glossary_snapshot.get("label", "Без словаря")
    return result


def _glossary_snapshot_fallback(app: Any, job: Any) -> dict[str, Any]:
    """Снимок словаря без подготовленного менеджером (внеплановый запуск).

    Обычный путь: ``_start_summary`` строит снимок на момент постановки
    этапа и отдаёт его раннеру через ``take_summary_glossary``.  Здесь —
    запасной вариант для прямого вызова раннера.
    """
    settings = app.state.settings
    source = (job.summary_glossary or settings.summary_glossary or "none").strip()
    store = app.state.jobs.glossary
    try:
        return {
            "source": source,
            "label": store.label_for(source),
            "entries": store.snapshot(source),
        }
    except GlossarySourceError as exc:
        raise LLMError(str(exc)) from exc


def make_summary_runner(app: Any) -> Any:
    """Build the callback used by the job manager for automatic summaries."""

    def runner(job_id: str, progress: Any) -> dict[str, Any]:
        manager: JobManager = app.state.jobs
        job = manager.get(job_id)
        if job is None:
            raise ValueError("Транскрипт пуст.")
        # Диаризованный текст информативнее для саммари, чем сплошной
        # транскрипт: реплики подписаны спикерами, а после проверки — их
        # именами из отчёта (имена вшиты в text_speakers при сохранении).
        text = job.text_speakers.strip() or job.text
        if not text.strip():
            raise ValueError("Транскрипт пуст.")
        snapshot = manager.take_summary_glossary(job_id) or _glossary_snapshot_fallback(
            app, job
        )
        settings = app.state.settings
        kind = settings.llm_provider
        if kind == "llamacpp-local":
            custom = settings.llm_server_path.strip() or None
            device = settings.llm_device
            if find_llama_server(app.state.paths, custom=custom, device=device) is None:
                # The runtime is a one-time download.  Doing it inside
                # the summary worker keeps the HTTP request short and gives the
                # stage a real progress bar instead of a silent 30-second pause.
                def install_progress(value: float, phase: str) -> None:
                    progress(0.02 + 0.2 * max(0.0, min(value, 1.0)), phase)

                ensure_runtime(app.state.paths, progress=install_progress, device=device)

            def summary_progress(value: float, phase: str) -> None:
                progress(0.22 + 0.78 * max(0.0, min(value, 1.0)), phase)

            return _summarize_text(
                app, text, summary_progress, glossary_snapshot=snapshot
            )
        return _summarize_text(app, text, progress, glossary_snapshot=snapshot)

    return runner


@router.get("/providers")
def list_providers(request: Request) -> dict[str, Any]:
    """Available LLM providers and their health."""
    s = request.app.state.settings
    kind = s.llm_provider
    local_model = (
        _resolve_llm_model(request, s) if kind == "llamacpp-local" else s.llm_model
    )
    provider = create_provider(
        kind=kind,
        model=local_model,
        base_url=s.external_llm_base_url,
        api_key=s.external_llm_api_key or None,
        binary=(
            _provider_binary(request.app, s) if kind == "llamacpp-local" else None
        ),
    )
    try:
        health = provider.health()
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover - best effort cleanup
                log.debug("cannot close probe provider", exc_info=True)
    return {"active": kind, "health": health}


@router.get("/external-models")
def check_external_models(request: Request) -> dict[str, Any]:
    """Проверка доступа к внешнему LLM-серверу и список его моделей.

    Кнопка «Проверить доступ» в настройках: опрашивает ``/v1/models``
    сервера (например vLLM на домашней машине через TailScale) и возвращает
    либо список id моделей, либо понятную ошибку.
    """
    settings = request.app.state.settings
    kind = settings.llm_provider
    if kind not in {"external", "ollama"}:
        return {
            "ok": False,
            "error": "Выбран локальный провайдер — проверять доступ нечего.",
        }
    provider = create_provider(
        kind=kind,
        model=settings.llm_model or "auto",
        base_url=settings.external_llm_base_url,
        api_key=settings.external_llm_api_key or None,
        timeout_s=settings.external_llm_timeout_s,
    )
    try:
        health = provider.health()
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover - best effort cleanup
                log.debug("cannot close probe provider", exc_info=True)
    base_url = health.get("base_url")
    if health.get("available"):
        return {
            "ok": True,
            "base_url": base_url,
            "models": health.get("models", []),
        }
    return {
        "ok": False,
        "base_url": base_url,
        "error": health.get("error") or "Сервер недоступен.",
    }


@router.get("/devices")
def list_devices(request: Request) -> dict[str, Any]:
    """Vulkan-адаптеры машины для GPU-саммари.

    Опрашивает установленный llama-server (``--list-devices``).  Если runtime
    ещё не установлен или Vulkan недоступен, возвращается пустой список —
    UI в таком случае показывает только вариант «Авто».
    """
    settings = request.app.state.settings
    custom = settings.llm_server_path.strip() or None
    paths = request.app.state.paths
    server = find_llama_server(paths, custom=custom, device="vulkan")
    if server is None:
        # CPU-сборка тоже вызывается: в её --list-devices нет строк Vulkan,
        # парсер вернёт пустой список — честный ответ «адаптеров не видно».
        server = find_llama_server(paths, custom=custom, device="cpu")
    devices: list[dict[str, Any]] = []
    if server is not None:
        try:
            completed = subprocess.run(
                [str(server), "--list-devices"],
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=0x08000000 if os.name == "nt" else 0,
                check=False,
            )
            for line in (completed.stdout or "").splitlines():
                # Формат: "  Vulkan0: AMD Radeon 780M Graphics (16286 MiB, 15472 MiB free)"
                if ":" not in line or not line.strip().lower().startswith("vulkan"):
                    continue
                head, _, rest = line.partition(":")
                name = rest.strip()
                memory = ""
                if "(" in name and name.endswith(")"):
                    name, _, memory = name.partition("(")
                    memory = memory.rstrip(")").strip()
                devices.append(
                    {
                        "id": head.strip(),
                        "name": name.strip(),
                        "memory": memory,
                    }
                )
        except (OSError, subprocess.SubprocessError):
            log.debug("cannot list llama-server devices", exc_info=True)
    return {"devices": devices}


@router.post("/summarize/{job_id}", status_code=202)
def summarize_job(request: Request, job_id: str) -> dict[str, Any]:
    """Start summary generation in the background.

    The UI polls the job; keeping the request short lets the user stop or
    restart the summary stage while llama.cpp is working.
    """
    manager = _manager(request)
    try:
        job = manager.start_stage(job_id, "summary")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Задача не найдена.") from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"job_id": job_id, "status": "running", "job": job.detail()}


@router.post("/ask/{job_id}")
def ask_job(request: Request, job_id: str, question: str) -> dict[str, Any]:
    """Answer a question about a finished transcription job."""
    manager = _manager(request)
    job = manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена.")
    if job.status != "done":
        raise HTTPException(status_code=409, detail="Задача ещё не завершена.")
    if not job.text:
        raise HTTPException(status_code=409, detail="Транскрипт пуст.")

    settings = request.app.state.settings
    try:
        provider = _provider(request, settings)
        summarizer = Summarizer(provider)
        answer = summarizer.ask(question, context=job.text)
        return {"job_id": job_id, "question": question, "answer": answer}
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/summarize-preview")
def summarize_preview(request: Request) -> dict[str, Any]:
    """Инструкция, которая уйдёт в модель при следующем саммари.

    Возвращает собранный промпт (системный + пользовательский) для проверки
    кастомного промпта из настроек без запуска LLM.  При кастомном промпте
    JSON-схема не применяется: модель отвечает свободным текстом.  Промпт
    включает и блок справочника терминов (выбранный в настройках вариант
    словаря; если он не помещается в бюджет — как при отборе, по совпадению).
    """
    settings = request.app.state.settings
    from airec.glossary.select import render_glossary_block, select_entries
    from airec.llm.providers import _summary_messages, estimate_tokens

    source = (settings.summary_glossary or "none").strip()
    glossary_report: dict[str, Any] = {"source": source, "total": 0, "passed": 0}
    try:
        entries = request.app.state.jobs.glossary.snapshot(source)
        glossary_report["label"] = request.app.state.jobs.glossary.label_for(source)
    except GlossarySourceError as exc:
        # Предпросмотр не должен падать из-за удалённого комплекта —
        # показываем причину, промпт собираем без справочника.
        glossary_report["label"] = None
        glossary_report["error"] = str(exc)
        entries = []
    glossary_block = ""
    if entries:
        glossary_report["total"] = len(entries)
        if estimate_tokens(render_glossary_block(entries)) > _glossary_budget(
            settings.llm_ctx_size
        ):
            selected = select_entries(
                entries, "…текст задачи…", budget_tokens=_glossary_budget(
                    settings.llm_ctx_size
                )
            )
            glossary_report["passed"] = len(selected)
            glossary_report["partial"] = len(selected) < len(entries)
            glossary_block = render_glossary_block(selected)
        else:
            glossary_report["passed"] = len(entries)
            glossary_block = render_glossary_block(entries)
    custom = bool(settings.summary_prompt.strip())
    messages = _summary_messages(
        "…текст задачи…", instructions=settings.summary_prompt, glossary=glossary_block
    )
    return {
        "custom_prompt": settings.summary_prompt,
        "uses_custom_prompt": custom,
        "messages": messages,
        "schema_is_fixed": not custom,
        "glossary": glossary_report,
    }
