"""Lazy GigaAM/onnx-asr service used by the background job worker."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from airec.asr.audio import AudioError, prepare_wav, read_pcm16_mono
from airec.asr.diarization import DiarizationError, diarize_segments
from airec.asr.diarization_profiles import DiarizationProfiles
from airec.asr.vad import (
    DEFAULT_MAX_SEGMENT_S,
    DEFAULT_MIN_SILENCE_MS,
    DEFAULT_SPEECH_PAD_MS,
    DEFAULT_THRESHOLD,
    DEFAULT_VAD_MODEL,
    SAMPLE_RATE,
    SHORT_AUDIO_SECONDS,
    SpeechSegment,
    VadError,
    join_segments,
    load_vad_with_fallback,
    segment_and_recognize,
)
from airec.models.manifest import find_model, load_manifest, manifest_dir

log = logging.getLogger(__name__)

# GigaAM v4 e2e CTC: the same speed class as the previous v3 e2e CTC default
# (single-pass CTC decode), with the newer Zapformer encoder — better WER for
# Russian and English at a comparable size (int8 ~250 MB).  RNN-T heads
# («максимальное качество») and Multilingual v2 (21 языков) are catalogue
# options; the settings default is the CTC variant.
DEFAULT_MODEL = "gigaam-v4-e2e-ctc"
QUANTIZATION = "int8"

# Only the Multilingual v2 models take a language hint (e.g. "ru", "ru-en",
# "auto"); v4 ru/en models ignore the kwarg, so it is not sent to them.
MULTILINGUAL_MODEL_MARKER = "multilingual-v2"

# Used only when Silero VAD cannot be loaded.  60 s is well below GigaAM's
# fixed positional limit (~200 s), so a long file still gets transcribed.
FALLBACK_WINDOW_SECONDS = 60.0

ProgressCallback = Callable[[float, str], None]
StageProgressCallback = Callable[[str, float, str], None]
CancelCallback = Callable[[], None]


class AsrError(RuntimeError):
    """Model loading or recognition failed."""


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    model_id: str
    duration_s: float | None
    elapsed_s: float
    rtf: float | None
    segments: tuple[SpeechSegment, ...] = ()


_model: Any | None = None
_model_key: tuple[str, int, str | None] | None = None
_model_lock = threading.Lock()


def _load_model(
    model_id: str,
    cpu_threads: int,
    models_dir: Path | None = None,
) -> Any:
    global _model, _model_key

    local_dir: Path | None = None
    if models_dir is not None:
        candidate = Path(models_dir) / model_id
        if (
            candidate.is_dir()
            and (candidate / "config.json").is_file()
            and any(candidate.glob("*.onnx"))
        ):
            local_dir = candidate

    key = (model_id, cpu_threads, str(local_dir) if local_dir else None)
    with _model_lock:
        if _model is not None and _model_key == key:
            return _model

        try:
            import onnx_asr
            import onnxruntime as ort
        except ImportError as exc:
            raise AsrError(
                "Компоненты распознавания не установлены. Переустановите приложение."
            ) from exc

        available = ort.get_available_providers()
        if "CPUExecutionProvider" not in available:
            raise AsrError(
                "Не удалось запустить модуль распознавания: "
                f"{', '.join(available) or 'нет провайдеров'}."
            )

        session_options = None
        if cpu_threads > 0:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = cpu_threads
            session_options.inter_op_num_threads = 1

        log.info(
            "loading ASR model %s (int8, CPU, threads=%s, local=%s)",
            model_id,
            cpu_threads or "auto",
            local_dir or "no",
        )
        try:
            load_kwargs: dict[str, Any] = {
                "quantization": QUANTIZATION,
                "providers": ["CPUExecutionProvider"],
                "sess_options": session_options,
            }
            if local_dir is not None:
                load_kwargs["path"] = local_dir
            model = onnx_asr.load_model(model_id, **load_kwargs)
        except Exception as exc:  # onnx-asr raises several unrelated types
            raise AsrError(f"Не удалось загрузить модель {model_id}: {exc}") from exc

        _model = model
        _model_key = key
        log.info("ASR model loaded: %s", model_id)
        return model


def _resolve_diarization(
    model_id: str,
    model_path: str,
    models_dir: Path | None,
) -> tuple[str | None, Path | None]:
    """Resolve the selected diarization model to (HF repo, local dir).

    Precedence: explicit local path (``custom``) → model downloaded through the
    catalogue → Hugging Face repository from the manifest.  Returns
    ``(None, None)`` when nothing is known, which makes diarization use the
    built-in default.
    """
    use_custom = model_id == "custom" or (not model_id and bool(model_path))
    if use_custom and model_path:
        candidate = Path(model_path)
        if candidate.is_dir():
            return None, candidate
        log.warning("diarization model path does not exist: %s", candidate)

    repo_id: str | None = None
    if model_id and model_id != "custom":
        entry = find_model(load_manifest(manifest_dir()), model_id)
        if entry is not None:
            repo_id = str(entry.get("repo") or "") or None

    if models_dir is not None and model_id and model_id != "custom":
        candidate = Path(models_dir) / model_id
        if candidate.is_dir() and any(candidate.glob("*.onnx")):
            return repo_id, candidate

    return repo_id, None


def _language_kwargs(model_id: str, language: str) -> dict[str, Any]:
    """Recognition kwargs carrying the language hint for Multilingual v2.

    ``language`` — код из настройки (``auto``/``ru``/``ru-en``/…); «auto» —
    режим автоопределения, совпадает с поведением по умолчанию, поэтому явно
    не передаётся.  Модели v4 (ru/en) язык не принимают — kwarg им не идёт.
    """
    if MULTILINGUAL_MODEL_MARKER in model_id and language and language != "auto":
        return {"language": language}
    return {}


def recognize_live_span(
    model: Any,
    waveform: Any,
    *,
    language_kwargs: dict[str, Any] | None = None,
) -> tuple[str, tuple[str, ...], tuple[float, ...]]:
    """Recognize one VAD-cut speech span for the live (microphone) mode.

    *waveform* is a float32 mono array at the model's sample rate.  Token
    times returned by onnx-asr are relative to the span start; the caller
    shifts them onto the session timeline.  Returns
    ``(text, tokens, relative_token_times)``.
    """
    result = model.with_timestamps().recognize(
        waveform, sample_rate=SAMPLE_RATE, **dict(language_kwargs or {})
    )
    text = (getattr(result, "text", "") or "").strip()
    tokens = tuple(getattr(result, "tokens", None) or ())
    timestamps = getattr(result, "timestamps", None) or ()
    times = (
        tuple(float(value) for value in timestamps)
        if len(timestamps) == len(tokens)
        else ()
    )
    return text, tokens, times


def _recognize_fixed_windows(
    model: Any,
    wav_path: Path,
    notify: ProgressCallback,
    *,
    window_s: float = FALLBACK_WINDOW_SECONDS,
    language_kwargs: dict[str, Any] | None = None,
) -> tuple[str, tuple[SpeechSegment, ...]]:
    """Fallback for a missing VAD model: cut the WAV into fixed windows."""
    audio = read_pcm16_mono(wav_path, sample_rate=SAMPLE_RATE)
    total = len(audio) / SAMPLE_RATE
    if total <= 0:
        return "", ()

    window = max(float(window_s), 5.0)
    texts: list[str] = []
    segments: list[SpeechSegment] = []
    offset = 0.0
    index = 0

    while offset < total:
        end = min(offset + window, total)
        index += 1
        notify(
            0.3 + 0.6 * (end / total),
            f"Распознавание сегментов: {index}",
        )
        chunk = audio[int(offset * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
        text = model.recognize(chunk, sample_rate=SAMPLE_RATE, **(language_kwargs or {}))
        cleaned = text.strip() if isinstance(text, str) else ""
        if cleaned:
            texts.append(cleaned)
            segments.append(SpeechSegment(offset, end, cleaned))
        offset = end

    return " ".join(texts).strip(), tuple(segments)


def transcribe(
    source: Path,
    *,
    model_id: str = DEFAULT_MODEL,
    cpu_threads: int = 0,
    ffmpeg: str | None = None,
    work_dir: Path,
    progress: ProgressCallback | None = None,
    stage_progress: StageProgressCallback | None = None,
    vad_enabled: bool = True,
    vad_model: str = DEFAULT_VAD_MODEL,
    vad_max_segment_s: float = DEFAULT_MAX_SEGMENT_S,
    vad_min_silence_ms: float = DEFAULT_MIN_SILENCE_MS,
    vad_speech_pad_ms: float = DEFAULT_SPEECH_PAD_MS,
    vad_threshold: float = DEFAULT_THRESHOLD,
    vad_min_speech_duration_ms: int = 250,
    asr_language: str = "auto",
    diarize_enabled: bool = False,
    diarize_threshold: float = 0.70,
    diarize_model: str = "",
    diarize_model_path: str = "",
    diarize_profile: str = "",
    profiles: DiarizationProfiles | None = None,
    models_dir: Path | None = None,
) -> TranscriptionResult:
    """Convert *source* if needed and recognise it on the CPU.

    Files longer than :data:`SHORT_AUDIO_SECONDS` are split by Silero VAD into
    speech segments, recognised one by one and glued back into one transcript.
    If VAD is disabled or unavailable, a fixed-window fallback keeps long files
    working without hitting GigaAM's positional limit.

    When *diarize_enabled* is true, recognised segments are clustered by
    speaker (Wespeaker embeddings) so each segment gets a ``speaker`` label.

    The caller is responsible for serialising calls: the model and ONNX Runtime
    session are shared, and one worker avoids memory spikes and races.
    """
    notify = progress or (lambda _value, _phase: None)
    stage_notify = stage_progress or (lambda _stage, _value, _phase: None)
    started = time.perf_counter()
    language_kwargs = _language_kwargs(model_id, asr_language)

    def recognition_progress(value: float, phase: str) -> None:
        notify(value, phase)
        # The overall bar reserves the last ~8% for diarization/saving.
        stage_notify("recognition", min(max(value / 0.92, 0.0), 0.99), phase)

    try:
        recognition_progress(0.08, "Подготовка аудио")
        work_dir.mkdir(parents=True, exist_ok=True)
        wav_path, duration = prepare_wav(
            source,
            work_dir / "normalized-16k-mono.wav",
            ffmpeg=ffmpeg,
        )

        recognition_progress(0.2, "Загрузка модели")
        model = _load_model(model_id, cpu_threads, models_dir)

        segments: tuple[SpeechSegment, ...] = ()
        used_vad = False

        if vad_enabled and (duration is None or duration > SHORT_AUDIO_SECONDS):
            recognition_progress(0.28, "Нарезка по сегментам")
            try:
                vad_adapter, vad_name = load_vad_with_fallback(
                    vad_model, cpu_threads, models_dir
                )
                if vad_name != vad_model:
                    log.warning(
                        "VAD %s unavailable, using %s for %s", vad_model, vad_name, source.name
                    )
                collected: list[SpeechSegment] = []
                for segment in segment_and_recognize(
                    model,
                    wav_path,
                    vad_adapter,
                    max_segment_s=vad_max_segment_s,
                    min_silence_ms=vad_min_silence_ms,
                    speech_pad_ms=vad_speech_pad_ms,
                    threshold=vad_threshold,
                    min_speech_duration_ms=vad_min_speech_duration_ms,
                ):
                    collected.append(segment)
                    if duration and duration > 0:
                        value = 0.32 + 0.55 * min(segment.end_s / duration, 1.0)
                    else:
                        value = 0.5
                    recognition_progress(value, f"Распознавание сегментов: {len(collected)}")
                segments = tuple(collected)
                used_vad = True
                log.info(
                    "VAD segmentation (%s): %d segments for %s",
                    vad_name,
                    len(segments),
                    source.name,
                )
            except VadError as exc:
                log.warning("VAD unavailable, using fixed windows: %s", exc)
            except Exception as exc:  # fall back instead of failing the whole job
                log.warning("VAD segmentation failed, using fixed windows: %s", exc)

        if used_vad:
            text = join_segments(segments)
        elif duration is not None and duration > FALLBACK_WINDOW_SECONDS:
            recognition_progress(0.3, "Распознавание по окнам")
            text, segments = _recognize_fixed_windows(
                model, wav_path, recognition_progress, language_kwargs=language_kwargs
            )
        else:
            recognition_progress(0.4, "Распознавание")
            tokens: list[str] = []
            times: list[float] = []
            try:
                # Keep token timestamps: the whole-file segment may span
                # several speakers, and the (independent) diarization stage
                # cuts it at the turns afterwards.
                timed = model.with_timestamps().recognize(
                    str(wav_path), channel="mean", **language_kwargs
                )
                text = timed.text
                tokens = list(timed.tokens or [])
                times = [float(value) for value in (timed.timestamps or [])]
            except AudioError:
                raise
            except Exception as exc:
                raise AsrError(f"Ошибка распознавания: {exc}") from exc

            if not isinstance(text, str):
                raise AsrError("Модель вернула неожиданный результат.")
            text = text.strip()
            if text:
                if tokens and len(tokens) == len(times):
                    segments = (
                        SpeechSegment(
                            0.0,
                            duration or 0.0,
                            text,
                            token_times=tuple(times),
                            tokens=tuple(tokens),
                        ),
                    )
                else:
                    segments = (SpeechSegment(0.0, duration or 0.0, text),)

        # Диаризация: кластеризация сегментов по спикерам (Wespeaker embeddings).
        if diarize_enabled and segments:
            notify(0.88, "Разбор по участникам")
            stage_notify("diarization", 0.08, "Загрузка модели спикеров")
            try:
                audio = read_pcm16_mono(wav_path, sample_rate=SAMPLE_RATE)
                # as_dict() omits token data (it is not persisted), but
                # diarization needs it to split segments at speaker turns.
                segment_dicts = []
                for item in segments:
                    item_dict = item.as_dict()
                    if item.token_times and item.tokens:
                        item_dict["token_times"] = list(item.token_times)
                        item_dict["tokens"] = list(item.tokens)
                    segment_dicts.append(item_dict)
                repo_id, model_path = _resolve_diarization(
                    diarize_model, diarize_model_path, models_dir
                )
                stage_notify("diarization", 0.3, "Сравнение голосов")
                diarized = diarize_segments(
                    segment_dicts,
                    audio,
                    SAMPLE_RATE,
                    cpu_threads=cpu_threads,
                    threshold=diarize_threshold,
                    model_path=model_path,
                    repo_id=repo_id,
                    profile_id=diarize_profile or None,
                    profiles=profiles,
                )
                segments = tuple(
                    SpeechSegment(
                        s["start_s"],
                        s["end_s"],
                        s["text"],
                        speaker=s.get("speaker"),
                        token_times=s.get("token_times"),
                        tokens=s.get("tokens"),
                    )
                    for s in diarized
                )
                log.info(
                    "Diarization: %d segments, %d speakers",
                    len(segments),
                    len({s.speaker for s in segments if s.speaker}),
                )
                stage_notify("diarization", 1.0, "Готово")
            except DiarizationError as exc:
                log.warning("Diarization unavailable: %s", exc)
                stage_notify("diarization", 1.0, f"Ошибка: {exc}")

        elapsed = max(time.perf_counter() - started, 0.001)
        rtf = duration / elapsed if duration and duration > 0 else None
        recognition_progress(0.92, "Сохранение результата")
        stage_notify("recognition", 1.0, "Готово")
        # token_times/tokens stay on the segments: they are an internal
        # channel to the independent diarization stage (which cuts segments
        # at speaker turns) and are stripped from API responses by the
        # manager's detail().
        return TranscriptionResult(
            text=text.strip(),
            model_id=model_id,
            duration_s=duration,
            elapsed_s=elapsed,
            rtf=rtf,
            segments=segments,
        )
    except AudioError as exc:
        raise AsrError(str(exc)) from exc


def diarize_transcription(
    source: Path,
    segments: list[SpeechSegment] | list[dict[str, Any]],
    *,
    cpu_threads: int = 0,
    ffmpeg: str | None = None,
    work_dir: Path,
    stage_progress: StageProgressCallback | None = None,
    cancel: CancelCallback | None = None,
    diarize_threshold: float = 0.70,
    diarize_model: str = "",
    diarize_model_path: str = "",
    diarize_profile: str = "",
    profiles: DiarizationProfiles | None = None,
    models_dir: Path | None = None,
) -> tuple[SpeechSegment, ...]:
    """Run only the diarization stage for already recognised *segments*.

    The source file is normalised again to 16 kHz mono because the temporary
    WAV from the recognition worker may already have been cleaned up.  The
    function is intentionally independent from :func:`transcribe`, so the UI
    can restart diarization without repeating recognition.

    *profiles*/*diarize_profile* — набор групп гиперпараметров и активная
    группа (см. :mod:`airec.asr.diarization_profiles`).
    """
    if not segments:
        return ()

    notify = stage_progress or (lambda _stage, _value, _phase: None)

    def check_cancel() -> None:
        if cancel is not None:
            cancel()

    def progress(value: float, phase: str) -> None:
        check_cancel()
        notify("diarization", max(0.0, min(value, 1.0)), phase)

    check_cancel()
    progress(0.02, "Подготовка аудио")
    work_dir.mkdir(parents=True, exist_ok=True)
    wav_path, _duration = prepare_wav(
        source,
        work_dir / "normalized-16k-mono.wav",
        ffmpeg=ffmpeg,
    )
    check_cancel()
    progress(0.08, "Чтение аудио")
    audio = read_pcm16_mono(wav_path, sample_rate=SAMPLE_RATE)
    segment_dicts = [
        segment.as_dict() if isinstance(segment, SpeechSegment) else dict(segment)
        for segment in segments
    ]
    # Перезапуск — переразметка с нуля: метки прошлого прогона хранятся в
    # job.segments.  У live-задач у сегментов нет токенов, поэтому
    # _split_at_speaker_turns их не режет, и в голосовании
    # (segment.get("speaker") or best_label) старая метка побеждала свежие
    # регионы: перезапуск воспроизводил прежнюю разметку и не давал
    # кластеризации исправить ошибку.
    for item in segment_dicts:
        item["speaker"] = None
    repo_id, model_path = _resolve_diarization(
        diarize_model, diarize_model_path, models_dir
    )
    check_cancel()
    diarized = diarize_segments(
        segment_dicts,
        audio,
        SAMPLE_RATE,
        cpu_threads=cpu_threads,
        threshold=diarize_threshold,
        model_path=model_path,
        repo_id=repo_id,
        profile_id=diarize_profile or None,
        profiles=profiles,
        cancel=check_cancel,
        progress=progress,
    )
    progress(1.0, "Готово")
    return tuple(
        SpeechSegment(
            item["start_s"],
            item["end_s"],
            item["text"],
            speaker=item.get("speaker"),
            # Токены проходят насквозь: менеджер хранит их в job.segments,
            # и повторный запуск диаризации снова режет сегменты по спикерам.
            token_times=tuple(item["token_times"]) if item.get("token_times") else None,
            tokens=tuple(item["tokens"]) if item.get("tokens") else None,
        )
        for item in diarized
    )
