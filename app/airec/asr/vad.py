"""VAD segmentation for long recordings.

Long files cannot be passed to GigaAM in one piece: the exported ONNX graph has
a fixed positional limit (~400 s for v4, ~200 s for v3), so recordings are cut
into speech regions, recognised one by one and glued back into one transcript.

The default voice activity detector is the GigaAM VAD (the same model the
GigaAM v4 pipeline itself uses; MIT, ~8 MB, available as ``gigaam-vad`` in
onnx-asr 0.13+).  When it cannot be loaded the loader falls back to the
previous Silero VAD v5, and if that fails too the caller cuts fixed windows so
long files still work offline.

The VAD model is downloaded from Hugging Face on first use and cached
afterwards, exactly like the GigaAM weights.  A copy installed through the
model catalogue (``data/models/<id>``) is preferred when present.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000

#: Files at or below this duration are recognised in one pass, without VAD.
SHORT_AUDIO_SECONDS = 30.0

DEFAULT_MAX_SEGMENT_S = 30.0
DEFAULT_MIN_SILENCE_MS = 300.0
DEFAULT_SPEECH_PAD_MS = 100.0
DEFAULT_THRESHOLD = 0.5
DEFAULT_BATCH_SIZE = 4

#: Default voice activity detector (GigaAM VAD, MIT, ~8 MB).
DEFAULT_VAD_MODEL = "gigaam-vad"
#: Loaded when the preferred VAD model is unavailable.
FALLBACK_VAD_MODEL = "silero"

_vad: Any | None = None
_vad_key: tuple[str, int, str] | None = None
_vad_lock = threading.Lock()


class VadError(RuntimeError):
    """The VAD model could not be loaded."""


@dataclass(frozen=True)
class SpeechSegment:
    """One recognised speech region with its position in the source audio."""

    start_s: float
    """Segment start time."""
    end_s: float
    """Segment end time."""
    text: str
    """Segment recognized text."""
    speaker: str | None = None
    """Optional speaker label (e.g. «Спикер 1») after diarization."""
    token_times: tuple[float, ...] | None = None
    """Absolute token start times, seconds (recognition only, not persisted)."""
    tokens: tuple[str, ...] | None = None
    """Token texts aligned with :attr:`token_times` (recognition only)."""

    def as_dict(self) -> dict[str, float | str | None]:
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "text": self.text,
            "speaker": self.speaker,
        }


def _local_vad_dir(name: str, models_dir: Path | None) -> Path | None:
    """Catalogue folder with the VAD model, when it exists and looks complete."""
    if models_dir is None:
        return None
    candidate = Path(models_dir) / name
    if candidate.is_dir() and (candidate / "config.json").is_file() and any(
        candidate.glob("*.onnx")
    ):
        return candidate
    return None


def load_vad(
    model_name: str = DEFAULT_VAD_MODEL,
    cpu_threads: int = 0,
    models_dir: Path | None = None,
) -> Any:
    """Load and cache a VAD ONNX session (*gigaam-vad* or *silero*).

    A copy installed through the model catalogue (``models_dir/<name>``) is
    used when present; otherwise onnx-asr resolves the model through its own
    Hugging Face cache, downloading it on first use.  The model is small and
    shares the same ONNX Runtime as ASR, so it is kept for the lifetime of the
    process.  ``cpu_threads=0`` lets ONNX Runtime pick the thread count.
    """
    global _vad, _vad_key

    local_dir = _local_vad_dir(model_name, models_dir)
    key = (model_name, cpu_threads, str(local_dir or ""))
    with _vad_lock:
        if _vad is not None and _vad_key == key:
            return _vad

        try:
            import onnx_asr
            import onnxruntime as ort
        except ImportError as exc:
            raise VadError(
                "Компоненты определения речи не установлены. Переустановите приложение."
            ) from exc

        if "CPUExecutionProvider" not in ort.get_available_providers():
            raise VadError("Не удалось запустить модуль определения речи.")

        session_options = None
        if cpu_threads > 0:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = cpu_threads
            session_options.inter_op_num_threads = 1

        load_kwargs: dict[str, Any] = {
            "providers": ["CPUExecutionProvider"],
            "sess_options": session_options,
        }
        if local_dir is not None:
            load_kwargs["path"] = local_dir

        log.info(
            "loading %s VAD (CPU, threads=%s, local=%s)",
            model_name,
            cpu_threads or "auto",
            local_dir or "no",
        )
        try:
            vad = onnx_asr.load_vad(model_name, **load_kwargs)
        except Exception as exc:  # download/read/init errors from onnx-asr
            if local_dir is None:
                raise VadError(f"Не удалось загрузить модель определения речи: {exc}") from exc
            log.warning("local VAD copy %s unusable (%s); trying Hugging Face", local_dir, exc)
            try:
                vad = onnx_asr.load_vad(model_name, providers=load_kwargs["providers"], sess_options=session_options)
            except Exception as hf_exc:
                raise VadError(
                    f"Не удалось загрузить модель определения речи: {hf_exc}"
                ) from hf_exc

        _vad = vad
        _vad_key = key
        log.info("VAD loaded: %s", model_name)
        return _vad


def load_vad_with_fallback(
    preferred: str,
    cpu_threads: int = 0,
    models_dir: Path | None = None,
) -> tuple[Any, str]:
    """Load the preferred VAD, falling back to Silero when it is unavailable.

    Returns ``(adapter, model_name)`` where *model_name* is the model that was
    actually loaded — the UI can mention the substitution.  Raises
    :class:`VadError` when even the fallback cannot be loaded.
    """
    try:
        return load_vad(preferred, cpu_threads, models_dir), preferred
    except VadError as exc:
        if preferred == FALLBACK_VAD_MODEL:
            raise
        log.warning("VAD %s unavailable (%s); falling back to %s", preferred, exc, FALLBACK_VAD_MODEL)
        return load_vad(FALLBACK_VAD_MODEL, cpu_threads, models_dir), FALLBACK_VAD_MODEL


def segment_and_recognize(
    model: Any,
    wav_path: Path,
    vad: Any,
    *,
    max_segment_s: float = DEFAULT_MAX_SEGMENT_S,
    min_silence_ms: float = DEFAULT_MIN_SILENCE_MS,
    speech_pad_ms: float = DEFAULT_SPEECH_PAD_MS,
    threshold: float = DEFAULT_THRESHOLD,
    min_speech_duration_ms: int = 250,
) -> Iterator[SpeechSegment]:
    """Yield recognised speech regions of *wav_path* with token timestamps.

    ``onnx-asr`` runs the loaded *vad* adapter, cuts the recording into speech
    regions and recognises each one in small batches.  Segments are capped at
    ``max_segment_s`` and split at pauses of at least ``min_silence_ms``.
    Empty segments are skipped.

    ``threshold`` — порог вероятности речи, ``min_speech_duration_ms`` —
    минимальная длительность речевого куска (значение выше 200 мс отсекает
    короткие русские «да/ага/так»); both come from the calibrated VAD block of
    the diarization profiles file when it is present.

    Token timestamps are relative to the segment start (onnx-asr behaviour),
    so they are shifted to absolute time here: diarization uses them to cut a
    VAD segment at speaker turns.
    """
    adapter = model.with_vad(
        vad,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        max_speech_duration_s=max_segment_s,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
    ).with_timestamps()

    for result in adapter.recognize(
        str(wav_path), channel="mean", batch_size=DEFAULT_BATCH_SIZE
    ):
        text = (getattr(result, "text", "") or "").strip()
        if not text:
            continue
        start = float(result.start)
        timestamps = getattr(result, "timestamps", None)
        tokens = getattr(result, "tokens", None)
        # onnx-asr returns token times relative to the segment start.
        abs_times = (
            [start + float(value) for value in timestamps]
            if timestamps and tokens and len(timestamps) == len(tokens)
            else None
        )
        if abs_times is None or not abs_times:
            yield SpeechSegment(start_s=start, end_s=float(result.end), text=text)
            continue
        yield SpeechSegment(
            start_s=start,
            end_s=float(result.end),
            text=text,
            token_times=tuple(abs_times),
            tokens=tuple(tokens),
        )


def join_segments(segments: Iterable[SpeechSegment]) -> str:
    """Glue segment texts into one transcript, keeping punctuation as-is."""
    parts = [segment.text.strip() for segment in segments if segment.text.strip()]
    return " ".join(parts).strip()
