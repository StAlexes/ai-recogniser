"""Audio/video input handling for the ASR worker.

All formats except WAV are decoded by ffmpeg into the canonical 16 kHz mono
PCM16 WAV that onnx-asr expects.  ffmpeg is optional at import time: a missing
binary becomes a clear per-job error instead of preventing the core from
starting.  The LGPL ffmpeg runtime is fetched on demand by
:mod:`airec.asr.ffmpeg_runtime`.
"""

from __future__ import annotations

import logging
import os
import subprocess
import wave
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".mp3",
    ".mp4",
    ".m4a",
    ".wav",
    ".flac",
    ".ogg",
    ".opus",
    ".wmv",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
}

FFMPEG_TIMEOUT_S = 30 * 60
CREATE_NO_WINDOW = 0x08000000

# Bitrate of the compact mono MP3 served to the review player.  Speech stays
# intelligible, an hour-long recording lands around 40 MB instead of hundreds.
REVIEW_AUDIO_BITRATE = "96k"


class AudioError(RuntimeError):
    """The input cannot be converted into a readable WAV file."""


def _run_ffmpeg(command: list[str]) -> None:
    kwargs: dict[str, object] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": FFMPEG_TIMEOUT_S,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = CREATE_NO_WINDOW
    try:
        completed = subprocess.run(command, **kwargs)  # type: ignore[arg-type]
    except subprocess.TimeoutExpired as exc:
        raise AudioError(
            "ffmpeg не успел обработать файл за 30 минут. "
            "Попробуйте файл короче или проверьте, что он не повреждён."
        ) from exc
    except OSError as exc:
        raise AudioError(f"Не удалось запустить ffmpeg: {exc}") from exc

    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        tail = stderr[-600:] if stderr else "без подробностей"
        raise AudioError(f"ffmpeg не смог прочитать файл: {tail}")


def wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            if rate <= 0:
                return None
            return wav.getnframes() / float(rate)
    except (OSError, EOFError, wave.Error):
        return None


def prepare_wav(
    source: Path,
    destination: Path,
    *,
    ffmpeg: str | None,
) -> tuple[Path, float | None]:
    """Return a WAV path suitable for onnx-asr and its duration.

    For a WAV input without ffmpeg we pass the original file through: onnx-asr
    can resample it and mix channels itself.  For every other format ffmpeg is
    mandatory.
    """
    suffix = source.suffix.lower()
    if suffix == ".wav" and ffmpeg is None:
        return source, wav_duration(source)

    if ffmpeg is None:
        raise AudioError(
            "Для mp3/mp4/wmv/flac/ogg нужен ffmpeg. Приложение скачивает его "
            "автоматически при первом таком файле; проверьте подключение к сети "
            "или положите ffmpeg.exe в папку bin рядом с программой."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    _run_ffmpeg(command)
    if not destination.is_file() or destination.stat().st_size <= 44:
        raise AudioError("ffmpeg создал пустой WAV: в файле нет звуковой дорожки.")
    return destination, wav_duration(destination)


def encode_review_mp3(source: Path, destination: Path, *, ffmpeg: str | None) -> Path:
    """Encode a compact mono MP3 copy for the speaker-review player.

    The original file is often a video (hundreds of megabytes) or a container
    WebView2 cannot play at all (wmv, mkv, avi).  A mono MP3 copy loads fast
    and plays everywhere.  The bundled LGPL ffmpeg ships libmp3lame, so no
    extra runtime is required.
    """
    if ffmpeg is None:
        raise AudioError(
            "Для подготовки аудио проверки нужен ffmpeg. Приложение скачивает "
            "его автоматически при первом не-WAV файле; проверьте подключение "
            "к сети или положите ffmpeg.exe в папку bin рядом с программой."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-b:a",
        REVIEW_AUDIO_BITRATE,
        "-c:a",
        "libmp3lame",
        str(destination),
    ]
    _run_ffmpeg(command)
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise AudioError("ffmpeg не смог подготовить MP3: в файле нет звуковой дорожки.")
    return destination


def read_pcm16_mono(path: Path, *, sample_rate: int = 16_000) -> Any:
    """Read a normalised 16 kHz mono PCM16 WAV into a float32 NumPy array.

    This is the fallback path when VAD is unavailable: the caller cuts the
    array into fixed-length windows and passes each window to onnx-asr
    directly, so no temporary WAV files are needed.
    """
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - asr extras are installed
        raise AudioError("Для нарезки аудио не хватает компонентов. Переустановите приложение.") from exc

    try:
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            if rate != sample_rate or channels != 1 or width != 2:
                raise AudioError(
                    "Ожидался WAV "
                    f"{sample_rate} Гц mono PCM16, получено {rate} Гц, "
                    f"каналов {channels}, {width * 8} бит на отсчёт."
                )
            frames = wav.readframes(wav.getnframes())
    except (OSError, EOFError, wave.Error) as exc:
        raise AudioError(f"Не удалось прочитать WAV: {exc}") from exc

    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "неизвестно"
    total = round(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"
