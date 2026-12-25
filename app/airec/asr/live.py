"""Распознавание с микрофона в реальном времени (live-сессии).

Микрофон читается в ядре через ``sounddevice`` (PortAudio): поток 16 кГц моно
float32 складывается в буфер сессии, а фоновый поток раз в ~0.4 с прогоняет
VAD-адаптер (та же модель, что и в очереди задач) по непрорезанному «хвосту»
и распознаёт закрывшиеся речевые отрезки тем же ONNX-движком. Стримингового
режима у ONNX-портов GigaAM нет (ADR-001), поэтому «реальное время» — это
короткие отрезки по паузам, склеиваемые в живой текст.

На паузе звук не пишется — в записи нет пауз, таймлайны сегментов непрерывны.
При остановке сессия досыпает тишину, чтобы VAD закрыл последний отрезок,
дожидается финализации и отдаёт WAV-запись, сегменты с таймстемпами и текст;
из них слой API создаёт обычную задачу очереди (``JobManager.create_live_job``).
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
import wave
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from airec.asr import service
from airec.asr.vad import (
    DEFAULT_MAX_SEGMENT_S,
    SpeechSegment,
    VadError,
    load_vad_with_fallback,
)

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
#: Как часто фоновый поток проверяет буфер на закрывшиеся отрезки.
TICK_SECONDS = 0.4
#: Глубина «хвоста», который VAD перепроверяет на каждом тике (сек).
TAIL_KEEP_SECONDS = 60.0
#: Нахлест окна анализа, чтобы не потерять стык отрезков (сек).
ANALYZE_OVERLAP_SECONDS = 0.05
#: Тишина, досыпаемая при остановке, чтобы VAD закрыл последний отрезок.
SILENCE_TAIL_SECONDS = 0.6
#: Отрезок, «закрытый» краем окна анализа (аудио ещё пишется), узнаётся по
#: тому, что его конец упёрся в конец накопленного аудио; такой откладываем
#: до следующего тика — иначе хвост фразы навсегда отрезается.
EDGE_EPSILON_SECONDS = 1e-3

LiveSettingsProvider = Callable[[], Any]
VadOverridesProvider = Callable[[], tuple[float, int, float, int]]


class LiveError(RuntimeError):
    """Сессия реального времени не смогла стартовать или продолжаться."""


@dataclass
class _Session:
    """Активная live-сессия: буфер аудио, сегменты и состояние."""

    id: str
    model_id: str
    cpu_threads: int
    language_kwargs: dict[str, Any]
    vad: Any
    vad_name: str
    threshold: float
    min_speech_ms: int
    min_silence_ms: float
    speech_pad_ms: float
    max_segment_s: float
    started_at: str
    status: str = "recording"
    chunks: deque[np.ndarray] = field(default_factory=deque)
    length_samples: int = 0
    #: Реально захваченное аудио (без тишины финализации) в отсчётах.
    real_samples: int = 0
    #: Конец уже принятых (распознанных) отрезков, в секундах таймлайна.
    next_span_start: float = 0.0
    segments: list[SpeechSegment] = field(default_factory=list)
    #: Суммарное время вычислений (VAD + распознавание) для честного RTF.
    compute_seconds: float = 0.0
    last_error: str | None = None
    #: События управления фоновым потоком.
    stop_requested: bool = False
    stopped: threading.Event = field(default_factory=threading.Event)

    @property
    def duration_s(self) -> float:
        return self.length_samples / SAMPLE_RATE

    @property
    def text(self) -> str:
        parts = [segment.text.strip() for segment in self.segments if segment.text.strip()]
        return " ".join(parts).strip()


class LiveSessionManager:
    """Одна активная сессия распознавания с микрофона на процесс ядра.

    ``start()`` открывает входной поток PortAudio и запускает фоновый поток,
    который нарезает буфер по паузам и распознаёт отрезки. ``stop()`` ждёт
    финализации и возвращает запись (WAV), сегменты и текст — из них слой API
    создаёт задачу очереди. Пауза просто перестаёт принимать звук.
    """

    def __init__(
        self,
        settings_provider: LiveSettingsProvider,
        vad_overrides: VadOverridesProvider,
        *,
        temp_dir: Path,
        models_dir: Path | None = None,
        stream_factory: Callable[[Callable[[np.ndarray, int], None]], Any] | None = None,
    ) -> None:
        self._settings_provider = settings_provider
        self._vad_overrides = vad_overrides
        self._temp_dir = temp_dir
        self._models_dir = models_dir
        self._stream_factory = stream_factory or self._open_stream
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._session: _Session | None = None
        self._worker: threading.Thread | None = None
        self._wake = threading.Event()
        self._last_job_id: str | None = None

    # ------------------------------------------------------------------ #
    # Управление сессией
    # ------------------------------------------------------------------ #
    def start(self) -> dict[str, Any]:
        settings = self._settings_provider()
        with self._start_lock:
            with self._lock:
                if self._session is not None:
                    raise LiveError("Сессия распознавания уже запущена.")
            threshold, min_speech_ms, min_silence_ms, speech_pad_ms = self._vad_overrides()
            try:
                vad, vad_name = load_vad_with_fallback(
                    settings.vad_model, settings.cpu_threads, self._models_dir
                )
            except VadError as exc:
                raise LiveError(f"Не удалось загрузить модель определения речи: {exc}") from exc
            session = _Session(
                id=f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}",
                model_id=settings.asr_model,
                cpu_threads=settings.cpu_threads,
                language_kwargs=service._language_kwargs(
                    settings.asr_model, settings.asr_language
                ),
                vad=vad,
                vad_name=vad_name,
                threshold=threshold,
                min_speech_ms=min_speech_ms,
                min_silence_ms=min_silence_ms,
                speech_pad_ms=speech_pad_ms,
                max_segment_s=DEFAULT_MAX_SEGMENT_S,
                started_at=datetime.now(UTC).isoformat(),
            )
            stream = self._stream_factory(self._make_callback(session))
            with self._lock:
                self._session = session
                self._last_job_id = None
        self._worker = threading.Thread(
            target=self._process_loop,
            args=(session, stream),
            daemon=True,
            name=f"live-{session.id}",
        )
        self._worker.start()
        log.info(
            "live session started: id=%s model=%s vad=%s",
            session.id,
            session.model_id,
            vad_name,
        )
        return self.state()

    @staticmethod
    def _open_stream(callback: Callable[[np.ndarray, int], None]) -> Any:
        try:
            import sounddevice
        except ImportError as exc:  # pragma: no cover - зависит от сборки
            raise LiveError(f"Компонент захвата звука не установлен: {exc}") from exc
        try:
            stream = sounddevice.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=lambda indata, frames, _time, _status: callback(indata[:, 0], frames),
            )
            stream.start()
        except Exception as exc:
            raise LiveError(f"Не удалось открыть микрофон: {exc}") from exc
        return stream

    def _make_callback(self, session: _Session) -> Callable[[np.ndarray, int], None]:
        def callback(chunk: np.ndarray, _frames: int) -> None:
            with self._lock:
                # stop_requested проверяем под тем же замком, что и финальную
                # досыпку тишины: тогда «живой» звук не может попасть после
                # тишины и сломать закрытие последнего отрезка.
                active = (
                    self._session is session
                    and session.status == "recording"
                    and not session.stop_requested
                )
                if active and chunk.size:
                    session.chunks.append(np.array(chunk, dtype=np.float32, copy=True))
                    session.length_samples += chunk.size
                    session.real_samples += chunk.size

        return callback

    def pause(self) -> dict[str, Any]:
        with self._lock:
            session = self._session
            if session is None or session.status != "recording":
                raise LiveError("Нет активной записи для паузы.")
            session.status = "paused"
        return self.state()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            session = self._session
            if session is None or session.status != "paused":
                raise LiveError("Нет поставленной на паузу записи.")
            session.status = "recording"
        return self.state()

    def stop(self) -> tuple[dict[str, Any], Path | None, list[SpeechSegment]]:
        """Финализировать сессию.

        Возвращает ``(состояние, путь к WAV-записи или None, сегменты)``.
        Запись и сегменты включают досыпанную тишину и хвост, распознанный
        при финализации; после вызова активной сессии больше нет.
        """
        with self._lock:
            session = self._session
            if session is None:
                raise LiveError("Нет активной сессии.")
            session.stop_requested = True
            self._wake.set()
        if not session.stopped.wait(timeout=180):
            log.error("live worker did not finalize in time for %s", session.id)
        self._abort_worker(session)
        with self._lock:
            self._session = None
            self._worker = None
        state = self._state_of(session)
        try:
            recording_path = self._write_recording(session)
        except LiveError:
            recording_path = None
        return state, recording_path, list(session.segments)

    def discard(self) -> dict[str, Any]:
        with self._lock:
            session = self._session
            if session is None:
                raise LiveError("Нет активной сессии.")
            session.stop_requested = True
            self._wake.set()
        session.stopped.wait(timeout=180)
        self._abort_worker(session)
        with self._lock:
            self._session = None
            self._worker = None
        return self.state()

    def state(self) -> dict[str, Any]:
        with self._lock:
            if self._session is None:
                return self._idle_state()
            return self._state_of(self._session)

    def _idle_state(self) -> dict[str, Any]:
        return {
            "status": "idle",
            "started_at": None,
            "elapsed_s": None,
            "compute_seconds": None,
            "text": "",
            "segment_count": 0,
            "model": None,
            "vad_model": None,
            "error": None,
            "last_job_id": self._last_job_id,
        }

    def _state_of(self, session: _Session) -> dict[str, Any]:
        return {
            "status": session.status,
            "started_at": session.started_at,
            "elapsed_s": round(session.duration_s, 3),
            "compute_seconds": round(session.compute_seconds, 3),
            "text": session.text,
            "segment_count": len(session.segments),
            "model": session.model_id,
            "vad_model": session.vad_name,
            "error": session.last_error,
            "last_job_id": self._last_job_id,
        }

    def set_last_job(self, job_id: str) -> None:
        with self._lock:
            self._last_job_id = job_id

    def shutdown(self) -> None:
        """Остановить сессию при выключении ядра (без задачи)."""
        with self._lock:
            if self._session is None:
                return
            self._session.stop_requested = True
            session = self._session
            self._wake.set()
        session.stopped.wait(timeout=30)
        self._abort_worker(session)
        with self._lock:
            self._session = None
            self._worker = None

    @staticmethod
    def _abort_worker(session: _Session) -> None:
        session.stopped.set()

    # ------------------------------------------------------------------ #
    # Фоновая обработка
    # ------------------------------------------------------------------ #
    def _process_loop(self, session: _Session, stream: Any) -> None:
        try:
            while True:
                self._wake.wait(timeout=TICK_SECONDS)
                self._wake.clear()
                with self._lock:
                    active = self._session is session
                    stop_requested = session.stop_requested
                    recording = session.status == "recording"
                if not active:
                    break
                if stop_requested:
                    self._finalize(session)
                    break
                if recording:
                    self._process_tail(session)
        except Exception as exc:  # worker boundary: сессия не должна ронять ядро
            log.exception("live session %s failed", session.id)
            session.last_error = str(exc)
        finally:
            try:
                stream.stop()
                stream.close()
            except Exception:  # pragma: no cover - PortAudio уже мог закрыться
                log.exception("cannot close live audio stream")
            session.stopped.set()

    def _finalize(self, session: _Session) -> None:
        """Остановка: досыпать тишину и распознать последний отрезок."""
        tail = np.zeros(int(SILENCE_TAIL_SECONDS * SAMPLE_RATE), dtype=np.float32)
        with self._lock:
            session.chunks.append(tail)
            session.length_samples += tail.size
        self._process_tail(session)

    def _process_tail(self, session: _Session) -> None:
        with self._lock:
            duration = session.length_samples / SAMPLE_RATE
        if duration <= 0:
            return
        analyze_from = max(0.0, session.next_span_start - ANALYZE_OVERLAP_SECONDS)
        analyze_from = max(analyze_from, duration - TAIL_KEEP_SECONDS)
        if duration - analyze_from < 0.1:
            return
        window = self._slice(session, analyze_from, duration)
        started = time.perf_counter()
        try:
            spans = list(
                session.vad.segment(
                    window,
                    sample_rate=SAMPLE_RATE,
                    threshold=session.threshold,
                    min_speech_duration_ms=session.min_speech_ms,
                    min_silence_duration_ms=session.min_silence_ms,
                    speech_pad_ms=session.speech_pad_ms,
                    max_speech_duration_s=session.max_segment_s,
                )
            )
        except Exception as exc:
            log.exception("live VAD failed for %s", session.id)
            session.last_error = f"Определение речи: {exc}"
            return
        finally:
            session.compute_seconds += time.perf_counter() - started
        for span_start, span_end in spans:
            absolute_start = analyze_from + float(span_start)
            absolute_end = analyze_from + float(span_end)
            if absolute_start < session.next_span_start - 1e-6:
                continue  # дубль из нахлеста окна
            if absolute_end >= duration - EDGE_EPSILON_SECONDS:
                # VAD закрыл отрезок краем окна (речь ещё продолжается):
                # распознаем позже, когда пауза или финализация закроют его
                # по-настоящему, иначе хвост фразы навсегда отрезается.
                continue
            self._recognize_span(session, absolute_start, absolute_end)

    def _recognize_span(self, session: _Session, start: float, end: float) -> None:
        if end - start < 0.05:
            return
        waveform = self._slice(session, start, end)
        if waveform.size == 0:
            return
        started = time.perf_counter()
        try:
            model = service._load_model(session.model_id, session.cpu_threads)
            text, tokens, token_times = service.recognize_live_span(
                model,
                waveform,
                language_kwargs=session.language_kwargs,
            )
        except Exception as exc:
            log.exception("live recognition failed for %s", session.id)
            session.last_error = f"Распознавание: {exc}"
            return
        finally:
            session.compute_seconds += time.perf_counter() - started
        session.next_span_start = max(session.next_span_start, end)
        if not text:
            return
        session.segments.append(
            SpeechSegment(
                start_s=round(start, 3),
                end_s=round(end, 3),
                text=text,
                token_times=tuple(start + value for value in token_times) or None,
                tokens=tokens or None,
            )
        )

    def _slice(self, session: _Session, start_s: float, end_s: float) -> np.ndarray:
        """Склеить кусок таймлайна [start_s, end_s) из накопленных чанков."""
        # Снимок под замком: PortAudio-поток аппендит в deque из другого
        # потока, а итерация по мутирующему deque бросает RuntimeError и
        # убивала фоновый поток посреди сессии.
        with self._lock:
            chunks = list(session.chunks)
            length = session.length_samples
        start = max(int(start_s * SAMPLE_RATE), 0)
        end = min(int(end_s * SAMPLE_RATE), length)
        if end <= start:
            return np.zeros(0, dtype=np.float32)
        parts: list[np.ndarray] = []
        position = length
        for chunk in reversed(chunks):
            chunk_start = position - chunk.size
            position = chunk_start
            chunk_end = min(chunk.size, end - chunk_start)
            if chunk_end <= 0:
                continue
            head = max(chunk_start, start) - chunk_start
            if head < chunk_end:
                parts.append(chunk[head:chunk_end])
            if chunk_start <= start:
                break
        parts.reverse()
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def _write_recording(self, session: _Session) -> Path:
        """Собрать WAV-запись сессии (PCM16, 16 кГц, моно)."""
        if session.real_samples <= 0:
            raise LiveError("Сессия не содержит аудио.")
        audio = np.concatenate(list(session.chunks))
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        self._temp_dir.mkdir(parents=True, exist_ok=True)
        path = self._temp_dir / f"live-{session.id}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(pcm.tobytes())
        return path
