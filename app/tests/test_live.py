from __future__ import annotations

import time
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from airec.api.app import create_app
from airec.asr import ffmpeg_runtime
from airec.asr import live as live_module
from airec.asr import manager as manager_module
from airec.asr.live import LiveError, LiveSessionManager, rms_to_level
from airec.asr.manager import JobManager
from airec.core.config import Settings
from airec.core.paths import AppPaths

TOKEN = "test-token"
SR = live_module.SAMPLE_RATE


class FakeStream:
    def __init__(self) -> None:
        self.closed = False

    def stop(self) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True


class FakeVad:
    """VAD: речью считаем отсчёты с |x| > 0.1; короткие гэпы склеиваются
    (как min_silence у настоящей модели), иначе синус распадается на куски
    по пересечениям нуля."""

    def segment(self, waveform: np.ndarray, sample_rate: int = SR, **_kwargs: object):
        indices = np.flatnonzero(np.abs(waveform) > 0.1)
        if indices.size == 0:
            return iter([])
        min_gap = int(0.2 * sample_rate)
        min_speech = int(0.05 * sample_rate)
        groups: list[tuple[int, int]] = []
        start = prev = int(indices[0])
        for index in indices[1:]:
            index = int(index)
            if index - prev > min_gap:
                groups.append((start, prev))
                start = index
            prev = index
        groups.append((start, prev))
        return iter(
            (first / sample_rate, (last + 1) / sample_rate)
            for first, last in groups
            if last + 1 - first >= min_speech
        )


class EdgeVad:
    """VAD с поведением настоящего адаптера у края окна: речь, открытая на
    конце окна, «закрывается» этим краем (finish), а не паузой."""

    def segment(self, waveform: np.ndarray, sample_rate: int = SR, **_kwargs: object):
        voiced = np.flatnonzero(np.abs(waveform) > 0.1)
        if voiced.size == 0:
            return iter([])
        first, last = int(voiced[0]), int(voiced[-1])
        trailing = waveform.size - 1 - last
        if trailing < int(0.3 * sample_rate):
            end = waveform.size  # край окна: речь продолжается
        else:
            end = last + 1 + int(0.1 * sample_rate)  # закрыто паузой + pad
        start = max(first - int(0.1 * sample_rate), 0)
        return iter([(start / sample_rate, end / sample_rate)])


class FakeTimestamped:
    def recognize(self, waveform: np.ndarray, sample_rate: int = SR, **_kwargs: object):
        class Result:
            def __init__(self, size: int) -> None:
                seconds = round(size / sample_rate, 1)
                self.text = f"фрагмент {seconds}" if size else ""
                self.tokens = tuple(self.text.split())
                self.timestamps = tuple(0.1 * i for i in range(len(self.tokens)))

        return Result(waveform.size)


class FakeModel:
    def with_timestamps(self) -> FakeTimestamped:
        return FakeTimestamped()


def speech(seconds: float, rate: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (rate * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


@pytest.fixture()
def fast_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_module, "TICK_SECONDS", 0.02)
    monkeypatch.setattr(live_module, "load_vad_with_fallback", lambda *a, **k: (FakeVad(), "gigaam-vad"))
    monkeypatch.setattr(
        live_module.service, "_load_model", lambda model_id, threads: FakeModel()
    )


@pytest.fixture()
def edge_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_module, "TICK_SECONDS", 0.02)
    monkeypatch.setattr(live_module, "load_vad_with_fallback", lambda *a, **k: (EdgeVad(), "gigaam-vad"))
    monkeypatch.setattr(
        live_module.service, "_load_model", lambda model_id, threads: FakeModel()
    )


def make_manager(
    tmp_path: Path,
    ffmpeg_resolver: Callable[[], Path | None] | None = None,
) -> tuple[LiveSessionManager, dict[str, Callable[[np.ndarray, int], None]]]:
    callbacks: dict[str, Callable[[np.ndarray, int], None]] = {}

    def stream_factory(callback: Callable[[np.ndarray, int], None]) -> FakeStream:
        callbacks["mic"] = callback
        return FakeStream()

    manager = LiveSessionManager(
        lambda: Settings(),
        lambda: (0.5, 100, 300.0, 100.0),
        temp_dir=tmp_path / "temp" / "live",
        ffmpeg_resolver=ffmpeg_resolver,
        stream_factory=stream_factory,
    )
    return manager, callbacks


def feed(callback: Callable[[np.ndarray, int], None], audio: np.ndarray, parts: int = 4) -> None:
    size = audio.size // parts
    for index in range(parts):
        chunk = audio[index * size:(index + 1) * size] if index < parts - 1 else audio[(index) * size:]
        if chunk.size:
            callback(chunk, chunk.size)


def wait_segments(manager: LiveSessionManager, count: int, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    state = manager.state()
    while time.monotonic() < deadline:
        state = manager.state()
        if state["segment_count"] >= count:
            return state
        time.sleep(0.02)
    raise AssertionError(f"expected {count} segments, got {state['segment_count']}")


def test_slice_reassembles_chunks(tmp_path: Path) -> None:
    manager, _callbacks = make_manager(tmp_path)
    manager.start()
    session = manager._session
    assert session is not None
    chunks = [speech(0.3), silence(0.2), speech(0.4)]
    for chunk in chunks:
        session.chunks.append(chunk)
        session.length_samples += chunk.size
    whole = np.concatenate(chunks)
    for start_s, end_s in ((0.0, 0.5), (0.3, 0.75), (0.5, 0.9), (0.0, 9.0)):
        piece = manager._slice(session, start_s, end_s)
        expected = whole[int(start_s * SR):min(int(end_s * SR), whole.size)]
        assert piece.size == expected.size
        np.testing.assert_allclose(piece, expected)
    manager.discard()


def test_session_records_segments_and_writes_wav(tmp_path: Path, fast_tick: None) -> None:
    manager, callbacks = make_manager(tmp_path)
    state = manager.start()
    assert state["status"] == "recording"
    with pytest.raises(LiveError):
        manager.start()  # вторая сессия не открывается

    feed(callbacks["mic"], speech(1.0))
    feed(callbacks["mic"], silence(1.0))
    state = wait_segments(manager, 1)
    assert "фрагмент" in state["text"]

    # Пауза: звук не пишется, состояние меняется.
    state = manager.pause()
    assert state["status"] == "paused"
    length_paused = manager._session.length_samples if manager._session else 0
    feed(callbacks["mic"], speech(0.5))
    assert (manager._session.length_samples if manager._session else 0) == length_paused
    state = manager.resume()
    assert state["status"] == "recording"

    feed(callbacks["mic"], speech(1.0))
    feed(callbacks["mic"], silence(1.0))
    wait_segments(manager, 2)

    state, recording, segments = manager.stop()
    assert state["status"] == "recording"  # финальное состояние сессии, не idle
    assert recording is not None and recording.is_file()
    assert len(segments) == 2
    assert [segment.text for segment in segments] == ["фрагмент 1.0", "фрагмент 1.0"]
    with wave.open(str(recording), "rb") as wav:
        assert wav.getframerate() == SR
        assert wav.getnchannels() == 1
        duration = wav.getnframes() / SR
    # Запись =Captured аудио + досыпанная тишина финализации.
    assert duration >= 4.0
    assert manager.state()["status"] == "idle"
    # Повторный старт после остановки работает.
    state = manager.start()
    assert state["status"] == "recording"
    manager.discard()


def test_stop_without_audio_raises(tmp_path: Path, fast_tick: None) -> None:
    manager, _callbacks = make_manager(tmp_path)
    manager.start()
    state, recording, segments = manager.stop()
    assert recording is None
    assert segments == []
    assert state["status"] == "recording"  # состояние финализированной сессии


def test_edge_closed_span_is_deferred_until_silence(tmp_path: Path, edge_tick: None) -> None:
    """Отрезок, «закрытый» краем окна, не распознаётся преждевременно.

    Без отложения речь, длящаяся дольше тика, распознавалась обрывком
    (край окна закрывал отрезок как finish()), а хвост фразы терялся.
    """
    manager, callbacks = make_manager(tmp_path)
    manager.start()
    feed(callbacks["mic"], speech(2.0))
    # Пока речь продолжается, отрезок закрыт краем окна — ждём.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        assert manager.state()["segment_count"] == 0
        time.sleep(0.05)
    feed(callbacks["mic"], silence(1.0))
    state = wait_segments(manager, 1)
    # Отрезок распознан целиком (2 с речи + pad), а не обрывком.
    assert state["segment_count"] == 1
    segment = manager._session.segments[0] if manager._session else None
    assert segment is not None
    assert segment.text == "фрагмент 2.1"
    manager.discard()


def test_rms_to_level_log_scale() -> None:
    """Шкала уровня логарифмическая: −30 dBFS (обычная речь) = 50%."""
    assert rms_to_level(0.0) == 0.0
    assert rms_to_level(1e-7) == 0.0
    # −60 dBFS → 0%, −30 dBFS → 50%, −12 dBFS → 80%, 0 dBFS и выше → 100%.
    assert rms_to_level(10 ** (-60 / 20)) == pytest.approx(0.0, abs=1e-3)
    assert rms_to_level(10 ** (-30 / 20)) == pytest.approx(0.5, abs=1e-3)
    assert rms_to_level(10 ** (-12 / 20)) == pytest.approx(0.8, abs=1e-3)
    assert rms_to_level(1.0) == pytest.approx(1.0)
    assert rms_to_level(1.5) == pytest.approx(1.0)


def test_gain_and_level_flow(tmp_path: Path, fast_tick: None) -> None:
    manager, callbacks = make_manager(tmp_path)
    state = manager.start()
    assert state["gain"] == 1.0
    feed(callbacks["mic"], speech(1.0))
    # Речь 0.5 амплитуды (−9 dBFS) — индикатор близко к верхней границе.
    assert manager.state()["level"] > 0.5
    state = manager.set_gain(0.5)
    assert state["gain"] == 0.5
    feed(callbacks["mic"], silence(1.0), parts=20)
    # Тишина после затухания уводит индикатор к нулю.
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if manager.state()["level"] < 0.05:
            break
        time.sleep(0.02)
    assert manager.state()["level"] < 0.05
    feed(callbacks["mic"], speech(1.0))
    # При усилении 0.5 та же речь даёт вдвое меньший уровень.
    level = manager.state()["level"]
    assert 0.3 < level < 0.9
    with pytest.raises(LiveError):
        manager.set_gain(3.0)
    manager.discard()


def test_recording_encoded_to_mp3(tmp_path: Path, fast_tick: None) -> None:
    ffmpeg = ffmpeg_runtime.find_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg недоступен в окружении тестов")
    manager, callbacks = make_manager(tmp_path, ffmpeg_resolver=lambda: ffmpeg)
    manager.start()
    feed(callbacks["mic"], speech(2.0))
    feed(callbacks["mic"], silence(1.0))
    wait_segments(manager, 1)
    _state, recording, segments = manager.stop()
    assert recording is not None and recording.suffix == ".mp3"
    data = recording.read_bytes()
    assert data[:3] == b"ID3" or data[0] == 0xFF  # заголовок MPEG-аудио
    assert len(segments) == 1


def test_create_live_job_builds_done_job(tmp_path: Path) -> None:
    paths = AppPaths(
        root=tmp_path,
        data=tmp_path,
        models=tmp_path / "models",
        cache=tmp_path / "cache",
        logs=tmp_path / "logs",
        results=tmp_path / "results",
        temp=tmp_path / "temp",
        bin=tmp_path / "bin",
        ui=tmp_path / "ui-dist",
    )
    paths.ensure()
    manager = JobManager(paths, lambda: Settings())
    assert manager.vad_overrides() == (0.5, 250, 300.0, 100.0)

    recording = tmp_path / "rec.wav"
    recording.write_bytes(b"")
    job = manager.create_live_job(
        recording=recording,
        filename="Запись с микрофона 2026-12-25 12-00-00.wav",
        model_id="gigaam-v4-e2e-ctc",
        duration_s=12.0,
        elapsed_s=0.4,
        segments=[
            {"start_s": 0.0, "end_s": 6.0, "text": "Привет, это", "speaker": None},
            {"start_s": 6.0, "end_s": 12.0, "text": "тестовая расшифровка.", "speaker": None},
        ],
        text="Привет, это тестовая расшифровка.",
    )
    assert job.status == "done"
    assert job.duration_s == 12.0
    assert job.rtf == 30.0
    assert job.stages["recognition"]["status"] == "done"
    assert job.stages["recognition"]["elapsed_s"] == 0.4
    assert job.stages["diarization"]["status"] == "skipped"
    # Саммаризация по умолчанию выключена — этап «можно запросить».
    assert job.stages["summary"]["status"] == "pending"
    assert job.stages["summary"]["phase"] == "Можно запросить"
    transcript = paths.results / job.id / "transcript.txt"
    assert transcript.is_file()
    assert "тестовая расшифровка" in transcript.read_text(encoding="utf-8")
    # Запись переехала в рабочую папку задачи (для повтора).
    assert job.source_path is not None
    assert Path(job.source_path).is_file()
    assert not recording.exists()
    assert job.audio_format == "wav"


def test_create_live_job_keeps_recording_container(tmp_path: Path) -> None:
    """MP3-запись не переименовывается в input.wav.

    Запись live-сессии — MP3 (ffmpeg-кодирование); задача, переименованная в
    input.wav, показывала в UI формат «Wav», хотя контейнер MP3.
    """
    paths = AppPaths(
        root=tmp_path,
        data=tmp_path,
        models=tmp_path / "models",
        cache=tmp_path / "cache",
        logs=tmp_path / "logs",
        results=tmp_path / "results",
        temp=tmp_path / "temp",
        bin=tmp_path / "bin",
        ui=tmp_path / "ui-dist",
    )
    paths.ensure()
    manager = JobManager(paths, lambda: Settings())

    recording = tmp_path / "rec.mp3"
    recording.write_bytes(b"")
    job = manager.create_live_job(
        recording=recording,
        filename="Запись с микрофона 2026-12-25 12-00-00.mp3",
        model_id="gigaam-v4-e2e-ctc",
        duration_s=12.0,
        elapsed_s=0.4,
        segments=[{"start_s": 0.0, "end_s": 12.0, "text": "тест", "speaker": None}],
        text="тест",
    )
    assert job.audio_format == "mp3"
    assert Path(job.source_path or "").name == "input.mp3"
    assert Path(job.source_path or "").is_file()


def test_create_live_job_runs_auto_diarization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = AppPaths(
        root=tmp_path,
        data=tmp_path,
        models=tmp_path / "models",
        cache=tmp_path / "cache",
        logs=tmp_path / "logs",
        results=tmp_path / "results",
        temp=tmp_path / "temp",
        bin=tmp_path / "bin",
        ui=tmp_path / "ui-dist",
    )
    paths.ensure()
    settings = Settings(diarize_enabled=True, summarize_enabled=True)

    def fake_runner(job_id: str, progress: object) -> dict[str, object]:
        return {"text": "саммари"}

    manager = JobManager(paths, lambda: settings, summary_runner=fake_runner)
    started: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        manager_module.JobManager,
        "_start_diarization",
        lambda self, job_id, *, auto=False: started.append((job_id, auto)) or self.get(job_id),
    )

    recording = tmp_path / "rec.wav"
    recording.write_bytes(b"")
    job = manager.create_live_job(
        recording=recording,
        filename="Запись с микрофона 2026-12-25 12-00-00.wav",
        model_id="gigaam-v4-e2e-ctc",
        duration_s=12.0,
        elapsed_s=0.4,
        segments=[
            {"start_s": 0.0, "end_s": 6.0, "text": "Привет, это", "speaker": None},
            {"start_s": 6.0, "end_s": 12.0, "text": "тестовая расшифровка.", "speaker": None},
        ],
        text="Привет, это тестовая расшифровка.",
    )
    # Диаризация включена в настройках — автоконвейер запускает её, как у
    # обычных задач; саммаризация ждёт её завершения.
    assert job.stages["diarization"]["status"] == "pending"
    assert job.stages["summary"]["status"] == "pending"
    assert job.stages["summary"]["phase"] == "Ожидает диаризации"
    assert job.pipeline_active is True
    assert started == [(job.id, True)]


def test_live_api_roundtrip(tmp_path: Path, fast_tick: None) -> None:
    paths = AppPaths(
        root=tmp_path,
        data=tmp_path,
        models=tmp_path / "models",
        cache=tmp_path / "cache",
        logs=tmp_path / "logs",
        results=tmp_path / "results",
        temp=tmp_path / "temp",
        bin=tmp_path / "bin",
        ui=tmp_path / "ui-dist",
    )
    paths.ensure()
    app = create_app(
        settings=Settings(),
        paths=paths,
        token=TOKEN,
        auth_enabled=True,
        port=12345,
    )
    manager, callbacks = make_manager(tmp_path)
    app.state.live = manager
    headers = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(app) as client:
        assert client.get("/api/v1/live/current", headers=headers).json()["status"] == "idle"
        assert client.post("/api/v1/live/start", headers=headers).json()["status"] == "recording"
        # Второй старт — конфликт.
        assert client.post("/api/v1/live/start", headers=headers).status_code == 409
        feed(callbacks["mic"], speech(1.0))
        feed(callbacks["mic"], silence(1.0))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if client.get("/api/v1/live/current", headers=headers).json()["segment_count"] >= 1:
                break
            time.sleep(0.02)
        stopped = client.post("/api/v1/live/stop", headers=headers).json()
        assert stopped["status"] == "idle"
        assert stopped["job_id"]
        # Контракт карточки задачи на закладке: и ответ stop, и состояние в
        # простое несут свежий last_job_id (UI показывает по нему карточку,
        # в том числе после перезагрузки страницы).
        assert stopped["last_job_id"] == stopped["job_id"]
        assert client.get("/api/v1/live/current", headers=headers).json()[
            "last_job_id"
        ] == stopped["job_id"]
        job = client.get(f"/api/v1/jobs/{stopped['job_id']}", headers=headers).json()
        assert job["status"] == "done"
        assert "фрагмент" in job["text"]
        assert job["stages"]["diarization"]["status"] == "skipped"
        # Сессия остановлена — новый запуск снова доступен.
        assert client.post("/api/v1/live/pause", headers=headers).status_code == 409
        assert client.post("/api/v1/live/start", headers=headers).json()["status"] == "recording"
        state = client.post("/api/v1/live/gain", headers=headers, json={"gain": 1.5}).json()
        assert state["gain"] == 1.5
        assert client.get("/api/v1/live/current", headers=headers).json()["gain"] == 1.5
        assert client.post(
            "/api/v1/live/gain", headers=headers, json={"gain": 5.0}
        ).status_code == 409
        assert client.post("/api/v1/live/discard", headers=headers).json()["status"] == "idle"
