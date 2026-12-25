from __future__ import annotations

import pytest

from airec.asr import service
from airec.asr import vad as vad_module
from airec.asr.vad import (
    DEFAULT_VAD_MODEL,
    FALLBACK_VAD_MODEL,
    SpeechSegment,
    VadError,
    join_segments,
)


def test_join_segments_skips_empty_parts() -> None:
    segments = [
        SpeechSegment(0.0, 1.0, "  Привет,  "),
        SpeechSegment(1.0, 2.0, "   "),
        SpeechSegment(2.0, 3.0, "мир."),
    ]

    assert join_segments(segments) == "Привет, мир."


def test_speech_segment_rounding() -> None:
    segment = SpeechSegment(1.23456, 7.89012, "текст")

    assert segment.as_dict() == {
        "start_s": 1.235,
        "end_s": 7.89,
        "text": "текст",
        "speaker": None,
    }


def test_language_kwargs_only_for_multilingual_v2() -> None:
    """Языковая подсказка уходит только в Multilingual v2 и только не-auto."""
    assert service._language_kwargs("gigaam-multilingual-v2-e2e-rnnt", "ru") == {
        "language": "ru"
    }
    assert service._language_kwargs("gigaam-multilingual-v2-e2e-rnnt", "ru-en") == {
        "language": "ru-en"
    }
    # «auto» — режим по умолчанию самой модели: kwarg не нужен.
    assert service._language_kwargs("gigaam-multilingual-v2-e2e-rnnt", "auto") == {}
    # Модели v4/v3 язык не принимают.
    assert service._language_kwargs("gigaam-v4-e2e-ctc", "ru") == {}
    assert service._language_kwargs("gigaam-v3-e2e-ctc", "ru") == {}


def test_load_vad_with_fallback_uses_silero_when_gigaam_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_load_vad(name: str, cpu_threads: int = 0, models_dir: object = None) -> str:
        calls.append(name)
        if name == DEFAULT_VAD_MODEL:
            raise VadError("нет модели")
        return f"adapter-{name}"

    monkeypatch.setattr(vad_module, "load_vad", fake_load_vad)

    adapter, used = vad_module.load_vad_with_fallback(DEFAULT_VAD_MODEL)

    assert adapter == f"adapter-{FALLBACK_VAD_MODEL}"
    assert used == FALLBACK_VAD_MODEL
    assert calls == [DEFAULT_VAD_MODEL, FALLBACK_VAD_MODEL]


def test_load_vad_with_fallback_keeps_preferred_when_it_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load_vad(name: str, cpu_threads: int = 0, models_dir: object = None) -> str:
        return f"adapter-{name}"

    monkeypatch.setattr(vad_module, "load_vad", fake_load_vad)

    adapter, used = vad_module.load_vad_with_fallback("silero")

    assert adapter == "adapter-silero"
    assert used == "silero"


def test_load_vad_with_fallback_raises_when_both_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load_vad(name: str, cpu_threads: int = 0, models_dir: object = None) -> str:
        raise VadError(f"нет {name}")

    monkeypatch.setattr(vad_module, "load_vad", fake_load_vad)

    with pytest.raises(VadError):
        vad_module.load_vad_with_fallback(DEFAULT_VAD_MODEL)
