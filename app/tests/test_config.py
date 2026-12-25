from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from airec.core.config import Settings, load_settings, save_settings


def test_settings_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    settings = Settings(theme="dark", close_to_tray=False, max_concurrent_jobs=2)
    save_settings(path, settings)
    loaded = load_settings(path)

    assert loaded.theme == "dark"
    assert loaded.close_to_tray is False
    assert loaded.max_concurrent_jobs == 2


def test_llm_device_settings_roundtrip_and_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    settings = Settings(
        llm_device="vulkan", llm_gpu_device="Vulkan0", llm_gpu_layers=32
    )
    save_settings(path, settings)
    loaded = load_settings(path)

    assert loaded.llm_device == "vulkan"
    assert loaded.llm_gpu_device == "Vulkan0"
    assert loaded.llm_gpu_layers == 32

    defaults = Settings()
    assert defaults.llm_device == "cpu"
    assert defaults.llm_gpu_device == ""
    assert defaults.llm_gpu_layers == 99
    with pytest.raises(ValidationError):
        Settings(llm_gpu_layers=100)


def test_broken_settings_fall_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")

    loaded = load_settings(path)

    assert loaded.theme == "system"
    assert list(tmp_path.glob("config.broken-*.json"))


def test_unknown_keys_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"theme": "light", "future_option": 42}), encoding="utf-8")
    assert load_settings(path).theme == "light"


def test_vad_settings_defaults_and_bounds() -> None:
    settings = Settings()

    assert settings.vad_enabled is True
    # GigaAM VAD — модель по умолчанию (набор GigaAM v4); Silero — запасная.
    assert settings.vad_model == "gigaam-vad"
    assert settings.vad_max_segment_s == 30

    with pytest.raises(ValidationError):
        Settings(vad_max_segment_s=1000)


def test_asr_defaults_and_language_setting() -> None:
    """Дефолт — GigaAM v4 e2e CTC; язык нужен только Multilingual v2."""
    settings = Settings()

    assert settings.asr_model == "gigaam-v4-e2e-ctc"
    assert settings.asr_language == "auto"


def test_legacy_asr_default_migrates_to_v4() -> None:
    """Старый дефолт v3 переезжает на v4; явный выбор другой модели не трогаем."""
    migrated = Settings.model_validate({"asr_model": "gigaam-v3-e2e-ctc"})
    assert migrated.asr_model == "gigaam-v4-e2e-ctc"

    explicit = Settings.model_validate({"asr_model": "gigaam-v4-e2e-rnnt"})
    assert explicit.asr_model == "gigaam-v4-e2e-rnnt"

    other = Settings.model_validate({"asr_model": "gigaam-multilingual-ctc"})
    assert other.asr_model == "gigaam-multilingual-ctc"


def test_legacy_settings_fields_migrate() -> None:
    """Поля, удалённые в 0.4.26, переносятся в новые (старые конфиги)."""
    migrated = Settings.model_validate({"max_parallel_jobs": 3})
    assert migrated.max_concurrent_jobs == 3

    clamped = Settings.model_validate({"max_parallel_jobs": 8})
    assert clamped.max_concurrent_jobs == 4

    external = Settings.model_validate(
        {"external_llm_enabled": True, "llm_provider": "llamacpp-local"}
    )
    assert external.llm_provider == "external"

    local_kept = Settings.model_validate(
        {"external_llm_enabled": False, "llm_provider": "llamacpp-local"}
    )
    assert local_kept.llm_provider == "llamacpp-local"

    alias = Settings.model_validate({"llm_provider": "openai-compatible"})
    assert alias.llm_provider == "external"

    # Неизвестные поля по-прежнему игнорируются
    with pytest.raises(ValidationError):
        Settings.model_validate({"llm_provider": "mystery"})


def test_diarization_model_default_and_legacy_path() -> None:
    assert Settings().diarize_model == "pyannote-segmentation-3.0"

    legacy = Settings.model_validate({"diarize_model_path": "D:/models/wespeaker"})

    assert legacy.diarize_model == "custom"
    assert legacy.diarize_model_path == "D:/models/wespeaker"

    explicit = Settings.model_validate(
        {"diarize_model": "wespeaker-voxceleb-resnet34", "diarize_model_path": "D:/old"}
    )
    assert explicit.diarize_model == "wespeaker-voxceleb-resnet34"


def test_diarization_removed_catalog_models_reset_to_default() -> None:
    """Каталог сокращён до PyAnnote + WeSpeaker (0.4.31): старый выбор сбрасывается.

    Иначе _resolve_diarization не находит repo удалённой модели в манифесте и
    диаризация молча падает на дефолтный движок.
    """
    for removed in (
        "wespeaker-voxceleb-campplus",
        "wespeaker-voxceleb-ecapa-tdnn512",
        "wespeaker-voxceleb-resnet293-LM",
    ):
        migrated = Settings.model_validate({"diarize_model": removed})

        assert migrated.diarize_model == "pyannote-segmentation-3.0"


def test_settings_with_utf8_bom_are_read(tmp_path: Path) -> None:
    """Notepad and some editors prepend a BOM; that must not reset the settings."""
    path = tmp_path / "config.json"
    payload = json.dumps({"theme": "dark", "close_to_tray": False})
    path.write_text(payload, encoding="utf-8-sig")

    loaded = load_settings(path)

    assert loaded.theme == "dark"
    assert loaded.close_to_tray is False
    assert not list(tmp_path.glob("config.broken-*.json"))


def test_external_extra_body_validation() -> None:
    """Доп. параметры запроса внешнего API: JSON-объект или ошибка валидации."""
    from pydantic import ValidationError

    from airec.core.config import Settings

    ok = Settings(
        llm_provider="external",
        external_llm_extra_body='{"reasoning_effort": "low"}',
    )
    assert ok.external_llm_extra_body == '{"reasoning_effort": "low"}'
    assert ok.external_llm_timeout_s == 600

    with pytest.raises(ValidationError, match="не JSON"):
        Settings(external_llm_extra_body="reasoning_effort low")

    with pytest.raises(ValidationError, match="JSON-объектом"):
        Settings(external_llm_extra_body='["low"]')

    empty = Settings(external_llm_extra_body="   ")
    assert empty.external_llm_extra_body == "   "
