"""Speaker diarization: PyAnnote segmentation or WeSpeaker embeddings + clustering.

Two engines are available:

- ``pyannote`` (default) — `pyannote/segmentation-3.0` weights in ONNX
  (`onnx-community/pyannote-segmentation-3.0`, MIT).  The model is an end-to-end
  speaker-segmentation network: for every 10 s audio window it outputs per-frame
  probabilities of "no speaker", "speaker 1", "speaker 2", "speaker 3" and
  overlapping combinations.  Overlapping windows are fused so each frame gets
  up to three per-speaker activity probabilities; frames are then turned into
  speech regions per speaker.  Segmentation alone keeps a speaker's identity only within one window
  overlap and its three slots cannot represent more than three voices, so
  regions are re-labelled by clustering their WeSpeaker embeddings (the
  pyannote.audio 3.x scheme): a voice returning after a long pause rejoins
  its cluster instead of getting a fresh number, and meetings with more than
  three participants keep their real speaker count.  When the embedding
  model is unavailable, slot-chain labels are kept (with a warning) —
  diarization still works.
- ``wespeaker`` — WeSpeaker speaker embeddings + cosine clustering (the
  original engine, kept as an option; it does not cap the number of speakers).

For each VAD segment, the dominant speaker of the region it overlaps is
assigned as the segment label.  Models are downloaded from Hugging Face on
first use and cached there; a model downloaded through the model catalogue is
loaded from ``<data>/models/<id>/`` instead, so it works offline.  If the model
is unavailable, diarization is disabled with a warning — segments remain
without a speaker label, but recognition keeps working.
"""

from __future__ import annotations

import itertools
import logging
import re
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from airec.asr.diarization_profiles import (
    DiarizationProfiles,
    GigaamLink,
    PyannoteGroup,
    WeSpeakerGroup,
)

log = logging.getLogger(__name__)

# Segments with cosine similarity >= this value are assigned to the same speaker.
SIMILARITY_THRESHOLD = 0.70

# Upstream onnx-asr test model; used when no model is selected (e.g. an old
# config without ``diarize_model``).
DEFAULT_SE_REPO = "Wespeaker/wespeaker-voxceleb-resnet34"

# PyAnnote segmentation (end-to-end speaker activity model, MIT licence).
PYANNOTE_REPO = "onnx-community/pyannote-segmentation-3.0"
# Per-frame probability above which a frame counts as "speaker is talking".
PYANNOTE_ONSET = 0.5
# A speaker region shorter than this is dropped (pyannote default).
PYANNOTE_MIN_DURATION_S = 0.2
# Sliding segmentation window (seconds) and the step between windows — the
# defaults mirror onnx-asr: 10 s window with a 5 s step (50% overlap).
PYANNOTE_WINDOW_DURATION_S = 10.0
PYANNOTE_WINDOW_STEP_S = 5.0
# A speaker slot with less total speech than this is treated as network noise
# (a hallucinated blip) and dropped before labels are numbered — otherwise
# the blip steals a number from the real voices.  1.5 s keeps a real short
# interjection (a sentence or two) alive while dropping the sub-second to
# 1-second blips the network hallucinates; a 2 s floor was swallowing real
# low-talk participants whole.
MIN_SLOT_SPEECH_S = 1.5

# How many segments are embedded in one onnx-asr call.  Larger batches are
# faster but pad every clip to the longest one, so keep it modest.
EMBED_BATCH = 8
MIN_CLIP_SAMPLES = 400  # 25 ms at 16 kHz
# Длинные клипы для эмбеддинга нарезаются на окна этого размера (с шагом в
# половину окна) и вектор сегмента — среднее по окнам: цельный эмбеддинг
# многоспикерного куска «размазывается» и путает кластеризацию.
EMBED_WINDOW_S = 3.0

# Уровень, к которому приводится каждый клип перед моделью эмбеддингов
# (RMS, дБFS).  WeSpeaker учится на записях нормальной громкости; клипы
# тихого спикера (далёкий микрофон, -35..-40 дБFS на записи заседания)
# дают шумные векторы: соседние куски непрерывной речи одного голоса —
# сходство 0.17..0.66, и кластеризация рвёт его на две метки.  Нормализация
# уровня кляет SNR-зависимость: векторы тихих клипов становятся когерентными,
# громкие клипы масштабируются вниз без искажений (пик ограничивается 0.99).
EMBED_TARGET_RMS_DB = -23.0
EMBED_MIN_RMS = 1e-5  # тише -100 дБFS — тишина, не усиливаем


def _normalize_clip_level(clip: np.ndarray) -> np.ndarray:
    """Привести RMS клипа к :data:`EMBED_TARGET_RMS_DB` (без усиления тишины)."""
    rms = float(np.sqrt(np.mean(clip.astype(np.float64) ** 2)))
    if rms < EMBED_MIN_RMS:
        return clip
    scaled = clip * (10.0 ** (EMBED_TARGET_RMS_DB / 20.0) / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.99:
        scaled = scaled * (0.99 / peak)
    return scaled.astype(np.float32, copy=False)

_se: Any | None = None
_se_key: tuple[str, str, int] | None = None
_se_lock = threading.Lock()


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


class DiarizationError(RuntimeError):
    """Диаризация недоступна (модель эмбеддингов не загружена)."""


class DiarizationCancelled(RuntimeError):
    """The user stopped the diarization stage."""


def load_se(
    cpu_threads: int = 0,
    model_path: str | Path | None = None,
    repo_id: str | None = None,
) -> Any:
    """Load and cache the WeSpeaker speaker-embedding model.

    If *model_path* points to a directory with a ``*.onnx`` file, the model is
    loaded from there (offline).  Otherwise *repo_id* (a Hugging Face repository
    id) is resolved/downloaded by onnx-asr.
    """
    global _se, _se_key

    local_dir = Path(model_path) if model_path else None
    repo = repo_id or DEFAULT_SE_REPO
    key = (repo, str(local_dir or ""), cpu_threads)

    with _se_lock:
        if _se is not None and _se_key == key:
            return _se

        try:
            import onnxruntime as ort
            from onnx_asr.loader import Manager
            from onnx_asr.model_specs import create_se_resolver
        except ImportError as exc:
            raise DiarizationError(
                "Компоненты диаризации не установлены. Переустановите приложение."
            ) from exc

        if "CPUExecutionProvider" not in ort.get_available_providers():
            raise DiarizationError("Не удалось запустить модуль диаризации.")

        session_options = None
        if cpu_threads > 0:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = cpu_threads
            session_options.inter_op_num_threads = 1

        source = str(local_dir) if local_dir else repo
        log.info(
            "loading speaker-embedding model %s (CPU, threads=%s)",
            source,
            cpu_threads or "auto",
        )
        try:
            manager = Manager(
                onnx_config={
                    "sess_options": session_options,
                    "providers": ["CPUExecutionProvider"],
                }
            )
            if local_dir is not None:
                # Локальная папка из настройки «кастомная модель»: файлы
                # берутся только из неё (offline), repo_id не нужен.
                se = manager.create_se(create_se_resolver(local_dir=local_dir))
            else:
                se = manager.create_se(create_se_resolver(repo_id=repo))
        except Exception as exc:  # model download/read/init errors
            raise DiarizationError(f"Не удалось загрузить модель диаризации: {exc}") from exc

        _se = se
        _se_key = key
        log.info("speaker-embedding model loaded: %s", source)
        return _se


# --------------------------------------------------------------------------- #
# PyAnnote segmentation engine
# --------------------------------------------------------------------------- #

_pyannote: Any | None = None
_pyannote_key: tuple[str, str, int] | None = None


def load_pyannote(
    cpu_threads: int = 0,
    model_path: str | Path | None = None,
    repo_id: str | None = None,
) -> Any:
    """Load and cache the pyannote segmentation-3.0 ONNX session.

    The session is used directly (see :func:`_pyannote_speaker_regions`) because
    onnx-asr exposes the model only as VAD, not as a speaker diarizer.  When
    *model_path* is given the ``model.onnx`` file is loaded from that directory
    (offline); otherwise *repo_id* (default ``onnx-community/
    pyannote-segmentation-3.0``) is downloaded through huggingface_hub and
    cached in the standard HF cache.
    """
    global _pyannote, _pyannote_key

    local_dir = Path(model_path) if model_path else None
    repo = repo_id or PYANNOTE_REPO
    key = (repo, str(local_dir or ""), cpu_threads)

    with _se_lock:
        if _pyannote is not None and _pyannote_key == key:
            return _pyannote

        try:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise DiarizationError(
                "Компоненты диаризации не установлены. Переустановите приложение."
            ) from exc

        if "CPUExecutionProvider" not in ort.get_available_providers():
            raise DiarizationError("Не удалось запустить модуль диаризации.")

        session_options = None
        if cpu_threads > 0:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = cpu_threads
            session_options.inter_op_num_threads = 1

        if local_dir is not None:
            model_file = local_dir / "model.onnx"
            if not model_file.is_file():
                found = sorted(local_dir.rglob("model.onnx"))
                if not found:
                    raise DiarizationError(
                        f"В папке {local_dir} нет model.onnx (модель pyannote segmentation)."
                    )
                model_file = found[0]
        else:
            try:
                model_file = Path(hf_hub_download(repo, "onnx/model.onnx"))
            except Exception as exc:
                raise DiarizationError(
                    f"Не удалось загрузить модель pyannote segmentation: {exc}"
                ) from exc

        log.info(
            "loading pyannote segmentation model %s (CPU, threads=%s)",
            model_file,
            cpu_threads or "auto",
        )
        try:
            session = ort.InferenceSession(
                str(model_file),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise DiarizationError(f"Не удалось загрузить модель диаризации: {exc}") from exc

        _pyannote = session
        _pyannote_key = key
        return _pyannote


def _hysteresis_mask(
    averaged: np.ndarray, onset: float, offset: float, *, chunk: int = 2_500_000
) -> np.ndarray:
    """Binarise a per-frame speaker-probability curve with an onset/offset pair.

    Кадр переключается в активное состояние, когда вероятность достигает
    *onset*, и остаётся активным, пока вероятность не опустится до *offset*
    (гистерезис исключает мерцание метки на паузах).  Кривая обрабатывается
    блоками, чтобы не держать дополнительные копии длинного массива: состояние
    (кадр последнего включения/выключения) переносится между блоками.
    """
    total = averaged.shape[0]
    mask = np.empty(total, dtype=bool)
    last_enter = -1
    last_kill = -1
    for begin in range(0, total, chunk):
        end = min(begin + chunk, total)
        slice_probs = averaged[begin:end]
        above_onset = slice_probs >= onset
        above_offset = slice_probs > offset
        indices = np.arange(begin, end, dtype=np.int64)
        enter = np.maximum.accumulate(
            np.where(above_onset, indices, last_enter), axis=0
        )
        kill = np.maximum.accumulate(
            np.where(~above_offset, indices, last_kill), axis=0
        )
        mask[begin:end] = (enter > kill) & above_offset
        last_enter = int(enter[-1])
        last_kill = int(kill[-1])
    return mask


def _regions_from_mask(
    mask: np.ndarray,
    total: int,
    *,
    min_duration_off: int,
    pad_onset: int,
    pad_offset: int,
    min_duration_on: int,
) -> list[tuple[int, int]]:
    """Turn a binarised speaker curve into (start, end) sample regions.

    Порядок постобработки повторяет pyannote-конвейер: сперва заполняются
    паузы короче *min_duration_off* (склейка речевых вздохов), затем регионы
    расширяются на *pad_onset*/*pad_offset* (защита согласных), и только после
    этого отбрасываются регионы короче *min_duration_on*.
    """
    if not mask.any():
        return []
    edges = np.diff(mask.astype(np.int8))
    region_starts = (np.flatnonzero(edges == 1) + 1).tolist()
    region_ends = (np.flatnonzero(edges == -1) + 1).tolist()
    if mask[0]:
        region_starts.insert(0, 0)
    if mask[-1]:
        region_ends.append(total)
    regions = [(int(s), int(e)) for s, e in zip(region_starts, region_ends, strict=False)]

    # Fill pauses shorter than min_duration_off between neighbouring regions
    # of the same speaker slot.
    if min_duration_off > 0:
        filled: list[tuple[int, int]] = []
        for start, end in regions:
            if filled and start - filled[-1][1] < min_duration_off:
                filled[-1] = (filled[-1][0], end)
            else:
                filled.append((start, end))
        regions = filled

    # Padded regions keep their neighbours: a start may only grow leftwards
    # up to the previous region's end, an end only up to the next start.
    if pad_onset > 0 or pad_offset > 0:
        padded: list[tuple[int, int]] = []
        for start, end in regions:
            new_start = max(start - pad_onset, padded[-1][1] if padded else 0)
            new_end = end + pad_offset
            padded.append((new_start, new_end))
        regions = [
            (s, min(e, next_s))
            for (s, e), (_n, next_s) in zip(
                padded, [*padded[1:], (total, total)], strict=True
            )
        ]
    return [(s, e) for s, e in regions if e - s >= min_duration_on]


# Перестановки со счётом, отличающимся от максимального меньше чем на это,
# считаются совпадающими: молчащий весь overlap канал не даёт сигнала, и его
# вклад сводится к фоновым вероятностям неактивных классов (у pyannote —
# ~exp(−10), произведения дают различия порядка 1e-4).  Осмысленные различия
# (секунда речи) на два порядка больше.
PERMUTATION_TIE_TOLERANCE = 1e-3


def _find_best_speaker_permutation(
    prev_probs: np.ndarray,
    curr_probs: np.ndarray,
    *,
    prev_off_overlap: np.ndarray | None = None,
    curr_off_overlap: np.ndarray | None = None,
) -> tuple[int, ...]:
    """Optimal permutation of the current window's speaker channels.

    *prev_probs*, *curr_probs* — матрицы (3, N_samples) на участке
    перекрытия скользящих окон.  Выходные каналы pyannote локальны для
    каждого окна (PIT-обучение): канал 1 первого окна может быть каналом 2
    следующего, поэтому перед аккумуляцией каналы надо «выровнять» по
    предыдущему окну.  Для K=3 всего 3! = 6 перестановок — чистый NumPy
    считает мгновенно, без тяжёлой зависимости SciPy.

    Участок перекрытия может не нести сигнала: участник молчал (пауза) или
    его реплика целиком в новой части окна.  Тогда несколько перестановок
    дают одинаковый счёт, и слепой выбор первой назначает молчащему каналу
    произвольный слот — возвращающийся после паузы голос заводит новую
    цепочку (дробление) или дописывается в чужую.  Совпадающие счёты
    разрешаются вторичным критерием: активный вне overlap канал curr должен
    наследовать слот, который нёс голос в prev-окне, а не пустой слот —
    активность вне overlap (*prev_off_overlap*, *curr_off_overlap* —
    суммарные вероятности каналов/слотов за пределами участка перекрытия)
    тогда единственный сигнал для таких каналов.  Без них совпадающие счёты
    разрешаются по-старому — первой перестановкой в лексикографическом
    порядке.
    """
    # Счёт в float64: float32-накопление на десятках тысяч сэмплов размывает
    # совпадающие счёты, и tie-фаза перестаёт их видеть.
    dot_matrix = np.matmul(
        prev_probs.astype(np.float64), curr_probs.T.astype(np.float64)
    )  # shape (3, 3)
    candidates: list[tuple[float, float, tuple[int, ...]]] = []
    for perm in itertools.permutations(range(3)):
        # perm[i] — канал текущего окна, соответствующий каналу i прошлого.
        score = sum(
            float(dot_matrix[i, perm[i]]) for i in range(len(perm))
        )
        tie = 0.0
        if prev_off_overlap is not None and curr_off_overlap is not None:
            tie = sum(
                float(curr_off_overlap[perm[i]]) * float(prev_off_overlap[i])
                for i in range(len(perm))
            )
        candidates.append((score, tie, perm))
    top = max(score for score, _tie, _perm in candidates)
    best_perm = candidates[0][2]
    best_tie = -float("inf")
    for score, tie, perm in candidates:
        if score < top - PERMUTATION_TIE_TOLERANCE:
            continue
        if tie > best_tie:
            best_tie = tie
            best_perm = perm
    return best_perm


def _pyannote_speaker_regions(
    session: Any,
    audio: np.ndarray,
    sample_rate: int,
    *,
    onset: float = PYANNOTE_ONSET,
    offset: float | None = None,
    min_duration_on_s: float = PYANNOTE_MIN_DURATION_S,
    min_duration_off_s: float = 0.0,
    pad_onset_s: float = 0.0,
    pad_offset_s: float = 0.0,
    window_duration_s: float = PYANNOTE_WINDOW_DURATION_S,
    window_step_s: float = PYANNOTE_WINDOW_STEP_S,
    cancel: Callable[[], None] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> list[tuple[str, float, float]]:
    """Run pyannote segmentation and return per-speaker speech regions.

    Implements the same windowing/decoding math as onnx-asr's ``PyAnnoteVad``
    (configurable sliding window with period *window_step_s*, per-speaker
    probability fusion), but keeps all speaker channels instead of collapsing
    them into one speech channel, and yields ``(speaker, start_s, end_s)``
    regions.  Бинаризация использует гистерезис onset/offset (когда *offset*
    задан), заполняет паузы короче *min_duration_off_s*, расширяет регионы на
    *pad_onset_s*/*pad_offset_s* и отбрасывает регионы короче *min_duration_on_s*.

    The ONNX graph outputs 7 frames per class: {no-speech}, {spk1}, {spk2},
    {spk3}, {spk1+spk2}, {spk1+spk3}, {spk2+spk3}; multi-speaker classes add
    their probability to each participating speaker.
    """
    window_size = max(1, round(window_duration_s * sample_rate))
    advance = max(1, round(window_step_s * sample_rate))
    if offset is None:
        offset = onset

    total = len(audio)
    if total == 0:
        return []

    starts: list[int] = []
    offset_index = 0
    while offset_index + window_size <= total:
        starts.append(offset_index)
        offset_index += advance
    if starts:
        if starts[-1] + window_size < total:
            # Pad the tail window like onnx-asr does.
            starts.append(total - window_size)
    elif total <= window_size:
        starts = [0]
    else:
        starts = [total - window_size]

    num_speakers = 3
    probs = [np.zeros(total, dtype=np.float32) for _ in range(num_speakers)]
    counts = [np.zeros(total, dtype=np.float32) for _ in range(num_speakers)]
    # Состояние выравнивания каналов: аккумуляторы *probs/counts* живут в
    # «глобальных» слотах, к которым привязано предыдущее окно.  Первое окно
    # задаёт базовую перестановку (identity).
    prev_window_probs: np.ndarray | None = None  # в глобальных слотах
    prev_start = 0

    def process(window: np.ndarray) -> np.ndarray:
        # ONNX input shape: (batch_size, num_channels, num_samples).
        logits = session.run(["logits"], {"input_values": window[None, None, :]})[0]
        output = np.exp(np.asarray(logits, dtype=np.float32))[0]
        merged = output.copy()
        # {spk1+spk2}, {spk1+spk3}, {spk2+spk3} contribute to both speakers.
        merged[:, 1] += output[:, 4] + output[:, 5]
        merged[:, 2] += output[:, 4] + output[:, 6]
        merged[:, 3] += output[:, 5] + output[:, 6]
        return merged

    for index, start in enumerate(starts):
        if cancel is not None and index % 4 == 0:
            cancel()
        window = audio[start : start + window_size]
        if window.shape[0] < window_size:
            window = np.pad(window, (0, window_size - window.shape[0]))
        merged = process(window)
        frames = merged.shape[0]
        # Frames map over the real window length, not stride * frames: the
        # last frame may be wider, and mocked/other models may return fewer
        # frames than the 270-sample stride implies.
        frame_samples = window_size / frames

        # Матрица вероятностей текущего окна (3, window_size) — каналы сети
        # (локальные, анонимные до сопоставления с прошлым окном).
        curr_win_probs = np.zeros((num_speakers, window_size), dtype=np.float32)
        for frame in range(frames):
            b = int(frame * frame_samples)
            e = min(int((frame + 1) * frame_samples), window_size)
            if e <= b:
                continue
            for local_spk in range(num_speakers):
                curr_win_probs[local_spk, b:e] = float(merged[frame, local_spk + 1])

        # PIT-выравнивание: каналы текущего окна сопоставляются с каналами
        # предыдущего на участке перекрытия.  Без этого голоса участников
        # перемешиваются на каждом шаге скользящего окна.
        if prev_window_probs is not None:
            overlap_end = min(prev_start + window_size, start + window_size, total)
            if overlap_end > start:
                slice_prev = prev_window_probs[:, start - prev_start : overlap_end - prev_start]
                slice_curr = curr_win_probs[:, 0 : overlap_end - start]
                # Активность каналов ВНЕ участка перекрытия: для каналов,
                # молчавших весь overlap (пауза, реплика целиком в новой
                # части окна), это единственный сигнал, по которому
                # разрешаются совпадающие счёты перестановок.
                prev_off_overlap = (
                    prev_window_probs[:, : start - prev_start].sum(axis=1)
                    + prev_window_probs[:, overlap_end - prev_start :].sum(axis=1)
                )
                curr_off_overlap = curr_win_probs[:, overlap_end - start :].sum(axis=1)
                perm = _find_best_speaker_permutation(
                    slice_prev,
                    slice_curr,
                    prev_off_overlap=prev_off_overlap,
                    curr_off_overlap=curr_off_overlap,
                )
                # perm[i] — локальный канал сети для глобального слота i.
                curr_win_probs = curr_win_probs[list(perm), :]

        # Аккумулируем выровненные вероятности в глобальные слоты.
        actual_len = min(window_size, total - start)
        for spk in range(num_speakers):
            probs[spk][start : start + actual_len] += curr_win_probs[spk, :actual_len]
            counts[spk][start : start + actual_len] += 1.0

        prev_window_probs = curr_win_probs
        prev_start = start
        if progress is not None:
            progress(
                0.55 * min((index + 1) / len(starts), 1.0),
                f"Анализ спикеров: окно {index + 1} из {len(starts)}",
            )

    # Region boundaries per raw speaker slot (sample indices).
    slot_regions: dict[int, list[tuple[int, int]]] = {}
    filter_off = int(min_duration_off_s * sample_rate)
    pad_on = int(pad_onset_s * sample_rate)
    pad_off = int(pad_offset_s * sample_rate)
    filter_on = int(min_duration_on_s * sample_rate)
    for spk in range(num_speakers):
        active = counts[spk] > 0
        averaged = np.divide(
            probs[spk], counts[spk], out=np.zeros_like(probs[spk]), where=active
        )
        if offset != onset:
            mask = _hysteresis_mask(averaged, onset, offset) & active
        else:
            mask = active & (averaged >= onset)
        slot_regions_for_spk = _regions_from_mask(
            mask,
            total,
            min_duration_off=filter_off,
            pad_onset=pad_on,
            pad_offset=pad_off,
            min_duration_on=filter_on,
        )
        if slot_regions_for_spk:
            slot_regions[spk] = slot_regions_for_spk

    if not slot_regions:
        return []

    # Drop slots whose total speech is negligible: the network sometimes
    # hallucinates a sub-second blip in one of its three slots, which would
    # otherwise steal a number from the real voices (the first voice then
    # gets labelled «Спикер 2»).
    slot_regions = {
        spk: regs
        for spk, regs in slot_regions.items()
        if sum(end - start for start, end in regs) / sample_rate >= MIN_SLOT_SPEECH_S
    }

    # Rename raw speaker slots to consecutive labels in order of first
    # temporal appearance: the network may pick any of its three slots (e.g.
    # classes 2 and 3 for two voices), but users expect the first person to
    # speak to be «Спикер 1», the next «Спикер 2», ...
    ordered = sorted(slot_regions.items(), key=lambda item: item[1][0][0])
    regions: list[tuple[str, float, float]] = []
    for number, (_spk, regs) in enumerate(ordered, start=1):
        label = f"Спикер {number}"
        regions.extend(
            (label, region_start / sample_rate, region_end / sample_rate)
            for region_start, region_end in regs
        )
    regions.sort(key=lambda item: item[1])
    return regions


def _embed(
    se: Any,
    clips: list[np.ndarray],
    *,
    cancel: Callable[[], None] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> np.ndarray:
    """Embed *clips* (1-D float32 arrays) and return an (N, dim) matrix."""
    usable: list[np.ndarray] = []
    for clip in clips:
        if clip.size < MIN_CLIP_SAMPLES:
            clip = np.pad(clip, (0, MIN_CLIP_SAMPLES - clip.size))
        usable.append(clip.astype(np.float32, copy=False))

    embeddings: list[np.ndarray] = []
    total = max(len(usable), 1)
    for offset in range(0, len(usable), EMBED_BATCH):
        if cancel is not None:
            cancel()
        batch = usable[offset : offset + EMBED_BATCH]
        # SeAdapter.embedding accepts a list of waveforms and returns (N, dim).
        result = np.asarray(se.embedding(batch), dtype=np.float32)
        if result.ndim == 1:
            result = result.reshape(1, -1)
        embeddings.append(result)
        if progress is not None:
            progress(
                0.9 * min((offset + len(batch)) / total, 1.0),
                f"Сравнение голосов: {offset + len(batch)} из {len(usable)}",
            )
    return np.vstack(embeddings)


def _embed_averaged(
    se: Any,
    clips: list[np.ndarray],
    *,
    sample_rate: int,
    cancel: Callable[[], None] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> np.ndarray:
    """Embeddings for possibly multi-speaker clips: mean of sub-window vectors.

    VAD-сегмент длиннее окна нередко содержит несколько реплик; один
    эмбеддинг такого куска «размазывается» между голосами и уводит
    кластеризацию.  Клип нарезается на окна по :data:`EMBED_WINDOW_S`
    (шаг — половина окна), каждый эмбеддится отдельно, вектор сегмента —
    среднее по окнам: доминирующий голос определяет направление, короткие
    вкрапления другого спикера лишь слегка смещают среднее.  Возвращается
    (N, dim) — по одному вектору на входной клип.
    """
    window = max(1, int(EMBED_WINDOW_S * sample_rate))
    step = max(1, window // 2)
    sub_clips: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []  # (первое окно, последнее+1) для клипа
    for clip in clips:
        clip = _normalize_clip_level(clip)
        if clip.size <= window:
            sub_clips.append(clip)
            spans.append((len(sub_clips) - 1, len(sub_clips)))
            continue
        first = len(sub_clips)
        for offset in range(0, max(1, clip.size - window + 1), step):
            piece = clip[offset : offset + window]
            if piece.size < MIN_CLIP_SAMPLES:
                piece = np.pad(piece, (0, MIN_CLIP_SAMPLES - piece.size))
            sub_clips.append(piece.astype(np.float32, copy=False))
        last = len(sub_clips)
        # Хвост, не покрытый последним окном (меньше окна).
        tail_start = (len(range(0, max(1, clip.size - window + 1), step)) - 1) * step + window
        if tail_start < clip.size:
            piece = clip[tail_start:]
            if piece.size < MIN_CLIP_SAMPLES:
                piece = np.pad(piece, (0, MIN_CLIP_SAMPLES - piece.size))
            sub_clips.append(piece.astype(np.float32, copy=False))
            last = len(sub_clips)
        spans.append((first, max(first + 1, last)))

    if not sub_clips:
        return np.zeros((0, 1), dtype=np.float32)

    window_embeddings = _embed(se, sub_clips, cancel=cancel, progress=progress)

    averaged: list[np.ndarray] = []
    for first, last in spans:
        vectors = window_embeddings[first:last]
        averaged.append(vectors.mean(axis=0))
    return np.vstack(averaged)


# --------------------------------------------------------------------------- #
# Голосовая кластеризация регионов (долгосрочная память тембра)
# --------------------------------------------------------------------------- #


def _split_off_captured(
    unit: np.ndarray, positions: list[int], threshold: float
) -> tuple[list[int], list[int]] | None:
    """Попытка разрезать кластер надвое: захватанный чужой голос отделяется.

    Разрез ищется 2-means от самой непохожей пары членов (при равенстве
    сходств с центрами член уходит в первый кусок).  Разрез принимается,
    только если он разделяет голоса: среднее сходство МЕЖДУ кусками ниже
    порога, а внутри каждого куска (между разными членами) — не ниже; иначе
    кластер однороден или внутри-голосовое сходство ниже порога, и делить
    его нельзя.  Возвращает (первый кусок, второй кусок) позиций или None.
    """
    size = len(positions)
    vectors = unit[positions]
    sims = vectors @ vectors.T
    centroid = vectors.mean(axis=0)
    centroid = centroid / max(float(np.linalg.norm(centroid)), 1e-12)
    # Стартовые центры: центроид кластера и самый далёкий от него член —
    # выбор по паре «самых непохожих» членов чувствителен к float-шуму на
    # симметричных векторах (бленды оверлапа равноудалены от чистых голосов).
    farthest = int(np.argmin(vectors @ centroid))
    c1 = centroid.copy()
    c2 = vectors[farthest].copy()
    mask = None
    for _ in range(20):
        to_first = (vectors @ c1) >= (vectors @ c2)
        if mask is not None and np.array_equal(to_first, mask):
            break
        mask = to_first
        if not mask.any() or mask.all():
            return None
        first_mean = vectors[mask].mean(axis=0)
        second_mean = vectors[~mask].mean(axis=0)
        c1 = first_mean / max(float(np.linalg.norm(first_mean)), 1e-12)
        c2 = second_mean / max(float(np.linalg.norm(second_mean)), 1e-12)
    if mask is None:
        return None
    first = [positions[k] for k in range(size) if mask[k]]
    second = [positions[k] for k in range(size) if not mask[k]]
    if not first or not second:
        return None
    cross_mean = float(sims[mask][:, ~mask].sum()) / (len(first) * len(second))
    if cross_mean >= threshold:
        return None
    for piece in (mask, ~mask):
        piece_size = int(piece.sum())
        if piece_size < 2:
            continue  # одиночный кусок тривиально связен
        inside = float(sims[piece][:, piece].sum()) - piece_size
        if inside / (piece_size * (piece_size - 1)) < threshold:
            return None
    return first, second


# Разница уровней (дБFS) между кластерами, при которой склейка в тупике
# дробления идёт по абсолютному полу, а не по долине попарных сходств: речь
# заметно тише обычной — низкий SNR, эмбеддинг шумный и даёт заниженное
# сходство даже внутри одного голоса.
QUIET_MERGE_DB = 10.0
# Абсолютный пол сходства для склейки пары «тихий кластер ↔ громкий».
QUIET_MERGE_FLOOR = 0.30


def _cluster_region_voices(
    embeddings: np.ndarray,
    threshold: float,
    min_cluster_size: int,
    *,
    cap: int = 16,
    levels: list[float] | None = None,
) -> list[int]:
    """Онлайн-кластеризация эмбеддингов регионов по времени.

    Классическая вторая ступень пайплайна pyannote.audio 3.x: сегментация
    даёт границы, тембр решает, сколько реально спикеров — лимита «три слота»
    нет.  Каждый регион (по порядку следования) присоединяется к кластеру с
    максимальным СРЕДНИМ сходством с его членами, если оно не ниже
    *threshold*; иначе открывает новый кластер (но не больше *cap* — иначе
    регион уходит ближайшему кластеру безусловно, что гасит патологическое
    дробление).  Среднее по членам, а не сходство с центроидом-средним:
    оба устойчивы к одиночным шумным регионам, но центроид, разбавленный
    блендами оверлапа (регионами со смешанным голосом), дотягивает до чужого
    голоса и захватывает его, не нарушив порог ни в одном отдельном решении;
    среднее попарных сходств бленды утянуть не могут.

    Совсем мелкие кластеры (не больше половины *min_cluster_size*) приклеиваются
    к ближайшему крупному целиком, по сходству центроидов: короткие реплики
    «мимо» порога — шум, а не новые спикеры; кластер, близкий к минимуму, —
    реальный малоречивый участник, и целиком приклеивать его к чужому голосу
    нельзя, а по-регионному приклеивание разъезжает один кластер между двумя
    крупными.
    Если крупных нет вовсе (порог выше внутри-голосового сходства — каждый
    регион открыл свой кластер), мелкие кластеры жадно склеиваются между
    собой по сходству центроидов: объединяется самая похожая пара, пока
    мелкие не исчезнут или лучшая пара не упадёт ниже долины попарных
    сходств (без долины — без порога); иначе дробление закреплялось бы
    навсегда, ведь приклеивание работает только при непустом списке
    «крупных».  После прохода назначения перепроверяются: центроид,
    разбавленный блендами оверлапа, дрейфует к чужому голосу и захватывает
    его, не нарушив порог ни в одном отдельном решении; кластер делится
    надвое, если разрез разделяет голоса (между кусками сходство ниже
    порога, внутри — не ниже), и разрезы применяются рекурсивно.
    Возвращает индекс кластера (0..k-1) для каждого эмбеддинга; номера
    упорядочены по первому появлению в записи.

    Центроидная (а не попарная агломеративная) схема выбрана осознанно:
    центроид кластера устойчив к шумным векторам отдельных коротких
    регионов — на реальных записях попарное сравнение рассыпало один голос
    на десятки кластеров, а здесь одного совпадения с «усреднённым голосом»
    достаточно, чтобы присоединить регион.

    *levels* — уровни регионов в дБFS (None — не учитывать).  В паре
    «тихий кластер ↔ громкий» сходство занижено даже внутри одного голоса
    (тихая речь — низкий SNR, эмбеддинг шумный), и бар долины держит
    осколки соло-записи отдельными «спикерами»: такая пара склеивается по
    абсолютному полу :data:`QUIET_MERGE_FLOOR`.
    """
    count = len(embeddings)
    if count == 0:
        return []
    norms = np.linalg.norm(embeddings, axis=1)
    norms[norms == 0.0] = 1.0
    unit = embeddings / norms[:, None]

    centroids: list[np.ndarray] = []
    members: list[list[np.ndarray]] = []
    assignment: list[int] = []
    for vector in unit:
        best_index = -1
        best_sim = -1.0
        for index, centroid in enumerate(centroids):
            sim = float(vector @ centroid)
            if sim > best_sim:
                best_sim = sim
                best_index = index
        if best_index < 0 or (best_sim < threshold and len(centroids) < cap):
            assignment.append(len(centroids))
            centroids.append(vector.copy())
            members.append([vector])
        else:
            assignment.append(best_index)
            members[best_index].append(vector)
            updated = np.mean(members[best_index], axis=0)
            centroids[best_index] = updated / max(float(np.linalg.norm(updated)), 1e-12)

    # Перепроверка захваченных голосов: центроид кластера дрейфовал к блендам
    # оверлапа и мог затянуть чужой голос, не нарушив порог ни в одном
    # отдельном решении.  Кластер делится надвое, если разрез разделяет
    # голоса: среднее сходство между кусками ниже порога, а внутри кусков —
    # не ниже; разрезы применяются рекурсивно до стабилизации.
    cluster_positions: list[list[int]] = [[] for _ in range(len(centroids))]
    for position, cluster in enumerate(assignment):
        cluster_positions[cluster].append(position)
    changed = True
    while changed:
        changed = False
        for index in range(len(cluster_positions)):
            positions = cluster_positions[index]
            if len(positions) < 2:
                continue
            split = _split_off_captured(unit, positions, threshold)
            if split is None:
                continue
            cluster_positions[index] = split[0]
            cluster_positions.append(split[1])
            changed = True

    assignment = [0] * count
    centroids = []
    for new_index, positions in enumerate(cluster_positions):
        for position in positions:
            assignment[position] = new_index
        mean = unit[np.asarray(positions, dtype=np.intp)].mean(axis=0)
        centroids.append(mean / max(float(np.linalg.norm(mean)), 1e-12))
    # Минимум «крупного» кластера масштабируется под длину записи.  Профильный
    # минимум калибровался на длинных совещаниях (сотни регионов); на короткой
    # записи — live-сессия, десятки секунд — регионов меньше минимума, «крупных»
    # кластеров не бывает, и вся приклейка осколков к главному голосу
    # отключается: соло-запись рвётся на 2-3 «спикера» из-за одной-двух краевых
    # фраз с шумным коротким эмбеддингом.  На длинных записях (регионов не
    # меньше 2×min_cluster_size) масштабирование ничего не меняет.
    effective_min = min(min_cluster_size, max(4, count // 2))
    sizes = [len(positions) for positions in cluster_positions]
    large = [index for index in range(len(centroids)) if sizes[index] >= effective_min]

    if not large and count >= effective_min and len(centroids) > 1:
        # Тупик дробления: порог выше внутри-голосового сходства сэмплов, ни
        # один регион не смог присоединиться к синглтону-центроиду, и «крупных»
        # кластеров нет — приклеивание молчит, дробление закрепляется навсегда
        # (регионов хватает минимум на один крупный кластер, но никто им не
        # стал).  Склеиваем самые похожие кластеры (жадно, по центроидам),
        # пока мелкие не исчезнут или лучшая пара не станет непохожей: «свои»
        # кластеры связаны сильнее «чужих», голоса не смешиваются.  Порог
        # склейки — долина попарных сходств (та же, что калибрует адаптацию
        # порога); долины нет — порог не добавляется, дробление навсегда хуже
        # возможного слияния малоречивых голосов.
        sims = unit @ unit.T
        valley = _pairwise_valley(sims[np.triu_indices(count, k=1)])
        glue_threshold = max(0.30, valley) if valley is not None else 0.0
        while len(cluster_positions) > 1:
            small = [
                index
                for index, positions in enumerate(cluster_positions)
                if len(positions) < effective_min
            ]
            if not small:
                break
            unit_centroids = [
                unit[np.asarray(positions, dtype=np.intp)].mean(axis=0)
                for positions in cluster_positions
            ]
            unit_centroids = [
                mean / max(float(np.linalg.norm(mean)), 1e-12)
                for mean in unit_centroids
            ]
            best_pair = (-1, -1)
            best_sim = -1.0
            for index in small:
                for other in range(len(cluster_positions)):
                    if other == index:
                        continue
                    sim = float(unit_centroids[index] @ unit_centroids[other])
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (index, other)
            index, other = best_pair
            if len(cluster_positions[other]) > len(cluster_positions[index]):
                index, other = other, index
            floor = glue_threshold
            if levels is not None and valley is not None:
                loudest_index = max(
                    levels[position] for position in cluster_positions[index]
                )
                loudest_other = max(
                    levels[position] for position in cluster_positions[other]
                )
                if abs(loudest_index - loudest_other) >= QUIET_MERGE_DB:
                    # Тихая сторона пары: эмбеддинг тихой речи ненадёжен (низкий
                    # SNR), его сходство с громким голосом занижено даже внутри
                    # одного человека (0.40-0.45 при разнице уровней 15-20 дБ) —
                    # бар долины держит осколки соло-записи отдельными голосами.
                    floor = min(floor, QUIET_MERGE_FLOOR)
            if best_sim < floor:
                break
            cluster_positions[index].extend(cluster_positions[other])
            del cluster_positions[other]
        assignment = [0] * count
        centroids = []
        for new_index, positions in enumerate(cluster_positions):
            for position in positions:
                assignment[position] = new_index
            mean = unit[np.asarray(positions, dtype=np.intp)].mean(axis=0)
            centroids.append(mean / max(float(np.linalg.norm(mean)), 1e-12))
        sizes = [len(positions) for positions in cluster_positions]
        large = [
            index for index in range(len(centroids)) if sizes[index] >= effective_min
        ]
    if large:
        # Приклеиваются только совсем мелкие кластеры (не больше половины
        # минимума) — короткие реплики «мимо» порога, шум.  Кластер, близкий
        # к минимуму, — реальный малоречивый участник: приклеивать его целиком
        # к чужому голосу нельзя.  Приклейка — ЦЕЛИКОМ, по сходству центроидов:
        # по-регионное назначение разъезжает мелкий кластер между двумя
        # крупными, и регионы одного человека получают разные метки.
        # Мелкий кластер из 2+ регионов клеится к ближайшему крупному, только
        # если он ближе к цели, чем к самому себе: иначе это самостоятельный
        # малоречивый голос, а не шум (Фархад основал свой кластер из 4
        # регионов, и приклейка возвращала его к ближайшему крупному —
        # кластеру Игоря, собрав одного человека из двух).  Одиночки клеятся
        # как раньше: их связность с самим собой не определена.
        #
        # Явно доминирующий голос (не меньше 2/3 всех регионов) меняет правило:
        # его осколки — одиночки и пары с шумным коротким эмбеддингом, чья
        # связность (одна попарная цифра) не показательна.  Такой осколок
        # клеится по полу: сходство с доминирующим голосом не ниже порога
        # минус допуск (реальный второй голос лежит заведомо ниже, ~0.3-0.4).
        glue_cap = max(1, effective_min // 2)
        dominant = next(
            (index for index in large if sizes[index] * 3 >= 2 * count), None
        )
        glue_floor = max(0.30, threshold - 0.10)
        targets: dict[int, int] = {}
        for cluster in range(len(centroids)):
            if sizes[cluster] > glue_cap:
                continue
            target = max(
                large, key=lambda index: float(centroids[cluster] @ centroids[index])
            )
            similarity = float(centroids[cluster] @ centroids[target])
            if dominant is not None:
                if similarity < glue_floor:
                    continue
            elif sizes[cluster] >= 2:
                positions = cluster_positions[cluster]
                vectors = unit[np.asarray(positions, dtype=np.intp)]
                piece_sims = vectors @ vectors.T
                piece_size = len(positions)
                own = (
                    float(piece_sims.sum()) - piece_size
                ) / (piece_size * (piece_size - 1))
                if similarity < own:
                    continue
            targets[cluster] = target
        for cluster, target in targets.items():
            for position, assigned in enumerate(assignment):
                if assigned == cluster:
                    assignment[position] = target

    cluster_of_root: dict[int, int] = {}
    result: list[int] = []
    for cluster in assignment:
        if cluster not in cluster_of_root:
            cluster_of_root[cluster] = len(cluster_of_root)
        result.append(cluster_of_root[cluster])
    return result


# Долина между распределениями «свой/чужой» в попарных сходствах считается
# реальной, если просвет между соседними отсортированными значениями не уже
# этой ширины: внутри сплошного распределения просветы порядка 0,01, пустой
# промежуток между распределениями — на порядок шире.
VALLEY_MIN_WIDTH = 0.02
# Доля пар ниже/выше долины: снизу должна лежать межспикерная масса (а не
# хвост распределения), сверху — «своя» масса (иначе делить нечего).
VALLEY_MIN_BELOW_SHARE = 0.15
VALLEY_MIN_ABOVE_SHARE = 0.02


def _pairwise_valley(vals: np.ndarray) -> float | None:
    """Середина долины между распределениями «свой/чужой» попарных сходств.

    Сходства сортируются, и между соседними значениями ищется самый широкий
    просвет, у которого ширина не меньше :data:`VALLEY_MIN_WIDTH`, снизу
    остаётся значимая масса пар (не хвост распределения), а сверху —
    значимая «своя» масса.  Возвращается середина просвета; если такого
    просвета нет (распределения перекрываются), долины в записи нет — None.
    """
    count = vals.size
    if count < 2:
        return None
    order = np.sort(vals)
    gaps = np.diff(order)
    below = np.arange(1, count) / count
    above = (count - np.arange(1, count)) / count
    qualified = np.flatnonzero(
        (gaps >= VALLEY_MIN_WIDTH)
        & (below >= VALLEY_MIN_BELOW_SHARE)
        & (above >= VALLEY_MIN_ABOVE_SHARE)
    )
    if qualified.size == 0:
        return None
    best = qualified[int(np.argmax(gaps[qualified]))]
    return float((order[best] + order[best + 1]) / 2.0)


def _adaptive_voice_threshold(
    embeddings: np.ndarray, threshold: float
) -> tuple[float, bool]:
    """Понизить порог для записей со сжатой тембровой информацией.

    На чистой речи эмбеддинги одного голоса стабильно дают сходство выше
    порога профиля.  Если 85-й перцентиль попарных сходств файла — типичная
    пара «своего» голоса — не достигает порога, тембровая информация в
    записи сжата (телефонная полоса, сильное сжатие, дальний микрофон):
    при профильном пороге даже типичные пары «своего» голоса не склеиваются,
    и один спикер рассыпается на несколько кластеров.  Триггером служит
    именно типичная пара, а не лучшая (95-й перцентиль): несколько
    почти-дублирующихся регионов держат p95 выше порога, хотя тупик
    дробления уже наступил.

    Порог ставится в «долину» между распределениями «свой/чужой» — в
    середину самого широкого просвета (:func:`_pairwise_valley`), но не
    ниже 0,30.  Калибровать понижение перцентилями общей массы пар
    (прежняя формула «p85 − 0,05») нельзя: на многоголосой записи «своих»
    пар лишь ~1/k массы, p85 общей массы лежит в межспикерном
    распределении, и порог опускается ниже долины — чужие голоса
    склеиваются.

    Если долины нет, понижение выполняется только для глубоко сжатых
    записей (типичная пара дальше 0,05 от порога профиля — прежняя
    формула).  Когда типичные пары почти дотягиваются до порога, запись не
    настолько сжата, чтобы оправдать понижение: заниженный порог склеивает
    голоса, потому что сэмплы чужого голоса лежат ближе к разросшемуся
    центроиду, чем чужие сэмплы друг к другу.  Возвращает (эффективный
    порог, был ли понижен).
    """
    count = len(embeddings)
    if count < 4:
        # Мало регионов — перцентили непоказательны, порог не трогаем.
        return threshold, False
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    unit = embeddings / norms
    sims = unit @ unit.T
    vals = sims[np.triu_indices(count, k=1)]
    if vals.size == 0:
        return threshold, False
    typical = float(np.percentile(vals, 85))
    if typical >= threshold:
        return threshold, False
    valley = _pairwise_valley(vals)
    if valley is not None:
        lowered = max(0.30, valley)
        if lowered < threshold:
            return lowered, True
        # Долина не ниже порога профиля — понижение не требуется.
        return threshold, False
    if typical >= threshold - 0.05:
        # Долины нет, а типичные пары почти дотягиваются до порога профиля:
        # любое понижение утапливает порог в межспикерной массе.
        return threshold, False
    lowered = max(0.30, typical - 0.05)
    return lowered, True


# Регионы короче этого не основывают кластеры и не обновляют центроиды.
# Эмбеддинг sub-second клипа шумный: на реальной записи 30 коротких вставок
# (медиана 0,94 с) из четырёх разных голосов дали попарное сходство 0,375 —
# ниже любого разумного порога, — но их было достаточно, чтобы выжить
# «крупным» кластером и не приклеиться ни к кому (мусорный «Спикер 2»
# в проверке пользователя).  Короткий регион присоединяется к кластеру
# с лучшим средним
# сходством по членам уже ПОСЛЕ кластеризации длинных: относительное
# сравнение кластеров устойчиво даже на шумном векторе.
SHORT_REGION_S = 1.2

# Регион, перекрытый чужими слотами на эту долю собственной длины и больше, —
# бленд (в клипе слышны два голоса): эмбеддинг — смесь, и такой регион не
# основывает кластер и не тянет центроид.  На записи с перебивками бленды
# основывали третий «мусорный» спикер (36 из 51 исправления пользователя)
# и стягивали к себе короткие вставки по argmax.  Бленды, как и короткие
# регионы, присоединяются ПОСЛЕ кластеризации чистых — по соседям во времени:
# осколок чужого предложения и перебивание относятся к голосам вокруг, а не
# к «усреднённой смеси».
OVERLAP_REGION_FRACTION = 0.5

# На сколько собственный голос ненадёжного региона должен обходить лучший
# соседний кластер, чтобы решение соседей было перебито: короткая вставка
# может принадлежать голосу, который не звучит ни до, ни после (встречная
# реплика третьего участника).  Абсолютное сходство sub-second клипа шумное,
# поэтому решение соседей меняется только при заметном отрыве.
UNRELIABLE_VOICE_MARGIN = 0.05


def _relabel_regions_by_voice(
    regions: list[tuple[str, float, float]],
    audio: np.ndarray,
    sample_rate: int,
    *,
    cpu_threads: int,
    threshold: float,
    min_cluster_size: int = 8,
    cancel: Callable[[], None] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[list[tuple[str, float, float]], Callable[[np.ndarray], str | None] | None]:
    """Разметить регионы pyannote реальными спикерами по тембру.

    Чистая сегментация pyannote — локальный акустический разметчик: связь
    голосов держится только на перекрытии скользящих окон, поэтому спикер,
    замолчавший дольше окна, возвращается под новым номером; а лимит в три
    слота не позволяет представить больше трёх голосов (слоты начинают
    переиспользоваться разными людьми, и склейка слотов сливает разных
    спикеров в одного).  Поэтому регионы сегментации эмбеддятся WeSpeaker и
    кластеризуются по тембру уже без лимита слотов: голос после паузы любой
    длины воссоединяется со своим кластером, а шесть или семь участников
    совещания получают шесть-семь меток.  Ненадёжные регионы — короткие
    (:data:`SHORT_REGION_S`, шумный эмбеддинг sub-second клипа) и бленды
    (:data:`OVERLAP_REGION_FRACTION`, в клипе слышны два голоса) — в
    кластеризации не участвуют: они основывают мусорные кластеры и стягивают
    к себе такие же ненадёжные.  Каждый присоединяется к кластеру соседнего
    во времени «чистого» региона с лучшим средним сходством по членам.

    Возвращает ``(размеченные регионы, ``assign_voice``)``.  ``assign_voice``
    — колбэк «клип → ближайшая метка по тембру» для кусков речи, оставшихся
    вне регионов pyannote; ``None`` — кластеризация не выполнялась (модель
    недоступна, один регион и т.п.).  Недоступность модели эмбеддингов —
    не ошибка стадии, а откат на цепочки слотов (с предупреждением в логе).
    """
    chains = {label for label, _start, _end in regions}
    if len(chains) < 2 and len(regions) < 2:
        # Один слот с одним регионом — один голос: кластеризация не нужна,
        # модель эмбеддингов не скачивается и не грузится.  Единственная
        # цепочка из нескольких регионов может скрывать разных людей: тихий
        # overlap не дал PIT сигнала, и слот был переиспользован после
        # паузы, — такие записи кластеризуются по тембру.
        return regions, None

    try:
        se = load_se(cpu_threads, repo_id=DEFAULT_SE_REPO)
    except DiarizationError as exc:
        log.warning("voice clustering unavailable (%s); slot chains kept", exc)
        return regions, None

    clips = []
    levels = []  # уровень региона в дБFS: тихие регионы дают ненадёжные векторы
    for _label, start_s, end_s in regions:
        start = int(start_s * sample_rate)
        end = max(int(end_s * sample_rate), start + 1)
        clip = audio[start:end]
        clips.append(clip)
        rms = float(np.sqrt(np.mean(clip.astype(np.float64) ** 2)))
        levels.append(20.0 * float(np.log10(max(rms, 1e-9))))

    def embed_progress(fraction: float, message: str) -> None:
        if progress is not None:
            # _embed_averaged шлёт 0..0.9 — раскладываем на 0.55..0.8.
            bounded = min(max(fraction, 0.0), 0.9)
            progress(0.55 + (bounded / 0.9) * 0.25, message)

    try:
        embeddings = _embed_averaged(
            se, clips, sample_rate=sample_rate, cancel=cancel, progress=embed_progress
        )
    except DiarizationCancelled:
        raise
    except Exception as exc:
        log.warning("voice clustering failed (%s); slot chains kept", exc)
        return regions, None

    effective_threshold, adapted = _adaptive_voice_threshold(embeddings, threshold)
    if adapted:
        log.warning(
            "voice embeddings are weakly separated (narrowband/degraded audio); "
            "voice threshold lowered %.2f -> %.2f",
            threshold,
            effective_threshold,
        )

    unit = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12
    )

    def _foreign_overlap_fraction(index: int) -> float:
        """Доля региона, покрытая чужими слотами (бленд = смесь голосов)."""
        label, start_s, end_s = regions[index]
        covered = 0.0
        for other_label, other_start, other_end in regions:
            if other_label == label:
                continue
            covered += max(0.0, min(end_s, other_end) - max(start_s, other_start))
        return min(covered / max(end_s - start_s, 1e-9), 1.0)

    overlap_fractions = [
        _foreign_overlap_fraction(index) for index in range(len(regions))
    ]
    core_positions = [
        index
        for index, (_label, start_s, end_s) in enumerate(regions)
        if end_s - start_s >= SHORT_REGION_S
        and overlap_fractions[index] < OVERLAP_REGION_FRACTION
    ]
    if len(core_positions) < 2:
        # «Чистых» регионов почти нет — кластеризуем все как раньше: выделять
        # ненадёжные не из чего, а кластер из одного вектора бессмыслен.
        core_positions = list(range(len(regions)))
    unreliable_positions = [
        index for index in range(len(regions)) if index not in set(core_positions)
    ]

    cluster_ids = [0] * len(regions)
    core_clusters = _cluster_region_voices(
        embeddings[core_positions],
        effective_threshold,
        min_cluster_size,
        levels=[levels[index] for index in core_positions],
    )
    members: dict[int, list[np.ndarray]] = {}
    for position_in_core, cluster in enumerate(core_clusters):
        original = core_positions[position_in_core]
        cluster_ids[original] = cluster
        members.setdefault(cluster, []).append(unit[original])

    def _mean_similarity(vector: np.ndarray, cluster: int) -> float:
        return float(np.mean([float(vector @ member) for member in members[cluster]]))

    for index in unreliable_positions:
        # Аргмакс без порога: абсолютное сходство ненадёжного клипа шумное,
        # но сравнение кластеров между собой устойчиво.  Кандидаты — кластеры
        # соседних «чистых» регионов во времени: осколок чужого предложения и
        # перебивание принадлежат одному из голосов вокруг, а не «усреднённой
        # смеси», которая иначе стягивает такие куски в мусорный кластер.
        _label, start_s, end_s = regions[index]
        before = [i for i in core_positions if regions[i][2] <= start_s]
        after = [i for i in core_positions if regions[i][1] >= end_s]
        candidates: set[int] = set()
        if before:
            candidates.add(cluster_ids[max(before, key=lambda i: regions[i][2])])
        if after:
            candidates.add(cluster_ids[min(after, key=lambda i: regions[i][1])])
        if not candidates:
            candidates = set(members)
        best_neighbor = max(
            candidates, key=lambda cluster: _mean_similarity(unit[index], cluster)
        )
        # Собственный голос клипа может быть заметно ближе, чем оба соседних
        # кластера: короткая вставка часто принадлежит голосу, который не
        # звучит ни до, ни после (встречная реплика третьего участника).
        # Соседи остаются выбором по умолчанию — абсолютное сходство
        # sub-second клипа шумное, — поэтому перебиваем решение соседей
        # только при заметном отрыве (:data:`UNRELIABLE_VOICE_MARGIN`).
        best_voice = max(
            members, key=lambda cluster: _mean_similarity(unit[index], cluster)
        )
        if best_voice is not best_neighbor and (
            _mean_similarity(unit[index], best_voice)
            > _mean_similarity(unit[index], best_neighbor) + UNRELIABLE_VOICE_MARGIN
        ):
            cluster_ids[index] = best_voice
        else:
            cluster_ids[index] = best_neighbor

    label_of_cluster = {cluster: f"Спикер {cluster + 1}" for cluster in members}

    def assign_voice(clip: np.ndarray) -> str | None:
        """Ближайший кластер по тембру клипа (для кусков вне регионов)."""
        vector = _embed_averaged(se, [clip], sample_rate=sample_rate)[0]
        norm = float(np.linalg.norm(vector))
        if norm <= 0.0:
            return None
        unit_vector = vector / norm
        return label_of_cluster[
            max(members, key=lambda cluster: _mean_similarity(unit_vector, cluster))
        ]

    labels = [label_of_cluster[cluster] for cluster in cluster_ids]
    return [
        (labels[position], region_start, region_end)
        for position, (_label, region_start, region_end) in enumerate(regions)
    ], assign_voice


def diarize_segments(
    segments: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    *,
    cpu_threads: int = 0,
    threshold: float = SIMILARITY_THRESHOLD,
    model_path: str | Path | None = None,
    repo_id: str | None = None,
    profile_id: str | None = None,
    profiles: DiarizationProfiles | None = None,
    cancel: Callable[[], None] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Assign speaker labels to *segments* in-place and return them.

    *audio* — float32 PCM array at *sample_rate* (16 kHz).

    Движок выбирается реестром по текстовому ID: ключом служит *repo_id*
    (например, ``pyannote-segmentation-3.0``) либо путь к локальной модели.
    Ключи с ``pyannote`` выбирают энд-тю-энд сегментацию (сеть сама решает,
    какой из трёх слотов говорит), остальные — эмбеддинги WeSpeaker с
    косинусной кластеризацией.

    *profiles* — набор групп гиперпараметров (None -> встроенные дефолты);
    *profile_id* — активная группа внутри набора (например, ``interview``).
    Новые группы без перезапуска подхватываются на уровне менеджера, который
    перечитывает YAML-файл при каждом запуске стадии.  *cancel* pollится
    между дорогими шагами, чтобы остановленная стадия не крутила worker.
    """
    if not segments:
        return segments

    engine_class = REGISTRY.engine_class_for(
        repo_id or (str(model_path) if model_path else "")
    )
    engine = engine_class(profiles=profiles, profile_id=profile_id)
    return engine.run_diarization(
        segments,
        audio,
        sample_rate,
        cpu_threads=cpu_threads,
        model_path=model_path,
        repo_id=repo_id,
        threshold=threshold,
        cancel=cancel,
        progress=progress,
    )


def _diarize_with_pyannote(
    segments: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    *,
    cpu_threads: int,
    model_path: str | Path | None,
    repo_id: str,
    group: PyannoteGroup | None = None,
    link: GigaamLink | None = None,
    voice_threshold: float = SIMILARITY_THRESHOLD,
    voice_min_regions: int = 8,
    cancel: Callable[[], None] | None,
    progress: Callable[[float, str], None] | None,
) -> list[dict[str, Any]]:
    """Label segments: pyannote finds turns, WeSpeaker voices count speakers.

    *group* — активная группа гиперпараметров (None -> встроенные дефолты);
    *link* — настройки связки с GigaAM (компенсация задержки CTC и допуск
    границ слов при голосовании);
    *voice_threshold* — косинусный порог тембровой кластеризации регионов;
    *voice_min_regions* — минимум регионов в кластере, чтобы считаться
    отдельным спикером (мелкие кластеры приклеиваются к ближайшему крупному).
    """
    if progress is not None:
        progress(0.0, "Загрузка модели спикеров")
    session = load_pyannote(cpu_threads, model_path=model_path, repo_id=repo_id)
    if cancel is not None:
        cancel()
    try:
        regions = _pyannote_speaker_regions(
            session,
            audio.astype(np.float32, copy=False),
            sample_rate,
            onset=group.onset if group else PYANNOTE_ONSET,
            offset=group.offset if group else None,
            min_duration_on_s=group.min_duration_on if group else PYANNOTE_MIN_DURATION_S,
            min_duration_off_s=group.min_duration_off if group else 0.0,
            pad_onset_s=group.pad_onset if group else 0.0,
            pad_offset_s=group.pad_offset if group else 0.0,
            window_duration_s=(
                group.window_duration if group else PYANNOTE_WINDOW_DURATION_S
            ),
            window_step_s=group.window_step if group else PYANNOTE_WINDOW_STEP_S,
            cancel=cancel,
            progress=progress,
        )
    except DiarizationCancelled:
        raise
    except Exception as exc:
        raise DiarizationError(f"Не удалось разобрать спикеров: {exc}") from exc

    if not regions:
        for segment in segments:
            segment["speaker"] = "Спикер 1"
        return segments

    # Долгосрочная память тембра: регионы pyannote кластеризуются по тембру
    # WeSpeaker (схема pyannote.audio 3.x) — без лимита трёх слотов.  Если
    # модель эмбеддингов недоступна — откат на цепочки слотов с предупреждением.
    regions, assign_voice = _relabel_regions_by_voice(
        regions,
        audio.astype(np.float32, copy=False),
        sample_rate,
        cpu_threads=cpu_threads,
        threshold=voice_threshold,
        min_cluster_size=voice_min_regions,
        cancel=cancel,
        progress=progress,
    )

    # A VAD segment may contain several speakers: Silero only splits at real
    # pauses, and a speaker change is often seamless.  Segments with token
    # timestamps are cut at speaker turns; each piece keeps the tokens that
    # fall inside its own time range, so the text is split correctly too.
    vote_delay_s = (link.ctc_delay_compensation_ms / 1000.0) if link else 0.0
    boundary_margin_s = (
        link.word_boundary_margin_ms / 1000.0 if link else TURN_TOLERANCE_S
    )
    segments = _split_at_speaker_turns(
        segments,
        regions,
        vote_delay_s=vote_delay_s,
        boundary_margin_s=boundary_margin_s,
    )
    if len(segments) > 1:
        log.info("speaker turns: %d segments after split", len(segments))

    # Longest overlap wins; ties prefer the earlier region.  Segments that
    # overlap nothing (short interjections in the pauses between regions)
    # continue the previous segment's speaker instead of jumping to the very
    # first region — a real speaker turn needs a new region to appear.
    total = max(len(segments), 1)
    previous_label: str | None = None
    for position, segment in enumerate(segments):
        if cancel is not None and position % 32 == 0:
            cancel()
        start = float(segment.get("start_s", 0.0))
        end = max(float(segment.get("end_s", start)), start)
        best_label: str | None = None
        best_overlap = 0.0
        for label, region_start, region_end in regions:
            overlap = min(end, region_end) - max(start, region_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = label
        if best_label is None and assign_voice is not None and segment.get("speaker") is None:
            # Дыра: под этот кусок речи pyannote региона не дал (короткая
            # вставка между регионами).  Вместо «продолжает предыдущего» —
            # тембр самого фрагмента: вставка часто принадлежит другому
            # голосу, и наследование метки гарантированно ошибается.
            start_sample = int(start * sample_rate)
            end_sample = max(int(end * sample_rate), start_sample + 1)
            best_label = assign_voice(audio[start_sample:end_sample])
        segment["speaker"] = (
            segment.get("speaker") or best_label or previous_label or regions[0][0]
        )
        previous_label = segment["speaker"]
        if progress is not None and (position % 32 == 0 or position + 1 == total):
            progress(
                0.8 + 0.2 * ((position + 1) / total),
                f"Разметка сегментов: {position + 1} из {len(segments)}",
            )

    # Fragments of the same speaker separated by short VAD pauses (a lone
    # «— Да.», a split utterance) read as separate turns — join them back.
    before_merge = len(segments)
    segments = _merge_same_speaker_segments(segments)
    if len(segments) < before_merge:
        log.info(
            "speaker merge: %d -> %d segments", before_merge, len(segments)
        )
    return segments


# A turn shorter than this is not split off: token-time jitter right at the
# boundary is already handled by midpoint voting, CTC delay compensation and
# single-word smoothing.  0.25 s (~one short word) keeps brief Russian
# interjections («Да.», «Угу.»): with 0.6 s a reply folded back into the
# interrupted monologue and lost its speaker.
MIN_TURN_S = 0.25

# Pyannote region edges jitter by up to a couple of frames (~200 ms), so a
# word whose midpoint lands in a gap between regions snaps to the nearest
# region within this distance instead of losing its speaker.
TURN_TOLERANCE_S = 0.2

# Consecutive segments of the same speaker separated by a pause shorter than
# this are merged: Silero VAD cuts at ~300 ms pauses, so a short «— Да.»
# interjection or a pause-broken utterance would otherwise stay a fragment.
MERGE_GAP_S = 0.5
# Never merge past the recognition stage's segment cap.
MAX_MERGED_SEGMENT_S = 30.0


def _merge_same_speaker_segments(
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge consecutive segments of the same speaker separated by a short pause.

    Silero VAD cuts utterances at short pauses (~300 ms) and pads the edges,
    so a speaker's continuous speech arrives as fragments — a lone «— Да.»
    between two parts of one utterance, for instance.  Adjacent segments with
    the same speaker label and a gap below :data:`MERGE_GAP_S` are joined
    (texts are concatenated with a space) until the merged piece reaches
    :data:`MAX_MERGED_SEGMENT_S`.  Runs after :func:`_split_at_speaker_turns`,
    so token fields are already stripped from the pieces.
    """
    if len(segments) < 2:
        return segments

    merged: list[dict[str, Any]] = []
    for segment in segments:
        start = float(segment.get("start_s", 0.0))
        end = max(float(segment.get("end_s", start)), start)
        speaker = segment.get("speaker")
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and speaker
            and previous.get("speaker") == speaker
            and start - float(previous.get("end_s", start)) < MERGE_GAP_S
            and end - float(previous.get("start_s", start)) <= MAX_MERGED_SEGMENT_S
        ):
            previous["text"] = (
                f"{str(previous.get('text') or '').strip()} "
                f"{str(segment.get('text') or '').strip()}".strip()
            )
            previous["end_s"] = end
            # Токены склеенного куска остаются годными для повторных запусков
            # диаризации, если декод конкатенации совпадает со слитным текстом:
            # стык обычно несёт ведущий-пробельный токен, но кусок может
            # начинаться и с середины слова — тогда токены роняются.
            previous_tokens = previous.get("tokens")
            segment_tokens = segment.get("tokens")
            if previous_tokens and segment_tokens:
                merged_tokens = [*previous_tokens, *segment_tokens]
                merged_times = [
                    *(previous.get("token_times") or []),
                    *(segment.get("token_times") or []),
                ]
                if len(merged_times) == len(merged_tokens) and _decode_tokens(
                    merged_tokens
                ).strip() == previous["text"].strip():
                    previous["tokens"] = merged_tokens
                    previous["token_times"] = merged_times
                else:
                    previous.pop("tokens", None)
                    previous.pop("token_times", None)
            else:
                previous.pop("tokens", None)
                previous.pop("token_times", None)
            continue
        merged.append(segment)
    return merged


# Same decoding rule as onnx-asr's ``DECODE_SPACE_PATTERN``: a token that is a
# lone space is dropped, spaces attached to a word boundary are kept as one.
_DECODE_SPACE_PATTERN = re.compile(r"\A\s|\s\B|(\s)\b")


def _decode_tokens(tokens: list[str]) -> str:
    return _DECODE_SPACE_PATTERN.sub(
        lambda match: " " if match.group(1) else "", "".join(tokens)
    ).strip()


def _token_midpoint(times: list[float], index: int, end_time: float) -> float:
    """Midpoint time of token *index* (tokens carry their start time)."""
    start = times[index]
    end = times[index + 1] if index + 1 < len(times) else end_time
    return (max(start, 0.0) + max(end, start)) / 2.0


def _token_starts_word(index: int, tokens: list[str]) -> bool:
    """True when token *index* begins a new word in the GigaAM stream.

    The vocabulary has no word-space tokens: a space is either a standalone
    ``" "`` token or a leading-space token like ``" как"``.  Letters and
    punctuation continue the current word.
    """
    token = tokens[index]
    if token == " ":
        # A standalone space opens the next word (if there is one).
        return index + 1 < len(tokens) and tokens[index + 1] != " "
    return token.startswith(" ")


def _split_at_speaker_turns(
    segments: list[dict[str, Any]],
    regions: list[tuple[str, float, float]],
    *,
    vote_delay_s: float = 0.0,
    boundary_margin_s: float = TURN_TOLERANCE_S,
) -> list[dict[str, Any]]:
    """Cut segments that span several speakers into per-speaker pieces.

    A segment is only split when it carries token timestamps (from the
    recognition stage).  Tokens are grouped into words, each word votes with
    the speaker of its middle tokens, single-word flips are smoothed away and
    micro-runs under :data:`MIN_TURN_S` fold into the previous piece — so one
    token straddling the boundary can neither tear a word apart nor spawn a
    useless fragment.  Regions overlapping in time are resolved in favour of
    the newly entering speaker, so an interruption inside a monologue is not
    swallowed by it.  Every remaining change of speaker starts a new piece
    with its own decoded text.  Segments without tokens are unchanged.

    *vote_delay_s* — компенсация задержки CTC-пика GigaAM: пик регистрируется
    позже фонемы (t_token = t_audio + Δt), поэтому точка голосования слова
    сдвигается **назад** на это значение (t_audio = t_token − Δt).
    *boundary_margin_s* — токен, попавший в зазор между регионами спикеров,
    привязывается к ближайшему краю, если тот не дальше допуска.
    """
    if not regions:
        return segments

    result: list[dict[str, Any]] = []
    for segment in segments:
        times = segment.get("token_times")
        tokens = segment.get("tokens")
        if not times or not tokens or len(times) != len(tokens):
            result.append(segment)
            continue

        times = list(times)
        tokens = list(tokens)
        start = float(segment.get("start_s", 0.0))
        end = max(float(segment.get("end_s", start)), start)

        def label_at(moment: float, default: str) -> tuple[str, bool]:
            # Point-in-region check: a moment inside a region belongs to that
            # speaker; tokens in a gap between regions snap to the nearest
            # region edge within a small tolerance — pyannote boundaries
            # jitter, and words right at a speaker turn must keep their
            # speaker instead of being folded into the previous one.
            #
            # Regions of different speakers may overlap in time (pyannote
            # marks both speakers active on an overlap): the first match in
            # the start-sorted list would always be the earlier monologue,
            # swallowing the interrupting speaker's words.  The overlap
            # therefore goes to the region whose START is nearest — the newly
            # entering speaker owns the interruption.  The second return value
            # flags the overlap zone: such words are protected from
            # single-word-flip smoothing (a one-word «Да.» is real speech).
            matching = [
                (label, region_start)
                for label, region_start, region_end in regions
                if region_start <= moment < region_end
            ]
            if len(matching) == 1:
                return matching[0][0], False
            if len(matching) > 1:
                matching.sort(key=lambda item: abs(moment - item[1]))
                return matching[0][0], True
            best_label = default
            best_distance = boundary_margin_s
            for label, region_start, region_end in regions:
                distance = min(abs(moment - region_start), abs(moment - region_end))
                if distance < best_distance:
                    best_label = label
                    best_distance = distance
            return best_label, False

        # One vote per token ("" = no region covers it), grouped into words.
        # The vote point is the token midpoint pulled *back* by the CTC peak
        # delay: the acoustic model registers a phoneme after it is spoken
        # (t_token = t_audio + delay), so t_audio = t_token − delay.  Clamped
        # so it never leaves the segment.
        labels: list[str] = []
        overlap_flags: list[bool] = []
        for index in range(len(tokens)):
            label, in_overlap = label_at(
                max(
                    start,
                    min(_token_midpoint(times, index, end) - vote_delay_s, end),
                ),
                "",
            )
            labels.append(label)
            overlap_flags.append(in_overlap)
        words: list[list[int]] = []
        for index in range(len(tokens)):
            if index == 0 or _token_starts_word(index, tokens):
                words.append([index])
            else:
                words[-1].append(index)

        word_labels: list[str] = []
        word_overlap: list[bool] = []
        for word in words:
            counted = Counter(
                label for label in (labels[index] for index in word) if label
            )
            best = counted.most_common(1)
            word_labels.append(best[0][0] if best else "")
            word_overlap.append(any(overlap_flags[index] for index in word))

        if not any(word_labels):
            # No region covers this segment at all.
            result.append(segment)
            continue

        # Words outside every region keep the surrounding speaker.
        first_label = next(label for label in word_labels if label)
        previous = ""
        for position, label in enumerate(word_labels):
            if not label:
                word_labels[position] = previous or first_label
            else:
                previous = label

        # Smooth single-word flips (label jitter right at the boundary) —
        # except words that confidently landed inside an overlap zone: a
        # one-word interruption («Да.») is real speech, not jitter.
        for position, label in enumerate(word_labels):
            if (
                0 < position < len(word_labels) - 1
                and not word_overlap[position]
                and word_labels[position - 1] == word_labels[position + 1]
                and word_labels[position - 1] != label
            ):
                word_labels[position] = word_labels[position - 1]

        # Runs of consecutive words with the same speaker; short runs fold
        # into the previous piece and repeated labels merge back together.
        runs: list[list[int]] = []
        for position, label in enumerate(word_labels):
            if runs and word_labels[runs[-1][0]] == label:
                runs[-1].append(position)
            else:
                runs.append([position])
        stable_runs: list[list[int]] = []
        for position, run in enumerate(runs):
            run_start = times[words[run[0]][0]]
            run_end = (
                times[words[runs[position + 1][0]][0]]
                if position + 1 < len(runs)
                else end
            )
            short = run_end - run_start < MIN_TURN_S
            same = (
                bool(stable_runs)
                and word_labels[stable_runs[-1][0]] == word_labels[run[0]]
            )
            if stable_runs and (short or same):
                stable_runs[-1].extend(run)
            else:
                stable_runs.append(list(run))

        pieces: list[dict[str, Any]] = []
        piece_start = start
        for run_position, run in enumerate(stable_runs):
            is_last = run_position + 1 == len(stable_runs)
            if is_last:
                piece_end = end
            else:
                next_first = words[stable_runs[run_position + 1][0]][0]
                piece_end = max(_token_midpoint(times, next_first, end), piece_start)
            piece_indices = [
                index for word_position in run for index in words[word_position]
            ]
            piece_tokens = [tokens[index] for index in piece_indices]
            pieces.append(
                {
                    **segment,
                    "start_s": piece_start,
                    "end_s": piece_end,
                    "speaker": word_labels[run[0]],
                    "text": _decode_tokens(piece_tokens),
                    # Токены куска остаются на нём: повторный запуск диаризации
                    # снова режет сегменты по спикерам (регионы от прогона к
                    # прогону меняются), и без таймингов токенов он этого не
                    # может.  В API их вырезает detail(), наружу они не текут.
                    "tokens": piece_tokens,
                    "token_times": [times[index] for index in piece_indices],
                }
            )
            if not is_last:
                piece_start = times[next_first]

        if len(pieces) == 1:
            # One speaker in this segment: keep the original bounds and text.
            pieces[0]["start_s"] = start
            pieces[0]["end_s"] = end
            pieces[0]["text"] = (
                str(segment.get("text") or "").strip() or pieces[0]["text"]
            )
        else:
            for piece in pieces:
                piece["text"] = piece["text"].strip() or "…"
        result.extend(pieces)
    return result


def _diarize_with_embeddings(
    segments: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    *,
    cpu_threads: int,
    threshold: float,
    model_path: str | Path | None,
    repo_id: str | None,
    group: WeSpeakerGroup | None = None,
    cancel: Callable[[], None] | None,
    progress: Callable[[float, str], None] | None,
) -> list[dict[str, Any]]:
    """Label segments with WeSpeaker embeddings + cosine clustering.

    *group* — активная группа гиперпараметров: косинусный порог, способ
    сравнения с кластером (``centroid`` — с усреднённым центроидом,
    ``average`` — со средним попарного сходства с членами) и минимальный
    размер кластера (мелкие кластеры приклеиваются к ближайшему крупному).
    """
    if not segments:
        return segments
    effective_threshold = group.threshold if group else threshold
    method = group.method if group else "centroid"
    min_cluster_size = group.min_cluster_size if group else 1

    clips: list[np.ndarray] = []
    embedded_indices: list[int] = []
    for index, segment in enumerate(segments):
        if cancel is not None and index % 32 == 0:
            cancel()
        start = round(float(segment.get("start_s", 0.0)) * sample_rate)
        end = round(float(segment.get("end_s", segment.get("start_s", 0.0))) * sample_rate)
        end = max(end, start + 1)
        clip = audio[start:end]
        if clip.size == 0:
            segment["speaker"] = "Спикер 1"
            continue
        clips.append(clip)
        embedded_indices.append(index)

    if not clips:
        return segments

    if progress is not None:
        progress(0.0, "Загрузка модели спикеров")
    se = load_se(cpu_threads, model_path=model_path, repo_id=repo_id)
    try:
        embeddings = _embed_averaged(
            se, clips, sample_rate=sample_rate, cancel=cancel, progress=progress
        )
    except DiarizationCancelled:
        raise
    except Exception as exc:  # onnx runtime/preprocessor failure
        raise DiarizationError(f"Не удалось сравнить голоса: {exc}") from exc

    # Unit vectors, one per embedded segment.
    unit_embeddings = [_normalize(embedding.reshape(-1)) for embedding in embeddings]

    # Cluster state: label -> (running centroid, member embeddings/counts).
    cluster_labels: list[str] = []
    cluster_centroids: list[np.ndarray] = []
    cluster_members: list[list[np.ndarray]] = []
    assignment: dict[int, str] = {}

    total_segments = max(len(embedded_indices), 1)
    for position, (segment_index, emb) in enumerate(
        zip(embedded_indices, unit_embeddings, strict=True)
    ):
        if cancel is not None and position % 32 == 0:
            cancel()
        best_idx: int | None = None
        best_sim = -1.0
        for i, centroid in enumerate(cluster_centroids):
            if method == "average" and len(cluster_members[i]) > 0:
                sim = float(
                    np.mean(
                        [ _cosine_similarity(emb, member) for member in cluster_members[i] ]
                    )
                )
            else:
                sim = _cosine_similarity(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_idx = i

        if best_idx is not None and best_sim >= effective_threshold:
            label = cluster_labels[best_idx]
            # Update centroid with running average of unit vectors.
            count = len(cluster_members[best_idx])
            cluster_centroids[best_idx] = _normalize(
                (cluster_centroids[best_idx] * count + emb) / (count + 1)
            )
            cluster_members[best_idx].append(emb)
        else:
            label = f"Спикер {len(cluster_labels) + 1}"
            cluster_labels.append(label)
            cluster_centroids.append(emb.copy())
            cluster_members.append([emb])

        assignment[segment_index] = label
        segments[segment_index]["speaker"] = label
        if progress is not None and (position % 32 == 0 or position + 1 == total_segments):
            progress(
                0.9 + 0.1 * ((position + 1) / total_segments),
                f"Группировка спикеров: {position + 1} из {len(embedded_indices)}",
            )

    # Attach clusters that stayed under min_cluster_size to the nearest
    # surviving cluster (singletons and glitches must not become speakers).
    if min_cluster_size > 1:
        sizes = {label: len(cluster_members[index]) for index, label in enumerate(cluster_labels)}
        large = [
            (cluster_labels[index], cluster_centroids[index])
            for index, label in enumerate(cluster_labels)
            if sizes[label] >= min_cluster_size
        ]
        small = [label for label, size in sizes.items() if size < min_cluster_size]
        if small and large:
            for segment_index, label in list(assignment.items()):
                if label in small:
                    emb = unit_embeddings[embedded_indices.index(segment_index)]
                    best_label, best_centroid = large[0]
                    best_sim = _cosine_similarity(emb, best_centroid)
                    for target_label, centroid in large[1:]:
                        sim = _cosine_similarity(emb, centroid)
                        if sim > best_sim:
                            best_sim, best_label = sim, target_label
                    assignment[segment_index] = best_label
                    segments[segment_index]["speaker"] = best_label
            _renumber_speakers(segments)

    return segments


def _renumber_speakers(segments: list[dict[str, Any]]) -> None:
    """Renumber labels in order of first temporal appearance, closing gaps.

    После приклеивания мелких кластеров нумерация может получить дыры
    («Спикер 1», «Спикер 3»); перенумерация делает её плотной и по-прежнему
    отсчитывает спикеров от первого голоса, который появился в записи.
    """
    first_appearance: dict[str, None] = {}
    for segment in segments:
        label = segment.get("speaker")
        if label and label not in first_appearance:
            first_appearance[label] = None
    mapping = {
        old: f"Спикер {number}"
        for number, old in enumerate(first_appearance, start=1)
    }
    for segment in segments:
        old = segment.get("speaker")
        if old in mapping:
            segment["speaker"] = mapping[old]


# ============================================================================
# Движки и реестр: Strategy/Registry поверх реализаций выше.
# ============================================================================


class BaseDiarizationEngine(ABC):
    """Abstract diarization engine: turns VAD segments into speaker labels.

    Конкретные движки (:class:`PyannoteSegmentationEngine`,
    :class:`WeSpeakerResNetEngine`) оборачивают свои реализации и подставляют
    активную группу гиперпараметров из :class:`DiarizationProfiles`.
    """

    #: Текстовый ID движка; его подстроки ищутся в ключе модели (repo_id или
    #: путь к локальной ONNX-папке).
    id: str = ""
    label: str = ""

    def __init__(
        self,
        profiles: DiarizationProfiles | None = None,
        profile_id: str | None = None,
    ) -> None:
        self._profiles = profiles
        self._profile_id = profile_id
        self._profile_cache: Any = None

    @abstractmethod
    def run_diarization(
        self,
        segments: list[dict[str, Any]],
        audio: np.ndarray,
        sample_rate: int,
        *,
        cpu_threads: int,
        model_path: str | Path | None,
        repo_id: str | None,
        threshold: float,
        cancel: Callable[[], None] | None,
        progress: Callable[[float, str], None] | None,
    ) -> list[dict[str, Any]]:
        """Lable *segments* in-place and return them."""

    def _log_missing_profile(self, exc: KeyError) -> None:
        log.warning(
            "diarization profile %r not found; falling back to the first one",
            exc.args[0] if exc.args else self._profile_id,
        )


class PyannoteSegmentationEngine(BaseDiarizationEngine):
    """PyAnnote 3.0 (границы и перекрытия) + WeSpeaker (тембр, без лимита слотов)."""

    id = "pyannote-segmentation-3.0"
    label = "PyAnnote 3.0 + WeSpeaker"

    def _resolve_group(self) -> PyannoteGroup | None:
        if not self._profiles:
            return None
        if self._profile_cache is None:
            try:
                self._profile_cache: PyannoteGroup | None = self._profiles.pyannote_group(
                    self._profile_id
                )
            except KeyError as exc:
                self._log_missing_profile(exc)
                self._profile_cache = self._profiles.pyannote[0]
        return self._profile_cache

    def run_diarization(
        self,
        segments: list[dict[str, Any]],
        audio: np.ndarray,
        sample_rate: int,
        *,
        cpu_threads: int,
        model_path: str | Path | None,
        repo_id: str | None,
        threshold: float,
        cancel: Callable[[], None] | None,
        progress: Callable[[float, str], None] | None,
    ) -> list[dict[str, Any]]:
        voice_threshold = threshold
        voice_min_regions = 8
        if self._profiles:
            try:
                voice_group = self._profiles.wespeaker_group(self._profile_id)
            except KeyError as exc:
                self._log_missing_profile(exc)
                voice_group = self._profiles.wespeaker[0]
            voice_threshold = voice_group.threshold
            # Регионы короче VAD-сегментов: минимум размера кластера
            # пересчитывается из профиля с понижающим коэффициентом.
            voice_min_regions = max(4, voice_group.min_cluster_size // 2)
        return _diarize_with_pyannote(
            segments,
            audio,
            sample_rate,
            cpu_threads=cpu_threads,
            model_path=model_path,
            repo_id=repo_id or PYANNOTE_REPO,
            group=self._resolve_group(),
            link=self._profiles.gigaam if self._profiles else None,
            voice_threshold=voice_threshold,
            voice_min_regions=voice_min_regions,
            cancel=cancel,
            progress=progress,
        )


class WeSpeakerResNetEngine(BaseDiarizationEngine):
    """Эмбеддинги WeSpeaker ResNet34 + косинусная кластеризация."""

    id = "wespeaker"
    label = "WeSpeaker ResNet34"

    def _resolve_group(self) -> WeSpeakerGroup | None:
        if not self._profiles:
            return None
        if self._profile_cache is None:
            try:
                self._profile_cache: WeSpeakerGroup | None = self._profiles.wespeaker_group(
                    self._profile_id
                )
            except KeyError as exc:
                self._log_missing_profile(exc)
                self._profile_cache = self._profiles.wespeaker[0]
        return self._profile_cache

    def run_diarization(
        self,
        segments: list[dict[str, Any]],
        audio: np.ndarray,
        sample_rate: int,
        *,
        cpu_threads: int,
        model_path: str | Path | None,
        repo_id: str | None,
        threshold: float,
        cancel: Callable[[], None] | None,
        progress: Callable[[float, str], None] | None,
    ) -> list[dict[str, Any]]:
        return _diarize_with_embeddings(
            segments,
            audio,
            sample_rate,
            cpu_threads=cpu_threads,
            threshold=threshold,
            model_path=model_path,
            repo_id=repo_id,
            group=self._resolve_group(),
            cancel=cancel,
            progress=progress,
        )


class DiarizationRegistry:
    """Реестр движков: выбор по текстовому ID или ключу модели.

    Подстрока ID движка ищется в ключе модели (repo_id с манифеста либо путь
    к локальной папке ONNX).  Ни один ключ не подошёл -> WeSpeaker (прежнее
    поведение для «custom»-моделей без подсказок в пути).
    """

    def __init__(self) -> None:
        self._engine_classes: dict[str, type[BaseDiarizationEngine]] = {}

    def register(self, engine_class: type[BaseDiarizationEngine]) -> None:
        self._engine_classes[engine_class.id] = engine_class

    def engine_class_for(self, model_key: str) -> type[BaseDiarizationEngine]:
        key = (model_key or "").lower()
        for engine_id, engine_class in self._engine_classes.items():
            if engine_id in key:
                return engine_class
        if "pyannote" in key:
            return self._engine_classes[PyannoteSegmentationEngine.id]
        return self._engine_classes[WeSpeakerResNetEngine.id]


REGISTRY = DiarizationRegistry()
REGISTRY.register(PyannoteSegmentationEngine)
REGISTRY.register(WeSpeakerResNetEngine)
