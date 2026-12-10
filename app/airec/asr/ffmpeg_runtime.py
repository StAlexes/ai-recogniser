"""On-demand FFmpeg runtime (LGPL) discovery and installation.

The application no longer ships FFmpeg.  The previously bundled ``imageio-ffmpeg``
binary was built with ``--enable-gpl --enable-version3``, which would have made
the whole distribution subject to the GPL even though the project is MIT.

Instead an **LGPL** shared build (BtbN FFmpeg-Builds, pinned autobuild) is
downloaded on demand into the writable application data directory the first time
a non-WAV file needs decoding.  PCM WAV input keeps working without FFmpeg.
Advanced users can also drop their own ``ffmpeg.exe`` into ``bin`` next to the
executable, or rely on ``PATH``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from airec.core.paths import AppPaths, app_root, resource_root
from airec.models.manifest import find_model, load_manifest, manifest_dir

log = logging.getLogger(__name__)

FFMPEG_ID = "ffmpeg-lgpl-x64"
FFMPEG_FILENAME = "ffmpeg-lgpl-x64.zip"

# BtbN FFmpeg-Builds, the rolling "latest" release of the stable 8.1 branch,
# LGPL shared (ffmpeg.exe + av*.dll); no --enable-gpl, no x264/x265.  Pinned
# autobuild tags are pruned upstream after a while, so the default URL follows
# "latest" and the archive is verified against the checksums.sha256 file BtbN
# publishes next to it (see _verify_published_checksum).
DEFAULT_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
    "ffmpeg-n8.1-latest-win64-lgpl-shared-8.1.zip"
)
CHECKSUMS_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/checksums.sha256"
)
DEFAULT_SHA256 = ""  # rolling asset: verified via checksums.sha256 instead
DEFAULT_SIZE_BYTES = 0  # rolling asset: no pinned size, sanity-checked instead
#: A floor well below any real LGPL-shared archive (~78 МБ), but above the
#: typical size of an HTML error page served in place of the zip.
MIN_ZIP_BYTES = 10_000_000

# Download attempts: the first two honour the system proxy configuration (for
# some users it is the only way out), the last one ignores it — a hanging or
# half-broken local proxy must not look like "no network".
DOWNLOAD_ATTEMPTS = 3
RETRY_DELAYS_S = (2.0, 5.0)
#: TLS handshake through a slow proxy chain can easily exceed 30 s.
CONNECT_TIMEOUT_S = 60.0

EXECUTABLE_NAMES = ("ffmpeg.exe", "ffmpeg")
ProgressCallback = Callable[[float, str], None]
CancelCallback = Callable[[], None]
CHUNK_BYTES = 1024 * 1024


class FfmpegInstallError(RuntimeError):
    """FFmpeg download/install error."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class FfmpegCancelled(RuntimeError):
    """The FFmpeg download was cancelled by the caller."""


def runtime_dir(paths: AppPaths) -> Path:
    """Writable directory for the downloaded FFmpeg runtime."""
    return paths.data / "runtime" / "ffmpeg"


def _candidate_dirs(paths: AppPaths | None = None) -> list[Path]:
    resolved = paths or AppPaths.resolve()
    candidates = [
        runtime_dir(resolved),
        resolved.bin,
        resolved.root / "bin",
        resource_root() / "bin",
        app_root() / "bin",
        app_root() / "_internal" / "bin",
    ]
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def find_ffmpeg(
    paths: AppPaths | None = None, custom: str | Path | None = None
) -> Path | None:
    """Return the first usable ``ffmpeg`` executable, or ``None``."""
    if custom:
        candidate = Path(custom).expanduser()
        if candidate.is_file():
            return candidate
        if candidate.is_dir():
            for name in EXECUTABLE_NAMES:
                found = candidate / name
                if found.is_file():
                    return found
    for directory in _candidate_dirs(paths):
        for name in EXECUTABLE_NAMES:
            found = directory / name
            if found.is_file():
                return found
    found = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    return Path(found) if found else None


def ffmpeg_installed(paths: AppPaths | None = None) -> bool:
    return find_ffmpeg(paths) is not None


def _runtime_entry() -> dict[str, Any]:
    try:
        manifest = load_manifest(manifest_dir())
        entry = find_model(manifest, FFMPEG_ID)
        if entry is not None:
            return entry
        for candidate in manifest.get("models", []):
            if candidate.get("id") == FFMPEG_ID:
                return candidate
    except (OSError, ValueError):
        log.debug("cannot read FFmpeg entry from manifest", exc_info=True)
    return {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _checksum_for(text: str, filename: str) -> str | None:
    """Extract the checksum for *filename* from a sha256sum-style listing."""
    wanted = filename.lower()
    for line in text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        name = parts[1].strip().lstrip("*").replace("\\", "/").rsplit("/", 1)[-1]
        if name.lower() == wanted:
            return parts[0]
    return None


def _verify_published_checksum(
    partial: Path, *, client: httpx.Client | None = None
) -> None:
    """Verify a rolling download against checksums.sha256 from the same release.

    The rolling "latest" asset is rebuilt upstream periodically, so a pinned
    hash cannot be kept in the code; BtbN publishes per-file checksums instead.
    """
    try:
        if client is not None:
            response = client.get(CHECKSUMS_URL)
        else:
            response = httpx.get(
                CHECKSUMS_URL,
                follow_redirects=True,
                timeout=httpx.Timeout(120.0, connect=CONNECT_TIMEOUT_S),
            )
    except httpx.HTTPError as exc:
        raise FfmpegInstallError(
            f"Не удалось скачать контрольные суммы FFmpeg: {exc}", retryable=True
        ) from exc
    if response.status_code != 200:
        raise FfmpegInstallError(
            f"Не удалось скачать контрольные суммы FFmpeg: HTTP {response.status_code}",
            retryable=True,
        )
    expected = _checksum_for(response.text, DEFAULT_URL.rsplit("/", 1)[-1])
    if expected is None:
        raise FfmpegInstallError("В контрольных суммах BtbN нет записи для архива FFmpeg.")
    if _sha256(partial).upper() != expected.upper():
        partial.unlink(missing_ok=True)
        raise FfmpegInstallError(
            "Контрольная сумма FFmpeg не совпадает. Скачайте FFmpeg заново."
        )


def install_ffmpeg_zip(zip_path: Path, paths: AppPaths) -> Path:
    """Extract the FFmpeg ``bin`` files (ffmpeg.exe + av*.dll) flat."""
    target = runtime_dir(paths)
    staging = target.with_name(target.name + ".tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as archive:
            extracted = 0
            for info in archive.infolist():
                if info.is_dir():
                    continue
                parts = Path(info.filename).parts
                name = parts[-1] if parts else ""
                if not name:
                    continue
                # BtbN archives keep the binaries under ``<root>/bin/``; a flat
                # archive has no directories at all.  Ignore headers, docs, etc.
                in_bin = "bin" in parts[:-1]
                is_flat = len(parts) == 1
                if not (in_bin or is_flat):
                    continue
                destination = staging / name
                with archive.open(info) as source, destination.open("wb") as out:
                    shutil.copyfileobj(source, out)
                extracted += 1
            if extracted == 0 or not any(
                (staging / name).is_file() for name in EXECUTABLE_NAMES
            ):
                raise FfmpegInstallError(
                    "В архиве FFmpeg не найден ffmpeg.exe. "
                    "Скачайте официальную LGPL-сборку BtbN."
                )
        shutil.rmtree(target, ignore_errors=True)
        os.replace(staging, target)
    except zipfile.BadZipFile as exc:
        # A truncated partial can slip past the size floor; checksums catch it
        # before install, but a custom manifest without sha must not crash raw.
        shutil.rmtree(staging, ignore_errors=True)
        raise FfmpegInstallError(
            "Архив FFmpeg повреждён. Скачайте FFmpeg заново."
        ) from exc
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    found = find_ffmpeg(paths)
    if found is None:
        raise FfmpegInstallError("FFmpeg установлен, но не найден после распаковки.")
    log.info("ffmpeg installed: %s", found)
    return found


def _stream_response(
    response: httpx.Response,
    target: Path,
    *,
    existing: int,
    notify: ProgressCallback,
    cancel: CancelCallback | None,
) -> None:
    """Write a (possibly resumed) streaming response to *target*."""
    if response.status_code == 200 and existing:
        existing = 0
        target.unlink(missing_ok=True)
    total_header = response.headers.get("content-length")
    total = (
        existing + int(total_header) if total_header and total_header.isdigit() else 0
    )
    downloaded = existing
    mode = "ab" if existing and response.status_code == 206 else "wb"
    with target.open(mode) as handle:
        for chunk in response.iter_bytes(CHUNK_BYTES):
            if cancel is not None:
                cancel()
            if not chunk:
                continue
            handle.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                notify(min(downloaded / total * 0.8, 0.8), "Скачивание FFmpeg")
    notify(0.82, "Проверка FFmpeg")


def _single_attempt(
    url: str,
    target: Path,
    *,
    trust_env: bool,
    progress: ProgressCallback | None,
    cancel: CancelCallback | None,
) -> None:
    """One download attempt; resumes a partial file via the Range header."""
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.stat().st_size if target.is_file() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    notify = progress or (lambda _value, _phase: None)
    http = httpx.Client(
        follow_redirects=True,
        timeout=httpx.Timeout(120.0, connect=CONNECT_TIMEOUT_S),
        trust_env=trust_env,
    )
    try:
        with http.stream("GET", url, headers=headers) as response:
            if response.status_code == 416 and existing:
                # Range past EOF: the partial file is already complete.
                return
            if response.status_code not in {200, 206}:
                raise FfmpegInstallError(
                    f"Не удалось скачать FFmpeg: HTTP {response.status_code}"
                )
            _stream_response(response, target, existing=existing, notify=notify, cancel=cancel)
    except httpx.TimeoutException as exc:
        raise FfmpegInstallError(f"Таймаут соединения: {exc}", retryable=True) from exc
    except httpx.HTTPError as exc:
        raise FfmpegInstallError(f"Ошибка сети: {exc}", retryable=True) from exc
    finally:
        http.close()


def _download_via_client(
    url: str,
    target: Path,
    *,
    client: httpx.Client,
    progress: ProgressCallback | None,
    cancel: CancelCallback | None,
) -> None:
    """Download through a caller-provided client (tests, custom transports)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.stat().st_size if target.is_file() else 0
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    notify = progress or (lambda _value, _phase: None)
    try:
        with client.stream("GET", url, headers=headers) as response:
            if response.status_code == 416 and existing:
                return  # the partial file is already complete
            if response.status_code not in {200, 206}:
                raise FfmpegInstallError(
                    f"Не удалось скачать FFmpeg: HTTP {response.status_code}"
                )
            _stream_response(response, target, existing=existing, notify=notify, cancel=cancel)
    except httpx.TimeoutException as exc:
        raise FfmpegInstallError(f"Таймаут соединения: {exc}", retryable=True) from exc
    except httpx.HTTPError as exc:
        raise FfmpegInstallError(f"Ошибка сети: {exc}", retryable=True) from exc


def _download(
    url: str,
    target: Path,
    *,
    progress: ProgressCallback | None,
    client: httpx.Client | None = None,
    cancel: CancelCallback | None = None,
) -> None:
    """Download *url* to *target* with retries and a proxy fallback.

    The first attempts use the system proxy configuration (``trust_env``):
    for users behind a mandatory proxy that is the only route out.  If the
    connection keeps failing — typically a TLS handshake that hangs inside a
    local proxy client while the network itself is fine — the final attempt
    bypasses the proxy settings entirely and connects directly.  A partial
    download is resumed between attempts via the Range header.  Only transient
    network errors (timeouts, broken connections) are retried; deterministic
    ones (HTTP status) fail immediately.
    """
    if client is not None:
        _download_via_client(
            url, target, client=client, progress=progress, cancel=cancel
        )
        return

    last_error: Exception | None = None
    for attempt in range(DOWNLOAD_ATTEMPTS):
        if cancel is not None:
            cancel()
        trust_env = attempt < DOWNLOAD_ATTEMPTS - 1
        if attempt > 0:
            delay = RETRY_DELAYS_S[min(attempt - 1, len(RETRY_DELAYS_S) - 1)]
            log.warning(
                "ffmpeg download attempt %d failed (%s); retrying in %.0f s %s",
                attempt,
                last_error,
                delay,
                "direct (no proxy)" if not trust_env else "",
            )
            time.sleep(delay)
        try:
            _single_attempt(
                url,
                target,
                trust_env=trust_env,
                progress=progress,
                cancel=cancel,
            )
            return
        except FfmpegCancelled:
            raise
        except FfmpegInstallError as exc:
            # Deterministic failures (HTTP status) are not retried.
            if not exc.retryable:
                raise
            last_error = exc
    raise FfmpegInstallError(
        f"Не удалось скачать FFmpeg после {DOWNLOAD_ATTEMPTS} попыток: {last_error}"
    )


def ensure_ffmpeg(
    paths: AppPaths,
    *,
    progress: ProgressCallback | None = None,
    client: httpx.Client | None = None,
    cancel: CancelCallback | None = None,
    force: bool = False,
) -> Path:
    """Return an installed ffmpeg, downloading the LGPL build on first use."""
    found = find_ffmpeg(paths)
    if found is not None and not force:
        return found

    entry = _runtime_entry()
    url = str(entry.get("url") or DEFAULT_URL)
    expected_sha = str(entry.get("sha256") or DEFAULT_SHA256).upper()
    expected_size = int(entry.get("size_bytes") or DEFAULT_SIZE_BYTES)
    filename = str(entry.get("filename") or FFMPEG_FILENAME)
    partial = paths.temp / f"{filename}.partial"
    notify = progress or (lambda _value, _phase: None)

    skip_download = False
    if partial.is_file():
        partial_size = partial.stat().st_size
        if expected_size and partial_size > expected_size:
            partial.unlink(missing_ok=True)
        elif expected_size and partial_size == expected_size:
            # A previous attempt downloaded the whole archive but crashed
            # before verification.  Do not send a Range request at EOF (416).
            skip_download = True
    if not skip_download:
        _download(url, partial, progress=progress, client=client, cancel=cancel)
    if cancel is not None:
        cancel()
    notify(0.86, "Проверка размера FFmpeg")
    if expected_size:
        if partial.stat().st_size != expected_size:
            partial.unlink(missing_ok=True)
            raise FfmpegInstallError(
                "Размер скачанного FFmpeg не совпадает с ожидаемым. Повторите скачивание."
            )
    elif partial.stat().st_size < MIN_ZIP_BYTES:
        partial.unlink(missing_ok=True)
        raise FfmpegInstallError(
            "Скачанный FFmpeg подозрительно мал. Повторите скачивание."
        )
    if expected_sha:
        notify(0.9, "Проверка контрольной суммы FFmpeg")
        actual = _sha256(partial)
        if actual.upper() != expected_sha:
            partial.unlink(missing_ok=True)
            raise FfmpegInstallError(
                "Контрольная сумма FFmpeg не совпадает. Скачайте FFmpeg заново."
            )
    elif "/download/latest/" in url:
        notify(0.9, "Проверка контрольной суммы FFmpeg")
        _verify_published_checksum(partial, client=client)
    notify(0.94, "Установка FFmpeg")
    found = install_ffmpeg_zip(partial, paths)
    partial.unlink(missing_ok=True)
    notify(1.0, "FFmpeg готов")
    return found
