"""AI Recogniser desktop shell.

A thin WebView2 host around the local core: single instance, core lifecycle,
window, tray and autostart. No business logic lives here.

Usage:
    .\\.venv\\Scripts\\python.exe shell\\main.py
    .\\.venv\\Scripts\\python.exe shell\\main.py --smoke-test
    .\\.venv\\Scripts\\python.exe shell\\main.py --autostart status

Environment:
    AIREC_CORE_URL  use an already running core instead of spawning one
    AIREC_TOKEN     token for the external core (falls back to session.json)
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any
from urllib.parse import quote, urlsplit

import httpx

from airec.core.paths import APP_TITLE, AppPaths, resource_root
from airec.notify.windows_toast import show_queued_toast
from airec.version import __version__

try:  # `python -m shell.main`
    from shell import autostart
except ImportError:  # `python shell/main.py` puts shell/ itself on sys.path
    import autostart  # type: ignore[no-redef]

if TYPE_CHECKING:
    from airec.core.security import Session

LOG = logging.getLogger("airec.shell")

MUTEX_NAME = r"Local\AIRecogniser.Shell.v1"
ERROR_ALREADY_EXISTS = 183
CREATE_NO_WINDOW = 0x08000000
SW_RESTORE = 9
MB_ICONERROR = 0x10
MB_ICONINFORMATION = 0x40

CORE_SESSION_TIMEOUT_S = 40.0
CORE_HEALTH_TIMEOUT_S = 10.0
HEALTH_POLL_INTERVAL_S = 0.3
CORE_STOP_TIMEOUT_S = 5.0

LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 5

_logging_configured = False
_mutex_handle: int | None = None


class CoreError(RuntimeError):
    """The core could not be started or did not become healthy."""


@dataclass
class CoreHandle:
    base_url: str
    token: str
    port: int | None
    version: str
    pid: int | None = None
    process: subprocess.Popen[bytes] | None = None
    log_stream: IO[str] | None = None
    spawned: bool = False


# --------------------------------------------------------------------------- #
# Result navigation (used by toast actions and the airec:// protocol)
# --------------------------------------------------------------------------- #


def pending_nav_file(paths: AppPaths) -> Path:
    return paths.data / "pending-navigation.json"


def request_navigation(paths: AppPaths, job_id: str) -> None:
    """Ask the running shell to open *job_id*; safe for a second instance."""
    target = pending_nav_file(paths)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    payload = json.dumps({"job_id": job_id, "requested_at": time.time()}, ensure_ascii=False)
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, target)


def take_navigation(paths: AppPaths) -> str | None:
    target = pending_nav_file(paths)
    if not target.is_file():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        target.unlink(missing_ok=True)
        return None
    target.unlink(missing_ok=True)
    job_id = payload.get("job_id") if isinstance(payload, dict) else None
    return str(job_id) if job_id else None


def open_result_folder(paths: AppPaths, job_id: str) -> bool:
    folder = paths.results / job_id
    if not folder.is_dir():
        LOG.warning("result folder does not exist: %s", folder)
        return False
    try:
        os.startfile(str(folder))  # type: ignore[attr-defined]
        return True
    except OSError:
        LOG.exception("cannot open result folder %s", folder)
        return False


def handle_protocol_uri(paths: AppPaths, uri: str) -> tuple[str | None, bool]:
    """Parse ``airec://result/<id>`` / ``airec://folder/<id>``.

    Returns ``(job_id, handled)``.  Folder requests are handled immediately
    (Explorer opens even when the app is not running).  Ссылка без задачи
    (``airec://open`` — клик по уведомлению о сворачивании в трей) просто
    поднимает окно уже запущенного приложения.
    """
    parsed = urlsplit(uri)
    if parsed.scheme != "airec":
        LOG.warning("unsupported protocol URI: %s", uri)
        return None, False
    action = parsed.netloc.lower()
    job_id = parsed.path.strip("/").split("/")[0]
    if action == "folder":
        if not job_id:
            LOG.warning("protocol URI has no job id: %s", uri)
            return None, False
        return job_id, open_result_folder(paths, job_id)
    if action in {"result", "open", "job"}:
        if not job_id:
            activate_existing_window()
            return None, True
        request_navigation(paths, job_id)
        return job_id, False
    LOG.warning("unknown protocol action %r in %s", action, uri)
    return None, False


def job_needs_done_toast(
    status: str, pipeline_active: bool, previous: tuple[str, bool] | None
) -> bool:
    """Тост о завершении задачи: done/error, автоконвейер докрутился.

    ``previous`` — состояние задачи с прошлого опроса (статус, активен ли
    автоконвейер); ``None`` — задача появилась и завершилась между двумя
    опросами.  Повторный тост по уже отчитавшейся задаче не отправляется.
    """
    if status not in {"done", "error"} or pipeline_active:
        return False
    return previous is None or previous[0] not in {"done", "error"} or previous[1]


class NavigationWatcher:
    """Poll the pending-navigation file and route the WebView to a job."""

    def __init__(self, window: Any, paths: AppPaths) -> None:
        self._window = window
        self._paths = paths
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="navigation", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            job_id = take_navigation(self._paths)
            if job_id is None:
                continue
            try:
                self._window.show()
                self._window.evaluate_js(
                    f"window.location.href='/?job={quote(job_id, safe='')}'"
                )
                LOG.info("navigated to job %s", job_id)
            except Exception:
                LOG.debug("cannot navigate the window to job %s", job_id, exc_info=True)


class NotificationWatcher:
    """Watch core jobs and show native Windows toasts on completion."""

    def __init__(self, core: CoreHandle, tray: Any) -> None:
        self._core = core
        self._tray = tray
        self._stop = threading.Event()
        self._known: dict[str, str] = {}
        self._initialised = False
        self._notifications = True
        self._settings_at = 0.0
        self._thread = threading.Thread(target=self._run, name="notifications", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _refresh_setting(self) -> None:
        if time.monotonic() - self._settings_at < 10.0:
            return
        try:
            headers = {"Authorization": f"Bearer {self._core.token}"} if self._core.token else {}
            with httpx.Client(timeout=3.0, trust_env=False) as client:
                response = client.get(f"{self._core.base_url}/api/v1/settings", headers=headers)
            if response.status_code == 200:
                self._notifications = bool(response.json().get("notifications", True))
            self._settings_at = time.monotonic()
        except Exception:
            LOG.debug("cannot read notification settings", exc_info=True)

    def _run(self) -> None:
        headers = {"Authorization": f"Bearer {self._core.token}"} if self._core.token else {}
        with httpx.Client(
            timeout=httpx.Timeout(5.0, connect=2.0), trust_env=False
        ) as client:
            while not self._stop.wait(2.0):
                try:
                    response = client.get(
                        f"{self._core.base_url}/api/v1/jobs", headers=headers
                    )
                    if response.status_code != 200:
                        continue
                    items = response.json().get("items", [])
                except Exception:
                    LOG.debug("notification watcher: core is unavailable", exc_info=True)
                    continue

                self._refresh_setting()
                # The first successful poll is a baseline: jobs that already
                # finished before the app started must not produce toasts.
                # After that, an unseen job may complete between two polls, so
                # a missing previous state is treated as "new and finished".
                baseline = not self._initialised
                for job in items:
                    job_id = str(job.get("id") or "")
                    status = str(job.get("status") or "")
                    if not job_id or not status:
                        continue
                    # Тост уходит только когда весь автоконвейер (диаризация/
                    # саммари, запущенные распознавателем) докрутился —
                    # job_needs_done_toast объясняет условия.
                    active = bool(job.get("pipeline_active"))
                    previous = self._known.get(job_id)
                    self._known[job_id] = (status, active)
                    if baseline:
                        continue
                    if not job_needs_done_toast(status, active, previous):
                        continue
                    if not self._notifications:
                        continue
                    self._toast(job_id, str(job.get("filename") or ""), status == "error")
                self._initialised = True

    def _toast(self, job_id: str, filename: str, error: bool) -> None:
        try:
            from airec.notify.windows_toast import show_job_toast

            if show_job_toast(job_id, filename, error=error):
                return
        except Exception:
            LOG.debug("native toast failed", exc_info=True)
        try:
            if self._tray is not None:
                title = "Ошибка" if error else "Готово"
                self._tray.notify(f"{'Ошибка: ' if error else ''}{filename}", title)
        except Exception:
            LOG.debug("tray fallback notification failed", exc_info=True)


# --------------------------------------------------------------------------- #
# Logging, message boxes and single instance
# --------------------------------------------------------------------------- #


def setup_logging(paths: AppPaths, *, console: bool) -> Path:
    """Configure shell logging: 5 MB x 5 rotating file, plus console in dev."""
    global _logging_configured

    paths.logs.mkdir(parents=True, exist_ok=True)
    log_file = paths.logs / "shell.log"
    if _logging_configured:
        return log_file

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"
    )

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    if console and not getattr(sys, "frozen", False):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    # Keep the core probe noise out of the console and the log.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)

    _logging_configured = True
    return log_file


def message_box(text: str, *, error: bool = True) -> None:
    """Show a native MessageBox; fall back to stderr off Windows."""
    if os.name != "nt":
        print(text, file=sys.stderr)
        return
    flags = MB_ICONERROR if error else MB_ICONINFORMATION
    try:
        ctypes.windll.user32.MessageBoxW(None, text, APP_TITLE, flags)
    except Exception:
        LOG.exception("cannot show a message box")
        print(text, file=sys.stderr)


def acquire_single_instance() -> bool:
    """Create the named mutex. False means another shell instance is running."""
    global _mutex_handle
    if os.name != "nt":
        return True

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
    kernel32.CreateMutexW.restype = ctypes.c_void_p

    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    last_error = kernel32.GetLastError()
    if not handle:
        LOG.warning(
            "CreateMutexW failed (error %s); continuing without the guard", last_error
        )
        return True

    _mutex_handle = handle
    return last_error != ERROR_ALREADY_EXISTS


def activate_existing_window() -> bool:
    """Restore and focus the window of the first instance, if it can be found."""
    if os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.FindWindowW.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p)
        user32.FindWindowW.restype = ctypes.c_void_p
        user32.GetClassNameW.argtypes = (
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_int,
        )

        hwnd = user32.FindWindowW(None, APP_TITLE)
        if not hwnd:
            return False

        # Never touch Explorer windows for a folder that happens to share the
        # application title; pywebview's WinForms window has its own class.
        class_name = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, class_name, 256)
        if not class_name.value.startswith("WindowsForms10"):
            LOG.info(
                "ignoring window %r of class %r while activating the first instance",
                APP_TITLE,
                class_name.value,
            )
            return False

        user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        LOG.exception("cannot activate the existing window")
        return False


def _system_prefers_dark() -> bool:
    """Тема приложений Windows («Персонализация»); по умолчанию — светлая."""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        return int(value) == 0
    except OSError:
        return False


def apply_titlebar_theme(window: Any, dark: bool) -> bool:
    """Красит нативный заголовок окна в тему приложения (Windows 10 1809+).

    Тема UI живёт внутри WebView2 и до нативной рамки не дотягивается: без
    этого вызова Windows красит заголовок по своей общесистемной настройке,
    независимо от выбора пользователя в настройках приложения.
    """
    if os.name != "nt":
        return False
    try:
        native = getattr(window, "native", None)
        # Хэндл может быть ещё не создан (форму ещё не показывали); обращение
        # к .Handle из чужого потока до создания форсирует его — ждём.
        if native is None or not native.IsHandleCreated:
            return False
        # pythonnet: System.IntPtr не конвертируется через int(), только
        # .ToInt32() — как и сам pywebview (winforms.py: Handle.ToInt32()).
        hwnd = native.Handle.ToInt32()
    except Exception as exc:
        LOG.debug("cannot read the window handle for theming: %s", exc)
        return False
    value = ctypes.c_int(1 if dark else 0)
    # 20 — DWMWA_USE_IMMERSIVE_DARK_MODE; на ранних сборках Windows 10 атрибут
    # числился под номером 19, поэтому пробуем оба.
    result = 1
    for attribute in (20, 19):
        try:
            result = ctypes.windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                attribute,
                ctypes.byref(value),
                ctypes.sizeof(value),
            )
        except Exception as exc:
            LOG.debug("DwmSetWindowAttribute(%s) failed: %s", attribute, exc)
            result = 1
        if result == 0:
            break
    if result != 0:
        LOG.debug("cannot set title bar theme (hr=0x%08X)", result & 0xFFFFFFFF)
    return result == 0


# --------------------------------------------------------------------------- #
# Core lifecycle
# --------------------------------------------------------------------------- #


def repo_root() -> Path:
    """Repository root in development, install directory in a frozen build."""
    if getattr(sys, "frozen", False):
        return AppPaths.resolve().root
    return Path(__file__).resolve().parents[1]


def discard_stale_session(session_file: Path) -> None:
    """Remove session.json left behind by a crashed core."""
    import psutil

    from airec.core.security import read_session

    session = read_session(session_file)
    if session is None:
        return
    if not psutil.pid_exists(session.pid):
        with contextlib.suppress(OSError):
            session_file.unlink()
        LOG.info("removed a stale session.json (pid %s is gone)", session.pid)


def wait_health(base_url: str, *, timeout: float) -> bool:
    """Poll GET /healthz until the core answers or the timeout expires."""
    import httpx

    deadline = time.monotonic() + timeout
    last_error = "no response"
    with httpx.Client(timeout=2.0, trust_env=False) as client:
        while time.monotonic() < deadline:
            try:
                response = client.get(f"{base_url}/healthz")
                if response.status_code == 200 and response.json().get("status") == "ok":
                    return True
                last_error = f"HTTP {response.status_code}"
            except (httpx.HTTPError, ValueError) as exc:
                last_error = str(exc) or exc.__class__.__name__
            time.sleep(HEALTH_POLL_INTERVAL_S)
    LOG.warning("core health check failed: %s", last_error)
    return False


def core_health(base_url: str, token: str) -> dict[str, Any]:
    """Read /api/v1/health (version, pid, ui_built); {} when unavailable."""
    import httpx

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        with httpx.Client(timeout=5.0, trust_env=False) as client:
            response = client.get(f"{base_url}/api/v1/health", headers=headers)
            if response.status_code == 200:
                return dict(response.json())
    except (httpx.HTTPError, ValueError) as exc:
        LOG.warning("cannot read core health details: %s", exc)
    return {}


def _session_token(base_url: str, session_file: Path) -> str:
    """Reuse the token written by a local core when only AIREC_CORE_URL is set."""
    host = (urlsplit(base_url).hostname or "").lower()
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return ""
    from airec.core.security import read_session

    session = read_session(session_file)
    return session.token if session else ""


def _pid_is_descendant(pid: int, ancestor: int) -> bool:
    """True when `pid` is `ancestor` or one of its children.

    The venv's python.exe may be a launcher that spawns the real interpreter as
    a child, so Popen.pid and the pid written by the core can differ.
    """
    import psutil

    if pid == ancestor:
        return True
    try:
        return ancestor in {parent.pid for parent in psutil.Process(pid).parents()}
    except psutil.Error:
        return False


def _terminate_pid(pid: int) -> None:
    import psutil

    try:
        process = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    LOG.info("terminating core (pid %s)", pid)
    with contextlib.suppress(psutil.Error):
        process.terminate()
    try:
        process.wait(timeout=CORE_STOP_TIMEOUT_S)
        return
    except psutil.TimeoutExpired:
        LOG.warning("core did not exit after terminate; killing it")
    with contextlib.suppress(psutil.Error):
        process.kill()
    with contextlib.suppress(psutil.Error):
        process.wait(timeout=CORE_STOP_TIMEOUT_S)


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    """Stop our direct child (the venv launcher shim), if it is still alive."""
    if process.poll() is not None:
        return
    with contextlib.suppress(OSError):
        process.terminate()
    try:
        process.wait(timeout=CORE_STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=CORE_STOP_TIMEOUT_S)


def _terminate_tree(process: subprocess.Popen[bytes]) -> None:
    """Best-effort cleanup when the core pid was never obtained."""
    import psutil

    with contextlib.suppress(psutil.Error):
        for child in psutil.Process(process.pid).children(recursive=True):
            _terminate_pid(child.pid)
    _terminate_process(process)


def stop_core(handle: CoreHandle | None, paths: AppPaths) -> None:
    """Terminate the core we started and drop its session file (pid-guarded)."""
    if handle is None:
        return
    if handle.spawned:
        if handle.pid:
            _terminate_pid(handle.pid)
        if handle.process is not None:
            _terminate_process(handle.process)
    if handle.log_stream is not None:
        with contextlib.suppress(OSError):
            handle.log_stream.close()
        handle.log_stream = None
    if handle.pid:
        from airec.core.security import remove_session

        remove_session(paths.session_file, pid=handle.pid)
        LOG.info("core stopped (pid %s)", handle.pid)


def _wait_for_session(
    process: subprocess.Popen[bytes],
    session_file: Path,
    log_path: Path,
    spawn_time: float,
) -> Session:
    import psutil

    from airec.core.security import read_session

    deadline = time.monotonic() + CORE_SESSION_TIMEOUT_S
    while time.monotonic() < deadline:
        session = read_session(session_file)
        if session is not None and psutil.pid_exists(session.pid):
            if _pid_is_descendant(session.pid, process.pid):
                return session
            # The venv launcher may have been reparented already; a session
            # file that appeared after our spawn still belongs to this core.
            with contextlib.suppress(OSError):
                if session_file.stat().st_mtime >= spawn_time - 1.0:
                    return session
        code = process.poll()
        if code is not None and code != 0:
            raise CoreError(
                f"core exited with code {code} before writing session.json "
                f"(see {log_path})"
            )
        time.sleep(0.2)
    raise CoreError(
        f"core did not write session.json within {CORE_SESSION_TIMEOUT_S:.0f} s "
        f"(see {log_path})"
    )


def _spawn_core(paths: AppPaths) -> CoreHandle:
    discard_stale_session(paths.session_file)

    root = repo_root()
    env = os.environ.copy()
    frozen = getattr(sys, "frozen", False)
    if frozen:
        # The bundled exe is both the shell and the core worker.
        command = [sys.executable, "--core-worker"]
        env.pop("PYTHONPATH", None)
    else:
        app_dir = str(root / "app")
        python_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = app_dir + (os.pathsep + python_path if python_path else "")
        command = [sys.executable, "-m", "airec"]

    paths.logs.mkdir(parents=True, exist_ok=True)
    log_path = paths.logs / "core.out.log"
    log_stream = log_path.open("a", encoding="utf-8", buffering=1)

    LOG.info("starting core: %s (cwd=%s, log=%s)", subprocess.list2cmdline(command), root, log_path)
    spawn_time = time.time()
    try:
        process = subprocess.Popen(
            command,
            cwd=str(root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except OSError as exc:
        log_stream.close()
        raise CoreError(f"cannot start the core: {exc}") from exc

    core_pid: int | None = None
    try:
        session = _wait_for_session(
            process, paths.session_file, log_path, spawn_time
        )
        core_pid = session.pid
        base_url = f"http://127.0.0.1:{session.port}"
        if not wait_health(base_url, timeout=CORE_HEALTH_TIMEOUT_S):
            raise CoreError(
                f"core did not pass /healthz within {CORE_HEALTH_TIMEOUT_S:.0f} s "
                f"(see {log_path})"
            )
        return CoreHandle(
            base_url=base_url,
            token=session.token,
            port=session.port,
            version=session.version,
            pid=session.pid,
            process=process,
            log_stream=log_stream,
            spawned=True,
        )
    except BaseException:
        if core_pid is not None:
            _terminate_pid(core_pid)
        _terminate_tree(process)
        log_stream.close()
        raise


def start_core(paths: AppPaths) -> CoreHandle:
    """Attach to AIREC_CORE_URL or spawn `python -m airec` and wait for health."""
    external_url = os.environ.get("AIREC_CORE_URL", "").strip()
    if external_url:
        base_url = external_url.rstrip("/")
        token = os.environ.get("AIREC_TOKEN", "").strip() or _session_token(
            base_url, paths.session_file
        )
        LOG.info("using the external core at %s", base_url)
        if not wait_health(base_url, timeout=CORE_HEALTH_TIMEOUT_S):
            raise CoreError(f"the core at {base_url} is not responding")
        info = core_health(base_url, token)
        return CoreHandle(
            base_url=base_url,
            token=token,
            port=urlsplit(base_url).port,
            version=str(info.get("version", "")),
        )
    return _spawn_core(paths)


# --------------------------------------------------------------------------- #
# Tray and window state
# --------------------------------------------------------------------------- #


def _asset(name: str) -> Path | None:
    candidates = [
        resource_root() / "assets" / name,
        Path(__file__).resolve().parent / "assets" / name,
    ]
    if getattr(sys, "frozen", False):
        candidates.insert(0, Path(sys.executable).resolve().parent / "assets" / name)
    for path in candidates:
        if path.exists():
            return path
    return None


def _load_tray_image() -> Any:
    from PIL import Image, ImageDraw

    path = _asset("icon.png")
    if path is not None:
        try:
            with Image.open(path) as source:
                return source.convert("RGBA")
        except OSError:
            LOG.warning("cannot read the tray icon: %s", path)

    # Minimal fallback so the tray keeps working if assets are missing.
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 2, 61, 61), radius=15, fill=(15, 108, 189, 255))
    for x, height in ((18, 14), (26, 26), (34, 36), (42, 26), (50, 14)):
        draw.rounded_rectangle(
            (x, 32 - height / 2, x + 5, 32 + height / 2), radius=2, fill="white"
        )
    return image


def _noop(*_args: Any) -> None:
    return None


class TrayIcon:
    """pystray icon running in a daemon thread."""

    def __init__(self, window: Any, app: ShellApp) -> None:
        self._window = window
        self._app = app
        self._icon: Any = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        try:
            import pystray
        except ImportError:
            LOG.warning("pystray is not installed; running without a tray icon")
            return

        menu = pystray.Menu(
            pystray.MenuItem("Открыть", self._on_open, default=True),
            pystray.MenuItem("Реальное время", self._on_live),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Пауза очереди", _noop, enabled=False),
            pystray.MenuItem("Последний результат", _noop, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Настройки", self._on_settings),
            pystray.MenuItem("Выход", self._on_quit),
        )
        self._icon = pystray.Icon(
            "airec", _load_tray_image(), f"{APP_TITLE} — очередь: 0", menu
        )
        from airec.notify.notifier import set_icon

        set_icon(self._icon)
        self._thread = threading.Thread(target=self._run, name="tray", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._icon.run()
        except Exception:
            LOG.exception("tray icon failed")

    def _on_open(self, _icon: Any = None, _item: Any = None) -> None:
        self.show_window()

    def _on_settings(self, _icon: Any = None, _item: Any = None) -> None:
        self.show_window()
        try:
            self._window.evaluate_js("window.location.hash='#/settings'")
        except Exception:
            LOG.debug("cannot switch the window to the settings route", exc_info=True)

    def _on_live(self, _icon: Any = None, _item: Any = None) -> None:
        # Полная навигация с query-параметром (как ?job= у уведомлений):
        # UI открывает закладку «Реальное время» и сам запускает запись,
        # повторный клик при активной сессии не ломает её.
        self.show_window()
        try:
            self._window.evaluate_js("window.location.href='/?live=1'")
        except Exception:
            LOG.debug("cannot open the live page from the tray", exc_info=True)

    def _on_quit(self, _icon: Any = None, _item: Any = None) -> None:
        # Leave the pystray callback before stopping the icon to avoid deadlocks.
        threading.Thread(target=self._app.request_quit, name="quit", daemon=True).start()

    def show_window(self) -> None:
        try:
            self._window.show()
        except Exception:
            LOG.debug("cannot show the window", exc_info=True)

    def notify(self, message: str, title: str = APP_TITLE) -> None:
        if self._icon is None:
            return
        try:
            self._icon.notify(message, title)
        except Exception:
            LOG.debug("tray notification failed", exc_info=True)

    def stop(self) -> None:
        icon, self._icon = self._icon, None
        if icon is None:
            return
        try:
            icon.stop()
        except Exception:
            LOG.debug("cannot stop the tray icon", exc_info=True)


class ShellBridge:
    """Small JS API exposed to the embedded UI (window.pywebview.api)."""

    def __init__(self, app: ShellApp) -> None:
        self._app = app

    def quit(self) -> None:
        """Close the application completely (not just hide to tray)."""
        threading.Thread(target=self._app.request_quit, name="ui-quit", daemon=True).start()

    def minimize(self) -> None:
        """Hide the window to the tray."""
        with contextlib.suppress(Exception):
            self._app.window.hide()

    def set_titlebar_theme(self, dark: bool) -> dict[str, Any]:
        """Paint the native title bar to match the app theme (dark/light)."""
        applied = apply_titlebar_theme(self._app.window, bool(dark))
        return {"ok": applied}

    def open_result_folder(self, job_id: str) -> dict[str, Any]:
        """Open ``<data>/results/<job_id>`` in Explorer."""
        if not job_id:
            return {"ok": False, "error": "Не указан идентификатор задачи."}
        if open_result_folder(self._app.paths, job_id):
            return {"ok": True, "path": str(self._app.paths.results / job_id)}
        return {"ok": False, "error": "Папка результата ещё не создана."}

    def reveal_source(self, job_id: str) -> dict[str, Any]:
        """Show the original file of the job in Explorer."""
        if not job_id:
            return {"ok": False, "error": "Не указан идентификатор задачи."}
        headers = (
            {"Authorization": f"Bearer {self._app.core.token}"}
            if self._app.core.token
            else {}
        )
        try:
            response = httpx.post(
                f"{self._app.core.base_url}/api/v1/jobs/{job_id}/reveal-source",
                headers=headers,
                timeout=15.0,
                trust_env=False,
            )
        except Exception as exc:
            LOG.exception("cannot reveal the source of job %s", job_id)
            return {"ok": False, "error": f"Не удалось открыть расположение файла: {exc}"}
        if response.status_code == 200:
            return {"ok": True, "path": str(response.json().get("path", ""))}
        try:
            detail = response.json().get("detail") or response.text
        except ValueError:
            detail = response.text
        return {"ok": False, "error": str(detail)}

    def add_files(self) -> dict[str, Any]:
        """Native open dialog; returns full paths of the picked media files."""
        import webview

        file_types = (
            "Аудио и видео (*.mp3;*.mp4;*.m4a;*.wav;*.flac;*.ogg;*.opus;*.mkv;*.mov;*.webm;*.avi)",
            "Все файлы (*.*)",
        )
        window = self._app.window
        try:
            selection = window.create_file_dialog(
                webview.OPEN_DIALOG,
                allow_multiple=True,
                file_types=file_types,
            )
        except Exception as exc:
            LOG.exception("cannot show the open dialog")
            return {"ok": False, "error": f"Не удалось открыть диалог выбора: {exc}"}
        if not selection:
            return {"ok": True, "cancelled": True, "paths": []}
        paths = [
            str(item)
            for item in (selection if isinstance(selection, (list, tuple)) else [selection])
        ]
        return {"ok": True, "paths": [item for item in paths if item]}

    def watch_dropped_files(self) -> dict[str, Any]:
        """Map dropped file names to their full paths for the UI.

        WebView2 keeps the real paths of dropped files; pywebview delivers
        them only to Python (``FilesDropped``).  A document-level ``drop``
        listener stores ``name -> path`` in ``window.__airecDropPaths`` where
        the UI picks it up right after the browser drop event.
        """
        window = self._app.window

        def on_drop(event: dict[str, Any]) -> None:
            try:
                files = (event.get("dataTransfer") or {}).get("files") or []
                pairs = [
                    (file.get("name"), file.get("pywebviewFullPath"))
                    for file in files
                    if isinstance(file, dict) and file.get("name")
                ]
                js_array = json.dumps(
                    [{"name": name, "path": path} for name, path in pairs if path],
                    ensure_ascii=False,
                )
                window.evaluate_js(
                    f"window.__airecDropPaths = {js_array};"
                    "document.dispatchEvent(new CustomEvent('airec-drop-paths'));"
                )
            except Exception:
                LOG.exception("cannot store dropped file paths")

        try:
            window.dom.document.events.drop += on_drop
        except Exception:
            LOG.exception("cannot watch dropped files")
            return {"ok": False}
        return {"ok": True}

    def save_result(
        self, job_id: str, default_name: str = "", view: str = ""
    ) -> dict[str, Any]:
        """Ask for a target path with the native dialog and save the result.

        The format is derived from the extension of the file the user picked
        in the dialog (no separate format picker in the UI): an unknown or
        missing extension falls back to ``.txt``.
        """
        if not job_id:
            return {"ok": False, "error": "Не указан идентификатор задачи."}
        import webview

        extension_by_format = {
            ".txt": "txt",
            ".srt": "srt",
            ".vtt": "vtt",
            ".md": "md",
            ".markdown": "md",
            ".json": "json",
        }
        base = Path(default_name or "transcript.txt").name or "transcript.txt"
        file_types = (
            "Текст (*.txt)",
            "Субтитры SRT (*.srt)",
            "Субтитры VTT (*.vtt)",
            "Markdown (*.md)",
            "JSON (*.json)",
            "Все файлы (*.*)",
        )
        window = self._app.window
        try:
            selection = window.create_file_dialog(
                webview.SAVE_DIALOG,
                save_filename=base,
                file_types=file_types,
            )
        except Exception as exc:
            LOG.exception("cannot show the save dialog")
            return {"ok": False, "error": f"Не удалось открыть диалог сохранения: {exc}"}
        if not selection:
            return {"ok": False, "cancelled": True}
        target = selection[0] if isinstance(selection, (list, tuple)) else str(selection)
        # Формат определяет выбранное в диалоге расширение; «Все файлы» или
        # незнакомый суффикс означают обычный текст.
        fmt = extension_by_format.get(Path(target).suffix.lower(), "txt")
        headers = (
            {"Authorization": f"Bearer {self._app.core.token}"}
            if self._app.core.token
            else {}
        )
        try:
            response = httpx.post(
                f"{self._app.core.base_url}/api/v1/jobs/{job_id}/save",
                json={"path": target, "format": fmt, "view": view or "recognition"},
                headers=headers,
                timeout=30.0,
                trust_env=False,
            )
        except Exception as exc:
            LOG.exception("cannot save job %s", job_id)
            return {"ok": False, "error": f"Не удалось сохранить результат: {exc}"}
        if response.status_code != 200:
            try:
                detail = response.json().get("detail") or response.text
            except ValueError:
                detail = response.text
            return {"ok": False, "error": str(detail)}
        payload = response.json()
        return {"ok": True, "path": payload.get("path", target)}


class ShellApp:
    """Window/tray glue shared by the close handler and the tray menu."""

    def __init__(
        self,
        window: Any,
        core: CoreHandle,
        paths: AppPaths,
        *,
        close_to_tray: bool,
    ) -> None:
        self.window = window
        self.core = core
        self.paths = paths
        self.close_to_tray = close_to_tray
        self.tray = TrayIcon(window, self)
        self.nav_watcher: NavigationWatcher | None = None
        self.notifier: NotificationWatcher | None = None
        self._lock = threading.Lock()
        self._quitting = False
        self._cleaned_up = False
        self._tray_hint_shown = False

    @property
    def quitting(self) -> bool:
        return self._quitting

    def on_closing(self) -> bool:
        """pywebview closing hook: False cancels the close, True allows it."""
        if self._quitting:
            return True
        if not self.close_to_tray:
            self._quitting = True
            return True

        with contextlib.suppress(Exception):
            self.window.hide()
        if not self._tray_hint_shown:
            self._tray_hint_shown = True
            # Кликабельный тост вместо шарика pystray: клик по нему
            # открывает окно обратно (airec://open -> activate_existing_window).
            from airec.notify.windows_toast import show_tray_hint_toast

            if not show_tray_hint_toast():
                self.tray.notify("Приложение продолжает работать в трее")
        return False

    def request_quit(self) -> None:
        """Stop the tray and close the window; the main thread finishes cleanup."""
        with self._lock:
            if self._quitting:
                return
            self._quitting = True
        LOG.info("quit requested")
        self.tray.stop()
        with contextlib.suppress(Exception):
            self.window.destroy()

    def cleanup(self) -> None:
        with self._lock:
            if self._cleaned_up:
                return
            self._cleaned_up = True
        if self.nav_watcher is not None:
            self.nav_watcher.stop()
        if self.notifier is not None:
            self.notifier.stop()
        self.tray.stop()
        stop_core(self.core, self.paths)


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #


def run_gui(paths: AppPaths, args: argparse.Namespace) -> int:
    # Imported lazily so --help / --smoke-test / --autostart stay fast and work
    # even when WebView2 or pythonnet is unavailable.
    import webview

    from airec.core.config import load_settings

    # Opt-in CDP endpoint for automated UI checks; never enabled by default.
    debug_port = os.environ.get("AIREC_DEBUG_PORT", "").strip()
    if debug_port:
        try:
            webview.settings["REMOTE_DEBUGGING_PORT"] = int(debug_port)
            LOG.info("WebView2 remote debugging on 127.0.0.1:%s", debug_port)
        except ValueError:
            LOG.warning("ignoring invalid AIREC_DEBUG_PORT=%r", debug_port)

    settings = load_settings(paths.config_file)
    core = start_core(paths)
    LOG.info("core ready: version=%s port=%s", core.version, core.port)

    # Добавить файлы из контекстного меню в очередь (если переданы).
    if args.files:
        def enqueue_from_context_menu() -> None:
            queued = enqueue_files(core, args.files, core.token)
            if queued:
                show_queued_toast(
                    [Path(item).name for item in args.files], len(queued)
                )
            else:
                LOG.warning("could not enqueue context-menu files on first launch")
                message_box(
                    "Не удалось добавить файлы в очередь. "
                    "Откройте AI Recogniser и добавьте их вручную."
                )

        threading.Thread(
            target=enqueue_from_context_menu,
            name="context-menu-enqueue",
            daemon=True,
        ).start()

    app: ShellApp | None = None
    try:
        pending_job = take_navigation(paths)
        query = f"?job={quote(pending_job, safe='')}" if pending_job else ""
        fragment = f"#token={core.token}" if core.token else ""
        window = webview.create_window(
            APP_TITLE,
            f"{core.base_url}/{query}{fragment}",
            width=1200,
            height=800,
            min_size=(960, 640),
            background_color="#F3F3F3",
            # Explorer "Send to" / context-menu launches must not steal focus.
            # The tray icon still lets the user open the window later.
            hidden=bool(args.files),
        )
        app = ShellApp(window, core, paths, close_to_tray=settings.close_to_tray)
        window.events.closing += app.on_closing
        bridge = ShellBridge(app)
        with contextlib.suppress(Exception):
            window.expose(
                bridge.quit,
                bridge.minimize,
                bridge.open_result_folder,
                bridge.reveal_source,
                bridge.add_files,
                bridge.watch_dropped_files,
                bridge.save_result,
                bridge.set_titlebar_theme,
            )
        app.tray.start()
        app.nav_watcher = NavigationWatcher(window, paths)
        app.nav_watcher.start()
        app.notifier = NotificationWatcher(core, app.tray)
        app.notifier.start()

        def apply_initial_titlebar_theme() -> None:
            """Начальная тема заголовка из настроек, пока UI не уточнил её.

            Режим «Системная» резолвим по настройке Windows; UI затем пришлёт
            актуальное значение через мост при каждом изменении темы.
            """
            dark = settings.theme == "dark" or (
                settings.theme == "system" and _system_prefers_dark()
            )
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if apply_titlebar_theme(window, dark):
                    return
                time.sleep(0.1)
            LOG.warning("window handle never appeared; title bar theme not applied")

        icon = _asset("icon.ico")
        webview.start(
            apply_initial_titlebar_theme, debug=False, icon=str(icon) if icon else None
        )
        LOG.info("window loop finished")
        return 0
    finally:
        if app is not None:
            app.cleanup()
        else:
            stop_core(core, paths)


def run_smoke_test(paths: AppPaths) -> int:
    core: CoreHandle | None = None
    try:
        core = start_core(paths)
        info = core_health(core.base_url, core.token)
        payload = {
            "ok": True,
            "port": int(info.get("port") or core.port or 0),
            "version": str(info.get("version") or core.version or __version__),
            "ui_built": bool(info.get("ui_built", (paths.ui / "index.html").exists())),
        }
        LOG.info("smoke test passed: %s", payload)
        with contextlib.suppress(OSError, ValueError, AttributeError):
            print(json.dumps(payload, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        LOG.exception("smoke test failed")
        with contextlib.suppress(OSError, ValueError, AttributeError):
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1
    finally:
        stop_core(core, paths)


def enqueue_files(
    core: CoreHandle, files: list[str], token: str | None = None
) -> list[str]:
    """Add files to the core job queue via multipart upload.

    Returns list of job ids.  Errors are logged, not raised, so a context-menu
    launch never crashes the shell.
    """
    queued: list[str] = []
    for file_path in files:
        path = Path(file_path)
        if not path.is_file():
            LOG.warning("context-menu file not found: %s", file_path)
            continue
        try:
            with path.open("rb") as handle:
                files_payload = {"file": (path.name, handle, "application/octet-stream")}
                form_payload = {"original_path": str(path.resolve())}
                headers: dict[str, str] = {}
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                resp = httpx.post(
                    f"{core.base_url}/api/v1/jobs",
                    files=files_payload,
                    data=form_payload,
                    headers=headers,
                    timeout=300.0,
                    trust_env=False,
                )
            if resp.status_code == 202:
                job_id = resp.json().get("id")
                if job_id:
                    queued.append(job_id)
                    LOG.info("context-menu job queued: %s (%s)", job_id, path.name)
                else:
                    LOG.warning("job queued without id for %s", path.name)
            else:
                LOG.warning(
                    "cannot enqueue %s: HTTP %s %s",
                    path.name,
                    resp.status_code,
                    resp.text[:200],
                )
        except Exception as exc:  # never crash the shell on context-menu launch
            LOG.exception("cannot enqueue %s: %s", path.name, exc)
    return queued


def enqueue_files_via_running_instance(paths: AppPaths, files: list[str]) -> list[str]:
    """Forward context-menu files to the already running app.

    The second process never owns a core handle, so it uses ``session.json``
    written by the first instance.  The main window is never activated: the
    caller shows a toast for accepted files instead.
    """
    if not files:
        return []
    from airec.core.security import read_session

    session = read_session(paths.session_file)
    if session is None:
        return []
    base_url = f"http://127.0.0.1:{session.port}"
    core = CoreHandle(
        base_url=base_url,
        token=session.token,
        port=session.port,
        version=session.version,
    )
    # Explorer launches must not steal focus or navigate the main window.
    # The user only gets a toast that the files were accepted.
    return enqueue_files(core, files, session.token)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="AI Recogniser",
        description="AI Recogniser desktop shell: window, tray, core lifecycle, autostart.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="start the core, wait for /healthz, print one line of JSON and exit",
    )
    parser.add_argument(
        "--autostart",
        choices=("on", "off", "status"),
        metavar="{on,off,status}",
        help="manage autostart in HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run",
    )
    parser.add_argument(
        "--protocol",
        metavar="URI",
        help="обработать ссылку airec:// из кнопки уведомления",
    )
    parser.add_argument(
        "--version", action="version", version=f"{APP_TITLE} {__version__}"
    )
    parser.add_argument(
        "files",
        metavar="FILE",
        nargs="*",
        help="файл(ы) для добавления в очередь распознавания (контекстное меню)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    # In a frozen build the same exe hosts the core in a child process.
    # ``--server`` runs the core directly (headless UI server, e.g. via
    # Task Scheduler / systemd); everything after it goes to the core.
    if raw_args[:1] in (["--core-worker"], ["--server"]):
        from airec.__main__ import main as core_main

        return core_main(raw_args[1:])

    args = parse_args(raw_args)

    if args.autostart is not None:
        return autostart.run_cli(args.autostart)

    paths = AppPaths.resolve()
    try:
        paths.ensure()
    except OSError as exc:
        message = f"{APP_TITLE}: не удалось создать папку данных {paths.data}: {exc}"
        print(message, file=sys.stderr)
        if getattr(sys, "frozen", False):
            message_box(message)
        return 1

    log_file = setup_logging(paths, console=not args.smoke_test)
    LOG.info(
        "%s shell %s starting (frozen=%s, portable=%s, data=%s)",
        APP_TITLE,
        __version__,
        bool(getattr(sys, "frozen", False)),
        paths.portable,
        paths.data,
    )

    try:
        if args.smoke_test:
            return run_smoke_test(paths)

        if args.protocol:
            job_id, handled = handle_protocol_uri(paths, args.protocol)
            if handled:
                return 0
            if job_id is None:
                return 1

        if not acquire_single_instance():
            LOG.info("another shell instance is already running")
            if args.files:
                queued = enqueue_files_via_running_instance(paths, args.files)
                if queued:
                    LOG.info("forwarded %d file(s) to the running instance", len(queued))
                    show_queued_toast(
                        [Path(item).name for item in args.files], len(queued)
                    )
                    return 0
                LOG.warning("could not forward files to the running instance")
                message_box(
                    "Не удалось добавить файлы в очередь. "
                    "Откройте AI Recogniser и добавьте их вручную."
                )
                return 1
            if not activate_existing_window():
                message_box(f"{APP_TITLE} уже запущен.", error=False)
            return 0

        return run_gui(paths, args)
    except Exception as exc:
        LOG.exception("fatal shell error")
        message_box(
            f"Не удалось запустить {APP_TITLE}.\n\n{exc}\n\nПодробности: {log_file}"
        )
        return 1
    finally:
        logging.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
