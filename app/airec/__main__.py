"""Entry point: python -m airec [--host 127.0.0.1] [--port 0] [--no-auth].

Headless server mode: the same core serves the API and the built UI.  With
``--host`` other than loopback the core is reachable from other machines
(e.g. over Tailscale); the token stays mandatory, ``--no-auth`` is refused.
"""

from __future__ import annotations

import argparse
import faulthandler
import ipaddress
import logging
import os
import socket
import subprocess
import sys
from pathlib import Path

from airec.core.config import load_settings
from airec.core.logging import setup_logging
from airec.core.paths import AppPaths
from airec.core.security import Session, new_token, remove_session, write_session
from airec.version import __version__


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="airec", description="AI Recogniser core service")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address (127.0.0.1 = local only; 0.0.0.0 = all interfaces)",
    )
    parser.add_argument("--port", type=int, default=0, help="port (0 = random)")
    parser.add_argument("--data-dir", type=Path, default=None, help="override data directory")
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    parser.add_argument("--no-auth", action="store_true", help="disable API token (loopback only)")
    parser.add_argument("--version", action="version", version=f"AI Recogniser {__version__}")
    return parser.parse_args(argv)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.strip().lower() in {"", "localhost"}


def _is_cgnat(ip: str) -> bool:
    """Tailscale-адреса живут в 100.64.0.0/10 (RFC 6598)."""
    try:
        parts = [int(part) for part in ip.split(".")]
    except ValueError:
        return False
    return len(parts) == 4 and parts[0] == 100 and 64 <= parts[1] <= 127


def _tailscale_ip() -> str | None:
    """IP интерфейса Tailscale, если он есть; иначе None."""
    try:
        out = subprocess.run(
            ["tailscale", "ip", "-4"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        if out.returncode == 0:
            for token in out.stdout.split():
                if _is_cgnat(token.strip()):
                    return token.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    # Запасной путь: маршрут до CGNAT-адреса подскажет локальный IP Tailscale;
    # UDP connect ничего не отправляет, просто выбирает интерфейс маршрута.
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("100.100.100.100", 80))
            local = probe.getsockname()[0]
        finally:
            probe.close()
        if _is_cgnat(local):
            return local
    except OSError:
        pass
    return None


def _bind(host: str, port: int) -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    actual = sock.getsockname()[1]
    return sock, int(actual)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.data_dir is not None:
        os.environ["AIREC_DATA_DIR"] = str(args.data_dir)

    host = args.host.strip() or "127.0.0.1"
    if args.no_auth and not _is_loopback(host):
        print(
            f"--no-auth запрещён для внешнего адреса {host}: API и расшифровки "
            "остались бы без защиты. Уберите --no-auth или слушайте 127.0.0.1.",
            file=sys.stderr,
        )
        return 2

    paths = AppPaths.resolve()
    paths.ensure()
    log_file = setup_logging(paths.logs, args.log_level)
    faulthandler.enable(file=open(paths.logs / "crash.log", "a", encoding="utf-8"))  # noqa: SIM115

    settings = load_settings(paths.config_file)
    if _is_loopback(host):
        try:
            from airec.integrations.windows import apply as apply_windows_integration

            apply_windows_integration(settings)
        except Exception:  # registry integration must never prevent the core from starting
            logging.getLogger(__name__).exception("cannot apply Windows shell integration")

    auth_enabled = not args.no_auth and os.environ.get("AIREC_AUTH", "").lower() != "off"
    token = new_token() if auth_enabled else "dev-token"
    try:
        sock, port = _bind(host, args.port)
    except OSError as exc:
        print(f"cannot bind {host}:{args.port}: {exc}", file=sys.stderr)
        return 1

    session = Session.create(port=port, token=token, version=__version__)
    write_session(paths.session_file, session)

    from airec.api.app import create_app  # imported late so --help is fast

    app = create_app(
        settings=settings,
        paths=paths,
        token=token,
        auth_enabled=auth_enabled,
        port=port,
    )

    print(
        f"AI Recogniser {__version__} core: http://{host}:{port} (data: {paths.data})",
        file=sys.stderr,
    )
    print(f"log: {log_file}", file=sys.stderr)
    if not _is_loopback(host):
        print(f"локальный доступ: http://127.0.0.1:{port}/#token={token}", file=sys.stderr)
        tailscale = _tailscale_ip()
        if tailscale is not None:
            print(
                f"доступ через Tailscale: http://{tailscale}:{port}/#token={token}",
                file=sys.stderr,
            )
        else:
            print("Tailscale не обнаружен — доступ по IP этого компьютера в вашей сети.", file=sys.stderr)
    if not auth_enabled:
        print("WARNING: API auth is disabled (development mode)", file=sys.stderr)

    import uvicorn

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_config=None,
        access_log=False,
        lifespan="on",
    )
    server = uvicorn.Server(config)
    try:
        server.run(sockets=[sock])
    finally:
        remove_session(paths.session_file, pid=os.getpid())
        sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
