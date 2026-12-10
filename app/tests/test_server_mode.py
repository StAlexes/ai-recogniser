"""Серверный режим ядра: --host, --no-auth только для loopback, Tailscale."""

from __future__ import annotations

import socket

import pytest

from airec.__main__ import _bind, _is_cgnat, _is_loopback, _parse_args, _tailscale_ip, main


def test_parse_args_host_default() -> None:
    args = _parse_args([])
    assert args.host == "127.0.0.1"
    assert args.port == 0


def test_is_loopback() -> None:
    assert _is_loopback("127.0.0.1")
    assert _is_loopback("localhost")
    assert _is_loopback("")
    assert not _is_loopback("0.0.0.0")
    assert not _is_loopback("100.115.92.25")


def test_is_cgnat() -> None:
    assert _is_cgnat("100.64.0.1")
    assert _is_cgnat("100.115.92.25")
    assert _is_cgnat("100.127.255.255")
    assert not _is_cgnat("100.63.0.1")
    assert not _is_cgnat("100.128.0.1")
    assert not _is_cgnat("192.168.1.1")
    assert not _is_cgnat("не-ip")


def test_tailscale_ip_prefers_cli_and_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    class Out:
        returncode = 0
        stdout = "100.115.92.25\n10.0.0.5\n"

    monkeypatch.setattr("airec.__main__.subprocess.run", lambda *a, **kw: Out())
    assert _tailscale_ip() == "100.115.92.25"

    def boom(*a: object, **kw: object) -> None:
        raise OSError("no tailscale")

    monkeypatch.setattr("airec.__main__.subprocess.run", boom)
    # Запасной путь через UDP connect: если Tailscale-маршрута нет, вернётся None.
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: None)
    monkeypatch.setattr(
        socket.socket, "getsockname", lambda self: ("192.168.1.10", 0), raising=False
    )
    assert _tailscale_ip() is None


def test_no_auth_refused_on_external_host(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # data-dir подменяем, чтобы main() не трогал реальные данные пользователя.
    monkeypatch.setenv("AIREC_DATA_DIR", str(tmp_path))
    code = main(["--host", "0.0.0.0", "--no-auth", "--port", "0"])
    assert code == 2
    assert "запрещён" in capsys.readouterr().err


def test_bind_on_random_port() -> None:
    sock, port = _bind("127.0.0.1", 0)
    try:
        assert port > 0
    finally:
        sock.close()
