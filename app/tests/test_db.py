import sqlite3

from airec.core.db import Database


def test_database_retries_open_when_schema_is_locked(tmp_path, monkeypatch):
    """Блокировка чужим ядром на старте — пауза и повтор, а не падение."""
    real_init = Database._init_schema
    state = {"calls": 0}
    sleeps: list[float] = []

    def flaky(self, conn):
        state["calls"] += 1
        if state["calls"] == 1:
            raise sqlite3.OperationalError("database is locked")
        real_init(self, conn)

    monkeypatch.setattr(Database, "_init_schema", flaky)
    monkeypatch.setattr("airec.core.db.time.sleep", lambda seconds: sleeps.append(seconds))

    db = Database(tmp_path / "jobs.sqlite")
    try:
        assert state["calls"] == 2
        assert sleeps == [2.0]
        row = db._conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
        assert row is not None
    finally:
        db.close()


def test_database_gives_up_after_three_attempts(tmp_path, monkeypatch):
    """Исчерпание попыток пробрасывает исходную ошибку дальше."""
    sleeps: list[float] = []

    def always_locked(self, conn):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Database, "_init_schema", always_locked)
    monkeypatch.setattr("airec.core.db.time.sleep", lambda seconds: sleeps.append(seconds))

    try:
        Database(tmp_path / "jobs.sqlite")
    except sqlite3.OperationalError as exc:
        assert "locked" in str(exc)
    else:
        raise AssertionError("expected OperationalError")
    assert sleeps == [2.0, 4.0]


def test_database_non_lock_error_fails_fast(tmp_path, monkeypatch):
    """Чужая ошибка схемы не ждёт повторов — падаем сразу."""
    sleeps: list[float] = []

    def broken(self, conn):
        raise sqlite3.OperationalError("no such table: jobs")

    monkeypatch.setattr(Database, "_init_schema", broken)
    monkeypatch.setattr("airec.core.db.time.sleep", lambda seconds: sleeps.append(seconds))

    try:
        Database(tmp_path / "jobs.sqlite")
    except sqlite3.OperationalError as exc:
        assert "no such table" in str(exc)
    else:
        raise AssertionError("expected OperationalError")
    assert sleeps == []
