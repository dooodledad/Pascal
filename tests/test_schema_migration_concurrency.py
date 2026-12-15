from concurrent.futures import ThreadPoolExecutor
import sqlite3
import threading
from pathlib import Path

from delivery import store as delivery_store
from delivery.store import DeliveryStore


def _race_initializers(monkeypatch, db_path, table_name, initializer):
    begin_barrier = threading.Barrier(2)
    inspect_barrier = threading.Barrier(2)
    real_connect = sqlite3.connect
    target = Path(db_path).resolve()

    class SynchronizedConnection(sqlite3.Connection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._migration_lock_seen = False

        def execute(self, sql, parameters=(), /):
            normalized = " ".join(sql.strip().upper().split())
            if normalized == "BEGIN IMMEDIATE":
                self._migration_lock_seen = True
                begin_barrier.wait(timeout=10)
            result = super().execute(sql, parameters)
            if (
                normalized == f"PRAGMA TABLE_INFO({table_name.upper()})"
                and not self._migration_lock_seen
            ):
                inspect_barrier.wait(timeout=10)
            return result

    def connect(database, *args, **kwargs):
        if Path(database).resolve() == target:
            kwargs["factory"] = SynchronizedConnection
        return real_connect(database, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect)
        start_barrier = threading.Barrier(3)

        def start():
            start_barrier.wait(timeout=10)
            initializer()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(start) for _ in range(2)]
            start_barrier.wait(timeout=10)
            for future in futures:
                future.result(timeout=20)


def test_delivery_store_serializes_legacy_status_migration(tmp_path, monkeypatch):
    db = tmp_path / "delivery.sqlite3"
    with sqlite3.connect(db) as conn:
        legacy_schema = delivery_store._SCHEMA.replace(
            "    limit_usd   TEXT NOT NULL,\n    status      TEXT NOT NULL DEFAULT 'open'\n",
            "    limit_usd   TEXT NOT NULL\n",
        )
        conn.executescript(legacy_schema)
        conn.execute(
            "INSERT INTO spend_caps (cap_id, limit_usd) VALUES ('existing', '1.00')"
        )
        columns = {row[1] for row in conn.execute("PRAGMA table_info(spend_caps)")}
        assert "status" not in columns

    _race_initializers(monkeypatch, db, "spend_caps", lambda: DeliveryStore(db))

    with sqlite3.connect(db) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(spend_caps)")}
        row = conn.execute(
            "SELECT cap_id, limit_usd, status FROM spend_caps"
        ).fetchone()
    assert "status" in columns
    assert row == ("existing", "1.00", "open")
