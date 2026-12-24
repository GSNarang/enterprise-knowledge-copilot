"""Mock IT service desk: a SQLite table standing in for a real ticketing system."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

COLUMNS = "id, created_at, title, description, priority, category"


class TicketStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as con, con:
            con.execute(
                """CREATE TABLE IF NOT EXISTS tickets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    category TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def create(self, ticket: dict, idempotency_key: str) -> dict:
        """File a ticket. Repeating a key returns the first ticket, so a retry is safe."""
        with closing(self._connect()) as con, con:
            con.execute(
                "INSERT INTO tickets "
                "(idempotency_key, created_at, title, description, priority, category) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(idempotency_key) DO NOTHING",
                (
                    idempotency_key,
                    datetime.now(UTC).isoformat(),
                    ticket["title"],
                    ticket["description"],
                    ticket["priority"],
                    ticket["category"],
                ),
            )
            row = con.execute(
                f"SELECT {COLUMNS} FROM tickets WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
        return self._to_dict(row)

    def recent(self, limit: int = 20) -> list[dict]:
        with closing(self._connect()) as con:
            rows = con.execute(
                f"SELECT {COLUMNS} FROM tickets ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._to_dict(r) for r in rows]

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> dict:
        return {**dict(row), "id": f"INC-{row['id']:04d}"}
