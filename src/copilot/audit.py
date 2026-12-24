"""Append-only SQLite audit log: every question, the path taken, and ticket decisions."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

TicketEvent = Literal["proposed", "approved", "rejected", "created", "filing_failed"]


class AuditLog:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute(
                """CREATE TABLE IF NOT EXISTS query_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    source_used TEXT NOT NULL,
                    trace_json TEXT NOT NULL
                )"""
            )
            con.execute(
                """CREATE TABLE IF NOT EXISTS ticket_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    thread_id TEXT NOT NULL,
                    event TEXT NOT NULL,
                    ticket_id TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def record(self, question: str, source_used: str, trace: list[str]) -> None:
        # `with` on a connection commits the transaction; close() releases the file.
        con = self._connect()
        try:
            with con:
                con.execute(
                    "INSERT INTO query_audit (created_at, question, source_used, trace_json) "
                    "VALUES (?, ?, ?, ?)",
                    (datetime.now(UTC).isoformat(), question, source_used, json.dumps(trace)),
                )
        finally:
            con.close()

    def recent(self, limit: int = 20) -> list[dict]:
        con = self._connect()
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                "SELECT created_at, question, source_used, trace_json FROM query_audit "
                "ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        finally:
            con.close()
        return [{**dict(r), "trace": json.loads(r["trace_json"])} for r in rows]

    def record_ticket_event(self, thread_id: str, event: TicketEvent, ticket_id: str = "") -> None:
        con = self._connect()
        try:
            with con:
                con.execute(
                    "INSERT INTO ticket_audit (created_at, thread_id, event, ticket_id) "
                    "VALUES (?, ?, ?, ?)",
                    (datetime.now(UTC).isoformat(), thread_id, event, ticket_id),
                )
        finally:
            con.close()

    def ticket_events(self, thread_id: str) -> list[dict]:
        """Every event for one run, oldest first."""
        con = self._connect()
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                "SELECT created_at, event, ticket_id FROM ticket_audit "
                "WHERE thread_id = ? ORDER BY id",
                (thread_id,),
            ).fetchall()
        finally:
            con.close()
        return [dict(r) for r in rows]
