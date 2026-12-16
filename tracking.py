"""Tracking."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from domain.configuration import PlannerState
from infrastructure.database import _utc_now
from infrastructure.snapshots import (
    _json_dump,
    _restore_panel_state,
    _serialize_state,
    _slim_panel_state,
    _state_summary,
)
from infrastructure.visitors import VisitorRepository


class SnapshotStore(VisitorRepository):
    """SQLite snapshot store with one-time import of the legacy JSON log.

    Passing the historical ``planner_snapshots.json`` path remains supported: the
    database is created beside it as ``planner_snapshots.sqlite3`` and the JSON
    file is imported once. Full A/B state payloads are retained, except that
    use-case definitions identical to the built-in presets are omitted from
    stored rows and restored on read. Retention defaults to 90 days and 250
    snapshots per tab; set PLANNER_SNAPSHOT_RETENTION_DAYS or
    PLANNER_SNAPSHOT_MAX_PER_TAB to 0 for unlimited history.
    """

    def _apply_retention(self, connection: sqlite3.Connection, visitor_id: str, tab_id: str) -> int:
        deleted = 0
        if self.retention_days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=self.retention_days)).isoformat(
                timespec="seconds"
            )
            cursor = connection.execute("DELETE FROM snapshots WHERE last_seen < ?", (cutoff,))
            deleted += max(0, cursor.rowcount)
        if self.max_per_tab > 0:
            cursor = connection.execute(
                """
                DELETE FROM snapshots
                WHERE visitor_id = ? AND tab_id = ? AND sequence NOT IN (
                    SELECT sequence FROM snapshots
                    WHERE visitor_id = ? AND tab_id = ?
                    ORDER BY sequence DESC LIMIT ?
                )
                """,
                (visitor_id, tab_id, visitor_id, tab_id, self.max_per_tab),
            )
            deleted += max(0, cursor.rowcount)
        return deleted

    def record_snapshot(
        self,
        *,
        visitor_id: str,
        tab_id: str,
        reason: str,
        path: str,
        state_a: PlannerState,
        state_b: Optional[PlannerState],
    ) -> None:
        self._ensure_initialized()
        now = _utc_now()
        panel_a = _serialize_state(state_a)
        panel_b = _serialize_state(state_b)
        # Hash the full payload so dedup stays consistent with rows written
        # before payload slimming; only the stored JSON is slimmed.
        state_hash = hashlib.sha256(
            _json_dump({"panel_a": panel_a, "panel_b": panel_b}).encode("utf-8")
        ).hexdigest()
        stored_a = _slim_panel_state(panel_a)
        stored_b = _slim_panel_state(panel_b)
        summary_a = _state_summary(state_a)
        summary_b = _state_summary(state_b)
        summary = {
            "mode": summary_a["mode"],
            "compare_enabled": state_b is not None,
            "panel_a": summary_a,
            "panel_b": summary_b,
        }

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            latest = connection.execute(
                """SELECT sequence, state_hash FROM snapshots
                   WHERE visitor_id = ? AND tab_id = ? ORDER BY sequence DESC LIMIT 1""",
                (visitor_id, tab_id),
            ).fetchone()
            if latest is not None and latest["state_hash"] == state_hash:
                connection.execute(
                    "UPDATE snapshots SET last_seen = ?, reason = ?, path = ?, summary_json = ? WHERE sequence = ?",
                    (now, reason, path, _json_dump(summary), latest["sequence"]),
                )
            else:
                connection.execute(
                    """
                    INSERT INTO snapshots(
                        snapshot_id, visitor_id, tab_id, created_at, last_seen,
                        reason, path, state_hash, summary_json, panel_a_json, panel_b_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        visitor_id,
                        tab_id,
                        now,
                        now,
                        reason,
                        path,
                        state_hash,
                        _json_dump(summary),
                        _json_dump(stored_a),
                        _json_dump(stored_b) if stored_b is not None else None,
                    ),
                )
            retention_deleted = self._apply_retention(connection, visitor_id, tab_id)
        if retention_deleted:
            # Retention deletions only reclaim database file space once the WAL
            # is checkpointed; run it outside the write transaction, matching
            # the delete_visitor pattern.
            with self._connect() as connection:
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    @staticmethod
    def _decode_row(row: sqlite3.Row) -> dict:
        return {
            "visitor_id": row["visitor_id"],
            "tab_id": row["tab_id"],
            "snapshot_id": row["snapshot_id"],
            "created_at": row["created_at"],
            "last_seen": row["last_seen"],
            "reason": row["reason"],
            "path": row["path"],
            "summary": json.loads(row["summary_json"]),
            "panel_a": _restore_panel_state(json.loads(row["panel_a_json"])),
            "panel_b": _restore_panel_state(json.loads(row["panel_b_json"]))
            if row["panel_b_json"]
            else None,
        }

    def list_snapshots(
        self,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
        visitor_id: Optional[str] = None,
    ) -> list[dict]:
        self._ensure_initialized()
        clauses: list[str] = []
        params: list[str | int] = []
        if visitor_id is not None:
            clauses.append("visitor_id = ?")
            params.append(visitor_id)
        sql = "SELECT * FROM snapshots"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY last_seen DESC, sequence DESC"
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend((max(0, int(limit)), max(0, int(offset))))
        with self._connect() as connection:
            return [self._decode_row(row) for row in connection.execute(sql, params).fetchall()]

    def count_snapshots(self, visitor_id: Optional[str] = None) -> int:
        self._ensure_initialized()
        params: tuple[str, ...] = ()
        sql = "SELECT COUNT(*) FROM snapshots"
        if visitor_id is not None:
            sql, params = sql + " WHERE visitor_id = ?", (visitor_id,)
        with self._connect() as connection:
            return int(connection.execute(sql, params).fetchone()[0])

    def delete_visitor(self, visitor_id: str) -> int:
        self._ensure_initialized()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute("DELETE FROM snapshots WHERE visitor_id = ?", (visitor_id,))
            deleted = max(0, cursor.rowcount)
            connection.execute("DELETE FROM events WHERE visitor_id = ?", (visitor_id,))
            connection.execute("DELETE FROM visitors WHERE visitor_id = ?", (visitor_id,))
        with self._connect() as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return deleted

    def healthcheck(self) -> bool:
        try:
            self._ensure_initialized()
            with self._connect() as connection:
                return connection.execute("SELECT 1").fetchone()[0] == 1
        except (OSError, sqlite3.Error):
            return False
