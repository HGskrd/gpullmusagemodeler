"""SQLite initialization, schema, connection policy and legacy migration."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from infrastructure.snapshots import (
    _json_dump,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _env_nonnegative_int(name: str, default: int = 0) -> int:
    try:
        return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


class PlannerDatabase:
    def __init__(self, path: Path, legacy_path: Optional[Path] = None):
        path = Path(path)
        if path.suffix.lower() == ".json":
            self.path = path.with_suffix(".sqlite3")
            self.legacy_path = path
        else:
            self.path = path
            self.legacy_path = (
                Path(legacy_path) if legacy_path else path.with_name("planner_snapshots.json")
            )
        self.retention_days = _env_nonnegative_int("PLANNER_SNAPSHOT_RETENTION_DAYS", 90)
        self.max_per_tab = _env_nonnegative_int("PLANNER_SNAPSHOT_MAX_PER_TAB", 250)
        self._lock = threading.RLock()
        self._initialized = False
        self._event_writes = 0

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA secure_delete = ON")
        for candidate in (self.path, Path(f"{self.path}-wal"), Path(f"{self.path}-shm")):
            try:
                candidate.chmod(0o600)
            except FileNotFoundError:
                pass
        return connection

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            with self._connect() as connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS metadata (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS snapshots (
                        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                        snapshot_id TEXT NOT NULL UNIQUE,
                        visitor_id TEXT NOT NULL,
                        tab_id TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        last_seen TEXT NOT NULL,
                        reason TEXT NOT NULL,
                        path TEXT NOT NULL,
                        state_hash TEXT NOT NULL,
                        summary_json TEXT NOT NULL,
                        panel_a_json TEXT NOT NULL,
                        panel_b_json TEXT
                    );
                    CREATE INDEX IF NOT EXISTS snapshots_last_seen_idx
                        ON snapshots(last_seen DESC);
                    CREATE INDEX IF NOT EXISTS snapshots_visitor_tab_idx
                        ON snapshots(visitor_id, tab_id, sequence DESC);
                    CREATE TABLE IF NOT EXISTS visitors (
                        visitor_id TEXT PRIMARY KEY,
                        first_seen INTEGER NOT NULL,
                        last_seen INTEGER NOT NULL,
                        country TEXT,
                        region TEXT,
                        city TEXT,
                        timezone TEXT,
                        lang TEXT,
                        device TEXT,
                        os TEXT,
                        agent TEXT,
                        referrer_host TEXT,
                        utm_source TEXT,
                        utm_medium TEXT,
                        utm_campaign TEXT,
                        entry_path TEXT,
                        internal INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS visitors_last_seen_idx
                        ON visitors(last_seen DESC);
                    CREATE TABLE IF NOT EXISTS events (
                        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                        visitor_id TEXT NOT NULL,
                        tab_id TEXT NOT NULL,
                        t INTEGER NOT NULL,
                        type TEXT NOT NULL,
                        coalesce_key TEXT,
                        detail_json TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS events_t_idx ON events(t);
                    CREATE INDEX IF NOT EXISTS events_visitor_tab_idx
                        ON events(visitor_id, tab_id, sequence DESC);
                    """
                )
                self._migrate_legacy(connection)
            self._initialized = True

    def _migrate_legacy(self, connection: sqlite3.Connection) -> None:
        connection.execute("BEGIN IMMEDIATE")
        if self.legacy_path.exists():
            try:
                self.legacy_path.chmod(0o600)
            except OSError:
                pass
        marker = connection.execute(
            "SELECT value FROM metadata WHERE key = 'legacy_json_imported'"
        ).fetchone()
        if marker is not None or not self.legacy_path.exists():
            return

        try:
            payload = json.loads(self.legacy_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("visitors", {}), dict):
                raise ValueError("legacy snapshot root must contain a visitors object")
        except (json.JSONDecodeError, OSError, ValueError):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            quarantine = self.legacy_path.with_name(
                f"{self.legacy_path.stem}.corrupt-{stamp}{self.legacy_path.suffix}"
            )
            self.legacy_path.replace(quarantine)
            try:
                quarantine.chmod(0o600)
            except OSError:
                pass
            connection.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES('legacy_json_imported', ?)",
                (f"quarantined:{quarantine.name}",),
            )
            return

        imported = 0
        for visitor_id, visitor in payload.get("visitors", {}).items():
            if not isinstance(visitor, dict):
                continue
            for tab_id, tab in visitor.get("tabs", {}).items():
                if not isinstance(tab, dict):
                    continue
                for snapshot in tab.get("snapshots", []):
                    if not isinstance(snapshot, dict):
                        continue
                    panel_a = snapshot.get("panel_a")
                    if not isinstance(panel_a, dict):
                        continue
                    panel_b = snapshot.get("panel_b")
                    summary = (
                        snapshot.get("summary") if isinstance(snapshot.get("summary"), dict) else {}
                    )
                    created_at = str(snapshot.get("created_at") or _utc_now())
                    last_seen = str(snapshot.get("last_seen") or created_at)
                    state_hash = str(
                        snapshot.get("state_hash")
                        or hashlib.sha256(
                            _json_dump({"panel_a": panel_a, "panel_b": panel_b}).encode("utf-8")
                        ).hexdigest()
                    )
                    connection.execute(
                        """
                        INSERT OR IGNORE INTO snapshots(
                            snapshot_id, visitor_id, tab_id, created_at, last_seen,
                            reason, path, state_hash, summary_json, panel_a_json, panel_b_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            str(snapshot.get("snapshot_id") or uuid.uuid4()),
                            str(visitor_id),
                            str(tab_id),
                            created_at,
                            last_seen,
                            str(snapshot.get("reason") or "legacy"),
                            str(snapshot.get("path") or "/"),
                            state_hash,
                            _json_dump(summary),
                            _json_dump(panel_a),
                            _json_dump(panel_b) if panel_b is not None else None,
                        ),
                    )
                    imported += 1
        connection.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES('legacy_json_imported', ?)",
            (f"imported:{imported}:{_utc_now()}",),
        )
