"""
agent.state.sqlite — SQLite Persistent Session Store
===================================================
Provides zero-configuration, durable disk persistence for Account Plans and
multi-turn conversation memory using Python's built-in sqlite3.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Generator, List, Optional

from agent.state.base import BaseSessionStore

logger = logging.getLogger("sqlite_store")
DEFAULT_DB_PATH = os.path.join(os.getcwd(), "account_plans.db")


class SQLiteSessionStore(BaseSessionStore):
    """Durable SQLite storage engine for account plans and conversational memory."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initializes tables for persistent plans and multi-turn history."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS account_plans (
                    session_id TEXT PRIMARY KEY,
                    company_name TEXT NOT NULL,
                    user_goal TEXT,
                    plan_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_plan(self, session_id: str, plan_data: Dict[str, Any]) -> None:
        company = plan_data.get("company_name", "Unknown")
        goal = plan_data.get("user_goal", "")
        plan_str = json.dumps(plan_data, default=str)
        now = datetime.now(timezone.utc).isoformat()

        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO account_plans (session_id, company_name, user_goal, plan_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    company_name = excluded.company_name,
                    user_goal = excluded.user_goal,
                    plan_json = excluded.plan_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, company, goal, plan_str, now),
            )
            conn.commit()
            logger.info("Saved plan '%s' to SQLite (%s).", company, session_id)

    def load_plan(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            cursor = conn.execute(
                "SELECT plan_json FROM account_plans WHERE session_id = ?",
                (session_id,),
            )
            row = cursor.fetchone()
            if row:
                try:
                    return json.loads(row["plan_json"])
                except Exception as exc:
                    logger.error("Failed to parse plan_json for session '%s': %s", session_id, exc)
                    return None
            return None

    def list_plans(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            cursor = conn.execute(
                "SELECT session_id, company_name, user_goal, updated_at FROM account_plans ORDER BY updated_at DESC"
            )
            return [dict(row) for row in cursor.fetchall()]

    def delete_plan(self, session_id: str) -> bool:
        with self._connection() as conn:
            cursor = conn.execute(
                "DELETE FROM account_plans WHERE session_id = ?",
                (session_id,),
            )
            conn.execute(
                "DELETE FROM conversation_history WHERE session_id = ?",
                (session_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    def add_history(self, session_id: str, role: str, content: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO conversation_history (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content, now),
            )
            conn.commit()

    def get_history(self, session_id: str, limit: int = 10) -> List[Dict[str, str]]:
        with self._connection() as conn:
            cursor = conn.execute(
                """
                SELECT role, content FROM conversation_history
                WHERE session_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (session_id, limit),
            )
            rows = cursor.fetchall()
            return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
