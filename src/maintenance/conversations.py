"""Historique des conversations de l'assistant (PostgreSQL, une ligne par message)."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone

from src.database.connection import get_connection

_lock = threading.Lock()
_ready = False


def init_schema() -> None:
    global _ready
    if _ready:
        return
    with _lock:
        if _ready:
            return
        with get_connection() as conn:
            conn.autocommit = True
            conn.execute("""
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id          SERIAL PRIMARY KEY,
                    user_email  TEXT NOT NULL,
                    thread_id   TEXT NOT NULL,
                    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content     TEXT NOT NULL,
                    payload     JSONB DEFAULT '{}'::jsonb,
                    created_at  TEXT NOT NULL
                )""")
            conn.execute("CREATE INDEX IF NOT EXISTS chat_messages_user_thread ON chat_messages (user_email, thread_id)")
        _ready = True


def save_message(user_email: str, thread_id: str, role: str, content: str, payload: dict | None = None) -> None:
    init_schema()
    with get_connection() as conn:
        conn.execute("INSERT INTO chat_messages (user_email, thread_id, role, content, payload, created_at) "
                     "VALUES (%s,%s,%s,%s,%s::jsonb,%s)",
                     (user_email, thread_id, role, content[:20000],
                      json.dumps(payload or {}, ensure_ascii=False, default=str),
                      datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")))
        conn.commit()


def list_threads(user_email: str, limit: int = 30) -> list[dict]:
    """Conversations de l'utilisateur (seulement les siennes), les plus récentes d'abord."""
    init_schema()
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT thread_id, min(created_at), max(created_at), count(*),
                   (array_agg(content ORDER BY id) FILTER (WHERE role = 'user'))[1]
            FROM chat_messages WHERE user_email = %s
            GROUP BY thread_id ORDER BY max(created_at) DESC LIMIT %s""", (user_email, limit)).fetchall()
    return [{"thread_id": r[0], "started": r[1], "last": r[2], "messages": r[3], "first_question": r[4] or ""}
            for r in rows]


def load_thread(user_email: str, thread_id: str) -> list[dict]:
    init_schema()
    with get_connection() as conn:
        rows = conn.execute("SELECT role, content, payload FROM chat_messages WHERE user_email=%s AND thread_id=%s "
                            "ORDER BY id", (user_email, thread_id)).fetchall()
    return [{"role": r[0], "content": r[1], **(r[2] or {})} for r in rows]
