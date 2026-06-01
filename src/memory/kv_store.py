# -*- coding: utf-8 -*-
"""
src/memory/kv_store.py
SQLite KV 存储 — 结构化记忆的精确查询层

表结构:
  memories_kv (
    id              TEXT PK,   -- 与 ChromaDB 中的 id 一致
    user_id         TEXT,
    agent_id        TEXT,
    category        TEXT,      -- user_preference / semantic_knowledge
    sub_category    TEXT,      -- region_mapping / kpi_threshold / ...
    memory_text     TEXT,      -- 自然语言描述
    kv_key          TEXT,      -- 结构化 key  (如 "东区", "接通率")
    kv_value        TEXT,      -- JSON 序列化 value
    confidence      REAL,
    source_conversation_id TEXT,
    source_chat_id  TEXT,
    created_at      TEXT,
    updated_at      TEXT
  )
"""
import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)


class SQLiteKVStore:
    """SQLite 结构化 KV 存储"""

    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_tables()
        logger.info(f"SQLite KV store initialized: {db_path}, count={self.count()}")

    def _init_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories_kv (
                id                     TEXT PRIMARY KEY,
                user_id                TEXT NOT NULL,
                agent_id               TEXT DEFAULT 'default_agent',
                category               TEXT NOT NULL,
                sub_category           TEXT NOT NULL,
                memory_text            TEXT NOT NULL,
                kv_key                 TEXT,
                kv_value               TEXT,
                confidence             REAL DEFAULT 1.0,
                source_conversation_id TEXT DEFAULT '',
                source_chat_id         TEXT DEFAULT '',
                created_at             TEXT,
                updated_at             TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_kv_lookup
                ON memories_kv(user_id, sub_category, kv_key);
            CREATE INDEX IF NOT EXISTS idx_user_category
                ON memories_kv(user_id, category);
            CREATE INDEX IF NOT EXISTS idx_sub_category
                ON memories_kv(sub_category);
        """)
        self.conn.commit()

    # ── CRUD ──

    def add(self, memory_id: str, memory_text: str, metadata: dict[str, Any]) -> str:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """INSERT OR REPLACE INTO memories_kv
               (id, user_id, agent_id, category, sub_category, memory_text,
                kv_key, kv_value, confidence,
                source_conversation_id, source_chat_id, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                memory_id,
                metadata.get("user_id", ""),
                metadata.get("agent_id", "default_agent"),
                metadata.get("category", ""),
                metadata.get("sub_category", ""),
                memory_text,
                metadata.get("kv_key"),
                json.dumps(metadata.get("kv_value"), ensure_ascii=False)
                    if metadata.get("kv_value") is not None else None,
                metadata.get("confidence", 1.0),
                metadata.get("source_conversation_id", ""),
                metadata.get("source_chat_id", ""),
                metadata.get("created_at", now),
                now,
            ),
        )
        self.conn.commit()
        logger.info(f"SQLite ADD: id={memory_id}, kv_key={metadata.get('kv_key')}")
        return memory_id

    def update(self, memory_id: str, memory_text: str, metadata: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """UPDATE memories_kv SET
                memory_text=?, kv_key=?, kv_value=?, confidence=?,
                category=?, sub_category=?, updated_at=?
               WHERE id=?""",
            (
                memory_text,
                metadata.get("kv_key"),
                json.dumps(metadata.get("kv_value"), ensure_ascii=False)
                    if metadata.get("kv_value") is not None else None,
                metadata.get("confidence", 1.0),
                metadata.get("category", ""),
                metadata.get("sub_category", ""),
                now,
                memory_id,
            ),
        )
        self.conn.commit()
        logger.info(f"SQLite UPDATE: id={memory_id}")

    def delete(self, memory_id: str) -> None:
        self.conn.execute("DELETE FROM memories_kv WHERE id=?", (memory_id,))
        self.conn.commit()
        logger.info(f"SQLite DELETE: id={memory_id}")

    def get(self, memory_id: str) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM memories_kv WHERE id=?", (memory_id,)
        ).fetchone()
        return self._row_to_dict(row) if row else None

    # ── 查询 ──

    def find_by_kv_key(
        self, user_id: str, sub_category: str, kv_key: str
    ) -> list[dict]:
        """按 user_id + sub_category + kv_key 精确查找"""
        rows = self.conn.execute(
            """SELECT * FROM memories_kv
               WHERE user_id=? AND sub_category=? AND kv_key=?""",
            (user_id, sub_category, kv_key),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def find_by_user(
        self, user_id: str, category: Optional[str] = None, limit: int = 100
    ) -> list[dict]:
        """按 user_id 查找（可选 category 过滤）"""
        if category:
            rows = self.conn.execute(
                "SELECT * FROM memories_kv WHERE user_id=? AND category=? LIMIT ?",
                (user_id, category, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM memories_kv WHERE user_id=? LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_all(self, limit: int = 200) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM memories_kv ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM memories_kv").fetchone()[0]

    # ── 内部 ──

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        if d.get("kv_value"):
            try:
                d["kv_value"] = json.loads(d["kv_value"])
            except (json.JSONDecodeError, TypeError):
                pass
        return d

    def close(self):
        self.conn.close()
