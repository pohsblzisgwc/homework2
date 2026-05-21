from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PERMISSION_FILE_READ = "file.read"
PERMISSION_FILE_WRITE = "file.write"
DEFAULT_MEMORY_FILENAME = ".mini_openclaw_memory.sqlite3"
MAX_SEARCH_LIMIT = 100


def register_memory_tools(
    registry: Any,
    *,
    memory_path: str | Path | None = None,
) -> list[str]:
    store = SQLiteMemoryStore(resolve_memory_path(registry, memory_path))
    registered: list[str] = []

    @registry.register(
        name="save_memory",
        description="Save or replace a persistent memory by key.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "content": {"type": "string"},
                "tags": {
                    "description": "Optional tags as a list or comma-separated string.",
                    "oneOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "string"},
                    ],
                },
            },
            "required": ["key", "content"],
            "additionalProperties": False,
        },
    )
    def save_memory(
        key: str,
        content: str,
        tags: list[str] | str | None = None,
    ) -> dict[str, Any]:
        return store.save(key=key, content=content, tags=tags)

    registered.append("save_memory")

    @registry.register(
        name="get_memory",
        description="Get one persistent memory by key.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    )
    def get_memory(key: str) -> dict[str, Any]:
        item = store.get(key)
        if item is None:
            raise KeyError(f"Memory not found: {key}")
        return item

    registered.append("get_memory")

    @registry.register(
        name="search_memory",
        description="Search persistent memories by key, content, or tags.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    )
    def search_memory(query: str, limit: int = 20) -> dict[str, Any]:
        results = store.search(query=query, limit=limit)
        return {"query": query, "count": len(results), "results": results}

    registered.append("search_memory")

    @registry.register(
        name="list_memories",
        description="List persistent memories ordered by latest update.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 50},
                "offset": {"type": "integer", "default": 0},
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def list_memories(limit: int = 50, offset: int = 0) -> dict[str, Any]:
        results = store.list(limit=limit, offset=offset)
        return {"count": len(results), "results": results}

    registered.append("list_memories")

    @registry.register(
        name="delete_memory",
        description="Delete one persistent memory by key.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    )
    def delete_memory(key: str) -> dict[str, Any]:
        deleted = store.delete(key)
        return {"key": key, "deleted": deleted}

    registered.append("delete_memory")
    return registered


class SQLiteMemoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def save(
        self,
        *,
        key: str,
        content: str,
        tags: list[str] | str | None = None,
    ) -> dict[str, Any]:
        key = normalize_key(key)
        content = str(content)
        normalized_tags = normalize_tags(tags)
        now = utc_now()
        self._ensure_schema()
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT created_at FROM memories WHERE key = ?",
                (key,),
            ).fetchone()
            created_at = existing["created_at"] if existing else now
            connection.execute(
                """
                INSERT INTO memories(key, content, tags, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    tags = excluded.tags,
                    updated_at = excluded.updated_at
                """,
                (key, content, json.dumps(normalized_tags), created_at, now),
            )
        return {
            "key": key,
            "saved": True,
            "created_at": created_at,
            "updated_at": now,
            "tags": normalized_tags,
        }

    def get(self, key: str) -> dict[str, Any] | None:
        key = normalize_key(key)
        if not self.path.exists():
            return None
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT key, content, tags, created_at, updated_at
                FROM memories
                WHERE key = ?
                """,
                (key,),
            ).fetchone()
        return row_to_memory(row) if row else None

    def search(self, *, query: str, limit: int = 20) -> list[dict[str, Any]]:
        query = str(query).strip()
        if not query:
            raise ValueError("query cannot be empty.")
        if not self.path.exists():
            return []
        limited = normalize_limit(limit)
        pattern = f"%{query.lower()}%"
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT key, content, tags, created_at, updated_at
                FROM memories
                WHERE lower(key) LIKE ?
                   OR lower(content) LIKE ?
                   OR lower(tags) LIKE ?
                ORDER BY updated_at DESC, key ASC
                LIMIT ?
                """,
                (pattern, pattern, pattern, limited),
            ).fetchall()
        return [row_to_memory(row) for row in rows]

    def list(self, *, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        limited = normalize_limit(limit)
        offset = max(0, int(offset))
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT key, content, tags, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC, key ASC
                LIMIT ? OFFSET ?
                """,
                (limited, offset),
            ).fetchall()
        return [row_to_memory(row) for row in rows]

    def delete(self, key: str) -> bool:
        key = normalize_key(key)
        if not self.path.exists():
            return False
        with self.connect() as connection:
            cursor = connection.execute("DELETE FROM memories WHERE key = ?", (key,))
        return cursor.rowcount > 0

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _ensure_schema(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    key TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memories_updated_at
                ON memories(updated_at)
                """
            )


def resolve_memory_path(registry: Any, memory_path: str | Path | None) -> Path:
    if memory_path is None:
        return Path(registry.workspace).resolve() / DEFAULT_MEMORY_FILENAME
    path = Path(memory_path)
    if not path.is_absolute():
        return Path(registry.resolve_path(str(path)))
    return path.resolve()


def normalize_key(key: str) -> str:
    normalized = str(key).strip()
    if not normalized:
        raise ValueError("memory key cannot be empty.")
    if len(normalized) > 200:
        raise ValueError("memory key is too long; limit is 200 characters.")
    return normalized


def normalize_tags(tags: list[str] | str | None) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        values = [item.strip() for item in tags.split(",")]
    else:
        values = [str(item).strip() for item in tags]
    return sorted({item for item in values if item})


def normalize_limit(limit: int) -> int:
    normalized = int(limit)
    if normalized <= 0:
        raise ValueError("limit must be greater than zero.")
    return min(normalized, MAX_SEARCH_LIMIT)


def row_to_memory(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "key": row["key"],
        "content": row["content"],
        "tags": json.loads(row["tags"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
