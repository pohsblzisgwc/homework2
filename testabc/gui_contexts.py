from __future__ import annotations

import json
import re
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


INDEX_FILENAME = "contexts.json"
DEFAULT_CONTEXT_ID = "default"
GENERATED_CONTEXT_TITLE_RE = re.compile(r"^New Context(?:\s+\d+)?$")


@dataclass
class GuiConversationContext:
    context_id: str
    title: str
    history_path: Optional[Path]
    created_at: str
    updated_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "title": self.title,
            "history_path": str(self.history_path) if self.history_path else None,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GuiConversationContext":
        raw_history_path = payload.get("history_path")
        return cls(
            context_id=str(payload["context_id"]),
            title=str(payload.get("title") or "Untitled"),
            history_path=Path(raw_history_path).resolve() if raw_history_path else None,
            created_at=str(payload.get("created_at") or now_iso()),
            updated_at=str(payload.get("updated_at") or now_iso()),
        )


class GuiContextStore:
    def __init__(
        self,
        *,
        base_history_path: Optional[Path],
        no_history: bool,
    ) -> None:
        self.base_history_path = base_history_path.resolve() if base_history_path else None
        self.no_history = no_history
        self.root: Optional[Path] = None
        self.index_path: Optional[Path] = None
        if not no_history and self.base_history_path is not None:
            self.root = context_root_from_history_path(self.base_history_path)
            self.index_path = self.root / INDEX_FILENAME

    def load_or_create_contexts(self) -> list[GuiConversationContext]:
        contexts = self._load_contexts()
        if contexts:
            normalized = self._normalize_contexts(contexts)
            if [context.as_dict() for context in normalized] != [context.as_dict() for context in contexts]:
                self.save_contexts(normalized)
            return normalized

        default_context = self.default_context()
        self.save_contexts([default_context])
        return [default_context]

    def most_recent_context_id(self, contexts: list[GuiConversationContext]) -> str | None:
        candidates = [context for context in contexts if not self._is_empty_generated_context(context)]
        if not candidates:
            candidates = contexts
        if not candidates:
            return None
        return max(candidates, key=lambda context: context.updated_at).context_id

    def default_context(self) -> GuiConversationContext:
        timestamp = now_iso()
        return GuiConversationContext(
            context_id=DEFAULT_CONTEXT_ID,
            title="Default",
            history_path=None if self.no_history else self.base_history_path,
            created_at=timestamp,
            updated_at=timestamp,
        )

    def create_context(
        self,
        contexts: list[GuiConversationContext],
        *,
        title: Optional[str] = None,
    ) -> GuiConversationContext:
        timestamp = now_iso()
        context_id = new_context_id()
        context_title = title or f"New Context {len(contexts) + 1}"
        history_path: Optional[Path] = None
        if self.root is not None:
            history_path = self.root / context_id / "history.json"

        context = GuiConversationContext(
            context_id=context_id,
            title=context_title,
            history_path=history_path,
            created_at=timestamp,
            updated_at=timestamp,
        )
        contexts.append(context)
        self.save_contexts(contexts)
        return context

    def rename_context(
        self,
        contexts: list[GuiConversationContext],
        context_id: str,
        title: str,
    ) -> None:
        normalized = title.strip()
        if not normalized:
            return
        for context in contexts:
            if context.context_id == context_id:
                context.title = normalized[:80]
                context.updated_at = now_iso()
                break
        self.save_contexts(contexts)

    def touch_context(
        self,
        contexts: list[GuiConversationContext],
        context_id: str,
    ) -> None:
        for context in contexts:
            if context.context_id == context_id:
                context.updated_at = now_iso()
                break
        self.save_contexts(contexts)

    def delete_context(
        self,
        contexts: list[GuiConversationContext],
        context_id: str,
    ) -> GuiConversationContext:
        removed: GuiConversationContext | None = None
        remaining: list[GuiConversationContext] = []
        for context in contexts:
            if context.context_id == context_id and removed is None:
                removed = context
                continue
            remaining.append(context)

        if removed is None:
            raise KeyError(f"Unknown GUI context: {context_id}")

        self._delete_context_history(removed)
        contexts[:] = remaining
        if not contexts:
            contexts.append(self.default_context())
        self.save_contexts(contexts)
        return removed

    def _load_contexts(self) -> list[GuiConversationContext]:
        if self.index_path is None or not self.index_path.exists():
            return []

        data = json.loads(self.index_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        contexts = []
        for item in data:
            if isinstance(item, dict) and item.get("context_id"):
                contexts.append(GuiConversationContext.from_dict(item))
        return contexts

    def _normalize_contexts(
        self,
        contexts: list[GuiConversationContext],
    ) -> list[GuiConversationContext]:
        normalized: list[GuiConversationContext] = []
        seen_ids: set[str] = set()
        for context in contexts:
            if context.context_id in seen_ids:
                continue
            if self._is_empty_generated_context(context):
                continue
            normalized.append(context)
            seen_ids.add(context.context_id)

        if not self.no_history and self.base_history_path is not None and DEFAULT_CONTEXT_ID not in seen_ids:
            default_context = self.default_context()
            if normalized:
                oldest_timestamp = min(context.created_at for context in normalized)
                default_context.created_at = oldest_timestamp
                default_context.updated_at = oldest_timestamp
            normalized.insert(0, default_context)

        if not normalized:
            normalized.append(self.default_context())
        return normalized

    def _is_empty_generated_context(self, context: GuiConversationContext) -> bool:
        if context.context_id == DEFAULT_CONTEXT_ID:
            return False
        if not GENERATED_CONTEXT_TITLE_RE.fullmatch(context.title.strip()):
            return False
        history_path = context.history_path
        if history_path is None or not history_path.exists():
            return True
        try:
            data = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return data == []

    def save_contexts(self, contexts: list[GuiConversationContext]) -> None:
        if self.index_path is None:
            return
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [context.as_dict() for context in contexts]
        self.index_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _delete_context_history(self, context: GuiConversationContext) -> None:
        history_path = context.history_path
        if history_path is None:
            return
        try:
            if history_path.exists():
                history_path.unlink()
        except OSError:
            pass

        if self.root is None:
            return

        try:
            context_dir = history_path.parent.resolve()
            root_dir = self.root.resolve()
            context_dir.relative_to(root_dir)
        except ValueError:
            return
        except OSError:
            return

        try:
            shutil.rmtree(context_dir)
        except OSError:
            return


def context_root_from_history_path(history_path: Path) -> Path:
    return history_path.with_name(f"{history_path.stem}_contexts")


def new_context_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def suggest_context_title(prompt: str) -> str:
    first_line = prompt.strip().splitlines()[0] if prompt.strip() else "New Context"
    collapsed = re.sub(r"\s+", " ", first_line).strip()
    return collapsed[:48] or "New Context"
