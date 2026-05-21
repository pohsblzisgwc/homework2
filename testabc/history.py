from __future__ import annotations

import json
from pathlib import Path
from typing import Any


Message = dict[str, Any]


def load_history(path: Path) -> list[Message]:
    if not path.exists():
        return []

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Conversation history must be a list of messages.")
    return data


def save_history(path: Path, messages: list[Message]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(messages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
