from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import Any


@dataclass(frozen=True)
class ToolActionSummary:
    raw: str
    name: str
    arguments: str
    preview: str


@dataclass(frozen=True)
class ConversationTurn:
    turn_index: int
    start_index: int
    end_index: int
    user_text: str
    assistant_text: str
    messages: tuple[dict[str, Any], ...]


def summarize_text(text: str, max_chars: int = 160) -> str:
    normalized = str(text or "").strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "..."


def render_message_content_for_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).strip().lower()
                if item_type == "text":
                    parts.append(str(item.get("text", "")))
                    continue
                if item_type == "image_url":
                    parts.append("[image]")
                    continue
                if item_type:
                    parts.append(f"[{item_type}]")
                    continue
            parts.append(str(item))
        return "".join(parts).strip()
    if content is None:
        return ""
    return str(content).strip()


def summarize_tool_action(
    action_text: str,
    *,
    max_preview_chars: int = 160,
) -> ToolActionSummary:
    raw = str(action_text or "").strip()
    name = raw
    arguments = ""

    open_paren = raw.find("(")
    close_paren = raw.rfind(")")
    if open_paren > 0 and close_paren > open_paren:
        name = raw[:open_paren].strip() or raw
        arguments = raw[open_paren + 1 : close_paren].strip()

    preview_source = arguments or raw
    return ToolActionSummary(
        raw=raw,
        name=name,
        arguments=arguments,
        preview=summarize_text(preview_source, max_chars=max_preview_chars),
    )


def history_message_kind(message: dict[str, Any]) -> str:
    role = str(message.get("role", "")).strip().lower()
    if role == "assistant" and message.get("tool_calls"):
        return "thought"
    return role or "unknown"


def build_conversation_turns(messages: list[dict[str, Any]]) -> list[ConversationTurn]:
    turns: list[ConversationTurn] = []
    current_start: int | None = None
    current_messages: list[dict[str, Any]] = []

    def flush(end_index: int) -> None:
        nonlocal current_start, current_messages
        if current_start is None or not current_messages:
            current_start = None
            current_messages = []
            return

        user_text = render_message_content_for_text(current_messages[0].get("content"))
        assistant_chunks: list[str] = []
        for message in current_messages[1:]:
            if history_message_kind(message) != "assistant":
                continue
            content = render_message_content_for_text(message.get("content"))
            if content:
                assistant_chunks.append(content)

        turns.append(
            ConversationTurn(
                turn_index=len(turns),
                start_index=current_start,
                end_index=end_index,
                user_text=user_text,
                assistant_text="\n\n".join(assistant_chunks),
                messages=tuple(current_messages),
            )
        )
        current_start = None
        current_messages = []

    for index, message in enumerate(messages):
        role = str(message.get("role") or "").strip().lower()
        if role == "user":
            flush(index)
            current_start = index
            current_messages = [message]
            continue
        if current_start is not None:
            current_messages.append(message)

    flush(len(messages))
    return turns


def prune_history_from_turn(
    messages: list[dict[str, Any]],
    turn_index: int,
) -> list[dict[str, Any]]:
    turns = build_conversation_turns(messages)
    if turn_index < 0 or turn_index >= len(turns):
        raise IndexError("Conversation turn index is out of range.")
    return list(messages[: turns[turn_index].start_index])


INLINE_CODE_PATTERN = re.compile(r"`([^`\n]+)`")
URL_PATTERN = re.compile(r"(https?://[^\s<]+)")


def markdown_to_html(text: str) -> str:
    normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    blocks: list[str] = []
    paragraph_lines: list[str] = []
    list_items: list[str] = []
    quote_lines: list[str] = []
    code_lines: list[str] = []
    in_code = False

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            blocks.append(f"<p>{format_inline_markdown(' '.join(paragraph_lines))}</p>")
            paragraph_lines = []

    def flush_list() -> None:
        nonlocal list_items
        if list_items:
            items = "".join(f"<li>{format_inline_markdown(item)}</li>" for item in list_items)
            blocks.append(f"<ul>{items}</ul>")
            list_items = []

    def flush_quote() -> None:
        nonlocal quote_lines
        if quote_lines:
            html_lines = "<br/>".join(format_inline_markdown(line) for line in quote_lines)
            blocks.append(f"<blockquote>{html_lines}</blockquote>")
            quote_lines = []

    def flush_code() -> None:
        nonlocal code_lines
        if code_lines:
            blocks.append(
                "<pre><code>"
                + html.escape("\n".join(code_lines))
                + "</code></pre>"
            )
            code_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            flush_list()
            flush_quote()
            if in_code:
                flush_code()
                in_code = False
            else:
                in_code = True
            continue

        if in_code:
            code_lines.append(line)
            continue

        if not stripped:
            flush_paragraph()
            flush_list()
            flush_quote()
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            flush_list()
            quote_lines.append(stripped[1:].strip())
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            flush_paragraph()
            flush_quote()
            list_items.append(stripped[2:].strip())
            continue

        flush_list()
        flush_quote()
        paragraph_lines.append(stripped)

    if in_code:
        flush_code()
    flush_paragraph()
    flush_list()
    flush_quote()
    return "".join(blocks) or "<p></p>"


def format_inline_markdown(text: str) -> str:
    escaped = html.escape(str(text or ""))
    escaped = INLINE_CODE_PATTERN.sub(lambda match: f"<code>{match.group(1)}</code>", escaped)
    escaped = URL_PATTERN.sub(
        lambda match: f'<a href="{match.group(1)}">{match.group(1)}</a>',
        escaped,
    )
    return escaped
