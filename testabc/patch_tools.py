from __future__ import annotations

import re
from typing import Any

PERMISSION_FILE_READ = "file.read"
PERMISSION_FILE_WRITE = "file.write"

MAX_OLD_TEXT_CHARS = 50_000
MAX_NEW_TEXT_CHARS = 50_000
MAX_DIFF_CHARS = 100_000


def register_patch_tools(registry: Any) -> list[str]:
    registered: list[str] = []

    @registry.register(
        name="replace_in_file",
        description=(
            "Replace the first occurrence of an exact text span in a file. "
            "Include enough surrounding context in old_text to make it unique."
        ),
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path inside the workspace.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact text to find (first occurrence).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Text to replace old_text with.",
                },
                "count": {
                    "type": "integer",
                    "description": "Number of occurrences to replace. 0 means all.",
                    "default": 1,
                },
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
    )
    def replace_in_file(
        path: str,
        old_text: str,
        new_text: str,
        count: int = 1,
    ) -> dict[str, Any]:
        if len(old_text) > MAX_OLD_TEXT_CHARS:
            raise ValueError(f"old_text exceeds {MAX_OLD_TEXT_CHARS} characters.")
        if len(new_text) > MAX_NEW_TEXT_CHARS:
            raise ValueError(f"new_text exceeds {MAX_NEW_TEXT_CHARS} characters.")

        target = registry.resolve_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        content = target.read_text(encoding="utf-8")
        occurrences = content.count(old_text)
        if occurrences == 0:
            raise ValueError(
                "old_text not found in the file. "
                "Make sure it matches exactly, including whitespace and indentation."
            )

        if count == 0:
            new_content = content.replace(old_text, new_text)
            replaced = occurrences
        else:
            new_content = content.replace(old_text, new_text, count)
            replaced = min(count, occurrences)

        target.write_text(new_content, encoding="utf-8")
        return {
            "status": "replaced",
            "path": path,
            "occurrences_found": occurrences,
            "occurrences_replaced": replaced,
        }

    registered.append("replace_in_file")

    @registry.register(
        name="insert_at_line",
        description=(
            "Insert text at a specific line number in a file. "
            "Line numbers are 1-based. Line 0 inserts before the first line."
        ),
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path inside the workspace.",
                },
                "line": {
                    "type": "integer",
                    "description": "Line number to insert BEFORE. 0 inserts at the top.",
                },
                "text": {
                    "type": "string",
                    "description": "Text to insert. A trailing newline is added if absent.",
                },
            },
            "required": ["path", "line", "text"],
            "additionalProperties": False,
        },
    )
    def insert_at_line(
        path: str,
        line: int,
        text: str,
    ) -> dict[str, Any]:
        target = registry.resolve_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        insert_text = text if text.endswith("\n") else text + "\n"
        insert_lines = insert_text.splitlines(keepends=True)

        clamped_line = max(0, min(line, len(lines)))
        lines[clamped_line:clamped_line] = insert_lines

        target.write_text("".join(lines), encoding="utf-8")
        return {
            "status": "inserted",
            "path": path,
            "at_line": clamped_line,
            "lines_inserted": len(insert_lines),
            "total_lines": len(lines),
        }

    registered.append("insert_at_line")

    @registry.register(
        name="apply_unified_diff",
        description=(
            "Apply a unified diff patch to a file. "
            "The diff should use standard unified format (--- a/file, +++ b/file, @@ hunks)."
        ),
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path to patch.",
                },
                "diff": {
                    "type": "string",
                    "description": "Unified diff content.",
                },
            },
            "required": ["path", "diff"],
            "additionalProperties": False,
        },
    )
    def apply_unified_diff(path: str, diff: str) -> dict[str, Any]:
        if len(diff) > MAX_DIFF_CHARS:
            raise ValueError(f"Diff exceeds {MAX_DIFF_CHARS} characters.")

        target = registry.resolve_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        original_lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        hunks = _parse_unified_diff(diff)
        if not hunks:
            raise ValueError("No valid hunks found in the diff.")

        patched_lines = _apply_hunks(original_lines, hunks)
        target.write_text("".join(patched_lines), encoding="utf-8")
        return {
            "status": "patched",
            "path": path,
            "hunks_applied": len(hunks),
            "original_lines": len(original_lines),
            "patched_lines": len(patched_lines),
        }

    registered.append("apply_unified_diff")

    @registry.register(
        name="delete_lines",
        description="Delete a range of lines from a file. Line numbers are 1-based, inclusive.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative file path inside the workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "First line to delete (1-based).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Last line to delete (1-based, inclusive).",
                },
            },
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
        },
    )
    def delete_lines(
        path: str,
        start_line: int,
        end_line: int,
    ) -> dict[str, Any]:
        target = registry.resolve_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {path}")

        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        total = len(lines)
        if start_line < 1 or end_line < start_line or start_line > total:
            raise ValueError(
                f"Invalid line range {start_line}-{end_line} for file with {total} lines."
            )
        clamped_end = min(end_line, total)
        deleted_count = clamped_end - start_line + 1
        del lines[start_line - 1 : clamped_end]

        target.write_text("".join(lines), encoding="utf-8")
        return {
            "status": "deleted",
            "path": path,
            "lines_deleted": deleted_count,
            "total_lines": len(lines),
        }

    registered.append("delete_lines")

    return registered


# --- Unified diff parser ---


_HUNK_HEADER_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@"
)


def _parse_unified_diff(diff: str) -> list[dict[str, Any]]:
    hunks: list[dict[str, Any]] = []
    current_hunk: dict[str, Any] | None = None

    for raw_line in diff.splitlines(keepends=True):
        line = raw_line
        if line.startswith("--- ") or line.startswith("+++ "):
            continue

        match = _HUNK_HEADER_RE.match(line)
        if match:
            if current_hunk is not None:
                hunks.append(current_hunk)
            current_hunk = {
                "old_start": int(match.group(1)),
                "old_count": int(match.group(2) or "1"),
                "new_start": int(match.group(3)),
                "new_count": int(match.group(4) or "1"),
                "lines": [],
            }
            continue

        if current_hunk is None:
            continue

        if line.startswith("+"):
            current_hunk["lines"].append(("add", line[1:]))
        elif line.startswith("-"):
            current_hunk["lines"].append(("remove", line[1:]))
        elif line.startswith(" ") or line.startswith("\t"):
            current_hunk["lines"].append(("context", line[1:] if line.startswith(" ") else line))
        elif line.strip() == "\\ No newline at end of file":
            continue

    if current_hunk is not None:
        hunks.append(current_hunk)

    return hunks


def _apply_hunks(
    original_lines: list[str],
    hunks: list[dict[str, Any]],
) -> list[str]:
    result = list(original_lines)
    offset = 0

    for hunk in hunks:
        old_start = hunk["old_start"] - 1 + offset
        hunk_lines = hunk["lines"]

        pos = old_start
        new_lines: list[str] = []
        ctx_pos = old_start

        for action, text in hunk_lines:
            if not text.endswith("\n"):
                text += "\n"
            if action == "context":
                ctx_pos += 1
                new_lines.append(text)
            elif action == "remove":
                ctx_pos += 1
            elif action == "add":
                new_lines.append(text)

        removed_count = sum(1 for a, _ in hunk_lines if a in ("context", "remove"))
        result[old_start : old_start + removed_count] = new_lines
        offset += len(new_lines) - removed_count

    return result
