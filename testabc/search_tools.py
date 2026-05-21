from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

PERMISSION_FILE_READ = "file.read"
MAX_REGEX_MATCHES = 100
MAX_FIND_FILES = 200
MAX_REGEX_PATTERN_LEN = 1000
SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", "node_modules",
    ".tox", ".mypy_cache", ".pytest_cache", "dist", "build",
    ".mini_openclaw_memory.sqlite3",
}
BINARY_EXTENSIONS = {
    ".pyc", ".pyo", ".exe", ".dll", ".so", ".dylib", ".bin",
    ".zip", ".gz", ".tar", ".7z", ".rar", ".bz2",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp",
    ".mp3", ".mp4", ".avi", ".mov", ".wav", ".flac",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".sqlite3", ".db",
}


def register_search_tools(registry: Any) -> list[str]:
    registered: list[str] = []

    def _iter_files(start: Path, glob: str | None = None) -> list[Path]:
        files: list[Path] = []
        for item in _walk_workspace(start):
            if item.is_file():
                if glob and not fnmatch.fnmatch(item.name, glob):
                    continue
                files.append(item)
        return files

    def _walk_workspace(start: Path) -> list[Path]:
        result: list[Path] = []
        stack = [start]
        while stack:
            current = stack.pop()
            try:
                entries = sorted(current.iterdir(), key=lambda p: p.name.lower())
            except PermissionError:
                continue
            for entry in entries:
                if entry.name in SKIP_DIRS:
                    continue
                result.append(entry)
                if entry.is_dir():
                    stack.append(entry)
        return result

    @registry.register(
        name="search_regex",
        description=(
            "Search for a regular expression pattern across files in the workspace. "
            "Returns matching lines with file paths and line numbers."
        ),
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Python regular expression to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Starting directory or file (relative path).",
                    "default": ".",
                },
                "file_glob": {
                    "type": "string",
                    "description": "Only search files matching this glob (e.g. '*.py').",
                },
                "ignore_case": {
                    "type": "boolean",
                    "description": "Case-insensitive matching.",
                    "default": True,
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max matches to return.",
                    "default": 50,
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    )
    def search_regex(
        pattern: str,
        path: str = ".",
        file_glob: str | None = None,
        ignore_case: bool = True,
        max_results: int = 50,
    ) -> dict[str, Any]:
        if len(pattern) > MAX_REGEX_PATTERN_LEN:
            raise ValueError(f"Regex pattern exceeds {MAX_REGEX_PATTERN_LEN} characters.")
        flags = re.IGNORECASE if ignore_case else 0
        try:
            compiled = re.compile(pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex: {exc}") from exc

        target = registry.resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        limit = min(max_results, MAX_REGEX_MATCHES)
        matches: list[dict[str, Any]] = []

        files = [target] if target.is_file() else _iter_files(target, file_glob)
        for file_path in files:
            if file_path.suffix in BINARY_EXTENSIONS:
                continue
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError):
                continue

            for line_number, line in enumerate(text.splitlines(), start=1):
                m = compiled.search(line)
                if m:
                    matches.append({
                        "path": display_path(registry, file_path),
                        "line": line_number,
                        "text": line.strip(),
                        "match": m.group(0),
                    })
                    if len(matches) >= limit:
                        break
            if len(matches) >= limit:
                break

        return {
            "pattern": pattern,
            "total_matches": len(matches),
            "truncated": len(matches) >= limit,
            "matches": matches,
        }

    registered.append("search_regex")

    @registry.register(
        name="find_files",
        description=(
            "Find files by name pattern (glob) in the workspace. "
            "Returns matching file paths."
        ),
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern to match filenames (e.g. '*.py', 'test_*', '**/*.json').",
                },
                "path": {
                    "type": "string",
                    "description": "Starting directory (relative).",
                    "default": ".",
                },
                "include_dirs": {
                    "type": "boolean",
                    "description": "Also include matching directories.",
                    "default": False,
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max results to return.",
                    "default": 100,
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    )
    def find_files(
        pattern: str,
        path: str = ".",
        include_dirs: bool = False,
        max_results: int = 100,
    ) -> dict[str, Any]:
        target = registry.resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        limit = min(max_results, MAX_FIND_FILES)
        results: list[dict[str, Any]] = []

        if "**" in pattern:
            for match_path in target.rglob(pattern.replace("**/", "")):
                if match_path.name in SKIP_DIRS:
                    continue
                if any(p.name in SKIP_DIRS for p in match_path.relative_to(target).parents):
                    continue
                if match_path.is_file() or (include_dirs and match_path.is_dir()):
                    results.append({
                        "path": display_path(registry, match_path),
                        "type": "dir" if match_path.is_dir() else "file",
                        "size": match_path.stat().st_size if match_path.is_file() else None,
                    })
                    if len(results) >= limit:
                        break
        else:
            for item in _walk_workspace(target):
                if not fnmatch.fnmatch(item.name, pattern):
                    continue
                if item.is_file() or (include_dirs and item.is_dir()):
                    results.append({
                            "path": display_path(registry, item),
                        "type": "dir" if item.is_dir() else "file",
                        "size": item.stat().st_size if item.is_file() else None,
                    })
                    if len(results) >= limit:
                        break

        return {
            "pattern": pattern,
            "total_found": len(results),
            "truncated": len(results) >= limit,
            "files": results,
        }

    registered.append("find_files")

    @registry.register(
        name="find_definition",
        description=(
            "Find function, class, or variable definitions by name in Python files. "
            "Searches for 'def name', 'class name', or 'name =' patterns."
        ),
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Symbol name to search for (function, class, or variable).",
                },
                "path": {
                    "type": "string",
                    "description": "Starting directory.",
                    "default": ".",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    )
    def find_definition(
        name: str,
        path: str = ".",
    ) -> dict[str, Any]:
        target = registry.resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        patterns = [
            re.compile(rf"^\s*(?:async\s+)?def\s+{re.escape(name)}\s*\("),
            re.compile(rf"^\s*class\s+{re.escape(name)}\s*[\(:]"),
            re.compile(rf"^{re.escape(name)}\s*="),
        ]

        results: list[dict[str, Any]] = []
        files = [target] if target.is_file() else _iter_files(target, "*.py")
        for file_path in files:
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, PermissionError):
                continue

            for line_number, line in enumerate(text.splitlines(), start=1):
                for pat in patterns:
                    if pat.search(line):
                        kind = "function"
                        if "class " in line:
                            kind = "class"
                        elif "=" in line and "def " not in line:
                            kind = "variable"
                        results.append({
                            "path": display_path(registry, file_path),
                            "line": line_number,
                            "kind": kind,
                            "text": line.strip(),
                        })
                        break

                if len(results) >= MAX_REGEX_MATCHES:
                    break
            if len(results) >= MAX_REGEX_MATCHES:
                break

        return {
            "name": name,
            "total_found": len(results),
            "definitions": results,
        }

    registered.append("find_definition")

    return registered


def display_path(registry: Any, path: Path) -> str:
    if hasattr(registry, "display_path"):
        return registry.display_path(path)
    return str(path.relative_to(registry.workspace))
