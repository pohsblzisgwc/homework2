from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

PERMISSION_FILE_READ = "file.read"
PERMISSION_FILE_WRITE = "file.write"

DEFAULT_GIT_TIMEOUT = 15
MAX_DIFF_OUTPUT_CHARS = 30_000
MAX_LOG_ENTRIES = 50


def register_git_tools(registry: Any) -> list[str]:
    registered: list[str] = []

    def _run_git(
        args: list[str],
        *,
        timeout: int = DEFAULT_GIT_TIMEOUT,
    ) -> dict[str, Any]:
        cmd = ["git"] + args
        try:
            result = subprocess.run(
                cmd,
                cwd=registry.workspace,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("git is not installed or not on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"git command timed out after {timeout}s: {' '.join(cmd)}"
            ) from exc

        if result.returncode != 0:
            stderr = result.stderr.strip()
            raise RuntimeError(f"git error (exit {result.returncode}): {stderr}")

        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "exit_code": result.returncode,
        }

    def _truncate(text: str, max_chars: int = MAX_DIFF_OUTPUT_CHARS) -> str:
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + "\n...[truncated]"

    @registry.register(
        name="git_status",
        description="Show the working tree status (staged, unstaged, untracked files).",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
    )
    def git_status() -> dict[str, Any]:
        porcelain = _run_git(["status", "--porcelain=v1"])["stdout"]
        staged, unstaged, untracked = [], [], []
        for line in porcelain.splitlines():
            if len(line) < 3:
                continue
            index_status = line[0]
            worktree_status = line[1]
            filepath = line[3:]
            if index_status not in (" ", "?"):
                staged.append({"status": index_status, "path": filepath})
            if worktree_status not in (" ", "?"):
                unstaged.append({"status": worktree_status, "path": filepath})
            if index_status == "?" and worktree_status == "?":
                untracked.append(filepath)

        branch_out = _run_git(["branch", "--show-current"])["stdout"].strip()
        return {
            "branch": branch_out or "(detached)",
            "staged": staged,
            "unstaged": unstaged,
            "untracked": untracked,
        }

    registered.append("git_status")

    @registry.register(
        name="git_diff",
        description=(
            "Show file differences. By default shows unstaged changes. "
            "Use staged=true for staged changes, or provide a specific path."
        ),
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Optional relative file or directory path to diff.",
                },
                "staged": {
                    "type": "boolean",
                    "description": "If true, show staged (cached) changes.",
                    "default": False,
                },
                "ref": {
                    "type": "string",
                    "description": "Compare against a specific ref (commit, branch, tag).",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def git_diff(
        path: str | None = None,
        staged: bool = False,
        ref: str | None = None,
    ) -> dict[str, Any]:
        args = ["diff"]
        if staged:
            args.append("--cached")
        if ref:
            _validate_ref(ref)
            args.append(ref)
        args.append("--")
        if path:
            registry.resolve_path(path)
            args.append(path)
        output = _run_git(args)["stdout"]
        return {"diff": _truncate(output)}

    registered.append("git_diff")

    @registry.register(
        name="git_log",
        description="Show recent commit history.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "max_count": {
                    "type": "integer",
                    "description": "Maximum number of commits to show.",
                    "default": 20,
                },
                "oneline": {
                    "type": "boolean",
                    "description": "Use single-line format.",
                    "default": True,
                },
                "path": {
                    "type": "string",
                    "description": "Show commits affecting this path only.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def git_log(
        max_count: int = 20,
        oneline: bool = True,
        path: str | None = None,
    ) -> dict[str, Any]:
        limit = min(max_count, MAX_LOG_ENTRIES)
        args = ["log", f"--max-count={limit}"]
        if oneline:
            args.append("--oneline")
        else:
            args.append("--format=%H %ai %an | %s")
        if path:
            registry.resolve_path(path)
            args += ["--", path]
        output = _run_git(args)["stdout"]
        return {"log": output.strip()}

    registered.append("git_log")

    @registry.register(
        name="git_add",
        description="Stage files for the next commit.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Relative paths to stage. Use ['.'] to stage all.",
                },
            },
            "required": ["paths"],
            "additionalProperties": False,
        },
    )
    def git_add(paths: list[str]) -> dict[str, Any]:
        if not paths:
            raise ValueError("At least one path is required.")
        for p in paths:
            if p != ".":
                registry.resolve_path(p)
        _run_git(["add", "--"] + paths)
        return {"status": "staged", "paths": paths}

    registered.append("git_add")

    @registry.register(
        name="git_commit",
        description="Create a new commit with staged changes.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "Commit message.",
                },
            },
            "required": ["message"],
            "additionalProperties": False,
        },
    )
    def git_commit(message: str) -> dict[str, Any]:
        if not message.strip():
            raise ValueError("Commit message cannot be empty.")
        output = _run_git(["commit", "-m", message])["stdout"]
        return {"status": "committed", "output": output.strip()}

    registered.append("git_commit")

    @registry.register(
        name="git_branch",
        description="List branches or create a new branch.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "create": {
                    "type": "string",
                    "description": "Name of a new branch to create. Omit to list branches.",
                },
                "from_ref": {
                    "type": "string",
                    "description": "Starting point for the new branch.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def git_branch(
        create: str | None = None,
        from_ref: str | None = None,
    ) -> dict[str, Any]:
        if create:
            _validate_branch_name(create)
            args = ["branch", create]
            if from_ref:
                _validate_ref(from_ref)
                args.append(from_ref)
            _run_git(args)
            return {"status": "created", "branch": create}

        output = _run_git(["branch", "--list", "--no-color"])["stdout"]
        branches = []
        current = ""
        for line in output.splitlines():
            name = line.lstrip("* ").strip()
            if not name:
                continue
            branches.append(name)
            if line.startswith("*"):
                current = name
        return {"current": current, "branches": branches}

    registered.append("git_branch")

    @registry.register(
        name="git_checkout",
        description="Switch branches or restore working tree files.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Branch name, commit ref, or file path to checkout.",
                },
                "create_branch": {
                    "type": "boolean",
                    "description": "If true, create a new branch and switch to it.",
                    "default": False,
                },
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    )
    def git_checkout(
        target: str,
        create_branch: bool = False,
    ) -> dict[str, Any]:
        _validate_ref(target)
        args = ["checkout"]
        if create_branch:
            args.append("-b")
        args.append(target)
        _run_git(args)
        return {"status": "checked_out", "target": target}

    registered.append("git_checkout")

    @registry.register(
        name="git_show",
        description="Show the contents of a file at a specific commit or ref.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "Commit hash, branch name, or tag (e.g. HEAD, HEAD~1, main).",
                    "default": "HEAD",
                },
                "path": {
                    "type": "string",
                    "description": "Relative file path to show.",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    def git_show(path: str, ref: str = "HEAD") -> dict[str, Any]:
        _validate_ref(ref)
        registry.resolve_path(path)
        output = _run_git(["show", f"{ref}:{path}"])["stdout"]
        return {"ref": ref, "path": path, "content": _truncate(output)}

    registered.append("git_show")

    return registered


def _validate_ref(ref: str) -> None:
    if not ref or len(ref) > 200:
        raise ValueError("Invalid git ref.")
    forbidden = ["..", "~{", " ", "\t", "\n", "\r", "\\", "^{"]
    for f in forbidden:
        if f in ref:
            raise ValueError(f"Suspicious characters in git ref: {ref!r}")


def _validate_branch_name(name: str) -> None:
    _validate_ref(name)
    if name.startswith("-"):
        raise ValueError("Branch name cannot start with '-'.")
    if "/" in name and name.startswith("/"):
        raise ValueError("Branch name cannot start with '/'.")
