from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


DEFAULT_TERMINAL_TIMEOUT_SECONDS = 30
DEFAULT_TERMINAL_MAX_OUTPUT_CHARS = 12000
DEFAULT_TERMINAL_MAX_COMMAND_CHARS = 20000
DEFAULT_BLOCKED_TERMINAL_COMMANDS = (
    "cmd",
    "powershell",
    "pwsh",
    "bash",
    "sh",
    "zsh",
    "fish",
    "wscript",
    "cscript",
    "rm",
    "del",
    "erase",
    "rmdir",
    "rd",
    "remove-item",
    "ri",
    "format",
    "shutdown",
    "reboot",
    "restart-computer",
    "stop-computer",
    "mkfs",
    "dd",
    "diskpart",
    "reg",
    "regedit",
    "takeown",
    "icacls",
    "sudo",
    "su",
    "chmod",
    "chown",
)

SPECIAL_DIRECTORY_NAMES = {
    "workspace",
    "home",
    "desktop",
    "documents",
    "downloads",
    "temp",
}
UNSUPPORTED_SHELL_TOKENS = {
    ";",
    "&",
    "&&",
    "|",
    "||",
    ">",
    ">>",
    "<",
    "<<",
    "|&",
    "(",
    ")",
}


def register_terminal_tools(registry: Any, *, permission: str | None = None) -> list[str]:
    registered: list[str] = []

    @registry.register(
        name="run_python_code",
        description=(
            "Run a non-interactive Python code snippet directly with the current "
            "Python interpreter from the workspace. This avoids creating temporary "
            "script files and returns exit code, stdout, stderr, and metadata."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python source code to execute. Multi-line code is supported.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Optional timeout in seconds, capped by permissions.",
                    "default": DEFAULT_TERMINAL_TIMEOUT_SECONDS,
                },
                "input_text": {
                    "type": "string",
                    "description": "Optional stdin text passed to the Python process.",
                    "default": "",
                },
                "args": {
                    "type": "array",
                    "description": "Optional command line arguments exposed through sys.argv[1:].",
                    "items": {"type": "string"},
                    "default": [],
                },
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    )
    def run_python_code(
        code: str,
        timeout_seconds: int | None = None,
        input_text: str = "",
        args: list[str] | None = None,
        **kwargs: Any,
    ) -> str:
        if "python" in normalize_command_set(registry.permissions.terminal_blocked_commands):
            raise ValueError("Python execution is blocked by terminal permissions.")
        validate_python_code(code, registry.permissions)
        timeout_value = kwargs.get("timeout") or timeout_seconds
        timeout = normalize_terminal_timeout(
            timeout_value,
            registry.permissions.terminal_timeout_seconds,
        )
        argv = [sys.executable, "-c", code, *(str(item) for item in (args or []))]
        started = time.monotonic()
        try:
            result = subprocess.run(
                argv,
                cwd=registry.workspace,
                input=input_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            return json.dumps(
                {
                    "command": [sys.executable, "-c", "<code>"],
                    "cwd": str(registry.workspace),
                    "timed_out": True,
                    "timeout_seconds": timeout,
                    "duration_seconds": round(duration, 3),
                    "stdout": truncate_terminal_output(
                        coerce_process_output(exc.stdout),
                        registry.permissions.terminal_max_output_chars,
                    ),
                    "stderr": truncate_terminal_output(
                        coerce_process_output(exc.stderr),
                        registry.permissions.terminal_max_output_chars,
                    ),
                    "temporary_files_created": 0,
                },
                ensure_ascii=False,
                indent=2,
            )

        duration = time.monotonic() - started
        return json.dumps(
            {
                "command": [sys.executable, "-c", "<code>"],
                "cwd": str(registry.workspace),
                "exit_code": result.returncode,
                "timed_out": False,
                "duration_seconds": round(duration, 3),
                "stdout": truncate_terminal_output(
                    result.stdout,
                    registry.permissions.terminal_max_output_chars,
                ),
                "stderr": truncate_terminal_output(
                    result.stderr,
                    registry.permissions.terminal_max_output_chars,
                ),
                "temporary_files_created": 0,
            },
            ensure_ascii=False,
            indent=2,
        )

    registered.append("run_python_code")

    @registry.register(
        name="run_terminal_command",
        description=(
            "Run a non-interactive executable command in the allowed workspace. "
            "The command is invoked directly without a shell, and path-like arguments "
            "must stay inside the allowed file roots. Returns exit code, stdout, stderr, "
            "and execution metadata. Multi-line commands are supported when "
            "terminal_allow_multiline is enabled and are executed one line at a time."
        ),
        permission=permission,
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Command line to execute from the workspace directory.",
                },
                "input_text": {
                    "type": "string",
                    "description": "Optional stdin text for non-interactive commands.",
                    "default": "",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Optional timeout in seconds, capped by permissions.",
                    "default": DEFAULT_TERMINAL_TIMEOUT_SECONDS,
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    )
    def run_terminal_command(
        command: str = "",
        timeout_seconds: int | None = None,
        input_text: str = "",
        **kwargs: Any,
    ) -> str:
        command = kwargs.get("cmd") or kwargs.get("command_line") or command
        timeout_value = kwargs.get("timeout") or timeout_seconds
        timeout = normalize_terminal_timeout(
            timeout_value,
            registry.permissions.terminal_timeout_seconds,
        )
        validate_terminal_command(command, registry.permissions)
        if getattr(registry.permissions, "full_access", False):
            return run_terminal_command_full_access(
                registry=registry,
                command=command,
                input_text=input_text,
                timeout=timeout,
            )
        command_batches = parse_terminal_command_lines(command, registry)

        started = time.monotonic()
        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        exit_code = 0
        try:
            for index, argv in enumerate(command_batches):
                elapsed = time.monotonic() - started
                remaining_timeout = max(1, timeout - int(elapsed))
                result = subprocess.run(
                    argv,
                    cwd=registry.workspace,
                    shell=False,
                    input=input_text if index == 0 else "",
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=remaining_timeout,
                )
                stdout_parts.append(result.stdout)
                stderr_parts.append(result.stderr)
                exit_code = result.returncode
                if result.returncode != 0:
                    break
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            return json.dumps(
                {
                    "command": command,
                    "commands": command_batches,
                    "cwd": str(registry.workspace),
                    "timed_out": True,
                    "temporary_script_used": False,
                    "timeout_seconds": timeout,
                    "duration_seconds": round(duration, 3),
                    "stdout": truncate_terminal_output(
                        "".join(stdout_parts) + coerce_process_output(exc.stdout),
                        registry.permissions.terminal_max_output_chars,
                    ),
                    "stderr": truncate_terminal_output(
                        "".join(stderr_parts) + coerce_process_output(exc.stderr),
                        registry.permissions.terminal_max_output_chars,
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        except OSError as exc:
            raise ValueError(f"Could not launch terminal command: {exc}") from exc

        duration = time.monotonic() - started
        return json.dumps(
            {
                "command": command,
                "commands": command_batches,
                "cwd": str(registry.workspace),
                "exit_code": exit_code,
                "timed_out": False,
                "temporary_script_used": False,
                "duration_seconds": round(duration, 3),
                "stdout": truncate_terminal_output(
                    "".join(stdout_parts),
                    registry.permissions.terminal_max_output_chars,
                ),
                "stderr": truncate_terminal_output(
                    "".join(stderr_parts),
                    registry.permissions.terminal_max_output_chars,
                ),
            },
            ensure_ascii=False,
            indent=2,
        )

    registered.append("run_terminal_command")
    return registered


def normalize_terminal_timeout(value: Any, max_timeout: int) -> int:
    if value is None:
        timeout = max_timeout
    else:
        timeout = int(value)
    if timeout <= 0:
        raise ValueError("Terminal timeout must be greater than zero.")
    if timeout > max_timeout:
        raise ValueError(
            f"Terminal timeout {timeout}s exceeds the permitted maximum {max_timeout}s."
        )
    return timeout


def validate_python_code(code: str, permissions: Any) -> None:
    if not isinstance(code, str):
        raise ValueError("Python code must be a string.")
    if not code.strip():
        raise ValueError("Python code cannot be empty.")
    max_chars = normalize_positive_limit(
        permissions.terminal_max_command_chars,
        DEFAULT_TERMINAL_MAX_COMMAND_CHARS,
    )
    if len(code) > max_chars:
        raise ValueError(f"Python code is too long; limit is {max_chars} characters.")
    if "\x00" in code:
        raise ValueError("Python code cannot contain NUL bytes.")


def validate_terminal_command(command: str, permissions: Any) -> None:
    if not isinstance(command, str):
        raise ValueError("Terminal command must be a string.")

    stripped = command.strip()
    if not stripped:
        raise ValueError("Terminal command cannot be empty.")
    max_chars = normalize_positive_limit(
        permissions.terminal_max_command_chars,
        DEFAULT_TERMINAL_MAX_COMMAND_CHARS,
    )
    if len(stripped) > max_chars:
        raise ValueError(f"Terminal command is too long; limit is {max_chars} characters.")
    if "\x00" in stripped:
        raise ValueError("Terminal command cannot contain NUL bytes.")
    if not permissions.terminal_allow_multiline and any(char in stripped for char in ("\r", "\n")):
        raise ValueError("Terminal command must be a single line.")
    if getattr(permissions, "full_access", False):
        return

    heads = normalized_terminal_command_heads(stripped)
    if not heads:
        raise ValueError("Terminal command did not contain an executable name.")

    blocked = normalize_command_set(permissions.terminal_blocked_commands)
    blocked_hits = sorted({head for head in heads if head in blocked})
    if blocked_hits:
        raise ValueError(
            "Terminal command blocked by permissions: "
            + ", ".join(blocked_hits)
        )

    allowed = normalize_command_set(permissions.terminal_allowed_commands)
    if allowed:
        denied_heads = sorted({head for head in heads if head not in allowed})
        if denied_heads:
            raise ValueError(
                "Terminal command is not in the allowed command list: "
                + ", ".join(denied_heads)
            )


def parse_terminal_command_lines(command: str, registry: Any) -> list[list[str]]:
    commands: list[list[str]] = []
    for line in command.splitlines() or [command]:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            tokens = [dequote_terminal_token(token) for token in tokenize_terminal_command(stripped)]
        except ValueError as exc:
            raise ValueError(f"Could not parse terminal command: {exc}") from exc
        if not tokens:
            continue
        validate_terminal_tokens(tokens, registry)
        commands.append(tokens)
    if not commands:
        raise ValueError("Terminal command did not contain an executable name.")
    return commands


def run_terminal_command_full_access(
    *,
    registry: Any,
    command: str,
    input_text: str,
    timeout: int,
) -> str:
    started = time.monotonic()
    process_command: str | list[str] = command
    use_shell = True
    temporary_script: Path | None = None
    if any(char in command for char in ("\r", "\n")):
        temporary_script = write_temporary_shell_script(command)
        if os.name == "nt":
            process_command = ["cmd.exe", "/d", "/s", "/c", str(temporary_script)]
        else:
            process_command = ["/bin/sh", str(temporary_script)]
        use_shell = False
    try:
        result = subprocess.run(
            process_command,
            cwd=registry.workspace,
            shell=use_shell,
            input=input_text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        duration = time.monotonic() - started
        if temporary_script is not None:
            remove_temporary_script(temporary_script)
        return json.dumps(
            {
                "command": command,
                "cwd": str(registry.workspace),
                "timed_out": True,
                "temporary_script_used": temporary_script is not None,
                "timeout_seconds": timeout,
                "duration_seconds": round(duration, 3),
                "stdout": truncate_terminal_output(
                    coerce_process_output(exc.stdout),
                    registry.permissions.terminal_max_output_chars,
                ),
                "stderr": truncate_terminal_output(
                    coerce_process_output(exc.stderr),
                    registry.permissions.terminal_max_output_chars,
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    finally:
        if temporary_script is not None:
            remove_temporary_script(temporary_script)

    duration = time.monotonic() - started
    return json.dumps(
        {
            "command": command,
            "cwd": str(registry.workspace),
            "exit_code": result.returncode,
            "timed_out": False,
            "temporary_script_used": temporary_script is not None,
            "duration_seconds": round(duration, 3),
            "stdout": truncate_terminal_output(
                result.stdout,
                registry.permissions.terminal_max_output_chars,
            ),
            "stderr": truncate_terminal_output(
                result.stderr,
                registry.permissions.terminal_max_output_chars,
            ),
        },
        ensure_ascii=False,
        indent=2,
    )


def validate_terminal_tokens(tokens: list[str], registry: Any) -> None:
    for token in tokens:
        if token in UNSUPPORTED_SHELL_TOKENS:
            raise ValueError(
                "Shell operators and redirection are not supported. "
                "Run a direct executable with explicit arguments instead."
            )

    for token in iter_path_like_tokens(tokens[1:]):
        registry.resolve_path(token)


def iter_path_like_tokens(tokens: list[str]) -> list[str]:
    candidates: list[str] = []
    skip_value_for = {
        "-c",
        "/c",
        "-m",
        "-command",
        "/command",
        "-encodedcommand",
        "/encodedcommand",
    }
    previous_option = ""
    for token in tokens:
        normalized = str(token).strip().strip("\"'")
        if not normalized:
            continue
        if previous_option in skip_value_for:
            previous_option = ""
            continue
        if normalized.startswith(("-", "/")) and "=" in normalized:
            _, value = normalized.split("=", 1)
            if looks_like_path_token(value):
                candidates.append(value)
            previous_option = ""
            continue
        if normalized.startswith("-"):
            previous_option = normalized.lower()
            continue
        if os.name == "nt" and normalized.startswith("/") and not looks_like_path_token(normalized):
            previous_option = normalized.lower()
            continue
        if looks_like_path_token(normalized):
            candidates.append(normalized)
        previous_option = ""
    return candidates


def looks_like_path_token(token: str) -> bool:
    value = str(token).strip()
    if not value:
        return False
    if value in {".", ".."}:
        return True
    if value.startswith("~"):
        return True
    if value.startswith("{") and "}" in value:
        return True
    if "://" in value:
        scheme = value.split("://", 1)[0].strip().lower()
        return scheme in SPECIAL_DIRECTORY_NAMES
    if ":" in value:
        prefix, _suffix = value.split(":", 1)
        lowered = prefix.strip().lower()
        if lowered in SPECIAL_DIRECTORY_NAMES:
            return True
        if len(prefix) == 1 and prefix.isalpha():
            return True
    if value.startswith("%") and "%" in value[1:]:
        return True
    return "\\" in value or "/" in value


def dequote_terminal_token(token: str) -> str:
    value = str(token).strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def normalized_terminal_command_heads(command: str) -> list[str]:
    heads: list[str] = []
    for line in command.splitlines() or [command]:
        if not line.strip():
            continue
        try:
            tokens = tokenize_terminal_command(line)
        except ValueError as exc:
            raise ValueError(f"Could not parse terminal command: {exc}") from exc

        expect_head = True
        for token in tokens:
            if is_shell_separator(token):
                expect_head = True
                continue
            if expect_head:
                normalized = normalize_command_name(token)
                if normalized:
                    heads.append(normalized)
                    expect_head = False
    return heads


def tokenize_terminal_command(command: str) -> list[str]:
    lexer = shlex.shlex(
        command,
        posix=(os.name != "nt"),
        punctuation_chars=True,
    )
    lexer.whitespace_split = True
    lexer.commenters = ""
    return list(lexer)


def is_shell_separator(token: str) -> bool:
    return token in {";", "&", "&&", "|", "||"}


def normalize_command_set(values: tuple[str, ...]) -> set[str]:
    return {
        normalized
        for value in values
        for normalized in [normalize_command_name(str(value))]
        if normalized
    }


def normalize_command_name(value: str) -> str:
    token = value.strip().strip("\"'")
    if not token:
        return ""

    name = Path(token).name.lower()
    for suffix in (".exe", ".cmd", ".bat", ".ps1"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def normalize_positive_limit(value: int, default: int) -> int:
    try:
        normalized = int(value)
    except (TypeError, ValueError):
        normalized = default
    return normalized if normalized > 0 else default


def truncate_terminal_output(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n...[truncated {omitted} chars]"


def coerce_process_output(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def write_temporary_shell_script(command: str) -> Path:
    suffix = ".cmd" if os.name == "nt" else ".sh"
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        suffix=suffix,
        prefix="mini_openclaw_",
        delete=False,
    ) as handle:
        if os.name != "nt":
            handle.write("set -e\n")
        handle.write(command)
        if not command.endswith("\n"):
            handle.write("\n")
        return Path(handle.name)


def remove_temporary_script(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError:
        return
