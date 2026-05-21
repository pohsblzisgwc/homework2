from __future__ import annotations

import json
import subprocess
import time
from typing import Any

PERMISSION_TERMINAL = "terminal.run"
DEFAULT_TEST_TIMEOUT = 120
MAX_OUTPUT_CHARS = 30_000


def register_test_tools(registry: Any) -> list[str]:
    registered: list[str] = []

    def _truncate(text: str) -> str:
        if len(text) <= MAX_OUTPUT_CHARS:
            return text
        return text[:MAX_OUTPUT_CHARS] + "\n...[truncated]"

    @registry.register(
        name="run_pytest",
        description=(
            "Run pytest and return structured results including pass/fail/skip counts, "
            "failure details with assertion messages and tracebacks."
        ),
        permission=PERMISSION_TERMINAL,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Test file or directory (relative). Default runs all tests.",
                    "default": ".",
                },
                "pattern": {
                    "type": "string",
                    "description": "Only run tests matching this keyword expression (-k flag).",
                },
                "markers": {
                    "type": "string",
                    "description": "Only run tests matching this marker expression (-m flag).",
                },
                "verbose": {
                    "type": "boolean",
                    "description": "Verbose output.",
                    "default": False,
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Timeout for the entire test run.",
                    "default": DEFAULT_TEST_TIMEOUT,
                },
                "extra_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Additional command-line arguments to pass to pytest.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def run_pytest(
        path: str = ".",
        pattern: str | None = None,
        markers: str | None = None,
        verbose: bool = False,
        timeout_seconds: int = DEFAULT_TEST_TIMEOUT,
        extra_args: list[str] | None = None,
    ) -> dict[str, Any]:
        cmd = ["python", "-m", "pytest", path, "--tb=short", "--no-header", "-q"]
        if verbose:
            cmd.append("-v")
        if pattern:
            cmd += ["-k", pattern]
        if markers:
            cmd += ["-m", markers]
        if extra_args:
            _validate_extra_args(extra_args)
            cmd += extra_args

        return _run_test_command(cmd, timeout_seconds)

    registered.append("run_pytest")

    @registry.register(
        name="run_unittest",
        description=(
            "Run Python unittest and return structured results. "
            "Discovers tests from the given path."
        ),
        permission=PERMISSION_TERMINAL,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Test file, module, or directory (relative).",
                    "default": ".",
                },
                "pattern": {
                    "type": "string",
                    "description": "File discovery pattern (e.g. 'test_*.py').",
                    "default": "test_*.py",
                },
                "verbose": {
                    "type": "boolean",
                    "description": "Verbose output.",
                    "default": False,
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Timeout for the entire test run.",
                    "default": DEFAULT_TEST_TIMEOUT,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def run_unittest(
        path: str = ".",
        pattern: str = "test_*.py",
        verbose: bool = False,
        timeout_seconds: int = DEFAULT_TEST_TIMEOUT,
    ) -> dict[str, Any]:
        cmd = ["python", "-m", "unittest", "discover", "-s", path, "-p", pattern]
        if verbose:
            cmd.append("-v")

        return _run_test_command(cmd, timeout_seconds)

    registered.append("run_unittest")

    @registry.register(
        name="run_test_command",
        description=(
            "Run an arbitrary test command (e.g. npm test, cargo test) "
            "and return structured output."
        ),
        permission=PERMISSION_TERMINAL,
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to run.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Timeout in seconds.",
                    "default": DEFAULT_TEST_TIMEOUT,
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    )
    def run_test_command(
        command: str,
        timeout_seconds: int = DEFAULT_TEST_TIMEOUT,
    ) -> dict[str, Any]:
        return _run_test_command_shell(command, timeout_seconds)

    registered.append("run_test_command")

    def _run_test_command(
        cmd: list[str],
        timeout: int,
    ) -> dict[str, Any]:
        started = time.monotonic()
        try:
            result = subprocess.run(
                cmd,
                cwd=registry.workspace,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=min(timeout, DEFAULT_TEST_TIMEOUT),
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"Command not found: {cmd[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            return {
                "status": "timeout",
                "command": " ".join(cmd),
                "duration_seconds": round(duration, 3),
                "stdout": _truncate(coerce(exc.stdout)),
                "stderr": _truncate(coerce(exc.stderr)),
            }

        duration = time.monotonic() - started
        summary = _parse_test_summary(result.stdout + "\n" + result.stderr)

        return {
            "status": "passed" if result.returncode == 0 else "failed",
            "exit_code": result.returncode,
            "duration_seconds": round(duration, 3),
            "summary": summary,
            "stdout": _truncate(result.stdout),
            "stderr": _truncate(result.stderr),
        }

    def _run_test_command_shell(
        command: str,
        timeout: int,
    ) -> dict[str, Any]:
        started = time.monotonic()
        try:
            result = subprocess.run(
                command,
                cwd=registry.workspace,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=min(timeout, DEFAULT_TEST_TIMEOUT),
            )
        except subprocess.TimeoutExpired as exc:
            duration = time.monotonic() - started
            return {
                "status": "timeout",
                "command": command,
                "duration_seconds": round(duration, 3),
                "stdout": _truncate(coerce(exc.stdout)),
                "stderr": _truncate(coerce(exc.stderr)),
            }

        duration = time.monotonic() - started
        summary = _parse_test_summary(result.stdout + "\n" + result.stderr)

        return {
            "status": "passed" if result.returncode == 0 else "failed",
            "exit_code": result.returncode,
            "duration_seconds": round(duration, 3),
            "summary": summary,
            "stdout": _truncate(result.stdout),
            "stderr": _truncate(result.stderr),
        }

    return registered


def _parse_test_summary(output: str) -> dict[str, Any]:
    import re

    summary: dict[str, Any] = {}

    # pytest style: "5 passed, 2 failed, 1 skipped"
    pytest_match = re.search(
        r"(\d+)\s+passed", output
    )
    if pytest_match:
        summary["passed"] = int(pytest_match.group(1))

    failed_match = re.search(r"(\d+)\s+failed", output)
    if failed_match:
        summary["failed"] = int(failed_match.group(1))

    skipped_match = re.search(r"(\d+)\s+skipped", output)
    if skipped_match:
        summary["skipped"] = int(skipped_match.group(1))

    error_match = re.search(r"(\d+)\s+error", output)
    if error_match:
        summary["errors"] = int(error_match.group(1))

    # unittest style: "Ran 10 tests in 1.234s" + "OK" / "FAILED (failures=2, errors=1)"
    unittest_ran = re.search(r"Ran\s+(\d+)\s+test", output)
    if unittest_ran:
        summary["total"] = int(unittest_ran.group(1))

    unittest_fail = re.search(r"FAILED\s*\(([^)]+)\)", output)
    if unittest_fail:
        detail = unittest_fail.group(1)
        for part in detail.split(","):
            part = part.strip()
            kv = part.split("=")
            if len(kv) == 2:
                key = kv[0].strip()
                try:
                    summary[key] = int(kv[1].strip())
                except ValueError:
                    pass

    if "OK" in output and unittest_ran and "FAILED" not in output:
        total = summary.get("total", 0)
        summary.setdefault("passed", total)

    # Extract failure blocks (FAILED/FAIL lines)
    failure_lines = []
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("FAIL:") or stripped.startswith("FAILED "):
            failure_lines.append(stripped)
        elif "AssertionError" in stripped:
            failure_lines.append(stripped)
        elif "AssertionError" in line or "assert " in line.lower():
            if "FAIL" in output or "failed" in output.lower():
                failure_lines.append(stripped)

    if failure_lines:
        summary["failure_details"] = failure_lines[:20]

    return summary


def _validate_extra_args(args: list[str]) -> None:
    blocked = {"--co", "--collect-only", "--forked", "--boxed"}
    for arg in args:
        if arg.startswith("--rootdir"):
            raise ValueError("Cannot override --rootdir.")
        if arg in blocked:
            raise ValueError(f"Blocked pytest argument: {arg}")


def coerce(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)
