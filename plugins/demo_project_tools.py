from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from testabc.tools import PERMISSION_FILE_READ, ToolExecutionError


def register_tools(registry: Any) -> None:
    @registry.register(
        name="project_summary",
        description=(
            "Summarize the current workspace with top-level files, package files, "
            "test files, and a timestamp."
        ),
        permission=PERMISSION_FILE_READ,
        parallel_safe=True,
        parameters={
            "type": "object",
            "properties": {
                "include_tests": {
                    "type": "boolean",
                    "description": "Whether to include files under the tests directory.",
                    "default": True,
                },
                "max_files": {
                    "type": "integer",
                    "description": "Maximum number of files to include per section.",
                    "default": 20,
                    "minimum": 1,
                    "maximum": 100,
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def project_summary(include_tests: bool = True, max_files: int = 20) -> str:
        workspace = registry.workspace
        if not registry.path_is_allowed(workspace):
            raise ToolExecutionError("Workspace is outside the allowed file roots.")

        max_files = max(1, min(int(max_files), 100))
        package_dir = workspace / "testabc"
        tests_dir = workspace / "tests"

        summary = {
            "workspace": str(workspace),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "top_level": list_relative_files(workspace, workspace, max_files=max_files, recursive=False),
            "package_files": list_relative_files(workspace, package_dir, max_files=max_files),
            "test_files": list_relative_files(workspace, tests_dir, max_files=max_files) if include_tests else [],
        }
        return json.dumps(summary, ensure_ascii=False, indent=2)


def list_relative_files(
    workspace: Path,
    root: Path,
    *,
    max_files: int,
    recursive: bool = True,
) -> list[str]:
    if not root.exists():
        return []

    iterator = root.rglob("*") if recursive else root.iterdir()
    files = [item for item in iterator if item.is_file()]
    files.sort(key=lambda item: item.relative_to(workspace).as_posix().lower())
    return [item.relative_to(workspace).as_posix() for item in files[:max_files]]
