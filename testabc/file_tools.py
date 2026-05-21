from __future__ import annotations

import base64
import fnmatch
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

PERMISSION_FILE_READ = "file.read"
PERMISSION_FILE_WRITE = "file.write"
DEFAULT_MAX_BINARY_BYTES = 1024 * 1024


def register_file_operation_tools(registry: Any) -> list[str]:
    registered: list[str] = []

    @registry.register(
        name="copy_file",
        description="Copy one file inside the workspace.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "source_path": {"type": "string"},
                "destination_path": {"type": "string"},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["source_path", "destination_path"],
            "additionalProperties": False,
        },
    )
    def copy_file(
        source_path: str,
        destination_path: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        source = require_file(resolve(registry, source_path), source_path)
        destination = resolve(registry, destination_path)
        ensure_can_write_destination(destination, overwrite=overwrite)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return path_result("copied_file", registry, destination)

    registered.append("copy_file")

    @registry.register(
        name="copy_directory",
        description="Copy a directory tree inside the workspace.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "source_path": {"type": "string"},
                "destination_path": {"type": "string"},
                "overwrite": {
                    "type": "boolean",
                    "description": "When true, merge into an existing destination and replace files.",
                    "default": False,
                },
            },
            "required": ["source_path", "destination_path"],
            "additionalProperties": False,
        },
    )
    def copy_directory(
        source_path: str,
        destination_path: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        source = require_directory(resolve(registry, source_path), source_path)
        destination = resolve(registry, destination_path)
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Destination already exists: {destination_path}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination, dirs_exist_ok=overwrite)
        return path_result("copied_directory", registry, destination)

    registered.append("copy_directory")

    @registry.register(
        name="move_path",
        description="Move a file or directory inside the workspace.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "source_path": {"type": "string"},
                "destination_path": {"type": "string"},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["source_path", "destination_path"],
            "additionalProperties": False,
        },
    )
    def move_path(
        source_path: str,
        destination_path: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        source = require_existing(resolve(registry, source_path), source_path)
        destination = resolve(registry, destination_path)
        ensure_not_workspace_root(registry, source)
        ensure_can_write_destination(destination, overwrite=overwrite)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and overwrite:
            remove_existing(destination)
        shutil.move(str(source), str(destination))
        return path_result("moved_path", registry, destination)

    registered.append("move_path")

    @registry.register(
        name="rename_path",
        description="Rename a file or directory without moving it to another directory.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "source_path": {"type": "string"},
                "new_name": {
                    "type": "string",
                    "description": "New basename only, not a path.",
                },
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["source_path", "new_name"],
            "additionalProperties": False,
        },
    )
    def rename_path(
        source_path: str,
        new_name: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        if Path(new_name).name != new_name or new_name in {"", ".", ".."}:
            raise ValueError("new_name must be a plain file or directory name.")
        source = require_existing(resolve(registry, source_path), source_path)
        ensure_not_workspace_root(registry, source)
        destination = source.parent / new_name
        ensure_can_write_destination(destination, overwrite=overwrite)
        if destination.exists() and overwrite:
            remove_existing(destination)
        source.rename(destination)
        return path_result("renamed_path", registry, destination)

    registered.append("rename_path")

    @registry.register(
        name="delete_file",
        description="Delete one file inside the workspace.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    def delete_file(path: str) -> dict[str, Any]:
        target = require_file(resolve(registry, path), path)
        target.unlink()
        return {"deleted_file": normalize_relative(registry, target)}

    registered.append("delete_file")

    @registry.register(
        name="delete_directory",
        description="Delete a directory inside the workspace. Set recursive=true for non-empty directories.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "recursive": {"type": "boolean", "default": False},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    def delete_directory(path: str, recursive: bool = False) -> dict[str, Any]:
        target = require_directory(resolve(registry, path), path)
        ensure_not_workspace_root(registry, target)
        if recursive:
            shutil.rmtree(target)
        else:
            target.rmdir()
        return {"deleted_directory": normalize_relative(registry, target)}

    registered.append("delete_directory")

    @registry.register(
        name="get_file_info",
        description="Get metadata for a file or directory inside the workspace.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    def get_file_info(path: str) -> dict[str, Any]:
        target = require_existing(resolve(registry, path), path)
        stat = target.stat()
        return {
            "path": normalize_relative(registry, target),
            "type": "directory" if target.is_dir() else "file",
            "size_bytes": stat.st_size,
            "created_at": format_timestamp(stat.st_ctime),
            "modified_at": format_timestamp(stat.st_mtime),
            "readable": os.access(target, os.R_OK),
            "writable": os.access(target, os.W_OK),
        }

    registered.append("get_file_info")

    @registry.register(
        name="create_directory",
        description="Create a directory inside the workspace.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "parents": {"type": "boolean", "default": True},
                "exist_ok": {"type": "boolean", "default": True},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    def create_directory(
        path: str,
        parents: bool = True,
        exist_ok: bool = True,
    ) -> dict[str, Any]:
        target = resolve(registry, path)
        target.mkdir(parents=parents, exist_ok=exist_ok)
        return path_result("created_directory", registry, target)

    registered.append("create_directory")

    @registry.register(
        name="read_binary_file",
        description="Read a binary file as base64 from the workspace.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "max_bytes": {
                    "type": "integer",
                    "description": "Maximum bytes to read and return.",
                    "default": DEFAULT_MAX_BINARY_BYTES,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    def read_binary_file(
        path: str,
        max_bytes: int = DEFAULT_MAX_BINARY_BYTES,
    ) -> dict[str, Any]:
        target = require_file(resolve(registry, path), path)
        limit = normalize_positive_int(max_bytes, "max_bytes")
        size = target.stat().st_size
        with target.open("rb") as handle:
            data = handle.read(limit)
        return {
            "path": normalize_relative(registry, target),
            "base64": base64.b64encode(data).decode("ascii"),
            "size_bytes": size,
            "returned_bytes": len(data),
            "truncated": size > len(data),
        }

    registered.append("read_binary_file")

    @registry.register(
        name="write_binary_file",
        description="Write a base64-encoded binary file inside the workspace.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "base64": {"type": "string"},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["path", "base64"],
            "additionalProperties": False,
        },
    )
    def write_binary_file(
        path: str,
        base64: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        target = resolve(registry, path)
        ensure_can_write_destination(target, overwrite=overwrite)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = decode_base64(base64)
        target.write_bytes(data)
        return {
            "written_file": normalize_relative(registry, target),
            "bytes": len(data),
        }

    registered.append("write_binary_file")

    @registry.register(
        name="zip_path",
        description="Create a zip archive from a file or directory inside the workspace.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "source_path": {"type": "string"},
                "archive_path": {"type": "string"},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["source_path", "archive_path"],
            "additionalProperties": False,
        },
    )
    def zip_path(
        source_path: str,
        archive_path: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        source = require_existing(resolve(registry, source_path), source_path)
        archive = resolve(registry, archive_path)
        ensure_can_write_destination(archive, overwrite=overwrite)
        archive.parent.mkdir(parents=True, exist_ok=True)
        file_count = 0
        with ZipFile(archive, "w", ZIP_DEFLATED) as zip_file:
            if source.is_file():
                zip_file.write(source, source.name)
                file_count = 1
            else:
                for item in sorted(source.rglob("*")):
                    if not item.is_file() or item.resolve() == archive.resolve():
                        continue
                    zip_file.write(item, item.relative_to(source.parent))
                    file_count += 1
        return {
            "archive_path": normalize_relative(registry, archive),
            "source_path": normalize_relative(registry, source),
            "file_count": file_count,
        }

    registered.append("zip_path")

    @registry.register(
        name="unzip_archive",
        description="Extract a zip archive into a workspace directory with path traversal protection.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "archive_path": {"type": "string"},
                "destination_path": {"type": "string"},
                "overwrite": {"type": "boolean", "default": False},
            },
            "required": ["archive_path", "destination_path"],
            "additionalProperties": False,
        },
    )
    def unzip_archive(
        archive_path: str,
        destination_path: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        archive = require_file(resolve(registry, archive_path), archive_path)
        destination = resolve(registry, destination_path)
        destination.mkdir(parents=True, exist_ok=True)
        extracted = 0
        with ZipFile(archive) as zip_file:
            for member in zip_file.infolist():
                target = safe_zip_member_target(destination, member.filename)
                if target.exists() and not overwrite:
                    raise FileExistsError(
                        f"Destination member already exists: {target}"
                    )
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zip_file.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
                extracted += 1
        return {
            "archive_path": normalize_relative(registry, archive),
            "destination_path": normalize_relative(registry, destination),
            "file_count": extracted,
        }

    registered.append("unzip_archive")

    @registry.register(
        name="cleanup_temporary_files",
        description=(
            "Clean files from an agent-owned temporary directory. By default this "
            "removes files under .mini_openclaw_tmp and refuses arbitrary project paths."
        ),
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Temporary directory to clean; basename must be .mini_openclaw_tmp.",
                    "default": ".mini_openclaw_tmp",
                },
                "patterns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Glob patterns of files to delete.",
                    "default": ["*"],
                },
                "recursive": {"type": "boolean", "default": True},
                "remove_empty_directory": {"type": "boolean", "default": True},
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def cleanup_temporary_files(
        directory: str = ".mini_openclaw_tmp",
        patterns: list[str] | None = None,
        recursive: bool = True,
        remove_empty_directory: bool = True,
    ) -> dict[str, Any]:
        target = resolve(registry, directory)
        if target.name != ".mini_openclaw_tmp":
            raise ValueError(
                "cleanup_temporary_files only cleans directories named .mini_openclaw_tmp."
            )
        if not target.exists():
            return {
                "directory": normalize_relative(registry, target),
                "deleted_files": 0,
                "deleted_directories": 0,
                "existed": False,
            }
        require_directory(target, directory)
        globs = patterns or ["*"]
        files = [item for item in target.rglob("*") if item.is_file()] if recursive else [
            item for item in target.iterdir() if item.is_file()
        ]
        deleted_files = 0
        for file_path in files:
            if any(fnmatch.fnmatch(file_path.name, pattern) for pattern in globs):
                file_path.unlink()
                deleted_files += 1

        deleted_dirs = 0
        if recursive:
            for directory_path in sorted(
                [item for item in target.rglob("*") if item.is_dir()],
                key=lambda item: len(item.parts),
                reverse=True,
            ):
                try:
                    directory_path.rmdir()
                except OSError:
                    continue
                deleted_dirs += 1
        if remove_empty_directory:
            try:
                target.rmdir()
            except OSError:
                pass
            else:
                deleted_dirs += 1
        return {
            "directory": normalize_relative(registry, target),
            "deleted_files": deleted_files,
            "deleted_directories": deleted_dirs,
            "existed": True,
        }

    registered.append("cleanup_temporary_files")

    return registered


def resolve(registry: Any, user_path: str) -> Path:
    if not user_path:
        raise ValueError("Path cannot be empty.")
    return Path(registry.resolve_path(user_path))


def require_existing(path: Path, original: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {original}")
    return path


def require_file(path: Path, original: str) -> Path:
    require_existing(path, original)
    if not path.is_file():
        raise IsADirectoryError(f"Path is not a file: {original}")
    return path


def require_directory(path: Path, original: str) -> Path:
    require_existing(path, original)
    if not path.is_dir():
        raise NotADirectoryError(f"Path is not a directory: {original}")
    return path


def ensure_can_write_destination(path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {path}")


def ensure_not_workspace_root(registry: Any, path: Path) -> None:
    workspace = Path(registry.workspace).resolve()
    if path.resolve() == workspace:
        raise ValueError("Refusing to modify the workspace root directory.")


def remove_existing(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def normalize_relative(registry: Any, path: Path) -> str:
    if hasattr(registry, "display_path"):
        return registry.display_path(path)
    workspace = Path(registry.workspace).resolve()
    try:
        relative = path.resolve().relative_to(workspace)
    except ValueError:
        return str(path)
    return "." if str(relative) == "." else relative.as_posix()


def path_result(key: str, registry: Any, path: Path) -> dict[str, Any]:
    return {key: normalize_relative(registry, path)}


def format_timestamp(value: float) -> str:
    return datetime.fromtimestamp(value, timezone.utc).isoformat().replace("+00:00", "Z")


def normalize_positive_int(value: int, name: str) -> int:
    normalized = int(value)
    if normalized <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return normalized


def decode_base64(value: str) -> bytes:
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError("base64 must contain valid base64 data.") from exc


def safe_zip_member_target(destination: Path, member_name: str) -> Path:
    normalized = member_name.replace("\\", "/")
    pure = PurePosixPath(normalized)
    if pure.is_absolute() or ".." in pure.parts or any(":" in part for part in pure.parts):
        raise ValueError(f"Unsafe zip member path: {member_name}")
    target = (destination / Path(*pure.parts)).resolve()
    workspace_destination = destination.resolve()
    try:
        target.relative_to(workspace_destination)
    except ValueError as exc:
        raise ValueError(f"Unsafe zip member path: {member_name}") from exc
    return target
