from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import unquote, urlparse

from .browser_tools import register_browser_tools
from .file_tools import register_file_operation_tools
from .git_tools import register_git_tools
from .http_tools import register_http_tool
from .image_tools import register_image_recognition_tool
from .memory_tools import register_memory_tools
from .patch_tools import register_patch_tools
from .plugin_loader import load_tool_plugins
from .search_tools import register_search_tools
from .test_tools import register_test_tools
from .terminal_tools import (
    DEFAULT_BLOCKED_TERMINAL_COMMANDS,
    DEFAULT_TERMINAL_MAX_COMMAND_CHARS,
    DEFAULT_TERMINAL_MAX_OUTPUT_CHARS,
    DEFAULT_TERMINAL_TIMEOUT_SECONDS,
    register_terminal_tools,
)
from .qqbot import (
    QQBotError,
    get_file,
    get_group_file_url,
    get_image,
    get_private_file_url,
    load_qq_bot_config,
    ocr_image,
    send_group_message,
    send_group_image,
    send_private_message,
    send_private_image,
    upload_group_file,
    upload_private_file,
)


ToolHandler = Callable[..., Any]

PERMISSION_FILE_READ = "file.read"
PERMISSION_FILE_WRITE = "file.write"
PERMISSION_HTTP_REQUEST = "http.request"
PERMISSION_BROWSER_AUTOMATION = "browser.automation"
PERMISSION_QQ_SEND = "qq.send"
PERMISSION_TERMINAL = "terminal.run"

SPECIAL_DIRECTORY_NAMES = {"workspace", "home", "desktop", "documents", "downloads", "temp"}


class ToolExecutionError(RuntimeError):
    """Raised when a tool call fails or violates a safety rule."""


@dataclass
class ToolPermissions:
    full_access: bool = False
    allow_file_read: bool = True
    allow_file_write: bool = True
    allow_http_request: bool = True
    allow_browser_automation: bool = False
    allow_qq_send: bool = True
    allow_terminal: bool = False
    file_access_roots: tuple[str, ...] = ()
    terminal_allowed_commands: tuple[str, ...] = ()
    terminal_blocked_commands: tuple[str, ...] = DEFAULT_BLOCKED_TERMINAL_COMMANDS
    terminal_allow_multiline: bool = True
    terminal_timeout_seconds: int = DEFAULT_TERMINAL_TIMEOUT_SECONDS
    terminal_max_command_chars: int = DEFAULT_TERMINAL_MAX_COMMAND_CHARS
    terminal_max_output_chars: int = DEFAULT_TERMINAL_MAX_OUTPUT_CHARS

    def is_allowed(self, permission: str | None) -> bool:
        if self.full_access:
            return True
        if permission is None:
            return True
        if permission == PERMISSION_FILE_READ:
            return self.allow_file_read
        if permission == PERMISSION_FILE_WRITE:
            return self.allow_file_write
        if permission == PERMISSION_HTTP_REQUEST:
            return self.allow_http_request
        if permission == PERMISSION_BROWSER_AUTOMATION:
            return self.allow_browser_automation
        if permission == PERMISSION_QQ_SEND:
            return self.allow_qq_send
        if permission == PERMISSION_TERMINAL:
            return self.allow_terminal
        return False


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    permission: str | None = None
    parallel_safe: bool = False

    def as_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(
        self,
        workspace: Path,
        *,
        permissions: ToolPermissions | None = None,
    ) -> None:
        self.workspace = workspace.resolve()
        self.permissions = permissions or ToolPermissions()
        self.allowed_roots = self._build_allowed_roots()
        self._tools: dict[str, ToolDefinition] = {}
        self._event_handler: Callable[[str, str], None] | None = None
        self._event_lock = threading.Lock()

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        permission: str | None = None,
        parallel_safe: bool = False,
    ) -> Callable[[ToolHandler], ToolHandler]:
        def decorator(func: ToolHandler) -> ToolHandler:
            self._tools[name] = ToolDefinition(
                name=name,
                description=description,
                parameters=parameters,
                handler=func,
                permission=permission,
                parallel_safe=parallel_safe,
            )
            return func

        return decorator

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            definition.as_openai_tool()
            for definition in self._tools.values()
            if self.permissions.is_allowed(definition.permission)
        ]

    def run(self, name: str, arguments: dict[str, Any]) -> str:
        definition = self._tools.get(name)
        if definition is None:
            raise ToolExecutionError(f"Unknown tool: {name}")
        if not self.permissions.is_allowed(definition.permission):
            raise ToolExecutionError(
                f"Permission denied: tool '{name}' requires {definition.permission}."
            )

        try:
            result = definition.handler(**arguments)
        except ToolExecutionError:
            raise
        except TypeError as exc:
            raise ToolExecutionError(
                f"Invalid arguments for tool '{name}': {exc}"
            ) from exc
        except OSError as exc:
            raise ToolExecutionError(
                f"Tool '{name}' failed while accessing the filesystem: {exc}"
            ) from exc
        except Exception as exc:
            raise ToolExecutionError(f"Tool '{name}' failed: {exc}") from exc

        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, indent=2)

    def is_parallel_safe(self, name: str) -> bool:
        definition = self._tools.get(name)
        return bool(definition is not None and definition.parallel_safe)

    def mark_parallel_safe(self, *names: str) -> None:
        for name in names:
            definition = self._tools.get(name)
            if definition is not None:
                definition.parallel_safe = True

    def set_event_handler(self, handler: Callable[[str, str], None] | None) -> None:
        self._event_handler = handler

    def emit_event(self, kind: str, content: str) -> None:
        handler = self._event_handler
        if handler is None:
            return
        with self._event_lock:
            handler(str(kind), str(content))

    def resolve_path(self, user_path: str) -> Path:
        if not isinstance(user_path, str) or not user_path.strip():
            raise ToolExecutionError("Path cannot be empty.")

        target = self._expand_user_path(user_path)
        if not target.is_absolute():
            target = self.workspace / target
        target = target.resolve()

        if self.permissions.full_access:
            return target
        if self.path_is_allowed(target):
            return target

        allowed = ", ".join(str(root) for root in self.allowed_roots)
        raise ToolExecutionError(
            f"Path '{user_path}' is outside the allowed file roots. "
            f"Allowed roots: {allowed}. Add a path or special alias to file_access_roots."
        )

    def path_is_allowed(self, path: Path) -> bool:
        resolved = path.resolve()
        if self.permissions.full_access:
            return True
        for root in self.allowed_roots:
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def display_path(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(self.workspace)
        except ValueError:
            return str(resolved)
        return "." if str(relative) == "." else relative.as_posix()

    def _build_allowed_roots(self) -> tuple[Path, ...]:
        roots = [self.workspace]
        for root in self.permissions.file_access_roots:
            resolved = resolve_special_directory(root, workspace=self.workspace)
            if resolved is None:
                candidate = Path(os.path.expandvars(str(root))).expanduser()
                if not candidate.is_absolute():
                    candidate = self.workspace / candidate
                resolved = candidate.resolve()
            if resolved not in roots:
                roots.append(resolved)
        return tuple(roots)

    def _expand_user_path(self, user_path: str) -> Path:
        raw = os.path.expandvars(user_path.strip())
        special = split_special_path(raw)
        if special is not None:
            root_name, suffix = special
            root = resolve_special_directory(root_name, workspace=self.workspace)
            if root is not None:
                return root / suffix
        return Path(raw).expanduser()


def build_default_registry(
    workspace: Path,
    *,
    include_qq_tools: bool = True,
    permissions: ToolPermissions | None = None,
    plugin_specs: tuple[str, ...] = (),
    default_browser: str = "chrome",
    default_browser_headless: bool = True,
    default_browser_window_width: int = 1365,
    default_browser_window_height: int = 900,
    default_browser_timeout_seconds: float = 30,
    llm_factory: Callable[[], Any] | None = None,
) -> ToolRegistry:
    registry = ToolRegistry(workspace, permissions=permissions)

    @registry.register(
        name="get_special_directory",
        description=(
            "Return system special directories such as desktop, documents, downloads, "
            "home, temp, and workspace. Use these paths with file tools when the "
            "directory is included in file_access_roots."
        ),
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "desktop, documents, downloads, home, temp, workspace, or all.",
                    "default": "all",
                }
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def get_special_directory(name: str = "all") -> dict[str, Any]:
        normalized = str(name or "all").strip().lower()
        if normalized == "all":
            directories = {
                item: str(resolve_special_directory(item, workspace=registry.workspace))
                for item in sorted(SPECIAL_DIRECTORY_NAMES)
            }
            return {
                "directories": directories,
                "allowed_file_roots": [str(root) for root in registry.allowed_roots],
            }
        if normalized not in SPECIAL_DIRECTORY_NAMES:
            raise ToolExecutionError(
                "Unknown special directory. Use one of: "
                + ", ".join(sorted(SPECIAL_DIRECTORY_NAMES))
                + ", all."
            )
        directory = resolve_special_directory(normalized, workspace=registry.workspace)
        return {
            "name": normalized,
            "path": str(directory),
            "allowed": directory is not None and registry.path_is_allowed(directory),
        }

    @registry.register(
        name="list_files",
        description="List files and directories inside the allowed file roots.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative directory path inside the workspace.",
                    "default": ".",
                }
            },
            "required": [],
            "additionalProperties": False,
        },
    )
    def list_files(path: str = ".", **kwargs: Any) -> str:
        path = (
            kwargs.get("directory")
            or kwargs.get("dir")
            or kwargs.get("folder")
            or kwargs.get("target_path")
            or path
        )
        target = registry.resolve_path(path)
        if not target.exists():
            raise ToolExecutionError(f"Directory does not exist: {path}")
        if not target.is_dir():
            raise ToolExecutionError(f"Path is not a directory: {path}")

        entries = []
        for entry in sorted(target.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())):
            label = entry.name + ("/" if entry.is_dir() else "")
            entries.append(label)

        data = {
            "path": registry.display_path(target),
            "entries": entries,
            "count": len(entries),
        }
        return json.dumps(data, ensure_ascii=False, indent=2)

    @registry.register(
        name="read_text_file",
        description="Read a UTF-8 text file from the allowed file roots.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative workspace path, absolute allowed path, or special path like desktop:/notes.txt.",
                }
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    def read_text_file(path: str = "", **kwargs: Any) -> str:
        path = kwargs.get("file_path") or kwargs.get("filename") or kwargs.get("target_path") or path
        target = registry.resolve_path(path)
        if not target.exists():
            raise ToolExecutionError(f"File does not exist: {path}")
        if not target.is_file():
            raise ToolExecutionError(f"Path is not a file: {path}")

        content = target.read_text(encoding="utf-8")
        if len(content) > 12000:
            content = content[:12000] + "\n...[truncated]"
        return content

    @registry.register(
        name="write_text_file",
        description="Write a UTF-8 text file inside the allowed file roots.",
        permission=PERMISSION_FILE_WRITE,
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative workspace path, absolute allowed path, or special path like desktop:/notes.txt.",
                },
                "content": {
                    "type": "string",
                    "description": "Text content to write into the file.",
                },
                "append": {
                    "type": "boolean",
                    "description": "Whether to append instead of overwriting.",
                    "default": False,
                },
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    )
    def write_text_file(
        path: str = "",
        content: str = "",
        append: bool = False,
        **kwargs: Any,
    ) -> str:
        path = kwargs.get("file_path") or kwargs.get("filename") or kwargs.get("target_path") or path
        if "text" in kwargs and not content:
            content = kwargs["text"]
        if "append_mode" in kwargs:
            append = bool(kwargs["append_mode"])
        target = registry.resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        mode = "a" if append else "w"
        with target.open(mode, encoding="utf-8") as file_handle:
            file_handle.write(content)

        action = "appended to" if append else "wrote"
        return f"Successfully {action} {path}"

    @registry.register(
        name="search_text",
        description="Search for plain text across UTF-8 files in the allowed workspace.",
        permission=PERMISSION_FILE_READ,
        parameters={
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Case-insensitive text to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Relative starting directory or file path.",
                    "default": ".",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    )
    def search_text(pattern: str = "", path: str = ".", **kwargs: Any) -> str:
        pattern = kwargs.get("query") or kwargs.get("text") or pattern
        path = (
            kwargs.get("directory")
            or kwargs.get("dir")
            or kwargs.get("folder")
            or kwargs.get("target_path")
            or path
        )
        target = registry.resolve_path(path)
        if not target.exists():
            raise ToolExecutionError(f"Search path does not exist: {path}")

        pattern_lower = pattern.lower()
        matches: list[dict[str, Any]] = []

        files = [target] if target.is_file() else [item for item in target.rglob("*") if item.is_file()]
        for file_path in files:
            try:
                text = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue

            for line_number, line in enumerate(text.splitlines(), start=1):
                if pattern_lower in line.lower():
                    matches.append(
                        {
                            "path": registry.display_path(file_path),
                            "line": line_number,
                            "text": line.strip(),
                        }
                    )
                    if len(matches) >= 50:
                        break
            if len(matches) >= 50:
                break

        return json.dumps(
            {
                "pattern": pattern,
                "total_matches": len(matches),
                "matches": matches,
            },
            ensure_ascii=False,
            indent=2,
        )

    register_http_tool(registry, permission=PERMISSION_HTTP_REQUEST)
    register_browser_tools(
        registry,
        permission=PERMISSION_BROWSER_AUTOMATION,
        default_browser=default_browser,
        default_headless=default_browser_headless,
        default_window_width=default_browser_window_width,
        default_window_height=default_browser_window_height,
        default_timeout_seconds=default_browser_timeout_seconds,
    )
    register_file_operation_tools(registry)
    register_image_recognition_tool(registry, llm_factory=llm_factory)
    register_memory_tools(registry)
    register_patch_tools(registry)
    register_search_tools(registry)
    register_git_tools(registry)
    register_test_tools(registry)
    register_terminal_tools(registry, permission=PERMISSION_TERMINAL)

    if include_qq_tools:
        @registry.register(
            name="send_qq_private_message",
            description="Send a QQ private message through NapCat's OneBot HTTP API.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "string",
                        "description": "QQ user id to receive the private message.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to send.",
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                    "auto_escape": {
                        "type": "boolean",
                        "description": "Whether to send the content as plain text without parsing CQ codes.",
                        "default": False,
                    },
                },
                "required": ["user_id", "content"],
                "additionalProperties": False,
            },
        )
        def send_qq_private_message(
            user_id: str,
            content: str,
            config_path: str = ".qq_bot_config.json",
            auto_escape: bool = False,
            **kwargs: Any,
        ) -> str:
            del kwargs
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = send_private_message(
                    config,
                    user_id=user_id,
                    content=content,
                    auto_escape=auto_escape,
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="send_qq_group_message",
            description="Send a QQ group message through NapCat's OneBot HTTP API.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "group_id": {
                        "type": "string",
                        "description": "QQ group id to receive the message.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Text content to send.",
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                    "auto_escape": {
                        "type": "boolean",
                        "description": "Whether to send the content as plain text without parsing CQ codes.",
                        "default": False,
                    },
                },
                "required": ["group_id", "content"],
                "additionalProperties": False,
            },
        )
        def send_qq_group_message(
            group_id: str,
            content: str,
            config_path: str = ".qq_bot_config.json",
            auto_escape: bool = False,
            **kwargs: Any,
        ) -> str:
            del kwargs
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = send_group_message(
                    config,
                    group_id=group_id,
                    content=content,
                    auto_escape=auto_escape,
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="send_qq_private_image",
            description="Send an image to a QQ private chat through NapCat's OneBot HTTP API.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "string",
                        "description": "QQ user id to receive the private image.",
                    },
                    "image": {
                        "type": "string",
                        "description": "Local image path, http(s) URL, file:// URL, data URL, or base64:// payload.",
                    },
                    "caption": {
                        "type": "string",
                        "description": "Optional text caption sent before the image.",
                        "default": "",
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                    "auto_escape": {
                        "type": "boolean",
                        "description": "Whether to send the text caption as plain text without parsing CQ codes.",
                        "default": False,
                    },
                },
                "required": ["user_id", "image"],
                "additionalProperties": False,
            },
        )
        def send_qq_private_image(
            user_id: str,
            image: str,
            caption: str = "",
            config_path: str = ".qq_bot_config.json",
            auto_escape: bool = False,
        ) -> str:
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = send_private_image(
                    config,
                    user_id=user_id,
                    image=resolve_qq_send_resource(registry, image),
                    caption=caption,
                    auto_escape=auto_escape,
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="send_qq_group_image",
            description="Send an image to a QQ group through NapCat's OneBot HTTP API.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "group_id": {
                        "type": "string",
                        "description": "QQ group id to receive the image.",
                    },
                    "image": {
                        "type": "string",
                        "description": "Local image path, http(s) URL, file:// URL, data URL, or base64:// payload.",
                    },
                    "caption": {
                        "type": "string",
                        "description": "Optional text caption sent before the image.",
                        "default": "",
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                    "auto_escape": {
                        "type": "boolean",
                        "description": "Whether to send the text caption as plain text without parsing CQ codes.",
                        "default": False,
                    },
                },
                "required": ["group_id", "image"],
                "additionalProperties": False,
            },
        )
        def send_qq_group_image(
            group_id: str,
            image: str,
            caption: str = "",
            config_path: str = ".qq_bot_config.json",
            auto_escape: bool = False,
        ) -> str:
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = send_group_image(
                    config,
                    group_id=group_id,
                    image=resolve_qq_send_resource(registry, image),
                    caption=caption,
                    auto_escape=auto_escape,
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="send_qq_private_file",
            description="Upload a file to a QQ private chat through NapCat's OneBot HTTP API.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "string",
                        "description": "QQ user id to receive the private file.",
                    },
                    "file": {
                        "type": "string",
                        "description": "Local file path, file:// URL, or resource string accepted by NapCat.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Displayed file name. Defaults to the source basename.",
                        "default": "",
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                },
                "required": ["user_id", "file"],
                "additionalProperties": False,
            },
        )
        def send_qq_private_file(
            user_id: str,
            file: str,
            name: str = "",
            config_path: str = ".qq_bot_config.json",
        ) -> str:
            config_file = registry.resolve_path(config_path)
            source = resolve_qq_send_resource(registry, file)
            try:
                config = load_qq_bot_config(config_file)
                result = upload_private_file(
                    config,
                    user_id=user_id,
                    file=source,
                    name=name or infer_resource_name(source),
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="send_qq_group_file",
            description="Upload a file to a QQ group through NapCat's OneBot HTTP API.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "group_id": {
                        "type": "string",
                        "description": "QQ group id to receive the file.",
                    },
                    "file": {
                        "type": "string",
                        "description": "Local file path, file:// URL, or resource string accepted by NapCat.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Displayed file name. Defaults to the source basename.",
                        "default": "",
                    },
                    "folder": {
                        "type": "string",
                        "description": "Optional group file folder id/path accepted by NapCat.",
                        "default": "",
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                },
                "required": ["group_id", "file"],
                "additionalProperties": False,
            },
        )
        def send_qq_group_file(
            group_id: str,
            file: str,
            name: str = "",
            folder: str = "",
            config_path: str = ".qq_bot_config.json",
        ) -> str:
            config_file = registry.resolve_path(config_path)
            source = resolve_qq_send_resource(registry, file)
            try:
                config = load_qq_bot_config(config_file)
                result = upload_group_file(
                    config,
                    group_id=group_id,
                    file=source,
                    name=name or infer_resource_name(source),
                    folder=folder,
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="get_qq_image",
            description="Fetch NapCat metadata for a received QQ image file id or resource.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "Image file id/resource from a received OneBot image segment.",
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                },
                "required": ["file"],
                "additionalProperties": False,
            },
        )
        def get_qq_image(
            file: str,
            config_path: str = ".qq_bot_config.json",
        ) -> str:
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = get_image(config, file=file)
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="get_qq_file",
            description="Fetch NapCat metadata or a temporary URL for a received QQ file.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "file": {
                        "type": "string",
                        "description": "File resource from a received OneBot file segment.",
                        "default": "",
                    },
                    "file_id": {
                        "type": "string",
                        "description": "File id from a received file event/segment.",
                        "default": "",
                    },
                    "file_type": {
                        "type": "string",
                        "description": "Optional NapCat file type parameter.",
                        "default": "",
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        )
        def get_qq_file(
            file: str = "",
            file_id: str = "",
            file_type: str = "",
            config_path: str = ".qq_bot_config.json",
        ) -> str:
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = get_file(
                    config,
                    file=file or None,
                    file_id=file_id or None,
                    file_type=file_type or None,
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="ocr_qq_image",
            description="Run NapCat OCR on a QQ image resource.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "image": {
                        "type": "string",
                        "description": "Image URL, file id/resource, local path, data URL, or base64:// payload.",
                    },
                    "enhanced": {
                        "type": "boolean",
                        "description": "Use NapCat's enhanced OCR endpoint when true.",
                        "default": True,
                    },
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                },
                "required": ["image"],
                "additionalProperties": False,
            },
        )
        def ocr_qq_image(
            image: str,
            enhanced: bool = True,
            config_path: str = ".qq_bot_config.json",
        ) -> str:
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = ocr_image(
                    config,
                    image=resolve_qq_optional_local_resource(registry, image),
                    enhanced=enhanced,
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="get_qq_group_file_url",
            description="Fetch a temporary URL for a received QQ group file.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "group_id": {"type": "string"},
                    "file_id": {"type": "string"},
                    "busid": {"type": "string"},
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                },
                "required": ["group_id", "file_id", "busid"],
                "additionalProperties": False,
            },
        )
        def get_qq_group_file_url(
            group_id: str,
            file_id: str,
            busid: str,
            config_path: str = ".qq_bot_config.json",
        ) -> str:
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = get_group_file_url(
                    config,
                    group_id=group_id,
                    file_id=file_id,
                    busid=busid,
                )
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

        @registry.register(
            name="get_qq_private_file_url",
            description="Fetch a temporary URL for a received QQ private file.",
            permission=PERMISSION_QQ_SEND,
            parameters={
                "type": "object",
                "properties": {
                    "file_id": {"type": "string"},
                    "config_path": {
                        "type": "string",
                        "description": "Relative path to the NapCat config JSON file inside the workspace.",
                        "default": ".qq_bot_config.json",
                    },
                },
                "required": ["file_id"],
                "additionalProperties": False,
            },
        )
        def get_qq_private_file_url(
            file_id: str,
            config_path: str = ".qq_bot_config.json",
        ) -> str:
            config_file = registry.resolve_path(config_path)
            try:
                config = load_qq_bot_config(config_file)
                result = get_private_file_url(config, file_id=file_id)
            except QQBotError as exc:
                raise ToolExecutionError(str(exc)) from exc
            return json.dumps(result, ensure_ascii=False, indent=2)

    if plugin_specs:
        load_tool_plugins(registry, plugin_specs)

    registry.mark_parallel_safe(
        "get_special_directory",
        "list_files",
        "read_text_file",
        "search_text",
        "get_file_info",
        "read_binary_file",
        "search_regex",
        "find_files",
        "find_definition",
        "http_request",
        "parse_html",
        "extract_json",
        "extract_regex",
        "transform_text",
        "git_status",
        "git_diff",
        "git_log",
        "git_show",
        "get_memory",
        "search_memory",
        "list_memories",
    )

    return registry


def split_special_path(raw_path: str) -> tuple[str, Path] | None:
    normalized = raw_path.replace("\\", "/")
    if normalized.startswith("{") and "}" in normalized:
        name, suffix = normalized[1:].split("}", 1)
        name = name.strip().lower()
        if name in SPECIAL_DIRECTORY_NAMES:
            return name, Path(suffix.lstrip("/"))

    if "://" in normalized:
        scheme, suffix = normalized.split("://", 1)
        scheme = scheme.strip().lower()
        if scheme in SPECIAL_DIRECTORY_NAMES:
            return scheme, Path(suffix.lstrip("/"))

    if ":" in normalized:
        prefix, suffix = normalized.split(":", 1)
        prefix = prefix.strip().lower()
        if prefix in SPECIAL_DIRECTORY_NAMES:
            return prefix, Path(suffix.lstrip("/"))

    return None


def resolve_qq_send_resource(registry: ToolRegistry, value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ToolExecutionError("QQ media/file resource cannot be empty.")
    if is_inline_or_remote_resource(raw):
        return raw
    target = Path(registry.resolve_path(raw))
    if not target.exists():
        raise ToolExecutionError(f"Local QQ media/file does not exist: {raw}")
    if not target.is_file():
        raise ToolExecutionError(f"Local QQ media/file path is not a file: {raw}")
    return str(target)


def resolve_qq_optional_local_resource(registry: ToolRegistry, value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raise ToolExecutionError("QQ media/file resource cannot be empty.")
    if is_inline_or_remote_resource(raw):
        return raw
    candidate = Path(raw)
    if candidate.is_absolute() or any(separator in raw for separator in ("/", "\\")):
        target = Path(registry.resolve_path(raw))
        if not target.exists():
            raise ToolExecutionError(f"Local QQ media/file does not exist: {raw}")
        if not target.is_file():
            raise ToolExecutionError(f"Local QQ media/file path is not a file: {raw}")
        return str(target)
    workspace_candidate = Path(registry.workspace) / raw
    if workspace_candidate.exists():
        target = Path(registry.resolve_path(raw))
        if not target.is_file():
            raise ToolExecutionError(f"Local QQ media/file path is not a file: {raw}")
        return str(target)
    return raw


def is_inline_or_remote_resource(value: str) -> bool:
    normalized = value.strip().lower()
    return normalized.startswith(
        (
            "http://",
            "https://",
            "file://",
            "data:",
            "base64://",
        )
    )


def infer_resource_name(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return "file"
    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https", "file"}:
        name = Path(unquote(parsed.path)).name
        if name:
            return name
    name = Path(raw).name
    return name or "file"


def resolve_special_directory(name: str, *, workspace: Path) -> Path | None:
    normalized = str(name).strip().lower()
    if normalized == "workspace":
        return workspace.resolve()
    if normalized == "home":
        return Path.home().resolve()
    if normalized == "temp":
        return Path(tempfile.gettempdir()).resolve()
    if normalized == "desktop":
        return (Path.home() / "Desktop").resolve()
    if normalized == "documents":
        return (Path.home() / "Documents").resolve()
    if normalized == "downloads":
        return (Path.home() / "Downloads").resolve()
    return None
