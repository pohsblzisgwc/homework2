from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from .agent import AgentConfig, AgentEvent, MiniOpenClawAgent
from .config import RuntimeSettings
from .llm import OpenAICompatibleClient
from .subagent_tools import register_sub_agent_tool
from .tools import (
    DEFAULT_BLOCKED_TERMINAL_COMMANDS,
    ToolPermissions,
    ToolRegistry,
    build_default_registry,
)


def load_skill_instructions(workspace: Path, skill_files: list[str]) -> str:
    sections: list[str] = []
    for raw_spec in skill_files:
        spec = str(raw_spec).strip()
        if not spec:
            continue
        path = Path(spec).expanduser()
        if not path.is_absolute():
            path = workspace / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Skill file does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Skill path is not a file: {path}")
        content = path.read_text(encoding="utf-8").strip()
        if content:
            sections.append(f"Skill file: {path.name}\n{content}")
    if not sections:
        return ""
    return "\n\nAdditional configured skills:\n\n" + "\n\n".join(sections)


def ensure_api_key(settings: RuntimeSettings) -> None:
    if not settings.api_key:
        raise SystemExit(
            "Missing API key. Set AIPAIBOX_API_KEY / OPENAI_API_KEY, "
            "add api_key to the JSON config, or pass --api-key."
        )


def build_tool_permissions(settings: RuntimeSettings) -> ToolPermissions:
    blocked_commands = settings.terminal_blocked_commands
    if blocked_commands is None:
        blocked_commands = list(DEFAULT_BLOCKED_TERMINAL_COMMANDS)

    return ToolPermissions(
        full_access=settings.full_access,
        allow_file_read=settings.allow_file_read,
        allow_file_write=settings.allow_file_write,
        allow_http_request=settings.allow_http_request,
        allow_browser_automation=settings.allow_browser_automation,
        allow_qq_send=settings.allow_qq_send,
        allow_terminal=settings.allow_terminal,
        file_access_roots=tuple(settings.file_access_roots),
        terminal_allowed_commands=tuple(settings.terminal_allowed_commands),
        terminal_blocked_commands=tuple(blocked_commands),
        terminal_allow_multiline=settings.terminal_allow_multiline,
        terminal_timeout_seconds=settings.terminal_timeout,
        terminal_max_command_chars=settings.terminal_max_command_chars,
        terminal_max_output_chars=settings.terminal_max_output_chars,
    )


def history_path_from_settings(settings: RuntimeSettings) -> Optional[Path]:
    if settings.no_history:
        return None
    path = Path(settings.history_file)
    if path.is_absolute():
        return path.resolve()
    base_dir = (
        settings.config_path.parent.resolve()
        if settings.config_path is not None
        else settings.path_base_dir.resolve()
    )
    return (base_dir / path).resolve()


def build_llm_client(
    settings: RuntimeSettings,
    *,
    stream_model_output: bool = False,
) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        api_key=settings.api_key,
        model=settings.model,
        base_url=settings.base_url,
        timeout=settings.timeout,
        temperature=settings.temperature,
        debug_http=settings.debug_http,
        max_output_tokens=settings.max_output_tokens,
        stream=stream_model_output,
        use_system_proxy=settings.use_system_proxy,
    )


def build_tool_registry(
    settings: RuntimeSettings,
    *,
    event_handler: Optional[Callable[[AgentEvent], None]] = None,
) -> ToolRegistry:
    workspace = Path(settings.workdir).resolve()
    permissions = build_tool_permissions(settings)

    def registry_factory(depth: int) -> ToolRegistry:
        registry = build_default_registry(
            workspace,
            permissions=permissions,
            plugin_specs=tuple(settings.tool_plugins),
            default_browser_headless=settings.browser_headless,
            llm_factory=lambda: build_llm_client(settings, stream_model_output=False),
        )
        if settings.enable_sub_agent and depth < 2:
            register_sub_agent_tool(
                registry,
                llm_factory=lambda: build_llm_client(settings, stream_model_output=False),
                registry_factory=registry_factory,
                current_depth=depth,
            )
        return registry

    return registry_factory(0)


def build_agent_from_settings(
    settings: RuntimeSettings,
    *,
    history_path: Optional[Path] = None,
    event_handler: Optional[Callable[[AgentEvent], None]] = None,
    stream_model_output: bool = False,
) -> MiniOpenClawAgent:
    ensure_api_key(settings)
    workspace = Path(settings.workdir).resolve()
    llm = build_llm_client(settings, stream_model_output=stream_model_output)
    registry = build_tool_registry(settings, event_handler=event_handler)
    system_prompt = AgentConfig().system_prompt + load_skill_instructions(
        workspace,
        settings.skill_files,
    )
    config = AgentConfig(
        max_turns=settings.max_turns,
        history_path=history_path,
        system_prompt=system_prompt,
        auto_compress_context=settings.auto_compress_context,
        compress_context_after_turns=settings.compress_context_after_turns,
        compress_context_keep_last_turns=settings.compress_context_keep_last_turns,
    )
    return MiniOpenClawAgent(
        llm_client=llm,
        tool_registry=registry,
        config=config,
        event_handler=event_handler,
    )
