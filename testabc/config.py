from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional


DEFAULT_CONFIG_FILENAME = ".mini_openclaw_config.json"


@dataclass
class RuntimeSettings:
    config_path: Optional[Path]
    path_base_dir: Path
    prompt: Optional[str]
    workdir: str
    history_file: str
    auto_compress_context: bool
    compress_context_after_turns: int
    compress_context_keep_last_turns: int
    model: str
    base_url: str
    api_key: Optional[str]
    max_turns: int
    no_history: bool
    timeout: int
    temperature: float
    debug_http: bool
    max_output_tokens: Optional[int]
    use_system_proxy: bool
    gui_theme: str
    browser_headless: bool
    skill_files: list[str]
    tool_plugins: list[str]
    enable_sub_agent: bool
    full_access: bool
    allow_file_read: bool
    allow_file_write: bool
    allow_http_request: bool
    allow_browser_automation: bool
    allow_qq_send: bool
    allow_terminal: bool
    file_access_roots: list[str]
    terminal_allowed_commands: list[str]
    terminal_blocked_commands: Optional[list[str]]
    terminal_allow_multiline: bool
    terminal_timeout: int
    terminal_max_command_chars: int
    terminal_max_output_chars: int


def env_first(
    env: Mapping[str, str],
    *names: str,
    default: Optional[str] = None,
) -> Optional[str]:
    for name in names:
        value = env.get(name)
        if value:
            return value
    return default


def env_bool(env: Mapping[str, str], *names: str) -> Optional[bool]:
    value = env_first(env, *names)
    if value is None:
        return None

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None


def env_int(env: Mapping[str, str], *names: str) -> Optional[int]:
    value = env_first(env, *names)
    if value is None:
        return None
    return int(value)


def env_float(env: Mapping[str, str], *names: str) -> Optional[float]:
    value = env_first(env, *names)
    if value is None:
        return None
    return float(value)


def env_string_list(env: Mapping[str, str], *names: str) -> Optional[list[str]]:
    value = env_first(env, *names)
    if value is None:
        return None
    return parse_string_list(value, key=names[0] if names else "env")


def normalize_gui_theme(value: Any) -> str:
    normalized = str(value or "dark").strip().lower()
    if normalized not in {"dark", "light"}:
        raise ValueError("gui_theme must be 'dark' or 'light'.")
    return normalized


def find_config_path(
    start_dir: Path,
    filename: str = DEFAULT_CONFIG_FILENAME,
) -> Optional[Path]:
    current = start_dir.resolve()
    while True:
        candidate = current / filename
        if candidate.exists():
            return candidate
        if current.parent == current:
            return None
        current = current.parent


def resolve_config_path(config_arg: Optional[str], cwd: Path) -> Optional[Path]:
    if config_arg:
        path = Path(config_arg).expanduser()
        if not path.is_absolute():
            path = (cwd / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Config file does not exist: {path}")
        return path

    return find_config_path(cwd)


def load_config_values(path: Optional[Path]) -> dict[str, Any]:
    if path is None:
        return {}

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a JSON object.")
    return data


def pick_value(
    cli_value: Any,
    env_value: Any,
    config_values: dict[str, Any],
    config_key: str,
    default: Any,
) -> Any:
    if cli_value is not None:
        return cli_value
    if env_value is not None:
        return env_value
    if config_key in config_values and config_values[config_key] is not None:
        return config_values[config_key]
    return default


def parse_string_list(value: Any, *, key: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        raise ValueError(f"Config field '{key}' must be a string or JSON array.")

    result: list[str] = []
    for item in items:
        normalized = str(item).strip()
        if normalized:
            result.append(normalized)
    return result


def pick_string_list(
    cli_value: Any,
    env_value: Any,
    config_values: dict[str, Any],
    config_key: str,
    default: Optional[list[str]] = None,
) -> Optional[list[str]]:
    picked = pick_value(cli_value, env_value, config_values, config_key, default)
    if picked is None:
        return None
    return parse_string_list(picked, key=config_key)


def load_runtime_settings(
    args: Any,
    *,
    env: Optional[Mapping[str, str]] = None,
    cwd: Optional[Path] = None,
) -> RuntimeSettings:
    runtime_env = dict(os.environ if env is None else env)
    current_dir = Path.cwd().resolve() if cwd is None else cwd.resolve()
    config_path = resolve_config_path(getattr(args, "config", None), current_dir)
    config_values = load_config_values(config_path)

    return RuntimeSettings(
        config_path=config_path,
        path_base_dir=(config_path.parent.resolve() if config_path is not None else current_dir),
        prompt=getattr(args, "prompt", None),
        workdir=pick_value(
            getattr(args, "workdir", None),
            env_first(runtime_env, "AIPAIBOX_WORKDIR"),
            config_values,
            "workdir",
            ".",
        ),
        history_file=pick_value(
            getattr(args, "history_file", None),
            env_first(runtime_env, "AIPAIBOX_HISTORY_FILE"),
            config_values,
            "history_file",
            ".mini_openclaw_history.json",
        ),
        auto_compress_context=bool(
            pick_value(
                getattr(args, "auto_compress_context", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_AUTO_COMPRESS_CONTEXT",
                    "AIPAIBOX_AUTO_COMPRESS_CONTEXT",
                ),
                config_values,
                "auto_compress_context",
                True,
            )
        ),
        compress_context_after_turns=int(
            pick_value(
                getattr(args, "compress_context_after_turns", None),
                env_int(
                    runtime_env,
                    "MINI_OPENCLAW_COMPRESS_CONTEXT_AFTER_TURNS",
                    "AIPAIBOX_COMPRESS_CONTEXT_AFTER_TURNS",
                ),
                config_values,
                "compress_context_after_turns",
                24,
            )
        ),
        compress_context_keep_last_turns=int(
            pick_value(
                getattr(args, "compress_context_keep_last_turns", None),
                env_int(
                    runtime_env,
                    "MINI_OPENCLAW_COMPRESS_CONTEXT_KEEP_LAST_TURNS",
                    "AIPAIBOX_COMPRESS_CONTEXT_KEEP_LAST_TURNS",
                ),
                config_values,
                "compress_context_keep_last_turns",
                8,
            )
        ),
        model=pick_value(
            getattr(args, "model", None),
            env_first(runtime_env, "AIPAIBOX_MODEL", "OPENAI_MODEL"),
            config_values,
            "model",
            "claude-opus-4-6",
        ),
        base_url=pick_value(
            getattr(args, "base_url", None),
            env_first(runtime_env, "AIPAIBOX_BASE_URL", "OPENAI_BASE_URL"),
            config_values,
            "base_url",
            "https://api.aipaibox.com/v1",
        ),
        api_key=pick_value(
            getattr(args, "api_key", None),
            env_first(runtime_env, "AIPAIBOX_API_KEY", "OPENAI_API_KEY"),
            config_values,
            "api_key",
            None,
        ),
        max_turns=int(
            pick_value(
                getattr(args, "max_turns", None),
                env_int(runtime_env, "AIPAIBOX_MAX_TURNS"),
                config_values,
                "max_turns",
                8,
            )
        ),
        no_history=bool(
            pick_value(
                getattr(args, "no_history", None),
                env_bool(runtime_env, "AIPAIBOX_NO_HISTORY"),
                config_values,
                "no_history",
                False,
            )
        ),
        timeout=int(
            pick_value(
                getattr(args, "timeout", None),
                env_int(runtime_env, "AIPAIBOX_TIMEOUT", "OPENAI_TIMEOUT"),
                config_values,
                "timeout",
                60,
            )
        ),
        temperature=float(
            pick_value(
                getattr(args, "temperature", None),
                env_float(runtime_env, "AIPAIBOX_TEMPERATURE", "OPENAI_TEMPERATURE"),
                config_values,
                "temperature",
                0.2,
            )
        ),
        debug_http=bool(
            pick_value(
                getattr(args, "debug_http", None),
                env_bool(runtime_env, "AIPAIBOX_DEBUG_HTTP", "OPENAI_DEBUG_HTTP"),
                config_values,
                "debug_http",
                False,
            )
        ),
        max_output_tokens=pick_value(
            getattr(args, "max_output_tokens", None),
            env_int(
                runtime_env,
                "AIPAIBOX_MAX_OUTPUT_TOKENS",
                "OPENAI_MAX_OUTPUT_TOKENS",
                "AIPAIBOX_MAX_TOKENS",
                "OPENAI_MAX_TOKENS",
            ),
            config_values,
            "max_output_tokens",
            None,
        ),
        use_system_proxy=bool(
            pick_value(
                getattr(args, "use_system_proxy", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_USE_SYSTEM_PROXY",
                    "AIPAIBOX_USE_SYSTEM_PROXY",
                    "OPENAI_USE_SYSTEM_PROXY",
                ),
                config_values,
                "use_system_proxy",
                False,
            )
        ),
        gui_theme=normalize_gui_theme(
            pick_value(
                getattr(args, "gui_theme", None),
                env_first(
                    runtime_env,
                    "MINI_OPENCLAW_GUI_THEME",
                    "AIPAIBOX_GUI_THEME",
                ),
                config_values,
                "gui_theme",
                "dark",
            )
        ),
        browser_headless=bool(
            pick_value(
                getattr(args, "browser_headless", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_BROWSER_HEADLESS",
                    "AIPAIBOX_BROWSER_HEADLESS",
                ),
                config_values,
                "browser_headless",
                True,
            )
        ),
        skill_files=pick_string_list(
            getattr(args, "skill_file", None),
            env_string_list(
                runtime_env,
                "MINI_OPENCLAW_SKILL_FILES",
                "AIPAIBOX_SKILL_FILES",
            ),
            config_values,
            "skill_files",
            [],
        )
        or [],
        tool_plugins=pick_string_list(
            getattr(args, "tool_plugin", None),
            env_string_list(
                runtime_env,
                "MINI_OPENCLAW_TOOL_PLUGINS",
                "AIPAIBOX_TOOL_PLUGINS",
            ),
            config_values,
            "tool_plugins",
            [],
        )
        or [],
        enable_sub_agent=bool(
            pick_value(
                getattr(args, "enable_sub_agent", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_ENABLE_SUB_AGENT",
                    "AIPAIBOX_ENABLE_SUB_AGENT",
                ),
                config_values,
                "enable_sub_agent",
                False,
            )
        ),
        full_access=bool(
            pick_value(
                getattr(args, "full_access", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_FULL_ACCESS",
                    "AIPAIBOX_FULL_ACCESS",
                ),
                config_values,
                "full_access",
                False,
            )
        ),
        allow_file_read=bool(
            pick_value(
                getattr(args, "allow_file_read", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_ALLOW_FILE_READ",
                    "AIPAIBOX_ALLOW_FILE_READ",
                ),
                config_values,
                "allow_file_read",
                True,
            )
        ),
        allow_file_write=bool(
            pick_value(
                getattr(args, "allow_file_write", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_ALLOW_FILE_WRITE",
                    "AIPAIBOX_ALLOW_FILE_WRITE",
                ),
                config_values,
                "allow_file_write",
                True,
            )
        ),
        allow_http_request=bool(
            pick_value(
                getattr(args, "allow_http_request", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_ALLOW_HTTP_REQUEST",
                    "AIPAIBOX_ALLOW_HTTP_REQUEST",
                ),
                config_values,
                "allow_http_request",
                True,
            )
        ),
        allow_browser_automation=bool(
            pick_value(
                getattr(args, "allow_browser_automation", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_ALLOW_BROWSER_AUTOMATION",
                    "AIPAIBOX_ALLOW_BROWSER_AUTOMATION",
                ),
                config_values,
                "allow_browser_automation",
                True,
            )
        ),
        allow_qq_send=bool(
            pick_value(
                getattr(args, "allow_qq_send", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_ALLOW_QQ_SEND",
                    "AIPAIBOX_ALLOW_QQ_SEND",
                ),
                config_values,
                "allow_qq_send",
                True,
            )
        ),
        allow_terminal=bool(
            pick_value(
                getattr(args, "allow_terminal", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_ALLOW_TERMINAL",
                    "AIPAIBOX_ALLOW_TERMINAL",
                    "AIPAIBOX_ENABLE_TERMINAL",
                ),
                config_values,
                "allow_terminal",
                True,
            )
        ),
        file_access_roots=pick_string_list(
            getattr(args, "file_access_root", None),
            env_string_list(
                runtime_env,
                "MINI_OPENCLAW_FILE_ACCESS_ROOTS",
                "AIPAIBOX_FILE_ACCESS_ROOTS",
            ),
            config_values,
            "file_access_roots",
            [],
        )
        or [],
        terminal_allowed_commands=pick_string_list(
            getattr(args, "terminal_allowed_command", None),
            env_string_list(
                runtime_env,
                "MINI_OPENCLAW_TERMINAL_ALLOWED_COMMANDS",
                "AIPAIBOX_TERMINAL_ALLOWED_COMMANDS",
            ),
            config_values,
            "terminal_allowed_commands",
            [],
        )
        or [],
        terminal_blocked_commands=pick_string_list(
            getattr(args, "terminal_blocked_command", None),
            env_string_list(
                runtime_env,
                "MINI_OPENCLAW_TERMINAL_BLOCKED_COMMANDS",
                "AIPAIBOX_TERMINAL_BLOCKED_COMMANDS",
            ),
            config_values,
            "terminal_blocked_commands",
            None,
        ),
        terminal_allow_multiline=bool(
            pick_value(
                getattr(args, "terminal_allow_multiline", None),
                env_bool(
                    runtime_env,
                    "MINI_OPENCLAW_TERMINAL_ALLOW_MULTILINE",
                    "AIPAIBOX_TERMINAL_ALLOW_MULTILINE",
                ),
                config_values,
                "terminal_allow_multiline",
                True,
            )
        ),
        terminal_timeout=int(
            pick_value(
                getattr(args, "terminal_timeout", None),
                env_int(
                    runtime_env,
                    "MINI_OPENCLAW_TERMINAL_TIMEOUT",
                    "AIPAIBOX_TERMINAL_TIMEOUT",
                ),
                config_values,
                "terminal_timeout",
                30,
            )
        ),
        terminal_max_command_chars=int(
            pick_value(
                getattr(args, "terminal_max_command_chars", None),
                env_int(
                    runtime_env,
                    "MINI_OPENCLAW_TERMINAL_MAX_COMMAND_CHARS",
                    "AIPAIBOX_TERMINAL_MAX_COMMAND_CHARS",
                ),
                config_values,
                "terminal_max_command_chars",
                20000,
            )
        ),
        terminal_max_output_chars=int(
            pick_value(
                getattr(args, "terminal_max_output_chars", None),
                env_int(
                    runtime_env,
                    "MINI_OPENCLAW_TERMINAL_MAX_OUTPUT_CHARS",
                    "AIPAIBOX_TERMINAL_MAX_OUTPUT_CHARS",
                ),
                config_values,
                "terminal_max_output_chars",
                12000,
            )
        ),
    )


def runtime_settings_to_config(settings: RuntimeSettings) -> dict[str, Any]:
    return {
        "workdir": settings.workdir,
        "history_file": settings.history_file,
        "auto_compress_context": settings.auto_compress_context,
        "compress_context_after_turns": settings.compress_context_after_turns,
        "compress_context_keep_last_turns": settings.compress_context_keep_last_turns,
        "model": settings.model,
        "base_url": settings.base_url,
        "api_key": settings.api_key,
        "max_turns": settings.max_turns,
        "timeout": settings.timeout,
        "temperature": settings.temperature,
        "debug_http": settings.debug_http,
        "max_output_tokens": settings.max_output_tokens,
        "use_system_proxy": settings.use_system_proxy,
        "gui_theme": settings.gui_theme,
        "browser_headless": settings.browser_headless,
        "skill_files": settings.skill_files,
        "tool_plugins": settings.tool_plugins,
        "enable_sub_agent": settings.enable_sub_agent,
        "full_access": settings.full_access,
        "no_history": settings.no_history,
        "allow_http_request": settings.allow_http_request,
        "allow_browser_automation": settings.allow_browser_automation,
        "allow_file_read": settings.allow_file_read,
        "allow_file_write": settings.allow_file_write,
        "allow_qq_send": settings.allow_qq_send,
        "allow_terminal": settings.allow_terminal,
        "file_access_roots": settings.file_access_roots,
        "terminal_allowed_commands": settings.terminal_allowed_commands,
        "terminal_blocked_commands": settings.terminal_blocked_commands,
        "terminal_allow_multiline": settings.terminal_allow_multiline,
        "terminal_timeout": settings.terminal_timeout,
        "terminal_max_command_chars": settings.terminal_max_command_chars,
        "terminal_max_output_chars": settings.terminal_max_output_chars,
    }


def save_runtime_settings(settings: RuntimeSettings, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(runtime_settings_to_config(settings), ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
