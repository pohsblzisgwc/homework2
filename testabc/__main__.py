from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import AgentEvent, MiniOpenClawAgent
from .config import DEFAULT_CONFIG_FILENAME, RuntimeSettings, load_runtime_settings
from .gui import run_gui
from .napcat_bridge import (
    DEFAULT_BRIDGE_CONFIG_FILENAME,
    run_napcat_bridge,
)
from .runtime import (
    build_agent_from_settings,
    ensure_api_key,
    history_path_from_settings,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="testabc",
        description="Run a mini OpenClaw-style agent with local tools.",
    )
    parser.add_argument("--prompt", help="Single user prompt to execute.")
    parser.add_argument(
        "--config",
        default=None,
        help=f"Path to a JSON config file. Defaults to the nearest {DEFAULT_CONFIG_FILENAME}.",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="Workspace directory that tools are allowed to access.",
    )
    parser.add_argument(
        "--history-file",
        default=None,
        help="JSON file used to persist the conversation history.",
    )
    parser.add_argument(
        "--auto-compress-context",
        dest="auto_compress_context",
        action="store_true",
        default=None,
        help="Automatically compress older conversation context when history grows beyond the configured turn threshold.",
    )
    parser.add_argument(
        "--no-auto-compress-context",
        dest="auto_compress_context",
        action="store_false",
        help="Disable automatic context compression.",
    )
    parser.add_argument(
        "--compress-context-after-turns",
        type=int,
        default=None,
        help="Compress context after this many completed user turns are stored in history.",
    )
    parser.add_argument(
        "--compress-context-keep-last-turns",
        type=int,
        default=None,
        help="When compressing context, keep this many most recent turns uncompressed.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name for the OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Base URL for the OpenAI-compatible API.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for the OpenAI-compatible API.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Maximum number of reasoning rounds per user input.",
    )
    parser.add_argument(
        "--no-history",
        dest="no_history",
        action="store_true",
        default=None,
        help="Disable saving and loading the conversation history.",
    )
    parser.add_argument(
        "--history",
        dest="no_history",
        action="store_false",
        help="Enable saving and loading the conversation history.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        help="HTTP timeout in seconds for model API requests.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature for the model request.",
    )
    parser.add_argument(
        "--debug-http",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Print the full outgoing request body and response errors to stderr.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        default=None,
        help="Maximum number of output tokens requested from the model.",
    )
    parser.add_argument(
        "--use-system-proxy",
        dest="use_system_proxy",
        action="store_true",
        default=None,
        help="Allow model API requests to inherit Windows/environment proxy settings.",
    )
    parser.add_argument(
        "--no-system-proxy",
        dest="use_system_proxy",
        action="store_false",
        help="Bypass Windows/environment proxy settings for model API requests.",
    )
    parser.add_argument(
        "--gui-theme",
        choices=("dark", "light"),
        default=None,
        help="Default theme for the Qt GUI.",
    )
    parser.add_argument(
        "--browser-headless",
        dest="browser_headless",
        action="store_true",
        default=None,
        help="Use headless browser mode by default; browser automation still runs in the background.",
    )
    parser.add_argument(
        "--browser-headed",
        dest="browser_headless",
        action="store_false",
        help="Use headed browser mode by default; the window remains normal-size and clickable.",
    )
    parser.add_argument(
        "--skill-file",
        action="append",
        default=None,
        help=(
            "Markdown/text skill instruction file to append to the agent system prompt. "
            "May be passed multiple times."
        ),
    )
    parser.add_argument(
        "--tool-plugin",
        action="append",
        default=None,
        help=(
            "Extra tool plugin module or .py file to load at startup. "
            "May be passed multiple times."
        ),
    )
    parser.add_argument(
        "--enable-sub-agent",
        dest="enable_sub_agent",
        action="store_true",
        default=None,
        help="Expose delegated worker-agent tools, including parallel task delegation.",
    )
    parser.add_argument(
        "--no-sub-agent",
        dest="enable_sub_agent",
        action="store_false",
        help="Disable delegated worker-agent tools.",
    )
    parser.add_argument(
        "--full-access",
        dest="full_access",
        action="store_true",
        default=None,
        help="Disable tool sandboxing and expose all local tool permissions.",
    )
    parser.add_argument(
        "--sandboxed",
        dest="full_access",
        action="store_false",
        help="Keep tool sandboxing enabled.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the graphical interface instead of the terminal prompt.",
    )
    parser.add_argument(
        "--allow-terminal",
        dest="allow_terminal",
        action="store_true",
        default=None,
        help="Expose the terminal command tool to the agent.",
    )
    parser.add_argument(
        "--no-terminal",
        dest="allow_terminal",
        action="store_false",
        help="Disable the terminal command tool.",
    )
    parser.add_argument(
        "--allow-file-read",
        dest="allow_file_read",
        action="store_true",
        default=None,
        help="Allow file read/list/search tools.",
    )
    parser.add_argument(
        "--no-file-read",
        dest="allow_file_read",
        action="store_false",
        help="Disable file read/list/search tools.",
    )
    parser.add_argument(
        "--allow-file-write",
        dest="allow_file_write",
        action="store_true",
        default=None,
        help="Allow file write tools.",
    )
    parser.add_argument(
        "--no-file-write",
        dest="allow_file_write",
        action="store_false",
        help="Disable file write tools.",
    )
    parser.add_argument(
        "--file-access-root",
        action="append",
        default=None,
        help=(
            "Allow file tools to access this extra absolute path or special alias "
            "(desktop, documents, downloads, home, temp). May be passed multiple times."
        ),
    )
    parser.add_argument(
        "--allow-http-request",
        dest="allow_http_request",
        action="store_true",
        default=None,
        help="Allow HTTP/HTTPS request tools.",
    )
    parser.add_argument(
        "--no-http-request",
        dest="allow_http_request",
        action="store_false",
        help="Disable HTTP/HTTPS request tools.",
    )
    parser.add_argument(
        "--allow-browser-automation",
        dest="allow_browser_automation",
        action="store_true",
        default=None,
        help="Allow Selenium browser automation tools.",
    )
    parser.add_argument(
        "--no-browser-automation",
        dest="allow_browser_automation",
        action="store_false",
        help="Disable Selenium browser automation tools.",
    )
    parser.add_argument(
        "--allow-qq-send",
        dest="allow_qq_send",
        action="store_true",
        default=None,
        help="Allow QQ send tools in the interactive CLI.",
    )
    parser.add_argument(
        "--no-qq-send",
        dest="allow_qq_send",
        action="store_false",
        help="Disable QQ send tools in the interactive CLI.",
    )
    parser.add_argument(
        "--terminal-allowed-command",
        action="append",
        default=None,
        help=(
            "Restrict terminal execution to this command name. "
            "May be passed multiple times. Empty means allow all except blocked commands."
        ),
    )
    parser.add_argument(
        "--terminal-blocked-command",
        action="append",
        default=None,
        help=(
            "Block this terminal command name. May be passed multiple times. "
            "Defaults to a conservative destructive-command denylist."
        ),
    )
    parser.add_argument(
        "--terminal-allow-multiline",
        dest="terminal_allow_multiline",
        action="store_true",
        default=None,
        help="Allow multi-line terminal commands.",
    )
    parser.add_argument(
        "--terminal-no-multiline",
        dest="terminal_allow_multiline",
        action="store_false",
        help="Require terminal commands to be single-line.",
    )
    parser.add_argument(
        "--terminal-timeout",
        type=int,
        default=None,
        help="Maximum permitted terminal command duration in seconds.",
    )
    parser.add_argument(
        "--terminal-max-command-chars",
        type=int,
        default=None,
        help="Maximum permitted terminal command length.",
    )
    parser.add_argument(
        "--terminal-max-output-chars",
        type=int,
        default=None,
        help="Maximum stdout/stderr characters returned by terminal commands.",
    )
    parser.add_argument(
        "--napcat-serve",
        action="store_true",
        help="Run the NapCatQQ OneBot bridge server instead of the interactive CLI.",
    )
    parser.add_argument(
        "--napcat-bridge-config",
        default=None,
        help=(
            "Path to a NapCat bridge JSON config file. "
            f"Defaults to the nearest {DEFAULT_BRIDGE_CONFIG_FILENAME} when present."
        ),
    )
    return parser


def print_event(event: AgentEvent) -> None:
    if event.kind == "final":
        return
    if event.kind == "delta":
        sys.stdout.write(event.content)
        sys.stdout.flush()
    return


def load_settings_or_exit(args: argparse.Namespace) -> RuntimeSettings:
    try:
        return load_runtime_settings(args)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


def build_agent(args: argparse.Namespace) -> MiniOpenClawAgent:
    settings = load_settings_or_exit(args)
    history_path = history_path_from_settings(settings)
    return build_agent_from_settings(
        settings,
        history_path=history_path,
        event_handler=print_event,
    )


def run_interactive_loop(
    agent: MiniOpenClawAgent,
) -> None:
    print("Mini OpenClaw interactive mode. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_input = input("You> ").strip()
        except EOFError:
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        result = agent.run(user_input)
        print(f"Agent> {result.final_answer}")
        _print_usage_summary(agent)


def _print_usage_summary(agent: MiniOpenClawAgent) -> None:
    llm = agent.llm_client
    if hasattr(llm, "get_cumulative_usage"):
        usage = llm.get_cumulative_usage()
        total = usage.get("total_tokens", 0)
        if total > 0:
            print(
                f"  [tokens: prompt={usage['prompt_tokens']}, "
                f"completion={usage['completion_tokens']}, "
                f"total={total}]"
            )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.napcat_serve:
        settings = load_settings_or_exit(args)
        ensure_api_key(settings)
        run_napcat_bridge(
            settings=settings,
            config_arg=args.napcat_bridge_config,
            cwd=Path.cwd(),
        )
        return

    settings = load_settings_or_exit(args)
    if args.gui:
        run_gui(settings)
        return

    agent = build_agent_from_settings(
        settings,
        history_path=history_path_from_settings(settings),
        event_handler=print_event,
        stream_model_output=True,
    )
    if args.prompt:
        result = agent.run(args.prompt)
        print(result.final_answer)
        _print_usage_summary(agent)
        return

    run_interactive_loop(agent)


if __name__ == "__main__":
    main()
