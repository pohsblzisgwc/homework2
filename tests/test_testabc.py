from __future__ import annotations

import base64
import json
import io
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import Future
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib import parse

from testabc.__main__ import build_parser, print_event
from testabc.agent import (
    AgentConfig,
    COMPRESSED_HISTORY_SYSTEM_MESSAGE_PREFIX,
    CONTEXT_COMPRESSION_SUMMARY_PROMPT,
    DEFAULT_SYSTEM_PROMPT,
    MiniOpenClawAgent,
    TRUNCATED_RESPONSE_SYSTEM_MESSAGE,
)
from testabc.agent import request_requires_file_changes
from testabc.agent import response_was_truncated
from testabc.browser_tools import BrowserSessionManager, CHROMIUM_STARTUP_SCRIPT
from testabc.browser_tools import configure_chromium_options, configure_firefox_options
from testabc.browser_tools import create_chrome_driver
from testabc.config import load_runtime_settings
from testabc.gui_contexts import GuiContextStore, context_root_from_history_path, suggest_context_title
from testabc.gui_helpers import (
    build_conversation_turns,
    history_message_kind,
    prune_history_from_turn,
    summarize_tool_action,
)
from testabc.history import load_history, save_history
from testabc.llm import AssistantTurn, LLMError, OpenAICompatibleClient, ToolCall
from testabc.llm import format_http_error
from testabc.llm import format_timeout_error
from testabc.llm import normalize_base_url
from testabc.llm import prepare_messages_for_request
from testabc.llm import render_request_debug
from testabc.llm import supports_reasoning_content_input
from testabc.napcat_bridge import (
    ConversationTarget,
    INTERNAL_REPLY_FALLBACK_MESSAGE,
    MiniClawNapCatBridge,
    NapCatBridgeConfig,
    OWNER_HANDOFF_TOKEN,
    build_agent_input,
    build_qq_hosting_system_prompt,
    extract_qq_attachments,
    extract_message_text,
    extract_targeted_prompt,
    history_path_for_target,
    load_napcat_bridge_settings,
    looks_like_internal_status,
    normalize_reply_text,
    should_force_owner_handoff,
    strip_internal_reply_markup,
    split_reply_text,
)
from testabc.qqbot import (
    QQBotConfig,
    build_image_segment,
    load_qq_bot_config,
    ocr_image,
    send_group_image,
    send_group_message,
    send_private_image,
    send_private_message,
    upload_group_file,
    upload_private_file,
)
from testabc.runtime import (
    build_agent_from_settings,
    build_tool_registry,
    history_path_from_settings,
    load_skill_instructions,
)
from testabc.tools import ToolExecutionError, ToolPermissions, ToolRegistry, build_default_registry


class FakeLLM:
    def __init__(self, scripted_responses: list[AssistantTurn]) -> None:
        self._scripted_responses = scripted_responses
        self.calls = 0

    def complete(self, messages, tools, on_delta=None):
        del messages, tools, on_delta
        response = self._scripted_responses[self.calls]
        self.calls += 1
        return response


class LocalHttpToolHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = parse.urlsplit(self.path)
        if parsed.path == "/gb18030":
            body = "\u4e2d\u6587\u5185\u5bb9".encode("gb18030")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        payload = {
            "path": parsed.path,
            "query": dict(parse.parse_qsl(parsed.query)),
            "cookie": self.headers.get("Cookie"),
            "user_agent": self.headers.get("User-Agent"),
            "accept_language": self.headers.get("Accept-Language"),
        }
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8")
        payload = {
            "content_type": self.headers.get("Content-Type"),
            "body": body,
        }
        response = json.dumps(payload).encode("utf-8")
        self.send_response(201)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, format, *args) -> None:  # noqa: A002
        del format, args


class FakeBrowserElement:
    def __init__(
        self,
        *,
        tag_name: str = "div",
        text: str = "",
        attrs: dict[str, str] | None = None,
    ) -> None:
        self.tag_name = tag_name
        self.text = text
        self.attrs = attrs or {}
        self.clicked = False
        self.typed_text = ""
        self.submitted = False
        self.cleared = False

    def get_attribute(self, name: str) -> str | None:
        if name == "outerHTML":
            return f"<{self.tag_name}>{self.text}</{self.tag_name}>"
        return self.attrs.get(name)

    def is_displayed(self) -> bool:
        return True

    def is_enabled(self) -> bool:
        return True

    def click(self) -> None:
        self.clicked = True

    def clear(self) -> None:
        self.cleared = True
        self.typed_text = ""

    def send_keys(self, text: str) -> None:
        self.typed_text += text

    def submit(self) -> None:
        self.submitted = True


class FakeBrowserDriver:
    def __init__(self) -> None:
        self.current_url = "about:blank"
        self.title = "Blank"
        self.page_source = "<html><body><a id='hot' href='/hot'>Hot Item</a><input id='q'></body></html>"
        self.body = FakeBrowserElement(tag_name="body", text="Hot Item Search Box")
        self.link = FakeBrowserElement(
            tag_name="a",
            text="Hot Item",
            attrs={"id": "hot", "href": "https://example.test/hot"},
        )
        self.input = FakeBrowserElement(tag_name="input", attrs={"id": "q", "type": "text"})
        self.closed = False
        self.window_size = None
        self.window_position = None
        self.minimized = False
        self.timeout = None
        self.cdp_calls: list[tuple[str, dict[str, object]]] = []
        self.executed_scripts: list[str] = []

    def set_page_load_timeout(self, timeout: float) -> None:
        self.timeout = timeout

    def set_window_size(self, width: int, height: int) -> None:
        self.window_size = (width, height)

    def set_window_position(self, x: int, y: int) -> None:
        self.window_position = (x, y)

    def minimize_window(self) -> None:
        self.minimized = True

    def get(self, url: str) -> None:
        self.current_url = url
        self.title = "Loaded"

    def find_elements(self, by: str, selector: str) -> list[FakeBrowserElement]:
        if by == "tag name" and selector == "body":
            return [self.body]
        if selector in {"a", "#hot", "//*[@id='hot']"}:
            return [self.link]
        if selector in {"#q", "input"}:
            return [self.input]
        return []

    def find_element(self, by: str, selector: str) -> FakeBrowserElement:
        elements = self.find_elements(by, selector)
        if not elements:
            raise ValueError("No element")
        return elements[0]

    def execute_script(self, script: str, *args) -> object:
        del args
        self.executed_scripts.append(script)
        if "document.readyState" in script:
            return "complete"
        if "document.body" in script:
            return "Hot Item Search Box"
        if "return 1 + 2" in script:
            return 3
        return None

    def execute_cdp_cmd(self, command: str, params: dict[str, object]) -> None:
        self.cdp_calls.append((command, params))

    def save_screenshot(self, path: str) -> bool:
        Path(path).write_bytes(b"fake-png")
        return True

    def get_screenshot_as_base64(self) -> str:
        return base64.b64encode(b"fake-png").decode("ascii")

    def quit(self) -> None:
        self.closed = True


class FakeOptionCollector:
    def __init__(self) -> None:
        self.arguments: list[str] = []
        self.preferences: dict[str, object] = {}

    def add_argument(self, value: str) -> None:
        self.arguments.append(value)

    def set_preference(self, key: str, value: object) -> None:
        self.preferences[key] = value


class MiniOpenClawTests(unittest.TestCase):
    def test_agent_can_finish_after_multiple_tool_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            notes = tmp_path / "notes.txt"
            notes.write_text("OpenClaw mini project", encoding="utf-8")
            history_path = tmp_path / "history.json"

            fake_llm = FakeLLM(
                [
                    AssistantTurn(
                        content="I should inspect the workspace first.",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="list_files",
                                arguments={"path": "."},
                            )
                        ],
                    ),
                    AssistantTurn(
                        content="Now I can read the file with the project note.",
                        tool_calls=[
                            ToolCall(
                                id="call-2",
                                name="read_text_file",
                                arguments={"path": "notes.txt"},
                            )
                        ],
                    ),
                    AssistantTurn(
                        content="The workspace contains notes.txt and it says OpenClaw mini project."
                    ),
                ]
            )

            agent = MiniOpenClawAgent(
                llm_client=fake_llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=history_path, max_turns=5),
            )

            result = agent.run("Summarize the workspace")

            self.assertIn("notes.txt", result.final_answer)
            self.assertIn("OpenClaw mini project", result.final_answer)
            self.assertEqual(fake_llm.calls, 3)

            history = load_history(history_path)
            self.assertEqual(history[0]["role"], "system")
            self.assertEqual(history[-1]["role"], "assistant")

    def test_agent_executes_parallel_safe_tool_calls_concurrently(self) -> None:
        barrier = threading.Barrier(2, timeout=1.0)
        registry = ToolRegistry(Path.cwd())

        @registry.register(
            name="parallel_one",
            description="Parallel test tool one.",
            parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            parallel_safe=True,
        )
        def parallel_one() -> str:
            barrier.wait()
            return "one"

        @registry.register(
            name="parallel_two",
            description="Parallel test tool two.",
            parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            parallel_safe=True,
        )
        def parallel_two() -> str:
            barrier.wait()
            return "two"

        fake_llm = FakeLLM(
            [
                AssistantTurn(
                    tool_calls=[
                        ToolCall(id="call-1", name="parallel_one", arguments={}),
                        ToolCall(id="call-2", name="parallel_two", arguments={}),
                    ]
                ),
                AssistantTurn(content="parallel done"),
            ]
        )
        agent = MiniOpenClawAgent(
            llm_client=fake_llm,
            tool_registry=registry,
            config=AgentConfig(history_path=None, max_turns=3),
        )

        result = agent.run("run parallel tools")

        self.assertEqual(result.final_answer, "parallel done")
        self.assertIn(
            "parallel_start",
            [event.kind for event in result.events],
        )
        tool_messages = [message for message in result.messages if message.get("role") == "tool"]
        self.assertEqual([message["content"] for message in tool_messages], ["one", "two"])

    def test_history_is_loaded_for_later_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / "history.json"
            first_llm = FakeLLM([AssistantTurn(content="First answer")])
            first_agent = MiniOpenClawAgent(
                llm_client=first_llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=history_path),
            )
            first_agent.run("First question")

            second_llm = FakeLLM([AssistantTurn(content="Second answer")])
            second_agent = MiniOpenClawAgent(
                llm_client=second_llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=history_path),
            )
            result = second_agent.run("Second question")

            loaded_history = load_history(history_path)
            user_messages = [item for item in loaded_history if item["role"] == "user"]

            self.assertEqual(result.final_answer, "Second answer")
            self.assertEqual(
                [item["content"] for item in user_messages],
                ["First question", "Second question"],
            )

    def test_agent_compresses_older_context_before_new_run(self) -> None:
        class CompressionAwareLLM:
            def __init__(self) -> None:
                self.calls = 0
                self.summary_messages_seen: list[dict[str, object]] = []
                self.summary_tools_seen: list[dict[str, object]] = []
                self.run_messages_seen: list[dict[str, object]] = []

            def complete(self, messages, tools, on_delta=None):
                del on_delta
                self.calls += 1
                if self.calls == 1:
                    self.summary_messages_seen = [dict(message) for message in messages]
                    self.summary_tools_seen = [dict(tool) for tool in tools]
                    return AssistantTurn(
                        content="- Prior work summarized\n- Keep the latest thread active"
                    )
                self.run_messages_seen = [dict(message) for message in messages]
                return AssistantTurn(content="Fresh answer after compression")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / "history.json"
            save_history(
                history_path,
                [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "turn one"},
                    {"role": "assistant", "content": "answer one"},
                    {"role": "user", "content": "turn two"},
                    {"role": "assistant", "content": "answer two"},
                    {"role": "user", "content": "turn three"},
                    {"role": "assistant", "content": "answer three"},
                ],
            )
            llm = CompressionAwareLLM()
            agent = MiniOpenClawAgent(
                llm_client=llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(
                    history_path=history_path,
                    max_turns=3,
                    auto_compress_context=True,
                    compress_context_after_turns=2,
                    compress_context_keep_last_turns=1,
                ),
            )

            result = agent.run("fresh prompt")
            saved_history = load_history(history_path)

            self.assertEqual(result.final_answer, "Fresh answer after compression")
            self.assertEqual(llm.calls, 2)
            self.assertEqual(llm.summary_tools_seen, [])
            self.assertEqual(
                llm.summary_messages_seen[0],
                {"role": "system", "content": CONTEXT_COMPRESSION_SUMMARY_PROMPT},
            )
            self.assertEqual(llm.summary_messages_seen[1]["role"], "user")
            self.assertIn("Older conversation turns to merge:", llm.summary_messages_seen[1]["content"])
            self.assertIn("Turn 1", llm.summary_messages_seen[1]["content"])
            self.assertIn("User: turn one", llm.summary_messages_seen[1]["content"])
            self.assertIn("Assistant: answer two", llm.summary_messages_seen[1]["content"])
            self.assertEqual(llm.run_messages_seen[0]["role"], "system")
            self.assertEqual(llm.run_messages_seen[0]["content"], DEFAULT_SYSTEM_PROMPT)
            self.assertEqual(llm.run_messages_seen[1]["role"], "system")
            self.assertTrue(
                str(llm.run_messages_seen[1]["content"]).startswith(
                    COMPRESSED_HISTORY_SYSTEM_MESSAGE_PREFIX
                )
            )
            self.assertEqual(llm.run_messages_seen[2]["content"], "turn three")
            self.assertEqual(llm.run_messages_seen[3]["content"], "answer three")
            self.assertEqual(llm.run_messages_seen[4]["content"], "fresh prompt")
            self.assertNotIn("turn one", json.dumps(llm.run_messages_seen, ensure_ascii=False))
            self.assertNotIn("turn two", json.dumps(llm.run_messages_seen, ensure_ascii=False))
            self.assertEqual(saved_history[-1]["content"], "Fresh answer after compression")
            self.assertTrue(
                str(saved_history[1]["content"]).startswith(
                    COMPRESSED_HISTORY_SYSTEM_MESSAGE_PREFIX
                )
            )

    def test_write_request_cannot_finish_before_file_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            target = tmp_path / "demo.txt"
            fake_llm = FakeLLM(
                [
                    AssistantTurn(content="I will now upgrade the file comprehensively."),
                    AssistantTurn(
                        content="I need to write the result into the file.",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="write_text_file",
                                arguments={"path": "demo.txt", "content": "done"},
                            )
                        ],
                    ),
                    AssistantTurn(content="Completed the file update."),
                ]
            )

            agent = MiniOpenClawAgent(
                llm_client=fake_llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=tmp_path / "history.json", max_turns=5),
            )

            result = agent.run("请修改这个项目中的代码文件并写入结果")

            self.assertEqual(result.final_answer, "Completed the file update.")
            self.assertEqual(target.read_text(encoding="utf-8"), "done")
            self.assertEqual(fake_llm.calls, 3)

    def test_truncated_response_continues_instead_of_finishing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            fake_llm = FakeLLM(
                [
                    AssistantTurn(
                        content="Now I have a good understanding of the full file structure.",
                        finish_reason="length",
                    ),
                    AssistantTurn(
                        content="I need to update the local file now.",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="write_text_file",
                                arguments={"path": "demo.txt", "content": "ok"},
                            )
                        ],
                    ),
                    AssistantTurn(content="Completed the enhanced update."),
                ]
            )

            agent = MiniOpenClawAgent(
                llm_client=fake_llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=tmp_path / "history.json", max_turns=5),
            )

            result = agent.run("Please enhance snake_game.py and write the upgraded version")

            self.assertEqual(result.final_answer, "Completed the enhanced update.")
            self.assertEqual(fake_llm.calls, 3)
            self.assertEqual((tmp_path / "demo.txt").read_text(encoding="utf-8"), "ok")
            self.assertEqual(result.events[0].kind, "thought")

    def test_tools_block_access_outside_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(tmp_path)

            with self.assertRaises(ToolExecutionError):
                registry.run("read_text_file", {"path": "../secret.txt"})

    def test_search_tool_returns_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            project_file = tmp_path / "app.py"
            project_file.write_text("print('mini openclaw')\n", encoding="utf-8")
            registry = build_default_registry(tmp_path)

            output = registry.run("search_text", {"pattern": "openclaw", "path": "."})

            data = json.loads(output)
            self.assertEqual(data["total_matches"], 1)
            self.assertEqual(data["matches"][0]["path"], "app.py")

    def test_list_files_accepts_aliases_and_ignores_extra_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / "demo.txt").write_text("x", encoding="utf-8")
            registry = build_default_registry(tmp_path)

            output = registry.run(
                "list_files",
                {"directory": ".", "recursive": True, "unused": "value"},
            )

            data = json.loads(output)
            self.assertEqual(data["path"], ".")
            self.assertIn("demo.txt", data["entries"])

    def test_priority_upgrade_tools_are_registered_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(Path(tmp_dir))

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertIn("http_request", tool_names)
            self.assertIn("parse_html", tool_names)
            self.assertIn("extract_json", tool_names)
            self.assertIn("copy_file", tool_names)
            self.assertIn("zip_path", tool_names)
            self.assertIn("cleanup_temporary_files", tool_names)
            self.assertIn("save_memory", tool_names)
            self.assertIn("search_memory", tool_names)

    def test_build_default_registry_loads_external_tool_plugin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            plugin_path = tmp_path / "plugins" / "demo_plugin.py"
            plugin_path.parent.mkdir(parents=True, exist_ok=True)
            plugin_path.write_text(
                """
def register_tools(registry):
    @registry.register(
        name="echo_plugin",
        description="Return a labelled echo string.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string"}
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    )
    def echo_plugin(text: str) -> str:
        return f"plugin:{text}"
""".strip(),
                encoding="utf-8",
            )

            registry = build_default_registry(
                tmp_path,
                plugin_specs=("plugins/demo_plugin.py",),
            )

            self.assertEqual(
                registry.run("echo_plugin", {"text": "hello"}),
                "plugin:hello",
            )

    def test_build_default_registry_loads_package_directory_tool_plugin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            plugin_path = tmp_path / "plugins" / "demo_package"
            plugin_path.mkdir(parents=True, exist_ok=True)
            (plugin_path / "__init__.py").write_text(
                """
def setup_plugin(registry):
    @registry.register(
        name="package_plugin",
        description="Return a package plugin marker.",
        parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    )
    def package_plugin() -> str:
        return "package-ok"
""".strip(),
                encoding="utf-8",
            )

            registry = build_default_registry(
                tmp_path,
                plugin_specs=("plugins/demo_package",),
            )

            self.assertEqual(registry.run("package_plugin", {}), "package-ok")

    def test_load_skill_instructions_reads_configured_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            skill_path = tmp_path / "skills" / "browser.md"
            skill_path.parent.mkdir(parents=True, exist_ok=True)
            skill_path.write_text("Always summarize browser evidence.", encoding="utf-8")

            instructions = load_skill_instructions(tmp_path, ["skills/browser.md"])

            self.assertIn("Additional configured skills", instructions)
            self.assertIn("Skill file: browser.md", instructions)
            self.assertIn("Always summarize browser evidence.", instructions)

    def test_build_agent_from_settings_appends_skill_files_to_system_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            skill_path = tmp_path / "skill.md"
            skill_path.write_text("Prefer the custom project workflow.", encoding="utf-8")
            config_path = tmp_path / ".mini_openclaw_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "workdir": str(tmp_path),
                        "api_key": "test-key",
                        "skill_files": ["skill.md"],
                    }
                ),
                encoding="utf-8",
            )
            args = build_parser().parse_args([])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            with patch("testabc.runtime.OpenAICompatibleClient", return_value=FakeLLM([])):
                agent = build_agent_from_settings(settings, history_path=None)

            self.assertIn("Prefer the custom project workflow.", agent.config.system_prompt)

    def test_build_agent_from_settings_passes_context_compression_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                [
                    "--workdir",
                    str(tmp_path),
                    "--api-key",
                    "test-key",
                    "--no-auto-compress-context",
                    "--compress-context-after-turns",
                    "15",
                    "--compress-context-keep-last-turns",
                    "5",
                ]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            with patch("testabc.runtime.OpenAICompatibleClient", return_value=FakeLLM([])):
                agent = build_agent_from_settings(settings, history_path=None)

            self.assertFalse(agent.config.auto_compress_context)
            self.assertEqual(agent.config.compress_context_after_turns, 15)
            self.assertEqual(agent.config.compress_context_keep_last_turns, 5)

    def test_build_tool_registry_exposes_sub_agent_tool_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                [
                    "--workdir",
                    str(tmp_path),
                    "--api-key",
                    "test-key",
                    "--enable-sub-agent",
                ]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            registry = build_tool_registry(settings)

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertIn("delegate_file_analysis", tool_names)
            self.assertIn("delegate_agent_task", tool_names)
            self.assertIn("delegate_parallel_tasks", tool_names)

            with patch(
                "testabc.runtime.OpenAICompatibleClient",
                side_effect=lambda *args, **kwargs: FakeLLM(
                    [AssistantTurn(content="Sub-agent inspected the target files.")]
                ),
            ):
                output = registry.run(
                    "delegate_file_analysis",
                    {
                        "task": "Inspect the local workspace",
                        "focus_paths": ["."],
                        "max_turns": 2,
                    },
                )

            data = json.loads(output)
            self.assertEqual(data["final_answer"], "Sub-agent inspected the target files.")
            self.assertEqual(data["turns_used"], 1)
            self.assertEqual(data["focus_paths"], ["."])

    def test_delegate_agent_task_inherits_parent_write_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                [
                    "--workdir",
                    str(tmp_path),
                    "--api-key",
                    "test-key",
                    "--enable-sub-agent",
                ]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            registry = build_tool_registry(settings)

            with patch(
                "testabc.runtime.OpenAICompatibleClient",
                side_effect=lambda *args, **kwargs: FakeLLM(
                    [
                        AssistantTurn(
                            tool_calls=[
                                ToolCall(
                                    id="call-1",
                                    name="write_text_file",
                                    arguments={
                                        "path": "worker.txt",
                                        "content": "from worker",
                                    },
                                )
                            ]
                        ),
                        AssistantTurn(content="Worker finished the file write."),
                    ]
                ),
            ):
                output = registry.run(
                    "delegate_agent_task",
                    {
                        "task": "Create worker.txt in the workspace",
                        "focus_paths": ["."],
                        "max_turns": 3,
                        "label": "writer",
                    },
                )

            data = json.loads(output)
            self.assertEqual(data["label"], "writer")
            self.assertEqual(data["final_answer"], "Worker finished the file write.")
            self.assertTrue(data["file_write_completed"])
            self.assertIn("write_text_file", data["completed_tools"])
            self.assertEqual((tmp_path / "worker.txt").read_text(encoding="utf-8"), "from worker")

    def test_delegate_parallel_tasks_returns_ordered_worker_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                [
                    "--workdir",
                    str(tmp_path),
                    "--api-key",
                    "test-key",
                    "--enable-sub-agent",
                ]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            registry = build_tool_registry(settings)

            with patch(
                "testabc.runtime.OpenAICompatibleClient",
                side_effect=lambda *args, **kwargs: FakeLLM(
                    [AssistantTurn(content="done")]
                ),
            ):
                output = registry.run(
                    "delegate_parallel_tasks",
                    {
                        "tasks": [
                            {"task": "Inspect A", "label": "alpha"},
                            {"task": "Inspect B", "label": "beta"},
                        ],
                        "max_parallel": 2,
                    },
                )

            data = json.loads(output)
            self.assertEqual(data["count"], 2)
            self.assertEqual([item["label"] for item in data["results"]], ["alpha", "beta"])

    def test_build_tool_registry_hides_sub_agent_tool_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                [
                    "--workdir",
                    str(tmp_path),
                    "--api-key",
                    "test-key",
                ]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            registry = build_tool_registry(settings)

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertNotIn("delegate_file_analysis", tool_names)
            self.assertNotIn("delegate_agent_task", tool_names)
            self.assertNotIn("delegate_parallel_tasks", tool_names)

    def test_http_request_tool_can_be_disabled_by_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(
                Path(tmp_dir),
                permissions=ToolPermissions(allow_http_request=False),
            )

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertNotIn("http_request", tool_names)
            with self.assertRaises(ToolExecutionError):
                registry.run("http_request", {"url": "https://example.com"})

    def test_browser_tools_are_hidden_and_denied_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(Path(tmp_dir))

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertNotIn("browser_open", tool_names)
            with self.assertRaises(ToolExecutionError):
                registry.run("browser_open", {"url": "https://example.com"})

    def test_browser_tools_control_headless_session_with_fake_driver(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            fake_driver = FakeBrowserDriver()
            registry = build_default_registry(
                tmp_path,
                permissions=ToolPermissions(
                    allow_browser_automation=True,
                    allow_file_write=True,
                ),
            )

            with patch.object(
                BrowserSessionManager,
                "_create_driver",
                return_value=fake_driver,
            ):
                open_output = registry.run(
                    "browser_open",
                    {"url": "https://example.com", "headless": True},
                )
                elements_output = registry.run(
                    "browser_find_elements",
                    {"selector": "a", "include_html": True},
                )
                click_output = registry.run("browser_click", {"selector": "#hot"})
                type_output = registry.run(
                    "browser_type",
                    {"selector": "#q", "text": "openclaw", "submit": True},
                )
                script_output = registry.run(
                    "browser_execute_script",
                    {"script": "return 1 + 2"},
                )
                screenshot_output = registry.run(
                    "browser_screenshot",
                    {"path": "shots/page.png"},
                )
                screenshot_exists = (tmp_path / "shots" / "page.png").exists()
                close_output = registry.run("browser_close", {})

        open_data = json.loads(open_output)
        elements_data = json.loads(elements_output)
        click_data = json.loads(click_output)
        type_data = json.loads(type_output)
        script_data = json.loads(script_output)
        screenshot_data = json.loads(screenshot_output)
        close_data = json.loads(close_output)

        self.assertEqual(open_data["url"], "https://example.com")
        self.assertEqual(open_data["title"], "Loaded")
        self.assertEqual(elements_data["count"], 1)
        self.assertTrue(elements_data["elements"][0]["html"].startswith("<a>"))
        self.assertTrue(click_data["clicked"])
        self.assertTrue(fake_driver.link.clicked)
        self.assertTrue(type_data["submitted"])
        self.assertEqual(fake_driver.input.typed_text, "openclaw")
        self.assertEqual(script_data["result"], 3)
        self.assertTrue(screenshot_exists)
        self.assertEqual(screenshot_data["path"], "shots/page.png")
        self.assertTrue(close_data["closed"])
        self.assertTrue(fake_driver.closed)

    def test_browser_tool_descriptions_tell_agent_to_extract_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(
                Path(tmp_dir),
                permissions=ToolPermissions(allow_browser_automation=True),
            )

            tools_by_name = {
                tool["function"]["name"]: tool["function"]
                for tool in registry.openai_tools()
            }

        browser_open = tools_by_name["browser_open"]
        self.assertTrue(browser_open["parameters"]["properties"]["headless"]["default"])
        self.assertIn("in the background", browser_open["description"])
        self.assertIn("normal, clickable", browser_open["description"])
        self.assertIn("captcha", browser_open["description"])
        self.assertIn("headless=false", browser_open["description"])
        self.assertIn("do not ask the user", browser_open["description"])
        self.assertIn("fetch page content", tools_by_name["browser_snapshot"]["description"])

    def test_default_system_prompt_tells_agent_to_scrape_browser_content(self) -> None:
        self.assertIn("Browser automation runs in the background by default", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("headed browser sessions keep a normal clickable window", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("blocked by a captcha", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("retry in headed mode", DEFAULT_SYSTEM_PROMPT)
        self.assertIn("Do not ask the user to look at the browser window", DEFAULT_SYSTEM_PROMPT)

    def test_browser_tools_can_use_configured_headed_mode_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                [
                    "--workdir",
                    str(tmp_path),
                    "--api-key",
                    "test-key",
                    "--browser-headed",
                ]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            registry = build_tool_registry(settings)
            fake_driver = FakeBrowserDriver()
            created = {}

            def fake_create_driver(*, browser, headless, window_width, window_height, user_agent):
                created["browser"] = browser
                created["headless"] = headless
                created["window_width"] = window_width
                created["window_height"] = window_height
                created["user_agent"] = user_agent
                return fake_driver

            with patch.object(BrowserSessionManager, "_create_driver", side_effect=fake_create_driver):
                output = registry.run("browser_open", {"url": "https://example.com"})

        data = json.loads(output)
        self.assertEqual(data["url"], "https://example.com")
        self.assertEqual(created["browser"], "chrome")
        self.assertFalse(created["headless"])
        self.assertEqual(created["window_width"], 1365)
        self.assertEqual(created["window_height"], 900)
        self.assertEqual(fake_driver.window_position, (80, 80))
        self.assertFalse(fake_driver.minimized)

    def test_configure_chromium_options_enables_incognito_mode(self) -> None:
        options = FakeOptionCollector()

        configure_chromium_options(
            options,
            headless=True,
            window_width=1365,
            window_height=900,
            user_agent="demo-agent",
        )

        self.assertIn("--incognito", options.arguments)
        self.assertIn("--headless=new", options.arguments)
        self.assertIn("--window-position=80,80", options.arguments)
        self.assertIn("--user-agent=demo-agent", options.arguments)

    def test_create_chrome_driver_uses_selenium_options(self) -> None:
        class FakeChromeOptions(FakeOptionCollector):
            pass

        with patch("selenium.webdriver.ChromeOptions", FakeChromeOptions):
            with patch("selenium.webdriver.Chrome", side_effect=lambda **kwargs: (kwargs["options"], FakeBrowserDriver())[1]) as chrome:
                driver = create_chrome_driver(
                    headless=True,
                    window_width=1200,
                    window_height=800,
                    user_agent="demo-agent",
                )

        created_options = chrome.call_args.kwargs["options"]
        self.assertIsInstance(driver, FakeBrowserDriver)
        self.assertIn("--incognito", created_options.arguments)
        self.assertIn("--headless=new", created_options.arguments)
        self.assertIn("--no-sandbox", created_options.arguments)
        self.assertIn("--window-size=1200,800", created_options.arguments)
        self.assertIn("--user-agent=demo-agent", created_options.arguments)

    def test_create_chrome_driver_without_headless_omits_headless_argument(self) -> None:
        class FakeChromeOptions(FakeOptionCollector):
            pass

        with patch("selenium.webdriver.ChromeOptions", FakeChromeOptions):
            with patch("selenium.webdriver.Chrome", return_value=FakeBrowserDriver()) as chrome:
                driver = create_chrome_driver(
                    headless=False,
                    window_width=1200,
                    window_height=800,
                    user_agent="demo-agent",
                )

        created_options = chrome.call_args.kwargs["options"]
        self.assertIsInstance(driver, FakeBrowserDriver)
        self.assertNotIn("--headless=new", created_options.arguments)
        self.assertIn("--window-size=1200,800", created_options.arguments)
        self.assertIn("--user-agent=demo-agent", created_options.arguments)

    def test_configure_firefox_options_enables_private_mode(self) -> None:
        options = FakeOptionCollector()

        configure_firefox_options(
            options,
            headless=False,
            user_agent="demo-agent",
        )

        self.assertIn("-private", options.arguments)
        self.assertTrue(options.preferences["browser.privatebrowsing.autostart"])
        self.assertEqual(
            options.preferences["general.useragent.override"],
            "demo-agent",
        )

    def test_browser_session_manager_injects_startup_array_for_chromium(self) -> None:
        manager = BrowserSessionManager(registry=None)
        fake_driver = FakeBrowserDriver()

        with patch.object(BrowserSessionManager, "_create_driver", return_value=fake_driver):
            driver = manager.ensure_driver(browser="chrome", headless=True)

        self.assertIs(driver, fake_driver)
        self.assertEqual(
            fake_driver.cdp_calls,
            [
                (
                    "Page.addScriptToEvaluateOnNewDocument",
                    {"source": CHROMIUM_STARTUP_SCRIPT},
                )
            ],
        )
        self.assertEqual(fake_driver.executed_scripts, [CHROMIUM_STARTUP_SCRIPT])
        self.assertIn("__openclawPreloadedArray__", CHROMIUM_STARTUP_SCRIPT)
        self.assertIn("[1, 1, 4, 5, 1, 4]", CHROMIUM_STARTUP_SCRIPT)
        self.assertNotIn("puppeteer-extra", CHROMIUM_STARTUP_SCRIPT)

    def test_browser_navigation_rejects_file_urls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(
                Path(tmp_dir),
                permissions=ToolPermissions(allow_browser_automation=True),
            )

            with patch.object(
                BrowserSessionManager,
                "_create_driver",
                return_value=FakeBrowserDriver(),
            ):
                with self.assertRaises(ToolExecutionError):
                    registry.run("browser_open", {"url": "file:///C:/secret.txt"})

    def test_http_request_tool_supports_json_query_cookie_and_encoding(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), LocalHttpToolHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                registry = build_default_registry(Path(tmp_dir))
                get_output = registry.run(
                    "http_request",
                    {
                        "url": f"{base_url}/inspect",
                        "query": {"q": "openclaw"},
                        "cookies": {"session": "abc"},
                    },
                )
                post_output = registry.run(
                    "http_request",
                    {
                        "method": "POST",
                        "url": f"{base_url}/submit",
                        "json_body": {"name": "agent"},
                    },
                )
                encoded_output = registry.run(
                    "http_request",
                    {"url": f"{base_url}/gb18030"},
                )
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

        get_data = json.loads(get_output)
        post_data = json.loads(post_output)
        encoded_data = json.loads(encoded_output)
        get_body = json.loads(get_data["body"])
        post_body = json.loads(post_data["body"])

        self.assertEqual(get_data["status_code"], 200)
        self.assertEqual(get_body["query"]["q"], "openclaw")
        self.assertEqual(get_body["cookie"], "session=abc")
        self.assertEqual(post_data["status_code"], 201)
        self.assertEqual(json.loads(post_body["body"]), {"name": "agent"})
        self.assertEqual(encoded_data["body"], "\u4e2d\u6587\u5185\u5bb9")

    def test_http_tool_supports_browser_headers_and_text_parsing_helpers(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), LocalHttpToolHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_port}"
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                registry = build_default_registry(Path(tmp_dir))
                browser_output = registry.run(
                    "http_request",
                    {
                        "url": f"{base_url}/inspect",
                        "browser_preset": True,
                        "headers": [{"name": "X-Demo", "value": "ok"}],
                    },
                )
        finally:
            server.shutdown()
            thread.join(timeout=5)
            server.server_close()

        browser_data = json.loads(browser_output)
        browser_body = json.loads(browser_data["body"])
        self.assertIn("Mozilla/5.0", browser_body["user_agent"])
        self.assertIn("zh-CN", browser_body["accept_language"])

        html_output = registry.run(
            "parse_html",
            {
                "html": "<html><title>Hi</title><script>x()</script><a href='/x'>Link</a><p>Hello</p></html>",
                "mode": "text",
            },
        )
        links_output = registry.run(
            "parse_html",
            {
                "html": "<a href='https://example.com'>Example</a>",
                "mode": "links",
            },
        )
        regex_output = registry.run(
            "extract_regex",
            {"text": "rank=1 title=OpenClaw", "pattern": r"title=(\w+)", "group": 1},
        )
        transform_output = registry.run(
            "transform_text",
            {"text": "a%20b%2Bc", "operation": "url_decode"},
        )

        self.assertIn("Hello", json.loads(html_output)["text"])
        self.assertEqual(json.loads(links_output)["links"][0]["href"], "https://example.com")
        self.assertEqual(json.loads(regex_output)["matches"][0]["value"], "OpenClaw")
        self.assertEqual(json.loads(transform_output)["text"], "a b+c")

    def test_extract_json_tool_pulls_embedded_marker_and_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(Path(tmp_dir))
            output = registry.run(
                "extract_json",
                {
                    "text": '<script>s-data:{"cards":[{"title":"hot"}]}</script>',
                    "marker": "s-data:",
                    "json_path": "cards[0].title",
                },
            )

        data = json.loads(output)
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["candidates"][0]["value"], "hot")

    def test_file_operation_tools_support_binary_copy_zip_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(tmp_path)
            payload = b"\x00\x01openclaw"

            write_output = registry.run(
                "write_binary_file",
                {
                    "path": "bin/data.bin",
                    "base64": base64.b64encode(payload).decode("ascii"),
                },
            )
            copy_output = registry.run(
                "copy_file",
                {
                    "source_path": "bin/data.bin",
                    "destination_path": "copy/data.bin",
                },
            )
            read_output = registry.run(
                "read_binary_file",
                {"path": "copy/data.bin"},
            )
            zip_output = registry.run(
                "zip_path",
                {"source_path": "copy", "archive_path": "archive.zip"},
            )
            unzip_output = registry.run(
                "unzip_archive",
                {"archive_path": "archive.zip", "destination_path": "extract"},
            )
            delete_output = registry.run(
                "delete_file",
                {"path": "copy/data.bin"},
            )

            write_data = json.loads(write_output)
            copy_data = json.loads(copy_output)
            read_data = json.loads(read_output)
            zip_data = json.loads(zip_output)
            unzip_data = json.loads(unzip_output)
            delete_data = json.loads(delete_output)

            self.assertEqual(write_data["bytes"], len(payload))
            self.assertEqual(copy_data["copied_file"], "copy/data.bin")
            self.assertEqual(base64.b64decode(read_data["base64"]), payload)
            self.assertEqual(zip_data["file_count"], 1)
            self.assertEqual(unzip_data["file_count"], 1)
            self.assertEqual(delete_data["deleted_file"], "copy/data.bin")

    def test_file_tools_can_use_configured_external_roots(self) -> None:
        with tempfile.TemporaryDirectory() as workspace_dir, tempfile.TemporaryDirectory() as external_dir:
            workspace = Path(workspace_dir)
            external = Path(external_dir)
            registry = build_default_registry(
                workspace,
                permissions=ToolPermissions(file_access_roots=(str(external),)),
            )
            target = external / "desktop-note.txt"

            write_output = registry.run(
                "write_text_file",
                {"path": str(target), "content": "outside workspace"},
            )
            read_output = registry.run("read_text_file", {"path": str(target)})

            self.assertIn(str(target), write_output)
            self.assertEqual(read_output, "outside workspace")

    def test_get_special_directory_reports_allowed_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(
                Path(tmp_dir),
                permissions=ToolPermissions(file_access_roots=("temp",)),
            )

            output = registry.run("get_special_directory", {"name": "temp"})

            data = json.loads(output)
            self.assertEqual(data["name"], "temp")
            self.assertTrue(data["allowed"])

    def test_cleanup_temporary_files_only_cleans_agent_temp_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            temp_dir = tmp_path / ".mini_openclaw_tmp"
            temp_dir.mkdir()
            (temp_dir / "scratch.py").write_text("print('x')", encoding="utf-8")
            registry = build_default_registry(tmp_path)

            output = registry.run("cleanup_temporary_files", {})

            data = json.loads(output)
            self.assertEqual(data["deleted_files"], 1)
            self.assertFalse(temp_dir.exists())

    def test_memory_tools_persist_and_search_memories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(tmp_path)

            save_output = registry.run(
                "save_memory",
                {
                    "key": "project.preference",
                    "content": "Use unittest for this project.",
                    "tags": ["project", "testing"],
                },
            )
            get_output = registry.run(
                "get_memory",
                {"key": "project.preference"},
            )
            search_output = registry.run(
                "search_memory",
                {"query": "unittest"},
            )
            list_output = registry.run("list_memories", {})
            delete_output = registry.run(
                "delete_memory",
                {"key": "project.preference"},
            )

            save_data = json.loads(save_output)
            get_data = json.loads(get_output)
            search_data = json.loads(search_output)
            list_data = json.loads(list_output)
            delete_data = json.loads(delete_output)

            self.assertTrue(save_data["saved"])
            self.assertEqual(get_data["content"], "Use unittest for this project.")
            self.assertEqual(search_data["count"], 1)
            self.assertEqual(list_data["count"], 1)
            self.assertTrue(delete_data["deleted"])
            self.assertTrue((tmp_path / ".mini_openclaw_memory.sqlite3").exists())

    def test_terminal_tool_is_hidden_and_denied_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(Path(tmp_dir))

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertNotIn("run_terminal_command", tool_names)
            with self.assertRaises(ToolExecutionError):
                registry.run("run_terminal_command", {"command": "echo hidden"})

    def test_terminal_tool_executes_when_permission_allows_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(
                tmp_path,
                permissions=ToolPermissions(
                    allow_terminal=True,
                    terminal_allowed_commands=(Path(sys.executable).name,),
                    terminal_timeout_seconds=5,
                ),
            )
            command = f'"{sys.executable}" -c "print(\'terminal-ok\')"'

            output = registry.run(
                "run_terminal_command",
                {"command": command, "timeout_seconds": 5},
            )

            data = json.loads(output)
            self.assertEqual(data["exit_code"], 0)
            self.assertFalse(data["timed_out"])
            self.assertIn("terminal-ok", data["stdout"])
            self.assertEqual(data["cwd"], str(tmp_path.resolve()))

    def test_python_code_tool_runs_multiline_code_without_temp_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(
                tmp_path,
                permissions=ToolPermissions(
                    allow_terminal=True,
                    terminal_timeout_seconds=5,
                    terminal_max_command_chars=1000,
                ),
            )

            output = registry.run(
                "run_python_code",
                {
                    "code": "total = 1 + 2\nprint(f'py-ok:{total}')",
                    "timeout_seconds": 5,
                },
            )

            data = json.loads(output)
            self.assertEqual(data["exit_code"], 0)
            self.assertIn("py-ok:3", data["stdout"])
            self.assertEqual(data["temporary_files_created"], 0)

    def test_terminal_tool_accepts_multiline_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(
                Path(tmp_dir),
                permissions=ToolPermissions(
                    allow_terminal=True,
                    terminal_allowed_commands=(Path(sys.executable).name,),
                    terminal_allow_multiline=True,
                    terminal_timeout_seconds=5,
                    terminal_max_command_chars=2000,
                ),
            )
            command = (
                f'"{sys.executable}" -c "print(1)"\n'
                f'"{sys.executable}" -c "print(2)"'
            )

            output = registry.run(
                "run_terminal_command",
                {"command": command, "timeout_seconds": 5},
            )

            data = json.loads(output)
            self.assertEqual(data["exit_code"], 0)
            self.assertIn("1", data["stdout"])
            self.assertIn("2", data["stdout"])

    def test_terminal_tool_can_require_single_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(
                Path(tmp_dir),
                permissions=ToolPermissions(
                    allow_terminal=True,
                    terminal_allow_multiline=False,
                ),
            )

            with self.assertRaises(ToolExecutionError):
                registry.run("run_terminal_command", {"command": "echo one\necho two"})

    def test_terminal_tool_blocks_dangerous_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(
                Path(tmp_dir),
                permissions=ToolPermissions(allow_terminal=True),
            )

            with self.assertRaises(ToolExecutionError):
                registry.run("run_terminal_command", {"command": "rm -rf ."})

    def test_terminal_tool_blocks_path_arguments_outside_allowed_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(
                tmp_path,
                permissions=ToolPermissions(
                    allow_terminal=True,
                    terminal_allowed_commands=(Path(sys.executable).name,),
                    terminal_timeout_seconds=5,
                ),
            )
            outside_target = Path.home() / "Desktop" / "mini_openclaw_terminal_sandbox_test.txt"
            if outside_target.exists():
                outside_target.unlink()
            command = (
                f'"{sys.executable}" -c "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(\'blocked\')" '
                f'"{outside_target}"'
            )

            with self.assertRaises(ToolExecutionError):
                registry.run("run_terminal_command", {"command": command})
            self.assertFalse(outside_target.exists())

    def test_terminal_tool_allows_path_arguments_inside_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(
                tmp_path,
                permissions=ToolPermissions(
                    allow_terminal=True,
                    terminal_allowed_commands=(Path(sys.executable).name,),
                    terminal_timeout_seconds=5,
                ),
            )
            target = tmp_path / "inside.txt"
            command = (
                f'"{sys.executable}" -c "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(\'ok\')" '
                f'"{target}"'
            )

            output = registry.run("run_terminal_command", {"command": command})
            data = json.loads(output)
            self.assertEqual(data["exit_code"], 0)
            self.assertEqual(target.read_text(encoding="utf-8"), "ok")

    def test_full_access_mode_removes_file_root_restrictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            outside = tmp_path.parent / "outside-full-access.txt"
            if outside.exists():
                outside.unlink()
            registry = build_default_registry(
                tmp_path,
                permissions=ToolPermissions(
                    full_access=True,
                    allow_file_write=False,
                    allow_terminal=False,
                ),
            )

            output = registry.run(
                "write_text_file",
                {"path": str(outside), "content": "full access"},
            )

            self.assertIn("Successfully wrote", output)
            self.assertEqual(outside.read_text(encoding="utf-8"), "full access")

    def test_full_access_mode_exposes_terminal_tool_even_when_terminal_flag_is_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            registry = build_default_registry(
                Path(tmp_dir),
                permissions=ToolPermissions(full_access=True, allow_terminal=False),
            )

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertIn("run_terminal_command", tool_names)

    def test_terminal_tool_allows_shell_command_in_full_access_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            target = tmp_path / "shell-full-access.txt"
            registry = build_default_registry(
                tmp_path,
                permissions=ToolPermissions(
                    full_access=True,
                    allow_terminal=False,
                    terminal_allowed_commands=(),
                    terminal_blocked_commands=(),
                    terminal_timeout_seconds=5,
                ),
            )
            command = f'echo full-access > "{target}"'

            output = registry.run("run_terminal_command", {"command": command})

            data = json.loads(output)
            self.assertEqual(data["exit_code"], 0)
            self.assertTrue(target.exists())
            self.assertIn("full-access", target.read_text(encoding="utf-8"))

    def test_file_write_tool_can_be_disabled_by_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(
                tmp_path,
                permissions=ToolPermissions(allow_file_write=False),
            )

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertNotIn("write_text_file", tool_names)
            with self.assertRaises(ToolExecutionError):
                registry.run(
                    "write_text_file",
                    {"path": "blocked.txt", "content": "blocked"},
                )
            self.assertFalse((tmp_path / "blocked.txt").exists())

    def test_agent_stop_request_prevents_pending_tool_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            target = tmp_path / "should_not_exist.txt"
            fake_llm = FakeLLM(
                [
                    AssistantTurn(
                        content="I will write the file.",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="write_text_file",
                                arguments={
                                    "path": "should_not_exist.txt",
                                    "content": "blocked",
                                },
                            )
                        ],
                    )
                ]
            )
            agent_box: dict[str, MiniOpenClawAgent] = {}

            def stop_on_action(event) -> None:
                if event.kind == "action":
                    agent_box["agent"].request_stop()

            agent = MiniOpenClawAgent(
                llm_client=fake_llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=None, max_turns=3),
                event_handler=stop_on_action,
            )
            agent_box["agent"] = agent

            result = agent.run("write the file")

            self.assertEqual(result.final_answer, "Task stopped by user.")
            self.assertFalse(target.exists())

    def test_agent_replays_reasoning_content_for_tool_followups_and_persists_it(self) -> None:
        class ReasoningAwareLLM:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, tools, on_delta=None):
                del tools, on_delta
                self.calls += 1
                if self.calls == 1:
                    assert not any(
                        "reasoning_content" in message for message in messages
                    )
                    return AssistantTurn(
                        reasoning_content="need to inspect files",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="list_files",
                                arguments={"path": "."},
                            )
                        ],
                    )

                assistant_messages = [
                    message for message in messages if message.get("role") == "assistant"
                ]
                assert assistant_messages
                assert assistant_messages[-1].get("reasoning_content") == "need to inspect files"
                return AssistantTurn(
                    content="done",
                    reasoning_content="final hidden reasoning",
                )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / "history.json"
            agent = MiniOpenClawAgent(
                llm_client=ReasoningAwareLLM(),
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=history_path, max_turns=3),
            )

            result = agent.run("inspect the workspace")
            saved_history = load_history(history_path)

            self.assertEqual(result.final_answer, "done")
            self.assertTrue(
                any("reasoning_content" in message for message in result.messages)
            )
            self.assertTrue(
                any("reasoning_content" in message for message in saved_history)
            )

    def test_agent_replays_reasoning_content_on_next_user_turn(self) -> None:
        class MultiRunReasoningLLM:
            def __init__(self) -> None:
                self.calls = 0

            def complete(self, messages, tools, on_delta=None):
                del tools, on_delta
                self.calls += 1
                if self.calls == 1:
                    return AssistantTurn(
                        content="Need a tool first.",
                        reasoning_content="inspect workspace",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="list_files",
                                arguments={"path": "."},
                            )
                        ],
                    )
                if self.calls == 2:
                    return AssistantTurn(
                        content="First run done.",
                        reasoning_content="ready for follow-up",
                    )

                assistant_messages = [
                    message for message in messages if message.get("role") == "assistant"
                ]
                assert assistant_messages
                assert assistant_messages[-1].get("reasoning_content") == "ready for follow-up"
                return AssistantTurn(content="Second run done.")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / "history.json"
            agent = MiniOpenClawAgent(
                llm_client=MultiRunReasoningLLM(),
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=history_path, max_turns=3),
            )

            first = agent.run("inspect the workspace")
            second = agent.run("continue")

            self.assertEqual(first.final_answer, "First run done.")
            self.assertEqual(second.final_answer, "Second run done.")

    def test_agent_prunes_incomplete_trailing_tool_turn_before_next_request(self) -> None:
        class CapturingLLM:
            def __init__(self) -> None:
                self.messages_seen: list[dict[str, object]] = []

            def complete(self, messages, tools, on_delta=None):
                del tools, on_delta
                self.messages_seen = [dict(message) for message in messages]
                return AssistantTurn(content="fresh answer")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / "history.json"
            save_history(
                history_path,
                [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "finished"},
                    {"role": "assistant", "content": "done"},
                    {"role": "user", "content": "dangling"},
                    {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1"}]},
                    {"role": "tool", "tool_call_id": "call-1", "name": "list_files", "content": "[]"},
                ],
            )
            llm = CapturingLLM()
            agent = MiniOpenClawAgent(
                llm_client=llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=history_path, max_turns=3),
            )

            result = agent.run("fresh prompt")
            saved_history = load_history(history_path)

            self.assertEqual(result.final_answer, "fresh answer")
            self.assertEqual(
                llm.messages_seen,
                [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "finished"},
                    {"role": "assistant", "content": "done"},
                    {"role": "user", "content": "fresh prompt"},
                ],
            )
            self.assertEqual(
                saved_history,
                [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "finished"},
                    {"role": "assistant", "content": "done"},
                    {"role": "user", "content": "fresh prompt"},
                    {"role": "assistant", "content": "fresh answer"},
                ],
            )

    def test_agent_prunes_incomplete_trailing_system_continuation_before_next_request(self) -> None:
        class CapturingLLM:
            def __init__(self) -> None:
                self.messages_seen: list[dict[str, object]] = []

            def complete(self, messages, tools, on_delta=None):
                del tools, on_delta
                self.messages_seen = [dict(message) for message in messages]
                return AssistantTurn(content="new answer")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / "history.json"
            save_history(
                history_path,
                [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "stable"},
                    {"role": "assistant", "content": "done"},
                    {"role": "user", "content": "unfinished"},
                    {"role": "assistant", "content": "partial"},
                    {"role": "system", "content": TRUNCATED_RESPONSE_SYSTEM_MESSAGE},
                ],
            )
            llm = CapturingLLM()
            agent = MiniOpenClawAgent(
                llm_client=llm,
                tool_registry=build_default_registry(tmp_path),
                config=AgentConfig(history_path=history_path, max_turns=3),
            )

            agent.run("replacement prompt")

            self.assertEqual(
                llm.messages_seen,
                [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": "stable"},
                    {"role": "assistant", "content": "done"},
                    {"role": "user", "content": "replacement prompt"},
                ],
            )

    def test_parser_supports_gui_mode(self) -> None:
        args = build_parser().parse_args(["--gui"])

        self.assertTrue(args.gui)

    def test_runtime_agent_exposes_terminal_and_qq_tools_to_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            settings = load_runtime_settings(
                build_parser().parse_args([]),
                env={"AIPAIBOX_API_KEY": "test-key"},
                cwd=tmp_path,
            )

            agent = build_agent_from_settings(settings, history_path=None)

            tool_names = [
                tool["function"]["name"]
                for tool in agent.tool_registry.openai_tools()
            ]
            self.assertIn("run_terminal_command", tool_names)
            self.assertIn("run_python_code", tool_names)
            self.assertIn("http_request", tool_names)
            self.assertIn("browser_open", tool_names)
            self.assertIn("send_qq_private_message", tool_names)
            self.assertIn("send_qq_group_message", tool_names)

    def test_runtime_agent_respects_browser_permission_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            settings = load_runtime_settings(
                build_parser().parse_args(["--no-browser-automation"]),
                env={"AIPAIBOX_API_KEY": "test-key"},
                cwd=tmp_path,
            )

            agent = build_agent_from_settings(settings, history_path=None)

            tool_names = [
                tool["function"]["name"]
                for tool in agent.tool_registry.openai_tools()
            ]
            self.assertNotIn("browser_open", tool_names)

    def test_runtime_agent_respects_terminal_permission_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            settings = load_runtime_settings(
                build_parser().parse_args(["--no-terminal"]),
                env={"AIPAIBOX_API_KEY": "test-key"},
                cwd=tmp_path,
            )

            agent = build_agent_from_settings(settings, history_path=None)

            tool_names = [
                tool["function"]["name"]
                for tool in agent.tool_registry.openai_tools()
            ]
            self.assertNotIn("run_terminal_command", tool_names)
            self.assertNotIn("run_python_code", tool_names)

    def test_runtime_agent_respects_http_permission_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            settings = load_runtime_settings(
                build_parser().parse_args(["--no-http-request"]),
                env={"AIPAIBOX_API_KEY": "test-key"},
                cwd=tmp_path,
            )

            agent = build_agent_from_settings(settings, history_path=None)

            tool_names = [
                tool["function"]["name"]
                for tool in agent.tool_registry.openai_tools()
            ]
            self.assertNotIn("http_request", tool_names)

    def test_gui_context_store_creates_default_context_from_history_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            history_path = Path(tmp_dir) / ".mini_openclaw_history.json"
            store = GuiContextStore(
                base_history_path=history_path,
                no_history=False,
            )

            contexts = store.load_or_create_contexts()

            self.assertEqual(len(contexts), 1)
            self.assertEqual(contexts[0].context_id, "default")
            self.assertEqual(contexts[0].history_path, history_path.resolve())
            self.assertTrue((history_path.parent / ".mini_openclaw_history_contexts" / "contexts.json").exists())

    def test_gui_context_store_creates_isolated_history_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            history_path = Path(tmp_dir) / ".mini_openclaw_history.json"
            store = GuiContextStore(
                base_history_path=history_path,
                no_history=False,
            )
            contexts = store.load_or_create_contexts()

            first = store.create_context(contexts, title="Feature work")
            second = store.create_context(contexts, title="QQ debug")

            self.assertNotEqual(first.context_id, second.context_id)
            self.assertNotEqual(first.history_path, second.history_path)
            self.assertTrue(str(first.history_path).endswith("history.json"))
            reloaded = store.load_or_create_contexts()
            self.assertEqual([item.title for item in reloaded], ["Default", "Feature work", "QQ debug"])

    def test_gui_context_store_finds_most_recent_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            history_path = Path(tmp_dir) / ".mini_openclaw_history.json"
            store = GuiContextStore(
                base_history_path=history_path,
                no_history=False,
            )
            contexts = store.load_or_create_contexts()
            first = store.create_context(contexts, title="First")
            second = store.create_context(contexts, title="Second")

            store.touch_context(contexts, second.context_id)
            store.touch_context(contexts, first.context_id)

            self.assertEqual(store.most_recent_context_id(contexts), first.context_id)
            reloaded = store.load_or_create_contexts()
            self.assertEqual(store.most_recent_context_id(reloaded), first.context_id)

    def test_gui_context_store_repairs_missing_default_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            history_path = Path(tmp_dir) / ".mini_openclaw_history.json"
            root = context_root_from_history_path(history_path)
            existing_history = root / "existing" / "history.json"
            existing_history.parent.mkdir(parents=True)
            existing_history.write_text(
                json.dumps([{"role": "user", "content": "hello"}]),
                encoding="utf-8",
            )
            root.mkdir(exist_ok=True)
            (root / "contexts.json").write_text(
                json.dumps(
                    [
                        {
                            "context_id": "existing",
                            "title": "Existing",
                            "history_path": str(existing_history),
                            "created_at": "2026-04-30T08:00:00+00:00",
                            "updated_at": "2026-04-30T08:00:00+00:00",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            store = GuiContextStore(
                base_history_path=history_path,
                no_history=False,
            )

            contexts = store.load_or_create_contexts()

            self.assertEqual(contexts[0].context_id, "default")
            self.assertEqual(contexts[0].history_path, history_path.resolve())
            self.assertEqual([context.context_id for context in contexts], ["default", "existing"])

    def test_gui_context_store_prunes_empty_generated_contexts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            history_path = Path(tmp_dir) / ".mini_openclaw_history.json"
            root = context_root_from_history_path(history_path)
            kept_history = root / "kept" / "history.json"
            empty_history = root / "empty" / "history.json"
            kept_history.parent.mkdir(parents=True)
            empty_history.parent.mkdir(parents=True)
            kept_history.write_text(
                json.dumps([{"role": "user", "content": "keep me"}]),
                encoding="utf-8",
            )
            empty_history.write_text("[]", encoding="utf-8")
            (root / "contexts.json").write_text(
                json.dumps(
                    [
                        {
                            "context_id": "missing",
                            "title": "New Context 11",
                            "history_path": str(root / "missing" / "history.json"),
                            "created_at": "2026-04-30T08:00:00+00:00",
                            "updated_at": "2026-04-30T08:03:00+00:00",
                        },
                        {
                            "context_id": "empty",
                            "title": "New Context 12",
                            "history_path": str(empty_history),
                            "created_at": "2026-04-30T08:00:00+00:00",
                            "updated_at": "2026-04-30T08:04:00+00:00",
                        },
                        {
                            "context_id": "kept",
                            "title": "New Context 13",
                            "history_path": str(kept_history),
                            "created_at": "2026-04-30T08:00:00+00:00",
                            "updated_at": "2026-04-30T08:02:00+00:00",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            store = GuiContextStore(
                base_history_path=history_path,
                no_history=False,
            )

            contexts = store.load_or_create_contexts()

            self.assertEqual([context.context_id for context in contexts], ["default", "kept"])
            self.assertEqual(store.most_recent_context_id(contexts), "kept")

    def test_gui_context_store_can_delete_context_and_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            history_path = Path(tmp_dir) / ".mini_openclaw_history.json"
            store = GuiContextStore(
                base_history_path=history_path,
                no_history=False,
            )
            contexts = store.load_or_create_contexts()
            extra = store.create_context(contexts, title="Disposable")
            assert extra.history_path is not None
            extra.history_path.parent.mkdir(parents=True, exist_ok=True)
            extra.history_path.write_text("[]", encoding="utf-8")

            removed = store.delete_context(contexts, extra.context_id)

            self.assertEqual(removed.context_id, extra.context_id)
            self.assertFalse(extra.history_path.exists())
            self.assertFalse(extra.history_path.parent.exists())
            self.assertEqual([item.title for item in contexts], ["Default"])

    def test_qt_window_can_switch_context_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtCore, QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            first = window._active_context()
            window._new_context()
            second_item = None
            for row in range(window.context_list.count()):
                item = window.context_list.item(row)
                if item is not None and item.data(QtCore.Qt.ItemDataRole.UserRole) != (first.context_id if first else ""):
                    second_item = item
                    break
            self.assertIsNotNone(second_item)

            window._on_context_selected(second_item, None)

            self.assertNotEqual(window.active_context_id, first.context_id if first else "")
            window.close()
            app.quit()

    def test_qt_window_context_switch_preserves_rendered_thought_history_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtCore, QtWidgets
        from testabc.gui_qt import MessageCard, MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            first_context = window._active_context()
            assert first_context is not None

            window._save_active_messages(
                [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "inspect the repo"},
                    {
                        "role": "assistant",
                        "content": "Check src/app.py first.",
                        "tool_calls": [{"id": "call-1"}],
                    },
                    {"role": "tool", "name": "read_text_file", "content": "ok"},
                ]
            )
            first_state = window._context_state(first_context.context_id)
            first_state.task_future = Future()
            first_state.settings_revision = window.settings_revision
            window._render_history()

            window._new_context()
            current_item = window.context_list.currentItem()
            target_item = None
            for row in range(window.context_list.count()):
                item = window.context_list.item(row)
                if item is not None and item.data(QtCore.Qt.ItemDataRole.UserRole) == first_context.context_id:
                    target_item = item
                    break
            self.assertIsNotNone(target_item)

            window._on_context_selected(target_item, current_item)
            app.processEvents()

            thought_cards = [
                card
                for card in window.chat_container.findChildren(MessageCard)
                if card.header_label.text() == "Thought"
            ]
            self.assertEqual(len(thought_cards), 1)
            self.assertEqual(thought_cards[0].text.strip(), "Check src/app.py first.")
            self.assertEqual(thought_cards[0].frame.objectName(), "ThoughtCard")
            window.close()
            app.quit()

    def test_qt_window_allows_switching_contexts_while_another_runs_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            first_context = window._active_context()
            assert first_context is not None

            first_state = window._context_state(first_context.context_id)
            first_state.agent = window.agent
            first_state.task_future = Future()
            first_state.settings_revision = window.settings_revision
            window._sync_active_runtime_refs()
            window._refresh_context_list()
            window._update_status()

            window._new_context()

            self.assertNotEqual(window.active_context_id, first_context.context_id)
            self.assertTrue(window.context_list.isEnabled())
            self.assertTrue(window.theme_combo.isEnabled())
            self.assertTrue(window.settings_button.isEnabled())
            self.assertTrue(window.send_button.isEnabled())
            self.assertTrue(window.context_list.item(0).text().startswith("● "))
            window.close()
            app.quit()

    def test_qt_window_allows_theme_change_while_active_context_runs_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            active_context = window._active_context()
            assert active_context is not None

            active_state = window._context_state(active_context.context_id)
            active_state.agent = window.agent
            active_state.task_future = Future()
            active_state.settings_revision = window.settings_revision
            window._sync_active_runtime_refs()
            window._update_status()

            light_index = window.theme_combo.findData("light")
            window._on_theme_changed(light_index)

            self.assertEqual(window.current_theme, "light")
            self.assertTrue(window.theme_combo.isEnabled())
            self.assertTrue(window.settings_button.isEnabled())
            window.close()
            app.quit()

    def test_qt_window_no_op_save_settings_does_not_rebuild_or_rerender_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            with (
                patch("testabc.gui_qt.save_runtime_settings") as save_mock,
                patch.object(window, "_rebuild_agent") as rebuild_mock,
                patch.object(window, "_render_history") as render_mock,
                patch.object(window, "_apply_theme") as theme_mock,
            ):
                window._apply_settings(window.settings, save_to_disk=True)

            save_mock.assert_called_once()
            rebuild_mock.assert_not_called()
            render_mock.assert_not_called()
            theme_mock.assert_not_called()
            self.assertIsNotNone(window.settings.config_path)
            window.close()
            app.quit()

    def test_qt_window_open_settings_defers_apply_until_dialog_closes_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        class FakeDialog:
            instances: list["FakeDialog"] = []

            def __init__(self, *, parent, settings) -> None:
                del parent
                self.result = (replace(settings, model="updated-model"), True)
                self.deleted = False
                FakeDialog.instances.append(self)

            def exec(self):
                return QtWidgets.QDialog.DialogCode.Accepted

            def deleteLater(self) -> None:
                self.deleted = True

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            with (
                patch("testabc.gui_qt.GuiSettingsDialog", FakeDialog),
                patch.object(window, "_schedule_settings_apply") as schedule_mock,
                patch.object(window, "_apply_settings") as apply_mock,
            ):
                window._open_settings()

            self.assertEqual(len(FakeDialog.instances), 1)
            self.assertTrue(FakeDialog.instances[0].deleted)
            schedule_mock.assert_called_once()
            scheduled_settings = schedule_mock.call_args.args[0]
            self.assertEqual(scheduled_settings.model, "updated-model")
            self.assertTrue(schedule_mock.call_args.kwargs["save_to_disk"])
            apply_mock.assert_not_called()
            window.close()
            app.quit()

    def test_gui_settings_dialog_collects_context_compression_fields_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import GuiSettingsDialog

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            dialog = GuiSettingsDialog(parent=None, settings=settings)

            dialog.widgets["auto_compress_context"].setChecked(False)
            dialog.widgets["compress_context_after_turns"].setText("32")
            dialog.widgets["compress_context_keep_last_turns"].setText("10")

            collected = dialog.collect_settings()

            self.assertFalse(collected.auto_compress_context)
            self.assertEqual(collected.compress_context_after_turns, 32)
            self.assertEqual(collected.compress_context_keep_last_turns, 10)
            dialog.close()
            app.quit()

    def test_qt_window_can_start_and_stop_qq_hosting_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        class FakeBridgeRuntime:
            def __init__(self) -> None:
                self.listen_url = "http://127.0.0.1:18090/napcat/event"
                self.qq_api_base_url = "http://127.0.0.1:3000"
                self.config_path = None
                self.stopped = False

            def stop(self) -> None:
                self.stopped = True

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            runtime = FakeBridgeRuntime()

            with patch(
                "testabc.gui_qt.start_napcat_bridge_background",
                return_value=runtime,
            ) as start_mock:
                window._toggle_qq_hosting()

            start_mock.assert_called_once()
            self.assertIs(window.napcat_bridge_runtime, runtime)
            self.assertEqual(window.qq_hosting_button.text(), "Stop QQ Hosting")
            self.assertIn("18090", window.qq_hosting_status_label.text())

            window._toggle_qq_hosting()

            self.assertTrue(runtime.stopped)
            self.assertIsNone(window.napcat_bridge_runtime)
            self.assertEqual(window.qq_hosting_button.text(), "Start QQ Hosting")
            self.assertEqual(window.qq_hosting_status_label.text(), "QQ Hosting Off")
            window.close()
            app.quit()

    def test_qt_window_close_stops_running_qq_hosting_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        class FakeBridgeRuntime:
            def __init__(self) -> None:
                self.listen_url = "http://127.0.0.1:18090/napcat/event"
                self.qq_api_base_url = "http://127.0.0.1:3000"
                self.config_path = None
                self.stopped = False

            def stop(self) -> None:
                self.stopped = True

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            runtime = FakeBridgeRuntime()
            window.napcat_bridge_runtime = runtime
            window._update_qq_hosting_controls()

            window.close()

            self.assertTrue(runtime.stopped)
            app.quit()

    def test_qt_window_compacts_worker_events_into_summary_card_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.agent import AgentEvent
        from testabc.gui_qt import MiniOpenClawWindow, WorkerSummaryCard

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            window._render_agent_event(AgentEvent(kind="subagent", content="alpha started: inspect src"))
            window._render_agent_event(
                AgentEvent(kind="subagent", content='alpha [action] read_text_file({"path":"src/app.py"})')
            )
            app.processEvents()

            cards = window.chat_container.findChildren(WorkerSummaryCard)
            self.assertEqual(len(cards), 1)
            self.assertFalse(cards[0].is_expanded)
            self.assertTrue(window.worker_detail_frame.isHidden())

            window._select_worker_stream("alpha")
            app.processEvents()

            self.assertTrue(cards[0].is_expanded)
            self.assertIn("alpha started: inspect src", cards[0].detail_block.toPlainText())
            self.assertIn('read_text_file({"path":"src/app.py"})', cards[0].detail_block.toPlainText())
            self.assertTrue(window.worker_detail_frame.isHidden())

            window._select_worker_stream("alpha")
            app.processEvents()

            self.assertFalse(cards[0].is_expanded)
            window.close()
            app.quit()

    def test_qt_window_worker_event_starts_new_assistant_area_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.agent import AgentEvent
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            window._render_agent_event(AgentEvent(kind="delta", content="First"))
            first_card = window.current_assistant_card
            window._render_agent_event(AgentEvent(kind="subagent", content="alpha started: inspect src"))
            window._render_agent_event(AgentEvent(kind="delta", content="Second"))
            app.processEvents()

            self.assertIsNotNone(first_card)
            self.assertIsNotNone(window.current_assistant_card)
            self.assertIsNot(window.current_assistant_card, first_card)
            self.assertEqual(first_card.text.strip(), "First")
            self.assertEqual(window.current_assistant_card.text.strip(), "Second")
            window.close()
            app.quit()

    def test_qt_window_coalesces_streamed_thought_into_single_card_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.agent import AgentEvent
        from testabc.gui_qt import MessageCard, MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            window._render_agent_event(AgentEvent(kind="delta", content="Inspect src/app.py first."))
            streamed_card = window.current_assistant_card
            window._render_agent_event(AgentEvent(kind="thought", content="Inspect src/app.py first."))
            window._render_agent_event(
                AgentEvent(kind="action", content='read_text_file({"path":"src/app.py"})')
            )
            app.processEvents()

            self.assertIsNotNone(streamed_card)
            assert streamed_card is not None
            self.assertEqual(streamed_card.header_label.text(), "Thought")
            self.assertEqual(streamed_card.frame.objectName(), "ThoughtCard")
            self.assertIsNone(window.current_assistant_card)

            message_cards = [
                card
                for card in window.chat_container.findChildren(MessageCard)
                if card.text.strip() == "Inspect src/app.py first."
            ]
            self.assertEqual(len(message_cards), 1)
            self.assertIs(message_cards[0], streamed_card)
            self.assertIsNotNone(window.current_tool_card)
            self.assertEqual(window.current_tool_card.summary.name, "read_text_file")
            window.close()
            app.quit()

    def test_qt_window_request_stop_releases_conversation_immediately_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        class FakeRunningAgent:
            def __init__(self) -> None:
                self.stopped = False

            def request_stop(self) -> None:
                self.stopped = True

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / ".mini_openclaw_history.json"
            history_path.write_text(
                json.dumps(
                    [
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": "partial"},
                        {"role": "assistant", "content": "streaming"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path), "--history-file", str(history_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            state = window._context_state()
            fake_agent = FakeRunningAgent()
            state.agent = fake_agent  # type: ignore[assignment]
            state.task_future = Future()
            state.pending_messages_snapshot = [{"role": "system", "content": "system"}]
            state.active_run_id = 1
            state.next_run_id = 2
            window._sync_active_runtime_refs()
            window._update_status()

            window._request_stop()
            app.processEvents()

            self.assertTrue(fake_agent.stopped)
            self.assertIsNone(window.task_future)
            self.assertTrue(window.send_button.isEnabled())
            self.assertEqual(load_history(history_path), [{"role": "system", "content": "system"}])
            window.close()
            app.quit()

    def test_qt_window_can_delete_context_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            window._new_context()
            context_count = len(window.contexts)

            current_id = window.active_context_id
            window.context_store.delete_context(window.contexts, current_id)
            window.active_context_id = window.contexts[0].context_id
            window._refresh_context_list()
            window._rebuild_agent(show_dialog=False)
            window._render_history()

            self.assertEqual(len(window.contexts), context_count - 1)
            window.close()
            app.quit()

    def test_qt_window_scroll_follow_detaches_and_recovers_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / ".mini_openclaw_history.json"
            messages = [{"role": "system", "content": "system"}]
            for index in range(40):
                messages.append({"role": "user", "content": f"user {index}"})
                messages.append({"role": "assistant", "content": f"assistant {index}"})
            history_path.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")

            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path), "--history-file", str(history_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            window.resize(1200, 700)
            window.show()
            app.processEvents()

            scrollbar = window.scroll_area.verticalScrollBar()
            self.assertEqual(scrollbar.value(), scrollbar.maximum())

            scrollbar.setValue(max(0, scrollbar.maximum() - 240))
            app.processEvents()
            self.assertFalse(window.auto_follow_scroll)

            window._append_widget(window._status_card("Debug", "Detached"))
            app.processEvents()
            self.assertLess(scrollbar.value(), scrollbar.maximum())

            scrollbar.setValue(scrollbar.maximum())
            app.processEvents()
            self.assertTrue(window.auto_follow_scroll)

            window._append_widget(window._status_card("Debug", "Follow"))
            app.processEvents()
            self.assertEqual(scrollbar.value(), scrollbar.maximum())
            window.close()
            app.quit()

    def test_qt_window_context_switch_keeps_scroll_at_bottom_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtCore, QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            window.resize(1200, 700)
            window.show()
            app.processEvents()

            window._save_active_messages(
                [{"role": "system", "content": "system"}]
                + [
                    item
                    for turn in range(25)
                    for item in (
                        {"role": "user", "content": f"user {turn}"},
                        {"role": "assistant", "content": f"assistant {turn}"},
                    )
                ]
            )
            window._render_history()
            app.processEvents()
            first_context_id = window.active_context_id

            window._new_context()
            app.processEvents()

            current_item = window.context_list.currentItem()
            target_item = None
            for row in range(window.context_list.count()):
                item = window.context_list.item(row)
                if item is not None and item.data(QtCore.Qt.ItemDataRole.UserRole) == first_context_id:
                    target_item = item
                    break
            self.assertIsNotNone(target_item)

            window._on_context_selected(target_item, current_item)
            app.processEvents()
            scrollbar = window.scroll_area.verticalScrollBar()
            self.assertEqual(scrollbar.value(), scrollbar.maximum())
            window.close()
            app.quit()

    def test_summarize_tool_action_extracts_name_and_preview(self) -> None:
        summary = summarize_tool_action(
            'browser_open({"url":"https://example.com","headless":false})'
        )

        self.assertEqual(summary.name, "browser_open")
        self.assertIn('"url":"https://example.com"', summary.arguments)
        self.assertIn("https://example.com", summary.preview)

    def test_history_message_kind_treats_tool_call_assistant_turn_as_thought(self) -> None:
        self.assertEqual(
            history_message_kind(
                {
                    "role": "assistant",
                    "content": "I should inspect the file first.",
                    "tool_calls": [{"id": "call-1"}],
                }
            ),
            "thought",
        )
        self.assertEqual(
            history_message_kind({"role": "assistant", "content": "Done."}),
            "assistant",
        )

    def test_suggest_context_title_uses_first_prompt_line(self) -> None:
        title = suggest_context_title("  修复 GUI 上下文切换\n并运行测试")

        self.assertEqual(title, "修复 GUI 上下文切换")

    def test_build_conversation_turns_groups_history_by_user_turn(self) -> None:
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "inspect", "tool_calls": [{"id": "call-1"}]},
            {"role": "tool", "name": "read_file", "content": "ok"},
            {"role": "assistant", "content": "done first"},
            {"role": "system", "content": "continue"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "done second"},
        ]

        turns = build_conversation_turns(messages)

        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0].user_text, "first")
        self.assertEqual(turns[0].assistant_text, "done first")
        self.assertEqual(turns[0].start_index, 1)
        self.assertEqual(turns[0].end_index, 6)
        self.assertEqual(turns[1].user_text, "second")
        self.assertEqual(turns[1].assistant_text, "done second")

    def test_prune_history_from_turn_keeps_earlier_context(self) -> None:
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "done first"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "done second"},
        ]

        self.assertEqual(
            prune_history_from_turn(messages, 1),
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "done first"},
            ],
        )

    def test_qt_window_can_retry_latest_reply_without_dialog_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / ".mini_openclaw_history.json"
            history_path.write_text(
                json.dumps(
                    [
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": "first"},
                        {"role": "assistant", "content": "done first"},
                        {"role": "user", "content": "second"},
                        {"role": "assistant", "content": "done second"},
                        {"role": "user", "content": "second"},
                        {"role": "assistant", "content": "done second again"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path), "--history-file", str(history_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            window._retry_reply(2, confirm=False, submit=False)

            self.assertEqual(
                load_history(history_path),
                [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "done first"},
                ],
            )
            self.assertEqual(window.prompt_input.toPlainText(), "second")
            window.close()
            app.quit()

    def test_qt_window_can_delete_single_user_message_without_dialog_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / ".mini_openclaw_history.json"
            history_path.write_text(
                json.dumps(
                    [
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": "first"},
                        {"role": "assistant", "content": "done first"},
                        {"role": "user", "content": "second"},
                        {"role": "assistant", "content": "done second"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path), "--history-file", str(history_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            window._delete_user_message(3, confirm=False)

            self.assertEqual(
                load_history(history_path),
                [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "done first"},
                    {"role": "assistant", "content": "done second"},
                ],
            )
            window.close()
            app.quit()

    def test_qt_window_can_delete_single_reply_without_dialog_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / ".mini_openclaw_history.json"
            history_path.write_text(
                json.dumps(
                    [
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": "first"},
                        {"role": "assistant", "content": "done first"},
                        {"role": "user", "content": "second"},
                        {"role": "assistant", "content": "thinking", "tool_calls": [{"id": "call-1"}]},
                        {"role": "tool", "name": "read_file", "content": "ok"},
                        {"role": "assistant", "content": "done second"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path), "--history-file", str(history_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            window._delete_reply(1, confirm=False)

            self.assertEqual(
                load_history(history_path),
                [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "done first"},
                    {"role": "user", "content": "second"},
                ],
            )
            window.close()
            app.quit()

    def test_qt_window_renders_visible_message_action_icons_offscreen(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import MessageActionBar, MiniOpenClawWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            history_path = tmp_path / ".mini_openclaw_history.json"
            history_path.write_text(
                json.dumps(
                    [
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": "first"},
                        {"role": "assistant", "content": "done first"},
                        {"role": "user", "content": "second"},
                        {"role": "assistant", "content": "done second"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path), "--history-file", str(history_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)
            window.show()
            app.processEvents()

            action_bars = window.chat_container.findChildren(MessageActionBar)
            self.assertGreaterEqual(len(action_bars), 3)

            tooltips = [
                button.toolTip()
                for bar in action_bars
                for button in bar.findChildren(QtWidgets.QToolButton)
                if button.objectName() == "MessageIconButton"
            ]
            self.assertIn("Delete this message", tooltips)
            self.assertIn("Retry this reply", tooltips)
            self.assertTrue(
                all(button.isVisibleTo(window) for bar in action_bars for button in bar.findChildren(QtWidgets.QToolButton))
            )
            window.close()
            app.quit()

    def test_qt_window_avoids_graphics_opacity_effects_for_chat_widgets(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets
        from testabc.gui_qt import LoadingCard, MiniOpenClawWindow, ToolEventCard

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            window = MiniOpenClawWindow(settings)

            loading_card = LoadingCard(title="Assistant", stage="Thinking", detail="Working")
            tool_card = ToolEventCard(action_text="read_text_file({\"path\":\"a.txt\"})")
            status_card = window._status_card("Status", "Ready")
            window._append_widget(status_card)

            self.assertIsNone(loading_card.stage_label.graphicsEffect())
            self.assertIsNone(tool_card.details_widget.graphicsEffect())
            self.assertIsNone(status_card.graphicsEffect())
            window.close()
            app.quit()

    def test_load_qq_bot_config_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config_path = tmp_path / ".qq_bot_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "api_base_url": "http://127.0.0.1:3000",
                        "access_token": "token-xyz",
                        "timeout": 45,
                    }
                ),
                encoding="utf-8",
            )

            config = load_qq_bot_config(config_path)

            self.assertEqual(config.api_base_url, "http://127.0.0.1:3000")
            self.assertEqual(config.access_token, "token-xyz")
            self.assertEqual(config.timeout, 45)

    def test_send_private_message_uses_napcat_endpoint_and_headers(self) -> None:
        captured_requests = []

        class FakeResponse:
            def __init__(self, payload):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, *args, **kwargs):
                del args, kwargs
                return json.dumps(self._payload).encode("utf-8")

        def fake_urlopen(req, timeout):
            body = json.loads(req.data.decode("utf-8"))
            captured_requests.append(
                {
                    "url": req.full_url,
                    "headers": {key.lower(): value for key, value in req.header_items()},
                    "body": body,
                    "timeout": timeout,
                }
            )
            return FakeResponse({"status": "ok", "retcode": 0, "data": {"message_id": 99}})

        config = QQBotConfig(
            api_base_url="http://127.0.0.1:3000",
            access_token="token-xyz",
            timeout=30,
        )

        with patch("testabc.qqbot.request.urlopen", side_effect=fake_urlopen):
            result = send_private_message(
                config,
                user_id="123456",
                content="hello",
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(captured_requests[0]["url"], "http://127.0.0.1:3000/send_private_msg")
        self.assertEqual(captured_requests[0]["body"]["user_id"], "123456")
        self.assertEqual(captured_requests[0]["body"]["message"], "hello")
        self.assertEqual(captured_requests[0]["headers"]["authorization"], "Bearer token-xyz")

    def test_send_group_message_uses_napcat_endpoint(self) -> None:
        captured_requests = []

        class FakeResponse:
            def __init__(self, payload):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, *args, **kwargs):
                del args, kwargs
                return json.dumps(self._payload).encode("utf-8")

        def fake_urlopen(req, timeout):
            del timeout
            captured_requests.append(
                {
                    "url": req.full_url,
                    "body": json.loads(req.data.decode("utf-8")),
                }
            )
            return FakeResponse({"status": "ok", "retcode": 0, "data": {"message_id": 100}})

        config = QQBotConfig(api_base_url="http://127.0.0.1:3000", timeout=30)

        with patch("testabc.qqbot.request.urlopen", side_effect=fake_urlopen):
            result = send_group_message(
                config,
                group_id="654321",
                content="group hello",
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(captured_requests[0]["url"], "http://127.0.0.1:3000/send_group_msg")
        self.assertEqual(captured_requests[0]["body"]["group_id"], "654321")
        self.assertEqual(captured_requests[0]["body"]["message"], "group hello")

    def test_send_image_uses_onebot_image_segment(self) -> None:
        captured_requests = []

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, *args, **kwargs):
                del args, kwargs
                return json.dumps({"status": "ok", "retcode": 0, "data": {}}).encode("utf-8")

        def fake_urlopen(req, timeout):
            del timeout
            captured_requests.append(
                {
                    "url": req.full_url,
                    "body": json.loads(req.data.decode("utf-8")),
                }
            )
            return FakeResponse()

        config = QQBotConfig(api_base_url="http://127.0.0.1:3000", timeout=30)

        with patch("testabc.qqbot.request.urlopen", side_effect=fake_urlopen):
            send_private_image(
                config,
                user_id="123456",
                image="https://example.test/cat.png",
                caption="look",
            )
            send_group_image(
                config,
                group_id="654321",
                image="https://example.test/group.png",
            )

        private_message = captured_requests[0]["body"]["message"]
        self.assertEqual(private_message[0]["type"], "text")
        self.assertEqual(private_message[1]["type"], "image")
        self.assertEqual(private_message[1]["data"]["file"], "https://example.test/cat.png")
        self.assertEqual(captured_requests[1]["url"], "http://127.0.0.1:3000/send_group_msg")

    def test_upload_file_and_ocr_helpers_use_napcat_actions(self) -> None:
        captured_requests = []

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, *args, **kwargs):
                del args, kwargs
                return json.dumps({"status": "ok", "retcode": 0, "data": {}}).encode("utf-8")

        def fake_urlopen(req, timeout):
            del timeout
            captured_requests.append(
                {
                    "url": req.full_url,
                    "body": json.loads(req.data.decode("utf-8")),
                }
            )
            return FakeResponse()

        config = QQBotConfig(api_base_url="http://127.0.0.1:3000", timeout=30)

        with patch("testabc.qqbot.request.urlopen", side_effect=fake_urlopen):
            upload_private_file(config, user_id="123456", file="C:/tmp/a.txt", name="a.txt")
            upload_group_file(config, group_id="654321", file="C:/tmp/b.txt", name="b.txt")
            ocr_image(config, image="https://example.test/text.png")

        self.assertEqual(captured_requests[0]["url"], "http://127.0.0.1:3000/upload_private_file")
        self.assertEqual(captured_requests[0]["body"]["name"], "a.txt")
        self.assertEqual(captured_requests[1]["url"], "http://127.0.0.1:3000/upload_group_file")
        self.assertEqual(captured_requests[2]["url"], "http://127.0.0.1:3000/.ocr_image")

    def test_build_image_segment_rejects_empty_file(self) -> None:
        with self.assertRaises(Exception):
            build_image_segment("")

    def test_send_private_message_accepts_async_onebot_status(self) -> None:
        class FakeResponse:
            def __init__(self, payload):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, *args, **kwargs):
                del args, kwargs
                return json.dumps(self._payload).encode("utf-8")

        config = QQBotConfig(api_base_url="http://127.0.0.1:3000", timeout=30)

        with patch(
            "testabc.qqbot.request.urlopen",
            return_value=FakeResponse({"status": "async", "retcode": 0, "data": {}}),
        ):
            result = send_private_message(
                config,
                user_id="123456",
                content="hello",
            )

        self.assertEqual(result["status"], "async")

    def test_send_qq_private_message_tool_uses_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / ".qq_bot_config.json").write_text(
                json.dumps(
                    {
                        "api_base_url": "http://127.0.0.1:3000",
                        "access_token": "token-xyz",
                    }
                ),
                encoding="utf-8",
            )
            registry = build_default_registry(tmp_path)

            with patch("testabc.tools.send_private_message") as send_mock:
                send_mock.return_value = {"status": "ok", "response": {"id": "reply-1"}}
                output = registry.run(
                    "send_qq_private_message",
                    {
                        "user_id": "123456",
                        "content": "hello",
                    },
                )

            data = json.loads(output)
            self.assertEqual(data["status"], "ok")
            send_mock.assert_called_once()

    def test_send_qq_group_message_tool_uses_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / ".qq_bot_config.json").write_text(
                json.dumps(
                    {
                        "api_base_url": "http://127.0.0.1:3000",
                    }
                ),
                encoding="utf-8",
            )
            registry = build_default_registry(tmp_path)

            with patch("testabc.tools.send_group_message") as send_mock:
                send_mock.return_value = {"status": "ok", "response": {"id": "reply-2"}}
                output = registry.run(
                    "send_qq_group_message",
                    {
                        "group_id": "654321",
                        "content": "hello group",
                    },
                )

            data = json.loads(output)
            self.assertEqual(data["status"], "ok")
            send_mock.assert_called_once()

    def test_qq_image_and_file_tools_use_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / ".qq_bot_config.json").write_text(
                json.dumps({"api_base_url": "http://127.0.0.1:3000"}),
                encoding="utf-8",
            )
            image_path = tmp_path / "image.png"
            image_path.write_bytes(b"png")
            file_path = tmp_path / "notes.txt"
            file_path.write_text("hello", encoding="utf-8")
            registry = build_default_registry(tmp_path)

            with patch("testabc.tools.send_private_image") as image_mock, patch(
                "testabc.tools.upload_group_file"
            ) as file_mock:
                image_mock.return_value = {"status": "ok", "data": {"message_id": 1}}
                file_mock.return_value = {"status": "ok", "data": {"file_id": "f1"}}

                image_output = registry.run(
                    "send_qq_private_image",
                    {
                        "user_id": "123456",
                        "image": "image.png",
                        "caption": "see this",
                    },
                )
                file_output = registry.run(
                    "send_qq_group_file",
                    {
                        "group_id": "654321",
                        "file": "notes.txt",
                    },
                )

            self.assertEqual(json.loads(image_output)["status"], "ok")
            self.assertEqual(json.loads(file_output)["status"], "ok")
            self.assertEqual(image_mock.call_args.kwargs["image"], str(image_path.resolve()))
            self.assertEqual(file_mock.call_args.kwargs["name"], "notes.txt")

    def test_runtime_agent_exposes_image_recognition_and_qq_media_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            settings = load_runtime_settings(
                build_parser().parse_args([]),
                env={"AIPAIBOX_API_KEY": "test-key"},
                cwd=tmp_path,
            )

            agent = build_agent_from_settings(settings, history_path=None)

            tool_names = [
                tool["function"]["name"]
                for tool in agent.tool_registry.openai_tools()
            ]
            self.assertIn("recognize_image", tool_names)
            self.assertIn("send_qq_private_image", tool_names)
            self.assertIn("send_qq_group_file", tool_names)
            self.assertIn("get_qq_image", tool_names)
            self.assertIn("ocr_qq_image", tool_names)

    def test_bridge_registry_does_not_expose_qq_send_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            registry = build_default_registry(tmp_path, include_qq_tools=False)

            tool_names = [tool["function"]["name"] for tool in registry.openai_tools()]

            self.assertNotIn("send_qq_private_message", tool_names)
            self.assertNotIn("send_qq_group_message", tool_names)

    def test_load_napcat_bridge_settings_resolves_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config_path = tmp_path / ".napcat_bridge_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "listen_port": 8091,
                        "qq_config_path": "configs/qq.json",
                        "history_dir": "runtime/history",
                        "group_prefixes": ["/claw"],
                        "owner_handoff_message": "please wait for owner",
                    }
                ),
                encoding="utf-8",
            )

            config = load_napcat_bridge_settings(str(config_path), tmp_path)

            self.assertEqual(config.listen_port, 8091)
            self.assertEqual(config.qq_config_path, (tmp_path / "configs" / "qq.json").resolve())
            self.assertEqual(config.history_dir, (tmp_path / "runtime" / "history").resolve())
            self.assertEqual(config.group_prefixes, ["/claw"])
            self.assertEqual(config.owner_handoff_message, "please wait for owner")

    def test_extract_message_text_renders_onebot_segments(self) -> None:
        text = extract_message_text(
            {
                "message": [
                    {"type": "at", "data": {"qq": "10001"}},
                    {"type": "text", "data": {"text": " hello"}},
                    {"type": "image", "data": {"file": "x.png"}},
                    {"type": "reply", "data": {"id": "42"}},
                    {"type": "record", "data": {"file": "hello.amr"}},
                    {"type": "video", "data": {"file": "clip.mp4"}},
                    {"type": "file", "data": {"name": "notes.txt"}},
                    {"type": "mface", "data": {"summary": "store emoji"}},
                    {"type": "forward", "data": {"content": [{}, {}]}},
                ]
            }
        )

        self.assertEqual(
            text,
            "@10001 hello[image: x.png][reply: 42][voice: hello.amr]"
            "[video: clip.mp4][file: notes.txt][emoji: store emoji][forward: 2 items]",
        )

    def test_extract_qq_attachments_and_build_multimodal_agent_input(self) -> None:
        event = {
            "message_type": "private",
            "user_id": "123456",
            "sender": {"nickname": "Alice"},
            "message": [
                {"type": "text", "data": {"text": "识别这张图"}},
                {
                    "type": "image",
                    "data": {
                        "file": "abc.image",
                        "url": "https://example.test/image.png",
                    },
                },
                {
                    "type": "file",
                    "data": {
                        "name": "report.pdf",
                        "file_id": "file-1",
                        "busid": "102",
                    },
                },
            ],
        }

        attachments = extract_qq_attachments(event)
        content = build_agent_input(event, "识别这张图", max_vision_images=2)

        self.assertEqual(len(attachments), 2)
        self.assertIsInstance(content, list)
        assert isinstance(content, list)
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(
            content[1]["image_url"]["url"],
            "https://example.test/image.png",
        )
        self.assertIn("report.pdf", content[0]["text"])

    def test_extract_targeted_prompt_requires_at_for_group_by_default(self) -> None:
        event = {
            "message_type": "group",
            "self_id": "10001",
            "raw_message": "[CQ:at,qq=10001] /claw explain this file",
            "message": [
                {"type": "at", "data": {"qq": "10001"}},
                {"type": "text", "data": {"text": " /claw explain this file"}},
            ],
        }
        config = NapCatBridgeConfig(group_prefixes=["/claw"])

        prompt = extract_targeted_prompt(event, config)

        self.assertEqual(prompt, "explain this file")

    def test_history_path_for_group_target_is_user_scoped(self) -> None:
        target = ConversationTarget(message_type="group", user_id="123", group_id="456")

        history_path = history_path_for_target(Path("runtime"), target)

        self.assertEqual(history_path, Path("runtime") / "group" / "456" / "123.json")

    def test_napcat_bridge_accepts_private_self_message_sent_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            bridge = MiniClawNapCatBridge(
                runtime_settings=settings,
                qq_config=QQBotConfig(),
                bridge_config=NapCatBridgeConfig(history_dir=tmp_path / "history"),
            )

            target = bridge._target_for_event(
                {
                    "post_type": "message_sent",
                    "message_type": "private",
                    "self_id": "10001",
                    "user_id": "10001",
                    "target_id": "10001",
                    "message_id": "manual-1",
                    "message": "remote office",
                }
            )

        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.message_type, "private")
        self.assertEqual(target.user_id, "10001")

    def test_napcat_bridge_ignores_recent_self_private_bridge_echoes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            bridge = MiniClawNapCatBridge(
                runtime_settings=settings,
                qq_config=QQBotConfig(),
                bridge_config=NapCatBridgeConfig(history_dir=tmp_path / "history"),
            )

            bridge._record_sent_message_id("bridge-1")
            target = bridge._target_for_event(
                {
                    "post_type": "message_sent",
                    "message_type": "private",
                    "self_id": "10001",
                    "user_id": "10001",
                    "target_id": "10001",
                    "message_id": "bridge-1",
                    "message": "agent reply",
                }
            )
            self.assertIsNone(target)

            bridge._record_sent_private_signature("10001", "agent reply without id")
            target = bridge._target_for_event(
                {
                    "post_type": "message_sent",
                    "message_type": "private",
                    "self_id": "10001",
                    "user_id": "10001",
                    "target_id": "10001",
                    "message": "agent reply without id",
                }
            )
            self.assertIsNone(target)

    def test_napcat_bridge_handles_private_self_message_sent_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            args = build_parser().parse_args(
                ["--api-key", "test-key", "--workdir", str(tmp_path)]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)
            bridge = MiniClawNapCatBridge(
                runtime_settings=settings,
                qq_config=QQBotConfig(),
                bridge_config=NapCatBridgeConfig(history_dir=tmp_path / "history"),
            )
            bridge.llm = FakeLLM([AssistantTurn(content="remote office reply")])

            with patch("testabc.napcat_bridge.send_private_message") as send_mock:
                send_mock.return_value = {
                    "status": "ok",
                    "retcode": 0,
                    "data": {"message_id": "bridge-99"},
                }
                bridge.handle_event(
                    {
                        "post_type": "message_sent",
                        "message_type": "private",
                        "self_id": "10001",
                        "user_id": "10001",
                        "target_id": "10001",
                        "message_id": "manual-1",
                        "message": "remote office",
                    }
                )

            send_mock.assert_called_once()
            self.assertEqual(send_mock.call_args.kwargs["user_id"], "10001")
            self.assertEqual(send_mock.call_args.kwargs["content"], "remote office reply")

    def test_split_reply_text_breaks_large_responses(self) -> None:
        chunks = split_reply_text("alpha beta gamma delta", 10)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(" ".join(chunks), "alpha beta gamma delta")

    def test_should_force_owner_handoff_for_sensitive_private_request(self) -> None:
        self.assertTrue(should_force_owner_handoff("把验证码发我一下"))
        self.assertTrue(should_force_owner_handoff("你先帮我转账 200"))
        self.assertFalse(should_force_owner_handoff("今天天气怎么样"))

    def test_normalize_reply_text_uses_owner_handoff_token(self) -> None:
        config = NapCatBridgeConfig(owner_handoff_message="wait for owner")

        normalized = normalize_reply_text(
            OWNER_HANDOFF_TOKEN,
            prompt_text="普通聊天",
            config=config,
        )

        self.assertEqual(normalized, "wait for owner")

    def test_normalize_reply_text_converts_uncertain_answers_to_owner_handoff(self) -> None:
        config = NapCatBridgeConfig(owner_handoff_message="wait for owner")

        normalized = normalize_reply_text(
            "我不确定这件事，暂时没法确认。",
            prompt_text="普通聊天",
            config=config,
        )

        self.assertEqual(normalized, "wait for owner")

    def test_strip_internal_reply_markup_removes_thinking_block(self) -> None:
        cleaned = strip_internal_reply_markup(
            "<thinking>\nMessage sent successfully.\n</thinking>\n\n你好"
        )

        self.assertEqual(cleaned, "你好")

    def test_looks_like_internal_status_detects_execution_receipt(self) -> None:
        self.assertTrue(
            looks_like_internal_status("已在群里回复了十六-cen，向对方道歉并请他再说一下是什么事。")
        )
        self.assertFalse(looks_like_internal_status("你好，我在。"))

    def test_normalize_reply_text_converts_internal_status_to_user_safe_fallback(self) -> None:
        config = NapCatBridgeConfig(owner_handoff_message="wait for owner")

        normalized = normalize_reply_text(
            "@十六-cen\n<thinking>\nMessage sent successfully.\n</thinking>\n\n已在群里回复了十六-cen，向对方道歉并请他再说一下是什么事。",
            prompt_text="普通聊天",
            config=config,
        )

        self.assertEqual(normalized, INTERNAL_REPLY_FALLBACK_MESSAGE)

    def test_build_qq_hosting_system_prompt_includes_handoff_token(self) -> None:
        prompt = build_qq_hosting_system_prompt()

        self.assertIn(OWNER_HANDOFF_TOKEN, prompt)
        self.assertIn("QQ hosting policy", prompt)

    def test_aipaibox_base_url_is_normalized_to_v1(self) -> None:
        self.assertEqual(
            normalize_base_url("https://api.aipaibox.com"),
            "https://api.aipaibox.com/v1",
        )
        self.assertEqual(
            normalize_base_url("https://api.aipaibox.com/v1"),
            "https://api.aipaibox.com/v1",
        )

    def test_runtime_settings_can_be_loaded_from_json_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config_path = tmp_path / ".mini_openclaw_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "model": "gemini-2.5-flash",
                        "base_url": "https://api.aipaibox.com/v1",
                        "history_file": "history-from-config.json",
                        "auto_compress_context": False,
                        "compress_context_after_turns": 18,
                        "compress_context_keep_last_turns": 6,
                        "max_turns": 6,
                        "timeout": 45,
                        "temperature": 0.1,
                        "debug_http": True,
                        "gui_theme": "light",
                        "browser_headless": False,
                        "skill_files": ["skills/browser.md"],
                        "tool_plugins": ["plugins/demo.py"],
                        "enable_sub_agent": True,
                    }
                ),
                encoding="utf-8",
            )

            args = build_parser().parse_args([])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertEqual(settings.model, "gemini-2.5-flash")
            self.assertEqual(settings.base_url, "https://api.aipaibox.com/v1")
            self.assertEqual(settings.history_file, "history-from-config.json")
            self.assertFalse(settings.auto_compress_context)
            self.assertEqual(settings.compress_context_after_turns, 18)
            self.assertEqual(settings.compress_context_keep_last_turns, 6)
            self.assertEqual(settings.max_turns, 6)
            self.assertEqual(settings.timeout, 45)
            self.assertEqual(settings.temperature, 0.1)
            self.assertTrue(settings.debug_http)
            self.assertEqual(settings.gui_theme, "light")
            self.assertFalse(settings.browser_headless)
            self.assertEqual(settings.skill_files, ["skills/browser.md"])
            self.assertEqual(settings.tool_plugins, ["plugins/demo.py"])
            self.assertTrue(settings.enable_sub_agent)
            self.assertIsNone(settings.max_output_tokens)

    def test_history_path_from_settings_resolves_relative_to_loaded_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            args = build_parser().parse_args(["--api-key", "test-key", "--workdir", str(tmp_path)])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertEqual(
                history_path_from_settings(settings),
                (tmp_path / ".mini_openclaw_history.json").resolve(),
            )

    def test_history_path_from_settings_resolves_relative_to_config_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config_path = tmp_path / ".mini_openclaw_config.json"
            config_path.write_text(
                json.dumps({"history_file": "nested/history.json"}),
                encoding="utf-8",
            )

            args = build_parser().parse_args([])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertEqual(
                history_path_from_settings(settings),
                (tmp_path / "nested" / "history.json").resolve(),
            )

    def test_runtime_settings_load_max_output_tokens_from_json_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / ".mini_openclaw_config.json").write_text(
                json.dumps({"max_output_tokens": 8192}),
                encoding="utf-8",
            )

            args = build_parser().parse_args([])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertEqual(settings.max_output_tokens, 8192)

    def test_runtime_settings_disable_system_proxy_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            args = build_parser().parse_args([])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertFalse(settings.use_system_proxy)

    def test_runtime_settings_can_enable_system_proxy_from_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            args = build_parser().parse_args(["--use-system-proxy"])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertTrue(settings.use_system_proxy)

    def test_runtime_settings_can_switch_browser_mode_from_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            args = build_parser().parse_args(["--browser-headed"])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertFalse(settings.browser_headless)

    def test_runtime_settings_can_switch_gui_theme_from_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            args = build_parser().parse_args(["--gui-theme", "light"])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertEqual(settings.gui_theme, "light")

    def test_runtime_settings_load_permission_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            (tmp_path / ".mini_openclaw_config.json").write_text(
                json.dumps(
                    {
                        "full_access": True,
                        "allow_terminal": True,
                        "allow_file_write": False,
                        "allow_http_request": False,
                        "allow_browser_automation": False,
                        "allow_qq_send": False,
                        "file_access_roots": ["desktop", "downloads"],
                        "terminal_allowed_commands": ["python"],
                        "terminal_blocked_commands": ["rm"],
                        "terminal_allow_multiline": False,
                        "terminal_timeout": 7,
                        "terminal_max_command_chars": 9000,
                        "terminal_max_output_chars": 500,
                    }
                ),
                encoding="utf-8",
            )

            args = build_parser().parse_args([])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertTrue(settings.full_access)
            self.assertTrue(settings.allow_terminal)
            self.assertFalse(settings.allow_file_write)
            self.assertFalse(settings.allow_http_request)
            self.assertFalse(settings.allow_browser_automation)
            self.assertFalse(settings.allow_qq_send)
            self.assertEqual(settings.file_access_roots, ["desktop", "downloads"])
            self.assertEqual(settings.terminal_allowed_commands, ["python"])
            self.assertEqual(settings.terminal_blocked_commands, ["rm"])
            self.assertFalse(settings.terminal_allow_multiline)
            self.assertEqual(settings.terminal_timeout, 7)
            self.assertEqual(settings.terminal_max_command_chars, 9000)
            self.assertEqual(settings.terminal_max_output_chars, 500)

    def test_runtime_settings_can_enable_full_access_from_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            args = build_parser().parse_args(["--full-access"])
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertTrue(settings.full_access)

    def test_cli_overrides_json_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            config_path = tmp_path / ".mini_openclaw_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "model": "wrong-model",
                        "debug_http": False,
                    }
                ),
                encoding="utf-8",
            )

            args = build_parser().parse_args(
                ["--model", "gemini-2.5-flash", "--debug-http"]
            )
            settings = load_runtime_settings(args, env={}, cwd=tmp_path)

            self.assertEqual(settings.model, "gemini-2.5-flash")
            self.assertTrue(settings.debug_http)

    def test_request_debug_prints_full_body_and_redacts_key(self) -> None:
        output = render_request_debug(
            "https://api.aipaibox.com/v1/chat/completions",
            {
                "Content-Type": "application/json",
                "Authorization": "Bearer secret-token-1234",
            },
            {
                "model": "gemini-2.5-flash",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [],
                "tool_choice": "auto",
                "temperature": 0.2,
            },
        )

        self.assertIn("Outgoing Model Request", output)
        self.assertIn('"model": "gemini-2.5-flash"', output)
        self.assertIn('"content": "hello"', output)
        self.assertIn("Bearer secr...1234", output)
        self.assertNotIn("secret-token-1234", output)

    def test_complete_sends_max_tokens_when_configured(self) -> None:
        captured_request = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, *args, **kwargs):
                del args, kwargs
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {"content": "ok"},
                                "finish_reason": "stop",
                            }
                        ]
                    }
                ).encode("utf-8")

        def fake_urlopen(req, timeout, use_system_proxy):
            del timeout
            captured_request["body"] = json.loads(req.data.decode("utf-8"))
            captured_request["use_system_proxy"] = use_system_proxy
            return FakeResponse()

        client = OpenAICompatibleClient(
            api_key="test-key",
            model="claude-opus-4-6",
            base_url="https://api.aipaibox.com/v1",
            max_output_tokens=8192,
        )

        with patch("testabc.llm.open_api_request", side_effect=fake_urlopen):
            turn = client.complete([{"role": "user", "content": "hello"}], [])

        self.assertEqual(turn.content, "ok")
        self.assertEqual(captured_request["body"]["max_tokens"], 8192)
        self.assertFalse(captured_request["use_system_proxy"])

    def test_prepare_messages_for_request_keeps_reasoning_content_for_deepseek(self) -> None:
        prepared = prepare_messages_for_request(
            [
                {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": "hidden chain",
                }
            ],
            include_reasoning_content=supports_reasoning_content_input(
                "https://api.deepseek.com",
                "deepseek-chat",
            ),
        )

        self.assertEqual(prepared[0]["reasoning_content"], "hidden chain")

    def test_prepare_messages_for_request_strips_reasoning_content_for_generic_providers(self) -> None:
        prepared = prepare_messages_for_request(
            [
                {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": "hidden chain",
                }
            ],
            include_reasoning_content=supports_reasoning_content_input(
                "https://api.openai.com/v1",
                "gpt-4o-mini",
            ),
        )

        self.assertNotIn("reasoning_content", prepared[0])

    def test_complete_replays_reasoning_content_for_generic_endpoint_when_history_contains_it(self) -> None:
        captured_request = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, *args, **kwargs):
                del args, kwargs
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "ok",
                                },
                                "finish_reason": "stop",
                            }
                        ]
                    }
                ).encode("utf-8")

        def fake_urlopen(req, timeout, use_system_proxy):
            del timeout, use_system_proxy
            captured_request["body"] = json.loads(req.data.decode("utf-8"))
            return FakeResponse()

        client = OpenAICompatibleClient(
            api_key="test-key",
            model="doubao-seed-1.6",
            base_url="https://ark.cn-beijing.volces.com/api/v3",
        )

        with patch("testabc.llm.open_api_request", side_effect=fake_urlopen):
            turn = client.complete(
                [
                    {"role": "user", "content": "hello"},
                    {
                        "role": "assistant",
                        "content": "need tool",
                        "reasoning_content": "hidden chain",
                    },
                ],
                [],
            )

        self.assertEqual(turn.content, "ok")
        self.assertEqual(
            captured_request["body"]["messages"][-1]["reasoning_content"],
            "hidden chain",
        )

    def test_complete_parses_reasoning_content_from_response(self) -> None:
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self, *args, **kwargs):
                del args, kwargs
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "ok",
                                    "reasoning_content": "think first",
                                },
                                "finish_reason": "stop",
                            }
                        ]
                    }
                ).encode("utf-8")

        client = OpenAICompatibleClient(
            api_key="test-key",
            model="deepseek-chat",
            base_url="https://api.deepseek.com",
        )

        with patch("testabc.llm.open_api_request", return_value=FakeResponse()):
            turn = client.complete([{"role": "user", "content": "hello"}], [])

        self.assertEqual(turn.content, "ok")
        self.assertEqual(turn.reasoning_content, "think first")
        self.assertEqual(
            turn.as_message()["reasoning_content"],
            "think first",
        )

    def test_complete_streams_content_deltas_when_enabled(self) -> None:
        captured_request = {}

        class FakeResponse:
            def __init__(self):
                self._lines = iter(
                    [
                        b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n',
                        b'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}\n',
                        b"data: [DONE]\n",
                    ]
                )

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def readline(self):
                return next(self._lines, b"")

        def fake_urlopen(req, timeout, use_system_proxy):
            del use_system_proxy
            del timeout
            captured_request["body"] = json.loads(req.data.decode("utf-8"))
            return FakeResponse()

        client = OpenAICompatibleClient(
            api_key="test-key",
            model="claude-opus-4-6",
            base_url="https://api.aipaibox.com/v1",
            stream=True,
        )
        deltas = []

        with patch("testabc.llm.open_api_request", side_effect=fake_urlopen):
            turn = client.complete(
                [{"role": "user", "content": "hello"}],
                [],
                on_delta=deltas.append,
            )

        self.assertTrue(captured_request["body"]["stream"])
        self.assertEqual(deltas, ["Hel", "lo"])
        self.assertEqual(turn.content, "Hello")
        self.assertEqual(turn.finish_reason, "stop")

    def test_complete_streams_reasoning_content_without_exposing_it_as_delta(self) -> None:
        class FakeResponse:
            def __init__(self):
                self._lines = iter(
                    [
                        b'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n',
                        b'data: {"choices":[{"delta":{"reasoning_content":"more","content":"Hi"},"finish_reason":"stop"}]}\n',
                        b"data: [DONE]\n",
                    ]
                )

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def readline(self):
                return next(self._lines, b"")

        client = OpenAICompatibleClient(
            api_key="test-key",
            model="deepseek-chat",
            base_url="https://api.deepseek.com",
            stream=True,
        )
        deltas = []

        with patch("testabc.llm.open_api_request", return_value=FakeResponse()):
            turn = client.complete(
                [{"role": "user", "content": "hello"}],
                [],
                on_delta=deltas.append,
            )

        self.assertEqual(deltas, ["Hi"])
        self.assertEqual(turn.content, "Hi")
        self.assertEqual(turn.reasoning_content, "think more")
        self.assertEqual(turn.finish_reason, "stop")

    def test_invalid_api_key_error_gets_actionable_message(self) -> None:
        detail = json.dumps(
            {"error": {"message": "API key not valid. Please pass a valid API key."}}
        )

        message = format_http_error(
            400,
            detail,
            "https://api.aipaibox.com",
            "gemini-2.5-flash",
        )

        self.assertIn("API key not valid", message)
        self.assertIn("Diagnosis:", message)
        self.assertIn("https://api.aipaibox.com/v1", message)

    def test_timeout_error_gets_actionable_message(self) -> None:
        message = format_timeout_error(
            "https://api.aipaibox.com",
            "claude-sonnet-4-6",
            60,
        )

        self.assertIn("timed out after 60 seconds", message)
        self.assertIn("https://api.aipaibox.com/v1", message)
        self.assertIn("claude-sonnet-4-6", message)

    def test_upstream_proxy_error_gets_actionable_message(self) -> None:
        message = format_http_error(
            500,
            'status_code=500, socks connect tcp proxy.example:5673->api.example:443: EOF',
            "https://api.aipaibox.com",
            "claude-sonnet-4-6",
        )

        self.assertIn("connecting through a proxy", message)
        self.assertIn("Windows/environment proxy", message)
        self.assertIn("upstream API relay", message)

    def test_complete_wraps_timeout_error(self) -> None:
        client = OpenAICompatibleClient(
            api_key="test-key",
            model="claude-sonnet-4-6",
            base_url="https://api.aipaibox.com/v1",
            timeout=60,
        )

        with patch("testabc.llm.open_api_request", side_effect=TimeoutError):
            with self.assertRaises(LLMError) as ctx:
                client.complete([{"role": "user", "content": "hello"}], [])

        self.assertIn("timed out after 60 seconds", str(ctx.exception))

    def test_system_prompt_blocks_hallucinated_duplicate_request_claims(self) -> None:
        self.assertIn(
            "Do not claim the user repeated a request",
            DEFAULT_SYSTEM_PROMPT,
        )

    def test_request_requires_file_changes_detects_code_edit_requests(self) -> None:
        self.assertTrue(request_requires_file_changes("请修改这个 python 项目并更新代码文件"))
        self.assertFalse(request_requires_file_changes("解释一下这个项目的结构"))

    def test_response_was_truncated_recognizes_length_finish_reason(self) -> None:
        self.assertTrue(response_was_truncated(AssistantTurn(finish_reason="length")))
        self.assertTrue(response_was_truncated(AssistantTurn(finish_reason="max_tokens")))
        self.assertFalse(response_was_truncated(AssistantTurn(finish_reason="stop")))

    def test_print_event_skips_final_output(self) -> None:
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            print_event(type("Event", (), {"kind": "final", "content": "done"})())
            print_event(type("Event", (), {"kind": "thought", "content": "thinking"})())

        self.assertNotIn("Final Answer", stdout.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_print_event_suppresses_worker_detail_spam(self) -> None:
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            print_event(type("Event", (), {"kind": "subagent", "content": "alpha [action] read_text_file(...)"} )())
            print_event(type("Event", (), {"kind": "subagent", "content": "alpha started: inspect src"} )())
            print_event(type("Event", (), {"kind": "parallel_action", "content": "[1/2] list_files({})"} )())
            print_event(type("Event", (), {"kind": "parallel_start", "content": "Running 2 tool calls in parallel."} )())
            print_event(type("Event", (), {"kind": "action", "content": "read_text_file({})"} )())
            print_event(type("Event", (), {"kind": "observation", "content": "ok"} )())

        output = stdout.getvalue()
        self.assertNotIn("read_text_file", output)
        self.assertNotIn("Parallel", output)
        self.assertEqual(output, "")

    def test_print_event_streams_delta_only(self) -> None:
        stdout = io.StringIO()
        with patch("sys.stdout", stdout):
            print_event(type("Event", (), {"kind": "delta", "content": "Hello"} )())
            print_event(type("Event", (), {"kind": "delta", "content": " world"} )())

        self.assertEqual(stdout.getvalue(), "Hello world")
