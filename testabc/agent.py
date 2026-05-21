from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .gui_helpers import build_conversation_turns, render_message_content_for_text
from .history import load_history, save_history
from .llm import AssistantTurn, LLMClient
from .tools import ToolExecutionError, ToolRegistry


DEFAULT_SYSTEM_PROMPT = """
You are Mini OpenClaw, a local task-solving agent.
Decide whether to answer directly or call tools.
When using tools, provide a short visible thought before the action.
Use only the provided tools and stay grounded in their observations.
If the user asks for code changes, file edits, creating files, or implementing features in a local project, you must inspect relevant files and make the actual file changes with tools before giving the final answer.
Do not end with a proposal, promise, or plan when the user asked for concrete local changes.
Do not claim the user repeated a request unless the provided conversation or tool output explicitly shows that duplication.
For complex website workflows, dynamic pages, login-gated content, or search tasks that depend on real page behavior, prefer browser automation tools over simple HTTP requests when those browser tools are available.
Browser automation runs in the background by default. The headless setting only controls whether the browser has a visible UI; headed browser sessions keep a normal clickable window but remain automation surfaces that should not require user interaction. If a headless browser session is blocked by a captcha or anti-bot challenge, close it and retry in headed mode so the page can render in a normal visible browser window. When using browser tools, retrieve the page content with browser_open, browser_navigate, browser_snapshot, browser_find_elements, or browser_execute_script and summarize the gathered content yourself. Do not ask the user to look at the browser window, copy text from it, or report what they see there.
Stop when you can provide a final answer for the user.
""".strip()

WRITE_REQUIRED_SYSTEM_MESSAGE = """
The user asked for concrete local file changes.
You must inspect relevant files and use the available tools to make actual edits before returning the final answer.
Do not return a plan, promise, or "I will implement this" style response.
Only finish after at least one file write has been completed.
""".strip()

TRUNCATED_RESPONSE_SYSTEM_MESSAGE = """
Your previous response was cut off by the output length limit.
Continue from exactly where you left off instead of restarting or summarizing.
If the user asked for local code or file changes, continue the actual implementation and use tools as needed.
Only return a final answer when the response is complete.
""".strip()

CONTEXT_COMPRESSION_SUMMARY_PROMPT = """
You compress older conversation history for a task-solving coding agent.
Summarize only the durable facts needed to continue the work.
Preserve:
- user goals and requests
- decisions and constraints
- important file paths, commands, errors, and tool findings
- unfinished work and open questions
- any facts the assistant should avoid repeating or undoing

Do not include filler, greetings, or stylistic wording.
Do not invent facts.
Return concise bullet points only.
""".strip()

COMPRESSED_HISTORY_SYSTEM_MESSAGE_PREFIX = "Compressed conversation context:\n"
MAX_COMPRESSED_HISTORY_CHARS = 6000
MAX_SUMMARY_SOURCE_CHARS = 12000
MAX_PARALLEL_TOOL_CALLS = 4

Message = dict[str, Any]


@dataclass
class AgentConfig:
    max_turns: int = 8
    history_path: Optional[Path] = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    auto_compress_context: bool = True
    compress_context_after_turns: int = 24
    compress_context_keep_last_turns: int = 8


@dataclass
class AgentEvent:
    kind: str
    content: str


@dataclass
class AgentRunResult:
    final_answer: str
    turns_used: int
    events: list[AgentEvent] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)


class MiniOpenClawAgent:
    def __init__(
        self,
        *,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        config: Optional[AgentConfig] = None,
        event_handler: Optional[Callable[[AgentEvent], None]] = None,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.config = config or AgentConfig()
        self.event_handler = event_handler
        self.messages = self._load_messages()
        self._stop_event = threading.Event()
        self._event_lock = threading.Lock()
        self._hard_stop_requested = False

    def run(self, user_input: Any) -> AgentRunResult:
        self.reset_stop()
        self._hard_stop_requested = False
        self._prune_incomplete_trailing_messages()
        self._compress_history_if_needed()
        events: list[AgentEvent] = []
        self.tool_registry.set_event_handler(
            lambda kind, content: self._record_event(events, kind, content)
        )
        user_input_text = render_message_content_for_text(user_input)
        requires_file_changes = request_requires_file_changes(user_input_text)
        file_write_completed = False
        try:
            self.messages.append({"role": "user", "content": user_input})
            self._persist_history()

            for turn_number in range(1, self.config.max_turns + 1):
                if self.stop_requested:
                    return self._stopped_result(turn_number - 1, events)

                assistant_turn = self.llm_client.complete(
                    self.messages,
                    self.tool_registry.openai_tools(),
                    on_delta=lambda chunk: self._record_event(events, "delta", chunk),
                )
                self.messages.append(assistant_turn.as_message())
                self._persist_history()

                if self.stop_requested:
                    return self._stopped_result(turn_number, events)

                if assistant_turn.tool_calls and assistant_turn.content:
                    self._record_event(events, "thought", assistant_turn.content.strip())

                if assistant_turn.tool_calls:
                    completed_tools, delegated_file_write_completed, stopped = self._execute_tool_calls(
                        assistant_turn,
                        events,
                    )
                    if stopped:
                        return self._stopped_result(turn_number, events)
                    write_tools = {
                        "write_text_file", "replace_in_file", "insert_at_line",
                        "apply_unified_diff", "delete_lines", "run_python_code",
                    }
                    if delegated_file_write_completed or write_tools & set(completed_tools):
                        file_write_completed = True
                    continue

                if response_was_truncated(assistant_turn):
                    if assistant_turn.content.strip():
                        self._record_event(events, "thought", assistant_turn.content.strip())
                    self.messages.append(
                        {
                            "role": "system",
                            "content": TRUNCATED_RESPONSE_SYSTEM_MESSAGE,
                        }
                    )
                    self._persist_history()
                    continue

                final_answer = assistant_turn.content.strip()
                if final_answer:
                    if requires_file_changes and not file_write_completed:
                        self.messages.append(
                            {
                                "role": "system",
                                "content": WRITE_REQUIRED_SYSTEM_MESSAGE,
                            }
                        )
                        self._persist_history()
                        continue
                    self._record_event(events, "final", final_answer)
                    self._persist_history()
                    return AgentRunResult(
                        final_answer=final_answer,
                        turns_used=turn_number,
                        events=events,
                        messages=list(self.messages),
                    )

            final_answer = (
                "Stopped after reaching the maximum number of reasoning turns without a final answer."
            )
            self._record_event(events, "final", final_answer)
            self._persist_history()
            return AgentRunResult(
                final_answer=final_answer,
                turns_used=self.config.max_turns,
                events=events,
                messages=list(self.messages),
            )
        finally:
            self.tool_registry.set_event_handler(None)

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def request_stop(self) -> None:
        self._stop_event.set()

    def request_hard_stop(self) -> None:
        self._hard_stop_requested = True
        self._stop_event.set()

    def reset_stop(self) -> None:
        self._stop_event.clear()

    def _execute_tool_calls(
        self,
        assistant_turn: AssistantTurn,
        events: list[AgentEvent],
    ) -> tuple[list[str], bool, bool]:
        if self._should_parallelize_tool_calls(assistant_turn):
            return self._execute_tool_calls_in_parallel(assistant_turn, events)

        completed_tools: list[str] = []
        file_write_completed = False
        for tool_call in assistant_turn.tool_calls:
            action_text = f"{tool_call.name}({json.dumps(tool_call.arguments, ensure_ascii=False)})"
            self._record_event(events, "action", action_text)

            if self.stop_requested:
                return completed_tools, file_write_completed, True

            observation, succeeded, tool_wrote_files = self._run_tool_call(
                tool_call.name,
                tool_call.arguments,
            )
            if succeeded:
                completed_tools.append(tool_call.name)
            if tool_wrote_files:
                file_write_completed = True

            self._record_event(events, "observation", observation)
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.name,
                    "content": observation,
                }
            )
            self._persist_history()
        return completed_tools, file_write_completed, False

    def _should_parallelize_tool_calls(self, assistant_turn: AssistantTurn) -> bool:
        tool_calls = assistant_turn.tool_calls
        return len(tool_calls) > 1 and all(
            self.tool_registry.is_parallel_safe(tool_call.name)
            for tool_call in tool_calls
        )

    def _execute_tool_calls_in_parallel(
        self,
        assistant_turn: AssistantTurn,
        events: list[AgentEvent],
    ) -> tuple[list[str], bool, bool]:
        tool_calls = list(assistant_turn.tool_calls)
        self._record_event(
            events,
            "parallel_start",
            f"Running {len(tool_calls)} tool calls in parallel.",
        )
        results_by_id: dict[str, tuple[str, bool, str, bool]] = {}
        with ThreadPoolExecutor(
            max_workers=min(len(tool_calls), MAX_PARALLEL_TOOL_CALLS),
            thread_name_prefix="mini-openclaw-tools",
        ) as executor:
            future_map = {}
            for index, tool_call in enumerate(tool_calls, start=1):
                action_text = f"{tool_call.name}({json.dumps(tool_call.arguments, ensure_ascii=False)})"
                self._record_event(
                    events,
                    "parallel_action",
                    f"[{index}/{len(tool_calls)}] {action_text}",
                )
                future_map[
                    executor.submit(self._run_tool_call, tool_call.name, tool_call.arguments)
                ] = (index, tool_call, action_text)

            for future in as_completed(future_map):
                index, tool_call, _action_text = future_map[future]
                observation, succeeded, tool_wrote_files = future.result()
                results_by_id[tool_call.id] = (
                    observation,
                    succeeded,
                    tool_call.name,
                    tool_wrote_files,
                )
                self._record_event(
                    events,
                    "parallel_observation",
                    f"[{index}/{len(tool_calls)}] {tool_call.name}: "
                    f"{truncate_event_text(observation)}",
                )

        completed_tools: list[str] = []
        file_write_completed = False
        for tool_call in tool_calls:
            observation, succeeded, tool_name, tool_wrote_files = results_by_id[tool_call.id]
            if succeeded:
                completed_tools.append(tool_name)
            if tool_wrote_files:
                file_write_completed = True
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_name,
                    "content": observation,
                }
            )
            self._persist_history()

        return completed_tools, file_write_completed, self.stop_requested

    def _run_tool_call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool, bool]:
        try:
            observation = self.tool_registry.run(name, arguments)
        except ToolExecutionError as exc:
            return f"Tool error: {exc}", False, False
        return observation, True, tool_result_indicates_file_write(name, observation)

    def _stopped_result(
        self,
        turns_used: int,
        events: list[AgentEvent],
    ) -> AgentRunResult:
        final_answer = "Task stopped by user."
        self._record_event(events, "final", final_answer)
        self._persist_history()
        return AgentRunResult(
            final_answer=final_answer,
            turns_used=turns_used,
            events=events,
            messages=list(self.messages),
        )

    def _record_event(self, events: list[AgentEvent], kind: str, content: str) -> None:
        event = AgentEvent(kind=kind, content=content)
        with self._event_lock:
            events.append(event)
            if self.event_handler is not None:
                self.event_handler(event)

    def _load_messages(self) -> list[Message]:
        history_path = self.config.history_path
        if history_path is None:
            return [self._system_message()]

        messages = load_history(history_path)
        if not messages:
            return [self._system_message()]
        if messages[0].get("role") != "system":
            messages.insert(0, self._system_message())
        return messages

    def _persist_history(self) -> None:
        if self._hard_stop_requested:
            return
        history_path = self.config.history_path
        if history_path is not None:
            save_history(history_path, self.messages)

    def _compress_history_if_needed(self) -> None:
        if not self.config.auto_compress_context:
            return

        compress_after_turns = max(1, int(self.config.compress_context_after_turns))
        keep_last_turns = max(1, int(self.config.compress_context_keep_last_turns))
        conversation_messages = self._conversation_messages_without_summary()
        turns = build_conversation_turns(conversation_messages)
        if len(turns) <= compress_after_turns or len(turns) <= keep_last_turns:
            return

        preserve_from_index = turns[-keep_last_turns].start_index
        turns_to_summarize = turns[:-keep_last_turns]
        if not turns_to_summarize:
            return

        existing_summary = self._existing_compressed_history_summary()
        compressed_summary = self._generate_compressed_history_summary(
            existing_summary=existing_summary,
            turns=turns_to_summarize,
        )
        if not compressed_summary:
            return

        rebuilt_messages = [self.messages[0]]
        rebuilt_messages.append(
            {
                "role": "system",
                "content": COMPRESSED_HISTORY_SYSTEM_MESSAGE_PREFIX + compressed_summary,
            }
        )
        rebuilt_messages.extend(conversation_messages[preserve_from_index:])
        self.messages = rebuilt_messages
        self._persist_history()

    def _conversation_messages_without_summary(self) -> list[Message]:
        result: list[Message] = []
        for message in self.messages[1:]:
            if self._is_compressed_history_message(message):
                continue
            result.append(message)
        return result

    def _existing_compressed_history_summary(self) -> str:
        for message in self.messages[1:]:
            if not self._is_compressed_history_message(message):
                continue
            content = str(message.get("content") or "")
            return content[len(COMPRESSED_HISTORY_SYSTEM_MESSAGE_PREFIX) :].strip()
        return ""

    def _is_compressed_history_message(self, message: Message) -> bool:
        if self._message_role(message) != "system":
            return False
        return str(message.get("content") or "").startswith(
            COMPRESSED_HISTORY_SYSTEM_MESSAGE_PREFIX
        )

    def _generate_compressed_history_summary(
        self,
        *,
        existing_summary: str,
        turns: list[Any],
    ) -> str:
        summary_source = self._build_compression_source(existing_summary=existing_summary, turns=turns)
        if not summary_source:
            return ""

        try:
            summary_turn = self.llm_client.complete(
                [
                    {"role": "system", "content": CONTEXT_COMPRESSION_SUMMARY_PROMPT},
                    {"role": "user", "content": summary_source},
                ],
                [],
            )
            summary_text = str(summary_turn.content or "").strip()
        except Exception:
            summary_text = ""

        if not summary_text:
            summary_text = self._fallback_compressed_history_summary(existing_summary, turns)

        if len(summary_text) > MAX_COMPRESSED_HISTORY_CHARS:
            summary_text = summary_text[: MAX_COMPRESSED_HISTORY_CHARS - 3].rstrip() + "..."
        return summary_text.strip()

    def _build_compression_source(self, *, existing_summary: str, turns: list[Any]) -> str:
        sections: list[str] = []
        if existing_summary:
            sections.append("Existing compressed summary:")
            sections.append(existing_summary)
        sections.append("Older conversation turns to merge:")
        for index, turn in enumerate(turns, start=1):
            sections.append(self._render_turn_for_compression(turn, turn_number=index))
        source = "\n\n".join(section for section in sections if section.strip()).strip()
        if len(source) > MAX_SUMMARY_SOURCE_CHARS:
            return source[: MAX_SUMMARY_SOURCE_CHARS - 3].rstrip() + "..."
        return source

    def _fallback_compressed_history_summary(self, existing_summary: str, turns: list[Any]) -> str:
        lines: list[str] = []
        if existing_summary:
            lines.append(existing_summary)
        for turn in turns:
            user_text = truncate_event_text(turn.user_text, max_chars=280)
            lines.append(f"- User: {user_text}")
            assistant_text = truncate_event_text(turn.assistant_text, max_chars=320)
            if assistant_text:
                lines.append(f"  Assistant: {assistant_text}")
        return "\n".join(lines)

    def _render_turn_for_compression(self, turn: Any, *, turn_number: int) -> str:
        lines = [f"Turn {turn_number}"]
        user_text = str(turn.user_text or "").strip()
        if user_text:
            lines.append(f"User: {truncate_event_text(user_text, max_chars=800)}")

        for message in turn.messages[1:]:
            role = self._message_role(message)
            content = render_message_content_for_text(message.get("content"))
            if role == "assistant":
                if message.get("tool_calls") and content:
                    lines.append(f"Thought: {truncate_event_text(content, max_chars=600)}")
                elif content:
                    lines.append(f"Assistant: {truncate_event_text(content, max_chars=900)}")
            elif role == "tool" and content:
                tool_name = str(message.get("name") or "tool").strip() or "tool"
                lines.append(
                    f"Tool {tool_name}: {truncate_event_text(content, max_chars=500)}"
                )
        return "\n".join(lines)

    def _prune_incomplete_trailing_messages(self) -> None:
        had_internal_system_tail = False
        while len(self.messages) > 1 and self._is_internal_system_message(self.messages[-1]):
            self.messages.pop()
            had_internal_system_tail = True

        if len(self.messages) <= 1:
            return

        tail = self.messages[-1]
        if (
            had_internal_system_tail
            or self._message_role(tail) == "user"
            or self._message_role(tail) == "tool"
            or self._is_assistant_tool_call_message(tail)
        ):
            last_user_index = self._find_last_user_index()
            if last_user_index is not None:
                del self.messages[last_user_index:]

    def _is_internal_system_message(self, message: Message) -> bool:
        return (
            self._message_role(message) == "system"
            and str(message.get("content") or "").strip()
            in {TRUNCATED_RESPONSE_SYSTEM_MESSAGE, WRITE_REQUIRED_SYSTEM_MESSAGE}
        )

    def _is_assistant_tool_call_message(self, message: Message) -> bool:
        return self._message_role(message) == "assistant" and bool(message.get("tool_calls"))

    def _message_role(self, message: Message) -> str:
        return str(message.get("role", "")).strip().lower()

    def _find_last_user_index(self) -> int | None:
        for index in range(len(self.messages) - 1, -1, -1):
            if self._message_role(self.messages[index]) == "user":
                return index
        return None

    def _system_message(self) -> Message:
        return {"role": "system", "content": self.config.system_prompt}


def request_requires_file_changes(user_input: str) -> bool:
    normalized = user_input.lower()
    change_keywords = (
        "write",
        "create",
        "modify",
        "edit",
        "update",
        "fix",
        "implement",
        "rewrite",
        "refactor",
        "upgrade",
        "generate",
        "patch",
        "save",
        "编写",
        "写",
        "创建",
        "修改",
        "更新",
        "修复",
        "实现",
        "重写",
        "重构",
        "升级",
        "生成",
        "补全",
        "完善",
        "改造",
        "新增",
        "添加",
    )
    target_keywords = (
        "file",
        "code",
        "project",
        "script",
        "module",
        "class",
        "function",
        "game",
        ".py",
        ".json",
        ".md",
        ".txt",
        "文件",
        "代码",
        "项目",
        "脚本",
        "模块",
        "类",
        "函数",
        "游戏",
        "版本",
        "程序",
    )
    return any(keyword in normalized for keyword in change_keywords) and any(
        keyword in normalized for keyword in target_keywords
    )


def response_was_truncated(assistant_turn: AssistantTurn) -> bool:
    return assistant_turn.finish_reason.lower() in {"length", "max_tokens"}


def truncate_event_text(text: str, *, max_chars: int = 280) -> str:
    normalized = str(text or "").strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "..."


def tool_result_indicates_file_write(name: str, observation: str) -> bool:
    if name in {
        "write_text_file",
        "replace_in_file",
        "insert_at_line",
        "apply_unified_diff",
        "delete_lines",
        "run_python_code",
    }:
        return True
    if name not in {"delegate_file_analysis", "delegate_agent_task", "delegate_parallel_tasks"}:
        return False
    try:
        payload = json.loads(observation)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    if isinstance(payload, dict):
        if bool(payload.get("file_write_completed")):
            return True
        if isinstance(payload.get("results"), list):
            return any(
                isinstance(item, dict) and bool(item.get("file_write_completed"))
                for item in payload["results"]
            )
    return False
