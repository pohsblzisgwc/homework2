from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from .agent import AgentConfig, DEFAULT_SYSTEM_PROMPT, MiniOpenClawAgent
from .llm import LLMClient
from .tools import ToolRegistry


DEFAULT_SUB_AGENT_MAX_TURNS = 4
MAX_SUB_AGENT_TURNS = 12
DEFAULT_SUB_AGENT_PARALLELISM = 3
MAX_SUB_AGENT_PARALLELISM = 8

SUB_AGENT_SYSTEM_PROMPT = """
You are Mini OpenClaw Worker, a delegated subordinate agent.
Solve the assigned task directly with the provided tools and permissions.
Stay grounded in tool output and local observations. Report concrete results and file paths when relevant.
""".strip()


@dataclass(frozen=True)
class SubAgentTaskSpec:
    task: str
    focus_paths: tuple[str, ...]
    max_turns: int
    label: str


def register_sub_agent_tool(
    registry: ToolRegistry,
    *,
    llm_factory: Callable[[], LLMClient],
    registry_factory: Callable[[int], ToolRegistry],
    default_max_turns: int = DEFAULT_SUB_AGENT_MAX_TURNS,
    default_parallelism: int = DEFAULT_SUB_AGENT_PARALLELISM,
    current_depth: int = 0,
) -> list[str]:
    @registry.register(
        name="delegate_file_analysis",
        description=(
            "Delegate a bounded local workspace task to a subordinate agent. "
            "The child agent inherits the current tool permissions and should return grounded results. "
            "Use this for targeted analysis or implementation subtasks."
        ),
        parallel_safe=True,
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Concrete delegated task for the sub-agent.",
                },
                "focus_paths": {
                    "type": "array",
                    "description": "Optional workspace paths the sub-agent should prioritize.",
                    "items": {"type": "string"},
                    "default": [],
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Optional reasoning-turn cap for the sub-agent.",
                    "default": default_max_turns,
                },
                "label": {
                    "type": "string",
                    "description": "Optional short label shown in progress output.",
                },
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    )
    def delegate_file_analysis(
        task: str,
        focus_paths: list[str] | None = None,
        max_turns: int = default_max_turns,
        label: str | None = None,
    ) -> dict[str, Any]:
        spec = build_task_spec(
            registry,
            task=task,
            focus_paths=focus_paths,
            max_turns=max_turns,
            label=label or f"worker-{current_depth + 1}",
        )
        return run_sub_agent_task(
            spec,
            registry=registry,
            llm_factory=llm_factory,
            registry_factory=registry_factory,
            child_depth=current_depth + 1,
        )

    @registry.register(
        name="delegate_agent_task",
        description=(
            "Delegate a bounded task to a subordinate agent with the same current permissions and tools. "
            "Use this for implementation, verification, or focused research subtasks."
        ),
        parallel_safe=True,
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Concrete delegated task for the sub-agent.",
                },
                "focus_paths": {
                    "type": "array",
                    "description": "Optional workspace paths the sub-agent should prioritize.",
                    "items": {"type": "string"},
                    "default": [],
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Optional reasoning-turn cap for the sub-agent.",
                    "default": default_max_turns,
                },
                "label": {
                    "type": "string",
                    "description": "Optional short label shown in progress output.",
                },
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    )
    def delegate_agent_task(
        task: str,
        focus_paths: list[str] | None = None,
        max_turns: int = default_max_turns,
        label: str | None = None,
    ) -> dict[str, Any]:
        spec = build_task_spec(
            registry,
            task=task,
            focus_paths=focus_paths,
            max_turns=max_turns,
            label=label or f"worker-{current_depth + 1}",
        )
        return run_sub_agent_task(
            spec,
            registry=registry,
            llm_factory=llm_factory,
            registry_factory=registry_factory,
            child_depth=current_depth + 1,
        )

    @registry.register(
        name="delegate_parallel_tasks",
        description=(
            "Delegate multiple bounded tasks to subordinate agents in parallel. "
            "Each child agent inherits the current permissions and reports progress while running."
        ),
        parallel_safe=True,
        parameters={
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "task": {"type": "string"},
                            "focus_paths": {
                                "type": "array",
                                "items": {"type": "string"},
                                "default": [],
                            },
                            "max_turns": {
                                "type": "integer",
                                "default": default_max_turns,
                            },
                            "label": {"type": "string"},
                        },
                        "required": ["task"],
                        "additionalProperties": False,
                    },
                },
                "max_parallel": {
                    "type": "integer",
                    "description": "Maximum number of subordinate agents to run at once.",
                    "default": default_parallelism,
                },
            },
            "required": ["tasks"],
            "additionalProperties": False,
        },
    )
    def delegate_parallel_tasks(
        tasks: list[dict[str, Any]],
        max_parallel: int = default_parallelism,
    ) -> dict[str, Any]:
        normalized_tasks = [
            build_task_spec(
                registry,
                task=item.get("task", ""),
                focus_paths=item.get("focus_paths"),
                max_turns=item.get("max_turns", default_max_turns),
                label=item.get("label") or f"worker-{index + 1}",
            )
            for index, item in enumerate(tasks)
        ]
        worker_count = normalize_parallelism(max_parallel, default_parallelism)
        registry.emit_event(
            "parallel_start",
            f"Launching {len(normalized_tasks)} delegated worker(s) with max_parallel={worker_count}.",
        )

        results_by_label: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(
            max_workers=min(worker_count, len(normalized_tasks)),
            thread_name_prefix="mini-openclaw-subagent",
        ) as executor:
            future_map = {
                executor.submit(
                    run_sub_agent_task,
                    spec,
                    registry=registry,
                    llm_factory=llm_factory,
                    registry_factory=registry_factory,
                    child_depth=current_depth + 1,
                ): spec
                for spec in normalized_tasks
            }
            for future in as_completed(future_map):
                spec = future_map[future]
                results_by_label[spec.label] = future.result()

        ordered_results = [results_by_label[spec.label] for spec in normalized_tasks]
        return {
            "count": len(ordered_results),
            "max_parallel": worker_count,
            "results": ordered_results,
        }

    return [
        "delegate_file_analysis",
        "delegate_agent_task",
        "delegate_parallel_tasks",
    ]


def run_sub_agent_task(
    spec: SubAgentTaskSpec,
    *,
    registry: ToolRegistry,
    llm_factory: Callable[[], LLMClient],
    registry_factory: Callable[[int], ToolRegistry],
    child_depth: int,
) -> dict[str, Any]:
    registry.emit_event(
        "subagent",
        f"{spec.label} started: {spec.task}",
    )
    child_registry = registry_factory(child_depth)
    sub_agent = MiniOpenClawAgent(
        llm_client=llm_factory(),
        tool_registry=child_registry,
        config=AgentConfig(
            max_turns=spec.max_turns,
            history_path=None,
            system_prompt=build_sub_agent_system_prompt(),
        ),
        event_handler=build_sub_agent_event_handler(registry, spec.label),
    )
    result = sub_agent.run(build_sub_agent_prompt(spec.task, spec.focus_paths))
    registry.emit_event(
        "subagent",
        f"{spec.label} finished: {result.final_answer}",
    )
    return {
        "label": spec.label,
        "task": spec.task,
        "focus_paths": list(spec.focus_paths),
        "turns_used": result.turns_used,
        "final_answer": result.final_answer,
        "completed_tools": extract_completed_tool_names(result.messages),
        "file_write_completed": sub_agent_wrote_files(result.messages),
        "events": serialize_sub_agent_events(result.events),
    }


def build_task_spec(
    registry: ToolRegistry,
    *,
    task: str,
    focus_paths: Sequence[str] | None,
    max_turns: int,
    label: str,
) -> SubAgentTaskSpec:
    normalized_task = str(task).strip()
    if not normalized_task:
        raise ValueError("Sub-agent task cannot be empty.")

    normalized_focus_paths: list[str] = []
    for raw_path in focus_paths or []:
        resolved = registry.resolve_path(raw_path)
        normalized_focus_paths.append(registry.display_path(resolved))

    bounded_turns = normalize_sub_agent_turns(max_turns, DEFAULT_SUB_AGENT_MAX_TURNS)
    normalized_label = str(label or "worker").strip() or "worker"
    return SubAgentTaskSpec(
        task=normalized_task,
        focus_paths=tuple(normalized_focus_paths),
        max_turns=bounded_turns,
        label=normalized_label,
    )


def normalize_sub_agent_turns(value: int, default_max_turns: int) -> int:
    try:
        turns = int(value)
    except (TypeError, ValueError):
        turns = default_max_turns
    if turns <= 0:
        raise ValueError("Sub-agent max_turns must be greater than zero.")
    return min(turns, MAX_SUB_AGENT_TURNS)


def normalize_parallelism(value: int, default_parallelism: int) -> int:
    try:
        parallelism = int(value)
    except (TypeError, ValueError):
        parallelism = default_parallelism
    if parallelism <= 0:
        raise ValueError("max_parallel must be greater than zero.")
    return min(parallelism, MAX_SUB_AGENT_PARALLELISM)


def build_sub_agent_system_prompt() -> str:
    return f"{DEFAULT_SYSTEM_PROMPT}\n\n{SUB_AGENT_SYSTEM_PROMPT}".strip()


def build_sub_agent_prompt(task: str, focus_paths: Sequence[str]) -> str:
    prompt = [task]
    if focus_paths:
        prompt.append("Prioritize these paths or files:")
        prompt.extend(f"- {path}" for path in focus_paths)
    prompt.append("Return grounded progress and a concrete result.")
    return "\n".join(prompt)


def build_sub_agent_event_handler(
    registry: ToolRegistry,
    label: str,
) -> Callable[[Any], None]:
    def handle(event: Any) -> None:
        kind = str(getattr(event, "kind", "")).strip().lower()
        content = str(getattr(event, "content", "")).strip()
        if not kind or not content or kind == "delta":
            return
        registry.emit_event(
            "subagent",
            f"{label} [{kind}] {truncate_text(content)}",
        )

    return handle


def serialize_sub_agent_events(events: Sequence[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for event in events:
        kind = getattr(event, "kind", "")
        content = str(getattr(event, "content", "")).strip()
        if not kind or kind == "delta" or not content:
            continue
        serialized.append({"kind": kind, "content": truncate_text(content, max_chars=800)})
    return serialized


def truncate_text(text: str, *, max_chars: int = 240) -> str:
    normalized = str(text or "").strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "..."


def extract_completed_tool_names(messages: Sequence[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for message in messages:
        if str(message.get("role", "")).strip().lower() != "tool":
            continue
        name = str(message.get("name", "")).strip()
        if name:
            names.append(name)
    return names


def sub_agent_wrote_files(messages: Sequence[dict[str, Any]]) -> bool:
    write_tools = {
        "write_text_file",
        "replace_in_file",
        "insert_at_line",
        "apply_unified_diff",
        "delete_lines",
        "run_python_code",
    }
    return any(name in write_tools for name in extract_completed_tool_names(messages))
