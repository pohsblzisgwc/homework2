from __future__ import annotations

import hashlib
import importlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Sequence


ENTRYPOINT_NAMES = (
    "register_tools",
    "register_tool_plugin",
    "setup_plugin",
)


def load_tool_plugins(registry: Any, plugin_specs: Sequence[str]) -> list[str]:
    loaded_tools: list[str] = []
    for raw_spec in plugin_specs:
        spec = str(raw_spec).strip()
        if not spec:
            continue

        before = set(getattr(registry, "_tools", {}).keys())
        module = import_tool_plugin(spec, registry.workspace)
        entrypoint = resolve_plugin_entrypoint(module, spec)
        entrypoint(registry)
        after = set(getattr(registry, "_tools", {}).keys())
        new_tools = sorted(after - before)
        if not new_tools:
            raise ValueError(f"Tool plugin '{spec}' did not register any tools.")
        loaded_tools.extend(new_tools)
    return loaded_tools


def import_tool_plugin(spec: str, workspace: Path) -> ModuleType:
    plugin_path = resolve_plugin_path(spec, workspace)
    if plugin_path is not None:
        return import_plugin_from_path(plugin_path)

    try:
        return importlib.import_module(spec)
    except ImportError as exc:
        raise ImportError(
            f"Could not import tool plugin module '{spec}'."
        ) from exc


def resolve_plugin_entrypoint(module: ModuleType, spec: str) -> Callable[[Any], Any]:
    for name in ENTRYPOINT_NAMES:
        candidate = getattr(module, name, None)
        if callable(candidate):
            return candidate
    raise ValueError(
        f"Tool plugin '{spec}' must define one of: {', '.join(ENTRYPOINT_NAMES)}."
    )


def resolve_plugin_path(spec: str, workspace: Path) -> Path | None:
    candidate = Path(spec).expanduser()
    looks_like_path = candidate.is_absolute() or any(sep in spec for sep in ("/", "\\"))
    looks_like_python_file = candidate.suffix.lower() == ".py"

    if not candidate.is_absolute():
        candidate = (workspace / candidate).resolve()

    if looks_like_path or looks_like_python_file:
        if candidate.is_dir():
            candidate = candidate / "__init__.py"
        if not candidate.exists():
            raise FileNotFoundError(f"Tool plugin path does not exist: {candidate}")
        return candidate
    return None


def import_plugin_from_path(path: Path) -> ModuleType:
    module_name = "mini_openclaw_plugin_" + hashlib.sha1(
        str(path).encode("utf-8")
    ).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load tool plugin from path: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
