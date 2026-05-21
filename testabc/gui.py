from __future__ import annotations

from .config import RuntimeSettings


def run_gui(settings: RuntimeSettings) -> None:
    try:
        from .gui_qt import run_gui_app
    except ImportError as exc:
        raise SystemExit(
            "The Qt GUI requires PySide6. Install it with: python -m pip install PySide6"
        ) from exc

    run_gui_app(settings)


def run_gui_from_cli() -> None:
    from .__main__ import build_parser, load_settings_or_exit

    args = build_parser().parse_args()
    run_gui(load_settings_or_exit(args))
