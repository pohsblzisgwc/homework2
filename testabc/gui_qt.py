from __future__ import annotations

import copy
import queue
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from PySide6 import QtCore, QtGui, QtWidgets

from .agent import AgentEvent, MiniOpenClawAgent
from .config import DEFAULT_CONFIG_FILENAME, RuntimeSettings, save_runtime_settings
from .gui_contexts import GuiContextStore, GuiConversationContext, suggest_context_title
from .gui_helpers import (
    build_conversation_turns,
    history_message_kind,
    markdown_to_html,
    prune_history_from_turn,
    summarize_text,
    summarize_tool_action,
)
from .history import load_history, save_history
from .napcat_bridge import RunningNapCatBridge, start_napcat_bridge_background
from .runtime import build_agent_from_settings, history_path_from_settings


QueueItem = tuple[str, int, str, Any]


@dataclass
class WorkerStreamState:
    label: str
    summary: str = ""
    status: str = "Running"
    lines: list[str] = field(default_factory=list)
    expanded: bool = False


@dataclass
class ConversationRuntimeState:
    agent: MiniOpenClawAgent | None = None
    agent_error: str | None = None
    task_future: Future[Any] | None = None
    settings_revision: int = -1
    active_run_id: int = 0
    next_run_id: int = 1
    pending_messages_snapshot: list[dict[str, Any]] | None = None
    worker_streams: dict[str, WorkerStreamState] = field(default_factory=dict)
    worker_order: list[str] = field(default_factory=list)

THEME_LABELS = {
    "dark": "Dark",
    "light": "Light",
}

THEME_PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "window_bg": "#0f172a",
        "panel_bg": "#111827",
        "panel_alt_bg": "#0b1220",
        "border": "#1f2937",
        "border_strong": "#334155",
        "text_primary": "#e2e8f0",
        "text_secondary": "#94a3b8",
        "text_muted": "#64748b",
        "assistant_bg": "#111827",
        "assistant_border": "#1f2937",
        "user_bg": "#1d4ed8",
        "user_border": "#3b82f6",
        "thought_bg": "#1e1b4b",
        "thought_border": "#312e81",
        "tool_bg": "#111827",
        "tool_border": "#1f2937",
        "status_bg": "#111827",
        "status_border": "#1f2937",
        "composer_bg": "#111827",
        "input_bg": "#0b1220",
        "input_border": "#334155",
        "button_bg": "#2563eb",
        "button_hover": "#1d4ed8",
        "button_disabled_bg": "#334155",
        "button_disabled_text": "#94a3b8",
        "selection_bg": "#1e40af",
        "selection_text": "#eff6ff",
        "code_bg": "#020617",
        "code_border": "#334155",
        "inline_code_bg": "#1f2937",
        "blockquote_bg": "#111827",
        "blockquote_border": "#475569",
        "link": "#93c5fd",
        "success_bg": "#052e16",
        "success_text": "#86efac",
        "error_bg": "#450a0a",
        "error_text": "#fca5a5",
        "running_bg": "#1f2937",
        "running_text": "#cbd5e1",
    },
    "light": {
        "window_bg": "#f3f7fb",
        "panel_bg": "#ffffff",
        "panel_alt_bg": "#f8fafc",
        "border": "#dbe3ee",
        "border_strong": "#c4d0df",
        "text_primary": "#0f172a",
        "text_secondary": "#475569",
        "text_muted": "#64748b",
        "assistant_bg": "#ffffff",
        "assistant_border": "#dbe3ee",
        "user_bg": "#dbeafe",
        "user_border": "#93c5fd",
        "thought_bg": "#f5f3ff",
        "thought_border": "#c4b5fd",
        "tool_bg": "#ffffff",
        "tool_border": "#dbe3ee",
        "status_bg": "#ffffff",
        "status_border": "#dbe3ee",
        "composer_bg": "#ffffff",
        "input_bg": "#ffffff",
        "input_border": "#cbd5e1",
        "button_bg": "#2563eb",
        "button_hover": "#1d4ed8",
        "button_disabled_bg": "#dbe3ee",
        "button_disabled_text": "#64748b",
        "selection_bg": "#dbeafe",
        "selection_text": "#0f172a",
        "code_bg": "#f8fafc",
        "code_border": "#dbe3ee",
        "inline_code_bg": "#eff6ff",
        "blockquote_bg": "#f8fafc",
        "blockquote_border": "#cbd5e1",
        "link": "#1d4ed8",
        "success_bg": "#dcfce7",
        "success_text": "#166534",
        "error_bg": "#fee2e2",
        "error_text": "#991b1b",
        "running_bg": "#e2e8f0",
        "running_text": "#334155",
    },
}

AGENT_REBUILD_SETTING_FIELDS = (
    "workdir",
    "history_file",
    "auto_compress_context",
    "compress_context_after_turns",
    "compress_context_keep_last_turns",
    "model",
    "base_url",
    "api_key",
    "max_turns",
    "no_history",
    "timeout",
    "temperature",
    "max_output_tokens",
    "use_system_proxy",
    "browser_headless",
    "skill_files",
    "tool_plugins",
    "enable_sub_agent",
    "full_access",
    "allow_file_read",
    "allow_file_write",
    "allow_http_request",
    "allow_browser_automation",
    "allow_qq_send",
    "allow_terminal",
    "file_access_roots",
    "terminal_allowed_commands",
    "terminal_blocked_commands",
    "terminal_allow_multiline",
    "terminal_timeout",
    "terminal_max_command_chars",
    "terminal_max_output_chars",
)


def normalize_theme_name(value: str | None) -> str:
    normalized = str(value or "dark").strip().lower()
    return normalized if normalized in THEME_PALETTES else "dark"


def theme_palette(theme: str) -> dict[str, str]:
    return THEME_PALETTES[normalize_theme_name(theme)]


def build_app_stylesheet(theme: str) -> str:
    colors = theme_palette(theme)
    return f"""
QMainWindow {{
    background: {colors["window_bg"]};
}}
QWidget {{
    color: {colors["text_primary"]};
    font-size: 13px;
}}
QFrame#TopBar, QFrame#SidebarFrame, QFrame#ComposerFrame {{
    background: {colors["panel_bg"]};
    border: 1px solid {colors["border"]};
    border-radius: 16px;
}}
QFrame#LeftCard {{
    background: {colors["assistant_bg"]};
    border: 1px solid {colors["assistant_border"]};
    border-radius: 16px;
}}
QFrame#RightCard {{
    background: {colors["user_bg"]};
    border: 1px solid {colors["user_border"]};
    border-radius: 16px;
}}
QFrame#ThoughtCard {{
    background: {colors["thought_bg"]};
    border: 1px solid {colors["thought_border"]};
    border-radius: 16px;
}}
QFrame#ToolCard, QFrame#StatusCard {{
    background: {colors["tool_bg"]};
    border: 1px solid {colors["tool_border"]};
    border-radius: 16px;
}}
QLabel#CardHeader {{
    color: {colors["text_secondary"]};
    font-size: 12px;
    font-weight: 600;
}}
QLabel#CardBody {{
    color: {colors["text_primary"]};
    font-size: 14px;
}}
QLabel#ThoughtBody {{
    color: {colors["text_primary"]};
    font-size: 14px;
}}
QLabel#StatusPill {{
    background: {colors["running_bg"]};
    color: {colors["running_text"]};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#StatusPillDone {{
    background: {colors["success_bg"]};
    color: {colors["success_text"]};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel#StatusPillError {{
    background: {colors["error_bg"]};
    color: {colors["error_text"]};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}
QToolButton#ExpandButton {{
    border: none;
    color: {colors["text_primary"]};
    font-size: 13px;
    font-weight: 600;
    padding: 0px;
    text-align: left;
}}
QLabel#SecondaryText {{
    color: {colors["text_secondary"]};
    font-size: 12px;
}}
QLabel#LoadingText {{
    color: {colors["text_secondary"]};
    font-size: 13px;
}}
QLabel#SidebarTitle {{
    color: {colors["text_secondary"]};
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
}}
QLineEdit, QPlainTextEdit, QTextEdit, QListWidget, QComboBox {{
    background: {colors["input_bg"]};
    color: {colors["text_primary"]};
    border: 1px solid {colors["input_border"]};
    border-radius: 10px;
    padding: 8px 10px;
    selection-background-color: {colors["selection_bg"]};
    selection-color: {colors["selection_text"]};
}}
QPlainTextEdit[chatInput="true"] {{
    font-size: 14px;
    border-radius: 14px;
}}
QPlainTextEdit#CodeBlock {{
    background: {colors["code_bg"]};
    color: {colors["text_primary"]};
    border: 1px solid {colors["code_border"]};
    border-radius: 12px;
    padding: 10px 12px;
}}
QLabel#MarkdownLabel {{
    background: transparent;
    border: none;
    color: {colors["text_primary"]};
}}
QPushButton {{
    background: {colors["button_bg"]};
    color: white;
    border: none;
    border-radius: 12px;
    padding: 8px 14px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: {colors["button_hover"]};
}}
QPushButton:disabled {{
    background: {colors["button_disabled_bg"]};
    color: {colors["button_disabled_text"]};
}}
QToolButton#TurnActionButton {{
    background: transparent;
    border: none;
    border-radius: 8px;
    color: {colors["text_secondary"]};
    padding: 4px 8px;
    font-size: 12px;
    font-weight: 600;
}}
QToolButton#TurnActionButton:hover {{
    background: {colors["panel_alt_bg"]};
    color: {colors["text_primary"]};
}}
QToolButton#TurnActionButton:disabled {{
    color: {colors["text_muted"]};
}}
QToolButton#MessageIconButton {{
    background: {colors["panel_alt_bg"]};
    border: 1px solid {colors["border"]};
    border-radius: 13px;
    padding: 0px;
}}
QToolButton#MessageIconButton:hover {{
    background: {colors["assistant_bg"]};
    border: 1px solid {colors["border_strong"]};
}}
QToolButton#MessageIconButton:disabled {{
    background: {colors["panel_alt_bg"]};
    border: 1px solid {colors["border"]};
}}
QListWidget {{
    outline: none;
    padding: 6px;
}}
QListWidget::item {{
    border-radius: 10px;
    padding: 10px 12px;
    margin: 2px 0px;
}}
QListWidget::item:selected {{
    background: {colors["selection_bg"]};
    color: {colors["selection_text"]};
}}
QListWidget::item:hover {{
    background: {colors["panel_alt_bg"]};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QTabWidget::pane {{
    border: 1px solid {colors["border"]};
    background: {colors["panel_bg"]};
    border-radius: 12px;
}}
QTabBar::tab {{
    background: {colors["window_bg"]};
    border: 1px solid {colors["border"]};
    padding: 8px 14px;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    margin-right: 4px;
}}
QTabBar::tab:selected {{
    background: {colors["panel_bg"]};
}}
QCheckBox {{
    spacing: 8px;
}}
QDialog, QMessageBox {{
    background: {colors["window_bg"]};
}}
"""


def build_markdown_css(theme: str) -> str:
    colors = theme_palette(theme)
    return f"""
body {{
    color: {colors["text_primary"]};
    font-family: 'Segoe UI', 'Microsoft YaHei UI', sans-serif;
    font-size: 14px;
    margin: 0;
    line-height: 1.55;
}}
p {{
    margin: 0 0 10px 0;
}}
pre {{
    background: {colors["code_bg"]};
    color: {colors["text_primary"]};
    border: 1px solid {colors["code_border"]};
    border-radius: 10px;
    padding: 12px 14px;
    white-space: pre-wrap;
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 13px;
}}
code {{
    background: {colors["inline_code_bg"]};
    border-radius: 6px;
    padding: 2px 5px;
    font-family: 'Cascadia Code', 'Consolas', monospace;
    font-size: 13px;
}}
blockquote {{
    background: {colors["blockquote_bg"]};
    border-left: 3px solid {colors["blockquote_border"]};
    margin: 8px 0;
    padding: 8px 12px;
    color: {colors["text_secondary"]};
}}
ul, ol {{
    margin: 0 0 10px 18px;
}}
a {{
    color: {colors["link"]};
    text-decoration: none;
}}
"""


def build_qt_palette(theme: str) -> QtGui.QPalette:
    colors = theme_palette(theme)
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor(colors["window_bg"]))
    palette.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor(colors["text_primary"]))
    palette.setColor(QtGui.QPalette.ColorRole.Base, QtGui.QColor(colors["input_bg"]))
    palette.setColor(QtGui.QPalette.ColorRole.AlternateBase, QtGui.QColor(colors["panel_alt_bg"]))
    palette.setColor(QtGui.QPalette.ColorRole.Text, QtGui.QColor(colors["text_primary"]))
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor(colors["panel_bg"]))
    palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor(colors["text_primary"]))
    palette.setColor(QtGui.QPalette.ColorRole.Highlight, QtGui.QColor(colors["selection_bg"]))
    palette.setColor(QtGui.QPalette.ColorRole.HighlightedText, QtGui.QColor(colors["selection_text"]))
    return palette


class ComposerTextEdit(QtWidgets.QPlainTextEdit):
    submitted = QtCore.Signal()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if (
            event.key() in {QtCore.Qt.Key.Key_Return, QtCore.Qt.Key.Key_Enter}
            and not (event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier)
        ):
            self.submitted.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class ReadOnlyCodeBlock(QtWidgets.QPlainTextEdit):
    def __init__(
        self,
        text: str = "",
        *,
        max_height: int = 260,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CodeBlock")
        self.setReadOnly(True)
        self.setPlainText(text)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setMaximumHeight(max_height)
        self.setMinimumHeight(96)
        self.setFont(QtGui.QFont("Consolas", 10))


class MarkdownMessageView(QtWidgets.QLabel):
    def __init__(
        self,
        text: str = "",
        *,
        theme: str,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("MarkdownLabel")
        self._text = ""
        self._theme = normalize_theme_name(theme)
        self.setWordWrap(True)
        self.setOpenExternalLinks(True)
        self.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextBrowserInteraction
        )
        self.set_theme(self._theme)
        self.set_markdown_text(text)

    def set_theme(self, theme: str) -> None:
        self._theme = normalize_theme_name(theme)
        if self._text:
            self.set_markdown_text(self._text)

    def set_markdown_text(self, text: str) -> None:
        self._text = text
        css = build_markdown_css(self._theme)
        self.setText(f"<style>{css}</style>{markdown_to_html(text or '')}")

    def append_markdown_text(self, chunk: str) -> None:
        self._text += chunk
        self.set_markdown_text(self._text)


class AnimatedDotsLabel(QtWidgets.QLabel):
    def __init__(
        self,
        base_text: str,
        *,
        interval_ms: int = 260,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("LoadingText")
        self._base_text = base_text
        self._step = 0
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._advance)
        self.set_base_text(base_text)
        self.start()

    def set_base_text(self, text: str) -> None:
        self._base_text = text.strip() or "Thinking"
        self._step = 0
        self._advance()

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def _advance(self) -> None:
        dots = "." * ((self._step % 3) + 1)
        self.setText(f"{self._base_text}{dots}")
        self._step += 1


class LoadingCard(QtWidgets.QWidget):
    def __init__(
        self,
        *,
        title: str,
        stage: str,
        detail: str,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.frame = QtWidgets.QFrame()
        self.frame.setObjectName("StatusCard")
        self.frame.setMaximumWidth(760)
        outer.addWidget(self.frame, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        outer.addStretch(1)

        layout = QtWidgets.QVBoxLayout(self.frame)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        header = QtWidgets.QLabel(title)
        header.setObjectName("CardHeader")
        layout.addWidget(header)

        self.stage_label = AnimatedDotsLabel(stage)
        layout.addWidget(self.stage_label)

        self.detail_label = QtWidgets.QLabel(detail)
        self.detail_label.setObjectName("SecondaryText")
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

    def set_stage(self, stage: str, detail: str = "") -> None:
        self.stage_label.set_base_text(stage)
        if detail:
            self.detail_label.setText(detail)

    def stop(self) -> None:
        self.stage_label.stop()


class WorkerSummaryCard(QtWidgets.QWidget):
    clicked = QtCore.Signal(str)

    def __init__(
        self,
        *,
        label: str,
        summary: str,
        status: str,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.label = label
        self.is_expanded = False
        self.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.frame = QtWidgets.QFrame()
        self.frame.setObjectName("StatusCard")
        self.frame.setMaximumWidth(1040)
        outer.addWidget(self.frame, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        outer.addStretch(1)

        layout = QtWidgets.QVBoxLayout(self.frame)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        self.expand_button = QtWidgets.QToolButton()
        self.expand_button.setObjectName("ExpandButton")
        self.expand_button.setArrowType(QtCore.Qt.ArrowType.RightArrow)
        self.expand_button.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.expand_button.setText(f"Worker · {label}")
        self.expand_button.clicked.connect(lambda: self.clicked.emit(self.label))
        header.addWidget(self.expand_button, 0)

        self.summary_label = QtWidgets.QLabel(summary)
        self.summary_label.setObjectName("SecondaryText")
        self.summary_label.setWordWrap(False)
        self.summary_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        header.addWidget(self.summary_label, 1)

        self.status_label = QtWidgets.QLabel(status)
        self.status_label.setObjectName("SecondaryText")
        header.addWidget(self.status_label, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        layout.addLayout(header)

        self.details_widget = QtWidgets.QWidget()
        details_layout = QtWidgets.QVBoxLayout(self.details_widget)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setSpacing(8)

        detail_title = QtWidgets.QLabel("Live Output")
        detail_title.setObjectName("CardHeader")
        details_layout.addWidget(detail_title)

        self.detail_block = ReadOnlyCodeBlock("", max_height=220)
        details_layout.addWidget(self.detail_block)

        self.details_widget.setVisible(False)
        self.details_widget.setMaximumHeight(0)
        self._details_animation: QtCore.QPropertyAnimation | None = None
        layout.addWidget(self.details_widget)

    def set_summary(self, summary: str, status: str) -> None:
        self.summary_label.setText(summary)
        self.status_label.setText(status)

    def set_details(self, lines: list[str]) -> None:
        self.detail_block.setPlainText("\n".join(lines))
        self.detail_block.moveCursor(QtGui.QTextCursor.MoveOperation.End)

    def set_expanded(self, expanded: bool) -> None:
        if self.is_expanded == expanded:
            if expanded:
                self.details_widget.setVisible(True)
                self.details_widget.setMaximumHeight(max(0, self.details_widget.sizeHint().height()))
            return
        self.is_expanded = expanded
        self.expand_button.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow
        )
        self._animate_details(expanded)

    def _animate_details(self, expanded: bool) -> None:
        if self._details_animation is not None:
            self._details_animation.stop()

        target_height = max(0, self.details_widget.sizeHint().height())
        animation = QtCore.QPropertyAnimation(self.details_widget, b"maximumHeight", self)
        animation.setDuration(180)
        animation.setEasingCurve(QtCore.QEasingCurve.Type.InOutCubic)

        if expanded:
            self.details_widget.setVisible(True)
            animation.setStartValue(self.details_widget.maximumHeight())
            animation.setEndValue(target_height)
        else:
            animation.setStartValue(self.details_widget.maximumHeight())
            animation.setEndValue(0)

            def hide_details() -> None:
                if not self.is_expanded:
                    self.details_widget.setVisible(False)

            animation.finished.connect(hide_details)

        self._details_animation = animation
        self._details_animation.start()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        self.clicked.emit(self.label)
        super().mousePressEvent(event)


class MessageActionBar(QtWidgets.QWidget):
    def __init__(
        self,
        *,
        align_right: bool = False,
        on_retry: Callable[[], None] | None = None,
        on_delete: Callable[[], None] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 4)
        outer.setSpacing(0)

        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(18, 0, 18, 0)
        row.setSpacing(6)

        if on_retry is not None:
            retry_button = self._icon_button(
                tooltip="Retry this reply",
                standard_icon=QtWidgets.QStyle.StandardPixmap.SP_BrowserReload,
                fallback_text="↻",
            )
            retry_button.clicked.connect(on_retry)
            row.addWidget(retry_button)

        if on_delete is not None:
            delete_button = self._icon_button(
                tooltip="Delete this message",
                standard_icon=QtWidgets.QStyle.StandardPixmap.SP_TrashIcon,
                fallback_text="🗑",
            )
            delete_button.clicked.connect(on_delete)
            row.addWidget(delete_button)

        row_widget = QtWidgets.QWidget()
        row_widget.setLayout(row)

        if align_right:
            outer.addStretch(1)
            outer.addWidget(row_widget, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        else:
            outer.addWidget(row_widget, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
            outer.addStretch(1)

    def _icon_button(
        self,
        *,
        tooltip: str,
        standard_icon: QtWidgets.QStyle.StandardPixmap,
        fallback_text: str,
    ) -> QtWidgets.QToolButton:
        button = QtWidgets.QToolButton()
        button.setObjectName("MessageIconButton")
        button.setAutoRaise(False)
        button.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))
        button.setToolTip(tooltip)
        button.setStatusTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setFixedSize(26, 26)
        button.setIcon(self.style().standardIcon(standard_icon))
        button.setIconSize(QtCore.QSize(14, 14))
        if button.icon().isNull():
            button.setText(fallback_text)
            button.setStyleSheet("font-size: 13px;")
        button.setCursor(QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor))
        return button


class MessageCard(QtWidgets.QWidget):
    def __init__(
        self,
        *,
        title: str,
        text: str,
        theme: str,
        align_right: bool = False,
        card_name: str = "LeftCard",
        body_object_name: str = "CardBody",
        markdown: bool = False,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._text = text
        self._theme = normalize_theme_name(theme)
        self._markdown = bool(markdown)

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.frame = QtWidgets.QFrame()
        self.frame.setObjectName(card_name)
        self.frame.setMaximumWidth(980)
        frame_layout = QtWidgets.QVBoxLayout(self.frame)
        frame_layout.setContentsMargins(16, 14, 16, 14)
        frame_layout.setSpacing(8)

        self.header_label = QtWidgets.QLabel(title)
        self.header_label.setObjectName("CardHeader")
        frame_layout.addWidget(self.header_label)

        if self._markdown:
            self.body_widget: QtWidgets.QWidget = MarkdownMessageView(text, theme=self._theme)
        else:
            label = QtWidgets.QLabel(text)
            label.setObjectName(body_object_name)
            label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(
                QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
            )
            label.setWordWrap(True)
            self.body_widget = label
        frame_layout.addWidget(self.body_widget)

        if align_right:
            outer.addStretch(1)
            outer.addWidget(self.frame, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        else:
            outer.addWidget(self.frame, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
            outer.addStretch(1)

    def append_text(self, chunk: str) -> None:
        self._text += chunk
        if self._markdown:
            assert isinstance(self.body_widget, MarkdownMessageView)
            self.body_widget.set_markdown_text(self._text)
        else:
            assert isinstance(self.body_widget, QtWidgets.QLabel)
            self.body_widget.setText(self._text)

    def set_text(self, text: str) -> None:
        self._text = text
        if self._markdown:
            assert isinstance(self.body_widget, MarkdownMessageView)
            self.body_widget.set_markdown_text(text)
        else:
            assert isinstance(self.body_widget, QtWidgets.QLabel)
            self.body_widget.setText(text)

    def set_chrome(self, *, title: str, card_name: str) -> None:
        self.header_label.setText(title)
        if self.frame.objectName() == card_name:
            return
        self.frame.setObjectName(card_name)
        self.frame.style().unpolish(self.frame)
        self.frame.style().polish(self.frame)
        self.frame.update()

    def apply_theme(self, theme: str) -> None:
        self._theme = normalize_theme_name(theme)
        if self._markdown and isinstance(self.body_widget, MarkdownMessageView):
            self.body_widget.set_theme(self._theme)
            self.body_widget.set_markdown_text(self._text)

    @property
    def text(self) -> str:
        return self._text


class GuiSettingsDialog(QtWidgets.QDialog):
    def __init__(
        self,
        *,
        parent: QtWidgets.QWidget | None,
        settings: RuntimeSettings,
    ) -> None:
        super().__init__(parent)
        self.original = settings
        self.result: tuple[RuntimeSettings, bool] | None = None
        self.save_to_disk = False

        self.setWindowTitle("Mini OpenClaw Settings")
        self.resize(860, 760)
        self.setMinimumSize(760, 640)

        self.widgets: dict[str, Any] = {}
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        tabs = QtWidgets.QTabWidget()
        root.addWidget(tabs, 1)
        self._build_model_tab(tabs)
        self._build_permissions_tab(tabs)
        self._build_terminal_tab(tabs)

        footer = QtWidgets.QHBoxLayout()
        config_path = settings.config_path or (Path.cwd() / DEFAULT_CONFIG_FILENAME).resolve()
        footer.addWidget(QtWidgets.QLabel(f"Config: {config_path}"), 1)

        apply_button = QtWidgets.QPushButton("Apply")
        apply_button.clicked.connect(self._accept_apply)
        footer.addWidget(apply_button)

        save_button = QtWidgets.QPushButton("Save & Apply")
        save_button.clicked.connect(self._accept_save)
        footer.addWidget(save_button)

        cancel_button = QtWidgets.QPushButton("Cancel")
        cancel_button.clicked.connect(self.reject)
        footer.addWidget(cancel_button)
        root.addLayout(footer)

    def _build_model_tab(self, tabs: QtWidgets.QTabWidget) -> None:
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout()
        page.setLayout(form)
        form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        form.setFormAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        form.setSpacing(10)

        self.widgets["workdir"] = self._line_edit(self.original.workdir)
        workdir_row = QtWidgets.QHBoxLayout()
        workdir_row.addWidget(self.widgets["workdir"], 1)
        browse_button = QtWidgets.QPushButton("Browse")
        browse_button.clicked.connect(self._browse_workdir)
        workdir_row.addWidget(browse_button)
        form.addRow("Workdir", self._wrap_layout(workdir_row))

        self.widgets["history_file"] = self._line_edit(self.original.history_file)
        form.addRow("History file", self.widgets["history_file"])
        self.widgets["auto_compress_context"] = self._checkbox(
            self.original.auto_compress_context,
            "Automatically compress older context",
        )
        form.addRow("", self.widgets["auto_compress_context"])
        self.widgets["compress_context_after_turns"] = self._line_edit(
            str(self.original.compress_context_after_turns)
        )
        form.addRow("Compress after turns", self.widgets["compress_context_after_turns"])
        self.widgets["compress_context_keep_last_turns"] = self._line_edit(
            str(self.original.compress_context_keep_last_turns)
        )
        form.addRow(
            "Keep raw recent turns",
            self.widgets["compress_context_keep_last_turns"],
        )
        self.widgets["model"] = self._line_edit(self.original.model)
        form.addRow("Model", self.widgets["model"])
        self.widgets["base_url"] = self._line_edit(self.original.base_url)
        form.addRow("Base URL", self.widgets["base_url"])
        self.widgets["api_key"] = self._line_edit(self.original.api_key or "", password=True)
        form.addRow("API key", self.widgets["api_key"])
        self.widgets["max_turns"] = self._line_edit(str(self.original.max_turns))
        form.addRow("Max turns", self.widgets["max_turns"])
        self.widgets["timeout"] = self._line_edit(str(self.original.timeout))
        form.addRow("Timeout seconds", self.widgets["timeout"])
        self.widgets["temperature"] = self._line_edit(str(self.original.temperature))
        form.addRow("Temperature", self.widgets["temperature"])
        self.widgets["max_output_tokens"] = self._line_edit(
            "" if self.original.max_output_tokens is None else str(self.original.max_output_tokens)
        )
        form.addRow("Max output tokens", self.widgets["max_output_tokens"])
        self.widgets["gui_theme"] = self._combo(["dark", "light"], self.original.gui_theme)
        form.addRow("GUI theme", self.widgets["gui_theme"])
        self.widgets["debug_http"] = self._checkbox(self.original.debug_http, "Debug HTTP")
        form.addRow("", self.widgets["debug_http"])
        self.widgets["use_system_proxy"] = self._checkbox(
            self.original.use_system_proxy,
            "Use system proxy",
        )
        form.addRow("", self.widgets["use_system_proxy"])
        self.widgets["browser_headless"] = self._checkbox(
            self.original.browser_headless,
            "Default browser headless mode (headed stays clickable)",
        )
        form.addRow("", self.widgets["browser_headless"])
        self.widgets["no_history"] = self._checkbox(self.original.no_history, "Disable history")
        form.addRow("", self.widgets["no_history"])
        tabs.addTab(page, "Model")

    def _build_permissions_tab(self, tabs: QtWidgets.QTabWidget) -> None:
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout()
        page.setLayout(form)
        form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        form.setFormAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        form.setSpacing(10)

        checkbox_fields = [
            ("enable_sub_agent", "Enable delegated worker agents", self.original.enable_sub_agent),
            ("full_access", "Full access mode (disable tool sandboxing)", self.original.full_access),
            ("allow_file_read", "Allow file read tools", self.original.allow_file_read),
            ("allow_file_write", "Allow file write tools", self.original.allow_file_write),
            ("allow_http_request", "Allow HTTP request tools", self.original.allow_http_request),
            ("allow_browser_automation", "Allow Selenium browser tools", self.original.allow_browser_automation),
            ("allow_terminal", "Allow terminal/Python tools", self.original.allow_terminal),
            ("allow_qq_send", "Allow QQ send tools", self.original.allow_qq_send),
        ]
        for key, label, value in checkbox_fields:
            self.widgets[key] = self._checkbox(value, label)
            form.addRow("", self.widgets[key])

        self.widgets["file_access_roots"] = self._plain_text("\n".join(self.original.file_access_roots), 6)
        form.addRow("Extra file access roots", self.widgets["file_access_roots"])
        form.addRow(
            "",
            QtWidgets.QLabel(
                "Use aliases like desktop/downloads, or absolute paths. Workspace remains allowed. "
                "When full access is enabled, these file root limits are ignored."
            ),
        )

        self.widgets["skill_files"] = self._plain_text("\n".join(self.original.skill_files), 5)
        form.addRow("Skill files", self.widgets["skill_files"])
        form.addRow(
            "",
            QtWidgets.QLabel("One Markdown/text instruction file per line. Relative paths resolve from the workspace."),
        )

        self.widgets["tool_plugins"] = self._plain_text("\n".join(self.original.tool_plugins), 5)
        form.addRow("Tool plugins", self.widgets["tool_plugins"])
        form.addRow(
            "",
            QtWidgets.QLabel("One module name, package, directory, or .py path per line. Relative paths resolve from the workspace."),
        )
        tabs.addTab(page, "Permissions")

    def _build_terminal_tab(self, tabs: QtWidgets.QTabWidget) -> None:
        page = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout()
        page.setLayout(form)
        form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        form.setFormAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        form.setSpacing(10)

        self.widgets["terminal_allow_multiline"] = self._checkbox(
            self.original.terminal_allow_multiline,
            "Allow multi-line commands",
        )
        form.addRow("", self.widgets["terminal_allow_multiline"])
        self.widgets["terminal_timeout"] = self._line_edit(str(self.original.terminal_timeout))
        form.addRow("Terminal timeout", self.widgets["terminal_timeout"])
        self.widgets["terminal_max_command_chars"] = self._line_edit(
            str(self.original.terminal_max_command_chars)
        )
        form.addRow("Max command chars", self.widgets["terminal_max_command_chars"])
        self.widgets["terminal_max_output_chars"] = self._line_edit(
            str(self.original.terminal_max_output_chars)
        )
        form.addRow("Max output chars", self.widgets["terminal_max_output_chars"])
        self.widgets["terminal_allowed_commands"] = self._plain_text(
            "\n".join(self.original.terminal_allowed_commands),
            5,
        )
        form.addRow("Allowed commands", self.widgets["terminal_allowed_commands"])
        self.widgets["terminal_blocked_commands"] = self._plain_text(
            "\n".join(self.original.terminal_blocked_commands or []),
            6,
        )
        form.addRow("Blocked commands", self.widgets["terminal_blocked_commands"])
        tabs.addTab(page, "Terminal")

    def _line_edit(self, value: str, *, password: bool = False) -> QtWidgets.QLineEdit:
        widget = QtWidgets.QLineEdit(value)
        if password:
            widget.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        return widget

    def _combo(self, values: list[str], current: str) -> QtWidgets.QComboBox:
        widget = QtWidgets.QComboBox()
        widget.addItems(values)
        index = max(0, values.index(normalize_theme_name(current)) if normalize_theme_name(current) in values else 0)
        widget.setCurrentIndex(index)
        return widget

    def _checkbox(self, value: bool, label: str) -> QtWidgets.QCheckBox:
        widget = QtWidgets.QCheckBox(label)
        widget.setChecked(bool(value))
        return widget

    def _plain_text(self, value: str, rows: int) -> QtWidgets.QPlainTextEdit:
        widget = QtWidgets.QPlainTextEdit()
        widget.setPlainText(value)
        widget.setMinimumHeight(rows * 24 + 20)
        return widget

    def _wrap_layout(self, layout: QtWidgets.QLayout) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        widget.setLayout(layout)
        return widget

    def _browse_workdir(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose workspace")
        if selected:
            self.widgets["workdir"].setText(selected)

    def _accept_apply(self) -> None:
        self.save_to_disk = False
        self._finish()

    def _accept_save(self) -> None:
        self.save_to_disk = True
        self._finish()

    def _finish(self) -> None:
        try:
            settings = self.collect_settings()
        except ValueError as exc:
            QtWidgets.QMessageBox.critical(self, "Invalid Settings", str(exc))
            return
        self.result = (settings, self.save_to_disk)
        self.accept()

    def collect_settings(self) -> RuntimeSettings:
        max_output_tokens_text = self._text("max_output_tokens")
        blocked_commands = self._parse_multiline("terminal_blocked_commands")
        return replace(
            self.original,
            workdir=self._text("workdir") or ".",
            history_file=self._text("history_file") or ".mini_openclaw_history.json",
            auto_compress_context=self._bool("auto_compress_context"),
            compress_context_after_turns=self._int("compress_context_after_turns"),
            compress_context_keep_last_turns=self._int("compress_context_keep_last_turns"),
            model=self._text("model") or self.original.model,
            base_url=self._text("base_url") or self.original.base_url,
            api_key=self._text("api_key") or None,
            max_turns=self._int("max_turns"),
            timeout=self._int("timeout"),
            temperature=self._float("temperature"),
            max_output_tokens=int(max_output_tokens_text) if max_output_tokens_text else None,
            debug_http=self._bool("debug_http"),
            use_system_proxy=self._bool("use_system_proxy"),
            gui_theme=normalize_theme_name(self._combo_value("gui_theme")),
            browser_headless=self._bool("browser_headless"),
            skill_files=self._parse_multiline("skill_files"),
            no_history=self._bool("no_history"),
            enable_sub_agent=self._bool("enable_sub_agent"),
            full_access=self._bool("full_access"),
            allow_file_read=self._bool("allow_file_read"),
            allow_file_write=self._bool("allow_file_write"),
            allow_http_request=self._bool("allow_http_request"),
            allow_browser_automation=self._bool("allow_browser_automation"),
            allow_terminal=self._bool("allow_terminal"),
            allow_qq_send=self._bool("allow_qq_send"),
            tool_plugins=self._parse_multiline("tool_plugins"),
            file_access_roots=self._parse_multiline("file_access_roots"),
            terminal_allowed_commands=self._parse_multiline("terminal_allowed_commands"),
            terminal_blocked_commands=blocked_commands or None,
            terminal_allow_multiline=self._bool("terminal_allow_multiline"),
            terminal_timeout=self._int("terminal_timeout"),
            terminal_max_command_chars=self._int("terminal_max_command_chars"),
            terminal_max_output_chars=self._int("terminal_max_output_chars"),
        )

    def _text(self, key: str) -> str:
        widget = self.widgets[key]
        if isinstance(widget, QtWidgets.QLineEdit):
            return widget.text().strip()
        if isinstance(widget, QtWidgets.QPlainTextEdit):
            return widget.toPlainText().strip()
        return ""

    def _combo_value(self, key: str) -> str:
        widget = self.widgets[key]
        if isinstance(widget, QtWidgets.QComboBox):
            return widget.currentText().strip()
        return ""

    def _bool(self, key: str) -> bool:
        return bool(self.widgets[key].isChecked())

    def _int(self, key: str) -> int:
        value = self._text(key)
        try:
            parsed = int(value)
        except ValueError as exc:
            raise ValueError(f"{key} must be an integer.") from exc
        if parsed <= 0:
            raise ValueError(f"{key} must be greater than zero.")
        return parsed

    def _float(self, key: str) -> float:
        value = self._text(key)
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"{key} must be a number.") from exc

    def _parse_multiline(self, key: str) -> list[str]:
        raw = self._text(key)
        items: list[str] = []
        for chunk in raw.replace(",", "\n").splitlines():
            value = chunk.strip()
            if value and value not in items:
                items.append(value)
        return items


class MiniOpenClawWindow(QtWidgets.QMainWindow):
    def __init__(self, settings: RuntimeSettings) -> None:
        super().__init__()
        self.settings = settings
        self.settings_revision = 0
        self.current_theme = normalize_theme_name(settings.gui_theme)
        self.agent: MiniOpenClawAgent | None = None
        self.agent_error: str | None = None
        self.runtime_states: dict[str, ConversationRuntimeState] = {}
        self.event_queue: queue.Queue[QueueItem] = queue.Queue()
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mini-openclaw-gui")
        self.task_future: Future[Any] | None = None
        self.current_assistant_card: MessageCard | None = None
        self.current_tool_card: ToolEventCard | None = None
        self.loading_card: LoadingCard | None = None
        self.napcat_bridge_runtime: RunningNapCatBridge | None = None
        self.turn_action_bars: list[MessageActionBar] = []
        self.worker_summary_cards: list[WorkerSummaryCard] = []
        self.auto_follow_scroll = True
        self.scroll_follow_threshold = 72
        self._suspend_scroll_tracking = 0
        self._rendering_history = False
        self.context_store = GuiContextStore(
            base_history_path=history_path_from_settings(settings),
            no_history=settings.no_history,
        )
        self.contexts: list[GuiConversationContext] = self.context_store.load_or_create_contexts()
        self.active_context_id = (
            self.context_store.most_recent_context_id(self.contexts)
            or self.contexts[0].context_id
        )

        self.setWindowTitle("Mini OpenClaw")
        self.resize(1600, 1000)
        self.setMinimumSize(1200, 780)

        self._build_widgets()
        self._update_qq_hosting_controls()
        self._apply_theme(self.current_theme, rerender=False)
        self._refresh_context_list()
        self._rebuild_agent(show_dialog=False)
        self._render_history()

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(60)
        self.timer.timeout.connect(self._drain_queue)
        self.timer.start()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        for state in self.runtime_states.values():
            if state.agent is not None:
                hard_stop = getattr(state.agent, "request_hard_stop", None)
                soft_stop = getattr(state.agent, "request_stop", None)
                if callable(hard_stop):
                    hard_stop()
                elif callable(soft_stop):
                    soft_stop()
        self._stop_qq_hosting(show_dialog=False)
        self.executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)

    def _build_widgets(self) -> None:
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(14)

        top_bar = QtWidgets.QFrame()
        top_bar.setObjectName("TopBar")
        top_layout = QtWidgets.QHBoxLayout(top_bar)
        top_layout.setContentsMargins(18, 14, 18, 14)
        top_layout.setSpacing(12)

        title_block = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("Mini OpenClaw")
        title_font = QtGui.QFont("Segoe UI", 16)
        title_font.setBold(True)
        title.setFont(title_font)
        title_block.addWidget(title)

        self.subtitle_label = QtWidgets.QLabel("Qt single-window chat UI")
        self.subtitle_label.setObjectName("SecondaryText")
        title_block.addWidget(self.subtitle_label)
        top_layout.addLayout(title_block, 1)

        top_layout.addWidget(QtWidgets.QLabel("Theme"))
        self.theme_combo = QtWidgets.QComboBox()
        self.theme_combo.addItem("Dark", "dark")
        self.theme_combo.addItem("Light", "light")
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        top_layout.addWidget(self.theme_combo, 0)

        self.status_label = QtWidgets.QLabel("Ready")
        self.status_label.setObjectName("StatusPill")
        top_layout.addWidget(self.status_label, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        self.qq_hosting_status_label = QtWidgets.QLabel("QQ Hosting Off")
        self.qq_hosting_status_label.setObjectName("SecondaryText")
        top_layout.addWidget(self.qq_hosting_status_label, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)

        self.qq_hosting_button = QtWidgets.QPushButton("Start QQ Hosting")
        self.qq_hosting_button.clicked.connect(self._toggle_qq_hosting)
        top_layout.addWidget(self.qq_hosting_button)

        self.settings_button = QtWidgets.QPushButton("Settings")
        self.settings_button.clicked.connect(self._open_settings)
        top_layout.addWidget(self.settings_button)

        self.reload_button = QtWidgets.QPushButton("Reload History")
        self.reload_button.clicked.connect(self._reload_history)
        top_layout.addWidget(self.reload_button)
        layout.addWidget(top_bar)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        layout.addWidget(splitter, 1)

        sidebar = QtWidgets.QFrame()
        sidebar.setObjectName("SidebarFrame")
        sidebar_layout = QtWidgets.QVBoxLayout(sidebar)
        sidebar_layout.setContentsMargins(14, 14, 14, 14)
        sidebar_layout.setSpacing(10)

        sidebar_header = QtWidgets.QHBoxLayout()
        sidebar_header.setContentsMargins(0, 0, 0, 0)
        sidebar_header.setSpacing(8)
        sidebar_title = QtWidgets.QLabel("Conversations")
        sidebar_title.setObjectName("SidebarTitle")
        sidebar_header.addWidget(sidebar_title, 1)
        self.new_context_button = QtWidgets.QPushButton("New")
        self.new_context_button.clicked.connect(self._new_context)
        sidebar_header.addWidget(self.new_context_button)
        sidebar_layout.addLayout(sidebar_header)

        self.context_list = QtWidgets.QListWidget()
        self.context_list.currentItemChanged.connect(self._on_context_selected)
        self.context_list.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        sidebar_layout.addWidget(self.context_list, 1)

        sidebar_actions = QtWidgets.QHBoxLayout()
        sidebar_actions.setContentsMargins(0, 0, 0, 0)
        sidebar_actions.setSpacing(8)
        self.rename_context_button = QtWidgets.QPushButton("Rename")
        self.rename_context_button.clicked.connect(self._rename_active_context)
        sidebar_actions.addWidget(self.rename_context_button)
        self.delete_context_button = QtWidgets.QPushButton("Delete")
        self.delete_context_button.clicked.connect(self._delete_active_context)
        sidebar_actions.addWidget(self.delete_context_button)
        sidebar_layout.addLayout(sidebar_actions)

        self.sidebar_hint_label = QtWidgets.QLabel("")
        self.sidebar_hint_label.setObjectName("SecondaryText")
        self.sidebar_hint_label.setWordWrap(True)
        sidebar_layout.addWidget(self.sidebar_hint_label)

        main = QtWidgets.QWidget()
        main_layout = QtWidgets.QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(14)

        self.scroll_area = QtWidgets.QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chat_container = QtWidgets.QWidget()
        self.chat_layout = QtWidgets.QVBoxLayout(self.chat_container)
        self.chat_layout.setContentsMargins(10, 10, 10, 10)
        self.chat_layout.setSpacing(12)
        self.chat_layout.addStretch(1)
        self.scroll_area.setWidget(self.chat_container)
        self.scroll_area.verticalScrollBar().valueChanged.connect(self._on_scrollbar_value_changed)
        self.scroll_area.verticalScrollBar().rangeChanged.connect(self._on_scrollbar_range_changed)
        main_layout.addWidget(self.scroll_area, 1)

        self.worker_detail_frame = QtWidgets.QFrame()
        self.worker_detail_frame.setObjectName("StatusCard")
        self.worker_detail_frame.setVisible(False)
        worker_layout = QtWidgets.QVBoxLayout(self.worker_detail_frame)
        worker_layout.setContentsMargins(14, 12, 14, 12)
        worker_layout.setSpacing(8)

        worker_header = QtWidgets.QHBoxLayout()
        worker_header.setContentsMargins(0, 0, 0, 0)
        worker_header.setSpacing(8)
        self.worker_detail_title = QtWidgets.QLabel("Worker Details")
        self.worker_detail_title.setObjectName("CardHeader")
        worker_header.addWidget(self.worker_detail_title, 1)
        self.worker_detail_hint = QtWidgets.QLabel("Click a worker row to inspect live output.")
        self.worker_detail_hint.setObjectName("SecondaryText")
        worker_header.addWidget(self.worker_detail_hint, 0)
        self.worker_detail_close = QtWidgets.QToolButton()
        self.worker_detail_close.setObjectName("TurnActionButton")
        self.worker_detail_close.setText("Hide")
        self.worker_detail_close.clicked.connect(self._hide_worker_detail_panel)
        worker_header.addWidget(self.worker_detail_close, 0)
        worker_layout.addLayout(worker_header)

        self.worker_detail_text = QtWidgets.QPlainTextEdit()
        self.worker_detail_text.setObjectName("CodeBlock")
        self.worker_detail_text.setReadOnly(True)
        self.worker_detail_text.setMinimumHeight(160)
        self.worker_detail_text.setMaximumHeight(220)
        self.worker_detail_text.setLineWrapMode(
            QtWidgets.QPlainTextEdit.LineWrapMode.WidgetWidth
        )
        self.worker_detail_text.setFont(QtGui.QFont("Consolas", 10))
        worker_layout.addWidget(self.worker_detail_text)
        main_layout.addWidget(self.worker_detail_frame, 0)

        composer = QtWidgets.QFrame()
        composer.setObjectName("ComposerFrame")
        composer_layout = QtWidgets.QHBoxLayout(composer)
        composer_layout.setContentsMargins(16, 16, 16, 16)
        composer_layout.setSpacing(12)

        self.prompt_input = ComposerTextEdit()
        self.prompt_input.setProperty("chatInput", True)
        self.prompt_input.setPlaceholderText("Send a task. Enter to send, Shift+Enter for a new line.")
        self.prompt_input.setMinimumHeight(110)
        self.prompt_input.submitted.connect(self._send_task)
        composer_layout.addWidget(self.prompt_input, 1)

        action_column = QtWidgets.QVBoxLayout()
        action_column.setSpacing(8)
        self.send_button = QtWidgets.QPushButton("Send")
        self.send_button.clicked.connect(self._send_task)
        action_column.addWidget(self.send_button)
        self.stop_button = QtWidgets.QPushButton("Stop")
        self.stop_button.clicked.connect(self._request_stop)
        self.stop_button.setEnabled(False)
        action_column.addWidget(self.stop_button)
        action_column.addStretch(1)
        composer_layout.addLayout(action_column)
        main_layout.addWidget(composer)

        splitter.addWidget(sidebar)
        splitter.addWidget(main)
        splitter.setSizes([300, 1200])

    def _active_context(self) -> GuiConversationContext | None:
        for context in self.contexts:
            if context.context_id == self.active_context_id:
                return context
        return self.contexts[0] if self.contexts else None

    def _context_by_id(self, context_id: str) -> GuiConversationContext | None:
        for context in self.contexts:
            if context.context_id == context_id:
                return context
        return None

    def _context_state(self, context_id: str | None = None) -> ConversationRuntimeState:
        target_context_id = context_id or self.active_context_id
        state = self.runtime_states.get(target_context_id)
        if state is None:
            state = ConversationRuntimeState()
            self.runtime_states[target_context_id] = state
        return state

    def _sync_active_runtime_refs(self) -> None:
        state = self._context_state()
        self.agent = state.agent
        self.agent_error = state.agent_error
        self.task_future = state.task_future

    def _clear_worker_streams(self, state: ConversationRuntimeState) -> None:
        state.worker_streams.clear()
        state.worker_order = []

    def _find_worker_summary_card(self, label: str) -> WorkerSummaryCard | None:
        for card in self.worker_summary_cards:
            if card.label == label:
                return card
        return None

    def _append_worker_summary_card(self, card: WorkerSummaryCard) -> None:
        insert_index = self.chat_layout.count() - 1
        if self.loading_card is not None:
            loading_index = self.chat_layout.indexOf(self.loading_card)
            if loading_index >= 0:
                insert_index = loading_index
        self.chat_layout.insertWidget(insert_index, card)
        if not self._rendering_history:
            self._schedule_scroll_to_bottom()

    def _is_near_bottom(self) -> bool:
        scrollbar = self.scroll_area.verticalScrollBar()
        return scrollbar.maximum() - scrollbar.value() <= self.scroll_follow_threshold

    def _on_scrollbar_value_changed(self, value: int) -> None:
        del value
        if self._rendering_history or self._suspend_scroll_tracking > 0:
            return
        self.auto_follow_scroll = self._is_near_bottom()

    def _on_scrollbar_range_changed(self, minimum: int, maximum: int) -> None:
        del minimum, maximum
        if self._rendering_history or self._suspend_scroll_tracking > 0:
            return
        if self.auto_follow_scroll:
            self._schedule_scroll_to_bottom(force=True)

    def _schedule_scroll_to_bottom(self, *, force: bool = False) -> None:
        QtCore.QTimer.singleShot(
            0,
            lambda force_scroll=force: self._scroll_to_bottom(force=force_scroll),
        )

    def _extract_worker_stream_state(
        self,
        event: AgentEvent,
    ) -> tuple[str, str, str] | None:
        content = str(event.content or "").strip()
        if not content:
            return None
        if event.kind.startswith("parallel_"):
            status = "Done" if event.kind == "parallel_observation" else "Running"
            return "parallel", content, status
        if event.kind != "subagent":
            return None
        if " started:" in content:
            label, summary = content.split(" started:", 1)
            return label.strip(), summary.strip(), "Running"
        if " finished:" in content:
            label, summary = content.split(" finished:", 1)
            return label.strip(), summary.strip(), "Done"
        if " " in content:
            label, summary = content.split(" ", 1)
            return label.strip(), summary.strip(), "Running"
        return "worker", content, "Running"

    def _apply_worker_event(self, event: AgentEvent) -> bool:
        parsed = self._extract_worker_stream_state(event)
        if parsed is None:
            return False
        label, summary, status = parsed
        self.current_assistant_card = None
        state = self._context_state()
        stream = state.worker_streams.get(label)
        if stream is None:
            stream = WorkerStreamState(label=label)
            state.worker_streams[label] = stream
            state.worker_order.append(label)
        stream.summary = summarize_text(summary, max_chars=160)
        stream.status = status
        stream.lines.append(str(event.content))
        card = self._find_worker_summary_card(label)
        if card is None:
            card = WorkerSummaryCard(
                label=stream.label,
                summary=stream.summary or stream.label,
                status=stream.status,
            )
            card.set_details(stream.lines)
            card.set_expanded(stream.expanded)
            card.clicked.connect(self._toggle_worker_stream)
            self.worker_summary_cards.append(card)
            self._append_worker_summary_card(card)
        else:
            card.set_summary(stream.summary or stream.label, stream.status)
            card.set_details(stream.lines)
            card.set_expanded(stream.expanded)
        self._schedule_scroll_to_bottom()
        return True

    def _select_worker_stream(self, label: str) -> None:
        self._toggle_worker_stream(label)

    def _toggle_worker_stream(self, label: str) -> None:
        state = self._context_state()
        stream = state.worker_streams.get(label)
        if stream is None:
            return
        stream.expanded = not stream.expanded
        card = self._find_worker_summary_card(label)
        if card is not None:
            card.set_details(stream.lines)
            card.set_expanded(stream.expanded)
        self.worker_detail_text.clear()
        self.worker_detail_frame.setVisible(False)
        if stream.expanded:
            self._schedule_scroll_to_bottom()

    def _hide_worker_detail_panel(self) -> None:
        self.worker_detail_text.clear()
        self.worker_detail_frame.setVisible(False)

    def _refresh_worker_detail_panel(self) -> None:
        self.worker_detail_text.clear()
        self.worker_detail_frame.setVisible(False)

    def _restore_context_snapshot(self, context_id: str) -> list[dict[str, Any]] | None:
        state = self._context_state(context_id)
        snapshot = state.pending_messages_snapshot
        if snapshot is None:
            return None
        history_path = self._context_history_path(context_id)
        restored_messages = copy.deepcopy(snapshot)
        if history_path is not None:
            save_history(history_path, restored_messages)
        elif state.agent is not None:
            state.agent.messages = restored_messages
        state.pending_messages_snapshot = None
        return restored_messages

    def _hard_release_active_run(self) -> None:
        state = self._context_state()
        running_agent = state.agent
        if running_agent is not None:
            hard_stop = getattr(running_agent, "request_hard_stop", None)
            soft_stop = getattr(running_agent, "request_stop", None)
            if callable(hard_stop):
                hard_stop()
            elif callable(soft_stop):
                soft_stop()

        restored_messages = self._restore_context_snapshot(self.active_context_id)
        preserved_messages = (
            copy.deepcopy(restored_messages) if restored_messages is not None else None
        )
        if (
            preserved_messages is None
            and self._active_history_path() is None
            and running_agent is not None
        ):
            running_messages = getattr(running_agent, "messages", None)
            if running_messages is not None:
                preserved_messages = copy.deepcopy(list(running_messages))

        self._clear_worker_streams(state)
        state.task_future = None
        state.agent = None
        state.agent_error = None
        state.active_run_id = state.next_run_id
        state.next_run_id += 1
        self.current_tool_card = None
        self.current_assistant_card = None
        self._hide_loading_card()
        self._hide_worker_detail_panel()
        self._rebuild_agent(show_dialog=False)
        if preserved_messages is not None and self._active_history_path() is None and state.agent is not None:
            state.agent.messages = preserved_messages
            self._sync_active_runtime_refs()
        self._render_history()
        self._update_status()
        self.prompt_input.setFocus()

    def _context_is_running(self, context_id: str | None = None) -> bool:
        return self._context_state(context_id).task_future is not None

    def _any_running_tasks(self) -> bool:
        return any(state.task_future is not None for state in self.runtime_states.values())

    def _running_task_count(self) -> int:
        return sum(1 for state in self.runtime_states.values() if state.task_future is not None)

    def _context_history_path(self, context_id: str) -> Path | None:
        context = self._context_by_id(context_id)
        if context is None:
            return history_path_from_settings(self.settings)
        return context.history_path

    def _active_history_path(self) -> Path | None:
        return self._context_history_path(self.active_context_id)

    def _load_context_store(self) -> None:
        previous_id = self.active_context_id
        self.context_store = GuiContextStore(
            base_history_path=history_path_from_settings(self.settings),
            no_history=self.settings.no_history,
        )
        self.contexts = self.context_store.load_or_create_contexts()
        ids = {context.context_id for context in self.contexts}
        self.runtime_states = {
            context_id: state
            for context_id, state in self.runtime_states.items()
            if context_id in ids
        }
        self.active_context_id = (
            previous_id
            if previous_id in ids
            else self.context_store.most_recent_context_id(self.contexts)
            or self.contexts[0].context_id
        )

    def _context_item_text(self, context: GuiConversationContext) -> str:
        timestamp = context.updated_at.replace("T", " ").replace("+00:00", " UTC")
        prefix = "● " if self._context_is_running(context.context_id) else ""
        return f"{prefix}{context.title}\n{timestamp}"

    def _refresh_context_list(self) -> None:
        self.context_list.blockSignals(True)
        self.context_list.clear()
        active_row = 0
        for index, context in enumerate(self.contexts):
            item = QtWidgets.QListWidgetItem(self._context_item_text(context))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, context.context_id)
            tooltip = str(context.history_path) if context.history_path else "History disabled"
            item.setToolTip(tooltip)
            self.context_list.addItem(item)
            if context.context_id == self.active_context_id:
                active_row = index
        if self.contexts:
            self.context_list.setCurrentRow(active_row)
        self.context_list.blockSignals(False)

    def _rebuild_agent(self, *, show_dialog: bool) -> None:
        self.current_assistant_card = None
        self.current_tool_card = None
        state = self._context_state()
        if state.task_future is not None and state.agent is not None:
            self._sync_active_runtime_refs()
            self._update_status()
            return
        if state.agent is not None and state.settings_revision == self.settings_revision:
            self._sync_active_runtime_refs()
            self._update_status()
            return
        state.agent = None
        state.agent_error = None
        try:
            state.agent = build_agent_from_settings(
                self.settings,
                history_path=self._active_history_path(),
                event_handler=None,
                stream_model_output=True,
            )
            state.settings_revision = self.settings_revision
        except SystemExit as exc:
            state.agent_error = str(exc)
            if show_dialog:
                QtWidgets.QMessageBox.critical(self, "Mini OpenClaw", state.agent_error)
        self._sync_active_runtime_refs()
        self._update_status()

    def _status_card(self, title: str, text: str) -> MessageCard:
        return MessageCard(
            title=title,
            text=text,
            theme=self.current_theme,
            card_name="StatusCard",
            markdown=False,
        )

    def _scroll_to_bottom(self, *, force: bool = False) -> None:
        if not force and not self.auto_follow_scroll:
            return
        scrollbar = self.scroll_area.verticalScrollBar()
        self._suspend_scroll_tracking += 1
        self.auto_follow_scroll = True
        try:
            scrollbar.setValue(scrollbar.maximum())
        finally:
            self._suspend_scroll_tracking = max(0, self._suspend_scroll_tracking - 1)

    def _queue_agent_event(self, context_id: str, run_id: int, event: AgentEvent) -> None:
        self.event_queue.put((context_id, run_id, "event", event))

    def _run_agent_task(
        self,
        context_id: str,
        run_id: int,
        agent: MiniOpenClawAgent | None,
        prompt: str,
    ) -> None:
        if agent is None:
            self.event_queue.put((context_id, run_id, "error", "Agent is not initialized."))
            return
        try:
            result = agent.run(prompt)
            self.event_queue.put((context_id, run_id, "done", result.final_answer))
        except Exception as exc:
            self.event_queue.put((context_id, run_id, "error", str(exc)))

    def _maybe_update_context_title(self, prompt: str) -> None:
        context = self._active_context()
        if context is None:
            return
        if context.title == "Default" or context.title.startswith("New Context"):
            self.context_store.rename_context(
                self.contexts,
                context.context_id,
                suggest_context_title(prompt),
            )
            self._refresh_context_list()

    def _request_stop(self) -> None:
        if self.task_future is None:
            return
        self._hard_release_active_run()

    def _open_settings(self) -> None:
        dialog = GuiSettingsDialog(parent=self, settings=self.settings)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted or dialog.result is None:
            dialog.deleteLater()
            return
        settings, save_to_disk = dialog.result
        dialog.deleteLater()
        self._schedule_settings_apply(settings, save_to_disk=save_to_disk)

    def _schedule_settings_apply(
        self,
        settings: RuntimeSettings,
        *,
        save_to_disk: bool,
    ) -> None:
        QtCore.QTimer.singleShot(
            0,
            lambda settings=settings, save_to_disk=save_to_disk: self._apply_settings(
                settings,
                save_to_disk=save_to_disk,
            ),
        )

    def _settings_require_agent_rebuild(
        self,
        previous: RuntimeSettings,
        updated: RuntimeSettings,
    ) -> bool:
        return any(
            getattr(previous, field_name) != getattr(updated, field_name)
            for field_name in AGENT_REBUILD_SETTING_FIELDS
        )

    def _bridge_start_cwd(self) -> Path:
        if self.settings.config_path is not None:
            return self.settings.config_path.parent.resolve()
        return Path(self.settings.workdir).resolve()

    def _update_qq_hosting_controls(self) -> None:
        runtime = self.napcat_bridge_runtime
        if runtime is None:
            self.qq_hosting_status_label.setText("QQ Hosting Off")
            self.qq_hosting_status_label.setToolTip("NapCat reverse HTTP bridge is stopped.")
            self.qq_hosting_button.setText("Start QQ Hosting")
            return
        self.qq_hosting_status_label.setText(f"QQ Hosting On · {runtime.listen_url}")
        tooltip = f"Callback: {runtime.listen_url}\nNapCat API: {runtime.qq_api_base_url}"
        if runtime.config_path is not None:
            tooltip += f"\nConfig: {runtime.config_path}"
        self.qq_hosting_status_label.setToolTip(tooltip)
        self.qq_hosting_button.setText("Stop QQ Hosting")

    def _start_qq_hosting(self, *, show_dialog: bool) -> bool:
        if self.napcat_bridge_runtime is not None:
            self._update_qq_hosting_controls()
            return True
        try:
            runtime = start_napcat_bridge_background(
                settings=self.settings,
                config_arg=None,
                cwd=self._bridge_start_cwd(),
            )
        except Exception as exc:
            self.napcat_bridge_runtime = None
            self._update_qq_hosting_controls()
            if show_dialog:
                QtWidgets.QMessageBox.critical(
                    self,
                    "QQ Hosting",
                    "Could not start the NapCat bridge.\n\n"
                    f"{exc}\n\n"
                    "Expected NapCat reverse HTTP callback:\n"
                    "http://127.0.0.1:18090/napcat/event",
                )
            return False
        self.napcat_bridge_runtime = runtime
        self._update_qq_hosting_controls()
        return True

    def _stop_qq_hosting(self, *, show_dialog: bool) -> None:
        runtime = self.napcat_bridge_runtime
        if runtime is None:
            self._update_qq_hosting_controls()
            return
        self.napcat_bridge_runtime = None
        try:
            runtime.stop()
        except Exception as exc:
            if show_dialog:
                QtWidgets.QMessageBox.critical(
                    self,
                    "QQ Hosting",
                    f"Could not stop the NapCat bridge cleanly: {exc}",
                )
        finally:
            self._update_qq_hosting_controls()

    def _toggle_qq_hosting(self) -> None:
        if self.napcat_bridge_runtime is None:
            self._start_qq_hosting(show_dialog=True)
            return
        self._stop_qq_hosting(show_dialog=True)

    def _apply_settings(self, settings: RuntimeSettings, *, save_to_disk: bool) -> None:
        previous_settings = self.settings
        history_topology_changed = (
            settings.history_file != previous_settings.history_file
            or settings.no_history != previous_settings.no_history
            or settings.workdir != previous_settings.workdir
        )
        if history_topology_changed and self._any_running_tasks():
            QtWidgets.QMessageBox.information(
                self,
                "Settings",
                "History or workspace settings cannot be changed while conversations are still running.",
            )
            return
        updated_settings = settings
        if save_to_disk:
            config_path = settings.config_path or (Path.cwd() / DEFAULT_CONFIG_FILENAME).resolve()
            updated_settings = replace(settings, config_path=config_path)
            try:
                save_runtime_settings(updated_settings, config_path)
            except OSError as exc:
                QtWidgets.QMessageBox.critical(self, "Save Settings", f"Could not save config: {exc}")
                return

        theme_changed = normalize_theme_name(updated_settings.gui_theme) != normalize_theme_name(
            previous_settings.gui_theme
        )
        agent_settings_changed = self._settings_require_agent_rebuild(
            previous_settings,
            updated_settings,
        )
        bridge_was_running = self.napcat_bridge_runtime is not None

        if bridge_was_running and agent_settings_changed:
            self._stop_qq_hosting(show_dialog=False)

        self.settings = updated_settings
        if agent_settings_changed:
            self.settings_revision += 1
        if history_topology_changed:
            self._load_context_store()
        if agent_settings_changed:
            for state in self.runtime_states.values():
                if state.task_future is None:
                    state.agent = None
                    state.agent_error = None
                    state.settings_revision = -1
        self._sync_active_runtime_refs()
        if theme_changed:
            self._apply_theme(updated_settings.gui_theme, rerender=False)
        else:
            self._update_status()
        self._refresh_context_list()
        if agent_settings_changed:
            self._rebuild_agent(show_dialog=True)
        if history_topology_changed or theme_changed:
            self._render_history()
        if bridge_was_running and agent_settings_changed:
            self._start_qq_hosting(show_dialog=True)

    def _reload_history(self) -> None:
        self.auto_follow_scroll = True
        self._render_history()

    def _on_context_selected(
        self,
        current: QtWidgets.QListWidgetItem | None,
        previous: QtWidgets.QListWidgetItem | None,
    ) -> None:
        del previous
        if current is not None and self.context_list.indexFromItem(current).row() < 0:
            replacement = self.context_list.currentItem()
            if replacement is None or replacement is current:
                return
            current = replacement
        if current is None:
            return
        context_id = str(current.data(QtCore.Qt.ItemDataRole.UserRole) or "")
        if not context_id or context_id == self.active_context_id:
            return
        self.active_context_id = context_id
        self.context_store.touch_context(self.contexts, context_id)
        self.auto_follow_scroll = True
        self._sync_active_runtime_refs()
        self._rebuild_agent(show_dialog=False)
        self._render_history()
        self._refresh_context_list()

    def _new_context(self) -> None:
        if self.settings.no_history:
            return
        context = self.context_store.create_context(self.contexts)
        self.active_context_id = context.context_id
        self.auto_follow_scroll = True
        self._sync_active_runtime_refs()
        self._refresh_context_list()
        self._rebuild_agent(show_dialog=False)
        self._render_history()
        self.prompt_input.setFocus()

    def _rename_active_context(self) -> None:
        if self.settings.no_history:
            return
        context = self._active_context()
        if context is None:
            return
        text, ok = QtWidgets.QInputDialog.getText(
            self,
            "Rename Conversation",
            "Conversation name:",
            text=context.title,
        )
        if not ok:
            return
        self.context_store.rename_context(self.contexts, context.context_id, text)
        self._refresh_context_list()
        self._update_status()

    def _delete_active_context(self) -> None:
        if self.settings.no_history:
            return
        context = self._active_context()
        if context is None:
            return
        if self._context_is_running(context.context_id):
            QtWidgets.QMessageBox.information(
                self,
                "Delete Conversation",
                "Stop this conversation before deleting it.",
            )
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Delete Conversation",
            f"Delete conversation '{context.title}' and its saved history?",
            QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        self.context_store.delete_context(self.contexts, context.context_id)
        self.runtime_states.pop(context.context_id, None)
        self.active_context_id = self.contexts[0].context_id
        self.auto_follow_scroll = True
        self._sync_active_runtime_refs()
        self._refresh_context_list()
        self._rebuild_agent(show_dialog=False)
        self._render_history()

    def _on_theme_changed(self, index: int) -> None:
        if index < 0:
            return
        theme = str(self.theme_combo.itemData(index) or "dark")
        self.settings = replace(self.settings, gui_theme=normalize_theme_name(theme))
        self._apply_theme(theme, rerender=True)

    def _apply_theme(self, theme: str, *, rerender: bool) -> None:
        normalized = normalize_theme_name(theme)
        self.current_theme = normalized
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.setPalette(build_qt_palette(normalized))
            app.setStyleSheet(build_app_stylesheet(normalized))

        combo_index = self.theme_combo.findData(normalized)
        if combo_index >= 0 and combo_index != self.theme_combo.currentIndex():
            self.theme_combo.blockSignals(True)
            self.theme_combo.setCurrentIndex(combo_index)
            self.theme_combo.blockSignals(False)

        if rerender:
            self._render_history()
        self._update_status()

    def _active_messages(self) -> list[dict[str, Any]]:
        history_path = self._active_history_path()
        if history_path is not None:
            return load_history(history_path)
        if self.agent is not None:
            return list(self.agent.messages)
        return []

    def _save_active_messages(self, messages: list[dict[str, Any]]) -> None:
        history_path = self._active_history_path()
        if history_path is not None:
            save_history(history_path, messages)
            return
        if self.agent is not None:
            if messages:
                self.agent.messages = list(messages)
            elif self.agent.messages:
                self.agent.messages = [self.agent.messages[0]]

    def _update_status(self) -> None:
        tool_summary = "Agent not ready."
        if self.agent is not None:
            context = self._active_context()
            context_title = context.title if context is not None else "Unknown"
            tool_registry = getattr(self.agent, "tool_registry", None)
            if tool_registry is not None and hasattr(tool_registry, "openai_tools"):
                tool_names = [
                    tool["function"]["name"] for tool in tool_registry.openai_tools()
                ]
                tool_summary = f"{context_title} · {len(tool_names)} tools exposed to the model"
            else:
                tool_summary = f"{context_title} · agent attached"
        elif self.agent_error:
            tool_summary = self.agent_error
        self.subtitle_label.setText(tool_summary)

        running_count = self._running_task_count()
        if self.task_future is not None:
            self.status_label.setText("Running")
            self.status_label.setObjectName("StatusPill")
        elif self.agent is None:
            self.status_label.setText("Config Needed")
            self.status_label.setObjectName("StatusPillError")
        elif running_count:
            self.status_label.setText(f"Ready · {running_count} running")
            self.status_label.setObjectName("StatusPill")
        else:
            self.status_label.setText("Ready")
            self.status_label.setObjectName("StatusPillDone")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

        history_enabled = not self.settings.no_history
        self.send_button.setEnabled(self.task_future is None and self.agent is not None)
        self.stop_button.setEnabled(self.task_future is not None)
        self.settings_button.setEnabled(True)
        self.reload_button.setEnabled(True)
        self.theme_combo.setEnabled(True)
        self.context_list.setEnabled(history_enabled)
        self.new_context_button.setEnabled(history_enabled)
        self.rename_context_button.setEnabled(
            history_enabled and bool(self.contexts)
        )
        self.delete_context_button.setEnabled(
            history_enabled and bool(self.contexts) and not self._context_is_running()
        )
        self.sidebar_hint_label.setText(
            "History contexts are disabled in the current configuration."
            if self.settings.no_history
            else (
                f"Switch freely while {running_count} conversation(s) keep running in the background."
                if running_count
                else "Switch, create, rename, or delete saved conversation contexts."
            )
        )
        for action_bar in self.turn_action_bars:
            action_bar.setEnabled(self.task_future is None)

    def _clear_chat(self) -> None:
        self.current_assistant_card = None
        self.current_tool_card = None
        if self.loading_card is not None:
            self.loading_card.stop()
        self.loading_card = None
        self.turn_action_bars = []
        self.worker_summary_cards = []
        while self.chat_layout.count() > 1:
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                if hasattr(widget, "stop"):
                    widget.stop()
                widget.setParent(None)
                widget.deleteLater()

    def _render_history(self) -> None:
        follow_after_render = self.auto_follow_scroll
        self._rendering_history = True
        self._clear_chat()
        rendered = False

        try:
            messages = self._active_messages()
        except (OSError, ValueError) as exc:
            self._append_widget(self._status_card("History", f"Could not load history: {exc}"), animate=False)
            messages = []
            rendered = True

        if not rendered and not messages:
            self._append_widget(self._status_card("Session", "New conversation. No previous messages."), animate=False)
            rendered = True
        elif messages:
            turns = build_conversation_turns(messages)
            assistant_turn_by_index: dict[int, int] = {}
            last_assistant_index_by_turn: dict[int, int] = {}
            for turn in turns:
                for message_index, message in enumerate(turn.messages, start=turn.start_index):
                    if history_message_kind(message) == "assistant" and message.get("content"):
                        assistant_turn_by_index[message_index] = turn.turn_index
                        last_assistant_index_by_turn[turn.turn_index] = message_index

            latest_turn_index = turns[-1].turn_index if turns else None

            for message_index, message in enumerate(messages):
                kind = history_message_kind(message)
                content = message.get("content")
                if not content:
                    continue

                if kind == "user":
                    rendered = True
                    self._append_widget(
                        MessageCard(
                            title="You",
                            text=str(content),
                            theme=self.current_theme,
                            align_right=True,
                            card_name="RightCard",
                        ),
                        animate=False,
                    )
                    actions = MessageActionBar(
                        align_right=True,
                        on_delete=lambda idx=message_index: self._delete_user_message(idx),
                    )
                    actions.setEnabled(self.task_future is None)
                    self.turn_action_bars.append(actions)
                    self._append_widget(actions, animate=False)
                elif kind == "assistant":
                    rendered = True
                    self._append_widget(
                        MessageCard(
                            title="Assistant",
                            text=str(content),
                            theme=self.current_theme,
                            card_name="LeftCard",
                            markdown=True,
                        ),
                        animate=False,
                    )
                    turn_index = assistant_turn_by_index.get(message_index)
                    on_retry: Callable[[], None] | None = None
                    on_delete: Callable[[], None] | None = None
                    if turn_index is not None:
                        if (
                            latest_turn_index is not None
                            and turn_index == latest_turn_index
                            and last_assistant_index_by_turn.get(turn_index) == message_index
                        ):
                            on_retry = lambda idx=turn_index: self._retry_reply(idx)
                        on_delete = lambda idx=turn_index: self._delete_reply(idx)
                    else:
                        on_delete = lambda idx=message_index: self._delete_assistant_message(idx)

                    actions = MessageActionBar(
                        align_right=False,
                        on_retry=on_retry,
                        on_delete=on_delete,
                    )
                    actions.setEnabled(self.task_future is None)
                    self.turn_action_bars.append(actions)
                    self._append_widget(actions, animate=False)
                elif kind == "thought":
                    rendered = True
                    self._append_widget(
                        MessageCard(
                            title="Thought",
                            text=str(content),
                            theme=self.current_theme,
                            card_name="ThoughtCard",
                            body_object_name="ThoughtBody",
                            markdown=True,
                        ),
                        animate=False,
                    )
                elif kind == "tool":
                    rendered = True
                    card = ToolEventCard(action_text=f"{message.get('name', 'tool')}()")
                    card.set_observation(str(content))
                    self._append_widget(card, animate=False)

        if not rendered:
            self._append_widget(self._status_card("Session", "New conversation. No previous messages."), animate=False)
        state = self._context_state()
        for label in state.worker_order:
            worker = state.worker_streams.get(label)
            if worker is None:
                continue
            card = WorkerSummaryCard(
                label=worker.label,
                summary=worker.summary or summarize_text(worker.lines[-1] if worker.lines else worker.label, max_chars=160),
                status=worker.status,
            )
            card.set_details(worker.lines)
            card.set_expanded(worker.expanded)
            card.clicked.connect(self._toggle_worker_stream)
            self.worker_summary_cards.append(card)
            self._append_widget(card, animate=False)
        self._refresh_worker_detail_panel()
        if self.task_future is not None:
            self._show_loading_card(
                stage="Working",
                detail="This conversation is still running in the background.",
            )
        if follow_after_render:
            self._schedule_scroll_to_bottom(force=True)
        self._rendering_history = False

    def _fade_widget_in(self, widget: QtWidgets.QWidget) -> None:
        del widget

    def _fade_widget_out(
        self,
        widget: QtWidgets.QWidget,
        *,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        del widget
        if on_finished is not None:
            on_finished()

    def _append_widget(self, widget: QtWidgets.QWidget, *, animate: bool = True) -> None:
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, widget)
        if animate:
            self._fade_widget_in(widget)
        if not self._rendering_history:
            self._schedule_scroll_to_bottom()

    def _show_loading_card(self, *, stage: str, detail: str) -> None:
        if self.loading_card is None:
            self.loading_card = LoadingCard(title="Assistant", stage=stage, detail=detail)
            self._append_widget(self.loading_card)
            return
        self.loading_card.set_stage(stage, detail)

    def _hide_loading_card(self) -> None:
        if self.loading_card is None:
            return
        card = self.loading_card
        self.loading_card = None
        card.stop()

        def remove_card() -> None:
            self.chat_layout.removeWidget(card)
            card.deleteLater()

        self._fade_widget_out(card, on_finished=remove_card)

    def _send_task(self) -> None:
        self._send_prompt()

    def _send_prompt(self, prompt_override: str | None = None) -> None:
        if self.task_future is not None:
            return
        self._rebuild_agent(show_dialog=False)
        if self.agent is None:
            QtWidgets.QMessageBox.critical(
                self,
                "Mini OpenClaw",
                self.agent_error or "Agent is not ready.",
            )
            return

        prompt = (prompt_override or self.prompt_input.toPlainText()).strip()
        if not prompt:
            return

        self.prompt_input.clear()
        self.current_assistant_card = None
        self.current_tool_card = None
        self._hide_loading_card()
        self._maybe_update_context_title(prompt)
        self._append_widget(
            MessageCard(
                title="You",
                text=prompt,
                theme=self.current_theme,
                align_right=True,
                card_name="RightCard",
            )
        )
        self._show_loading_card(
            stage="Thinking",
            detail="Waiting for the model to produce the next step.",
        )
        state = self._context_state()
        state.pending_messages_snapshot = copy.deepcopy(self._active_messages())
        self._clear_worker_streams(state)
        run_id = state.next_run_id
        state.active_run_id = run_id
        state.next_run_id += 1
        context_id = self.active_context_id
        agent = self.agent
        if agent is not None:
            agent.event_handler = (
                lambda event, context_id=context_id, active_run_id=run_id: self._queue_agent_event(
                    context_id,
                    active_run_id,
                    event,
                )
            )
        state.task_future = self.executor.submit(
            self._run_agent_task,
            context_id,
            run_id,
            agent,
            prompt,
        )
        self._sync_active_runtime_refs()
        self._update_status()

    def _history_has_final_answer(self, final_answer: str) -> bool:
        normalized = final_answer.strip()
        if not normalized:
            return False
        for turn in reversed(build_conversation_turns(self._active_messages())):
            if turn.assistant_text.strip() == normalized:
                return True
        return False

    def _append_live_turn_action_bar(self) -> None:
        self._render_history()

    def _coalesce_live_assistant_into_thought(self, text: str) -> bool:
        if self.current_assistant_card is None:
            return False
        if self.current_assistant_card.text.strip() != str(text or "").strip():
            return False
        self.current_assistant_card.set_chrome(
            title="Thought",
            card_name="ThoughtCard",
        )
        self.current_assistant_card = None
        self.current_tool_card = None
        self._schedule_scroll_to_bottom()
        return True

    def _drain_queue(self) -> None:
        while True:
            try:
                context_id, run_id, item_type, payload = self.event_queue.get_nowait()
            except queue.Empty:
                break

            state = self._context_state(context_id)
            is_active_context = context_id == self.active_context_id
            if run_id != state.active_run_id:
                continue

            if item_type == "event":
                if is_active_context:
                    self._sync_active_runtime_refs()
                    self._render_agent_event(payload)
            elif item_type == "done":
                state.task_future = None
                if state.settings_revision != self.settings_revision:
                    state.agent = None
                    state.agent_error = None
                    state.settings_revision = -1
                context = self._context_by_id(context_id)
                if context is not None:
                    self.context_store.touch_context(self.contexts, context.context_id)
                    self._refresh_context_list()
                if is_active_context:
                    self._sync_active_runtime_refs()
                    self.current_tool_card = None
                    self.current_assistant_card = None
                    self._hide_loading_card()
                    if self._history_has_final_answer(str(payload)):
                        self._render_history()
                    else:
                        self._append_live_turn_action_bar()
                self._update_status()
            elif item_type == "error":
                state.task_future = None
                if state.settings_revision != self.settings_revision:
                    state.agent = None
                    state.agent_error = None
                    state.settings_revision = -1
                if is_active_context:
                    self._sync_active_runtime_refs()
                    self.current_tool_card = None
                    self.current_assistant_card = None
                    self._hide_loading_card()
                    self._render_history()
                    self._append_widget(self._status_card("Error", str(payload)))
                self._update_status()

    def _render_agent_event(self, event: AgentEvent) -> None:
        if event.kind in {
            "thought",
            "delta",
            "final",
            "action",
            "observation",
            "parallel_start",
            "parallel_action",
            "parallel_observation",
            "subagent",
        }:
            self._hide_loading_card()

        if event.kind in {"parallel_start", "parallel_action", "parallel_observation", "subagent"}:
            self._apply_worker_event(event)
            return

        if event.kind == "thought":
            if self._coalesce_live_assistant_into_thought(event.content):
                return
            self.current_assistant_card = None
            self.current_tool_card = None
            self._append_widget(
                MessageCard(
                    title="Thought",
                    text=event.content,
                    theme=self.current_theme,
                    card_name="ThoughtCard",
                    body_object_name="ThoughtBody",
                    markdown=True,
                )
            )
            return

        if event.kind == "delta":
            if self.current_assistant_card is None:
                self.current_assistant_card = MessageCard(
                    title="Assistant",
                    text="",
                    theme=self.current_theme,
                    card_name="LeftCard",
                    markdown=True,
                )
                self._append_widget(self.current_assistant_card)
            self.current_assistant_card.append_text(event.content)
            return

        if event.kind == "final":
            if self.current_assistant_card is None:
                self.current_assistant_card = MessageCard(
                    title="Assistant",
                    text=event.content,
                    theme=self.current_theme,
                    card_name="LeftCard",
                    markdown=True,
                )
                self._append_widget(self.current_assistant_card)
            elif not self.current_assistant_card.text.strip():
                self.current_assistant_card.set_text(event.content)
            self.current_assistant_card = None
            self.current_tool_card = None
            return

        if event.kind == "action":
            self.current_assistant_card = None
            self.current_tool_card = ToolEventCard(action_text=event.content)
            self._append_widget(self.current_tool_card)
            return

        if event.kind == "observation":
            if self.current_tool_card is None:
                self.current_tool_card = ToolEventCard(action_text="tool()")
                self._append_widget(self.current_tool_card)
            self.current_tool_card.set_observation(event.content)
            self.current_tool_card = None
            return

        self._append_widget(self._status_card(event.kind.title(), event.content))

    def _copy_text(self, text: str) -> None:
        if not text.strip():
            return
        QtGui.QGuiApplication.clipboard().setText(text)

    def _touch_active_context(self) -> None:
        context = self._active_context()
        if context is not None:
            self.context_store.touch_context(self.contexts, context.context_id)
            self._refresh_context_list()

    def _delete_user_message(self, message_index: int, *, confirm: bool = True) -> None:
        if self.task_future is not None:
            return
        messages = self._active_messages()
        if message_index <= 0 or message_index >= len(messages):
            return

        message = messages[message_index]
        if str(message.get("role") or "").strip().lower() != "user":
            return

        if confirm:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Delete User Message",
                f"Delete this user message?\n\n{summarize_text(str(message.get('content') or ''), max_chars=120)}",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        new_messages = list(messages[:message_index]) + list(messages[message_index + 1 :])
        self._save_active_messages(new_messages)
        self._touch_active_context()
        self._rebuild_agent(show_dialog=False)
        self._render_history()

    def _delete_assistant_message(self, message_index: int, *, confirm: bool = True) -> None:
        if self.task_future is not None:
            return
        messages = self._active_messages()
        if message_index < 0 or message_index >= len(messages):
            return

        message = messages[message_index]
        if history_message_kind(message) != "assistant":
            return

        if confirm:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Delete Assistant Message",
                f"Delete this assistant message?\n\n{summarize_text(str(message.get('content') or ''), max_chars=120)}",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        new_messages = list(messages[:message_index]) + list(messages[message_index + 1 :])
        self._save_active_messages(new_messages)
        self._touch_active_context()
        self._rebuild_agent(show_dialog=False)
        self._render_history()

    def _delete_reply(self, turn_index: int, *, confirm: bool = True) -> None:
        if self.task_future is not None:
            return
        messages = self._active_messages()
        turns = build_conversation_turns(messages)
        if turn_index < 0 or turn_index >= len(turns):
            return

        turn = turns[turn_index]
        if turn.end_index <= turn.start_index + 1:
            return
        if confirm:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Delete Assistant Reply",
                f"Delete this assistant reply?\n\n{summarize_text(turn.assistant_text, max_chars=120)}",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        new_messages = list(messages[: turn.start_index + 1]) + list(messages[turn.end_index :])
        self._save_active_messages(new_messages)
        self._touch_active_context()
        self._rebuild_agent(show_dialog=False)
        self._render_history()

    def _retry_reply(self, turn_index: int, *, confirm: bool = True, submit: bool = True) -> None:
        if self.task_future is not None:
            return
        messages = self._active_messages()
        turns = build_conversation_turns(messages)
        if turn_index < 0 or turn_index >= len(turns):
            return
        if turn_index != len(turns) - 1:
            return

        turn = turns[turn_index]
        prompt = turn.user_text.strip()
        if not prompt:
            return

        if confirm:
            answer = QtWidgets.QMessageBox.question(
                self,
                "Retry Assistant Reply",
                "Retry this reply? Existing duplicated retry history for the same latest prompt will be cleaned automatically.",
                QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No,
                QtWidgets.QMessageBox.StandardButton.No,
            )
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return

        duplicate_start = turn_index
        while duplicate_start > 0 and turns[duplicate_start - 1].user_text.strip() == prompt:
            duplicate_start -= 1

        new_messages = prune_history_from_turn(messages, duplicate_start)
        self._save_active_messages(new_messages)
        self._touch_active_context()
        self._rebuild_agent(show_dialog=False)
        self._render_history()
        if submit:
            self._send_prompt(prompt)
        else:
            self.prompt_input.setPlainText(prompt)
            self.prompt_input.setFocus()


class ToolEventCard(QtWidgets.QWidget):
    def __init__(
        self,
        *,
        action_text: str,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.summary = summarize_tool_action(action_text)
        self.is_expanded = False
        self.observation = ""

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.frame = QtWidgets.QFrame()
        self.frame.setObjectName("ToolCard")
        self.frame.setMaximumWidth(1100)
        outer.addWidget(self.frame, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        outer.addStretch(1)

        frame_layout = QtWidgets.QVBoxLayout(self.frame)
        frame_layout.setContentsMargins(16, 14, 16, 14)
        frame_layout.setSpacing(10)

        header_layout = QtWidgets.QHBoxLayout()
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(10)

        self.expand_button = QtWidgets.QToolButton()
        self.expand_button.setObjectName("ExpandButton")
        self.expand_button.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.expand_button.setArrowType(QtCore.Qt.ArrowType.RightArrow)
        self.expand_button.setText(f"Tool - {self.summary.name}")
        self.expand_button.clicked.connect(self.toggle_expanded)
        header_layout.addWidget(self.expand_button, 0)

        self.preview_label = QtWidgets.QLabel(self.summary.preview or "Running tool call")
        self.preview_label.setObjectName("SecondaryText")
        self.preview_label.setWordWrap(True)
        header_layout.addWidget(self.preview_label, 1)

        self.status_label = QtWidgets.QLabel("Running")
        self.status_label.setObjectName("StatusPill")
        header_layout.addWidget(self.status_label, 0, QtCore.Qt.AlignmentFlag.AlignRight)

        frame_layout.addLayout(header_layout)

        self.details_widget = QtWidgets.QWidget()
        details_layout = QtWidgets.QVBoxLayout(self.details_widget)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.setSpacing(10)

        call_title = QtWidgets.QLabel("Call")
        call_title.setObjectName("CardHeader")
        details_layout.addWidget(call_title)
        self.call_block = ReadOnlyCodeBlock(self.summary.raw)
        details_layout.addWidget(self.call_block)

        result_title = QtWidgets.QLabel("Result")
        result_title.setObjectName("CardHeader")
        details_layout.addWidget(result_title)
        self.result_block = ReadOnlyCodeBlock("Waiting for tool result...")
        details_layout.addWidget(self.result_block)

        self.details_widget.setVisible(False)
        self.details_widget.setMaximumHeight(0)
        self._details_animation: QtCore.QPropertyAnimation | None = None
        frame_layout.addWidget(self.details_widget)

    def toggle_expanded(self) -> None:
        self.is_expanded = not self.is_expanded
        self.expand_button.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if self.is_expanded else QtCore.Qt.ArrowType.RightArrow
        )
        self._animate_details(self.is_expanded)

    def _animate_details(self, expanded: bool) -> None:
        if self._details_animation is not None:
            self._details_animation.stop()

        target_height = max(0, self.details_widget.sizeHint().height())
        height_animation = QtCore.QPropertyAnimation(self.details_widget, b"maximumHeight", self)
        height_animation.setDuration(180)
        height_animation.setEasingCurve(QtCore.QEasingCurve.Type.InOutCubic)

        if expanded:
            self.details_widget.setVisible(True)
            height_animation.setStartValue(self.details_widget.maximumHeight())
            height_animation.setEndValue(target_height)
        else:
            height_animation.setStartValue(self.details_widget.maximumHeight())
            height_animation.setEndValue(0)

            def hide_details() -> None:
                if not self.is_expanded:
                    self.details_widget.setVisible(False)

            height_animation.finished.connect(hide_details)

        self._details_animation = height_animation
        self._details_animation.start()

    def set_observation(self, observation: str) -> None:
        self.observation = observation
        self.result_block.setPlainText(observation)
        is_error = observation.strip().lower().startswith("tool error:")
        self.status_label.setText("Error" if is_error else "Done")
        self.status_label.setObjectName("StatusPillError" if is_error else "StatusPillDone")
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self.preview_label.setText(
            summarize_text(observation or self.summary.preview, max_chars=180)
        )
        if is_error and not self.is_expanded:
            self.toggle_expanded()


def run_gui_app(settings: RuntimeSettings) -> None:
    QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")

    theme = normalize_theme_name(settings.gui_theme)
    app.setPalette(build_qt_palette(theme))
    app.setStyleSheet(build_app_stylesheet(theme))
    app.setFont(QtGui.QFont("Segoe UI", 10))

    window = MiniOpenClawWindow(settings)
    window.show()
    window.raise_()
    window.activateWindow()

    if owns_app:
        app.exec()
