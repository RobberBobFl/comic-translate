from __future__ import annotations

from typing import List, Dict, Any, Optional
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt


class ManualBreakItemWidget(QtWidgets.QWidget):
    """Custom row widget for a hyphenation break option."""

    def __init__(self, display_text: str, is_valid: bool, hint: str, is_active: bool = False, parent=None):
        super().__init__(parent)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(8)

        self.text_label = QtWidgets.QLabel(display_text)
        if is_active:
            self.text_label.setStyleSheet("font-weight: bold; color: #4ade80;")
        elif is_valid:
            self.text_label.setStyleSheet("font-weight: bold; color: #ffffff;")
        else:
            self.text_label.setStyleSheet("color: #999999;")
        layout.addWidget(self.text_label, 1)

        if hint:
            self.hint_label = QtWidgets.QLabel(hint)
            if is_valid:
                self.hint_label.setStyleSheet(
                    "background: rgba(76, 175, 80, 0.2); color: #86efac; border-radius: 4px; padding: 1px 6px; font-size: 11px;"
                )
            else:
                self.hint_label.setStyleSheet(
                    "background: rgba(239, 68, 68, 0.15); color: #fca5a5; border-radius: 4px; padding: 1px 6px; font-size: 11px;"
                )
            layout.addWidget(self.hint_label)
        elif is_active:
            self.active_label = QtWidgets.QLabel("Текущий")
            self.active_label.setStyleSheet(
                "background: rgba(59, 130, 246, 0.2); color: #93c5fd; border-radius: 4px; padding: 1px 6px; font-size: 11px;"
            )
            layout.addWidget(self.active_label)


class ManualBreakPopup(QtWidgets.QDialog):
    """Lightweight Dayu-styled popup for choosing a word hyphenation split point."""

    break_selected = QtCore.Signal(object)  # emits break_offset (int or None)

    def __init__(
        self,
        word: str,
        options: List[Dict[str, Any]],
        current_break_offset: Optional[int] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ):
        super().__init__(parent)
        self.word = word
        self.options = options
        self.current_break_offset = current_break_offset

        # Window styling
        self.setWindowFlags(Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
        self.setMinimumWidth(280)
        self.setMaximumHeight(340)

        self.setStyleSheet("""
            QDialog {
                background-color: #232427;
                border: 1px solid rgba(127, 127, 127, 0.45);
                border-radius: 8px;
            }
            QListWidget {
                background: transparent;
                border: none;
                outline: none;
            }
            QListWidget::item {
                border-radius: 4px;
                padding: 2px 4px;
            }
            QListWidget::item:selected {
                background-color: rgba(59, 130, 246, 0.35);
            }
            QListWidget::item:hover {
                background-color: rgba(255, 255, 255, 0.08);
            }
        """)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        # Header
        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(6, 4, 6, 4)
        title = QtWidgets.QLabel(f"Перенос: {word}")
        title.setStyleSheet("font-weight: bold; color: #e2e8f0; font-size: 12px;")
        header.addWidget(title)
        header.addStretch()
        hint = QtWidgets.QLabel("Esc — закрыть")
        hint.setStyleSheet("color: #71717a; font-size: 10px;")
        header.addWidget(hint)
        layout.addLayout(header)

        # Separator
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
        line.setStyleSheet("color: rgba(127, 127, 127, 0.25);")
        layout.addWidget(line)

        # Options list
        self.list_widget = QtWidgets.QListWidget(self)
        self.list_widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.list_widget.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        select_row = 0
        for row, opt in enumerate(self.options):
            b_off = opt.get("break_offset")
            is_active = (b_off == current_break_offset)
            if is_active:
                select_row = row

            item = QtWidgets.QListWidgetItem(self.list_widget)
            item.setData(Qt.ItemDataRole.UserRole, b_off)
            row_widget = ManualBreakItemWidget(
                display_text=opt.get("display", ""),
                is_valid=bool(opt.get("valid", True)),
                hint=opt.get("hint", ""),
                is_active=is_active,
            )
            item.setSizeHint(row_widget.sizeHint())
            self.list_widget.addItem(item)
            self.list_widget.setItemWidget(item, row_widget)

        layout.addWidget(self.list_widget, 1)

        self.list_widget.setCurrentRow(select_row)
        self.list_widget.itemClicked.connect(self._on_item_clicked)

    def _on_item_clicked(self, item: QtWidgets.QListWidgetItem):
        break_offset = item.data(Qt.ItemDataRole.UserRole)
        self.break_selected.emit(break_offset)
        self.accept()

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            item = self.list_widget.currentItem()
            if item is not None:
                self._on_item_clicked(item)
            else:
                self.accept()
        elif key == Qt.Key.Key_Escape:
            self.reject()
        elif key == Qt.Key.Key_Up:
            cur = self.list_widget.currentRow()
            if cur > 0:
                self.list_widget.setCurrentRow(cur - 1)
            event.accept()
        elif key == Qt.Key.Key_Down:
            cur = self.list_widget.currentRow()
            if cur < self.list_widget.count() - 1:
                self.list_widget.setCurrentRow(cur + 1)
            event.accept()
        else:
            super().keyPressEvent(event)
