from __future__ import annotations

import copy
from typing import TYPE_CHECKING
from PySide6.QtGui import QUndoCommand

if TYPE_CHECKING:
    from modules.utils.textblock import TextBlock


class ManualBreakCommand(QUndoCommand):
    """Undo/redo command for setting or removing a manual word break on a text block."""

    def __init__(self, main, blk: TextBlock, old_breaks: list, new_breaks: list):
        super().__init__()
        self.main = main
        self.blk = blk
        self.old_breaks = copy.deepcopy(old_breaks)
        self.new_breaks = copy.deepcopy(new_breaks)
        self.setText("Manual Word Break")

        text_item = getattr(main, "curr_tblock_item", None)
        self.old_text = text_item.toPlainText() if text_item else ""
        self.old_pos = (text_item.pos().x(), text_item.pos().y()) if text_item else (0.0, 0.0)
        self.old_font_size = getattr(text_item, "font_size", getattr(blk, "font_size", 20)) if text_item else 20

        self.new_text = ""
        self.new_pos = (0.0, 0.0)
        self.new_font_size = 20

    def redo(self):
        self.blk.manual_breaks = copy.deepcopy(self.new_breaks)
        self.main.text_ctrl.rerender_block(self.blk)
        text_item = getattr(self.main, "curr_tblock_item", None)
        if text_item:
            self.new_text = text_item.toPlainText()
            self.new_pos = (text_item.pos().x(), text_item.pos().y())
            self.new_font_size = getattr(text_item, "font_size", 20)
        try:
            self.main.mark_project_dirty()
        except Exception:
            pass

    def undo(self):
        self.blk.manual_breaks = copy.deepcopy(self.old_breaks)
        self.main.text_ctrl.rerender_block(self.blk)
        try:
            self.main.mark_project_dirty()
        except Exception:
            pass
