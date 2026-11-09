from __future__ import annotations

import os
import copy
import numpy as np
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets
from PySide6.QtGui import QColor, QTextCursor, QTextOption

from app.ui.commands.textformat import TextFormatCommand
from app.ui.commands.box import AddTextItemCommand, ResizeBlocksCommand
from app.ui.commands.text_edit import TextEditCommand
from app.ui.canvas.text_item import TextBlockItem
from app.ui.canvas.text.text_item_properties import (
    TextItemProperties,
    set_center_v_margin,
)

from modules.utils.textblock import TextBlock, ensure_block_id
from modules.rendering.render import TextRenderingSettings, manual_wrap, is_vertical_block, pyside_word_wrap, render_box_for_block
from modules.utils.pipeline_config import font_selected
from modules.utils.language_utils import get_language_code, get_layout_direction, is_no_space_lang
from modules.utils.language_utils import to_canonical_language_name
from modules.utils.image_utils import get_smart_text_color
from modules.utils.common_utils import is_close
from modules.utils.translator_utils import format_translations, is_renderable_translation
from modules.translation.processor import Translator
from modules.translation.base import LLMTranslation
from app.ui.rephrase_dialog import RephraseDialog

if TYPE_CHECKING:
    from controller import ComicTranslate


def fit_and_center_text_item(text_item: "TextBlockItem", bw: float, bh: float,
                             min_font: float, alignment, max_font: float = 0.0) -> None:
    if getattr(text_item, "_is_smart_layout", False):
        return
    """Shrink the font (if needed) so the wrapped text fits ``bw`` x ``bh``, then
    grow it back up to ``max_font`` when the box has spare room (so re-translated
    text fills the bubble instead of staying at a stale small size), and
    vertically center it inside the box via a top margin on the root frame.

    QTextBlockFormat top margins are ignored by Qt for the first paragraph of a
    document, so the margin goes on the root frame, whose top margin the layout
    engine honors. The margin is clamped to >= 0: when the text still overflows
    at the minimum font size it stays top-aligned instead of feeding Qt a
    negative frame margin (which collapses the layout). ``text_item`` must
    already have its width set to ``bw``. Growth is skipped when ``max_font``
    is <= 0.
    """
    while text_item.font_size > min_font:
        doc_w = text_item.document().size().width()
        doc_h = text_item.document().size().height()
        if doc_w <= bw and doc_h <= bh:
            break
        text_item.set_font_size(text_item.font_size - 0.5)

    if max_font > 0:
        while text_item.font_size < max_font:
            probe = min(text_item.font_size + 0.5, max_font)
            prev_size = text_item.font_size
            text_item.set_font_size(probe)
            doc_w = text_item.document().size().width()
            doc_h = text_item.document().size().height()
            if doc_w > bw or doc_h > bh:
                text_item.set_font_size(prev_size)
                break

    text_height = text_item.document().size().height()
    extra = max(0.0, (bh - text_height) / 2.0)
    set_center_v_margin(text_item.document(), extra)
    text_item.update()


class TextController:
    def __init__(self, main: ComicTranslate):
        self.main = main

        # List of widgets to block signals for during manual rendering
        self.widgets_to_block = [
            self.main.font_dropdown,
            self.main.font_size_dropdown,
            self.main.line_spacing_dropdown,
            self.main.block_font_color_button,
            self.main.outline_font_color_button,
            self.main.outline_width_dropdown,
            self.main.outline_checkbox
        ]
        self._text_change_timer = QtCore.QTimer(self.main)
        self._text_change_timer.setSingleShot(True)
        self._text_change_timer.setInterval(400)
        self._text_change_timer.timeout.connect(self._commit_pending_text_command)
        self._pending_text_command = None
        self._last_item_text = {}
        self._last_item_html = {}
        self._suspend_text_command = False
        self._is_updating_from_edit = False
        self._render_macro_stack = None
        # TextFormatCommand snapshots taken on sliderPressed while the
        # curvature slider is being dragged; released finalizes and pushes
        # them as one undo step.
        self._curvature_drag = None

    def connect_text_item_signals(self, text_item: TextBlockItem, force_reconnect: bool = False):
        if getattr(text_item, "_ct_signals_connected", False) and not force_reconnect:
            return

        if force_reconnect:
            try:
                text_item.item_selected.disconnect(self.on_text_item_selected)
            except (TypeError, RuntimeError):
                pass
            try:
                text_item.item_deselected.disconnect(self.on_text_item_deselected)
            except (TypeError, RuntimeError):
                pass
            if hasattr(text_item, "_ct_text_changed_slot"):
                try:
                    text_item.text_changed.disconnect(text_item._ct_text_changed_slot)
                except (TypeError, RuntimeError):
                    pass
            try:
                text_item.text_highlighted.disconnect(self.set_values_from_highlight)
            except (TypeError, RuntimeError):
                pass
            try:
                text_item.change_undo.disconnect(self.main.rect_item_ctrl.rect_change_undo)
            except (TypeError, RuntimeError):
                pass
            try:
                text_item.change_undo.disconnect(self.main.rect_item_ctrl.text_overlay_change_undo)
            except (TypeError, RuntimeError):
                pass
            try:
                text_item.manual_break_requested.disconnect()
            except (TypeError, RuntimeError):
                pass

        if not hasattr(text_item, "_ct_text_changed_slot"):
            text_item._ct_text_changed_slot = (
                lambda text, ti=text_item: self.update_text_block_from_item(ti, text)
            )

        text_item.item_selected.connect(self.on_text_item_selected)
        text_item.item_deselected.connect(self.on_text_item_deselected)
        text_item.text_changed.connect(text_item._ct_text_changed_slot)
        text_item.text_highlighted.connect(self.set_values_from_highlight)
        # A TextBlockItem is a rendered-text overlay: moving it must not clear
        # the block's source/translated text or its bubble region. Routing to
        # text_overlay_change_undo keeps that data intact (see rect_item.py).
        text_item.change_undo.connect(self.main.rect_item_ctrl.text_overlay_change_undo)
        text_item.manual_break_requested.connect(
            lambda ti=text_item: self.open_manual_break_dialog(source_widget="canvas")
        )
        self._last_item_text[text_item] = text_item.toPlainText()
        self._last_item_html[text_item] = text_item.document().toHtml()
        text_item._ct_signals_connected = True

    def clear_text_edits(self):
        self.main.curr_tblock = None
        self.main.curr_tblock_item = None
        self.main.s_text_edit.clear()
        self.main.t_text_edit.clear()

    def on_blk_rendered(self, text: str, font_size: int, blk: TextBlock, image_path: str):
        if not self.main.webtoon_mode:
            if self.main.curr_img_idx < 0 or self.main.curr_img_idx >= len(self.main.image_files):
                return
            current_file = self.main.image_files[self.main.curr_img_idx]
            if os.path.normcase(current_file) != os.path.normcase(image_path):
                return

        if not self.main.image_viewer.hasPhoto():
            print("No main image to add to.")
            return

        target_lang = self.main.lang_mapping.get(self.main.t_combo.currentText(), None)
        trg_lng_cd = get_language_code(target_lang)

        render_settings = self.render_settings()
        font_family = render_settings.font_family
        text_color_str = render_settings.color
        text_color = QColor(text_color_str)

        # Smart Color Override
        text_color = get_smart_text_color(blk.font_color, text_color)

        id = render_settings.alignment_id
        alignment = self.main.button_to_alignment[id]
        line_spacing = float(render_settings.line_spacing)
        outline_color_str = render_settings.outline_color
        outline_color = QColor(outline_color_str) if self.main.outline_checkbox.isChecked() else None
        outline_width = float(render_settings.outline_width)
        bold = render_settings.bold
        italic = render_settings.italic
        underline = render_settings.underline
        direction = render_settings.direction
        vertical = is_vertical_block(blk, trg_lng_cd)

        # Letter / word spacing (px). Editable dropdowns, so any value can be
        # typed: negatives tighten, fractions are honoured as-is.
        try:
            letter_spacing = float(self.main.letter_spacing_dropdown.currentText())
        except (TypeError, ValueError):
            letter_spacing = 0.0
        try:
            word_spacing = float(self.main.word_spacing_dropdown.currentText())
        except (TypeError, ValueError):
            word_spacing = 0.0

        properties = TextItemProperties(
            text=text,
            font_family=font_family,
            font_size=font_size,
            text_color=text_color,
            alignment=alignment,
            line_spacing=line_spacing,
            outline_color=outline_color,
            outline_width=outline_width,
            bold=bold,
            italic=italic,
            underline=underline,
            direction=direction,
            position=(blk.xyxy[0], blk.xyxy[1]),
            rotation=blk.angle,
            vertical=vertical,
            block_id=ensure_block_id(blk),
            letter_spacing=letter_spacing,
            word_spacing=word_spacing,
            curvature=float(self.main.curvature_slider.value()),
        )

        # Anchor the translation to the speech bubble (when detected) instead of
        # the tight text-line box: bubbles keep their xyxy at the bubble's top,
        # so using it would pin the text to the top. render_box_for_block returns
        # the (shrunk) bubble box for bubble text and falls back to xyxy otherwise.
        layout_info = getattr(blk, "_render_layout_info", None)
        is_smart = bool(layout_info and layout_info.get("is_smart"))

        if is_smart:
            try:
                bx, by = layout_info["position"]
                bw = layout_info["width"]
                bh = layout_info["height"]
                properties.position = (bx, by)
                properties.width = bw
                properties.v_margin = 0.0
                if "line_spacing" in layout_info:
                    properties.line_spacing = float(layout_info["line_spacing"])
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning("Failed to unpack smart layout info: %s, falling back to legacy", e)
                is_smart = False

        if not is_smart:
            bx, by, bw, bh = render_box_for_block(blk, getattr(self.main, 'blk_list', None))
            properties.position = (bx, by)
            if not vertical:
                properties.width = bw

        self._suspend_text_command = True
        try:
            text_item = self.main.image_viewer.add_text_item(properties)
            if is_smart:
                text_item._is_smart_layout = True
                try:
                    opt = text_item.document().defaultTextOption()
                    opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
                    text_item.document().setDefaultTextOption(opt)
                    text_item.document().setDocumentMargin(0.0)
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).warning("Failed to set WrapAtWordBoundaryOrAnywhere on smart text item: %s", e)
            text_item.set_plain_text(text)
            text_item._render_box = (bx, by, bw, bh)
        except Exception as e:
            # Fallback guard: never leave block without text on canvas
            import logging
            logging.getLogger(__name__).warning("Failed to render text item: %s", e, exc_info=True)
            self._suspend_text_command = False
            return
        finally:
            self._suspend_text_command = False

        # Vertically center the text inside the bubble and shrink the font if it
        # would overflow, so the translation sits in the middle of the bubble
        # for every block (rotated included). Vertical text is laid out by the
        # VerticalTextDocumentLayout, which centers it on its own axis.
        if not vertical and bw and bh:
            if not is_smart:
                # In fixed mode render_settings() already pinned min == max to the
                # toolbar size, so honour that here too instead of the block's own
                # min_font_size (which would let the text shrink anyway).
                if render_settings.max_font_size > 0 and \
                   render_settings.min_font_size == render_settings.max_font_size:
                    min_font = float(render_settings.min_font_size)
                else:
                    min_font = max(1.0, blk.min_font_size if blk.min_font_size > 0 else 4.0)
                fit_and_center_text_item(text_item, bw, bh, min_font, alignment,
                                         render_settings.max_font_size)

        # Update or append the block in the main controller's blk_list
        existing_idx = next(
            (
                i for i, b in enumerate(self.main.blk_list)
                if is_close(b.xyxy[0], blk.xyxy[0], 5) and is_close(b.xyxy[1], blk.xyxy[1], 5)
                and is_close(b.angle, blk.angle, 1)
            ),
            None
        )
        if existing_idx is not None:
            self.main.blk_list[existing_idx] = blk
        else:
            self.main.blk_list.append(blk)

        command = AddTextItemCommand(self.main, text_item)
        self.main.push_command(command)

    def on_text_item_selected(self, text_item: TextBlockItem):
        self._commit_pending_text_command()
        self.main.curr_tblock_item = text_item
        self._last_item_text[text_item] = text_item.toPlainText()
        self._last_item_html[text_item] = text_item.document().toHtml()

        self.main.curr_tblock = self._find_text_block_for_item(text_item)

        # Update both s_text_edit and t_text_edit
        if self.main.curr_tblock:
            self.main.s_text_edit.blockSignals(True)
            self.main.s_text_edit.setPlainText(self.main.curr_tblock.text)
            self.main.s_text_edit.blockSignals(False)

        self.main.t_text_edit.blockSignals(True)
        self.main.t_text_edit.setPlainText(text_item.toPlainText())
        self.main.t_text_edit.blockSignals(False)

        self.set_values_for_blk_item(text_item)

    def on_text_item_deselected(self):
        self._commit_pending_text_command()
        selected_items = self.main.image_viewer.get_selected_text_items()
        if selected_items:
            if self.main.curr_tblock_item not in selected_items:
                self.on_text_item_selected(selected_items[-1])
            return
        self.clear_text_edits()

    def _selected_text_items(self) -> list[TextBlockItem]:
        selected_items = self.main.image_viewer.get_selected_text_items()
        if selected_items:
            return selected_items
        return [self.main.curr_tblock_item] if self.main.curr_tblock_item else []

    def _transfer_panel_selection_to_item(self, item: TextBlockItem) -> bool:
        """Carry over the panel (t_text_edit) text selection to the canvas item's
        cursor so that formatting applied from the toolbar hits that span instead
        of the whole block.

        Returns True when a panel selection was transferred.
        """
        panel = self.main.t_text_edit
        if not isinstance(item, TextBlockItem):
            return False
        panel_cursor = panel.textCursor()
        if not panel_cursor.hasSelection():
            return False
        # The panel mirrors the item's plain text, so offsets line up with the
        # document positions of the item. Setting the cursor without entering
        # editing mode is enough: mergeCharFormat() works on the stored cursor,
        # and the item does not get stuck intercepting keyboard input (which
        # would block later panel selections for the same block).
        plain = item.toPlainText()
        start = max(0, min(panel_cursor.selectionStart(), len(plain)))
        end = max(0, min(panel_cursor.selectionEnd(), len(plain)))
        if start >= end:
            return False
        cursor = item.textCursor()
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)
        return True

    def _apply_format_to_selected(self, macro_name: str, apply_fn):
        # Selected blocks only: with nothing selected there is no target, so
        # the control must not fall back to every block on the page.
        items = self._selected_text_items()
        if not items:
            return

        # A panel selection only makes sense for a single target block.
        if len(items) == 1:
            self._transfer_panel_selection_to_item(items[0])

        commands = []
        for item in items:
            command = TextFormatCommand(self.main.image_viewer, item)
            apply_fn(item)
            command.finalize_new_state()
            commands.append(command)

        stack = self.main.undo_group.activeStack()
        if stack is None:
            return

        if len(commands) > 1:
            stack.beginMacro(macro_name)
        try:
            for command in commands:
                stack.push(command)
        finally:
            if len(commands) > 1:
                stack.endMacro()

        if self.main.curr_tblock_item in items:
            self._refresh_toolbar_for_item(self.main.curr_tblock_item)

    def update_text_block(self):
        if self.main.curr_tblock:
            self.main.curr_tblock.text = self.main.s_text_edit.toPlainText()
            self.main.curr_tblock.translation = self.main.t_text_edit.toPlainText()
            self.main.mark_project_dirty()

    def update_text_block_from_edit(self):
        self._is_updating_from_edit = True
        try:
            new_text = self.main.t_text_edit.toPlainText()
            old_translation = None
            old_item_text = None
            if self.main.curr_tblock:
                old_translation = self.main.curr_tblock.translation
                self.main.curr_tblock.translation = new_text
                from modules.rendering.manual_breaks import validate_and_reconcile_manual_breaks
                self.main.curr_tblock.manual_breaks = validate_and_reconcile_manual_breaks(
                    new_text, getattr(self.main.curr_tblock, "manual_breaks", [])
                )

            if self.main.curr_tblock_item and self.main.curr_tblock_item in self.main.image_viewer._scene.items():
                old_item_text = self.main.curr_tblock_item.toPlainText()
                cursor_position = self.main.t_text_edit.textCursor().position()
                self._apply_text_item_text_delta(self.main.curr_tblock_item, new_text)

                # Restore cursor position
                cursor = self.main.t_text_edit.textCursor()
                cursor.setPosition(cursor_position)
                self.main.t_text_edit.setTextCursor(cursor)
            if (old_translation is None or old_translation == new_text) and (
                old_item_text is None or old_item_text == new_text
            ):
                return
        finally:
            self._is_updating_from_edit = False

    def update_text_block_from_item(self, text_item: TextBlockItem, new_text: str):
        if self._suspend_text_command:
            return
        blk = self._find_text_block_for_item(text_item)
        if blk:
            blk.translation = new_text

        if self.main.curr_tblock_item == text_item and not self._is_updating_from_edit:
            self.main.curr_tblock = blk
            self.main.t_text_edit.blockSignals(True)
            self.main.t_text_edit.setPlainText(new_text)
            self.main.t_text_edit.blockSignals(False)

        self._schedule_text_change_command(text_item, new_text, blk)

    def _apply_text_item_text_delta(self, text_item: TextBlockItem, new_text: str):
        old_text = text_item.toPlainText()
        if old_text == new_text:
            return

        prefix = 0
        max_prefix = min(len(old_text), len(new_text))
        while prefix < max_prefix and old_text[prefix] == new_text[prefix]:
            prefix += 1

        suffix = 0
        max_suffix = min(len(old_text) - prefix, len(new_text) - prefix)
        while suffix < max_suffix and old_text[-(suffix + 1)] == new_text[-(suffix + 1)]:
            suffix += 1

        old_mid_end = len(old_text) - suffix
        new_mid_end = len(new_text) - suffix
        old_mid = old_text[prefix:old_mid_end]
        new_mid = new_text[prefix:new_mid_end]

        doc = text_item.document()
        cursor = QTextCursor(doc)
        insert_format = None

        if old_text:
            if prefix < len(old_text):
                cursor.setPosition(prefix)
                insert_format = cursor.charFormat()
            elif prefix > 0:
                cursor.setPosition(prefix - 1)
                insert_format = cursor.charFormat()

        cursor.beginEditBlock()
        if old_mid:
            cursor.setPosition(prefix)
            cursor.setPosition(prefix + len(old_mid), QTextCursor.KeepAnchor)
            cursor.removeSelectedText()
        if new_mid:
            cursor.setPosition(prefix)
            if insert_format is not None:
                cursor.setCharFormat(insert_format)
            cursor.insertText(new_mid)
        cursor.endEditBlock()

    def save_src_trg(self):
        source_lang = to_canonical_language_name(self.main.s_combo.currentText(), self.main.lang_mapping)
        target_lang = to_canonical_language_name(self.main.t_combo.currentText(), self.main.lang_mapping)
        
        if self.main.curr_img_idx >= 0:
            current_file = self.main.image_files[self.main.curr_img_idx]
            self.main.image_states[current_file]['source_lang'] = source_lang
            self.main.image_states[current_file]['target_lang'] = target_lang

        target_en = self.main.lang_mapping.get(target_lang, target_lang)
        t_direction = get_layout_direction(target_en)
        t_text_option = self.main.t_text_edit.document().defaultTextOption()
        t_text_option.setTextDirection(t_direction)
        self.main.t_text_edit.document().setDefaultTextOption(t_text_option)

        if self.main.curr_img_idx >= 0:
            self.main.mark_project_dirty()

    def set_src_trg_all(self):
        source_lang = to_canonical_language_name(self.main.s_combo.currentText(), self.main.lang_mapping)
        target_lang = to_canonical_language_name(self.main.t_combo.currentText(), self.main.lang_mapping)
        for image_path in self.main.image_files:
            self.main.image_states[image_path]['source_lang'] = source_lang
            self.main.image_states[image_path]['target_lang'] = target_lang
        if self.main.image_files:
            self.main.mark_project_dirty()

    def change_all_blocks_size(self, diff: int):
        if len(self.main.blk_list) == 0:
            return
        command = ResizeBlocksCommand(self.main, self.main.blk_list, diff)
        stack = self.main.undo_group.activeStack()
        if stack:
            stack.push(command)
        else:
            command.redo()
            self.main.mark_project_dirty()

    def _find_text_block_for_item(self, text_item: TextBlockItem) -> TextBlock | None:
        if not text_item:
            return None

        # Prefer the block whose bubble region contains the center of the text
        # overlay. This survives the overlay being manually dragged within (or
        # just outside) its bubble, since blk.xyxy keeps tracking the bubble.
        center = text_item.mapToScene(text_item.boundingRect().center())
        cx, cy = center.x(), center.y()
        match = next(
            (
                blk for blk in self.main.blk_list
                if blk.xyxy[0] <= cx <= blk.xyxy[2] and blk.xyxy[1] <= cy <= blk.xyxy[3]
            ),
            None,
        )
        if match is not None:
            return match

        # Fallback: exact top-left + rotation match (handles edge cases where the
        # overlay center lands outside every block's region).
        x1, y1 = int(text_item.pos().x()), int(text_item.pos().y())
        rotation = text_item.rotation()
        return next(
            (
                blk for blk in self.main.blk_list
                if is_close(blk.xyxy[0], x1, 5)
                and is_close(blk.xyxy[1], y1, 5)
                and is_close(blk.angle, rotation, 1)
            ),
            None
        )

    def _schedule_text_change_command(self, text_item: TextBlockItem, new_text: str, blk: TextBlock | None):
        if self._suspend_text_command:
            return

        pending = self._pending_text_command
        if pending and pending['item'] is not text_item:
            self._commit_pending_text_command()
            pending = None

        new_html = text_item.document().toHtml()
        if pending is None:
            old_text = self._last_item_text.get(text_item, new_text)
            old_html = self._last_item_html.get(text_item, new_html)
            if old_text == new_text:
                self._last_item_text[text_item] = new_text
                self._last_item_html[text_item] = new_html
                return
            pending = {
                'item': text_item,
                'old_text': old_text,
                'new_text': new_text,
                'old_html': old_html,
                'new_html': new_html,
                'blk': blk,
            }
            self._pending_text_command = pending
        else:
            pending['new_text'] = new_text
            pending['new_html'] = new_html
            pending['blk'] = blk

        self._last_item_text[text_item] = new_text
        self._last_item_html[text_item] = new_html
        self._text_change_timer.start()

    def _commit_pending_text_command(self):
        if not self._pending_text_command:
            return
        self._text_change_timer.stop()
        pending = self._pending_text_command
        self._pending_text_command = None

        if pending['old_text'] == pending['new_text']:
            return

        command = TextEditCommand(
            self.main,
            pending['item'],
            pending['old_text'],
            pending['new_text'],
            old_html=pending.get('old_html'),
            new_html=pending.get('new_html'),
            blk=pending['blk']
        )
        stack = self.main.undo_group.activeStack()
        if stack:
            stack.push(command)
        else:
            command.redo()
            self.main.mark_project_dirty()

    def apply_text_from_command(self, text_item: TextBlockItem, text: str,
                                html: str | None = None, blk: TextBlock | None = None):
        self._suspend_text_command = True
        try:
            if text_item and text_item in self.main.image_viewer._scene.items():
                if html is not None:
                    if text_item.document().toHtml() != html:
                        text_item.document().setHtml(html)
                elif text_item.toPlainText() != text:
                    text_item.set_plain_text(text)
            if blk is None:
                blk = self._find_text_block_for_item(text_item)
            if blk:
                blk.translation = text
            if self.main.curr_tblock_item == text_item:
                self.main.curr_tblock = blk
                # Only update if the text is actually different to avoid cursor reset
                if self.main.t_text_edit.toPlainText() != text:
                    self.main.t_text_edit.blockSignals(True)
                    self.main.t_text_edit.setPlainText(text)
                    self.main.t_text_edit.blockSignals(False)
        finally:
            self._suspend_text_command = False
        if text_item:
            self._last_item_text[text_item] = text
            self._last_item_html[text_item] = text_item.document().toHtml()

    # Formatting actions
    def on_font_dropdown_change(self, font_family: str):
        if self._selected_text_items() and font_family:
            font_size = int(self.main.font_size_dropdown.currentText())
            self._apply_format_to_selected(
                "change_text_font",
                lambda item: item.set_font(font_family, font_size),
            )

    def on_font_size_change(self, font_size: str):
        if self._selected_text_items() and font_size:
            font_size = float(font_size)
            self._apply_format_to_selected(
                "change_text_font_size",
                lambda item: item.set_font_size(font_size),
            )

    def on_line_spacing_change(self, line_spacing: str):
        if self.main.curr_tblock_item and line_spacing:
            spacing = float(line_spacing)
            self._apply_format_to_selected(
                "change_text_line_spacing",
                lambda item: item.set_line_spacing(spacing),
            )

    def _on_spacing_change(self, kind: str, value: str):
        """Shared handler for letter/word spacing.

        ``kind`` is 'letter' or 'word'. The dropdowns are editable, so
        currentTextChanged fires on every keystroke: '-', '1.' etc. are valid
        prefixes but not parseable yet. Ignore those rather than crashing; the
        final value is applied when the user finishes typing.
        """
        if not value:
            return
        try:
            # No clamping: negatives tighten the text, fractions are honoured.
            px = float(value)
        except (TypeError, ValueError):
            return

        def _apply(item):
            if kind == "letter":
                item.letter_spacing = px
            else:
                item.word_spacing = px
            # Re-apply the document font so the new spacing takes effect, then
            # re-fit/re-center against the original render box so the text
            # still fills the bubble.
            item.apply_spacing()
            box = getattr(item, "_render_box", None)
            if box is None:
                # Item was not created by on_blk_rendered (e.g. a legacy
                # project): fall back to the current geometry.
                bx, by = item.pos().x(), item.pos().y()
                bw = item.textWidth()
                bh = (item.contentBoundingRect().height()
                      if hasattr(item, "contentBoundingRect")
                      else item.boundingRect().height())
                box = (bx, by, bw, bh)
            bx, by, bw, bh = box

            item.setTextWidth(bw)

            min_font = max(1.0, getattr(item, "font_size", 20.0) * 0.25)
            max_font = 0.0
            render_settings = self.render_settings()
            if render_settings.max_font_size > 0 and \
               render_settings.min_font_size == render_settings.max_font_size:
                min_font = float(render_settings.min_font_size)
                max_font = float(render_settings.max_font_size)
            fit_and_center_text_item(item, bw, bh, min_font,
                                     item.alignment, max_font)
            item.update()

        # Selected blocks only (multi-select included). With no selection the
        # dropdown just records the value as the default for the next rendered
        # block (on_blk_rendered reads it) — it must NOT rewrite every block
        # on the page, matching the other formatting dropdowns.
        self._apply_format_to_selected(
            f"change_text_{kind}_spacing",
            _apply,
        )

    def on_letter_spacing_change(self, spacing: str):
        self._on_spacing_change("letter", spacing)

    def on_word_spacing_change(self, spacing: str):
        self._on_spacing_change("word", spacing)

    def on_curvature_slider_pressed(self):
        """Snapshot undo state at the start of a drag so the whole slide is
        one undo step (valueChanged fires on every pixel of movement).

        With no selection the snapshot is empty: the drag must not grab every
        block on the page (same rule as the other toolbar controls)."""
        items = self._selected_text_items()
        if len(items) == 1:
            self._transfer_panel_selection_to_item(items[0])
        self._curvature_drag = [
            (TextFormatCommand(self.main.image_viewer, item), item)
            for item in items
        ]

    def on_curvature_change(self, value: int):
        """Slider moved. During a drag the snapshots from sliderPressed are
        mutated in place; otherwise (keyboard, programmatic) this is a
        one-shot change with its own undo command."""
        try:
            value = max(-100, min(100, int(value)))
        except (TypeError, ValueError):
            return
        self.main.curvature_value_label.setText(str(value))

        if self._curvature_drag is not None:
            for _command, item in self._curvature_drag:
                item.set_curvature(value)
            return

        self._apply_format_to_selected(
            "change_text_curvature",
            lambda item: item.set_curvature(value),
        )

    def on_curvature_slider_released(self):
        drag = self._curvature_drag
        self._curvature_drag = None
        if not drag:
            return

        commands = []
        for command, _item in drag:
            command.finalize_new_state()
            if command.old_dict.get('curvature') != command.new_dict.get('curvature'):
                commands.append(command)
        if not commands:
            return

        stack = self.main.undo_group.activeStack()
        if stack is None:
            return
        if len(commands) > 1:
            stack.beginMacro("change_text_curvature")
        try:
            for command in commands:
                stack.push(command)
        finally:
            if len(commands) > 1:
                stack.endMacro()

    def _set_curvature_slider(self, value):
        """Show a curvature value in the toolbar without triggering the
        change signal (which would push an undo command)."""
        if value is None:
            return
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        slider = self.main.curvature_slider
        slider.blockSignals(True)
        try:
            rounded = int(round(value))
            slider.setValue(rounded)
            self.main.curvature_value_label.setText(str(rounded))
        finally:
            slider.blockSignals(False)

    def _refresh_curvature(self, item=None, props=None):
        """Sync the curvature slider from an item or props dict."""
        if item is not None:
            curvature = getattr(item, "curvature", None)
        elif props is not None:
            curvature = (props.get('curvature') if isinstance(props, dict)
                         else getattr(props, 'curvature', None))
        else:
            return
        self._set_curvature_slider(curvature)

    def on_font_color_change(self):
        font_color = self.main.get_color()
        if font_color and font_color.isValid():
            self.main.block_font_color_button.setStyleSheet(
                f"background-color: {font_color.name()}; border: none; border-radius: 5px;"
            )
            self.main.block_font_color_button.setProperty('selected_color', font_color.name())
            if self._selected_text_items():
                self._apply_format_to_selected(
                    "change_text_color",
                    lambda item: item.set_color(font_color),
                )

    def left_align(self):
        if self.main.curr_tblock_item:
            item = self.main.curr_tblock_item
            command = TextFormatCommand(self.main.image_viewer, item)
            item.set_alignment(QtCore.Qt.AlignmentFlag.AlignLeft)
            command.finalize_new_state()
            self.main.push_command(command)

    def center_align(self):
        if self.main.curr_tblock_item:
            item = self.main.curr_tblock_item
            command = TextFormatCommand(self.main.image_viewer, item)
            item.set_alignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            command.finalize_new_state()
            self.main.push_command(command)

    def right_align(self):
        if self.main.curr_tblock_item:
            item = self.main.curr_tblock_item
            command = TextFormatCommand(self.main.image_viewer, item)
            item.set_alignment(QtCore.Qt.AlignmentFlag.AlignRight)
            command.finalize_new_state()
            self.main.push_command(command)

    def _set_spacing_dropdown(self, dropdown, value):
        """Show a spacing value in the toolbar without triggering the change
        signal (which would push an undo command)."""
        if value is None:
            return
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        dropdown.blockSignals(True)
        try:
            # Preserve fractional values instead of truncating to int.
            text = str(int(value)) if value.is_integer() else str(value)
            dropdown.setCurrentText(text)
        finally:
            dropdown.blockSignals(False)

    def _refresh_spacing_dropdowns(self, item=None, props=None):
        """Sync the letter/word spacing dropdowns from an item or props dict."""
        if item is not None:
            letter = getattr(item, "letter_spacing", None)
            word = getattr(item, "word_spacing", None)
        elif props is not None:
            letter = props.get('letter_spacing') if isinstance(props, dict) else getattr(props, 'letter_spacing', None)
            word = props.get('word_spacing') if isinstance(props, dict) else getattr(props, 'word_spacing', None)
        else:
            return
        self._set_spacing_dropdown(self.main.letter_spacing_dropdown, letter)
        self._set_spacing_dropdown(self.main.word_spacing_dropdown, word)

    def _refresh_toolbar_for_item(self, item):
        """Refresh the toolbar to reflect the item's current selection (or its
        whole-block state when nothing is selected)."""
        cursor = item.textCursor() if hasattr(item, 'textCursor') else None
        if cursor is not None and cursor.hasSelection():
            self.set_values_from_highlight(item.get_selected_text_properties(cursor))
        else:
            self.set_values_for_blk_item(item)

    def bold(self):
        if self.main.curr_tblock_item:
            item = self.main.curr_tblock_item
            self._transfer_panel_selection_to_item(item)
            command = TextFormatCommand(self.main.image_viewer, item)
            state = self.main.bold_button.isChecked()
            item.set_bold(state)
            command.finalize_new_state()
            self.main.push_command(command)
            self._refresh_toolbar_for_item(item)

    def italic(self):
        if self.main.curr_tblock_item:
            item = self.main.curr_tblock_item
            self._transfer_panel_selection_to_item(item)
            command = TextFormatCommand(self.main.image_viewer, item)
            state = self.main.italic_button.isChecked()
            item.set_italic(state)
            command.finalize_new_state()
            self.main.push_command(command)
            self._refresh_toolbar_for_item(item)

    def underline(self):
        if self.main.curr_tblock_item:
            item = self.main.curr_tblock_item
            self._transfer_panel_selection_to_item(item)
            command = TextFormatCommand(self.main.image_viewer, item)
            state = self.main.underline_button.isChecked()
            item.set_underline(state)
            command.finalize_new_state()
            self.main.push_command(command)
            self._refresh_toolbar_for_item(item)

    def bold_italic(self):
        state = self.main.bold_italic_button.isChecked()
        # Mirror onto the single toggles first, so "Render" and the settings
        # panel pick both styles up even when no block is selected.
        self.main.bold_button.setChecked(state)
        self.main.italic_button.setChecked(state)
        if self.main.curr_tblock_item:
            item = self.main.curr_tblock_item
            self._transfer_panel_selection_to_item(item)
            # One command for both attributes: undo reverts bold and italic
            # together instead of leaving half of the combination applied.
            command = TextFormatCommand(self.main.image_viewer, item)
            item.set_bold(state)
            item.set_italic(state)
            command.finalize_new_state()
            self.main.push_command(command)
            self._refresh_toolbar_for_item(item)

    def _sync_bold_italic_button(self, *_args):
        """Keep the combined toggle equal to bold && italic."""
        self.main.bold_italic_button.setChecked(
            self.main.bold_button.isChecked() and self.main.italic_button.isChecked()
        )

    def on_outline_color_change(self):
        outline_color = self.main.get_color()
        if outline_color and outline_color.isValid():
            self.main.outline_font_color_button.setStyleSheet(
                f"background-color: {outline_color.name()}; border: none; border-radius: 5px;"
            )
            self.main.outline_font_color_button.setProperty('selected_color', outline_color.name())
            outline_width = float(self.main.outline_width_dropdown.currentText())

            if self.main.curr_tblock_item and self.main.outline_checkbox.isChecked():
                item = self.main.curr_tblock_item
                command = TextFormatCommand(self.main.image_viewer, item)
                item.set_outline(outline_color, outline_width)
                command.finalize_new_state()
                self.main.push_command(command)

    def on_outline_width_change(self, outline_width):
        if self.main.curr_tblock_item and self.main.outline_checkbox.isChecked():
            item = self.main.curr_tblock_item
            command = TextFormatCommand(self.main.image_viewer, item)
            outline_width = float(self.main.outline_width_dropdown.currentText())
            color_str = self.main.outline_font_color_button.property('selected_color')
            color = QColor(color_str)
            item.set_outline(color, outline_width)
            command.finalize_new_state()
            self.main.push_command(command)

    def toggle_outline_settings(self, state):
        enabled = True if state == 2 else False
        if self.main.curr_tblock_item:
            item = self.main.curr_tblock_item
            command = TextFormatCommand(self.main.image_viewer, item)
            if not enabled:
                item.set_outline(None, None)
            else:
                outline_width = float(self.main.outline_width_dropdown.currentText())
                color_str = self.main.outline_font_color_button.property('selected_color')
                color = QColor(color_str)
                item.set_outline(color, outline_width)
            command.finalize_new_state()
            self.main.push_command(command)

    # Widget helpers
    def block_text_item_widgets(self, widgets):
        # Block signals
        for widget in widgets:
            widget.blockSignals(True)

        # Block Signals is buggy for these, so use disconnect/connect
        self.main.bold_button.clicked.disconnect(self.bold)
        self.main.italic_button.clicked.disconnect(self.italic)
        self.main.underline_button.clicked.disconnect(self.underline)
        self.main.bold_italic_button.clicked.disconnect(self.bold_italic)

        self.main.alignment_tool_group.get_button_group().buttons()[0].clicked.disconnect(self.left_align)
        self.main.alignment_tool_group.get_button_group().buttons()[1].clicked.disconnect(self.center_align)
        self.main.alignment_tool_group.get_button_group().buttons()[2].clicked.disconnect(self.right_align)

    def unblock_text_item_widgets(self, widgets):
        # Unblock signals
        for widget in widgets:
            widget.blockSignals(False)

        self.main.bold_button.clicked.connect(self.bold)
        self.main.italic_button.clicked.connect(self.italic)
        self.main.underline_button.clicked.connect(self.underline)
        self.main.bold_italic_button.clicked.connect(self.bold_italic)

        self.main.alignment_tool_group.get_button_group().buttons()[0].clicked.connect(self.left_align)
        self.main.alignment_tool_group.get_button_group().buttons()[1].clicked.connect(self.center_align)
        self.main.alignment_tool_group.get_button_group().buttons()[2].clicked.connect(self.right_align)

    def set_values_for_blk_item(self, text_item: TextBlockItem):

        self.block_text_item_widgets(self.widgets_to_block)

        try:
            # Set values
            self.main.set_font(text_item.font_family)
            self.main.font_size_dropdown.setCurrentText(str(int(text_item.font_size)))

            self.main.line_spacing_dropdown.setCurrentText(str(text_item.line_spacing))

            self.main.block_font_color_button.setStyleSheet(
                f"background-color: {text_item.text_color.name()}; border: none; border-radius: 5px;"
            )
            self.main.block_font_color_button.setProperty('selected_color', text_item.text_color.name())

            if text_item.outline_color is not None:
                self.main.outline_font_color_button.setStyleSheet(
                    f"background-color: {text_item.outline_color.name()}; border: none; border-radius: 5px;"
                )
                self.main.outline_font_color_button.setProperty('selected_color', text_item.outline_color.name())
            else:
                self.main.outline_font_color_button.setStyleSheet(
                    "background-color: white; border: none; border-radius: 5px;"
                )
                self.main.outline_font_color_button.setProperty('selected_color', '#ffffff')

            self.main.outline_width_dropdown.setCurrentText(str(text_item.outline_width))
            self.main.outline_checkbox.setChecked(text_item.outline)

            self._refresh_spacing_dropdowns(item=text_item)
            self._refresh_curvature(item=text_item)

            self.main.bold_button.setChecked(text_item.bold)
            self.main.italic_button.setChecked(text_item.italic)
            self.main.underline_button.setChecked(text_item.underline)

            alignment_to_button = {
                QtCore.Qt.AlignmentFlag.AlignLeft: 0,
                QtCore.Qt.AlignmentFlag.AlignCenter: 1,
                QtCore.Qt.AlignmentFlag.AlignRight: 2,
            }

            alignment = text_item.alignment
            button_group = self.main.alignment_tool_group.get_button_group()

            if alignment in alignment_to_button:
                button_index = alignment_to_button[alignment]
                button_group.buttons()[button_index].setChecked(True)

        finally:
            self.unblock_text_item_widgets(self.widgets_to_block)

    def set_values_from_highlight(self, item_highlighted = None):

        self.block_text_item_widgets(self.widgets_to_block)

        # Attributes
        font_family = item_highlighted['font_family']
        font_size = item_highlighted['font_size']
        text_color =  item_highlighted['text_color']

        outline_color = item_highlighted['outline_color']
        outline_width =  item_highlighted['outline_width']
        outline = item_highlighted['outline']

        bold = item_highlighted['bold']
        italic =  item_highlighted['italic']
        underline = item_highlighted['underline']

        alignment = item_highlighted['alignment']

        try:
            # Set values
            self.main.set_font(font_family) if font_family else None
            self.main.font_size_dropdown.setCurrentText(str(int(font_size))) if font_size else None

            if text_color is not None:
                self.main.block_font_color_button.setStyleSheet(
                    f"background-color: {text_color}; border: none; border-radius: 5px;"
                )
                self.main.block_font_color_button.setProperty('selected_color', text_color)

            if outline_color is not None:
                self.main.outline_font_color_button.setStyleSheet(
                    f"background-color: {outline_color}; border: none; border-radius: 5px;"
                )
                self.main.outline_font_color_button.setProperty('selected_color', outline_color)
            else:
                self.main.outline_font_color_button.setStyleSheet(
                    "background-color: white; border: none; border-radius: 5px;"
                )
                self.main.outline_font_color_button.setProperty('selected_color', '#ffffff')

            self.main.outline_width_dropdown.setCurrentText(str(outline_width)) if outline_width else None
            self.main.outline_checkbox.setChecked(outline)

            self._refresh_spacing_dropdowns(props=item_highlighted)
            self._refresh_curvature(props=item_highlighted)

            self.main.bold_button.setChecked(bold)
            self.main.italic_button.setChecked(italic)
            self.main.underline_button.setChecked(underline)

            alignment_to_button = {
                QtCore.Qt.AlignmentFlag.AlignLeft: 0,
                QtCore.Qt.AlignmentFlag.AlignCenter: 1,
                QtCore.Qt.AlignmentFlag.AlignRight: 2,
            }

            button_group = self.main.alignment_tool_group.get_button_group()

            if alignment in alignment_to_button:
                button_index = alignment_to_button[alignment]
                button_group.buttons()[button_index].setChecked(True)

        finally:
            self.unblock_text_item_widgets(self.widgets_to_block)

    # Rendering
    def _begin_render_macro(self):
        if self._render_macro_stack is not None:
            return

        stack = self.main.undo_group.activeStack()
        if stack is None:
            return

        stack.beginMacro("render_text")
        self._render_macro_stack = stack

    def _end_render_macro(self):
        stack = self._render_macro_stack
        self._render_macro_stack = None
        if stack is None:
            return

        try:
            stack.endMacro()
        except RuntimeError:
            pass

    def _handle_render_error(self, error_tuple: tuple):
        self._end_render_macro()
        self.main.default_error_handler(error_tuple)

    def render_text(self):
        selected_paths = self.main.get_selected_page_paths()
        if self.main.image_viewer.hasPhoto() and len(selected_paths) > 1:
            self.main.set_tool(None)
            if not font_selected(self.main):
                return
            self.clear_text_edits()
            self.main.loading.setVisible(True)
            self.main.disable_hbutton_group()

            context = self.main.manual_workflow_ctrl._prepare_multi_page_context(selected_paths)
            render_settings = self.render_settings()
            upper = render_settings.upper_case
            line_spacing = float(self.main.line_spacing_dropdown.currentText())
            font_family = self.main.font_dropdown.currentText()
            outline_width = float(self.main.outline_width_dropdown.currentText())
            bold = self.main.bold_button.isChecked()
            italic = self.main.italic_button.isChecked()
            underline = self.main.underline_button.isChecked()
            align_id = self.main.alignment_tool_group.get_dayu_checked()
            alignment = self.main.button_to_alignment[align_id]
            direction = render_settings.direction
            # Read the toolbar sizes through render_settings() so the "Fixed"
            # checkbox is honoured: when it is checked, min == max == the chosen
            # size, which pins every block to one size (no binary-search fit).
            # When unchecked, these are the settings-page spinbox values and the
            # per-block auto-fit behaves exactly as before.
            max_font_size = render_settings.max_font_size
            min_font_size = render_settings.min_font_size
            setting_font_color = QColor(render_settings.color)
            outline_color = (
                QColor(render_settings.outline_color)
                if render_settings.outline
                else None
            )

            def render_selected_pages() -> set[str]:
                updated_paths: set[str] = set()
                target_lang_fallback = self.main.t_combo.currentText()
                for file_path in selected_paths:
                    state = self.main.image_states.get(file_path, {})
                    blk_list = state.get("blk_list", [])
                    if not blk_list:
                        continue

                    target_lang = state.get("target_lang", target_lang_fallback)
                    target_lang_en = self.main.lang_mapping.get(target_lang, None)
                    trg_lng_cd = get_language_code(target_lang_en)
                    format_translations(blk_list, trg_lng_cd, upper_case=upper)

                    viewer_state = state.setdefault("viewer_state", {})
                    existing_text_items = list(viewer_state.get("text_items_state", []))
                    # Primary: build set of block_ids already rendered
                    existing_block_ids = {
                        item.get("block_id", "") or ""
                        for item in existing_text_items
                        if item.get("block_id", "")
                    }
                    # Fallback: coordinate keys for legacy entries without block_id
                    existing_coord_keys = {
                        (
                            int(item.get("position", (0, 0))[0]),
                            int(item.get("position", (0, 0))[1]),
                            float(item.get("rotation", 0)),
                        )
                        for item in existing_text_items
                        if not item.get("block_id", "")
                    }

                    new_text_items_state = []
                    for blk in blk_list:
                        bid = getattr(blk, 'block_id', '') or ''
                        if bid and bid in existing_block_ids:
                            continue
                        if not bid:
                            blk_key = (int(blk.xyxy[0]), int(blk.xyxy[1]), float(blk.angle))
                            if blk_key in existing_coord_keys:
                                continue

                        # Anchor to the (shrunk) bubble when detected, so text
                        # centers inside the bubble, not the tight text-line box.
                        x1, y1, block_width, block_height = render_box_for_block(blk, blk_list)
                        translation = blk.translation
                        if not is_renderable_translation(translation):
                            continue

                        vertical = is_vertical_block(blk, trg_lng_cd)
                        wrapped, font_size, rendered_width, rendered_height = pyside_word_wrap(
                            translation,
                            font_family,
                            block_width,
                            block_height,
                            line_spacing,
                            outline_width,
                            bold,
                            italic,
                            underline,
                            alignment,
                            direction,
                            max_font_size,
                            min_font_size,
                            vertical,
                            is_no_space_lang(trg_lng_cd),
                            return_metrics=True,
                            letter_spacing=render_settings.letter_spacing,
                            word_spacing=render_settings.word_spacing,
                        )

                        font_color = get_smart_text_color(blk.font_color, setting_font_color)

                        # Center the rendered text inside its block box (matches the
                        # single-page path): widen the text document to the block
                        # width and add a top margin for vertical centering. This
                        # now applies to every non-vertical block, including
                        # rotated ones. Vertical text is centered by its own
                        # layout, so it keeps the legacy rendered-size box and no
                        # top margin.
                        if not vertical:
                            render_width = block_width
                            render_v_margin = max(0.0, (block_height - rendered_height) / 2.0)
                        else:
                            render_width = rendered_width
                            render_v_margin = 0.0

                        text_props = TextItemProperties(
                            text=wrapped,
                            plain_text=wrapped,
                            font_family=font_family,
                            font_size=font_size,
                            text_color=font_color,
                            alignment=alignment,
                            line_spacing=line_spacing,
                            outline_color=outline_color,
                            outline_width=outline_width,
                            bold=bold,
                            italic=italic,
                            underline=underline,
                            direction=direction,
                            position=(x1, y1),
                            rotation=blk.angle,
                            scale=1.0,
                            transform_origin=blk.tr_origin_point if blk.tr_origin_point else (0, 0),
                            width=render_width,
                            height=rendered_height,
                            vertical=vertical,
                            v_margin=render_v_margin,
                            block_id=ensure_block_id(blk),
                        )
                        new_text_items_state.append(text_props.to_dict())

                    if new_text_items_state:
                        viewer_state["text_items_state"] = existing_text_items + new_text_items_state
                        viewer_state["push_to_stack"] = True
                        state["blk_list"] = blk_list
                        updated_paths.add(file_path)

                return updated_paths

            def on_selected_render_ready(updated_paths: set[str]) -> None:
                if not updated_paths:
                    return

                current_file = context["current_file"]
                if current_file in updated_paths:
                    if self.main.webtoon_mode:
                        self.main.manual_workflow_ctrl._set_current_blocks_from_page_state(
                            self.main.image_states.get(current_file, {}).get("blk_list", []),
                            current_page_unloaded=context["current_page_unloaded"],
                        )
                    else:
                        self.main.blk_list = self.main.image_states.get(current_file, {}).get("blk_list", []).copy()
                        self.main.image_ctrl.on_render_state_ready(current_file)

                self.main.mark_project_dirty()

            self.main.run_threaded(
                render_selected_pages,
                on_selected_render_ready,
                self.main.default_error_handler,
                self.main.on_manual_finished,
            )
            return

        if self.main.image_viewer.hasPhoto() and self.main.blk_list:
            self.main.set_tool(None)
            if not font_selected(self.main):
                return
            self.clear_text_edits()
            self.main.loading.setVisible(True)
            self.main.disable_hbutton_group()

            # Add items to the scene if they're not already present
            for item in self.main.image_viewer.text_items:
                if item not in self.main.image_viewer._scene.items():
                    self.main.image_viewer._scene.addItem(item)

            # ── DEBUG: trace block_id matching ──
            import sys
            _dbg = lambda *a: print("[DBG-RENDER]", *a, file=sys.stderr, flush=True)
            _dbg("=== render_text block_id DEBUG ===")
            _dbg("text_items count:", len(self.main.image_viewer.text_items))
            _dbg("scene TextBlockItem count:", sum(
                1 for i in self.main.image_viewer._scene.items()
                if type(i).__name__ == 'TextBlockItem'
            ))
            for idx, item in enumerate(self.main.image_viewer.text_items):
                _dbg(f"  item[{idx}] id={id(item)}"
                     f" block_id={getattr(item,'block_id','MISSING')!r}"
                     f" pos=({item.pos().x():.1f},{item.pos().y():.1f})"
                     f" rot={item.rotation():.1f}"
                     f" text={item.toPlainText()[:30]!r}")
            for idx, blk in enumerate(self.main.blk_list):
                xyxy_val = [round(float(x),1) for x in blk.xyxy] if blk.xyxy is not None and hasattr(blk.xyxy, '__len__') and len(blk.xyxy) else []
                _dbg(f"  blk[{idx}] id={id(blk)}"
                     f" block_id={getattr(blk,'block_id','MISSING')!r}"
                     f" xyxy={xyxy_val}"
                     f" angle={blk.angle:.1f}"
                     f" translation={getattr(blk,'translation','')[:30]!r}")
            # ── end DEBUG ──

            # Build set of block_ids already present as live TextBlockItems.
            existing_block_ids = set()
            for item in self.main.image_viewer.text_items:
                bid = getattr(item, 'block_id', '') or ''
                if bid:
                    existing_block_ids.add(bid)

            # Identify new blocks: skip any block whose block_id already has
            # a live TextBlockItem on the scene.  For legacy items without a
            # block_id, fall back to position + rotation matching.
            existing_coords = set()
            for item in self.main.image_viewer.text_items:
                if not getattr(item, 'block_id', ''):
                    existing_coords.add(
                        (int(item.pos().x()), int(item.pos().y()), item.rotation())
                    )

            new_blocks = []
            for blk in self.main.blk_list:
                bid = getattr(blk, 'block_id', '') or ''
                if bid and bid in existing_block_ids:
                    continue
                if not bid and (int(blk.xyxy[0]), int(blk.xyxy[1]), blk.angle) in existing_coords:
                    continue
                new_blocks.append(blk)

            # ── DEBUG: trace matching result ──
            _dbg("existing_block_ids:", existing_block_ids)
            _dbg("existing_coords:", existing_coords)
            for blk in self.main.blk_list:
                bid = getattr(blk, 'block_id', '') or ''
                in_ids = bid in existing_block_ids if bid else False
                _dbg(f"  blk block_id={bid!r} in_existing_ids={in_ids}")
            _dbg("new_blocks count:", len(new_blocks))
            for nb in new_blocks:
                _dbg(f"  new_block block_id={getattr(nb,'block_id','MISSING')!r}"
                     f" xyxy={[round(float(x), 1) for x in nb.xyxy] if nb.xyxy is not None else []}"
                     f" translation={getattr(nb,'translation','')[:30]!r}")
            # ── end DEBUG ──

            self.main.image_viewer.clear_rectangles()
            self.main.curr_tblock = None
            self.main.curr_tblock_item = None

            render_settings = self.render_settings()
            upper = render_settings.upper_case

            line_spacing = float(self.main.line_spacing_dropdown.currentText())
            font_family = self.main.font_dropdown.currentText()
            outline_width = float(self.main.outline_width_dropdown.currentText())

            bold = self.main.bold_button.isChecked()
            italic = self.main.italic_button.isChecked()
            underline = self.main.underline_button.isChecked()

            target_lang = self.main.t_combo.currentText()
            target_lang_en = self.main.lang_mapping.get(target_lang, None)
            trg_lng_cd = get_language_code(target_lang_en)

            self.main.run_threaded(
            lambda: format_translations(self.main.blk_list, trg_lng_cd, upper_case=upper)
            )

            # Through render_settings() so the "Fixed" checkbox is honoured
            # (min == max pins every block to one size, no auto-fit). Unchecked,
            # these are the spinbox values and the legacy auto-fit is preserved.
            min_font_size = render_settings.min_font_size
            max_font_size = render_settings.max_font_size

            align_id = self.main.alignment_tool_group.get_dayu_checked()
            alignment = self.main.button_to_alignment[align_id]
            direction = render_settings.direction

            # Retrieve current image path to fix blk_rendered error
            image_path = ""
            if 0 <= self.main.curr_img_idx < len(self.main.image_files):
                image_path = self.main.image_files[self.main.curr_img_idx]

            if new_blocks:
                self._begin_render_macro()

            image_rgb = None
            if hasattr(self.main, "image_viewer") and self.main.image_viewer.hasPhoto():
                try:
                    image_rgb = self.main.image_viewer.get_image_array(include_patches=True)
                except Exception:
                    image_rgb = None

            is_fixed_font = (min_font_size == max_font_size and max_font_size > 0)
            smart_bubble = getattr(render_settings, "smart_bubble_layout", False)

            self.main.run_threaded(
                manual_wrap, 
                self.on_render_complete, 
                self._handle_render_error,
                None, 
                self.main, 
                new_blocks, 
                image_path,
                font_family, 
                line_spacing, 
                outline_width,
                bold, 
                italic, 
                underline, 
                alignment, 
                direction, 
                max_font_size,
                min_font_size,
                render_settings.letter_spacing,
                render_settings.word_spacing,
                image_rgb,
                smart_bubble,
                is_fixed_font,
            )

    def on_render_complete(self, rendered_image: np.ndarray):
        # self.main.set_image(rendered_image) 
        self.main.loading.setVisible(False)
        self.main.enable_hbutton_group()
        self._end_render_macro()

    def _refit_text_item_to_block(self, text_item: TextBlockItem, blk: TextBlock) -> None:
        """Re-wrap and re-center a text item after its text changed in place
        (re-translate / rephrase). ``set_plain_text`` rebuilds the document,
        which drops the root-frame centering margin and resets the item width
        to the natural text width, so both are re-applied from the block's
        render box. Vertical text is laid out by its own layout and is left
        untouched.
        """
        if text_item is None or blk is None:
            return
        if text_item.vertical:
            return
        bx, by, bw, bh = render_box_for_block(blk, getattr(self.main, 'blk_list', None))
        if not bw or not bh:
            return
        text_item.setTextWidth(bw)
        settings = self.render_settings()
        min_font = max(1.0, blk.min_font_size if blk.min_font_size > 0 else 4.0)
        fit_and_center_text_item(
            text_item, bw, bh, min_font, text_item.alignment,
            settings.max_font_size,
        )

    def rephrase_block(self):
        """Send current block's original source text to the LLM for a fresh,
        natural translation (instead of rephrasing the existing translation)."""
        blk = self.main.curr_tblock
        if blk is None or not blk.text or not blk.text.strip():
            return

        original = blk.text  # send the source text, not the existing translation
        target_lang = self.main.t_combo.currentText()
        target_lang_en = self.main.lang_mapping.get(target_lang, target_lang)

        scene_description = ""
        scene_block_metadata = {}
        llm_settings = self.main.settings_page.get_llm_settings()
        if (
            llm_settings.get("use_scene_description", False)
            and self.main.curr_img_idx >= 0
            and self.main.curr_img_idx < len(self.main.image_files)
        ):
            current_file = self.main.image_files[self.main.curr_img_idx]
            state = self.main.image_states.get(current_file, {})
            scene_description = state.get("scene_description", "") or ""
            scene_block_metadata = state.get("scene_block_metadata", {}) or {}

        translator = Translator(self.main, target_lang, target_lang)
        if not translator.is_llm_engine:
            return  # only LLM engines can rephrase
        engine = translator.engine

        # Show the loading spinner and disable the button while the LLM call runs.
        self.main.loading.setVisible(True)
        self.main.rephrase_button.setEnabled(False)

        def _do_rephrase() -> str | None:
            try:
                return engine.rephrase(
                    original, target_lang_en, scene_description, scene_block_metadata
                )
            except Exception:
                return None

        def _show_dialog(result: str | None) -> None:
            if not result or result.strip() == original.strip():
                return
            dialog = RephraseDialog(original, result, self.main)
            if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                return

            blk.translation = result
            if self.main.curr_tblock_item:
                self.main.curr_tblock_item.set_plain_text(result)
                self._refit_text_item_to_block(self.main.curr_tblock_item, blk)
            self.main.t_text_edit.blockSignals(True)
            self.main.t_text_edit.setPlainText(result)
            self.main.t_text_edit.blockSignals(False)
            self.main.mark_project_dirty()

        def _finished() -> None:
            self.main.loading.setVisible(False)
            self.main.rephrase_button.setEnabled(True)

        self.main.run_threaded(
            _do_rephrase,
            _show_dialog,
            self.main.default_error_handler,
            _finished,
        )

    def render_settings(self) -> TextRenderingSettings:
        target_lang = self.main.lang_mapping.get(self.main.t_combo.currentText(), None)
        direction = get_layout_direction(target_lang)

        # "Fixed" mode pins every block to the toolbar font size: min == max so
        # the auto-fit loops in pyside_word_wrap / fit_and_center_text_item
        # cannot shrink or grow the text away from the chosen size.
        fixed_size = 0.0
        if self.main.fixed_font_size_checkbox.isChecked():
            try:
                fixed_size = max(1.0, float(self.main.font_size_dropdown.currentText()))
            except (TypeError, ValueError):
                fixed_size = 0.0

        if fixed_size > 0:
            min_font = max_font = int(fixed_size)
        else:
            min_font = int(self.main.settings_page.ui.min_font_spinbox.value())
            max_font = int(self.main.settings_page.ui.max_font_spinbox.value())

        # Letter/word spacing: editable dropdowns, so any value can be typed.
        # Unparseable/partial input (e.g. '-' while typing) falls back to 0.
        try:
            letter_spacing = float(self.main.letter_spacing_dropdown.currentText())
        except (TypeError, ValueError):
            letter_spacing = 0.0
        try:
            word_spacing = float(self.main.word_spacing_dropdown.currentText())
        except (TypeError, ValueError):
            word_spacing = 0.0

        smart_bubble_layout = False
        if hasattr(self.main, "settings_page") and hasattr(self.main.settings_page, "ui") and hasattr(self.main.settings_page.ui, "smart_bubble_layout_checkbox"):
            smart_bubble_layout = bool(self.main.settings_page.ui.smart_bubble_layout_checkbox.isChecked())

        return TextRenderingSettings(
            alignment_id = self.main.alignment_tool_group.get_dayu_checked(),
            font_family = self.main.font_dropdown.currentText(),
            min_font_size = min_font,
            max_font_size = max_font,
            color = self.main.block_font_color_button.property('selected_color'),
            upper_case = self.main.settings_page.ui.uppercase_checkbox.isChecked(),
            outline = self.main.outline_checkbox.isChecked(),
            outline_color = self.main.outline_font_color_button.property('selected_color'),
            outline_width = self.main.outline_width_dropdown.currentText(),
            bold = self.main.bold_button.isChecked(),
            italic = self.main.italic_button.isChecked(),
            underline = self.main.underline_button.isChecked(),
            line_spacing = self.main.line_spacing_dropdown.currentText(),
            direction = direction,
            letter_spacing = letter_spacing,
            word_spacing = word_spacing,
            smart_bubble_layout = smart_bubble_layout,
        )

    def rerender_block(self, blk: TextBlock):
        """Re-render a single block using current settings and its manual_breaks."""
        if not self.main.image_files or self.main.curr_img_idx < 0:
            return
        image_path = self.main.image_files[self.main.curr_img_idx]
        image_rgb = self.main.image_viewer.get_image_array(include_patches=True)
        if image_rgb is None:
            return

        settings = self.render_settings()
        outline_w = float(settings.outline_width) if settings.outline else 0.0
        line_spacing = float(settings.line_spacing)
        alignment = self.main.button_to_alignment.get(settings.alignment_id, QtCore.Qt.AlignmentFlag.AlignCenter)
        is_fixed = self.main.fixed_font_size_checkbox.isChecked()
        target_lang = self.main.t_combo.currentText()
        target_lang_code = self.main.lang_mapping.get(target_lang, "ru")

        from modules.rendering.render import wrap_and_layout_block
        from app.ui.canvas.text.text_item_properties import set_center_v_margin

        rendered_text, chosen_font, rend_w, rend_h, r_box, v_margin, is_smart = wrap_and_layout_block(
            blk=blk,
            blk_list=self.main.blk_list or [],
            image_rgb=image_rgb,
            image_path=image_path,
            font_family=settings.font_family,
            line_spacing=line_spacing,
            outline_width=outline_w,
            bold=settings.bold,
            italic=settings.italic,
            underline=settings.underline,
            alignment=alignment,
            direction=settings.direction,
            max_font_size=settings.max_font_size,
            min_font_size=settings.min_font_size,
            target_lang_code=target_lang_code,
            smart_bubble_layout_enabled=settings.smart_bubble_layout,
            is_fixed_font=is_fixed,
            letter_spacing=settings.letter_spacing,
            word_spacing=settings.word_spacing,
        )

        blk._render_layout_info = {
            "is_smart": is_smart,
            "position": (r_box[0], r_box[1]),
            "width": rend_w,
            "height": rend_h,
            "v_margin": v_margin,
            "font_size": chosen_font,
        }

        text_item = self.main.search_ctrl._find_text_item_for_block(blk)
        if text_item is not None:
            self._suspend_text_command = True
            try:
                text_item._is_smart_layout = is_smart
                text_item.set_plain_text(rendered_text)
                text_item.set_font_size(chosen_font)
                text_item.setPos(QtCore.QPointF(r_box[0], r_box[1]))
                text_item.setTextWidth(rend_w)
                if is_smart:
                    try:
                        opt = text_item.document().defaultTextOption()
                        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
                        text_item.document().setDefaultTextOption(opt)
                        text_item.document().setDocumentMargin(0.0)
                    except Exception:
                        pass
                if v_margin > 0:
                    set_center_v_margin(text_item.document(), v_margin)
                # The pad was measured while the item still had the previous
                # wrap/margin; re-measure on the final smart layout (also
                # clears it when the block fell back to legacy).
                text_item.refresh_smart_ink_pad()
                text_item.update()
            finally:
                self._suspend_text_command = False

    def open_manual_break_dialog(self, source_widget: str = "canvas"):
        """Open the lightweight popup to pick a manual hyphenation point for a word."""
        blk = self.main.curr_tblock
        text_item = self.main.curr_tblock_item
        if blk is None:
            return

        clean_text = blk.translation or ""
        if not clean_text.strip():
            return

        from modules.rendering.manual_breaks import (
            get_word_hyphenation_options,
            build_rendered_to_clean_map,
            find_clean_word_and_offset,
            validate_and_reconcile_manual_breaks,
        )
        from app.ui.manual_break_popup import ManualBreakPopup
        from app.ui.commands.manual_break import ManualBreakCommand

        # Reconcile existing manual breaks first
        blk.manual_breaks = validate_and_reconcile_manual_breaks(clean_text, getattr(blk, "manual_breaks", []))

        target_word = ""
        clean_offset = -1

        if source_widget == "editor":
            cursor = self.main.t_text_edit.textCursor()
            pos = cursor.selectionStart()
            target_word, clean_offset = find_clean_word_and_offset(clean_text, pos)
        else:
            # Canvas
            if text_item is None:
                return
            rendered_text = text_item.toPlainText()
            rend_map = build_rendered_to_clean_map(clean_text, rendered_text)
            cursor = text_item.textCursor()
            pos = cursor.selectionStart()
            clean_idx = rend_map.get(pos, 0)
            target_word, clean_offset = find_clean_word_and_offset(clean_text, clean_idx)

        if not target_word or clean_offset < 0:
            return

        target_lang = self.main.t_combo.currentText()
        target_lang_code = self.main.lang_mapping.get(target_lang, "ru")
        options = get_word_hyphenation_options(target_word, target_lang_code)

        # Check if there is an existing break for this word / offset
        current_offset = None
        for b in blk.manual_breaks:
            if b.get("clean_offset") == clean_offset or b.get("word") == target_word:
                current_offset = b.get("break_offset")
                break

        popup = ManualBreakPopup(
            word=target_word,
            options=options,
            current_break_offset=current_offset,
            parent=self.main if isinstance(self.main, QtWidgets.QWidget) else None,
        )

        def _on_break_chosen(break_offset):
            old_breaks = copy.deepcopy(getattr(blk, "manual_breaks", []))
            # Remove any existing break for this word / clean_offset
            new_breaks = [
                b for b in old_breaks
                if b.get("clean_offset") != clean_offset and b.get("word") != target_word
            ]
            if break_offset is not None:
                new_breaks.append({
                    "word": target_word,
                    "clean_offset": clean_offset,
                    "break_offset": break_offset,
                })
            cmd = ManualBreakCommand(self.main, blk, old_breaks, new_breaks)
            self.main.push_command(cmd)

        popup.break_selected.connect(_on_break_chosen)

        # Position popup near mouse/cursor
        from PySide6.QtGui import QCursor
        global_pos = QCursor.pos()
        popup.move(global_pos.x() + 10, global_pos.y() + 10)
        popup.exec()
