import os
import pytest
import numpy as np
from PySide6 import QtCore, QtWidgets, QtGui

from modules.utils.textblock import TextBlock
from modules.rendering.manual_breaks import (
    get_word_hyphenation_options,
    build_rendered_to_clean_map,
    find_clean_word_and_offset,
    apply_manual_breaks_to_clean_text,
    validate_and_reconcile_manual_breaks,
)
from modules.rendering.render import (
    TextRenderingSettings,
    wrap_and_layout_block,
    _wrap_text_greedily,
)
from app.ui.commands.manual_break import ManualBreakCommand
from app.ui.manual_break_popup import ManualBreakPopup


# -----------------------------------------------------------------------------
# 1. Option Generation Tests
# -----------------------------------------------------------------------------

def test_options_no_break_entry():
    options = get_word_hyphenation_options("тест", "ru")
    assert len(options) > 0
    first = options[0]
    assert first["break_offset"] is None
    assert first["display"] == "Без переноса"
    assert first["valid"] is True


def test_options_perevodchik():
    options = get_word_hyphenation_options("переводчик", "ru")
    # First is "Без переноса"
    assert options[0]["break_offset"] is None

    # Check for rule-compliant syllable splits
    valid_displays = [opt["display"] for opt in options if opt["valid"] and opt["break_offset"] is not None]
    # "переводчик" syllables: пе-ре-вод-чик -> "пе-|реводчик", "пере-|водчик", "перевод-|чик"
    assert any("пере-|водчик" in d or "перевод-|чик" in d or "пе-|реводчик" in d for d in valid_displays)

    # Check that invalid splits have hints
    invalid_options = [opt for opt in options if not opt["valid"]]
    assert len(invalid_options) > 0
    for inv in invalid_options:
        assert inv["hint"] != ""


def test_options_hard_soft_sign_and_short_i():
    # 'ъ', 'ь', 'й' should not be torn from the preceding letter
    options_pod = get_word_hyphenation_options("подъезд", "ru")
    # A split immediately before 'ъ' (e.g. "под-|ъезд") detaches 'ъ' if 'ъ' went to next line,
    # but 'подъ-|езд' is valid.
    for opt in options_pod:
        if opt["display"].startswith("под-|"):
            assert opt["valid"] is False
            assert "ъ" in opt["hint"].lower() or "не отрывается" in opt["hint"].lower()

    options_mal = get_word_hyphenation_options("мальчик", "ru")
    for opt in options_mal:
        if opt["display"].startswith("мал-|"):
            assert opt["valid"] is False
            assert "ь" in opt["hint"].lower() or "не отрывается" in opt["hint"].lower()

    options_may = get_word_hyphenation_options("майка", "ru")
    for opt in options_may:
        if opt["display"].startswith("ма-|"):
            assert opt["valid"] is False
            assert "й" in opt["hint"].lower() or "не отрывается" in opt["hint"].lower()


def test_options_hyphenated_word():
    # Word with hyphen: split after existing hyphen should be valid
    options = get_word_hyphenation_options("какой-то", "ru")
    valid_displays = [opt["display"] for opt in options if opt["valid"]]
    assert any("какой-|то" in d for d in valid_displays)


def test_options_punctuation():
    # Attached punctuation: «переводчик»,
    options = get_word_hyphenation_options("«переводчик»,", "ru")
    valid_displays = [opt["display"] for opt in options if opt["valid"] and opt["break_offset"] is not None]
    # Suffixes and prefixes retain punctuation in display
    assert any("пере-|водчик" in d for d in valid_displays)


def test_options_caps():
    options = get_word_hyphenation_options("ПЕРЕВОДЧИК", "ru")
    valid_displays = [opt["display"] for opt in options if opt["valid"] and opt["break_offset"] is not None]
    assert any("ПЕРЕ-|ВОДЧИК" in d or "ПЕРЕВОД-|ЧИК" in d or "ПЕ-|РЕВОДЧИК" in d for d in valid_displays)


def test_options_short_word():
    # Short words like 'кот' (3 letters): no 2-letter prefix + 2-letter suffix possible
    options = get_word_hyphenation_options("кот", "ru")
    valid_breaks = [opt for opt in options if opt["valid"] and opt["break_offset"] is not None]
    assert len(valid_breaks) == 0
    # But invalid options exist so user can still force a break if desired
    invalid_breaks = [opt for opt in options if not opt["valid"]]
    assert len(invalid_breaks) > 0


# -----------------------------------------------------------------------------
# 2. Rendered to Clean Map & Word Finding
# -----------------------------------------------------------------------------

def test_find_clean_word_and_offset():
    clean = "Это тестовый переводчик для манги."
    word, start = find_clean_word_and_offset(clean, clean.index("переводчик") + 3)
    assert word == "переводчик"
    assert start == clean.index("переводчик")

    # Word at beginning
    word, start = find_clean_word_and_offset(clean, 1)
    assert word == "Это"
    assert start == 0

    # Word at end
    word, start = find_clean_word_and_offset(clean, len(clean) - 2)
    assert word == "манги"


def test_rendered_to_clean_map_hyphen_breaks():
    clean = "Удивительный переводчик комиксов"
    # Suppose rendering broke 'переводчик' into 'пере-\nводчик'
    rendered = "Удивительный\nпере-\nводчик комиксов"
    rend_map = build_rendered_to_clean_map(clean, rendered)

    # Offset in 'пере-'
    idx_pe = rendered.index("пере")
    assert rend_map[idx_pe] == clean.index("переводчик")

    # Offset in 'водчик' after hyphen and newline
    idx_vod = rendered.index("водчик")
    assert clean[rend_map[idx_vod]] == "в"
    # Clean index corresponds to character 'в' in 'переводчик'
    assert rend_map[idx_vod] == clean.index("переводчик") + 4


def test_apply_manual_breaks_to_clean_text():
    clean = "Это переводчик текста."
    offset = clean.index("переводчик")
    # Break at 'пере-' (len 4)
    breaks = [{"word": "переводчик", "clean_offset": offset, "break_offset": 4}]
    applied = apply_manual_breaks_to_clean_text(clean, breaks)
    assert applied == "Это пере-\nводчик текста."


# -----------------------------------------------------------------------------
# 3. Reconciling Manual Breaks on Edit
# -----------------------------------------------------------------------------

def test_validate_and_reconcile_manual_breaks():
    clean = "Это переводчик текста."
    offset = clean.index("переводчик")
    breaks = [{"word": "переводчик", "clean_offset": offset, "break_offset": 4}]

    # 1. Unchanged text
    rec = validate_and_reconcile_manual_breaks(clean, breaks)
    assert len(rec) == 1
    assert rec[0]["clean_offset"] == offset

    # 2. Text shifted by inserting words at the beginning
    shifted_clean = "Новый и отличный переводчик текста."
    rec_shifted = validate_and_reconcile_manual_breaks(shifted_clean, breaks)
    assert len(rec_shifted) == 1
    assert rec_shifted[0]["clean_offset"] == shifted_clean.index("переводчик")
    assert rec_shifted[0]["word"] == "переводчик"

    # 3. Target word deleted
    deleted_clean = "Это совсем другой текст."
    rec_deleted = validate_and_reconcile_manual_breaks(deleted_clean, breaks)
    assert len(rec_deleted) == 0


# -----------------------------------------------------------------------------
# 4. Rendering with Manual Breaks (Classic & Smart)
# -----------------------------------------------------------------------------

def test_classic_rendering_manual_break(app):
    blk = TextBlock(
        text_bbox=[10, 10, 200, 150],
        bubble_bbox=[10, 10, 200, 150],
        text_class="text_bubble",
        text="Sample",
        translation="Огромный переводчик комиксов",
    )
    offset = blk.translation.index("переводчик")
    blk.manual_breaks = [{"word": "переводчик", "clean_offset": offset, "break_offset": 4}]

    rendered_text, chosen_font, rend_w, rend_h, r_box, v_margin, is_smart = wrap_and_layout_block(
        blk=blk,
        blk_list=[blk],
        image_rgb=None,
        image_path="",
        font_family="Arial",
        line_spacing=1.2,
        outline_width=0.0,
        bold=False,
        italic=False,
        underline=False,
        alignment=QtCore.Qt.AlignmentFlag.AlignCenter,
        direction=QtCore.Qt.LayoutDirection.LeftToRight,
        max_font_size=40,
        min_font_size=8,
        target_lang_code="ru",
        smart_bubble_layout_enabled=False,
        is_fixed_font=True,
    )
    # In classic mode, 'пере-' ends a line, 'водчик' begins the next
    lines = rendered_text.splitlines()
    assert any(line.endswith("пере-") or line == "пере-" for line in lines)
    assert any(line.startswith("водчик") for line in lines)


def test_smart_rendering_manual_break(app):
    # 200x200 oval mask
    mask = np.zeros((300, 300), dtype=np.uint8)
    import cv2
    cv2.circle(mask, (150, 150), 100, 255, -1)
    img_rgb = np.zeros((300, 300, 3), dtype=np.uint8)

    blk = TextBlock(
        text_bbox=[50, 50, 250, 250],
        bubble_bbox=[50, 50, 250, 250],
        text_class="text_bubble",
        text="Sample",
        translation="Длинный переводчик комиксов",
    )
    offset = blk.translation.index("переводчик")
    blk.manual_breaks = [{"word": "переводчик", "clean_offset": offset, "break_offset": 4}]

    rendered_text, chosen_font, rend_w, rend_h, r_box, v_margin, is_smart = wrap_and_layout_block(
        blk=blk,
        blk_list=[blk],
        image_rgb=img_rgb,
        image_path="",
        font_family="Arial",
        line_spacing=1.1,
        outline_width=0.0,
        bold=False,
        italic=False,
        underline=False,
        alignment=QtCore.Qt.AlignmentFlag.AlignCenter,
        direction=QtCore.Qt.LayoutDirection.LeftToRight,
        max_font_size=24,
        min_font_size=8,
        target_lang_code="ru",
        smart_bubble_layout_enabled=True,
        is_fixed_font=False,
    )
    lines = rendered_text.splitlines()
    assert any(line.endswith("пере-") or line == "пере-" for line in lines)
    assert any(line.startswith("водчик") for line in lines)


# -----------------------------------------------------------------------------
# 5. Serialization and Deep Copy
# -----------------------------------------------------------------------------

def test_textblock_manual_breaks_serialization_and_deepcopy():
    blk = TextBlock(
        text_bbox=[10, 10, 100, 100],
        text="hello",
        translation="привет",
    )
    blk.manual_breaks = [{"word": "привет", "clean_offset": 0, "break_offset": 3}]

    # Deep copy
    blk_copy = blk.deep_copy()
    assert blk_copy.manual_breaks == blk.manual_breaks
    assert blk_copy.manual_breaks is not blk.manual_breaks

    # Modifying copy must not affect original
    blk_copy.manual_breaks.clear()
    assert len(blk.manual_breaks) == 1

    # Project serialization roundtrip simulation
    dumped = blk.__dict__.copy()
    new_blk = TextBlock()
    new_blk.__dict__.update(dumped)
    assert new_blk.manual_breaks == [{"word": "привет", "clean_offset": 0, "break_offset": 3}]


# -----------------------------------------------------------------------------
# 6. Undo / Redo Command
# -----------------------------------------------------------------------------

def test_manual_break_command(app):
    blk = TextBlock(
        text_bbox=[10, 10, 150, 150],
        bubble_bbox=[10, 10, 150, 150],
        text_class="text_bubble",
        translation="Быстрый переводчик текстов",
    )

    class MockMain:
        def __init__(self):
            self.dirty = False
            self.curr_tblock_item = None
            self.text_ctrl = self
            self.button_to_alignment = {}
            self.fixed_font_size_checkbox = type("Check", (), {"isChecked": lambda self: False})()
            self.t_combo = type("Combo", (), {"currentText": lambda self: "Russian"})()
            self.lang_mapping = {"Russian": "ru"}
            self.blk_list = [blk]
            self.search_ctrl = type("Search", (), {"_find_text_item_for_block": lambda self, b: None})()

        def mark_project_dirty(self):
            self.dirty = True

        def render_settings(self):
            return TextRenderingSettings(
                font_family="Arial",
                font_size=14,
                line_spacing=1.2,
                outline=False,
                outline_width=0,
                bold=False,
                italic=False,
                underline=False,
                alignment_id=1,
                direction=QtCore.Qt.LayoutDirection.LeftToRight,
                max_font_size=30,
                min_font_size=8,
                smart_bubble_layout=False,
                letter_spacing=0,
                word_spacing=0,
            )

        def rerender_block(self, b):
            # Calls the controller's wrap logic
            from modules.rendering.render import wrap_and_layout_block
            wrap_and_layout_block(
                blk=b,
                blk_list=[b],
                image_rgb=None,
                image_path="",
                font_family="Arial",
                line_spacing=1.2,
                outline_width=0,
                bold=False,
                italic=False,
                underline=False,
                alignment=QtCore.Qt.AlignmentFlag.AlignCenter,
                direction=QtCore.Qt.LayoutDirection.LeftToRight,
                max_font_size=30,
                min_font_size=8,
                target_lang_code="ru",
                smart_bubble_layout_enabled=False,
            )

    main = MockMain()
    old_breaks = []
    new_breaks = [{"word": "переводчик", "clean_offset": 8, "break_offset": 4}]

    cmd = ManualBreakCommand(main, blk, old_breaks, new_breaks)
    cmd.redo()
    assert blk.manual_breaks == new_breaks
    assert main.dirty is True

    main.dirty = False
    cmd.undo()
    assert blk.manual_breaks == []
    assert main.dirty is True


# -----------------------------------------------------------------------------
# 7. GUI Smoke Test (Offscreen)
# -----------------------------------------------------------------------------

def test_manual_break_popup_smoke(app):
    options = get_word_hyphenation_options("переводчик", "ru")
    popup = ManualBreakPopup(
        word="переводчик",
        options=options,
        current_break_offset=None,
    )

    assert popup.list_widget.count() == len(options)
    # Check first item is "Без переноса"
    first_item = popup.list_widget.item(0)
    assert first_item.data(QtCore.Qt.ItemDataRole.UserRole) is None

    # Test selecting an item emits break_selected signal
    selected_offset = []
    popup.break_selected.connect(lambda val: selected_offset.append(val))

    if popup.list_widget.count() > 1:
        second_item = popup.list_widget.item(1)
        expected_off = second_item.data(QtCore.Qt.ItemDataRole.UserRole)
        popup._on_item_clicked(second_item)
        assert len(selected_offset) == 1
        assert selected_offset[0] == expected_off
