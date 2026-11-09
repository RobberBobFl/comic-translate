"""Unit tests for modules/rendering/smart_bubble_layout.py without Qt dependencies."""
import os

import cv2
import numpy as np
from PySide6 import QtCore

from modules.rendering.smart_bubble_layout import (
    smart_bubble_layout,
    get_syllable_hyphenations,
    prepare_tokens_with_glue,
    get_mask_profile,
    compute_line_bounds,
    BubbleMaskCache,
)


def _make_rect_mask(w: int, h: int, pad: int = 10) -> np.ndarray:
    mask = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    mask[pad:pad + h, pad:pad + w] = 255
    return mask


def _make_ellipse_mask(r_w: int, r_h: int, pad: int = 10) -> np.ndarray:
    mask = np.zeros((2 * r_h + 2 * pad, 2 * r_w + 2 * pad), dtype=np.uint8)
    center = (r_w + pad, r_h + pad)
    cv2.ellipse(mask, center, (r_w, r_h), 0, 0, 360, 255, -1)
    return mask


def mock_measure(text: str, font_size: float) -> float:
    # 1 char = font_size * 0.6 px wide
    return len(text) * (font_size * 0.6)


def mock_line_height(font_size: float, line_spacing: float) -> float:
    return font_size * line_spacing * 1.2


# -----------------------------------------------------------------------------
# Test 1: Russian hyphenation rules
# -----------------------------------------------------------------------------
def test_russian_hyphenation_rules():
    # Min 2 letters before and after
    splits = get_syllable_hyphenations("переводчик")
    assert len(splits) > 0
    for pref, suff in splits:
        core_pref = pref.rstrip("-")
        assert len(core_pref) >= 2
        assert len(suff) >= 2

    # Forbidden suffixes starting with й, ь, ъ
    for word in ["чайка", "объект", "подъезд", "метель"]:
        splits = get_syllable_hyphenations(word)
        for pref, suff in splits:
            assert suff[0] not in {"й", "ь", "ъ", "Й", "Ь", "Ъ"}

    # Existing hyphen in word: split ONLY on hyphen
    splits = get_syllable_hyphenations("кто-то")
    assert splits == [("кто-", "то")]

    # Numbers, abbreviations, URLs: no hyphenation
    assert get_syllable_hyphenations("12345") == []
    assert get_syllable_hyphenations("СССР") == []
    assert get_syllable_hyphenations("https://test.com") == []


def test_glued_phrase_hyphenation():
    # Glue tokens keep the preposition on the line; only the last sub-word
    # may be split, so the preposition never ends a line.
    splits = get_syllable_hyphenations("и отполировать")
    assert ("и отпо-", "лировать") in splits
    for pref, suff in splits:
        assert pref.startswith("и ")
        assert not pref.endswith("и ")

    splits = get_syllable_hyphenations("до блеска,")
    assert splits and all(pref.startswith("до ") and suff.endswith(",")
                          for pref, suff in splits)

    # Opt-out flag disables splits inside glued phrases only
    os.environ["CT_SMART_GLUED_HYPHENS"] = "0"
    try:
        assert get_syllable_hyphenations("и отполировать") == []
        assert get_syllable_hyphenations("отполировать") != []
    finally:
        os.environ.pop("CT_SMART_GLUED_HYPHENS", None)

    # Strict ladder steps keep historical behaviour; the fallback pass opts in.
    assert get_syllable_hyphenations("и отполировать", allow_glued=False) == []
    assert get_syllable_hyphenations("и отполировать", allow_glued=True) != []


def test_hyphen_tier_is_recorded():
    from modules.rendering.smart_bubble_layout import solve_dp_layout

    tokens = prepare_tokens_with_glue("и отполировать до блеска", is_russian=True)
    result = solve_dp_layout(
        tokens,
        [80.0, 200.0],
        lambda t: len(t) * 10.0,
        allow_hyphenation=True,
        is_russian=True,
        hyphen_tier=1,
    )
    assert result is not None
    _, infos, _ = result
    hyphen_infos = [i for i in infos if i.get("has_hyphen")]
    assert hyphen_infos
    assert all(i["hyphen_tier"] == 1 for i in hyphen_infos)


def _shoulder_mask():
    """Ellipse body with a narrow tail above it (like a speech-bubble tail).

    The tail makes the full-line-box bands of the first lines land on the
    shoulder, which is exactly the case Step H is meant to rescue.
    """
    rw, rh, cy_body = 120, 67, 160
    mask = np.zeros((240, 2 * rw), dtype=np.uint8)
    cv2.ellipse(mask, (rw, cy_body), (rw - 1, rh - 1), 0, 0, 360, 255, -1)
    mask[0:94, rw - 7:rw + 7] = 255
    return mask, (rw, cy_body)


def _run_smart(mask, center, text, enable_ink_strip, get_step=None):
    return smart_bubble_layout(
        text=text,
        interior_mask=mask,
        measure_fn=lambda t, f: len(t) * f * 0.6,
        get_line_height_fn=lambda f, ls: 30.0,   # inflated line box, as before the fix
        get_cap_height_fn=lambda f: f * 0.9,
        init_font_size=16,
        min_font_size=16,
        is_fixed_font=True,
        is_russian=True,
        init_line_spacing=1.0,
        target_center=center,
        optical_vertical_center=True,
        get_line_step_fn=get_step,
        enable_ink_strip_fallback=enable_ink_strip,
    )


def test_ink_strip_fallback_rescues_shoulder_layout():
    mask, center = _shoulder_mask()
    text = "А я могу представить сколько бед он способен натворить и еще пару слов для длины"

    best_off, _ = _run_smart(mask, center, text, enable_ink_strip=False)
    assert best_off is not None
    assert not best_off.fits
    assert best_off.not_fitting
    assert "no candidate fits" in best_off.failure_reason

    best_on, _ = _run_smart(mask, center, text, enable_ink_strip=True,
                            get_step=lambda f, ls: 20.0)
    assert best_on is not None
    assert best_on.fits
    assert not best_on.not_fitting
    assert best_on.step_name.startswith("Step H")
    assert best_on.n_lines == 5

    # Env flag mirrors the explicit argument.
    os.environ["CT_SMART_INK_STRIP_AVAIL"] = "0"
    try:
        best_env, _ = _run_smart(mask, center, text, enable_ink_strip=None,
                                 get_step=lambda f, ls: 20.0)
        assert best_env.not_fitting
    finally:
        os.environ.pop("CT_SMART_INK_STRIP_AVAIL", None)


def test_ink_strip_span_semantics():
    from modules.rendering.smart_bubble_layout import _ink_strip_span

    # Narrow shoulders at the band edges, wide middle.
    rows = {10: (40, 60), 11: (20, 80), 12: (10, 90), 13: (20, 80), 14: (40, 60)}
    strict_w, strict_b = _ink_strip_span(rows, 10, 15, cx=50)
    union_w, _ = _ink_strip_span(rows, 10, 15, cx=50, union=True)
    trimmed_w, _ = _ink_strip_span(rows, 10, 15, cx=50, trim_top=1, trim_bottom=1)
    assert strict_w == 2 * min(50 - 40, 60 - 50)      # narrowest rows
    assert union_w == 2 * min(50 - 10, 90 - 50)       # bbox of the strip
    assert trimmed_w == 2 * min(50 - 20, 80 - 50)     # shoulders dropped
    assert strict_b == (40.0, 60.0)

    # Axis outside the mask: no availability.
    assert _ink_strip_span(rows, 10, 15, cx=200) == (0.0, (0.0, 0.0))
    # Missing rows: no availability.
    assert _ink_strip_span(rows, 9, 15, cx=50) == (0.0, (0.0, 0.0))


def test_prepare_tokens_with_glue():
    text = "Он пошел в магазин и купил сыр — это вкусно!"
    tokens = prepare_tokens_with_glue(text, is_russian=True)
    # "в" must be glued to "магазин"
    assert "в магазин" in tokens
    # "и" must be glued to "купил"
    assert "и купил" in tokens
    # "—" must be glued to "сыр"
    assert any("сыр —" in t for t in tokens)


# -----------------------------------------------------------------------------
# Test 2: Mask profile - Rectangle gives uniform width
# -----------------------------------------------------------------------------
def test_rect_mask_profile_uniformity():
    mask = _make_rect_mask(w=200, h=100)
    (cx, cy), row_intervals = get_mask_profile(mask)
    assert cx is not None

    # Check available widths at top, middle, bottom
    w_top = compute_line_bounds(row_intervals, 20, 40)[1] - compute_line_bounds(row_intervals, 20, 40)[0]
    w_mid = compute_line_bounds(row_intervals, 45, 65)[1] - compute_line_bounds(row_intervals, 45, 65)[0]
    w_bot = compute_line_bounds(row_intervals, 70, 90)[1] - compute_line_bounds(row_intervals, 70, 90)[0]

    assert abs(w_top - w_mid) < 1.0
    assert abs(w_mid - w_bot) < 1.0


# -----------------------------------------------------------------------------
# Test 3: Mask profile - Ellipse gives bell/diamond curve (center widest)
# -----------------------------------------------------------------------------
def test_ellipse_mask_profile_bell_curve():
    mask = _make_ellipse_mask(r_w=150, r_h=100)
    (cx, cy), row_intervals = get_mask_profile(mask)

    lh = 25
    # 3 lines around center
    y_mid = cy
    w_top = compute_line_bounds(row_intervals, y_mid - 1.5 * lh, y_mid - 0.5 * lh)[1] - compute_line_bounds(row_intervals, y_mid - 1.5 * lh, y_mid - 0.5 * lh)[0]
    w_center = compute_line_bounds(row_intervals, y_mid - 0.5 * lh, y_mid + 0.5 * lh)[1] - compute_line_bounds(row_intervals, y_mid - 0.5 * lh, y_mid + 0.5 * lh)[0]
    w_bottom = compute_line_bounds(row_intervals, y_mid + 0.5 * lh, y_mid + 1.5 * lh)[1] - compute_line_bounds(row_intervals, y_mid + 0.5 * lh, y_mid + 1.5 * lh)[0]

    # Center must be significantly wider than top and bottom
    assert w_center > w_top + 10
    assert w_center > w_bottom + 10


# -----------------------------------------------------------------------------
# Test 4: Layout on Rect vs Ellipse
# -----------------------------------------------------------------------------
def test_layout_on_ellipse_diamond_shape():
    mask = _make_ellipse_mask(r_w=160, r_h=120)
    text = "Это длинное предложение для проверки формы текста внутри эллиптического облачка диалога"
    best, top_k = smart_bubble_layout(
        text=text,
        interior_mask=mask,
        measure_fn=mock_measure,
        get_line_height_fn=mock_line_height,
        init_font_size=18.0,
        min_font_size=10.0,
        is_fixed_font=False,
        is_russian=True,
    )
    assert best is not None
    assert best.n_lines >= 3
    # Check that center line available width is wider than top and bottom
    lines_info = best.lines_info
    mid_idx = len(lines_info) // 2
    assert lines_info[mid_idx]["avail_width"] > lines_info[0]["avail_width"]
    assert lines_info[mid_idx]["avail_width"] > lines_info[-1]["avail_width"]


def test_fixed_font_size_preserved():
    mask = _make_rect_mask(w=120, h=80)
    text = "Фиксированный размер шрифта"
    best, _ = smart_bubble_layout(
        text=text,
        interior_mask=mask,
        measure_fn=mock_measure,
        get_line_height_fn=mock_line_height,
        init_font_size=20.0,
        min_font_size=8.0,
        is_fixed_font=True,
        is_russian=True,
    )
    assert best is not None
    # In fixed mode, font size must be exactly init_font_size!
    assert best.font_size == 20.0


# -----------------------------------------------------------------------------
# Test 5: Bubble Mask Cache
# -----------------------------------------------------------------------------
def test_bubble_mask_cache():
    cache = BubbleMaskCache(max_entries=3)
    mask = _make_rect_mask(50, 50)
    cache.put("p1.png", (10, 10, 60, 60), (15, 15, 45, 45), mask)

    hit = cache.get("p1.png", (10, 10, 60, 60), (15, 15, 45, 45))
    assert hit is not None
    off_x, off_y, cropped = hit
    assert cropped.shape == (50, 50)

    # Invalidate
    cache.invalidate("p1.png")
    assert cache.get("p1.png", (10, 10, 60, 60), (15, 15, 45, 45)) is None


# -----------------------------------------------------------------------------
# Test 6: Fallback when pyphen is missing
# -----------------------------------------------------------------------------
def test_pyphen_missing_fallback(monkeypatch):
    import modules.rendering.smart_bubble_layout as sbl
    monkeypatch.setattr(sbl, "_PYPHEN_RU", None)
    # When pyphen is None, get_syllable_hyphenations should safely return []
    splits = sbl.get_syllable_hyphenations("переводчик")
    assert splits == []


# -----------------------------------------------------------------------------
# Test 7: wrap_and_layout_block integration & fallbacks
# -----------------------------------------------------------------------------
def test_wrap_and_layout_block_legacy_when_disabled(app):
    from modules.rendering.render import wrap_and_layout_block
    from modules.utils.textblock import TextBlock
    from PySide6.QtCore import Qt

    blk = TextBlock(text_bbox=[10, 10, 100, 50], bubble_bbox=[5, 5, 110, 60], text_class="text_bubble")
    blk.translation = "Простой текст для проверки обратной совместимости"

    res = wrap_and_layout_block(
        blk=blk,
        blk_list=[blk],
        image_rgb=None,
        image_path="dummy.png",
        font_family="Arial",
        line_spacing=1.0,
        outline_width=0.0,
        bold=False,
        italic=False,
        underline=False,
        alignment=Qt.AlignmentFlag.AlignCenter,
        direction=Qt.LayoutDirection.LeftToRight,
        max_font_size=20,
        min_font_size=10,
        target_lang_code="ru",
        smart_bubble_layout_enabled=False,  # Disabled!
    )
    rendered_text, font_size, rend_w, rend_h, r_box, v_margin, is_smart = res
    assert is_smart is False
    assert rendered_text != ""


def test_wrap_and_layout_block_shared_bubble_uses_legacy(app):
    from modules.rendering.render import wrap_and_layout_block
    from modules.utils.textblock import TextBlock
    from PySide6.QtCore import Qt

    b_shared = [5, 5, 110, 60]
    blk1 = TextBlock(text_bbox=[10, 10, 50, 50], bubble_bbox=b_shared, text_class="text_bubble")
    blk1.translation = "Реплика 1"
    blk2 = TextBlock(text_bbox=[60, 10, 100, 50], bubble_bbox=b_shared, text_class="text_bubble")
    blk2.translation = "Реплика 2"

    res = wrap_and_layout_block(
        blk=blk1,
        blk_list=[blk1, blk2],
        image_rgb=None,
        image_path="dummy.png",
        font_family="Arial",
        line_spacing=1.0,
        outline_width=0.0,
        bold=False,
        italic=False,
        underline=False,
        alignment=Qt.AlignmentFlag.AlignCenter,
        direction=Qt.LayoutDirection.LeftToRight,
        max_font_size=20,
        min_font_size=10,
        target_lang_code="ru",
        smart_bubble_layout_enabled=True,
    )
    rendered_text, font_size, rend_w, rend_h, r_box, v_margin, is_smart = res
    # Shared bubble without recovery split falls back to legacy
    assert is_smart is False


def test_wrap_and_layout_block_shared_bubble_smart_when_split(app):
    from modules.rendering.render import wrap_and_layout_block
    from modules.rendering.smart_bubble_layout import GLOBAL_MASK_CACHE
    from modules.utils.textblock import TextBlock
    from PySide6.QtCore import Qt

    b_shared = [0, 0, 300, 150]
    blk1 = TextBlock(text_bbox=[20, 20, 120, 100], bubble_bbox=b_shared, text_class="text_bubble")
    blk1.translation = "Реплика первая"
    blk2 = TextBlock(text_bbox=[160, 20, 260, 100], bubble_bbox=b_shared, text_class="text_bubble")
    blk2.translation = "Реплика вторая"

    # Pre-populate lobe mask in mask cache for blk1
    lobe_mask = np.zeros((150, 300), dtype=np.uint8)
    lobe_mask[10:130, 10:140] = 1
    GLOBAL_MASK_CACHE.put("shared.png", b_shared, blk1.xyxy, lobe_mask)

    res = wrap_and_layout_block(
        blk=blk1,
        blk_list=[blk1, blk2],
        image_rgb=None,
        image_path="shared.png",
        font_family="Arial",
        line_spacing=1.0,
        outline_width=0.0,
        bold=False,
        italic=False,
        underline=False,
        alignment=Qt.AlignmentFlag.AlignCenter,
        direction=Qt.LayoutDirection.LeftToRight,
        max_font_size=20,
        min_font_size=10,
        target_lang_code="ru",
        smart_bubble_layout_enabled=True,
    )
    rendered_text, font_size, rend_w, rend_h, r_box, v_margin, is_smart = res
    assert is_smart is True
    assert rendered_text != ""
    pos_x, pos_y, bw, bh = r_box
    # Verify rendered box is centered near the lobe center (75, 70)
    assert 50 < pos_x + bw / 2.0 < 100


def test_gui_on_blk_rendered_smart_layout(app):
    from PySide6.QtWidgets import QWidget
    from PySide6.QtGui import QTextOption, QPixmap
    from app.ui.canvas.image_viewer import ImageViewer
    from app.controllers.text import TextController
    from app.ui.canvas.text_item import TextBlockItem
    from modules.utils.textblock import TextBlock
    from PySide6.QtCore import Qt

    parent = QWidget()
    viewer = ImageViewer(parent)
    pix = QPixmap(200, 200)
    viewer.setPhoto(pix)

    class DummyBtn:
        def property(self, prop): return "#000000"
        def isChecked(self): return False

    class DummyCombo:
        def currentText(self): return "12"

    class DummySlider:
        def value(self): return 0

    class DummySpin:
        def value(self): return 10

    from PySide6 import QtCore
    class DummyMain(QtCore.QObject):
        def __init__(self):
            super().__init__()
            self.webtoon_mode = False
            self.curr_img_idx = 0
            self.image_files = ["test.png"]
            self.image_viewer = viewer
            self.lang_mapping = {"Русский": "Russian"}
            self.button_to_alignment = {0: Qt.AlignmentFlag.AlignCenter}
            self.curvature_slider = DummySlider()
            self.blk_list = []
            self.outline_checkbox = DummyBtn()
            self.letter_spacing_dropdown = DummyCombo()
            self.word_spacing_dropdown = DummyCombo()
            self.t_combo = DummyCombo()
            self.t_combo.currentText = lambda: "Русский"
            self.font_dropdown = DummyCombo()
            self.font_dropdown.currentText = lambda: "Arial"
            self.block_font_color_button = DummyBtn()
            self.outline_font_color_button = DummyBtn()
            self.outline_width_dropdown = DummyCombo()
            self.outline_width_dropdown.currentText = lambda: "1.0"
            self.bold_button = DummyBtn()
            self.italic_button = DummyBtn()
            self.underline_button = DummyBtn()
            self.line_spacing_dropdown = DummyCombo()
            self.line_spacing_dropdown.currentText = lambda: "1.15"
            self.fixed_font_size_checkbox = DummyBtn()
            self.alignment_tool_group = DummyBtn()
            self.alignment_tool_group.get_dayu_checked = lambda: 0
            self.font_size_dropdown = DummyCombo()
            self.commands = []

            # Mock settings_page
            class DummyUI:
                min_font_spinbox = DummySpin()
                max_font_spinbox = DummySpin()
                uppercase_checkbox = DummyBtn()
                smart_bubble_layout_checkbox = DummyBtn()
            class DummySettingsPage:
                ui = DummyUI()
            self.settings_page = DummySettingsPage()
        def push_command(self, cmd):
            self.commands.append(cmd)
        def tr(self, s): return s

    main = DummyMain()
    text_ctrl = TextController(main)

    blk = TextBlock(text_bbox=[50, 60, 150, 120], bubble_bbox=[40, 50, 160, 130], text_class="text_bubble")
    blk.translation = "Тестовый текст"
    blk._render_layout_info = {
        "is_smart": True,
        "position": (45.0, 55.0),
        "width": 110.0,
        "height": 70.0,
        "v_margin": 0.0,
        "font_size": 16.0,
    }

    # Call on_blk_rendered: must NOT raise NameError or any exception!
    text_ctrl.on_blk_rendered("Тестовый\nтекст", 16, blk, "test.png")

    # Verify that text item was added
    items = [it for it in viewer.scene().items() if isinstance(it, TextBlockItem)]
    assert len(items) == 1
    item = items[0]
    assert item.toPlainText() == "Тестовый\nтекст"
    assert getattr(item, "_is_smart_layout", False) is True
    assert item.document().defaultTextOption().wrapMode() == QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere
    assert item.pos().x() == 45.0
    assert item.pos().y() == 55.0


def test_prepare_tokens_with_glue_punctuation():
    # Test normalization of space before punctuation
    tokens1 = prepare_tokens_with_glue("Ты думаешь, я бесхребетный ? тряпка...", is_russian=True)
    assert "бесхребетный?" in tokens1
    assert "бесхребетный ?" not in tokens1

    tokens2 = prepare_tokens_with_glue("Нет . Я думаю", is_russian=True)
    assert tokens2[0] == "Нет."
    assert " ." not in tokens2[0]

    # Test spaced dash / hyphen gluing
    tokens3 = prepare_tokens_with_glue("сострадательный - идеалистичный", is_russian=True)
    assert tokens3[0] == "сострадательный -"
    assert tokens3[1] == "идеалистичный"

    tokens4 = prepare_tokens_with_glue("одно слабое звено — и всё идёт прахом.", is_russian=True)
    assert "звено —" in tokens4
    # Ensure dash never starts a token alone
    assert "—" not in tokens4


def test_get_syllable_hyphenations_with_punctuation():
    from modules.rendering.smart_bubble_layout import get_syllable_hyphenations
    splits = get_syllable_hyphenations("прекрасно!")
    assert len(splits) > 0
    for p1, p2 in splits:
        assert p1.endswith("-")
        assert p2.endswith("!")
        assert "!" not in p1


def test_comfort_first_padding_clamping():
    import numpy as np
    from modules.rendering.smart_bubble_layout import smart_bubble_layout

    # Test bubble of size 200x100 -> min_dim = 100 -> 11% is 11px
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[10:90, 10:190] = 1

    def dummy_measure(text, font_size):
        return len(text) * font_size * 0.55

    def dummy_lh(font_size, line_spacing):
        return font_size * line_spacing

    best, _ = smart_bubble_layout(
        text="Проверка комфортной раскладки текста в облачке диалога.",
        interior_mask=mask,
        measure_fn=dummy_measure,
        get_line_height_fn=dummy_lh,
        init_font_size=16.0,
        min_font_size=10.0,
        is_fixed_font=False,
        is_russian=True,
    )
    assert best is not None
    # Comfort pad for min_dim ~ 80 should be between 8 and 24
    assert 8 <= best.margin <= 24


def test_target_center_in_mask():
    from modules.rendering.smart_bubble_layout import get_mask_profile
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:80, 40:160] = 1

    # Desired center slightly offset from mask centroid but with great clearance
    target = (105.0, 52.0)
    center, _ = get_mask_profile(mask, target_center=target)
    assert center is not None
    assert abs(center[0] - target[0]) < 1e-3
    assert abs(center[1] - target[1]) < 1e-3


def test_target_center_outside_mask_fallback():
    from modules.rendering.smart_bubble_layout import get_mask_profile, smart_bubble_layout
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:80, 40:160] = 1

    # Target outside the bubble mask (e.g. at (10, 10))
    # Constraint: center strictly anchors to target_center without clearance/blend
    target = (10.0, 10.0)
    center, _ = get_mask_profile(mask, target_center=target)
    assert center is not None
    cx, cy = center
    assert (cx, cy) == (10.0, 10.0)

    # When running layout, axis = 10.0 is outside [40, 160], so configuration is invalid
    best_cand, _ = smart_bubble_layout(
        text="Проверка длинного текста",
        interior_mask=mask,
        measure_fn=lambda t, s: len(t) * 10.0,
        get_line_height_fn=lambda s, sp: 20.0,
        target_center=target,
    )
    # Target outside mask cannot fit
    assert best_cand is None or not best_cand.fits


def test_wrap_and_layout_block_anchored_to_bubble_xyxy(app):
    from modules.utils.textblock import TextBlock
    from modules.rendering.render import wrap_and_layout_block

    # Create oval mask
    img_rgb = np.zeros((300, 300, 3), dtype=np.uint8)
    # Bubble bbox: [50, 40, 250, 240] -> center = (150.0, 140.0)
    b_xyxy = [50, 40, 250, 240]
    t_xyxy = [80, 80, 220, 200]

    blk = TextBlock(
        text_bbox=t_xyxy,
        bubble_bbox=b_xyxy,
        text_class="text_bubble",
        translation="Текст внутри пузыря речи",
        font_size=16,
    )

    res = wrap_and_layout_block(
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
        max_font_size=20,
        min_font_size=8,
        target_lang_code="ru",
        smart_bubble_layout_enabled=True,
    )
    # res[4] is (pos_x, pos_y, item_width, total_h)
    box = res[4]
    rendered_cx = box[0] + box[2] / 2.0
    rendered_cy = box[1] + box[3] / 2.0
    expected_cx = (b_xyxy[0] + b_xyxy[2]) / 2.0
    expected_cy = (b_xyxy[1] + b_xyxy[3]) / 2.0

    assert abs(rendered_cx - expected_cx) < 0.5
    assert abs(rendered_cy - expected_cy) < 0.5


def test_shared_center_axis_symmetric_bounds():
    from modules.rendering.smart_bubble_layout import smart_bubble_layout
    # Asymmetric mask: left is at x=30, right is at x=190, H=100
    # Axis cx = 100 -> min(100 - 30, 190 - 100) = min(70, 90) = 70 -> w = 140
    mask = np.zeros((100, 220), dtype=np.uint8)
    mask[15:85, 30:190] = 1

    best_cand, _ = smart_bubble_layout(
        text="Слово слово слово",
        interior_mask=mask,
        measure_fn=lambda t, s: len(t) * 8.0,
        get_line_height_fn=lambda s, sp: 20.0,
        target_center=(100.0, 50.0),
        init_font_size=16.0,
    )
    assert best_cand is not None
    assert best_cand.fits
    assert best_cand.center_x == 100.0
    for info in best_cand.lines_info:
        assert info["width"] <= info["avail_width"]





