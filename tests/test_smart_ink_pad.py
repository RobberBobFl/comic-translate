"""Smart Layout must not clip the ink that rises above the document box.

Smart items are NoWrap with ``setDocumentMargin(0)``, so
``QGraphicsTextItem.boundingRect()`` starts at the line-box top.  In a comic
face such as NM Shonen 2 the glyph ink of Ё dots / Й breve (and even plain
caps) plus the 1.4 px outline reach above that line, and Qt clips both the
paint and the item cache at ``boundingRect()``: the top of the line was sawed
off and sat flush against the dashed frame.  Legacy items carry Qt's 4 px
document margin plus the centering frame margin and manual items carry the
4 px margin, which is why only the smart path was affected.

The fix reserves the measured first-line overhang in ``boundingRect()`` for
smart items only.  The drawing area grows; the document origin, item pos,
glyph pixels, content rect and saved geometry stay put.  It is behind
``CT_SMART_INK_PAD`` (default on, ``=0`` restores the old behaviour).

Run with ``QT_QPA_PLATFORM=offscreen`` (set below when missing).
"""

import os

if os.environ.get("QT_QPA_PLATFORM", "") == "":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QColor, QFontDatabase, QImage, QPainter, QPixmap, QTextOption,
)
from PySide6.QtWidgets import (
    QApplication, QStyleOptionGraphicsItem, QWidget,
)

from app.ui.canvas.image_viewer import ImageViewer
from app.ui.canvas.save_renderer import ImageSaveRenderer
from app.ui.canvas.text.text_item_properties import TextItemProperties

FONT = "DejaVu Sans"
# A wide outline makes the overhang unambiguous with any font; DejaVu alone
# already reaches ~2 px above the NoWrap document box with 1.4 px.
OUTLINE = 4.0
TEXT = "ЁЖИК ЙОД ЁЛКА"
PAGE_W, PAGE_H = 320, 240
POS = (30.0, 40.0)
INK_TOL = 1.0  # px, direct item paint vs scene render


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _new_viewer():
    # Keep the parent alive: ImageViewer's C++ scene dies with its parent.
    parent = QWidget()
    viewer = ImageViewer(parent)
    viewer._test_parent = parent
    return viewer


def _smart_props(text=TEXT, font=FONT, size=20, outline=OUTLINE, pos=POS,
                 width=220.0):
    return TextItemProperties(
        text=text, plain_text=text, font_family=font, font_size=size,
        text_color=QColor("#000000"),
        alignment=Qt.AlignmentFlag.AlignCenter, line_spacing=1.0,
        outline_color=QColor("#FFFFFF") if outline else None,
        outline_width=outline or 1.0,
        direction=Qt.LayoutDirection.LeftToRight,
        position=pos, rotation=0.0, width=width, block_id="blk",
    )


def _add_smart_item(viewer, **kwargs):
    """Mirror TextController.on_blk_rendered's smart item construction."""
    item = viewer.add_text_item(_smart_props(**kwargs))
    item._is_smart_layout = True
    opt = item.document().defaultTextOption()
    opt.setWrapMode(QTextOption.WrapMode.NoWrap)
    item.document().setDefaultTextOption(opt)
    item.document().setDocumentMargin(0.0)
    item.set_plain_text(item.plain_text if hasattr(item, "plain_text") else
                        kwargs.get("text", TEXT))
    return item


def _img_ink(img, x0, y0):
    """Ink bbox (alpha > 8) of a QImage, shifted back to item coords."""
    w, h = img.width(), img.height()
    arr = np.frombuffer(img.constBits(), np.uint8)
    arr = arr.reshape((h, img.bytesPerLine() // 4, 4))[:, :w, 3]
    ys, xs = np.where(arr > 8)
    if len(xs) == 0:
        return None
    return (xs.min() + x0, ys.min() + y0, xs.max() + x0, ys.max() + y0)


def _unclipped_ink(item, pad=48):
    """Paint the item with a huge exposed rect: the whole ink, no clip."""
    r = item.boundingRect()
    x0, y0 = r.left() - pad, r.top() - pad
    w = int(np.ceil(r.width() + 2 * pad)) + 2
    h = int(np.ceil(r.height() + 2 * pad)) + 2
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.translate(-x0, -y0)
    opt = QStyleOptionGraphicsItem()
    opt.exposedRect = QRectF(x0, y0, w, h)
    item.paint(painter, opt, None)
    painter.end()
    return _img_ink(img, x0, y0)


def _glyph_ink(item):
    """Unclipped ink of the glyphs alone (selection outlines switched off)."""
    saved = item.selection_outlines
    item.selection_outlines = []
    try:
        return _unclipped_ink(item)
    finally:
        item.selection_outlines = saved


def _scene_ink(viewer, item, pad=48):
    """Ink as the canvas/render pipeline draws it (scene.render + cache)."""
    r = item.boundingRect()
    src = item.mapRectToScene(r).adjusted(-pad, -pad, pad, pad)
    w = int(np.ceil(src.width()))
    h = int(np.ceil(src.height()))
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    viewer._scene.render(painter, QRectF(0, 0, w, h), src)
    painter.end()
    return _img_ink(img, src.left() - item.pos().x(), src.top() - item.pos().y())


def _ink_center(item):
    saved = item.selection_outlines
    item.selection_outlines = []
    try:
        r = item.boundingRect()
        pad = 48
        x0, y0 = r.left() - pad, r.top() - pad
        w = int(np.ceil(r.width() + 2 * pad)) + 2
        h = int(np.ceil(r.height() + 2 * pad)) + 2
        img = QImage(w, h, QImage.Format.Format_ARGB32)
        img.fill(0)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.translate(-x0, -y0)
        opt = QStyleOptionGraphicsItem()
        opt.exposedRect = QRectF(x0, y0, w, h)
        item.paint(painter, opt, None)
        painter.end()
    finally:
        item.selection_outlines = saved
    arr = np.frombuffer(img.constBits(), np.uint8)
    arr = arr.reshape((h, img.bytesPerLine() // 4, 4))[:, :w, 3]
    ys, xs = np.where(arr > 8)
    if len(xs) == 0:
        return None
    return (xs.min() + xs.max()) / 2.0 + x0, (ys.min() + ys.max()) / 2.0 + y0


def _black_page():
    # Exports composite onto an opaque page, so the white outline is measured
    # on black: the outermost ink row shows up even when the glyphs themselves
    # start below the document box (DejaVu's ascent covers Ё/Й).
    image = QImage(PAGE_W, PAGE_H, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.black)
    return image


def _rect_close(a, b, tol=0.5):
    return (abs(a.x() - b.x()) <= tol and abs(a.y() - b.y()) <= tol
            and abs(a.width() - b.width()) <= tol
            and abs(a.height() - b.height()) <= tol)


def _bright_top(arr, x0, x1, thr=200):
    """Top row of light (outline) pixels inside the x band on a black page."""
    sub = arr[:, max(0, int(x0)):min(arr.shape[1], int(x1))]
    mask = sub.min(axis=2) > thr
    rows = np.where(mask.any(axis=1))[0]
    return int(rows.min()) if len(rows) else None


# ── the clip itself ────────────────────────────────────────────────────────


def test_smart_top_ink_survives_scene_render(app):
    viewer = _new_viewer()
    item = _add_smart_item(viewer)

    pad = item._smart_ink_pad
    assert pad > 0, "smart item must reserve its first-line overhang"
    assert item.boundingRect() == \
        item.contentBoundingRect().adjusted(-pad, -pad, pad, pad)

    ref = _unclipped_ink(item)
    assert ref[1] < item.contentBoundingRect().top(), \
        "test text must draw ink above the NoWrap document box"

    got = _scene_ink(viewer, item)
    assert got is not None
    for i in range(4):
        assert got[i] == pytest.approx(ref[i], abs=INK_TOL), \
            f"scene ink clipped on side {i}: {got} vs {ref}"


def test_pad_covers_the_overhang_without_huge_halo(app):
    viewer = _new_viewer()
    item = _add_smart_item(viewer)
    ref = _unclipped_ink(item)
    top = item.boundingRect().top()
    assert top <= ref[1] + 0.01, "reserved area must contain the ink"
    # Estimator adds >= 1 px for antialiasing, but must stay tight.
    assert top >= ref[1] - 4.0, f"pad too large: box top {top}, ink top {ref[1]}"


def test_glyph_pixels_and_pos_do_not_move_with_pad(app, monkeypatch):
    viewer = _new_viewer()
    item = _add_smart_item(viewer)

    pos = (item.pos().x(), item.pos().y())
    content = item.contentBoundingRect()
    ink_on = _unclipped_ink(item)
    center_on = _ink_center(item)

    monkeypatch.setenv("CT_SMART_INK_PAD", "0")
    item.refresh_smart_ink_pad()  # the env flag is read on the next refresh
    ink_off = _unclipped_ink(item)
    center_off = _ink_center(item)

    assert (item.pos().x(), item.pos().y()) == pos
    assert _rect_close(item.contentBoundingRect(), content, tol=0.01)
    assert item._smart_ink_pad == 0.0
    for i in range(4):
        assert ink_on[i] == pytest.approx(ink_off[i], abs=0.5)
    assert center_on[0] == pytest.approx(center_off[0], abs=0.5)
    assert center_on[1] == pytest.approx(center_off[1], abs=0.5)


def test_legacy_and_manual_items_are_untouched(app):
    viewer = _new_viewer()
    props = TextItemProperties(
        text=TEXT, plain_text=TEXT, font_family=FONT, font_size=20,
        text_color=QColor("#000000"), alignment=Qt.AlignmentFlag.AlignCenter,
        line_spacing=1.0, outline_color=QColor("#FFFFFF"),
        outline_width=OUTLINE, direction=Qt.LayoutDirection.LeftToRight,
        position=POS, rotation=0.0, width=200.0, block_id="legacy",
    )
    item = viewer.add_text_item(props)
    item.set_plain_text(TEXT)

    item.refresh_smart_ink_pad()  # must be a no-op without the smart flag
    assert item._smart_ink_pad == 0.0
    assert item.boundingRect() == item.contentBoundingRect()
    assert item.document().documentMargin() == pytest.approx(4.0)
    assert item.document().defaultTextOption().wrapMode() != \
        QTextOption.WrapMode.NoWrap


def test_flag_off_restores_the_old_clipping(app, monkeypatch):
    monkeypatch.setenv("CT_SMART_INK_PAD", "0")
    viewer = _new_viewer()
    item = _add_smart_item(viewer)

    assert item._smart_ink_pad == 0.0
    assert item.boundingRect() == item.contentBoundingRect()

    ref = _unclipped_ink(item)
    got = _scene_ink(viewer, item)
    assert ref[1] < item.contentBoundingRect().top()
    assert got[1] - ref[1] > 2.0, \
        "with the flag off the old clipped behaviour must come back"


def test_content_frame_variant_keeps_ink(app, monkeypatch):
    monkeypatch.setenv("CT_SMART_INK_PAD_FRAME", "content")
    viewer = _new_viewer()
    item = _add_smart_item(viewer)
    item.setSelected(True)
    assert item._content_frame_only()

    ref = _unclipped_ink(item)
    got = _scene_ink(viewer, item)
    for i in range(4):
        assert got[i] == pytest.approx(ref[i], abs=INK_TOL)


# ── round-trip and exports ─────────────────────────────────────────────────


def test_pad_survives_save_load_without_accumulation(app):
    viewer = _new_viewer()
    item = _add_smart_item(viewer)
    pos = (item.pos().x(), item.pos().y())
    rect = item.contentBoundingRect()
    pad = item._smart_ink_pad
    ink = _unclipped_ink(item)
    assert pad > 0

    state = viewer.save_state()
    saved = state["text_items_state"][0]
    assert saved.get("smart_layout") is True
    assert saved["width"] == pytest.approx(rect.width(), abs=0.5)
    assert saved["height"] == pytest.approx(rect.height(), abs=0.5)

    current = item
    for _ in range(3):
        other = _new_viewer()
        other.load_state(state)
        current = other.text_items[0]
        assert current._is_smart_layout is True
        assert current._smart_ink_pad == pytest.approx(pad, abs=0.5)
        assert (current.pos().x(), current.pos().y()) == \
            pytest.approx(pos, abs=0.5)
        assert _rect_close(current.contentBoundingRect(), rect)
        reloaded_ink = _unclipped_ink(current)
        for i in range(4):
            assert reloaded_ink[i] == pytest.approx(ink[i], abs=0.5)
        state = other.save_state()
        assert state["text_items_state"][0].get("smart_layout") is True
        pad_now = current._smart_ink_pad
        assert pad_now == pytest.approx(pad, abs=0.5), \
            "pad must not grow on repeated save/load cycles"


def test_regular_export_keeps_top_ink(app):
    viewer = _new_viewer()
    viewer.setPhoto(QPixmap.fromImage(_black_page()))
    item = _add_smart_item(viewer)

    expected_top = _unclipped_ink(item)[1] + item.pos().y()
    width = item.contentBoundingRect().width()

    arr = viewer.get_image_array(paint_all=True)
    assert arr is not None and arr.ndim == 3
    top = _bright_top(arr, POS[0] - 5, POS[0] + width + 5)
    assert top is not None
    assert top == pytest.approx(expected_top, abs=2.0), \
        f"export clipped the top: light row {top}, ink top {expected_top}"


def test_saved_file_export_keeps_top_ink(app):
    viewer = _new_viewer()
    viewer.setPhoto(QPixmap.fromImage(_black_page()))
    item = _add_smart_item(viewer)

    expected_top = _unclipped_ink(item)[1] + item.pos().y()
    width = item.contentBoundingRect().width()

    state = viewer.save_state()
    page = np.zeros((PAGE_H, PAGE_W, 3), np.uint8)
    renderer = ImageSaveRenderer(page)
    renderer.add_state_to_image(state)
    out = renderer.render_to_image()

    top = _bright_top(out, POS[0] - 5, POS[0] + width + 5)
    assert top is not None
    assert top == pytest.approx(expected_top, abs=2.0), \
        f"saved file clipped the top: light row {top}, ink top {expected_top}"


def test_saved_file_export_flag_off_clips(app, monkeypatch):
    monkeypatch.setenv("CT_SMART_INK_PAD", "0")
    viewer = _new_viewer()
    viewer.setPhoto(QPixmap.fromImage(_black_page()))
    item = _add_smart_item(viewer)

    expected_top = _unclipped_ink(item)[1] + item.pos().y()
    width = item.contentBoundingRect().width()

    state = viewer.save_state()
    page = np.zeros((PAGE_H, PAGE_W, 3), np.uint8)
    renderer = ImageSaveRenderer(page)
    renderer.add_state_to_image(state)
    out = renderer.render_to_image()

    top = _bright_top(out, POS[0] - 5, POS[0] + width + 5)
    assert top is not None
    assert top - expected_top >= 2.0, \
        "flag off must reproduce the clipped saved image"


# ── the user's font: NM Shonen 2 with Ё / Й and a 1.4 px outline ───────────


def test_nm_shonen_diacritics_are_not_sawed_off(app):
    # Per-user font: conftest redirects HOME, so it is only visible when the
    # suite runs outside that redirect. The fixture verification covers it.
    if "NM Shonen 2" not in QFontDatabase.families():
        pytest.skip("NM Shonen 2 is not visible (tests redirect HOME)")

    viewer = _new_viewer()
    item = _add_smart_item(viewer, text="ЁЖИК ЙОД", font="NM Shonen 2",
                           size=16, outline=1.4, width=160.0)

    assert item._smart_ink_pad >= 6.0, "Ё digits / Й breve overhang several px"
    ref = _unclipped_ink(item)
    got = _scene_ink(viewer, item)
    for i in range(4):
        assert got[i] == pytest.approx(ref[i], abs=INK_TOL)
