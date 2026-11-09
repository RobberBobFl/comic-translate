"""Page leave/return must not move text laid out by Smart Layout.

A smart text item is laid out with NoWrap and a zero document margin.  Those
two attributes used to be dropped when the page state was serialized, so the
returned item was recreated as a WordWrap item with Qt's default 4 px margin,
re-wrapped at the saved width and drifted (text box grew, ink moved down).
Legacy items are WordWrap both live and after reload, which is why only the
smart path was affected.

The save format now carries a ``smart_layout`` flag.  Old files have no such
key and load exactly as before (WordWrap), so this is backward compatible.
"""

import os

if os.environ.get("QT_QPA_PLATFORM", "") == "":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

import cv2
import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QTextOption
from PySide6.QtWidgets import QApplication, QWidget

from app.ui.canvas.image_viewer import ImageViewer
from app.ui.canvas.text.text_item_properties import (
    TextItemProperties,
    smart_state_persist_enabled,
)
from modules.rendering.render import wrap_and_layout_block
from modules.utils.textblock import TextBlock

FONT = "DejaVu Sans"
TOL = 0.5  # px, per-block tolerance for box, position and ink centre

# (xyxy, bubble_xyxy, translation). Block 2 is a "merged" block: its bubble is
# the union of two page-spanning bubbles, as webtoon text_block_manager builds
# when it merges blocks across a page boundary.
PAGE_BLOCKS = [
    ([80, 110, 200, 190], [50, 70, 230, 210], "Привет, как дела?"),
    ([320, 115, 420, 175], [290, 80, 450, 200], "Хорошо, спасибо."),
    ([120, 420, 380, 480], [90, 370, 410, 510], "Это объединённый бабл."),
    ([160, 670, 340, 750], [130, 610, 370, 790],
     "И ещё одна реплика для проверки переноса строк."),
]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _new_viewer():
    # Keep the parent alive: ImageViewer's C++ scene dies with its parent.
    parent = QWidget()
    viewer = ImageViewer(parent)
    viewer._test_parent = parent
    return viewer


def _make_page():
    """Synthetic page: white background, outlined bubbles with ink strokes."""
    img = np.full((900, 500, 3), 255, np.uint8)

    def ellipse(cx, cy, rx, ry):
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, (0, 0, 0), 2)

    def ink_lines(x1, x2, ys):
        for y in ys:
            cv2.line(img, (x1, y), (x2, y), (0, 0, 0), 3)

    ellipse(140, 140, 90, 70)
    ink_lines(80, 200, [120, 140, 160, 180])
    ellipse(370, 140, 80, 60)
    ink_lines(320, 420, [125, 145, 165])
    ellipse(250, 440, 160, 70)
    ink_lines(120, 380, [430, 450, 470])
    ellipse(250, 700, 120, 90)
    ink_lines(160, 340, [680, 700, 720, 740])

    blocks = []
    for xyxy, bubble, translation in PAGE_BLOCKS:
        blk = TextBlock(text_bbox=list(xyxy), bubble_bbox=list(bubble),
                        text_class="text_bubble")
        blk.translation = translation
        blk.line_spacing = 1.0
        blocks.append(blk)
    return img, blocks


def _layout_all(blocks, rgb, smart):
    """Run the layout step of render_text_blocks for every block."""
    out = []
    for blk in blocks:
        rendered, font_size, rend_w, rend_h, r_box, v_margin, is_smart = \
            wrap_and_layout_block(
                blk=blk, blk_list=blocks, image_rgb=rgb,
                image_path="synthetic.png", font_family=FONT,
                line_spacing=1.0, outline_width=1.4, bold=False, italic=False,
                underline=False, alignment=Qt.AlignmentFlag.AlignCenter,
                direction=Qt.LayoutDirection.LeftToRight,
                max_font_size=16, min_font_size=10, target_lang_code="ru",
                smart_bubble_layout_enabled=smart, is_fixed_font=False,
                optical_vertical_center=True,
            )
        info = getattr(blk, "_render_layout_info", None) or {}
        out.append({
            "rendered": rendered, "font_size": font_size,
            "width": rend_w, "height": rend_h, "rbox": r_box,
            "v_margin": v_margin, "is_smart": is_smart,
            "line_spacing": float(info.get("line_spacing", 1.0)),
            "position": tuple(info.get("position", (r_box[0], r_box[1]))),
        })
    return out


@pytest.fixture(scope="module")
def smart_page(app):
    rgb, blocks = _make_page()
    layouts = _layout_all(blocks, rgb, smart=True)
    assert all(item["is_smart"] for item in layouts), \
        "synthetic page must exercise the smart path for every block"
    return layouts, blocks


@pytest.fixture(scope="module")
def legacy_page(app):
    rgb, blocks = _make_page()
    layouts = _layout_all(blocks, rgb, smart=False)
    assert not any(item["is_smart"] for item in layouts)
    return layouts, blocks


def _add_page(viewer, layouts):
    """Mirror TextController.on_blk_rendered's item construction."""
    items = {}
    for idx, layout in enumerate(layouts):
        render_box = layout["rbox"]
        props = TextItemProperties(
            text=layout["rendered"], plain_text=layout["rendered"],
            font_family=FONT, font_size=layout["font_size"],
            text_color=QColor("#000000"),
            alignment=Qt.AlignmentFlag.AlignCenter,
            line_spacing=layout["line_spacing"],
            outline_color=QColor("#FFFFFF"), outline_width=1.4,
            direction=Qt.LayoutDirection.LeftToRight,
            position=tuple(layout["position"]),
            rotation=0.0,
            block_id=f"blk{idx}",
        )
        props.width = layout["width"]
        props.v_margin = 0.0 if layout["is_smart"] else layout["v_margin"]

        item = viewer.add_text_item(props)
        if layout["is_smart"]:
            item._is_smart_layout = True
            opt = item.document().defaultTextOption()
            opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
            item.document().setDefaultTextOption(opt)
            item.document().setDocumentMargin(0.0)
        item.set_plain_text(layout["rendered"])
        item._render_box = (float(render_box[0]), float(render_box[1]),
                            float(render_box[2]), float(render_box[3]))
        items[f"blk{idx}"] = item
    return items


def _ink_center(item):
    rect = item.contentBoundingRect()
    w = max(1, int(np.ceil(rect.width())))
    h = max(1, int(np.ceil(rect.height())))
    img = QImage(w, h, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    painter.translate(-rect.x(), -rect.y())
    item.document().drawContents(painter)
    painter.end()
    arr = np.frombuffer(img.constBits(), np.uint8)
    arr = arr.reshape((h, img.bytesPerLine() // 4, 4))[:, :w, 3]
    ys, xs = np.where(arr > 0)
    if len(xs) == 0:
        return None
    return (rect.x() + (xs.min() + xs.max()) / 2.0,
            rect.y() + (ys.min() + ys.max()) / 2.0)


def _snapshot(items):
    snap = {}
    for block_id, item in items.items():
        rect = item.contentBoundingRect()
        snap[block_id] = {
            "pos": (item.pos().x(), item.pos().y()),
            "rect": (rect.x(), rect.y(), rect.width(), rect.height()),
            "ink": _ink_center(item),
        }
    return snap


def _leave_and_return(viewer):
    """Serialize the page as it is saved on leave and reload it on return."""
    state = viewer.save_state()
    other = _new_viewer()
    other.load_state(state)
    return state, other


def _reloaded_text_of(viewer, block_id):
    for item in viewer.text_items:
        if item.block_id == block_id:
            return item.toPlainText()
    return None


def _assert_page_stable(before, after):
    assert set(before) == set(after)
    for block_id, b0 in before.items():
        a0 = after[block_id]
        assert a0["pos"][0] == pytest.approx(b0["pos"][0], abs=TOL), block_id
        assert a0["pos"][1] == pytest.approx(b0["pos"][1], abs=TOL), block_id
        for i in range(4):
            assert a0["rect"][i] == pytest.approx(b0["rect"][i], abs=TOL), \
                f"{block_id} rect[{i}]"
        assert b0["ink"] is not None and a0["ink"] is not None, block_id
        assert a0["ink"][0] == pytest.approx(b0["ink"][0], abs=TOL), block_id
        assert a0["ink"][1] == pytest.approx(b0["ink"][1], abs=TOL), block_id


# ── Smart Layout: render, leave, return ────────────────────────────────────


def test_smart_page_leave_return_keeps_every_block_in_place(app, smart_page):
    smart_layouts, blocks = smart_page
    original_geometry = [(
        list(blk.xyxy),
        list(blk.bubble_xyxy) if blk.bubble_xyxy is not None else None,
    ) for blk in blocks]

    viewer = _new_viewer()
    items = _add_page(viewer, smart_layouts)
    before = _snapshot(items)
    state, reloaded = _leave_and_return(viewer)
    after = _snapshot({item.block_id: item for item in reloaded.text_items})

    _assert_page_stable(before, after)

    # Rendering and the page round-trip never touch the block's anchor boxes.
    for blk, (xyxy, bubble) in zip(blocks, original_geometry):
        assert list(blk.xyxy) == xyxy
        assert (list(blk.bubble_xyxy) if blk.bubble_xyxy is not None else None) == bubble

    # The smart layout state itself is what was persisted and restored.
    assert all(data.get("smart_layout") is True
               for data in state["text_items_state"])
    for item in reloaded.text_items:
        assert item._is_smart_layout is True
        assert item.document().defaultTextOption().wrapMode() == \
            QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere
        assert item.document().documentMargin() == pytest.approx(0.0)


def test_smart_merged_block_keeps_its_union_bubble(app, smart_page):
    """A block merged across a page boundary keeps xyxy/bubble and its text."""
    smart_layouts, blocks = smart_page
    merged = blocks[2]
    bubble_before = list(merged.bubble_xyxy)

    viewer = _new_viewer()
    _add_page(viewer, smart_layouts)
    _, reloaded = _leave_and_return(viewer)

    assert list(merged.xyxy) == PAGE_BLOCKS[2][0]
    assert list(merged.bubble_xyxy) == bubble_before
    assert reloaded.text_items  # merged block reloads as an item too
    assert any(item.block_id == "blk2" for item in reloaded.text_items)


def test_smart_roundtrip_stable_after_editing_text(app, smart_page):
    smart_layouts, _blocks = smart_page
    viewer = _new_viewer()
    items = _add_page(viewer, smart_layouts)

    edited = "Правка текста после отрисовки блока."
    items["blk1"].set_plain_text(edited)
    before = _snapshot(items)
    state, reloaded = _leave_and_return(viewer)
    after = _snapshot({item.block_id: item for item in reloaded.text_items})

    _assert_page_stable(before, after)
    assert _reloaded_text_of(reloaded, "blk1") == edited


# ── Legacy path stays as it was ────────────────────────────────────────────


def test_legacy_leave_return_is_unchanged(app, legacy_page):
    legacy_layouts, blocks = legacy_page
    original_geometry = [(
        list(blk.xyxy),
        list(blk.bubble_xyxy) if blk.bubble_xyxy is not None else None,
    ) for blk in blocks]
    viewer = _new_viewer()
    items = _add_page(viewer, legacy_layouts)
    before = _snapshot(items)
    state, reloaded = _leave_and_return(viewer)
    after = _snapshot({item.block_id: item for item in reloaded.text_items})

    _assert_page_stable(before, after)
    assert all(not data.get("smart_layout", False)
               for data in state["text_items_state"])
    for item in reloaded.text_items:
        assert not getattr(item, "_is_smart_layout", False)
        assert item.document().defaultTextOption().wrapMode() != \
            QTextOption.WrapMode.NoWrap
    for blk, (xyxy, bubble) in zip(blocks, original_geometry):
        assert list(blk.xyxy) == xyxy
        assert (list(blk.bubble_xyxy) if blk.bubble_xyxy is not None else None) == bubble


def test_state_without_smart_layout_field_loads_as_before(app):
    """Old page states have no smart_layout key and must load unchanged."""
    viewer = _new_viewer()
    props = TextItemProperties(
        text="Старое состояние страницы", plain_text="Старое состояние страницы",
        font_family=FONT, font_size=16, text_color=QColor("#000000"),
        outline_color=QColor("#FFFFFF"), outline_width=1.4,
        position=(40.0, 60.0), width=180.0, block_id="blk-legacy",
    )
    item = viewer.add_text_item(props)
    state = TextItemProperties.from_text_item(item).to_dict()
    state.pop("smart_layout", None)

    other = _new_viewer()
    other.add_text_item(state)
    reloaded = other.text_items[0]

    assert not getattr(reloaded, "_is_smart_layout", False)
    assert reloaded.document().defaultTextOption().wrapMode() != \
        QTextOption.WrapMode.NoWrap
    assert reloaded.document().documentMargin() == pytest.approx(4.0)
    assert reloaded.pos().x() == pytest.approx(40.0, abs=TOL)
    assert reloaded.toPlainText() == "Старое состояние страницы"


# ── Flag ───────────────────────────────────────────────────────────────────


def test_flag_disables_smart_state_persistence(app, smart_page, monkeypatch):
    smart_layouts, _blocks = smart_page
    monkeypatch.setenv("CT_SMART_LAYOUT_PERSIST", "0")
    assert not smart_state_persist_enabled()

    viewer = _new_viewer()
    _add_page(viewer, smart_layouts)
    state = viewer.save_state()
    assert all(not data.get("smart_layout", False)
               for data in state["text_items_state"])

    other = _new_viewer()
    other.load_state(state)
    for item in other.text_items:
        assert not getattr(item, "_is_smart_layout", False)
        assert item.document().defaultTextOption().wrapMode() != \
            QTextOption.WrapMode.NoWrap
