"""Headless tests for the BubbleMaskEditor (raster mask edit for Expand Bubble).

Covers:
  - draw_clamp = visible zone + DRAW_CLAMP_MARGIN
  - press outside the visible zone never starts a stroke
  - brush adds pixels and cannot leave draw_clamp
  - eraser live preview is visible and erases progressively during the stroke
  - huge brush radius cannot escape the painter clipRect
  - Accept emits the edited mask and cleans the scene; Cancel does not
  - page switch mid-edit cancels the editor
"""

import numpy as np
import pytest
from PySide6.QtCore import QPointF

from app.ui.canvas.bubble_mask_editor import DRAW_CLAMP_MARGIN, BubbleMaskEditor

ZONE = (100, 50, 200, 150)


def _editor(main, viewer, mask, fragments=None):
    ed = BubbleMaskEditor(main, viewer, mask, fragments, zone=ZONE,
                          default_size=10)
    ed.start()
    return ed


def test_draw_clamp_extends_zone_by_margin(main, viewer, blank_mask):
    ed = _editor(main, viewer, blank_mask)
    x1, y1, x2, y2 = ZONE
    assert ed.draw_clamp == (x1 - DRAW_CLAMP_MARGIN, y1 - DRAW_CLAMP_MARGIN,
                             x2 + DRAW_CLAMP_MARGIN, y2 + DRAW_CLAMP_MARGIN)


def test_press_outside_zone_starts_nothing(main, viewer, blank_mask):
    ed = _editor(main, viewer, blank_mask)
    baseline = int((ed._mask_rgba[..., 3] > 0).sum())

    ed.start_stroke(QPointF(10, 10))

    assert ed._path is None
    assert int((ed._mask_rgba[..., 3] > 0).sum()) == baseline


def test_brush_adds_pixels_and_stays_inside_clamp(main, viewer, blank_mask):
    ed = _editor(main, viewer, blank_mask)
    baseline = int((ed._mask_rgba[..., 3] > 0).sum())

    ed.set_mode("brush")
    ed.set_size(10)
    ed.start_stroke(QPointF(150, 100))
    ed.continue_stroke(QPointF(190, 148))
    ed.end_stroke(QPointF(190, 148))

    alpha = ed._mask_rgba[..., 3]
    ys, xs = np.where(alpha > 0)
    bbox = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    cx1, cy1, cx2, cy2 = ed.draw_clamp
    assert bbox[0] >= cx1 and bbox[1] >= cy1
    assert bbox[2] <= cx2 and bbox[3] <= cy2
    assert int((alpha > 0).sum()) > baseline


def test_brush_live_pen_is_visible(main, viewer, blank_mask):
    ed = _editor(main, viewer, blank_mask)
    ed.set_mode("brush")
    ed.start_stroke(QPointF(150, 100))
    try:
        colour = ed._live_item.pen().color()
        assert colour.alpha() == 200
        assert colour.green() == 255
    finally:
        ed.end_stroke(QPointF(150, 100))


def test_huge_brush_cannot_escape_cliprect(main, viewer, blank_mask):
    """Brush radius must not paint past draw_clamp -- the painter is clipped."""
    ed = _editor(main, viewer, blank_mask)
    ed.set_mode("brush")
    ed.set_size(80)
    cx1, cy1, cx2, cy2 = ed.draw_clamp
    ed.start_stroke(QPointF(cx1 + 1, cy1 + 1))
    ed.end_stroke(QPointF(cx1 + 1, cy1 + 1))

    ys, xs = np.where(ed._mask_rgba[..., 3] > 0)
    assert xs.min() >= cx1 and ys.min() >= cy1
    assert xs.max() + 1 <= cx2 and ys.max() + 1 <= cy2


def test_eraser_live_preview_is_visible_and_progressive(main, viewer, blank_mask):
    """Regression: the eraser must show its stroke live, like the brush."""
    ed = _editor(main, viewer, blank_mask)
    ed.set_mode("eraser")
    ed.set_size(30)

    before = int((ed._mask_rgba[..., 3] > 0).sum())
    ed.start_stroke(QPointF(150, 100))
    assert ed._live_item.pen().color().alpha() > 0, \
        "eraser live pen must be visible during the stroke"
    after_start = int((ed._mask_rgba[..., 3] > 0).sum())

    ed.continue_stroke(QPointF(170, 120))
    after_move = int((ed._mask_rgba[..., 3] > 0).sum())
    ed.end_stroke(QPointF(170, 120))

    assert after_start < before, "erase must apply on press"
    assert after_move < after_start, "erase must progress during the stroke"
    assert ed._mask_rgba[100, 150, 3] == 0



def test_click_dot_is_brush_size_wide(main, viewer):
    """A single click paints a dot exactly brush_size wide; with the fat pen
    active on drawEllipse it used to be 2x (fill + pen outline)."""
    mask = np.zeros((200, 300), np.uint8)
    ed = _editor(main, viewer, mask)
    ed.set_mode("brush")
    ed.set_size(10)
    ed.start_stroke(QPointF(150, 100))
    ed.end_stroke(QPointF(150, 100))

    alpha = ed._mask_rgba[..., 3]
    ys, xs = np.where(alpha > 127)
    assert xs.max() - xs.min() + 1 == 10
    assert ys.max() - ys.min() + 1 == 10


def test_eraser_dot_wipes_the_full_dot(main, viewer, blank_mask):
    """Eraser click must wipe the full brush_size circle (the old fat-pen
    ellipse wiped only a ring, leaving the centre at 255)."""
    ed = _editor(main, viewer, blank_mask)
    ed.set_mode("eraser")
    ed.set_size(10)
    ed.start_stroke(QPointF(150, 100))
    ed.end_stroke(QPointF(150, 100))

    alpha = ed._mask_rgba[..., 3]
    assert alpha[100, 150] == 0, "dot centre must be wiped"
    wiped = int((alpha[100, 145:156] == 0).sum())
    assert wiped >= 8, f"dot must wipe ~brush_size wide, wiped {wiped}"
    assert alpha[100, 140] == 255, "outside the dot must stay intact"

def test_accept_emits_mask_and_cleans_scene(main, viewer, blank_mask):
    ed = _editor(main, viewer, blank_mask)
    captured = {}
    ed.accepted.connect(lambda m: captured.update(mask=m))

    ed._on_accept()

    mask = captured.get("mask")
    assert mask is not None
    assert mask.shape == blank_mask.shape
    assert ed._display_item is None
    assert ed._dim_item is None
    assert ed._frame_item is None
    assert ed._toolbar is None
    assert len(viewer._scene.items()) == 0


def test_accept_keeps_binary_masks_unchanged(main, viewer, blank_mask):
    """recover_bubble() masks are binary 0/255: the 50% alpha threshold on
    accept must not alter them (the fix must not touch algorithmic masks)."""
    ed = BubbleMaskEditor(main, viewer, blank_mask, zone=ZONE, default_size=10)
    captured = {}
    ed.accepted.connect(lambda m: captured.update(mask=m))

    ed._on_accept()

    assert (captured["mask"] == blank_mask).all()





def test_cancel_emits_no_mask(main, viewer, blank_mask):
    ed = _editor(main, viewer, blank_mask)
    captured = {}
    ed.accepted.connect(lambda m: captured.setdefault("accepted", m))
    ed.rejected.connect(lambda: captured.setdefault("rejected", True))

    ed._on_reject()

    assert "accepted" not in captured
    assert captured.get("rejected") is True
    assert ed._display_item is None
    assert ed._toolbar is None


def test_page_change_cancels_editor(main, viewer, blank_mask):
    ed = _editor(main, viewer, blank_mask)
    captured = {}
    ed.rejected.connect(lambda: captured.setdefault("rejected", True))

    viewer.page_changed.emit(3)

    assert captured.get("rejected") is True
    assert ed._display_item is None


def test_fragments_shown_in_initial_display(main, viewer, blank_mask, blank_fragments):
    ed = _editor(main, viewer, blank_mask, blank_fragments)
    # fragment pixels are red in the display buffer, mask pixels green
    assert tuple(ed._display[160, 210]) == (255, 0, 0, 220)
    assert tuple(ed._display[100, 150]) == (0, 255, 0, 200)




