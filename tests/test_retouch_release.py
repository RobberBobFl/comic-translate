"""Headless tests for retouch paint stroke release handling.

Verifies that releasing the left mouse button always ends the paint stroke
(`paint_manager.painting` reset and `PaintCommand` emitted exactly once),
even when a TextBlockItem/MoveableRectItem is currently selected.
"""

import os

if os.environ.get("QT_QPA_PLATFORM", "") == "":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

from unittest.mock import MagicMock

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QMouseEvent, QPixmap
from PySide6.QtWidgets import QApplication

import pytest

from app.ui.canvas.image_viewer import ImageViewer
from app.ui.commands.paint import PaintCommand


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _make_viewer(app):
    v = ImageViewer(None)
    v.set_tool("paint")
    pix = QPixmap(200, 200)
    pix.fill(QColor(128, 128, 128, 255))
    v.setPhoto(pix)
    return v


def _ev(type_, local, button, buttons, mod=Qt.KeyboardModifier.NoModifier):
    scene = local
    return QMouseEvent(
        type_,
        local,    # localPos
        scene,    # scenePos
        scene,    # globalPos
        button,
        buttons,
        mod,
    )


def _press(viewer, pos, button=Qt.LeftButton):
    viewer.mousePressEvent(
        _ev(QMouseEvent.MouseButtonPress, pos, button, Qt.MouseButton.NoButton)
    )


def _move(viewer, pos, buttons=Qt.LeftButton):
    viewer.mouseMoveEvent(
        _ev(QMouseEvent.MouseMove, pos, Qt.MouseButton.NoButton, buttons)
    )


def _release(viewer, pos, button=Qt.LeftButton):
    viewer.mouseReleaseEvent(
        _ev(QMouseEvent.MouseButtonRelease, pos, button, Qt.MouseButton.NoButton)
    )


def test_end_stroke_called_on_left_release(app):
    v = _make_viewer(app)
    emitted = []
    v.command_emitted.connect(lambda c: emitted.append(c))

    scene_pos = v.mapToScene(v.viewport().rect().center())
    view_pos = v.mapFromScene(scene_pos)
    move_pos = v.mapFromScene(scene_pos + QPointF(20, 20))

    _press(v, view_pos, Qt.LeftButton)
    assert v.paint_manager.painting is True

    _move(v, move_pos, Qt.LeftButton)
    _release(v, move_pos, Qt.LeftButton)

    # painting flag must be reset on left-button release
    assert v.paint_manager.painting is False
    # exactly one PaintCommand emitted
    assert len(emitted) == 1
    assert isinstance(emitted[0], PaintCommand)

    # moving the mouse without any button must NOT resume painting
    _move(v, view_pos, Qt.MouseButton.NoButton)
    assert v.paint_manager.painting is False


def test_end_stroke_with_selected_text_item(app):
    v = _make_viewer(app)
    v._release_handle_item_interaction = MagicMock(return_value=True)

    emitted = []
    v.command_emitted.connect(lambda c: emitted.append(c))

    scene_pos = v.mapToScene(v.viewport().rect().center())
    view_pos = v.mapFromScene(scene_pos)
    move_pos = v.mapFromScene(scene_pos + QPointF(20, 20))

    _press(v, view_pos, Qt.LeftButton)
    assert v.paint_manager.painting is True
    _move(v, move_pos, Qt.LeftButton)
    _release(v, move_pos, Qt.LeftButton)

    # Even though item-interaction finished, the stroke must still be ended
    assert v.paint_manager.painting is False
    assert len(emitted) == 1
    assert isinstance(emitted[0], PaintCommand)
