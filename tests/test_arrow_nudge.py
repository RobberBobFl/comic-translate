import os

if os.environ.get("QT_QPA_PLATFORM", "") == "":
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QKeyEvent, QPixmap
from PySide6.QtWidgets import QApplication

import pytest

from app.ui.canvas.image_viewer import ImageViewer
from app.ui.canvas.text_item import TextBlockItem
from app.ui.canvas.text.text_item_properties import TextItemProperties
from app.ui.canvas.rectangle import MoveableRectItem
from app.ui.commands.box import TextItemMoveCommand, BoxesChangeCommand
from modules.utils.textblock import TextBlock


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _make_viewer(app):
    v = ImageViewer(None)
    pix = QPixmap(500, 500)
    pix.fill(QColor(200, 200, 200, 255))
    v.setPhoto(pix)
    return v


def _key_press(viewer, key, modifiers=Qt.KeyboardModifier.NoModifier):
    event = QKeyEvent(QKeyEvent.Type.KeyPress, key, modifiers)
    viewer.keyPressEvent(event)
    return event


def test_arrow_nudge_text_item(app):
    viewer = _make_viewer(app)
    props = TextItemProperties(
        text="Hello World",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(100.0, 100.0),
    )
    item = viewer.add_text_item(props)
    item.selected = True

    # Arrow Right (1px)
    _key_press(viewer, Qt.Key.Key_Right)
    assert item.pos() == QPointF(101.0, 100.0)

    # Arrow Down (1px)
    _key_press(viewer, Qt.Key.Key_Down)
    assert item.pos() == QPointF(101.0, 101.0)

    # Arrow Left (1px)
    _key_press(viewer, Qt.Key.Key_Left)
    assert item.pos() == QPointF(100.0, 101.0)

    # Arrow Up (1px)
    _key_press(viewer, Qt.Key.Key_Up)
    assert item.pos() == QPointF(100.0, 100.0)


def test_arrow_nudge_shift_10px(app):
    viewer = _make_viewer(app)
    props = TextItemProperties(
        text="Shift Test",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(100.0, 100.0),
    )
    item = viewer.add_text_item(props)
    item.selected = True

    # Shift + Arrow Right (10px)
    _key_press(viewer, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
    assert item.pos() == QPointF(110.0, 100.0)

    # Shift + Arrow Down (10px)
    _key_press(viewer, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert item.pos() == QPointF(110.0, 110.0)


def test_arrow_nudge_undo_emission(app):
    viewer = _make_viewer(app)
    props = TextItemProperties(
        text="Undo Test",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(100.0, 100.0),
    )
    item = viewer.add_text_item(props)
    item.selected = True

    emitted_states = []
    item.change_undo.connect(lambda old_st, new_st: emitted_states.append((old_st, new_st)))

    # Nudge twice
    _key_press(viewer, Qt.Key.Key_Right)
    _key_press(viewer, Qt.Key.Key_Right)
    assert item.pos() == QPointF(102.0, 100.0)

    # Before commit, no signal emitted yet
    assert len(emitted_states) == 0

    # Commit the nudge
    viewer.commit_nudge()
    assert len(emitted_states) == 1
    old_st, new_st = emitted_states[0]
    assert int(old_st.rect[0]) == 100
    assert int(new_st.rect[0]) == 102

    # Now verify TextItemMoveCommand undo and redo
    cmd = TextItemMoveCommand(viewer, old_st, new_st)
    cmd.undo()
    assert item.pos().x() == 100.0
    cmd.redo()
    assert item.pos().x() == 102.0


def test_arrow_nudge_editing_mode_ignored(app):
    viewer = _make_viewer(app)
    props = TextItemProperties(
        text="Editing Mode Test",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(100.0, 100.0),
    )
    item = viewer.add_text_item(props)
    item.selected = True
    item.enter_editing_mode()
    assert item.editing_mode is True

    # Arrow keys should not nudge when editing text
    ev = _key_press(viewer, Qt.Key.Key_Right)
    assert item.pos() == QPointF(100.0, 100.0)


def test_arrow_nudge_rectangle_item(app):
    viewer = _make_viewer(app)
    rect = viewer.create_rect_item(QRectF(0, 0, 50, 50))
    rect.setPos(50.0, 50.0)
    viewer.rectangles.append(rect)
    rect.selected = True

    # Arrow Right (1px)
    _key_press(viewer, Qt.Key.Key_Right)
    assert rect.pos() == QPointF(51.0, 50.0)

    # Shift + Arrow Down (10px)
    _key_press(viewer, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    assert rect.pos() == QPointF(51.0, 60.0)


def test_arrow_nudge_ctrl_modifier_ignored(app):
    viewer = _make_viewer(app)
    props = TextItemProperties(
        text="Modifier Test",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(100.0, 100.0),
    )
    item = viewer.add_text_item(props)
    item.selected = True

    # Ctrl + Right should not nudge
    _key_press(viewer, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
    assert item.pos() == QPointF(100.0, 100.0)


def test_sequential_boxes_move_independently(app):
    viewer = _make_viewer(app)
    props1 = TextItemProperties(
        text="Box 1",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(50.0, 50.0),
    )
    item1 = viewer.add_text_item(props1)

    props2 = TextItemProperties(
        text="Box 2",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(300.0, 300.0),
    )
    item2 = viewer.add_text_item(props2)

    # 1. Select box 1 and move it by 5px right
    item1.selected = True
    item2.selected = False
    for _ in range(5):
        _key_press(viewer, Qt.Key.Key_Right)
    assert item1.pos() == QPointF(55.0, 50.0)
    assert item2.pos() == QPointF(300.0, 300.0)

    # 2. Select box 2 and move it by 3px down - must NOT jump to box 1!
    item1.selected = False
    item2.selected = True
    for _ in range(3):
        _key_press(viewer, Qt.Key.Key_Down)
    assert item1.pos() == QPointF(55.0, 50.0)
    assert item2.pos() == QPointF(300.0, 303.0)


def test_mouse_then_arrow_boxes_move_independently(app):
    from PySide6.QtGui import QMouseEvent

    viewer = _make_viewer(app)
    viewer.resize(500, 500)
    viewer.show()

    props1 = TextItemProperties(
        text="First",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(50.0, 50.0),
    )
    item1 = viewer.add_text_item(props1)

    props2 = TextItemProperties(
        text="Second",
        font_family="Arial",
        font_size=16,
        text_color=QColor(0, 0, 0),
        alignment=Qt.AlignmentFlag.AlignCenter,
        position=(350.0, 350.0),
    )
    item2 = viewer.add_text_item(props2)

    # Mouse drag item1
    p1 = viewer.mapFromScene(QPointF(60, 60))
    p1_end = viewer.mapFromScene(QPointF(80, 80))
    e_press = QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(p1), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    viewer.event_handler.handle_mouse_press(e_press)
    e_move = QMouseEvent(QMouseEvent.Type.MouseMove, QPointF(p1_end), Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    viewer.event_handler.handle_mouse_move(e_move)
    e_release = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, QPointF(p1_end), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    viewer.event_handler.handle_mouse_release(e_release)

    # Box 2 must remain at its own position
    assert item2.pos() == QPointF(350.0, 350.0)

    # Click item2 to select
    p2 = viewer.mapFromScene(QPointF(360, 360))
    e_press2 = QMouseEvent(QMouseEvent.Type.MouseButtonPress, QPointF(p2), Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    viewer.event_handler.handle_mouse_press(e_press2)
    e_release2 = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, QPointF(p2), Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    viewer.event_handler.handle_mouse_release(e_release2)

    assert item2.selected is True
    assert item1.selected is False
    assert item2.pos() == QPointF(350.0, 350.0)

    # Nudge item2 with arrow keys
    _key_press(viewer, Qt.Key.Key_Right)
    assert item2.pos() == QPointF(351.0, 350.0)
    assert item1.pos() != item2.pos()

