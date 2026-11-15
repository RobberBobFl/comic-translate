import logging
import numpy as np
from typing import List, Dict, Tuple

from PySide6 import QtWidgets, QtCore, QtGui
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QGraphicsView, QGraphicsPixmapItem, QGraphicsScene
from PySide6.QtCore import Signal, Qt, QRectF, QPointF

from .text_item import TextBlockItem, TextBlockState
from .text.text_item_properties import TextItemProperties, set_center_v_margin
from .rectangle import MoveableRectItem, RectState
from .rotate_cursor import RotateHandleCursors
from .drawing_manager import DrawingManager
from .webtoons.webtoon_manager import LazyWebtoonManager
from .interaction_manager import InteractionManager
from .event_handler import EventHandler

logger = logging.getLogger(__name__)


class ImageViewer(QGraphicsView):
    # Signals
    rectangle_created = Signal(MoveableRectItem)
    rectangle_selected = Signal(QRectF)
    rectangle_deleted = Signal(QRectF)
    command_emitted = Signal(QtGui.QUndoCommand)
    connect_rect_item = Signal(MoveableRectItem)
    connect_text_item =  Signal(TextBlockItem)
    page_changed = Signal(int)
    clear_text_edits = Signal()
    paint_color_changed = Signal(QtGui.QColor)

    def __init__(self, parent):
        super().__init__(parent)
        
        # Core Setup
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.photo = QGraphicsPixmapItem()
        self.photo.setShapeMode(QGraphicsPixmapItem.BoundingRectShape)
        self._scene.addItem(self.photo)

        # Managers using Composition
        self.drawing_manager = DrawingManager(self)
        self.webtoon_manager = LazyWebtoonManager(self)
        self.interaction_manager = InteractionManager(self)
        self.event_handler = EventHandler(self)

        # Retouch paint layer (manual color painting over imperfect cleaning)
        from .paint_manager import PaintManager
        self.paint_manager = PaintManager(self)
        self.paint_layer = QtWidgets.QGraphicsPixmapItem()
        self.paint_layer.setShapeMode(QtWidgets.QGraphicsPixmapItem.BoundingRectShape)
        self.paint_layer.setZValue(0.6)  # above inpaint patches (0.5), below text (1)
        self._scene.addItem(self.paint_layer)
        self.paint_overlay = None
        self.paint_qimage = None
        self._eyedropper_cursor = self._make_eyedropper_cursor()

        # Viewer Properties
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor(30, 30, 30)))
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_AcceptTouchEvents, True)
        self.viewport().grabGesture(Qt.GestureType.PanGesture)
        # Default to NoDrag; only enable ScrollHandDrag when explicit 'pan' tool is active
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        
        # State
        self.empty = True
        self.zoom = 0
        self.current_tool = None
        self.panning = False
        self.pan_start_pos = None
        self.last_pan_pos = QtCore.QPoint()
        self.total_scale_factor = 0.2 
        self.rotate_cursors = RotateHandleCursors()
        self.webtoon_view_state = {}
        self.main_page = None  # Set by controller for blk_list access

        # Hold-Space panning (temporary ScrollHandDrag layered over the
        # active tool; restored on key release).
        self._space_pan_active = False
        self._space_pan_prev_drag_mode = None

        # Page detection state (used by webtoon and event handlers)
        self._programmatic_scroll = False
        
        # Item lists
        self.rectangles: list[MoveableRectItem] = []
        self.text_items: list[TextBlockItem] = []
        self.selected_rect: MoveableRectItem = None
        
        # Box drawing state
        self.start_point: QPointF = None
        self.current_rect: MoveableRectItem = None

        # Reading order mode
        self.reading_order_mode = False
        self.reading_order_overlay = None
        self.reading_order_selected_rect: MoveableRectItem = None

        # Arrow key nudging state
        self._nudge_old_states: dict = {}
        self._nudge_timer = QtCore.QTimer(self)
        self._nudge_timer.setSingleShot(True)
        self._nudge_timer.timeout.connect(self.commit_nudge)

    # Properties to maintain public API
    @property
    def webtoon_mode(self):
        """Read-only proxy to check if webtoon mode is active."""
        return self.webtoon_manager.is_active()

    # Public API
    def hasPhoto(self) -> bool:
        if self.webtoon_mode:
            return not self.empty and len(self.webtoon_manager.loaded_pages) > 0
        return not self.empty
    
    def load_images_webtoon(self, file_paths: List[str], current_page: int = 0) -> bool:
        """Load images using lazy loading strategy."""
        return self.webtoon_manager.load_images_lazy(file_paths, current_page)

    def scroll_to_page(self, page_index: int, position='top'):
        if self.webtoon_mode:
            self.webtoon_manager.scroll_to_page(page_index, position)

    def fitInView(self):
        # Handle lazy webtoon manager
        if self.webtoon_mode:
            if not self.empty and self.webtoon_manager.image_items:
                # Use first loaded image or fallback to first position
                first_item = None
                for i in range(len(self.webtoon_manager.image_file_paths)):
                    if i in self.webtoon_manager.image_items:
                        first_item = self.webtoon_manager.image_items[i]
                        break
                
                if first_item:
                    image_rect = QRectF(first_item.pos(), first_item.boundingRect().size())
                else:
                    # Fallback to estimated first page bounds
                    y_pos = self.webtoon_manager.image_positions[0] if self.webtoon_manager.image_positions else 100
                    height = self.webtoon_manager.image_heights[0] if self.webtoon_manager.image_heights else 1000
                    width = self.webtoon_manager.webtoon_width
                    image_rect = QRectF(0, y_pos, width, height)
                
                if not image_rect.isNull():
                    padding = 20
                    padded_rect = image_rect.adjusted(-padding, -padding, padding, padding)
                    
                    self.setSceneRect(padded_rect)
                    unity = self.transform().mapRect(QRectF(0, 0, 1, 1))
                    self.scale(1 / unity.width(), 1 / unity.height())
                    viewrect = self.viewport().rect()
                    scenerect = self.transform().mapRect(padded_rect)
                    factor = min(viewrect.width() / scenerect.width(),
                                 viewrect.height() / scenerect.height())
                    self.scale(factor, factor)
                    self.centerOn(image_rect.center())
                    
                    # Set the full scene rect for scrolling
                    self.setSceneRect(0, 0, self.webtoon_manager.webtoon_width, self.webtoon_manager.total_height)

        elif self.hasPhoto():
            rect = self.photo.boundingRect()
            if not rect.isNull():
                self.setSceneRect(rect)
                unity = self.transform().mapRect(QRectF(0, 0, 1, 1))
                self.scale(1 / unity.width(), 1 / unity.height())
                viewrect = self.viewport().rect()
                scenerect = self.transform().mapRect(rect)
                factor = min(viewrect.width() / scenerect.width(),
                             viewrect.height() / scenerect.height())
                self.scale(factor, factor)
                self.centerOn(rect.center())

    def set_tool(self, tool: str):
        self.current_tool = tool
        if tool == 'pan':
            self.setDragMode(QGraphicsView.ScrollHandDrag)
        else:
            self.setDragMode(QGraphicsView.NoDrag)
        self.apply_tool_cursor()

    # ------------------------------------------------------------------ cursor
    def _resolve_tool_cursor(self) -> QtGui.QCursor:
        tool = self.current_tool
        if tool == 'pan':
            return QtGui.QCursor(Qt.CursorShape.OpenHandCursor)
        if tool == 'brush':
            return self.drawing_manager.brush_cursor
        if tool == 'eraser':
            return self.drawing_manager.eraser_cursor
        if tool in ('paint', 'paint_eraser'):
            return self.paint_manager.paint_cursor
        if tool == 'eyedropper':
            return self._eyedropper_cursor
        if tool in ('manual_text', 'paint_fill_rect'):
            return QtGui.QCursor(Qt.CursorShape.CrossCursor)
        return QtGui.QCursor(Qt.CursorShape.ArrowCursor)

    def apply_tool_cursor(self, override: QtGui.QCursor = None):
        """Single source of truth for the viewport cursor.

        The cursor is set on the viewport explicitly: event_handler hover
        states also write to the viewport, and a viewport-level cursor would
        otherwise shadow a view-level one set via setCursor().
        """
        if override is not None:
            cursor = override
        elif self._space_pan_active:
            cursor = QtGui.QCursor(Qt.CursorShape.OpenHandCursor)
        else:
            cursor = self._resolve_tool_cursor()
        self.setCursor(cursor)
        self.viewport().setCursor(cursor)
        return cursor

    def _refresh_cursors_after_zoom(self):
        """Keep the size rings in sync with the stroke footprint on screen."""
        self.drawing_manager.refresh_cursors()
        self.paint_manager.refresh_cursor()
        self.apply_tool_cursor()

    # Zoom hooks: the wheel/pinch/fit paths below all end up calling these
    # Python-level methods, so cursors can be rebuilt exactly when zoom changes.
    def scale(self, xfactor, yfactor):
        super().scale(xfactor, yfactor)
        self._refresh_cursors_after_zoom()

    def setTransform(self, matrix, combine: bool = False):
        super().setTransform(matrix, combine)
        self._refresh_cursors_after_zoom()

    def resetTransform(self):
        super().resetTransform()
        self._refresh_cursors_after_zoom()

    # ------------------------------------------------------- hold-Space pan
    @property
    def space_pan_active(self) -> bool:
        return self._space_pan_active

    def _text_editing_active(self) -> bool:
        item = self._scene.focusItem()
        if isinstance(item, TextBlockItem) and item.editing_mode:
            return True
        return any(getattr(t, 'editing_mode', False) for t in self.text_items)

    def _flush_stale_interaction(self):
        """Clear interaction flags left behind by a swallowed mouse release.

        A live brush/paint stroke or item drag always holds the left mouse
        button, so when it is not pressed any lingering state is stale and
        would otherwise block hold-Space panning forever.
        """
        if QGuiApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            return  # a real interaction is in progress; leave it alone.

        flushed = []
        if self.paint_manager.painting:
            try:
                self.paint_manager.end_stroke()
            except Exception:
                self.paint_manager.painting = False
            flushed.append('painting')
        if self.drawing_manager.current_path is not None:
            try:
                self.drawing_manager.end_stroke()
            except Exception:
                self.drawing_manager.current_path = None
                self.drawing_manager.current_path_item = None
            flushed.append('brush_path')
        if self.start_point is not None:
            try:
                if self.current_rect is not None:
                    self._scene.removeItem(self.current_rect)
            except Exception:
                pass
            self.start_point = None
            self.current_rect = None
            flushed.append('box_start')
        if self.event_handler.dragged_item is not None:
            self.event_handler.dragged_item = None
            flushed.append('dragged_item')

        blk_item, rect_item = self.sel_rot_item()
        sel_item = blk_item or rect_item
        if sel_item is not None and (getattr(sel_item, 'resizing', False)
                                     or getattr(sel_item, 'rotating', False)):
            sel_item.resizing = False
            sel_item.resize_handle = None
            sel_item.resize_start = None
            sel_item.rotating = False
            sel_item.center_scene_pos = None
            sel_item.rot_handle = None
            flushed.append('item_interaction')
            self.apply_tool_cursor()

        if flushed:
            logger.warning("Flushed stale interaction state before pan: %s",
                           ", ".join(flushed))

    def _space_pan_block_reason(self) -> str | None:
        # Text entry wins: no panning while a text block is being edited.
        if self._text_editing_active():
            return "text_editing"
        focus = QtWidgets.QApplication.focusWidget()
        if isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
                              QtWidgets.QPlainTextEdit, QtWidgets.QAbstractSpinBox,
                              QtWidgets.QKeySequenceEdit)):
            return f"focus_on_{type(focus).__name__}"
        # A live stroke/drag keeps the left button held; anything else here is
        # stale state that _flush_stale_interaction will have already cleared.
        if QGuiApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            return "mouse_drag_in_progress"
        return None

    def _space_pan_allowed(self) -> bool:
        return self._space_pan_block_reason() is None

    def _start_space_pan(self):
        if self._space_pan_active or not self._space_pan_allowed():
            return
        self._space_pan_active = True
        self._space_pan_prev_drag_mode = self.dragMode()
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.apply_tool_cursor()

    def _stop_space_pan(self):
        if not self._space_pan_active:
            return
        self._space_pan_active = False
        if self._space_pan_prev_drag_mode is not None:
            self.setDragMode(self._space_pan_prev_drag_mode)
        self._space_pan_prev_drag_mode = None
        self.apply_tool_cursor()

    def commit_nudge(self):
        if hasattr(self, "_nudge_timer") and self._nudge_timer.isActive():
            self._nudge_timer.stop()
        if not getattr(self, "_nudge_old_states", None):
            return
        old_states = self._nudge_old_states
        self._nudge_old_states = {}

        for item, old_state in old_states.items():
            if isinstance(item, TextBlockItem):
                new_state = TextBlockState.from_item(item)
                if new_state != old_state:
                    item.change_undo.emit(old_state, new_state)
            elif isinstance(item, MoveableRectItem):
                new_state = RectState.from_item(item)
                if new_state != old_state:
                    item.signals.change_undo.emit(old_state, new_state)

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        if (event.key() == Qt.Key.Key_Z and
                (event.modifiers() & Qt.KeyboardModifier.ControlModifier)):
            self.commit_nudge()

        if (event.key() == Qt.Key.Key_Space and not event.isAutoRepeat()
                and event.modifiers() in (Qt.KeyboardModifier.NoModifier,
                                          Qt.KeyboardModifier.KeypadModifier)):
            if self._space_pan_active:
                event.accept()
                return
            # Heal any interaction state abandoned by a swallowed mouse
            # release before deciding (only when the left button is up).
            self._flush_stale_interaction()
            self._start_space_pan()
            if self._space_pan_active:
                event.accept()
                return
            reason = self._space_pan_block_reason()
            if reason:
                logger.info("Space ignored (pan blocked): %s", reason)

        arrow_keys = {
            Qt.Key.Key_Left: (-1.0, 0.0),
            Qt.Key.Key_Right: (1.0, 0.0),
            Qt.Key.Key_Up: (0.0, -1.0),
            Qt.Key.Key_Down: (0.0, 1.0),
        }
        key = event.key()
        modifiers = event.modifiers()
        has_forbidden_modifier = bool(
            modifiers & (
                Qt.KeyboardModifier.ControlModifier
                | Qt.KeyboardModifier.AltModifier
                | Qt.KeyboardModifier.MetaModifier
            )
        )
        if key in arrow_keys and not has_forbidden_modifier:
            selected_text_items = self.get_selected_text_items()
            selected_rects = self.get_selected_rectangles()

            if not any(item.editing_mode for item in selected_text_items):
                if selected_text_items or selected_rects:
                    event.accept()

                    current_selected = set(selected_text_items) | set(selected_rects)
                    if self._nudge_old_states and set(self._nudge_old_states.keys()) != current_selected:
                        self.commit_nudge()

                    step = 10.0 if (modifiers & Qt.KeyboardModifier.ShiftModifier) else 1.0
                    base_dx, base_dy = arrow_keys[key]
                    dx = base_dx * step
                    dy = base_dy * step

                    if not self._nudge_old_states:
                        self._nudge_old_states = {}
                    for item in selected_text_items:
                        if item not in self._nudge_old_states:
                            self._nudge_old_states[item] = TextBlockState.from_item(item)
                    for item in selected_rects:
                        if item not in self._nudge_old_states:
                            self._nudge_old_states[item] = RectState.from_item(item)

                    for item in selected_text_items:
                        item.move_by(dx, dy)
                    for item in selected_rects:
                        item.move_by(dx, dy)

                    self._nudge_timer.start(400)
                    return

        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QtGui.QKeyEvent):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat() \
                and self._space_pan_active:
            self._stop_space_pan()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self.commit_nudge()
        super().focusOutEvent(event)
        self._stop_space_pan()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.Type.ActivationChange, QtCore.QEvent.Type.Show):
            self._stop_space_pan()

    # Reading order mode

    def set_reading_order_mode(self, enabled: bool):
        self.reading_order_mode = enabled
        if enabled:
            from .reading_order_overlay import ReadingOrderOverlay
            self.reading_order_overlay = ReadingOrderOverlay(self._scene)
            blk_list = self.main_page.blk_list if self.main_page else []
            self.reading_order_overlay.update(blk_list)
        else:
            if self.reading_order_overlay:
                self.reading_order_overlay.clear()
                self.reading_order_overlay = None
            self.reading_order_selected_rect = None

    def update_reading_order_numbers(self):
        if self.reading_order_overlay:
            blk_list = self.main_page.blk_list if self.main_page else []
            self.reading_order_overlay.update(blk_list)
        elif self.reading_order_mode:
            self.set_reading_order_mode(True)

    @property
    def brush_size(self):
        return self.drawing_manager.brush_size

    @brush_size.setter
    def brush_size(self, size: int):
        try:
            self.drawing_manager.set_brush_size(size, size)
        except Exception:
            self.drawing_manager.brush_size = size
        self.apply_tool_cursor()

    @property
    def eraser_size(self):
        return self.drawing_manager.eraser_size

    @eraser_size.setter
    def eraser_size(self, size: int):
        try:
            self.drawing_manager.set_eraser_size(size, size)
        except Exception:
            self.drawing_manager.eraser_size = size
        self.apply_tool_cursor()

    @property
    def paint_size(self):
        return self.paint_manager.paint_size

    @paint_size.setter
    def paint_size(self, size: int):
        try:
            self.paint_manager.set_paint_size(size, size)
        except Exception:
            self.paint_manager.paint_size = size
        self.apply_tool_cursor()

    def set_paint_size(self, size: int, scaled_size: int):
        self.paint_manager.set_paint_size(size, scaled_size)
        self.apply_tool_cursor()

    # Event Handler Methods (Delegated to EventHandler)
    def mousePressEvent(self, event):
        self.event_handler.handle_mouse_press(event)

    def mouseMoveEvent(self, event):
        self.event_handler.handle_mouse_move(event)

    def mouseReleaseEvent(self, event):
        self.event_handler.handle_mouse_release(event)

    def wheelEvent(self, event):
        self.event_handler.handle_wheel(event)

    def viewportEvent(self, event):
        return self.event_handler.handle_viewport_event(event)

    def set_br_er_size(self, size, scaled_size):
        if self.current_tool == 'brush':
            self.drawing_manager.set_brush_size(size, scaled_size)
        elif self.current_tool == 'eraser':
            self.drawing_manager.set_eraser_size(size, scaled_size)
        self.apply_tool_cursor()

    def constrain_point(self, point: QPointF) -> QPointF:
        if self.webtoon_mode:
            return QPointF(
                max(0, min(point.x(), self.webtoon_manager.webtoon_width)),
                max(0, min(point.y(), self.webtoon_manager.total_height))
            )

        elif self.hasPhoto():
            return QPointF(
                max(0, min(point.x(), self.photo.pixmap().width())),
                max(0, min(point.y(), self.photo.pixmap().height()))
            )
        return point

    def get_image_array(self, paint_all=False, include_patches=True):
        """
        Get image array data. In webtoon mode, returns the visible area image.
        In regular mode, returns the single photo image with optional patches/scene items.
        """
        if not self.hasPhoto():
            return None

        # Handle webtoon mode using the webtoon manager's specialized logic
        if self.webtoon_mode:
            result, _ = self.webtoon_manager.get_visible_area_image(paint_all, include_patches)
            return result

        # Handle regular single image mode
        if self.photo.pixmap() is None:
            return None

        qimage = None
        if paint_all:
            # Create a high-resolution QImage
            scale_factor = 2 # Increase this for higher resolution
            pixmap = self.photo.pixmap()
            original_size = pixmap.size()
            scaled_size = original_size * scale_factor

            qimage = QtGui.QImage(scaled_size, QtGui.QImage.Format_ARGB32)
            qimage.fill(Qt.transparent)

            # Create a QPainter with antialiasing
            painter = QtGui.QPainter(qimage)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing, True)
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            

            original_transform = self.transform()
            self._scene.views()[0].resetTransform()
            self._scene.setSceneRect(0, 0, original_size.width(), original_size.height())
            self._scene.render(painter)
            painter.end()


            # Scale down the image to the original size
            qimage = qimage.scaled(
                original_size, 
                QtCore.Qt.AspectRatioMode.KeepAspectRatio, 
                QtCore.Qt.TransformationMode.SmoothTransformation
            )

            # Restore the original transformation
            self._scene.views()[0].setTransform(original_transform)
        
        elif include_patches:
            pixmap = self.photo.pixmap()
            qimage = QtGui.QImage(pixmap.size(), QtGui.QImage.Format_ARGB32)
            qimage.fill(Qt.transparent)
            painter = QtGui.QPainter(qimage)
            painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawPixmap(0, 0, pixmap)
            
            # Updated patch detection logic - patches are now added directly to scene
            for item in self._scene.items():
                if isinstance(item, QGraphicsPixmapItem) and item != self.photo:
                    # Check if this is a patch item (has the hash key data)
                    if item.data(0) is not None:  # HASH_KEY = 0 from PatchCommandBase
                        pos = item.pos()
                        painter.drawPixmap(int(pos.x()), int(pos.y()), item.pixmap())
            painter.end()
        else:
            qimage = self.photo.pixmap().toImage()

        # Convert QImage to image
        qimage = qimage.convertToFormat(QtGui.QImage.Format.Format_RGB888)
        width = qimage.width()
        height = qimage.height()
        bytes_per_line = qimage.bytesPerLine()

        byte_count = qimage.sizeInBytes()
        expected_size = height * bytes_per_line  # bytes per line can include padding

        if byte_count != expected_size:
            print(f"QImage sizeInBytes: {byte_count}, Expected size: {expected_size}")
            print(f"Image dimensions: ({width}, {height}), Format: {qimage.format()}")
            raise ValueError(f"Byte count mismatch: got {byte_count} but expected {expected_size}")

        ptr = qimage.bits()

        # Convert memoryview to a numpy array considering the complete data with padding
        arr = np.array(ptr).reshape((height, bytes_per_line))
        # Exclude the padding bytes, keeping only the relevant image data
        arr = arr[:, :width * 3]
        # Reshape to the correct dimensions without the padding bytes
        arr = arr.reshape((height, width, 3))

        return arr
    
    def qimage_from_array(self, img_array: np.ndarray):
        height, width, channel = img_array.shape
        bytes_per_line = 3 * width
        qimage = QtGui.QImage(img_array.data, width, height, bytes_per_line, QtGui.QImage.Format.Format_RGB888)
        return qimage

    def display_image_array(self, img_array: np.ndarray, fit: bool = True):
        qimage = self.qimage_from_array(img_array)
        pixmap = QtGui.QPixmap.fromImage(qimage)
        self.clear_scene()
        self.setPhoto(pixmap, fit=fit)

    def clear_scene(self):
        self.webtoon_manager.clear() 
        self._scene.clear()
        self.rectangles.clear()
        self.text_items.clear()
        self.selected_rect = None
        # Drop stale overlay refs — scene.clear() deleted the C++ items.
        # reading_order_mode flag is preserved so load_image_state recreates it.
        self.reading_order_overlay = None
        self.reading_order_selected_rect = None
        self.photo = QGraphicsPixmapItem()
        self.photo.setShapeMode(QGraphicsPixmapItem.BoundingRectShape)
        self._scene.addItem(self.photo)
        # Re-create the retouch paint layer (scene.clear() removes it).
        self.paint_layer = QtWidgets.QGraphicsPixmapItem()
        self.paint_layer.setShapeMode(QtWidgets.QGraphicsPixmapItem.BoundingRectShape)
        self.paint_layer.setZValue(0.6)  # above inpaint patches (0.5), below text (1)
        self._scene.addItem(self.paint_layer)
        self.paint_overlay = None
        self.paint_qimage = None

    def setPhoto(self, pixmap: QtGui.QPixmap = None, fit: bool = True):
        if pixmap and not pixmap.isNull():
            self.empty = False
            self.photo.setPixmap(pixmap)
            self._init_paint_overlay()
            if fit:
                self.fitInView()
        else:
            self.empty = True
            self.photo.setPixmap(QtGui.QPixmap())
        self.zoom = 0

    def _make_eyedropper_cursor(self):
        size = 24
        pix = QtGui.QPixmap(size, size)
        pix.fill(Qt.transparent)
        p = QtGui.QPainter(pix)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2))
        p.drawLine(size // 2, 0, size // 2, size)
        p.drawLine(0, size // 2, size, size // 2)
        p.drawEllipse(size // 2 - 4, size // 2 - 4, 8, 8)
        p.end()
        return QtGui.QCursor(pix, size // 2, size // 2)

    def _init_paint_overlay(self):
        """Create a transparent RGBA overlay matching the current photo size."""
        pix = self.photo.pixmap()
        if pix is None or pix.isNull():
            return
        w, h = pix.width(), pix.height()
        self.paint_overlay = np.zeros((h, w, 4), dtype=np.uint8)
        self.paint_qimage = QtGui.QImage(
            self.paint_overlay.data, w, h, 4 * w, QtGui.QImage.Format.Format_RGBA8888
        )
        self.paint_layer.setPixmap(QtGui.QPixmap.fromImage(self.paint_qimage))

    def get_paint_overlay(self):
        """Return a copy of the paint overlay, or None if empty/uninitialised."""
        if self.paint_overlay is None or not np.any(self.paint_overlay[:, :, 3] > 0):
            return None
        return self.paint_overlay.copy()

    def set_paint_overlay(self, arr):
        if arr is None:
            self.clear_paint_overlay()
            return
        # Store an independent copy so undo/redo snapshots are never aliased
        # to (and mutated by) the live overlay.
        arr = np.ascontiguousarray(arr, dtype=np.uint8).copy()
        if arr.ndim != 3 or arr.shape[2] != 4:
            return
        h, w = arr.shape[:2]
        self.paint_overlay = arr
        self.paint_qimage = QtGui.QImage(
            self.paint_overlay.data, w, h, 4 * w, QtGui.QImage.Format.Format_RGBA8888
        )
        if self.paint_layer is not None:
            self.paint_layer.setPixmap(QtGui.QPixmap.fromImage(self.paint_qimage))

    def clear_paint_overlay(self):
        if self.paint_overlay is not None:
            self.paint_overlay[:] = 0
            if self.paint_layer is not None:
                self.paint_layer.setPixmap(QtGui.QPixmap.fromImage(self.paint_qimage))

    def is_paint_empty(self):
        return self.paint_overlay is None or not np.any(self.paint_overlay[:, :, 3] > 0)

    def paint_onto_overlay(self, p0: QPointF, p1: QPointF, color, size: int, erase: bool = False):
        if self.paint_overlay is None or self.paint_qimage is None:
            return
        h, w = self.paint_overlay.shape[:2]
        x0 = max(0, min(int(round(p0.x())), w - 1))
        y0 = max(0, min(int(round(p0.y())), h - 1))
        x1 = max(0, min(int(round(p1.x())), w - 1))
        y1 = max(0, min(int(round(p1.y())), h - 1))
        painter = QtGui.QPainter(self.paint_qimage)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        if erase:
            painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_Clear)
            pen = QtGui.QPen(QtGui.QColor(0, 0, 0, 0), size, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        else:
            painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_Source)
            c = QtGui.QColor(color)
            c.setAlpha(255)
            pen = QtGui.QPen(c, size, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(pen)
        painter.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x1, y1))
        painter.end()
        if self.paint_layer is not None:
            self.paint_layer.setPixmap(QtGui.QPixmap.fromImage(self.paint_qimage))

    def fill_rect_on_overlay(self, bbox, color, erase: bool = False):
        if self.paint_overlay is None or self.paint_qimage is None:
            return
        h, w = self.paint_overlay.shape[:2]
        x = max(0, int(round(bbox.x())))
        y = max(0, int(round(bbox.y())))
        x2 = min(w, int(round(bbox.x() + bbox.width())))
        y2 = min(h, int(round(bbox.y() + bbox.height())))
        if x2 <= x or y2 <= y:
            return
        painter = QtGui.QPainter(self.paint_qimage)
        if erase:
            painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(x, y, x2 - x, y2 - y, QtGui.QColor(0, 0, 0, 0))
        else:
            painter.setCompositionMode(QtGui.QPainter.CompositionMode.CompositionMode_Source)
            c = QtGui.QColor(color)
            c.setAlpha(255)
            painter.fillRect(x, y, x2 - x, y2 - y, c)
        painter.end()
        if self.paint_layer is not None:
            self.paint_layer.setPixmap(QtGui.QPixmap.fromImage(self.paint_qimage))

    def sample_color_at(self, scene_pos: QPointF):
        """Sample the displayed color under scene_pos: the retouch paint overlay
        on top of inpaint patches on top of the base image — i.e. what the user
        sees, minus text items."""
        if self.paint_overlay is not None:
            color = self._overlay_color_at(scene_pos)
            if color is not None:
                self.paint_manager.set_paint_color(color)
                self.paint_color_changed.emit(color)
                return
        arr = self.get_image_array(include_patches=True)
        if arr is None:
            return
        h, w = arr.shape[:2]
        x = max(0, min(int(round(scene_pos.x())), w - 1))
        y = max(0, min(int(round(scene_pos.y())), h - 1))
        r, g, b = arr[y, x]
        color = QtGui.QColor(int(r), int(g), int(b), 255)
        self.paint_manager.set_paint_color(color)
        self.paint_color_changed.emit(color)

    def _overlay_color_at(self, scene_pos: QPointF):
        """Paint-overlay color under scene_pos, or None where it is transparent."""
        oh, ow = self.paint_overlay.shape[:2]
        x = max(0, min(int(round(scene_pos.x())), ow - 1))
        y = max(0, min(int(round(scene_pos.y())), oh - 1))
        r, g, b, a = (int(v) for v in self.paint_overlay[y, x])
        if a == 0:
            return None
        if a == 255:
            return QtGui.QColor(r, g, b, 255)
        # Strokes always paint at full opacity; blend with the composed pixel
        # (base + patches) so a partial-alpha overlay would still match what
        # is displayed.
        arr = self.get_image_array(include_patches=True)
        if arr is None:
            return QtGui.QColor(r, g, b, 255)
        br, bg, bb = (int(v) for v in arr[y, x])
        return QtGui.QColor(
            (r * a + br * (255 - a)) // 255,
            (g * a + bg * (255 - a)) // 255,
            (b * a + bb * (255 - a)) // 255,
            255,
        )

    def get_mask_for_inpainting(self, return_human_mask: bool = False):
        mask = self.drawing_manager.generate_mask_from_strokes(return_human_mask=return_human_mask)
        return mask
    
    def create_rect_item(self, rect: QRectF, scene_pos: QPointF = None) -> MoveableRectItem:
        rect_item = MoveableRectItem(rect, None)
        self._scene.addItem(rect_item)
        return rect_item

    def add_rectangle(self, rect: QRectF, position: QPointF, rotation: float = 0, origin: QPointF = None) -> MoveableRectItem:
        rect_item = self.create_rect_item(rect)
        rect_item.setPos(position)
        rect_item.setRotation(rotation)
        if origin:
            rect_item.setTransformOriginPoint(origin)
        self.connect_rect_item.emit(rect_item)
        self.rectangles.append(rect_item)
        return rect_item
    
    def add_text_item(self, properties) -> TextBlockItem:
        """
        Create and add a TextBlockItem to the scene using TextItemProperties.
        
        Args:
            properties: TextItemProperties dataclass containing all text item settings
            
        Returns:
            TextBlockItem: The created text item
        """
        
        # If properties is a dict, convert to TextItemProperties
        if isinstance(properties, dict):
            properties = TextItemProperties.from_dict(properties)
        
        # Create the TextBlockItem with the most up-to-date construction logic
        # Based on the load_state function which has the most complete setup
        item = TextBlockItem(
            text=properties.text, 
            font_family=properties.font_family,
            font_size=properties.font_size, 
            render_color=properties.text_color,
            alignment=properties.alignment, 
            line_spacing=properties.line_spacing,
            outline_color=properties.outline_color, 
            outline_width=properties.outline_width,
            bold=properties.bold, 
            italic=properties.italic, 
            underline=properties.underline,
            direction=properties.direction,
            block_id=properties.block_id,
        )
        
        # Smart Layout items are NoWrap with no document margin. Restore that
        # before the text is set so the reloaded item lays out exactly like the
        # live one; otherwise it re-wraps at the saved width and the text box
        # drifts on every page switch. Old files have no flag and load as
        # regular items, as before.
        if getattr(properties, "smart_layout", False):
            item._is_smart_layout = True
            opt = item.document().defaultTextOption()
            opt.setWrapMode(QtGui.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
            item.document().setDefaultTextOption(opt)
            item.document().setDocumentMargin(0.0)

        # Apply width if specified
        if properties.width is not None:
            item.set_text(properties.text, properties.width)
            # set_text() resets the width for plain text (apply_all_attributes ->
            # update_text_width), so force it again to honor the requested width.
            item.setTextWidth(properties.width)
        
        # Apply a top margin to vertically center the text within its block box
        # (used by the text-centering fix). Only for non-vertical documents.
        # The margin goes on the root frame: QTextBlockFormat top margins are
        # ignored by Qt for the first paragraph, so a block-level margin would
        # silently pin the text to the top.
        if getattr(properties, "v_margin", 0) and not getattr(properties, "vertical", False):
            set_center_v_margin(item.document(), properties.v_margin)

        # Letter/word spacing are applied to the document font by the item
        # itself (see TextBlockItem.apply_spacing); seed the values here so a
        # loaded project starts with the saved spacing.
        item.letter_spacing = float(getattr(properties, "letter_spacing", 0.0) or 0.0)
        item.word_spacing = float(getattr(properties, "word_spacing", 0.0) or 0.0)
        # Curvature goes through the setter so the bounding rect / transform
        # origin pick up the arc slack before the item joins the scene.
        item.set_curvature(float(getattr(properties, "curvature", 0.0) or 0.0))
        
        # Set direction if specified
        item.set_direction(properties.direction)
        
        # Set transform origin if specified
        if properties.transform_origin:
            item.setTransformOriginPoint(QPointF(*properties.transform_origin))
        
        # Set position, rotation, and scale
        item.setPos(QPointF(*properties.position))
        item.setRotation(properties.rotation)
        item.setScale(properties.scale)

        item.set_vertical(bool(properties.vertical))
        item.set_color(properties.text_color)
            
        # Set selection outlines
        item.selection_outlines = properties.selection_outlines.copy()

        # Spacing must be applied *after* everything above: set_text() (inside
        # the width block) calls apply_spacing() before letter_spacing/
        # word_spacing are seeded from the saved state, so without this call a
        # reloaded page renders at the default spacing while the item (and the
        # toolbar dropdown) still reports the saved value.
        item.apply_spacing()

        # Smart items reserve their first-line ink overhang (Ё dots / Й breve /
        # outline) in the drawing area, otherwise Qt clips it at document top.
        # Done last so the pad matches the final loaded layout.
        if getattr(properties, "smart_layout", False):
            item.refresh_smart_ink_pad()

        # Update the item
        item.update()

        # Add to scene and track
        self._scene.addItem(item)
        self.text_items.append(item)

        # Emit the connect signal for the text item
        self.connect_text_item.emit(item)

        return item

    def get_selected_text_items(self) -> list[TextBlockItem]:
        return [item for item in self.text_items if item.selected]

    def get_selected_rectangles(self) -> list[MoveableRectItem]:
        return [item for item in self.rectangles if item.selected]
    
    # InteractionManager proxy methods
    def sel_rot_item(self):
        return self.interaction_manager.sel_rot_item()
    
    def select_rectangle(self, rect: MoveableRectItem):
        return self.interaction_manager.select_rectangle(rect)
    
    def deselect_rect(self, rect: MoveableRectItem):
        return self.interaction_manager.deselect_rect(rect)
    
    def deselect_all(self):
        return self.interaction_manager.deselect_all()
    
    def clear_rectangles(self, page_switch=False):
        return self.interaction_manager.clear_rectangles(page_switch)
        
    def clear_rectangles_in_visible_area(self):
        """Clear rectangles that are within the currently visible viewport area."""
        return self.interaction_manager.clear_rectangles_in_visible_area()
    
    def clear_text_items(self, delete=True):
        return self.interaction_manager.clear_text_items(delete)
    
    # DrawingManager proxy methods
    def clear_brush_strokes(self, page_switch=False):
        self.drawing_manager.clear_brush_strokes(page_switch)

    def load_brush_strokes(self, strokes: List[Dict]):
        self.drawing_manager.load_brush_strokes(strokes)

    def save_brush_strokes(self) -> List[Dict]:
        return self.drawing_manager.save_brush_strokes()

    def draw_segmentation_lines(self, text_bbox, image=None, stroke=None):
        self.drawing_manager.draw_segmentation_lines(text_bbox, image, stroke)

    def has_drawn_elements(self) -> bool:
        return self.drawing_manager.has_drawn_elements()

    def scene_to_page_coordinates(self, scene_pos: QPointF) -> Tuple[int, QPointF]:
        if self.webtoon_mode:
            return self.webtoon_manager.layout_manager.scene_to_page_coordinates(scene_pos)

    def page_to_scene_coordinates(self, page_index: int, local_pos: QPointF) -> QPointF:
        if self.webtoon_mode:
            return self.webtoon_manager.layout_manager.page_to_scene_coordinates(page_index, local_pos)

    def get_visible_area_image(self, paint_all=False, include_patches=True) -> Tuple[np.ndarray, list]:
        if self.webtoon_mode:
            return self.webtoon_manager.get_visible_area_image(paint_all, include_patches)
        
    # State Management
    def save_state(self) -> Dict:
        transform = self.transform()
        center = self.mapToScene(self.viewport().rect().center())
        
        rectangles_state = []
        for item in self._scene.items():
            if isinstance(item, MoveableRectItem):
                rectangles_state.append({
                    'rect': (item.pos().x(), item.pos().y(), item.boundingRect().width(), item.boundingRect().height()),
                    'rotation': item.rotation(),
                    'transform_origin': (item.transformOriginPoint().x(), item.transformOriginPoint().y())
                })
            
        text_items_state = []
        for item in self._scene.items():
            if isinstance(item, TextBlockItem):
                # Use TextItemProperties for consistent serialization
                text_props = TextItemProperties.from_text_item(item)
                text_items_state.append(text_props.to_dict())

        return {
            'rectangles': rectangles_state,
            'transform': (transform.m11(), transform.m12(), transform.m13(),
                          transform.m21(), transform.m22(), transform.m23(),
                          transform.m31(), transform.m32(), transform.m33()),
            'center': (center.x(), center.y()),
            'scene_rect': (self.sceneRect().x(), self.sceneRect().y(), 
                           self.sceneRect().width(), self.sceneRect().height()),
            'text_items_state': text_items_state
        }

    def load_state(self, state: Dict):
        scene_rect = state.get('scene_rect')
        if scene_rect:
            self.setSceneRect(QRectF(*scene_rect))

        transform = state.get('transform')
        if transform:
            self.setTransform(QtGui.QTransform(*transform))

        center = state.get('center')
        if center:
            self.centerOn(QPointF(*center))

        for data in state['rectangles']:
            x, y, w, h = data['rect']
            origin = QPointF(*data.get('transform_origin', (0,0))) if 'transform_origin' in data else None
            self.add_rectangle(QRectF(0,0,w,h), QPointF(x,y), data.get('rotation', 0), origin)

        for data in state.get('text_items_state', []):
            # Use the new add_text_item function for consistency
            self.add_text_item(data)
