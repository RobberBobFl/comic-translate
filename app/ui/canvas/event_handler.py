from PySide6 import QtWidgets, QtCore, QtGui
from PySide6.QtCore import QEvent, QLineF, Qt, QPointF
from PySide6.QtGui import QTransform, QEventPoint
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsPathItem

from .text_item import TextBlockItem, TextBlockState
from .rectangle import MoveableRectItem, RectState


class EventHandler:
    """Handles all Qt events for the ImageViewer using composition."""
    
    def __init__(self, viewer):
        self.viewer = viewer
        self.dragged_item = None
        self.last_scene_pos = None
    
    # Main Event Handlers

    def handle_mouse_press(self, event: QtGui.QMouseEvent):
        self.viewer.commit_nudge()

        # Hold-Space pan: everything is delegated to QGraphicsView's
        # ScrollHandDrag so no tool (brush/box/eyedropper/...) fires.
        if self.viewer.space_pan_active:
            QtWidgets.QGraphicsView.mousePressEvent(self.viewer, event)
            return

        scene_pos = self.viewer.mapToScene(event.position().toPoint())
        clicked_item = self._resolve_top_level_item(self.viewer.itemAt(event.pos()))
        ctrl_pressed = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        
        # Delegate page change detection to the appropriate manager
        if self.viewer.webtoon_mode:
            self.viewer.webtoon_manager.update_page_on_click(scene_pos)

        # Reading Order mode: intercept clicks for block swapping
        if self.viewer.reading_order_mode and event.button() == Qt.LeftButton:
            if isinstance(clicked_item, MoveableRectItem):
                if self.viewer.reading_order_selected_rect is None:
                    # First click: highlight the selected block
                    self.viewer.reading_order_selected_rect = clicked_item
                    clicked_item._reading_order_highlight = clicked_item.brush()
                    clicked_item.setBrush(QtGui.QBrush(QtGui.QColor(0, 200, 0, 100)))
                else:
                    # Second click: swap blocks in blk_list
                    first = self.viewer.reading_order_selected_rect
                    second = clicked_item
                    # Restore first block's brush
                    if hasattr(first, '_reading_order_highlight'):
                        first.setBrush(first._reading_order_highlight)
                    if first is not second:
                        main = self.viewer.main_page
                        if main:
                            idx1 = self._find_blk_index_for_rect(first)
                            idx2 = self._find_blk_index_for_rect(second)
                            if idx1 is not None and idx2 is not None:
                                from ..commands.box import SwapBlocksCommand
                                cmd = SwapBlocksCommand(main, idx1, idx2)
                                main.undo_group.activeStack().push(cmd)
                    self.viewer.reading_order_selected_rect = None
            return

        # Retouch tools: intercept the left-click entirely (paint/erase) or sample color.
        if self.viewer.current_tool in ('eyedropper', 'paint', 'paint_eraser') and event.button() == Qt.LeftButton:
            if self.viewer.hasPhoto() and self._is_on_image(scene_pos):
                if self.viewer.current_tool == 'eyedropper':
                    self.viewer.sample_color_at(scene_pos)
                else:
                    # If a previous paint stroke never ended (e.g. release was
                    # swallowed by an item interaction), flush it so it lands in
                    # the undo stack instead of being silently dropped.
                    if self.viewer.paint_manager.painting:
                        self.viewer.paint_manager.end_stroke()
                    self.viewer.paint_manager.start_stroke(
                        scene_pos, erase=(self.viewer.current_tool == 'paint_eraser')
                    )
            return

        # RectFill tool: drag-to-fill rectangle.
        if self.viewer.current_tool == 'paint_fill_rect' and event.button() == Qt.LeftButton:
            if self.viewer.hasPhoto() and self._is_on_image(scene_pos):
                if self.viewer.paint_manager.painting:
                    self.viewer.paint_manager.end_rectfill()
                self.viewer.paint_manager.start_rectfill(scene_pos)
            return

        if isinstance(clicked_item, (TextBlockItem, MoveableRectItem)):
            if isinstance(clicked_item, TextBlockItem):
                if ctrl_pressed and not clicked_item.editing_mode:
                    if clicked_item.selected:
                        clicked_item.handleDeselection()
                    else:
                        clicked_item.selected = True
                        clicked_item.setSelected(True)
                        try:
                            clicked_item.last_selection = clicked_item.textCursor().selection()
                        except Exception:
                            clicked_item.last_selection = None
                        clicked_item.item_selected.emit(clicked_item)
                elif not clicked_item.selected:
                    self.viewer.deselect_all()
                    clicked_item.selected = True 
                    clicked_item.setSelected(True)
                    # Record the current text selection state so we can detect changes on release
                    try:
                        clicked_item.last_selection = clicked_item.textCursor().selection()
                    except Exception:
                        clicked_item.last_selection = None
                    if not clicked_item.editing_mode:
                        clicked_item.item_selected.emit(clicked_item)
                elif (
                    clicked_item.selected
                    and len(self.viewer.get_selected_text_items()) > 1
                    and not clicked_item.editing_mode
                ):
                    for item in self.viewer.get_selected_text_items():
                        if item is not clicked_item:
                            item.handleDeselection()
                    clicked_item.item_selected.emit(clicked_item)
            elif isinstance(clicked_item, MoveableRectItem):
                if ctrl_pressed:
                    if clicked_item.selected:
                        self.viewer.deselect_rect(clicked_item)
                    else:
                        self.viewer.interaction_manager.add_rectangle_to_selection(clicked_item)
                elif clicked_item.selected and len(self.viewer.get_selected_rectangles()) > 1:
                    for item in self.viewer.get_selected_rectangles():
                        if item is not clicked_item:
                            self.viewer.deselect_rect(item)
                    self.viewer.selected_rect = clicked_item
                    self.viewer.rectangle_selected.emit(clicked_item.mapRectToScene(clicked_item.rect()))
                elif not clicked_item.selected:
                    self.viewer.select_rectangle(clicked_item)
        
        if event.button() == Qt.LeftButton:
            # Order is important: check for handles, then drag, then general deselection
            if self._press_handle_resize(event, scene_pos): return
            if self._press_handle_rotation(event, scene_pos): return
            if self._press_handle_drag(event, scene_pos): return
            self._press_handle_deselection(clicked_item, ctrl_pressed)

            if self.viewer.current_tool in ('box', 'manual_text') and not isinstance(clicked_item, (TextBlockItem, MoveableRectItem)):
                if self._is_on_image(scene_pos):
                    self._press_handle_new_box(scene_pos)
                    return # Stop further processing

            # If we're interacting with a text item in editing mode, let Qt handle text selection/caret
            if isinstance(clicked_item, TextBlockItem) and clicked_item.editing_mode:
                QtWidgets.QGraphicsView.mousePressEvent(self.viewer, event)
                return

        if event.button() == Qt.MiddleButton:
            self._press_handle_pan(event)
            return

        if self.viewer.current_tool in ['brush', 'eraser'] and self.viewer.hasPhoto():
            if self._is_on_image(scene_pos):
                self.viewer.drawing_manager.start_stroke(scene_pos)

        # Only pass to QGraphicsView for panning or tool-specific interactions, not our items
        scroll = self.viewer.dragMode() == QtWidgets.QGraphicsView.DragMode.ScrollHandDrag
        if self.viewer.current_tool == 'pan' or scroll:
            QtWidgets.QGraphicsView.mousePressEvent(self.viewer, event)
    
    def handle_mouse_move(self, event: QtGui.QMouseEvent):
        if self.viewer.space_pan_active:
            QtWidgets.QGraphicsView.mouseMoveEvent(self.viewer, event)
            return

        scene_pos = self.viewer.mapToScene(event.position().toPoint())

        # Retouch painting takes precedence over item dragging.
        # Guard with buttons() so a stuck `painting` flag cannot draw without an active left button.
        if self.viewer.current_tool in ('paint', 'paint_eraser') and \
                self.viewer.paint_manager.painting and \
                event.buttons() == Qt.LeftButton and self._is_on_image(scene_pos):
            self.viewer.paint_manager.continue_stroke(scene_pos)
            self.last_scene_pos = scene_pos
            return

        # RectFill preview update during drag.
        if self.viewer.current_tool == 'paint_fill_rect' and \
                self.viewer.paint_manager.painting and \
                event.buttons() == Qt.LeftButton:
            self.viewer.paint_manager.continue_rectfill(scene_pos)
            return

        # Explicitly handle dragging our items first
        if self._move_handle_drag(event, scene_pos):
            self.last_scene_pos = scene_pos
            return

        # Then handle other interactions like resize/rotate hover
        if self._move_handle_item_interaction(scene_pos): 
            return

        # Let QGraphicsView handle its default behaviors (like ScrollHandDrag)
        QtWidgets.QGraphicsView.mouseMoveEvent(self.viewer, event)

        if self.viewer.panning: 
            self._move_handle_pan(event)
            return
        
        if self.viewer.current_tool in ['brush', 'eraser'] and self.viewer.drawing_manager.current_path:
            if self._is_on_image(scene_pos):
                self.viewer.drawing_manager.continue_stroke(scene_pos)
        
        if self.viewer.current_tool in ('box', 'manual_text'):
            self._move_handle_box_resize(scene_pos)

        self.last_scene_pos = scene_pos

    def handle_mouse_release(self, event: QtGui.QMouseEvent):
        if self.viewer.space_pan_active:
            # The pan's own mouse guards never ran (press/move were delegated
            # straight to the base view), so no custom flags were set by this
            # gesture; make sure none survive from an earlier interaction.
            self.viewer._flush_stale_interaction()
            QtWidgets.QGraphicsView.mouseReleaseEvent(self.viewer, event)
            return

        interaction_finished = False  # Flag to track if we handled the event.

        if event.button() == Qt.LeftButton:
            # Finalize any retouch/stroke tool *before* delegating to the base
            # QGraphicsView, so the stroke flag is always reset on release and
            # the command lands on the undo stack exactly once.
            if self.viewer.current_tool in ('paint', 'paint_eraser') and \
                    self.viewer.paint_manager.painting:
                self.viewer.paint_manager.end_stroke()
            if self.viewer.current_tool == 'paint_fill_rect' and \
                    self.viewer.paint_manager.painting:
                self.viewer.paint_manager.end_rectfill()
            if self.viewer.current_tool in ['brush', 'eraser'] and \
                    self.viewer.drawing_manager.current_path is not None:
                self.viewer.drawing_manager.end_stroke()

            interaction_finished = self._release_handle_item_interaction()

            # If a custom drag, resize, or rotate was just finished, stop the event here
            # to prevent the base QGraphicsView from deselecting the item.
            if interaction_finished:
                self.viewer.apply_tool_cursor()
                # If we handled the interaction, also check selection changes on TextBlockItem
                blk_item, rect_item = self.viewer.sel_rot_item()
                sel_item = blk_item or rect_item
                if isinstance(sel_item, TextBlockItem):
                    try:
                        current_selection = sel_item.textCursor().selection()
                        if current_selection != getattr(sel_item, 'last_selection', None):
                            sel_item.on_selection_changed()
                        sel_item.last_selection = current_selection
                    except Exception:
                        pass
                return

        # Let QGraphicsView handle its release events (e.g., for ScrollHandDrag)
        QtWidgets.QGraphicsView.mouseReleaseEvent(self.viewer, event)

        if event.button() == Qt.MiddleButton:
            self._release_handle_pan()
            return

        if self.viewer.current_tool in ('box', 'manual_text'):
            self._release_handle_box_creation()

    def handle_wheel(self, event: QtGui.QWheelEvent):
        if not self.viewer.hasPhoto(): 
            return
        
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            factor = 1.25 if event.angleDelta().y() > 0 else 1 / 1.25
            self.viewer.scale(factor, factor)
            self.viewer.zoom += 1 if factor > 1 else -1
        else:
            # Call QGraphicsView's wheelEvent directly
            QtWidgets.QGraphicsView.wheelEvent(self.viewer, event)
            
            # Handle lazy webtoon manager scroll events
            if self.viewer.webtoon_mode:
                self.viewer.webtoon_manager.on_scroll()

    def handle_viewport_event(self, event: QtCore.QEvent):
        if event.type() in (QEvent.Type.TouchBegin, QEvent.Type.TouchUpdate, QEvent.Type.TouchEnd):
            touch_points = event.points()
            if len(touch_points) == 2:
                touchPoint0, touchPoint1 = touch_points[0], touch_points[1]
                current_scale_factor = (
                    QLineF(touchPoint0.pos(), touchPoint1.pos()).length() /
                    QLineF(touchPoint0.startPos(), touchPoint1.startPos()).length()
                )
                if any(tp.state() == QEventPoint.State.Released for tp in touch_points):
                    self.viewer.total_scale_factor *= current_scale_factor
                    current_scale_factor = 1.0
                scale_factor = self.viewer.total_scale_factor * current_scale_factor
                self.viewer.setTransform(QTransform.fromScale(scale_factor, scale_factor))
                return True
        if event.type() == QEvent.Type.Gesture:
            return self._handle_gesture_event(event)
        return QtWidgets.QGraphicsView.viewportEvent(self.viewer, event)

    def _handle_gesture_event(self, event):
        if pan := event.gesture(Qt.GestureType.PanGesture): 
            return self._handle_pan_gesture(pan)
        if pinch := event.gesture(Qt.GestureType.PinchGesture): 
            return self._handle_pinch_gesture(pinch)
        return False

    # Event Handler Helpers 

    def _resolve_top_level_item(self, item):
        """Walk up the parent chain to find a top-level TextBlockItem, MoveableRectItem, or QGraphicsPathItem."""
        cur = item
        while cur is not None and not isinstance(
            cur, (TextBlockItem, MoveableRectItem, QGraphicsPixmapItem, QGraphicsPathItem)):
            cur = cur.parentItem()
        return cur

    def _is_on_image(self, scene_pos: QPointF) -> bool:
        if self.viewer.webtoon_mode:
            return any(item.contains(item.mapFromScene(scene_pos)) for item in self.viewer.webtoon_manager.image_items.values())
        return self.viewer.photo.contains(scene_pos)

    def _find_blk_index_for_rect(self, rect_item):
        """Find the index of the TextBlock in blk_list that corresponds to a MoveableRectItem."""
        main = self.viewer.main_page
        if not main:
            return None
        rect_scene_rect = rect_item.mapRectToScene(rect_item.rect())
        rx, ry = rect_scene_rect.x(), rect_scene_rect.y()
        rw, rh = rect_scene_rect.width(), rect_scene_rect.height()
        # Center of the rectangle
        rcx, rcy = rx + rw / 2, ry + rh / 2
        for i, blk in enumerate(main.blk_list):
            if blk.xyxy is None:
                continue
            bx1, by1, bx2, by2 = [float(v) for v in blk.xyxy]
            # Check if rect center is inside block bbox (with tolerance)
            if bx1 - 5 <= rcx <= bx2 + 5 and by1 - 5 <= rcy <= by2 + 5:
                return i
            # IoU fallback
            inter_x1 = max(rx, bx1)
            inter_y1 = max(ry, by1)
            inter_x2 = min(rx + rw, bx2)
            inter_y2 = min(ry + rh, by2)
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            rect_area = rw * rh
            blk_area = (bx2 - bx1) * (by2 - by1)
            union = rect_area + blk_area - inter_area
            if union > 0 and inter_area / union > 0.5:
                return i
        return None
    
    def _press_handle_drag(self, event: QtGui.QMouseEvent, scene_pos: QPointF) -> bool:
        """Checks if a drag should be initiated on a custom item."""
        blk_item, rect_item = self.viewer.sel_rot_item()
        sel_item = blk_item or rect_item

        if isinstance(sel_item, TextBlockItem) and sel_item.editing_mode:
            return False

        if not sel_item:
            return False

        local_pos = sel_item.mapFromScene(scene_pos)
        if sel_item.boundingRect().contains(local_pos):
            self.dragged_item = sel_item
            # Store the initial position for drag calculations
            self.last_scene_pos = scene_pos
            # Record state for undo purposes (instead of calling mousePressEvent which expects QGraphicsSceneMouseEvent)
            if isinstance(sel_item, TextBlockItem):
                sel_item.old_state = TextBlockState.from_item(sel_item)
            elif isinstance(sel_item, MoveableRectItem):
                sel_item.old_state = RectState.from_item(sel_item)
            # Set cursor for drag operation
            self.viewer.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return True

        return False

    def _press_handle_resize(self, event, scene_pos) -> bool:
        blk_item, rect_item = self.viewer.sel_rot_item()
        sel_item = blk_item or rect_item
        if isinstance(sel_item, TextBlockItem) and sel_item.editing_mode:
            return False
        if sel_item and self.viewer.interaction_manager._in_resize_area(sel_item, scene_pos):
            local_pos = sel_item.mapFromScene(scene_pos)
            handle = self.viewer.interaction_manager.get_resize_handle(sel_item, local_pos)
            if handle:
                sel_item.resize_handle = handle
                sel_item.init_resize(scene_pos)
                # Record state for undo purposes (instead of calling mousePressEvent which expects QGraphicsSceneMouseEvent)
                if isinstance(sel_item, TextBlockItem):
                    sel_item.old_state = TextBlockState.from_item(sel_item)
                elif isinstance(sel_item, MoveableRectItem):
                    sel_item.old_state = RectState.from_item(sel_item)
                # Set cursor for resize operation
                cursor = self.viewer.interaction_manager.get_resize_cursor(sel_item, local_pos)
                self.viewer.viewport().setCursor(cursor)
                event.accept()
                return True
        return False

    def _press_handle_rotation(self, event, scene_pos) -> bool:
        blk_item, rect_item = self.viewer.sel_rot_item()
        sel_item = blk_item or rect_item
        if isinstance(sel_item, TextBlockItem) and sel_item.editing_mode:
            return False
        if sel_item and self.viewer.interaction_manager._in_rotate_ring(sel_item, scene_pos):
            angle = sel_item.rotation()
            inner_rect = self.viewer.interaction_manager.selection_rect(sel_item)
            outer_rect = inner_rect.adjusted(-self.viewer.interaction_manager.rotate_margin_max, 
                                           -self.viewer.interaction_manager.rotate_margin_max, 
                                           self.viewer.interaction_manager.rotate_margin_max, 
                                           self.viewer.interaction_manager.rotate_margin_max)
            sel_item.rot_handle = self.viewer.interaction_manager.get_rotate_handle(outer_rect, sel_item.mapFromScene(scene_pos), angle)
            if sel_item.rot_handle:
                sel_item.init_rotation(scene_pos)
                # Record state for undo purposes (instead of calling mousePressEvent which expects QGraphicsSceneMouseEvent)
                if isinstance(sel_item, TextBlockItem):
                    sel_item.old_state = TextBlockState.from_item(sel_item)
                elif isinstance(sel_item, MoveableRectItem):
                    sel_item.old_state = RectState.from_item(sel_item)
                # Set cursor for rotation operation
                local_pos = sel_item.mapFromScene(scene_pos)
                cursor = self.viewer.interaction_manager.get_rotation_cursor(outer_rect, local_pos, angle)
                self.viewer.viewport().setCursor(cursor)
                event.accept()
                return True
        return False

    def _press_handle_deselection(self, clicked_item, ctrl_pressed: bool = False):
        if clicked_item is None or isinstance(clicked_item, QGraphicsPixmapItem):
            self.viewer.clear_text_edits.emit()
            self.viewer.deselect_all()
        elif isinstance(clicked_item, QGraphicsPathItem):
            # When clicking on a path item (brush stroke/segmentation), only deselect other items
            # but don't clear text edits or call deselect_all
            for item in self.viewer._scene.items():
                if isinstance(item, (TextBlockItem, MoveableRectItem)):
                    if isinstance(item, TextBlockItem): 
                        item.handleDeselection()
                    else: 
                        self.viewer.deselect_rect(item)
        elif not ctrl_pressed:
            for item in self.viewer._scene.items():
                if isinstance(item, (TextBlockItem, MoveableRectItem)) and item != clicked_item:
                    if isinstance(item, TextBlockItem): 
                        item.handleDeselection()
                    else: 
                        self.viewer.deselect_rect(item)

    def _press_handle_pan(self, event):
        self.viewer.panning = True
        self.viewer.pan_start_pos = event.position()
        self.viewer.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        event.accept()

    def _press_handle_new_box(self, scene_pos):
        self.viewer.start_point = scene_pos
        self.viewer.current_rect = self.viewer.create_rect_item(QtCore.QRectF(0, 0, 0, 0))
        self.viewer.current_rect.setPos(scene_pos)

    def _move_handle_drag(self, event: QtGui.QMouseEvent, scene_pos: QPointF) -> bool:
        """Performs a drag by calling the item's specific move method."""
        if not self.dragged_item:
            return False

        sel_item = self.dragged_item

        # Get positions needed by the item's move method
        local_pos = sel_item.mapFromScene(scene_pos)
        # Use stored last position instead of event.lastScenePos() which doesn't exist
        last_scene_pos = self.last_scene_pos if self.last_scene_pos else scene_pos
        last_local_pos = sel_item.mapFromScene(last_scene_pos)

        # Call the appropriate move method
        sel_item.move_item(local_pos, last_local_pos)

        event.accept()
        return True

    def _move_handle_item_interaction(self, scene_pos) -> bool:
        blk_item, rect_item = self.viewer.sel_rot_item()
        sel_item = blk_item or rect_item

        if isinstance(sel_item, TextBlockItem) and sel_item.editing_mode:
            return False

        if not sel_item: 
            return False

        # Handle active dragging operations first
        if sel_item.resizing:
            sel_item.resize_item(scene_pos)
            return True
        
        if sel_item.rotating and sel_item.center_scene_pos:
            sel_item.rotate_item(scene_pos)
            return True
        
        # Then, handle hover states for cursor updates
        local_pos = sel_item.mapFromScene(scene_pos)

        if self.viewer.interaction_manager._in_resize_area(sel_item, scene_pos):
            cursor = self.viewer.interaction_manager.get_resize_cursor(sel_item, local_pos)
            self.viewer.viewport().setCursor(cursor)
            return True
        
        if self.viewer.interaction_manager._in_rotate_ring(sel_item, scene_pos):
            outer_rect = self.viewer.interaction_manager.selection_rect(sel_item).adjusted(
                -self.viewer.interaction_manager.rotate_margin_max,
                                           -self.viewer.interaction_manager.rotate_margin_max,
                                           self.viewer.interaction_manager.rotate_margin_max,
                                           self.viewer.interaction_manager.rotate_margin_max)
            cursor = self.viewer.interaction_manager.get_rotation_cursor(outer_rect, local_pos, sel_item.rotation())
            self.viewer.viewport().setCursor(cursor)
            return True
        
        if sel_item.boundingRect().contains(local_pos):
            self.viewer.viewport().setCursor(Qt.CursorShape.SizeAllCursor)
            return True

        self.viewer.apply_tool_cursor()
        return False

    def _move_handle_pan(self, event):
        delta = event.position() - self.viewer.pan_start_pos
        self.viewer.horizontalScrollBar().setValue(self.viewer.horizontalScrollBar().value() - delta.x())
        self.viewer.verticalScrollBar().setValue(self.viewer.verticalScrollBar().value() - delta.y())
        self.viewer.pan_start_pos = event.position()
        event.accept()

    def _move_handle_box_resize(self, scene_pos):
        if not self.viewer.start_point or not self.viewer.current_rect:
            return
        end_point = self.viewer.constrain_point(scene_pos)
        width = end_point.x() - self.viewer.start_point.x()
        height = end_point.y() - self.viewer.start_point.y()
        pos_x, pos_y = self.viewer.start_point.x(), self.viewer.start_point.y()
        if width < 0:
            pos_x = end_point.x()
            width = abs(width)
        if height < 0:
            pos_y = end_point.y() 
            height = abs(height)
        
        self.viewer.current_rect.setPos(QPointF(pos_x, pos_y))
        self.viewer.current_rect.setRect(QtCore.QRectF(0, 0, width, height))
        
    def _release_handle_item_interaction(self) -> bool: # Add return type hint for clarity
        blk_item, rect_item = self.viewer.sel_rot_item()
        sel_item = blk_item or rect_item
        if sel_item:
            # Reset flags
            sel_item.resizing = False
            sel_item.resize_handle = None
            sel_item.resize_start = None
            sel_item.rotating = False
            sel_item.center_scene_pos = None
            sel_item.rot_handle = None
            self.dragged_item = None
            self.last_scene_pos = None

            if isinstance(sel_item, TextBlockItem) and sel_item.old_state:
                new_state = TextBlockState.from_item(sel_item)
                if new_state != sel_item.old_state:
                    sel_item.change_undo.emit(sel_item.old_state, new_state)
                sel_item.old_state = None
            elif isinstance(sel_item, MoveableRectItem) and sel_item.old_state:
                new_state = RectState.from_item(sel_item)
                if new_state != sel_item.old_state:
                    sel_item.signals.change_undo.emit(sel_item.old_state, new_state)
                sel_item.old_state = None

            # Reset cursor after resize/rotate operation
            self.viewer.apply_tool_cursor()
            return True 

        self.viewer.apply_tool_cursor()
        return False 

    def _release_handle_pan(self):
        self.viewer.panning = False
        self.viewer.apply_tool_cursor()

    def _release_handle_box_creation(self):
        if self.viewer.current_rect and self.viewer.current_rect.rect().width() > 0 and self.viewer.current_rect.rect().height() > 0:
            self.viewer.rectangles.append(self.viewer.current_rect)
            self.viewer.rectangle_created.emit(self.viewer.current_rect)
        elif self.viewer.current_rect:
            self.viewer._scene.removeItem(self.viewer.current_rect)
        self.viewer.current_rect = None

    def _handle_pan_gesture(self, gesture):
        delta = gesture.delta().toPoint()
        new_pos = self.viewer.last_pan_pos + delta
        self.viewer.horizontalScrollBar().setValue(self.viewer.horizontalScrollBar().value() - (new_pos.x() - self.viewer.last_pan_pos.x()))
        self.viewer.verticalScrollBar().setValue(self.viewer.verticalScrollBar().value() - (new_pos.y() - self.viewer.last_pan_pos.y()))
        self.viewer.last_pan_pos = new_pos
        return True

    def _handle_pinch_gesture(self, gesture):
        scale = gesture.scaleFactor()
        if gesture.state() == Qt.GestureState.GestureStarted:
            self.viewer._pinch_center = self.viewer.mapToScene(gesture.centerPoint().toPoint())
        if scale != 1.0:
            self.viewer.scale(scale, scale)
            self.viewer.zoom += (scale - 1)
        if gesture.state() == Qt.GestureState.GestureFinished:
            self.viewer._pinch_center = QPointF()
        return True
        
    def _enable_page_detection(self):
        self.viewer._programmatic_scroll = False

    def _enable_page_detection_after_delay(self):
        self.viewer._programmatic_scroll = True
        if not hasattr(self.viewer, '_programmatic_scroll_timer'):
            self.viewer._programmatic_scroll_timer = QtCore.QTimer()
            self.viewer._programmatic_scroll_timer.setSingleShot(True)
            self.viewer._programmatic_scroll_timer.timeout.connect(self._enable_page_detection)
        self.viewer._programmatic_scroll_timer.start(200)
