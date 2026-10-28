import os
from dataclasses import dataclass, field
from typing import Optional, List, Any
from PySide6.QtGui import QColor, QTextFrameFormat
from PySide6.QtCore import Qt
from app.ui.canvas.text_item import OutlineType

# Qt's default root-frame top margin. The vertical-centering margin is stored
# as BASE + requested so the document keeps its normal top padding; get_center_
# v_margin subtracts the base back out.
FRAME_MARGIN_BASE = 4.0


def smart_state_persist_enabled() -> bool:
    """Whether Smart Layout item state (NoWrap + zero document margin) is saved.

    Default on. CT_SMART_LAYOUT_PERSIST=0 restores the pre-fix behaviour where
    a reloaded smart item came back as a WordWrap item with the default margin.
    """
    value = os.environ.get("CT_SMART_LAYOUT_PERSIST", "1").strip()
    return value not in ("0", "false", "False", "")


def set_center_v_margin(doc, margin: float) -> None:
    """Apply the vertical-centering margin to a document's root frame.

    QTextBlockFormat top margins are ignored by Qt for the first paragraph of
    a document, so the centering margin lives on the root frame, whose top
    margin the layout engine honors. The Qt default top margin (4.0) is kept
    and the requested margin is added on top.
    """
    fmt = doc.rootFrame().frameFormat()
    fmt.setTopMargin(FRAME_MARGIN_BASE + max(0.0, float(margin)))
    doc.rootFrame().setFrameFormat(fmt)


def get_center_v_margin(doc) -> float:
    """Read the vertical-centering margin back from a document's root frame."""
    return max(0.0, doc.rootFrame().frameFormat().topMargin() - FRAME_MARGIN_BASE)


@dataclass
class TextItemProperties:
    """Dataclass for TextBlockItem properties to reduce duplication in construction"""
    text: str = ""
    # Plain-text translation. Stays HTML-free and is the ONLY source used for
    # translation memory; `text` (below) keeps the rich HTML used for rendering.
    plain_text: str = ""
    font_family: str = ""
    font_size: float = 20
    text_color: QColor = None
    alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignCenter
    line_spacing: float = 1.2
    outline_color: Optional[QColor] = None
    outline_width: float = 1
    outline: bool = False
    bold: bool = False
    italic: bool = False
    underline: bool = False
    direction: Qt.LayoutDirection = Qt.LayoutDirection.LeftToRight
    
    # Position and transformation properties
    position: tuple = (0, 0)  # (x, y)
    rotation: float = 0
    scale: float = 1.0
    transform_origin: Optional[tuple] = None  # (x, y)
    
    # Layout properties
    width: Optional[float] = None
    height: Optional[float] = None
    vertical: bool = False
    v_margin: float = 0.0  # top margin used to vertically center text in its block
    letter_spacing: float = 0.0  # extra px between letters (QFont AbsoluteSpacing)
    word_spacing: float = 0.0  # extra px between words
    # Bend applied to the rendered text, -100..100. 0 = straight,
    # positive = arch upward, negative = arch downward. Horizontal text only.
    curvature: float = 0.0
    
    # Stable identifier linking this text item back to its TextBlock.
    # Empty string for legacy projects that predate this field.
    block_id: str = ""

    # Smart Layout lays the text out with NoWrap and a zero document margin.
    # That state is what keeps the text box stable across a page switch, so it
    # travels with the saved item. Old files have no such key and load as
    # regular WordWrap items, exactly as before.
    smart_layout: bool = False

    # Advanced properties
    selection_outlines: list = field(default_factory=list)
            
    @classmethod
    def from_dict(cls, data: dict) -> 'TextItemProperties':
        """Create TextItemProperties from dictionary state"""
        props = cls()
        
        # Basic text properties
        props.text = data.get('text', '')
        props.plain_text = data.get('plain_text', '') or ''
        props.font_family = data.get('font_family', '')
        props.font_size = data.get('font_size', 20)
        props.line_spacing = data.get('line_spacing', 1.2)
        props.bold = data.get('bold', False)
        props.italic = data.get('italic', False)
        props.underline = data.get('underline', False)
        
        # Color properties
        if 'text_color' in data:
            if isinstance(data['text_color'], QColor):
                props.text_color = data['text_color']
            elif data['text_color'] is not None:
                props.text_color = QColor(data['text_color'])
        
        if 'outline_color' in data:
            if isinstance(data['outline_color'], QColor):
                props.outline_color = data['outline_color']
            elif data['outline_color']:
                props.outline_color = QColor(data['outline_color'])
                
        props.outline_width = data.get('outline_width', 1)
        if 'outline' in data:
            props.outline = bool(data.get('outline', False))
        else:
            props.outline = _has_full_document_outline(data.get('selection_outlines', []))
        
        # Alignment
        if 'alignment' in data:
            if isinstance(data['alignment'], int):
                props.alignment = Qt.AlignmentFlag(data['alignment'])
            else:
                props.alignment = data['alignment']
                
        # Direction – stored as Qt.LayoutDirection enum but may arrive as a plain
        # integer after JSON round-trips (RightToLeft=1, LeftToRight=0).
        if 'direction' in data:
            dir_val = data['direction']
            if isinstance(dir_val, int):
                try:
                    props.direction = Qt.LayoutDirection(dir_val)
                except (ValueError, KeyError):
                    props.direction = Qt.LayoutDirection.LeftToRight
            else:
                props.direction = dir_val
            
        # Position and transformation
        props.position = data.get('position', (0, 0))
        props.rotation = data.get('rotation', 0)
        props.scale = data.get('scale', 1.0)
        props.transform_origin = data.get('transform_origin')
        
        # Layout
        props.width = data.get('width')
        props.height = data.get('height')
        props.vertical = data.get('vertical', False)
        props.v_margin = data.get('v_margin', 0.0)
        props.letter_spacing = data.get('letter_spacing', 0.0)
        props.word_spacing = data.get('word_spacing', 0.0)
        props.curvature = float(data.get('curvature', 0.0) or 0.0)
        
        # Advanced
        props.selection_outlines = data.get('selection_outlines', [])
        
        # Block linking
        props.block_id = data.get('block_id', '') or ''
        props.smart_layout = bool(data.get('smart_layout', False))
        
        return props
    
    @classmethod
    def from_text_item(cls, item) -> 'TextItemProperties':
        """Create TextItemProperties from an existing TextBlockItem"""
        props = cls()
        
        # Basic text properties
        props.text = item.toHtml()
        props.plain_text = item.toPlainText()
        props.font_family = item.font_family
        props.font_size = item.font_size
        props.text_color = item.text_color
        props.alignment = item.alignment
        props.line_spacing = item.line_spacing
        props.outline_color = item.outline_color
        props.outline_width = item.outline_width
        props.outline = bool(getattr(item, 'outline', False))
        props.bold = item.bold
        props.italic = item.italic
        props.underline = item.underline
        props.direction = item.direction
        
        # Position and transformation
        props.position = (item.pos().x(), item.pos().y())
        props.rotation = item.rotation()
        props.scale = item.scale()
        if hasattr(item, 'transformOriginPoint'):
            origin = item.transformOriginPoint()
            props.transform_origin = (origin.x(), origin.y())
        
        # Layout properties. The unpadded rect: with curvature active,
        # boundingRect() carries arc slack that must not be saved as the
        # item's text width/height (it would compound on reload).
        rect = (item.contentBoundingRect() if hasattr(item, 'contentBoundingRect')
                else item.boundingRect())
        props.width = rect.width()
        props.height = rect.height()
        props.vertical = getattr(item, 'vertical', False)
        # Persist the vertical-centering top margin so it survives a project
        # save/load (the save renderer re-applies props.v_margin).
        if not props.vertical and hasattr(item, "document"):
            try:
                # The centering margin lives on the root frame, not the first
                # block: Qt ignores QTextBlockFormat top margins for the first
                # paragraph, so the frame is the only place it is honored.
                props.v_margin = get_center_v_margin(item.document())
            except Exception:
                props.v_margin = 0.0
        # Letter/word spacing live on the item (applied to the document font).
        props.letter_spacing = float(getattr(item, "letter_spacing", 0.0) or 0.0)
        props.word_spacing = float(getattr(item, "word_spacing", 0.0) or 0.0)
        props.curvature = float(getattr(item, "curvature", 0.0) or 0.0)
        
        # Advanced properties
        props.selection_outlines = getattr(item, 'selection_outlines', []).copy()
        
        # Block linking
        props.block_id = getattr(item, 'block_id', '') or ''
        props.smart_layout = (smart_state_persist_enabled()
                              and bool(getattr(item, '_is_smart_layout', False)))
        
        return props
    
    def to_dict(self) -> dict:
        """Convert TextItemProperties to dictionary"""
        return {
            'text': self.text,
            'plain_text': self.plain_text,
            'font_family': self.font_family,
            'font_size': self.font_size,
            'text_color': self.text_color,
            'alignment': self.alignment,
            'line_spacing': self.line_spacing,
            'outline_color': self.outline_color,
            'outline_width': self.outline_width,
            'outline': self.outline,
            'bold': self.bold,
            'italic': self.italic,
            'underline': self.underline,
            'direction': self.direction,
            'position': self.position,
            'rotation': self.rotation,
            'scale': self.scale,
            'transform_origin': self.transform_origin,
            'width': self.width,
            'height': self.height,
            'vertical': self.vertical,
            'v_margin': self.v_margin,
            'letter_spacing': self.letter_spacing,
            'word_spacing': self.word_spacing,
            'curvature': self.curvature,
            'selection_outlines': self.selection_outlines,
            'block_id': self.block_id,
            'smart_layout': self.smart_layout,
        }


def _has_full_document_outline(selection_outlines: list) -> bool:
    for outline in selection_outlines or []:
        outline_type = outline.get('type') if isinstance(outline, dict) else getattr(outline, 'type', None)
        if outline_type == OutlineType.Full_Document:
            return True
        if isinstance(outline_type, str) and outline_type.lower() == "full_document":
            return True
    return False
