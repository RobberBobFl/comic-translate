import numpy as np
from typing import Tuple, List, Optional

from PIL import Image, ImageFont, ImageDraw
from PySide6.QtGui import QFont, QTextDocument,\
      QTextCursor, QTextBlockFormat, QTextOption, QFontMetricsF
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from .hyphen_textwrap import wrap as hyphen_wrap
from modules.utils.textblock import TextBlock
from modules.utils.textblock import adjust_blks_size
from modules.detection.utils.geometry import shrink_bbox
from app.ui.canvas.text.vertical_layout import VerticalTextDocumentLayout
from modules.utils.language_utils import get_language_code, is_no_space_lang

from dataclasses import dataclass
import os
import math
import logging

logger = logging.getLogger(__name__)

# Fraction of the speech bubble reserved as empty margin around the text
# (shrunk away from each side before fitting the font). Shared by every render
# path so the anchor box and the font-fit box never drift apart.
BUBBLE_SHRINK = 0.15

@dataclass
class TextRenderingSettings:
    alignment_id: int
    font_family: str
    min_font_size: int
    max_font_size: int
    color: str
    upper_case: bool
    outline: bool
    outline_color: str
    outline_width: str
    bold: bool
    italic: bool
    underline: bool
    line_spacing: str
    direction: Qt.LayoutDirection
    letter_spacing: float = 0.0
    word_spacing: float = 0.0
    smart_bubble_layout: bool = False

def array_to_pil(rgb_image: np.ndarray):
    # Image is already in RGB format, just convert to PIL
    pil_image = Image.fromarray(rgb_image)
    return pil_image

def pil_to_array(pil_image: Image):
    # Convert the PIL image to a numpy array (already in RGB)
    numpy_image = np.array(pil_image)
    return numpy_image

def is_vertical_language_code(lang_code: str | None) -> bool:
    """Return True if the language code should use vertical layout.

    Currently treats Japanese and simplified/traditional Chinese as
    vertical-capable languages.
    """
    if not lang_code:
        return False
    code = lang_code.lower()
    return code in {"zh-cn", "zh-tw", "ja"}

def is_vertical_block(blk, lang_code: str | None) -> bool:
    """Return True if this block should be rendered vertically.

    A block is considered vertical when its direction flag is "vertical"
    and the target language code is one of the vertical-capable ones.
    """
    return getattr(blk, "direction", "") == "vertical" and is_vertical_language_code(lang_code)

def _split_at_fitting_hyphen(
    current_line: str,
    word: str,
    measure_side,
    max_side: float,
) -> Tuple[str, str] | None:
    """Return the longest hyphen-preserving split that fits, if any."""

    best_split = None
    for idx, char in enumerate(word):
        if char != "-" or idx <= 0 or idx >= len(word) - 1:
            continue
        prefix = word[: idx + 1]
        candidate = prefix if not current_line else f"{current_line} {prefix}"
        if measure_side(candidate) <= max_side:
            best_split = (prefix, word[idx + 1 :])
    return best_split

def _wrap_text_greedily(text: str, measure_side, max_side: float) -> str:
    """Greedy wrapping that only splits inside words at existing hyphens,
    preserving explicit newlines (e.g. from forced manual breaks)."""

    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    all_lines: List[str] = []

    for paragraph in paragraphs:
        words = paragraph.split()
        if not words:
            all_lines.append("")
            continue

        while words:
            line = ""
            while words:
                next_word = words[0]
                candidate = next_word if not line else f"{line} {next_word}"
                if measure_side(candidate) <= max_side:
                    line = candidate
                    words.pop(0)
                    continue

                hyphen_split = _split_at_fitting_hyphen(line, next_word, measure_side, max_side)
                if hyphen_split is not None:
                    prefix, suffix = hyphen_split
                    line = prefix if not line else f"{line} {prefix}"
                    words[0] = suffix
                    break

                if line:
                    break

                line = words.pop(0)
                break

            all_lines.append(line)

    return "\n".join(all_lines)

def _wrap_no_space_text_greedily(text: str, measure_side, max_side: float) -> str:
    """Greedy wrapping for languages that do not rely on spaces between words."""

    paragraphs = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    wrapped_paragraphs: List[str] = []

    for paragraph in paragraphs:
        chars = [char for char in paragraph if char != " "]
        if not chars:
            wrapped_paragraphs.append("")
            continue

        lines: List[str] = []
        line = ""

        for char in chars:
            candidate = f"{line}{char}"
            if not line or measure_side(candidate) <= max_side:
                line = candidate
                continue

            lines.append(line)
            line = char

        if line:
            lines.append(line)

        wrapped_paragraphs.append("\n".join(lines))

    return "\n".join(wrapped_paragraphs)

def pil_word_wrap(image: Image, tbbox_top_left: Tuple, font_pth: str, text: str, 
                  roi_width, roi_height, align: str, spacing, init_font_size: int, min_font_size: int = 10):
    """Break long text to multiple lines, and reduce point size
    until all text fits within a bounding box."""
    mutable_message = text
    font_size = init_font_size
    font = ImageFont.truetype(font_pth, font_size)

    def eval_metrics(txt, font):
        """Quick helper function to calculate width/height of text."""
        (left, top, right, bottom) = ImageDraw.Draw(image).multiline_textbbox(xy=tbbox_top_left, text=txt, font=font, align=align, spacing=spacing)
        return (right-left, bottom-top)

    while font_size > min_font_size:
        font = font.font_variant(size=font_size)
        width, height = eval_metrics(mutable_message, font)
        if height > roi_height:
            font_size -= 0.75  # Reduce pointsize
            mutable_message = text  # Restore original text
        elif width > roi_width:
            columns = len(mutable_message)
            while columns > 0:
                columns -= 1
                if columns == 0:
                    break
                mutable_message = '\n'.join(hyphen_wrap(text, columns, break_on_hyphens=False, break_long_words=False, hyphenate_broken_words=True)) 
                wrapped_width, _ = eval_metrics(mutable_message, font)
                if wrapped_width <= roi_width:
                    break
            if columns < 1:
                font_size -= 0.75  # Reduce pointsize
                mutable_message = text  # Restore original text
        else:
            break

    if font_size <= min_font_size:
        font_size = min_font_size
        mutable_message = text
        font = font.font_variant(size=font_size)

        # Wrap text to fit within as much as possible
        # Minimize cost function: (width - roi_width)^2 + (height - roi_height)^2
        # This is a brute force approach, but it works well enough
        min_cost = 1e9
        min_text = text
        for columns in range(1, len(text)):
            wrapped_text = '\n'.join(hyphen_wrap(text, columns, break_on_hyphens=False, break_long_words=False, hyphenate_broken_words=True))
            wrapped_width, wrapped_height = eval_metrics(wrapped_text, font)
            cost = (wrapped_width - roi_width)**2 + (wrapped_height - roi_height)**2
            if cost < min_cost:
                min_cost = cost
                min_text = wrapped_text

        mutable_message = min_text

    return mutable_message, font_size

def draw_text(image: np.ndarray, blk_list: List[TextBlock], font_pth: str, colour: str = "#000", init_font_size: int = 40, min_font_size=10, outline: bool = True):
    image = array_to_pil(image)
    draw = ImageDraw.Draw(image)

    font = ImageFont.truetype(font_pth, size=init_font_size)

    for blk in blk_list:
        x1, y1, width, height = render_box_for_block(blk, blk_list)
        tbbox_top_left = (x1, y1)

        translation = blk.translation
        if not translation or len(translation) == 1:
            continue

        if blk.min_font_size > 0:
            min_font_size = blk.min_font_size
        if blk.max_font_size > 0:
            init_font_size = blk.max_font_size
        if blk.font_color:
            colour = blk.font_color

        translation, font_size = pil_word_wrap(image, tbbox_top_left, font_pth, translation, width, height,
                                               align=blk.alignment, spacing=blk.line_spacing, init_font_size=init_font_size, min_font_size=min_font_size)
        font = font.font_variant(size=font_size)

        # Font Detection Workaround. Draws white color offset around text
        if outline:
            offsets = [(dx, dy) for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2) if dx != 0 or dy != 0]
            for dx, dy in offsets:
                draw.multiline_text((tbbox_top_left[0] + dx, tbbox_top_left[1] + dy), translation, font=font, fill="#FFF", align=blk.alignment, spacing=1)
        draw.multiline_text(tbbox_top_left, translation, colour, font, align=blk.alignment, spacing=1)
        
    image = pil_to_array(image)  # Already in RGB format
    return image

def get_best_render_area(blk_list: List[TextBlock], img, inpainted_img=None):
    # Using Speech Bubble detection to find best Text Render Area
    
    # if inpainted_img is None or inpainted_img.size == 0:
    #     return blk_list
    
    for blk in blk_list:
        if blk.text_class == 'text_bubble' and blk.bubble_xyxy is not None:
            
            if blk.source_lang_direction == 'vertical':
                text_draw_bounds = shrink_bbox(blk.bubble_xyxy, shrink_percent=BUBBLE_SHRINK)
                bdx1, bdy1, bdx2, bdy2 = text_draw_bounds
                blk.xyxy[:] = [bdx1, bdy1, bdx2, bdy2]

    if blk_list and blk_list[0].source_lang not in ['ko', 'zh']:
        adjust_blks_size(blk_list, img, -5, -5)

    return blk_list


def _is_bubble_shared(blk, blk_list) -> bool:
    """Return True if another block shares the same bubble_xyxy as blk."""
    if getattr(blk, "bubble_xyxy", None) is None:
        return False
    bx = tuple(int(round(v)) for v in blk.bubble_xyxy[:4])
    for other in blk_list:
        if other is blk:
            continue
        if getattr(other, "bubble_xyxy", None) is None:
            continue
        ox = tuple(int(round(v)) for v in other.bubble_xyxy[:4])
        if bx == ox:
            return True
    return False


def render_box_for_block(blk, blk_list=None) -> tuple:
    """Render box (x, y, w, h) for a block.

    Anchors translated text to the speech bubble when one was detected, so the
    text is centered inside the bubble instead of the tight text-line box (which
    for horizontal bubbles sits at the bubble's top). Falls back to the block's
    own xyxy when no bubble is available or when the bubble is shared by another
    block (two text regions inside one bubble must render at their own text
    positions, not at the shared bubble center). Does NOT mutate blk.xyxy.
    """
    if getattr(blk, "text_class", None) == "text_bubble" and getattr(blk, "bubble_xyxy", None) is not None:
        if blk_list is None or not _is_bubble_shared(blk, blk_list):
            bx1, by1, bx2, by2 = [float(v) for v in blk.bubble_xyxy[:4]]
            bx1, by1, bx2, by2 = shrink_bbox([bx1, by1, bx2, by2], shrink_percent=BUBBLE_SHRINK)
            return bx1, by1, bx2 - bx1, by2 - by1
    x1, y1, x2, y2 = [float(v) for v in blk.xyxy]
    return x1, y1, x2 - x1, y2 - y1


def pyside_word_wrap(
    text: str, 
    font_input: str, 
    roi_width: int, 
    roi_height: int,
    line_spacing: float, 
    outline_width: float, 
    bold: bool, 
    italic: bool, 
    underline: bool, 
    alignment: Qt.AlignmentFlag,
    direction: Qt.LayoutDirection, 
    init_font_size: int, 
    min_font_size: int = 10, 
    vertical: bool = False,
    no_space_language: bool = False,
    return_metrics: bool = False,
    letter_spacing: float = 0.0,
    word_spacing: float = 0.0
) -> tuple:
    
    """Break long text to multiple lines, and find the largest point size
        so that all wrapped text fits within the box."""
    
    def prepare_font(font_size):
        effective_family = font_input.strip() if isinstance(font_input, str) and font_input.strip() else QApplication.font().family()
        font = QFont(effective_family, font_size)
        font.setBold(bold)
        font.setItalic(italic)
        font.setUnderline(underline)
        # The measuring font must carry the same letter/word spacing as the
        # rendered document, otherwise the auto-fit picks a size that
        # overflows once the spacing is applied.
        if letter_spacing != 0.0:
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, letter_spacing)
        if word_spacing != 0.0:
            font.setWordSpacing(word_spacing)
        return font

    def eval_metrics(
        txt: str,
        font_sz: float,
        vertical: bool = False,
        include_outline: bool = True
    ) -> Tuple[float, float]:
        """Quick helper function to calculate width/height of text using QTextDocument."""
        
        # Create a QTextDocument
        doc = QTextDocument()
        doc.setDefaultFont(prepare_font(font_sz))
        doc.setPlainText(txt)

        # Set text direction
        text_option = QTextOption()
        text_option.setTextDirection(direction)
        doc.setDefaultTextOption(text_option)

        if vertical:
            layout = VerticalTextDocumentLayout(
                document=doc,
                line_spacing=line_spacing
            )

            doc.setDocumentLayout(layout)
            layout.update_layout()
        else:
            # Apply line spacing
            cursor = QTextCursor(doc)
            cursor.select(QTextCursor.SelectionType.Document)
            block_format = QTextBlockFormat()
            spacing = line_spacing * 100
            block_format.setLineHeight(spacing, QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
            block_format.setAlignment(alignment)
            cursor.mergeBlockFormat(block_format)
        
        # Get the size of the document
        size = doc.size()
        width, height = size.width(), size.height()
        
        # Add outline width to the size
        if include_outline and outline_width > 0:
            width += 2 * outline_width
            height += 2 * outline_width
        
        return width, height

    def wrap_and_size(font_size):
        def measure_side(candidate: str) -> float:
            w, h = eval_metrics(candidate, font_size, vertical)
            return h if vertical else w

        if no_space_language:
            wrapped = _wrap_no_space_text_greedily(
                text=text,
                measure_side=measure_side,
                max_side=roi_height if vertical else roi_width,
            )
        else:
            wrapped = _wrap_text_greedily(
                text=text,
                measure_side=measure_side,
                max_side=roi_height if vertical else roi_width,
            )
        # measure wrapped block
        w, h = eval_metrics(wrapped, font_size, vertical)
        return wrapped, w, h
    
    # Initialize
    best_text, best_size = text, init_font_size
    found_fit = False

    lo, hi = min_font_size, init_font_size
    while lo <= hi:
        mid = (lo + hi) // 2
        wrapped, w, h = wrap_and_size(mid)
        if w <= roi_width and h <= roi_height:
            found_fit = True
            best_text, best_size = wrapped, mid
            lo = mid + 1
        else:
            hi = mid - 1

    # if nothing ever fit, force a wrap at the minimum size
    if not found_fit:
        best_text, w, h = wrap_and_size(min_font_size)
        best_size = min_font_size

    if return_metrics:
        # Match persisted state to the text item's actual geometry.
        rendered_w, rendered_h = eval_metrics(best_text, best_size, vertical, include_outline=False)
        return best_text, best_size, rendered_w, rendered_h

    return best_text, best_size

    # mutable_message = text
    # font_size = init_font_size
    # # font_size = max(roi_width, roi_height)

    # while font_size > min_font_size:
    #     width, height = eval_metrics(mutable_message, font_size)
    #     if height > roi_height:
    #         font_size -= 1  # Reduce pointsize
    #         mutable_message = text  # Restore original text
    #     elif width > roi_width:
    #         columns = len(mutable_message)
    #         while columns > 0:
    #             columns -= 1
    #             if columns == 0:
    #                 break
    #             mutable_message = '\n'.join(hyphen_wrap(text, columns, break_on_hyphens=False, break_long_words=False, hyphenate_broken_words=True)) 
    #             wrapped_width, _ = eval_metrics(mutable_message, font_size)
    #             if wrapped_width <= roi_width:
    #                 break
    #         if columns < 1:
    #             font_size -= 1  # Reduce pointsize
    #             mutable_message = text  # Restore original text
    #     else:
    #         break

    # if font_size <= min_font_size:
    #     font_size = min_font_size
    #     mutable_message = text

    #     # Wrap text to fit within as much as possible
    #     # Minimize cost function: (width - roi_width)^2 + (height - roi_height)^2
    #     min_cost = 1e9
    #     min_text = text
    #     for columns in range(1, len(text)):
    #         wrapped_text = '\n'.join(hyphen_wrap(text, columns, break_on_hyphens=False, break_long_words=False, hyphenate_broken_words=True))
    #         wrapped_width, wrapped_height = eval_metrics(wrapped_text, font_size)
    #         cost = (wrapped_width - roi_width)**2 + (wrapped_height - roi_height)**2
    #         if cost < min_cost:
    #             min_cost = cost
    #             min_text = wrapped_text

    #     mutable_message = min_text

    # return mutable_message, font_size

def make_qt_text_measurer(font_family: str, bold: bool, italic: bool, underline: bool,
                          outline_width: float, letter_spacing: float, word_spacing: float,
                          return_cap_height: bool = False):
    from PySide6.QtGui import QFontMetricsF
    def measure(txt: str, font_sz: float) -> float:
        effective_family = font_family.strip() if isinstance(font_family, str) and font_family.strip() else QApplication.font().family()
        font = QFont(effective_family, font_sz)
        font.setBold(bold)
        font.setItalic(italic)
        font.setUnderline(underline)
        if letter_spacing != 0.0:
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, letter_spacing)
        if word_spacing != 0.0:
            font.setWordSpacing(word_spacing)
        fm = QFontMetricsF(font)
        w = fm.horizontalAdvance(txt)
        if outline_width > 0:
            w += 2 * outline_width
        return w

    def get_line_height(font_sz: float, line_spacing: float) -> float:
        effective_family = font_family.strip() if isinstance(font_family, str) and font_family.strip() else QApplication.font().family()
        font = QFont(effective_family, font_sz)
        font.setBold(bold)
        font.setItalic(italic)
        font.setUnderline(underline)
        fm = QFontMetricsF(font)
        lh = fm.lineSpacing() * line_spacing
        if outline_width > 0:
            lh += 2 * outline_width
        return lh

    def get_cap_height(font_sz: float) -> float:
        effective_family = font_family.strip() if isinstance(font_family, str) and font_family.strip() else QApplication.font().family()
        font = QFont(effective_family, font_sz)
        font.setBold(bold)
        font.setItalic(italic)
        font.setUnderline(underline)
        fm = QFontMetricsF(font)
        ch = fm.capHeight()
        if outline_width > 0:
            ch += 2.0 * outline_width
        return ch

    if return_cap_height:
        return measure, get_line_height, get_cap_height
    return measure, get_line_height


def make_qt_line_step_fn(font_family: str, bold: bool, italic: bool, underline: bool):
    """Return fn(font_sz, line_spacing) -> real integer line step in px.

    The drawn line step is ceil(lineSpacing * line_spacing); the outline is
    drawn around glyphs and must not inflate the distance between baselines.
    """
    from PySide6.QtGui import QFontMetricsF

    def get_line_step(font_sz: float, line_spacing: float) -> float:
        effective_family = font_family.strip() if isinstance(font_family, str) and font_family.strip() else QApplication.font().family()
        font = QFont(effective_family, font_sz)
        font.setBold(bold)
        font.setItalic(italic)
        font.setUnderline(underline)
        return float(math.ceil(QFontMetricsF(font).lineSpacing() * line_spacing))

    return get_line_step


def wrap_and_layout_block(
    blk: TextBlock,
    blk_list: List[TextBlock],
    image_rgb: Optional[np.ndarray],
    image_path: str,
    font_family: str,
    line_spacing: float,
    outline_width: float,
    bold: bool,
    italic: bool,
    underline: bool,
    alignment: Qt.AlignmentFlag,
    direction: Qt.LayoutDirection,
    max_font_size: int,
    min_font_size: int,
    target_lang_code: str,
    smart_bubble_layout_enabled: bool = False,
    is_fixed_font: bool = False,
    letter_spacing: float = 0.0,
    word_spacing: float = 0.0,
    optical_vertical_center: bool = False,
    ink_bbox_correction: bool = False,
    bubble_center_mode: str = "bbox",
) -> Tuple[str, float, float, float, Tuple[float, float, float, float], float, bool]:
    """Unified entry point for block text wrapping and layout (GUI & Batch).

    If smart_bubble_layout_enabled is True and all criteria match (unshared bubble,
    non-vertical, spaced language, valid mask), solves DP layout on the bubble mask.
    Otherwise gracefully falls back to legacy pyside_word_wrap.

    Returns:
        (rendered_text, font_size, rendered_width, rendered_height, (pos_x, pos_y, box_w, box_h), v_margin, is_smart)
    """
    bx, by, bw, bh = render_box_for_block(blk, blk_list)
    vertical = is_vertical_block(blk, target_lang_code)
    no_space = is_no_space_lang(target_lang_code)
    translation = blk.translation or ""
    manual_breaks = getattr(blk, "manual_breaks", []) or []
    if manual_breaks:
        from .manual_breaks import apply_manual_breaks_to_clean_text
        prepared_text = apply_manual_breaks_to_clean_text(translation, manual_breaks)
    else:
        prepared_text = translation

    def _run_legacy():
        rendered_text, font_size, rend_w, rend_h = pyside_word_wrap(
            prepared_text,
            font_family,
            bw,
            bh,
            line_spacing,
            outline_width,
            bold,
            italic,
            underline,
            alignment,
            direction,
            max_font_size,
            min_font_size,
            vertical,
            no_space,
            return_metrics=True,
            letter_spacing=letter_spacing,
            word_spacing=word_spacing,
        )
        if not vertical:
            v_margin = max(0.0, (bh - rend_h) / 2.0)
            item_w = bw
        else:
            v_margin = 0.0
            item_w = rend_w
        return (rendered_text, font_size, item_w, rend_h, (bx, by, item_w, bh), v_margin, False)

    if not smart_bubble_layout_enabled:
        return _run_legacy()

    if getattr(blk, "text_class", None) != "text_bubble" or getattr(blk, "bubble_xyxy", None) is None:
        return _run_legacy()

    if vertical or no_space or not translation or len(translation) <= 1:
        return _run_legacy()

    try:
        from .smart_bubble_layout import smart_bubble_layout, GLOBAL_MASK_CACHE
        from modules.bubble.recovery import recover_bubble
        from modules.detection.utils.content import get_inpaint_mask

        is_shared = _is_bubble_shared(blk, blk_list)

        crop_entry = GLOBAL_MASK_CACHE.get(image_path, blk.bubble_xyxy, blk.xyxy)
        if crop_entry is None:
            if image_rgb is None or image_rgb.size == 0:
                return _run_legacy()

            text_xyxy = tuple(int(v) for v in blk.xyxy)
            bubble_xyxy = tuple(int(v) for v in blk.bubble_xyxy)
            text_mask = get_inpaint_mask(list(text_xyxy), image_rgb)
            others = [tuple(int(v) for v in b.xyxy)
                      for b in blk_list
                      if b is not blk and tuple(int(v) for v in b.xyxy) != text_xyxy]

            res = recover_bubble(image_rgb, text_xyxy, bubble_xyxy=bubble_xyxy,
                                 text_mask=text_mask, other_texts=others)
            if res is None or res.get("interior") is None or not res["interior"].any():
                return _run_legacy()

            # For conjoined bubbles, require a successful split into its own lobe
            if is_shared and not res.get("split"):
                return _run_legacy()

            full_mask = res["interior"]
            GLOBAL_MASK_CACHE.put(image_path, blk.bubble_xyxy, blk.xyxy, full_mask)
            crop_entry = GLOBAL_MASK_CACHE.get(image_path, blk.bubble_xyxy, blk.xyxy)

        if crop_entry is None:
            return _run_legacy()

        ox, oy, cropped_mask = crop_entry
        if cropped_mask is None or not cropped_mask.any():
            return _run_legacy()

        # Fix 4.4: In smart-path, optical_vertical_center is enabled by default
        # unless CT_OPTICAL_VERTICAL_CENTER is explicitly set to "0"
        ct_opt_env = os.environ.get("CT_OPTICAL_VERTICAL_CENTER")
        if ct_opt_env is not None:
            optical_vertical_center = (ct_opt_env == "1")
        else:
            optical_vertical_center = True
        bubble_center_mode = os.environ.get("CT_BUBBLE_CENTER_MODE", bubble_center_mode)

        is_russian = bool(target_lang_code and target_lang_code.lower().startswith("ru"))
        measure_fn, get_lh_fn, get_cap_h_fn = make_qt_text_measurer(
            font_family=font_family,
            bold=bold,
            italic=italic,
            underline=underline,
            outline_width=outline_width,
            letter_spacing=letter_spacing,
            word_spacing=word_spacing,
            return_cap_height=True,
        )
        get_line_step_fn = make_qt_line_step_fn(font_family, bold, italic, underline)

        target_center = None
        if is_shared:
            # Anchor to the center of its own separated bubble lobe
            target_center = (cropped_mask.shape[1] / 2.0, cropped_mask.shape[0] / 2.0)
        elif bubble_center_mode == "centroid" and cropped_mask is not None:
            M = cv2.moments(cropped_mask.astype(np.uint8))
            if M["m00"] > 0:
                target_center = (M["m10"] / M["m00"], M["m01"] / M["m00"])
        elif bubble_center_mode == "inscribed" and cropped_mask is not None:
            dt = cv2.distanceTransform((cropped_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
            _, _, _, max_loc = cv2.minMaxLoc(dt)
            target_center = (float(max_loc[0]), float(max_loc[1]))
        elif getattr(blk, "bubble_xyxy", None) is not None:
            bx1, by1, bx2, by2 = [float(v) for v in blk.bubble_xyxy[:4]]
            target_center = ((bx1 + bx2) / 2.0 - ox, (by1 + by2) / 2.0 - oy)

        best_cand, top_candidates = smart_bubble_layout(
            text=prepared_text,
            interior_mask=cropped_mask,
            measure_fn=measure_fn,
            get_line_height_fn=get_lh_fn,
            get_cap_height_fn=get_cap_h_fn if optical_vertical_center else None,
            init_font_size=float(max_font_size),
            min_font_size=float(min_font_size),
            is_fixed_font=is_fixed_font,
            is_russian=is_russian,
            init_line_spacing=line_spacing,
            target_center=target_center,
            optical_vertical_center=optical_vertical_center,
            bubble_center_mode=bubble_center_mode,
            get_line_step_fn=get_line_step_fn,
        )

        if best_cand is None:
            return _run_legacy()

        # Fix 4.5: when the smart ladder left the strict fitting path (Step H
        # ink-strip fallback or not_fitting), verify candidates by the real Qt
        # ink against the mask and keep the least-escaping one. A fallback is
        # never accepted if a strict fallback would put less ink outside.
        verify_fallback = bool(
            getattr(best_cand, "not_fitting", False)
            or getattr(best_cand, "step_name", "").startswith("Step H")
        )
        verify_env = os.environ.get("CT_SMART_INK_VERIFY")
        if verify_env is not None and verify_env.strip() in ("0", "false", "False"):
            verify_fallback = False
        if verify_fallback and cropped_mask is not None:
            verify_pool = [best_cand]
            for c in top_candidates:
                if c is best_cand or c in verify_pool:
                    continue
                if getattr(c, "step_name", "").startswith("Step H"):
                    verify_pool.append(c)
            strict_fallback = next(
                (c for c in top_candidates
                 if not getattr(c, "step_name", "").startswith("Step H")),
                None,
            )
            if strict_fallback is not None and strict_fallback not in verify_pool:
                verify_pool.append(strict_fallback)

            effective_family_v = font_family.strip() if isinstance(font_family, str) and font_family.strip() else QApplication.font().family()

            def _cand_ink_escape(cand):
                clean = [l.rstrip() for l in cand.lines]
                if not clean:
                    return (1.0, 0, 0, 0, 0)
                widths = [measure_fn(l, cand.font_size) for l in clean]
                item_w = max(widths) * 1.03 + 8.0
                if (not is_shared and getattr(blk, "bubble_xyxy", None) is not None
                        and bubble_center_mode == "bbox"):
                    bx1v, by1v, bx2v, by2v = [float(v) for v in blk.bubble_xyxy[:4]]
                    tcx, tcy = (bx1v + bx2v) / 2.0, (by1v + by2v) / 2.0
                else:
                    tcx, tcy = ox + cand.center_x, oy + cand.center_y
                fobj = QFont(effective_family_v, cand.font_size)
                fobj.setBold(bold)
                fobj.setItalic(italic)
                fobj.setUnderline(underline)
                fmc = QFontMetricsF(fobj)
                if optical_vertical_center:
                    step_v = math.ceil(fmc.lineSpacing() * cand.line_spacing)
                    py = tcy - fmc.ascent() + fmc.capHeight() / 2.0 - ((len(clean) - 1) * step_v) / 2.0
                else:
                    real_lh_v = math.ceil(fmc.lineSpacing() * cand.line_spacing)
                    py = tcy - (len(clean) * real_lh_v) / 2.0
                px = tcx - item_w / 2.0

                from app.ui.canvas.text_item import TextBlockItem
                from PySide6.QtWidgets import QGraphicsScene
                from PySide6.QtGui import QImage, QPainter, QColor, QTextOption
                from PySide6.QtCore import QPointF
                pad_v = 40
                hc, wc = cropped_mask.shape[:2]
                wv, hv = wc + 2 * pad_v, hc + 2 * pad_v
                scene_v = QGraphicsScene(0, 0, wv, hv)
                text_v = "\n".join(clean)
                ti_v = TextBlockItem(
                    text=text_v,
                    font_family=font_family,
                    font_size=cand.font_size,
                    render_color=QColor("#000000"),
                    alignment=alignment,
                    line_spacing=cand.line_spacing,
                    outline_color=QColor("#FFFFFF") if outline_width > 0 else None,
                    outline_width=outline_width,
                    bold=bold,
                    italic=italic,
                    underline=underline,
                    direction=direction,
                )
                ti_v.document().setDocumentMargin(0.0)
                opt_v = ti_v.document().defaultTextOption()
                opt_v.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
                ti_v.document().setDefaultTextOption(opt_v)
                ti_v.set_plain_text(text_v)
                ti_v.setTextWidth(item_w)
                ti_v.setPos(QPointF(px - ox + pad_v, py - oy + pad_v))
                scene_v.addItem(ti_v)
                qiv = QImage(wv, hv, QImage.Format.Format_ARGB32_Premultiplied)
                qiv.fill(Qt.GlobalColor.transparent)
                qpv = QPainter(qiv)
                qpv.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                scene_v.render(qpv)
                qpv.end()
                arrv = np.frombuffer(qiv.bits(), np.uint8).reshape((hv, wv, 4))
                alpha_v = arrv[:, :, 3] > 25
                if not alpha_v.any():
                    return (1.0, 0, 0, 0, 0)
                mask_v = np.zeros((hv, wv), dtype=bool)
                mask_v[pad_v:pad_v + hc, pad_v:pad_v + wc] = cropped_mask > 0
                ys_v, xs_v = np.where(alpha_v)
                outside_v = ~mask_v[ys_v, xs_v]
                frac = float(outside_v.sum()) / float(len(xs_v))
                # Directional depths against the contour, not the bbox: for an
                # escaping pixel compare against the mask span on its own row
                # (horizontal) or column (vertical).
                row_has = mask_v.any(axis=1)
                col_has = mask_v.any(axis=0)
                mx1 = np.where(row_has, mask_v.argmax(axis=1), -1)
                mx2 = np.where(row_has, wv - 1 - np.fliplr(mask_v).argmax(axis=1), -1)
                my1 = np.where(col_has, mask_v.argmax(axis=0), -1)
                my2 = np.where(col_has, hv - 1 - np.flipud(mask_v).argmax(axis=0), -1)
                ox_v, oy_v = xs_v[outside_v], ys_v[outside_v]
                left = right = top = bottom = 0
                if len(ox_v):
                    l_valid = (mx1[oy_v] >= 0) & (ox_v < mx1[oy_v])
                    r_valid = (mx2[oy_v] >= 0) & (ox_v > mx2[oy_v])
                    t_valid = (my1[ox_v] >= 0) & (oy_v < my1[ox_v])
                    b_valid = (my2[ox_v] >= 0) & (oy_v > my2[ox_v])
                    if l_valid.any():
                        left = int((mx1[oy_v][l_valid] - ox_v[l_valid]).max())
                    if r_valid.any():
                        right = int((ox_v[r_valid] - mx2[oy_v][r_valid]).max())
                    if t_valid.any():
                        top = int((my1[ox_v][t_valid] - oy_v[t_valid]).max())
                    if b_valid.any():
                        bottom = int((oy_v[b_valid] - my2[ox_v][b_valid]).max())
                return (frac, left, right, top, bottom)

            scored = [(_cand_ink_escape(c), c) for c in verify_pool]
            scored.sort(key=lambda t: (t[0][0], max(t[0][1:]), t[1].total_score))
            best_esc, verified = scored[0]
            best_cand = verified
            if best_esc[0] > 1e-3 or max(best_esc[1:]) > 2:
                best_cand.not_fitting = True
                best_cand.failure_reason = (
                    f"real ink escapes after {len(scored)} candidates: "
                    f"outside={best_esc[0]:.4f} "
                    f"L{best_esc[1]}/R{best_esc[2]}/T{best_esc[3]}/B{best_esc[4]}px"
                )
            else:
                best_cand.not_fitting = False
                best_cand.failure_reason = ""
            blk._ink_verify = {
                "candidates": len(scored),
                "outside": round(best_esc[0], 4),
                "depths": list(best_esc[1:]),
            }

        rendered_text = best_cand.to_rendered_text()
        chosen_font_size = best_cand.font_size
        chosen_line_spacing = best_cand.line_spacing

        # Fix 4.6: Clean trailing whitespace from lines before measuring width
        clean_lines = [l.rstrip() for l in best_cand.lines]
        line_widths = [measure_fn(l, chosen_font_size) for l in clean_lines]
        max_line_w = max(line_widths) if line_widths else bw
        lh = get_lh_fn(chosen_font_size, chosen_line_spacing)
        total_h = len(clean_lines) * lh

        cx_full = ox + best_cand.center_x
        cy_full = oy + best_cand.center_y

        # Target center anchoring: strictly to bubble_xyxy if not shared
        if not is_shared and getattr(blk, "bubble_xyxy", None) is not None and bubble_center_mode == "bbox":
            bx1, by1, bx2, by2 = [float(v) for v in blk.bubble_xyxy[:4]]
            target_cx = (bx1 + bx2) / 2.0
            target_cy = (by1 + by2) / 2.0
        else:
            target_cx = cx_full
            target_cy = cy_full

        item_width = max_line_w * 1.03 + 8.0
        pos_x = target_cx - item_width / 2.0

        effective_family = font_family.strip() if isinstance(font_family, str) and font_family.strip() else QApplication.font().family()
        font_obj = QFont(effective_family, chosen_font_size)
        font_obj.setBold(bold)
        font_obj.setItalic(italic)
        font_obj.setUnderline(underline)
        fm = QFontMetricsF(font_obj)

        if optical_vertical_center:
            # Stage D.1 / Fix 4.4: Optical vertical center
            # Center of the block = midpoint between top cap-height of line 0
            # and baseline of last line, without empty descent and ascent.
            cap_h = fm.capHeight()
            ascent = fm.ascent()
            line_step = math.ceil(fm.lineSpacing() * chosen_line_spacing)
            n_lines = len(clean_lines)
            pos_y = target_cy - ascent + cap_h / 2.0 - ((n_lines - 1) * line_step) / 2.0
            rend_h_box = cap_h + (n_lines - 1) * line_step
        else:
            # Fix 4.2: Use exact Qt integer line height when optical center is OFF
            real_lh = math.ceil(fm.lineSpacing() * chosen_line_spacing)
            total_real_h = len(clean_lines) * real_lh
            pos_y = target_cy - total_real_h / 2.0
            rend_h_box = total_real_h

        ink_bbox_correction = bool(
            ink_bbox_correction or os.environ.get("CT_INK_BBOX_CORRECTION") == "1"
        )
        if ink_bbox_correction:
            from app.ui.canvas.text_item import TextBlockItem
            from PySide6.QtWidgets import QGraphicsScene
            from PySide6.QtGui import QImage, QPainter, QColor, QTextOption
            from PySide6.QtCore import QPointF
            bw_m = int(round(item_width)) + 40
            bh_m = int(round(rend_h_box)) + 60
            sc = QGraphicsScene(0, 0, bw_m, bh_m)
            ti = TextBlockItem(
                text=rendered_text,
                font_family=font_family,
                font_size=chosen_font_size,
                render_color=QColor("#000000"),
                alignment=alignment,
                line_spacing=chosen_line_spacing,
                outline_color=QColor("#FFFFFF") if outline_width > 0 else None,
                outline_width=outline_width,
                bold=bold,
                italic=italic,
                underline=underline,
                direction=direction,
            )
            ti.document().setDocumentMargin(0.0)
            opt_d = ti.document().defaultTextOption()
            opt_d.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
            ti.document().setDefaultTextOption(opt_d)
            ti.set_plain_text(rendered_text)
            ti.setTextWidth(item_width)
            ti.setPos(QPointF(20, 20))
            sc.addItem(ti)
            qi = QImage(bw_m, bh_m, QImage.Format.Format_ARGB32_Premultiplied)
            qi.fill(Qt.GlobalColor.transparent)
            qp = QPainter(qi)
            qp.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            sc.render(qp)
            qp.end()
            arr_ti = np.frombuffer(qi.bits(), np.uint8).reshape((bh_m, bw_m, 4))
            ys_ti, _ = np.where(arr_ti[:, :, 3] > 25)
            if len(ys_ti) > 0:
                local_ink_cy = (ys_ti.min() + ys_ti.max()) / 2.0
                offset_from_pos = local_ink_cy - 20.0
                corrected_pos_y = target_cy - offset_from_pos
                pos_y = corrected_pos_y

        if image_rgb is not None:
            img_h, img_w = image_rgb.shape[:2]
            # Ensure text box stays strictly within image boundaries with margin
            if pos_x + item_width > img_w - 4.0:
                pos_x = max(4.0, float(img_w) - item_width - 4.0)
            if pos_x < 4.0:
                pos_x = 4.0
            if pos_y + rend_h_box > img_h - 4.0:
                pos_y = max(4.0, float(img_h) - rend_h_box - 4.0)
            if pos_y < 4.0:
                pos_y = 4.0

        blk._render_layout_info = {
            "is_smart": True,
            "position": (pos_x, pos_y),
            "width": item_width,
            "height": rend_h_box,
            "v_margin": 0.0,
            "font_size": chosen_font_size,
            "line_spacing": chosen_line_spacing,
            "step_name": getattr(best_cand, "step_name", ""),
            "not_fitting": bool(getattr(best_cand, "not_fitting", False)),
            "failure_reason": getattr(best_cand, "failure_reason", ""),
            "line_avail": [round(float(i.get("avail_width", 0.0)), 1) for i in best_cand.lines_info],
        }
        if getattr(best_cand, "not_fitting", False):
            logger.warning(
                "smart layout not fitting: page=%s block=%s bubble=%s mask=%sx%s "
                "font=%.1f lines=%d avail=%s text=%r reason=%s",
                image_path, tuple(int(v) for v in blk.xyxy),
                tuple(int(v) for v in blk.bubble_xyxy),
                cropped_mask.shape[1], cropped_mask.shape[0],
                chosen_font_size, len(clean_lines),
                blk._render_layout_info["line_avail"],
                rendered_text.replace("\n", " / "),
                blk._render_layout_info["failure_reason"],
            )
        elif getattr(best_cand, "step_name", "").startswith("Step H"):
            logger.info(
                "smart layout fallback accepted: page=%s block=%s step=%s font=%.1f lines=%d "
                "avail=%s text=%r",
                image_path, tuple(int(v) for v in blk.xyxy),
                best_cand.step_name, chosen_font_size, len(clean_lines),
                blk._render_layout_info["line_avail"],
                rendered_text.replace("\n", " / "),
            )
        return (
            rendered_text,
            chosen_font_size,
            item_width,
            rend_h_box,
            (pos_x, pos_y, item_width, rend_h_box),
            0.0,
            True
        )
    except Exception as e:
        logger.warning("smart_bubble_layout failed: %s, falling back to legacy", e, exc_info=True)
        return _run_legacy()


def dump_layout_fixture(
    image_rgb: np.ndarray,
    image_path: str,
    blk_list: List[TextBlock],
    font_family: str,
    line_spacing: float,
    outline_width: float,
    bold: bool,
    italic: bool,
    underline: bool,
    alignment: Qt.AlignmentFlag,
    direction: Qt.LayoutDirection,
    init_font_size: int,
    min_font_size: int,
    letter_spacing: float = 0.0,
    word_spacing: float = 0.0,
    is_fixed_font: bool = False,
    target_lang_code: str = "ru",
) -> str:
    """Save layout debug fixture (page.png, blocks.json) to scratch/fixtures/<page_name>/."""
    import json
    import cv2
    bname = os.path.splitext(os.path.basename(image_path))[0] if image_path else "page_fixture"
    if not bname.strip():
        bname = "page_fixture"
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    fixture_dir = os.path.join(project_root, "scratch", "fixtures", bname)
    os.makedirs(fixture_dir, exist_ok=True)

    # 1. Save page.png
    png_path = os.path.join(fixture_dir, "page.png")
    cv2.imwrite(png_path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))

    # 2. Save blocks.json
    blocks_meta = []
    for idx, blk in enumerate(blk_list):
        blocks_meta.append({
            "index": idx,
            "xyxy": [int(v) for v in blk.xyxy] if blk.xyxy is not None else None,
            "bubble_xyxy": [int(v) for v in blk.bubble_xyxy] if getattr(blk, "bubble_xyxy", None) is not None else None,
            "text_class": getattr(blk, "text_class", "text_free"),
            "translation": getattr(blk, "translation", ""),
            "source_text": getattr(blk, "text", ""),
            "font_family": font_family,
            "font_size": getattr(blk, "font_size", init_font_size),
            "line_spacing": float(getattr(blk, "line_spacing", line_spacing) or line_spacing),
            "outline": outline_width > 0,
            "outline_width": float(getattr(blk, "outline_width", outline_width) or outline_width),
            "outline_color": getattr(blk, "outline_color", "#FFFFFF"),
            "letter_spacing": float(letter_spacing),
            "word_spacing": float(word_spacing),
            "is_fixed_font": is_fixed_font,
            "min_font_size": int(min_font_size),
            "max_font_size": int(init_font_size),
            "target_lang_code": target_lang_code,
            "alignment": int(alignment.value) if hasattr(alignment, "value") else str(alignment),
            "bold": bool(bold),
            "italic": bool(italic),
            "underline": bool(underline),
            "angle": getattr(blk, "angle", 0),
        })

    json_path = os.path.join(fixture_dir, "blocks.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(blocks_meta, f, indent=2, ensure_ascii=False)

    logger.info("[CT_DUMP_LAYOUT_FIXTURE] Saved fixture to: %s", fixture_dir)
    return fixture_dir


def manual_wrap(
    main_page, 
    blk_list: List[TextBlock], 
    image_path: str,
    font_family: str, 
    line_spacing: float, 
    outline_width: float, 
    bold: bool, 
    italic: bool, 
    underline: bool, 
    alignment: Qt.AlignmentFlag, 
    direction: Qt.LayoutDirection, 
    init_font_size: int = 40, 
    min_font_size: int = 10,
    letter_spacing: float = 0.0,
    word_spacing: float = 0.0,
    image_rgb: Optional[np.ndarray] = None,
    smart_bubble_layout: bool = False,
    is_fixed_font: bool = False,
):
    target_lang = main_page.lang_mapping.get(main_page.t_combo.currentText(), None)
    trg_lng_cd = get_language_code(target_lang)

    # Load image from disk if not provided and path exists
    if image_rgb is None and image_path and os.path.exists(image_path):
        try:
            import imkit as imk
            image_rgb = imk.read_image(image_path)
        except Exception:
            image_rgb = None

    # Hidden fixture dump if enabled
    if smart_bubble_layout and os.environ.get("CT_DUMP_LAYOUT_FIXTURE") == "1" and image_rgb is not None:
        try:
            dump_layout_fixture(
                image_rgb=image_rgb,
                image_path=image_path,
                blk_list=blk_list,
                font_family=font_family,
                line_spacing=line_spacing,
                outline_width=outline_width,
                bold=bold,
                italic=italic,
                underline=underline,
                alignment=alignment,
                direction=direction,
                init_font_size=init_font_size,
                min_font_size=min_font_size,
                letter_spacing=letter_spacing,
                word_spacing=word_spacing,
                is_fixed_font=is_fixed_font,
                target_lang_code=trg_lng_cd,
            )
        except Exception as e:
            logger.warning("Failed to dump layout fixture: %s", e, exc_info=True)

    for blk in blk_list:
        translation = blk.translation
        if not translation or len(translation) == 1:
            continue

        rendered_text, font_size, rend_w, rend_h, r_box, v_margin, is_smart = wrap_and_layout_block(
            blk=blk,
            blk_list=blk_list,
            image_rgb=image_rgb,
            image_path=image_path,
            font_family=font_family,
            line_spacing=line_spacing,
            outline_width=outline_width,
            bold=bold,
            italic=italic,
            underline=underline,
            alignment=alignment,
            direction=direction,
            max_font_size=init_font_size,
            min_font_size=min_font_size,
            target_lang_code=trg_lng_cd,
            smart_bubble_layout_enabled=smart_bubble_layout,
            is_fixed_font=is_fixed_font,
            letter_spacing=letter_spacing,
            word_spacing=word_spacing,
        )

        curr_info = getattr(blk, "_render_layout_info", None) or {}
        blk._render_layout_info = {
            "is_smart": is_smart,
            "position": (r_box[0], r_box[1]),
            "width": rend_w,
            "height": rend_h,
            "v_margin": v_margin,
            "font_size": font_size,
            "line_spacing": curr_info.get("line_spacing", line_spacing),
        }

        main_page.blk_rendered.emit(rendered_text, font_size, blk, image_path)



        
