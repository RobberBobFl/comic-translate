import logging
import uuid
from typing import List, Tuple
import numpy as np
import copy
from PIL import Image, ImageDraw
from collections import defaultdict, deque
from ..detection.utils.text_lines import group_items_into_lines
from modules.detection.utils.geometry import does_rectangle_fit, is_mostly_contained
from modules.utils.language_utils import is_no_space_lang

logger = logging.getLogger(__name__)


def ensure_block_id(blk: "TextBlock") -> str:
    """Return the stable persistent id of a block, creating one if missing.

    The id is stored on the block (and thus serialized into the project file
    via ``__dict__``), so it survives save/load and stays stable across
    re-detection and re-translation. Legacy blocks that were created before
    this field existed get a freshly generated UUID exactly once.
    """
    existing = getattr(blk, "block_id", None)
    if not existing:
        existing = uuid.uuid4().hex
        blk.block_id = existing
    return existing


class TextBlock(object):
    """
    Object that stores a block of text. Optionally stores the list of lines
    """
    def __init__(self, 
                 text_bbox: np.ndarray = None,
                 bubble_bbox: np.ndarray = None,
                 text_class: str = "",
                 lines: List = None,
                 text_segm_points: np.ndarray = None, 
                 angle = 0,
                 text: str = "",
                 texts: List[str] = None,
                 skipped_small_texts: List[dict] = None,
                 translation: str = "",
                 line_spacing = 1,
                 alignment: str = '',
                 source_lang: str = "",
                 target_lang: str = "",
                 script: str = "",
                 min_font_size: int = 0,
                 max_font_size: int = 0,
                 font_color: str|tuple = (),
                 direction: str = "",
                 **kwargs) -> None:
        
        self.xyxy = text_bbox
        self.segm_pts = text_segm_points
        self.bubble_xyxy = bubble_bbox
        self.text_class = text_class
        self.angle = angle
        self.tr_origin_point = ()
 
        self.lines = lines
        self.texts = texts if texts is not None else []
        self.skipped_small_texts = skipped_small_texts if skipped_small_texts is not None else []
        self.text = ' '.join(self.texts) if self.texts else text
        self.translation = translation

        self.line_spacing = line_spacing
        self.alignment = alignment
        
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.script = script

        # Stable persistent identifier for translation memory. Generated once
        # via ``ensure_block_id`` if absent; serialized with the block.
        self.block_id = kwargs.get("block_id")

        self.min_font_size = min_font_size
        self.max_font_size = max_font_size
        self.font_color = font_color
        self.direction = direction

        # Manual hyphenation breaks: list of dicts:
        # [{"word": "переводчик", "clean_offset": 12, "break_offset": 4}]
        self.manual_breaks = copy.deepcopy(kwargs.get('manual_breaks', []))

        # True for blocks the user created or edited manually (e.g. by drawing
        # a box or resizing). Detection must preserve these instead of
        # overwriting them, so a manual merge of cross-page bubbles is not
        # discarded when detection runs again.
        self.manual = bool(kwargs.get('manual', False))

    @property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy
        return np.array([x1, y1, x2-x1, y2-y1]).astype(np.int32)

    @property
    def center(self) -> np.ndarray:
        xyxy = np.array(self.xyxy)
        return (xyxy[:2] + xyxy[2:]) / 2
    
    @property
    def source_lang_direction(self):
        if self.direction == 'vertical':
            return 'ver_rtl'
        else:
            return 'hor_ltr'
    
    def deep_copy(self):
        """
        Create a deep copy of this TextBlock instance.
        
        Returns:
            TextBlock: A new TextBlock instance with copied data
        """
        # Create a new TextBlock with copied numpy arrays and other data
        new_block = TextBlock()
        
        # Copy numpy arrays properly
        new_block.xyxy = self.xyxy.copy() if isinstance(self.xyxy, np.ndarray) else copy.deepcopy(self.xyxy)
        new_block.segm_pts = self.segm_pts.copy() if isinstance(self.segm_pts, np.ndarray) else copy.deepcopy(self.segm_pts)
        new_block.bubble_xyxy = self.bubble_xyxy.copy() if isinstance(self.bubble_xyxy, np.ndarray) else copy.deepcopy(self.bubble_xyxy)
        
        # Copy simple attributes
        new_block.text_class = self.text_class
        new_block.angle = self.angle
        new_block.tr_origin_point = copy.deepcopy(self.tr_origin_point)
        new_block.lines = copy.deepcopy(self.lines)
        new_block.texts = copy.deepcopy(self.texts)
        new_block.skipped_small_texts = copy.deepcopy(self.skipped_small_texts)
        new_block.text = self.text
        new_block.translation = self.translation
        new_block.line_spacing = self.line_spacing
        new_block.alignment = self.alignment
        new_block.source_lang = self.source_lang
        new_block.target_lang = self.target_lang
        new_block.script = self.script
        new_block.block_id = self.block_id
        new_block.min_font_size = self.min_font_size
        new_block.max_font_size = self.max_font_size
        new_block.font_color = self.font_color
        new_block.direction = self.direction
        new_block.manual = self.manual
        new_block.manual_breaks = copy.deepcopy(getattr(self, 'manual_breaks', []))
        
        return new_block

def sort_blk_list(blk_list: List[TextBlock], right_to_left=None) -> List[TextBlock]:
    # Sort blk_list using detected block direction when available.
    sorted_blk_list = []
    for blk in sorted(blk_list, key=lambda blk: blk.center[1]):
        for i, sorted_blk in enumerate(sorted_blk_list):
            if blk.center[1] > sorted_blk.xyxy[3]:
                continue
            if blk.center[1] < sorted_blk.xyxy[1]:
                sorted_blk_list.insert(i + 1, blk)
                break

            # y center of blk inside sorted_blk so sort by x instead
            pair_is_vertical = blk.direction == 'vertical' or sorted_blk.direction == 'vertical'
            pair_right_to_left = bool(right_to_left) if pair_is_vertical else False
            if pair_right_to_left and blk.center[0] > sorted_blk.center[0]:
                sorted_blk_list.insert(i, blk)
                break
            if not pair_right_to_left and blk.center[0] < sorted_blk.center[0]:
                sorted_blk_list.insert(i, blk)
                break
        else:
            sorted_blk_list.append(blk)
    return sorted_blk_list

def sort_textblock_rectangles(
    coords_text_list: List[Tuple[Tuple[int, int, int, int], str]],
    direction: str = 'ver_rtl',
    band_ratio: float = 0.5,
) -> List[Tuple[Tuple[int, int, int, int], str]]:
    """
    Sort a list of (bbox, text) tuples into reading order using the
    shared grouping code in `group_items_into_lines`.

    This function now delegates line/column grouping to the detection
    utility which uses an adaptive band based on median box size and a
    `band_ratio` multiplier (instead of a fixed pixel threshold).

    Args:
        coords_text_list: list of (bbox, text) where bbox is (x1,y1,x2,y2)
        direction: reading direction (same semantics as group_items_into_lines)
        band_ratio: multiplier for the adaptive band used to group items

    Returns:
        flattened list of (bbox, text) in reading order
    """
    if not coords_text_list:
        return []

    # Build list of bbox items and a mapping to preserve original texts
    bboxes = []
    mapping = defaultdict(deque)  # bbox_tuple -> deque of texts (preserve duplicates)
    for bbox, text in coords_text_list:
        bbox_t = tuple(int(v) for v in bbox)
        bboxes.append(bbox_t)
        mapping[bbox_t].append(text)

    # Use the canonical grouping implementation
    lines = group_items_into_lines(bboxes, direction=direction, band_ratio=band_ratio)

    # Flatten using the mapping to reattach texts in the original multiplicity/order
    out = []
    for line in lines:
        for bbox in line:
            bbox_t = tuple(int(v) for v in bbox)
            if mapping[bbox_t]:
                text = mapping[bbox_t].popleft()
            else:
                text = ''
            out.append((bbox_t, text))

    return out

def visualize_textblocks(canvas, blk_list: List[TextBlock]):
    """Visualize text blocks using PIL."""
    # Convert numpy array to PIL Image
    if isinstance(canvas, np.ndarray):
        if canvas.dtype != np.uint8:
            canvas = canvas.astype(np.uint8)
        if len(canvas.shape) == 3:
            pil_image = Image.fromarray(canvas)
        else:
            pil_image = Image.fromarray(canvas, mode='L').convert('RGB')
    else:
        pil_image = canvas
    
    draw = ImageDraw.Draw(pil_image)
    lw = max(round(sum(canvas.shape) / 2 * 0.003), 2)  # line width
    
    for i, blk in enumerate(blk_list):
        bx1, by1, bx2, by2 = blk.xyxy
        # Draw rectangle
        draw.rectangle([bx1, by1, bx2, by2], outline=(127, 255, 127), width=lw)
        
        # Draw line numbers and polygons (simplified)
        for j, line in enumerate(blk.lines):
            if len(line) > 0:
                arr = np.asarray(line)
                if arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] == 2:
                    points = [tuple(map(int, point)) for point in arr[:4]]
                    draw.text(points[0], str(j), fill=(255, 127, 0))
                    for k in range(len(points)):
                        draw.line([points[k], points[(k + 1) % len(points)]], fill=(0, 127, 255), width=2)
                elif arr.size >= 4:
                    x1, y1, x2, y2 = [int(v) for v in arr.reshape(-1)[:4]]
                    draw.text((x1, y1), str(j), fill=(255, 127, 0))
                    draw.rectangle([x1, y1, x2, y2], outline=(0, 127, 255), width=2)
        
        # Draw block index
        draw.text((bx1, by1 + lw), str(i), fill=(255, 127, 127))
    
    # Convert back to numpy array
    return np.array(pil_image)

def visualize_speech_bubbles(canvas, blk_list: List[TextBlock]):
    """Visualize speech bubbles using PIL."""
    # Convert numpy array to PIL Image
    if isinstance(canvas, np.ndarray):
        if canvas.dtype != np.uint8:
            canvas = canvas.astype(np.uint8)
        if len(canvas.shape) == 3:
            pil_image = Image.fromarray(canvas)
        else:
            pil_image = Image.fromarray(canvas, mode='L').convert('RGB')
    else:
        pil_image = canvas
    
    draw = ImageDraw.Draw(pil_image)
    lw = max(round(sum(canvas.shape) / 2 * 0.003), 2)  # line width

    # Define a color for each class
    class_colors = {
        'text_free': (255, 0, 0),   # Red color for text_free
        'text_bubble': (0, 255, 0),   # Green color for text_bubble
    }

    for blk in blk_list:
        if blk.bubble_xyxy is not None:
            bx1, by1, bx2, by2 = blk.bubble_xyxy

            # Select the color for the current class
            color = class_colors.get(blk.text_class, (127, 255, 127))  # Default color if class not found

            # Draw the bounding box with the selected color
            draw.rectangle([bx1, by1, bx2, by2], outline=color, width=lw)

    # Convert back to numpy array
    return np.array(pil_image)

def adjust_text_line_coordinates(coords, width_expansion_percentage: int, height_expansion_percentage: int, img: np.ndarray):
    top_left_x, top_left_y, bottom_right_x, bottom_right_y = coords
    im_h, im_w, _ = img.shape
    
    # Calculate width, height, and respective expansion offsets
    width = bottom_right_x - top_left_x
    height = bottom_right_y - top_left_y
    width_expansion_offset = int(((width * width_expansion_percentage) / 100) / 2)
    height_expansion_offset = int(((height * height_expansion_percentage) / 100) / 2)

    # Define the rectangle origin points (bottom left, top right) with expansion/contraction
    new_x1 = max(top_left_x - width_expansion_offset, 0)
    new_y1 = max(top_left_y - height_expansion_offset, 0)
    new_x2 = min(bottom_right_x + width_expansion_offset, im_w)
    new_y2 = min(bottom_right_y + height_expansion_offset, im_h)

    return new_x1, new_y1, new_x2, new_y2

def adjust_blks_size(blk_list: List[TextBlock], img: np.ndarray, w_expan: int = 0, h_expan: int = 0):
    for blk in blk_list:
        coords = blk.xyxy
        expanded_coords = adjust_text_line_coordinates(coords, w_expan, h_expan, img)
        blk.xyxy[:] = expanded_coords

def lists_to_blk_list(blk_list: list[TextBlock], texts_bboxes: list, texts_string: list):  
    group = list(zip(texts_bboxes, texts_string))  
    assigned = set()  # Track which OCR entries have been claimed by a block

    logger.debug("[lists_to_blk_list] %d blocks, %d ocr_entries", len(blk_list), len(group))
    for i, (bbox, text) in enumerate(group):
        logger.debug("  ocr[%d] bbox=%s text=%r", i, [int(v) for v in bbox], text[:60])
    for i, blk in enumerate(blk_list):
        logger.debug("  block[%d] xyxy=%s bubble=%s class=%s",
                      i, [int(v) for v in blk.xyxy],
                      [int(v) for v in blk.bubble_xyxy] if blk.bubble_xyxy is not None else None,
                      blk.text_class)

    for blk in blk_list:
        # Prefer bubble bbox for text_bubble blocks (fix 4)
        blk_box = (list(blk.bubble_xyxy) if blk.text_class == 'text_bubble'
                   and blk.bubble_xyxy is not None else list(blk.xyxy))

        # Collect candidates: (index, line, text, is_fully_contained, overlap_ratio)
        candidates = []
        for idx, (line, text) in enumerate(group):
            if idx in assigned:
                continue
            if does_rectangle_fit(blk_box, line):
                candidates.append((idx, line, text, True, 1.0))
            elif is_mostly_contained(blk_box, line, 0.8):  # fix 3: raised from 0.5
                # Compute actual containment ratio for ranking
                ix1, iy1, ix2, iy2 = line
                bx1, by1, bx2, by2 = blk_box
                inner_area = (ix2 - ix1) * (iy2 - iy1)
                inter_area = (max(0, min(ix2, bx2) - max(ix1, bx1))
                              * max(0, min(iy2, by2) - max(iy1, by1)))
                ratio = inter_area / inner_area if inner_area > 0 else 0
                candidates.append((idx, line, text, False, ratio))

        logger.debug("  block %s: %d candidates (assigned so far: %s)",
                      [int(v) for v in blk.xyxy], len(candidates), sorted(assigned))

        # Sort: full containment first, then by overlap ratio descending
        candidates.sort(key=lambda c: (c[3], c[4]), reverse=True)

        # Take all candidates and mark them as assigned
        blk_entries = []
        for idx, line, text, is_full, ratio in candidates:
            assigned.add(idx)
            blk_entries.append((line, text))
            logger.debug("    -> assigned ocr[%d] bbox=%s text=%r (full=%s ratio=%.2f)",
                          idx, [int(v) for v in line], text[:40], is_full, ratio)

        # Sort and join text entries
        sorted_entries = sort_textblock_rectangles(blk_entries, blk.source_lang_direction)
        
        if is_no_space_lang(blk.source_lang):
            blk.text = ''.join(text for bbox, text in sorted_entries)
        else:
            blk.text = ' '.join(text for bbox, text in sorted_entries)

        logger.debug("[lists_to_blk_list] block xyxy=%s final_text=%r",
                      [int(v) for v in blk.xyxy], blk.text[:80])

    return blk_list

