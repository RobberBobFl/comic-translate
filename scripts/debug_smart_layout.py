#!/usr/bin/env python3
"""Debug script to inspect and visualize Smart Bubble Layout on real, synthetic, or fixture pages.

Supports:
1. --fixture <path>: Non-GUI headless analysis of a dumped fixture (page.png + blocks.json).
2. --image / --text: Ad-hoc single test run.

Outputs visual artifacts to scratch/smart_layout_debug/ or the fixture folder, and prints metrics:
- repr(blk.translation)
- Layout tokens & punctuation analysis
- Ladder step applied
- Font size (Smart vs Legacy)
- 4-way margins/gaps to mask boundary (top, bottom, left, right)
- Center offset from mask center
- Line count & hyphens count
- Overflow flag
"""
import argparse
import json
import math
import os
import re
import sys
import cv2
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QFontMetricsF
from PySide6.QtCore import Qt

from modules.rendering.smart_bubble_layout import (
    smart_bubble_layout,
    prepare_tokens_with_glue,
    get_mask_profile,
    compute_line_bounds,
)
from modules.rendering.render import (
    make_qt_text_measurer,
    pyside_word_wrap,
    render_box_for_block,
    is_vertical_block,
    is_no_space_lang,
    wrap_and_layout_block,
)
from modules.utils.textblock import TextBlock
import modules.bubble.recovery as br
from modules.detection.utils.content import get_inpaint_mask
from app.ui.canvas.save_renderer import ImageSaveRenderer
from app.ui.canvas.text_item import TextBlockItem
from app.ui.canvas.text.text_item_properties import set_center_v_margin
from PySide6.QtGui import QColor, QTextOption
from PySide6.QtCore import QPointF


def render_fixture_page(fixture_dir: str, rgb: np.ndarray, blocks_data: list, is_smart: bool) -> np.ndarray:
    """Render full page using real Qt offscreen (ImageSaveRenderer) with TextBlockItem."""
    renderer = ImageSaveRenderer(rgb)
    tb_objects = []
    for b in blocks_data:
        tb = TextBlock(
            text_bbox=b.get("xyxy") or [0, 0, 10, 10],
            bubble_bbox=b.get("bubble_xyxy"),
            text_class=b.get("text_class", "text_bubble"),
        )
        tb.translation = b.get("translation", "")
        tb_objects.append(tb)

    for b, tb in zip(blocks_data, tb_objects):
        translation = b.get("translation", "")
        if not translation or len(translation.strip()) <= 1:
            continue

        font_family = b.get("font_family", "NM Shonen 2")
        font_size = b.get("font_size", 16)
        line_spacing = float(b.get("line_spacing", 1.0))
        outline_width = float(b.get("outline_width", 1.4))
        is_fixed = bool(b.get("is_fixed_font", True))
        min_font = int(b.get("min_font_size", 16))
        max_font = int(b.get("max_font_size", 16))
        target_lang = b.get("target_lang_code", "ru")

        rendered_text, chosen_font, rend_w, rend_h, r_box, v_margin, used_smart = wrap_and_layout_block(
            blk=tb,
            blk_list=tb_objects,
            image_rgb=rgb,
            image_path=os.path.join(fixture_dir, "page.png"),
            font_family=font_family,
            line_spacing=line_spacing,
            outline_width=outline_width,
            bold=False,
            italic=False,
            underline=False,
            alignment=Qt.AlignmentFlag.AlignCenter,
            direction=Qt.LayoutDirection.LeftToRight,
            max_font_size=max_font,
            min_font_size=min_font,
            target_lang_code=target_lang,
            smart_bubble_layout_enabled=is_smart,
            is_fixed_font=is_fixed,
        )

        pos_x, pos_y = r_box[0], r_box[1]

        item = TextBlockItem(
            text=rendered_text,
            font_family=font_family,
            font_size=chosen_font,
            render_color=QColor("#000000"),
            alignment=Qt.AlignmentFlag.AlignCenter,
            line_spacing=line_spacing,
            outline_color=QColor("#FFFFFF") if outline_width > 0 else None,
            outline_width=outline_width,
            direction=Qt.LayoutDirection.LeftToRight,
        )
        item.set_text(rendered_text, rend_w)
        item.setPos(QPointF(pos_x, pos_y))
        if v_margin > 0:
            set_center_v_margin(item.document(), v_margin)
        if used_smart:
            item._is_smart_layout = True
            opt = item.document().defaultTextOption()
            opt.setWrapMode(QTextOption.WrapMode.NoWrap)
            item.document().setDefaultTextOption(opt)
            item.document().setDocumentMargin(0.0)
        item.update()
        renderer.scene.addItem(item)

    return renderer.render_to_image()


def _calculate_4way_gaps(
    mask: np.ndarray,
    row_intervals: dict,
    lines: list[str],
    font_size: float,
    line_spacing: float,
    cx: float,
    cy: float,
    measure_fn,
    get_lh_fn,
) -> tuple[float, float, float, float]:
    """Calculate min gaps to mask boundary on all 4 sides: (gap_top, gap_bottom, gap_left, gap_right)."""
    lh = get_lh_fn(font_size, line_spacing)
    total_h = len(lines) * lh
    y_start = cy - total_h / 2.0
    y_end = y_start + total_h

    # Top & bottom gaps relative to non-zero mask bounds
    ys = np.where(mask > 0)[0]
    if len(ys) == 0:
        return 0.0, 0.0, 0.0, 0.0
    mask_y_top = float(ys.min())
    mask_y_bottom = float(ys.max())

    gap_top = y_start - mask_y_top
    gap_bottom = mask_y_bottom - y_end

    # Left & right gaps across all lines
    gap_left = float("inf")
    gap_right = float("inf")

    for i, line in enumerate(lines):
        line_w = measure_fn(line, font_size)
        y_top = y_start + i * lh
        y_bottom = y_top + lh
        xl, xr = compute_line_bounds(row_intervals, y_top, y_bottom)
        line_left = cx - line_w / 2.0
        line_right = cx + line_w / 2.0

        gap_left = min(gap_left, line_left - xl)
        gap_right = min(gap_right, xr - line_right)

    if math.isinf(gap_left):
        gap_left = 0.0
    if math.isinf(gap_right):
        gap_right = 0.0

    return gap_top, gap_bottom, gap_left, gap_right


def run_fixture(fixture_dir: str):
    """Run headless non-GUI diagnosis and overlay generation on a dumped fixture."""
    app = QApplication.instance() or QApplication(["debug", "-platform", "offscreen"])

    page_png = os.path.join(fixture_dir, "page.png")
    blocks_json = os.path.join(fixture_dir, "blocks.json")

    if not os.path.exists(page_png) or not os.path.exists(blocks_json):
        print(f"Error: Fixture directory must contain page.png and blocks.json: {fixture_dir}")
        return

    bgr = cv2.imread(page_png)
    if bgr is None:
        print(f"Error: Could not read {page_png}")
        return
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    with open(blocks_json, "r", encoding="utf-8") as f:
        blocks_data = json.load(f)

    print("\n" + "=" * 70)
    print(f"DIAGNOSING FIXTURE: {fixture_dir}")
    print(f"Image dimensions: {rgb.shape[1]}x{rgb.shape[0]}, Blocks count: {len(blocks_data)}")
    print("=" * 70)

    # Reconstruct TextBlock objects for other_texts / legacy
    tb_objects = []
    for b in blocks_data:
        tb = TextBlock(
            text_bbox=b.get("xyxy") or [0, 0, 10, 10],
            bubble_bbox=b.get("bubble_xyxy"),
            text_class=b.get("text_class", "text_bubble"),
        )
        tb.translation = b.get("translation", "")
        tb_objects.append(tb)

    # Render render_classic.png and render_smart.png using Qt offscreen
    print("Rendering render_classic.png via Qt offscreen...")
    classic_rgb = render_fixture_page(fixture_dir, rgb, blocks_data, is_smart=False)
    classic_path = os.path.join(fixture_dir, "render_classic.png")
    cv2.imwrite(classic_path, cv2.cvtColor(classic_rgb, cv2.COLOR_RGB2BGR))
    print(f"Saved: {classic_path}")

    print("Rendering render_smart.png via Qt offscreen...")
    smart_rgb = render_fixture_page(fixture_dir, rgb, blocks_data, is_smart=True)
    smart_path = os.path.join(fixture_dir, "render_smart.png")
    cv2.imwrite(smart_path, cv2.cvtColor(smart_rgb, cv2.COLOR_RGB2BGR))
    print(f"Saved: {smart_path}")

    full_page_overlay = rgb.copy()

    for idx, (b_dict, blk) in enumerate(zip(blocks_data, tb_objects)):
        translation = b_dict.get("translation", "")
        if not translation or len(translation.strip()) <= 1:
            continue

        text_xyxy = tuple(int(v) for v in b_dict["xyxy"]) if b_dict.get("xyxy") else None
        bubble_xyxy = tuple(int(v) for v in b_dict["bubble_xyxy"]) if b_dict.get("bubble_xyxy") else None

        if not text_xyxy:
            continue

        font_family = b_dict.get("font_family", "Arial")
        max_font_size = b_dict.get("max_font_size", 40)
        min_font_size = b_dict.get("min_font_size", 10)
        line_spacing = float(b_dict.get("line_spacing", 1.15))
        outline_width = float(b_dict.get("outline_width", 1.0))
        letter_spacing = float(b_dict.get("letter_spacing", 0.0))
        word_spacing = float(b_dict.get("word_spacing", 0.0))
        bold = bool(b_dict.get("bold", False))
        italic = bool(b_dict.get("italic", False))
        underline = bool(b_dict.get("underline", False))
        is_fixed = bool(b_dict.get("is_fixed_font", False))
        target_lang = b_dict.get("target_lang_code", "ru")

        # Hypotheses check: punctuation with leading space or spaced hyphens
        has_space_before_punct = bool(re.search(r"\s+[?!.,;:…]", translation))
        has_spaced_hyphen = bool(re.search(r"\s+[-—–]\s+", translation))

        # 1. Recover bubble mask
        others = [tuple(int(v) for v in other_b["xyxy"])
                  for other_b in blocks_data
                  if other_b is not b_dict and other_b.get("xyxy") and tuple(int(v) for v in other_b["xyxy"]) != text_xyxy]
        text_mask = get_inpaint_mask(list(text_xyxy), rgb)
        res = br.recover_bubble(rgb, text_xyxy, bubble_xyxy=bubble_xyxy, text_mask=text_mask, other_texts=others)

        # 2. Legacy pyside_word_wrap for comparison
        bx, by, bw, bh = render_box_for_block(blk, tb_objects)
        legacy_text, legacy_font, legacy_w, legacy_h = pyside_word_wrap(
            translation,
            font_family,
            bw,
            bh,
            line_spacing,
            outline_width,
            bold,
            italic,
            underline,
            Qt.AlignmentFlag.AlignCenter,
            Qt.LayoutDirection.LeftToRight,
            max_font_size,
            min_font_size,
            vertical=False,
            no_space_language=False,
            return_metrics=True,
            letter_spacing=letter_spacing,
            word_spacing=word_spacing,
        )

        # 3. Smart bubble layout
        measure_fn, get_lh_fn = make_qt_text_measurer(
            font_family=font_family,
            bold=bold,
            italic=italic,
            underline=underline,
            outline_width=outline_width,
            letter_spacing=letter_spacing,
            word_spacing=word_spacing,
        )

        tokens = prepare_tokens_with_glue(translation, is_russian=(target_lang == "ru"))

        if res is not None and res.get("interior") is not None and res["interior"].any():
            interior_mask = res["interior"]
            # Crop to mask for speed & precision
            ys, xs = np.where(interior_mask > 0)
            pad = 20
            cy1 = max(0, int(ys.min()) - pad)
            cy2 = min(rgb.shape[0], int(ys.max()) + pad)
            cx1 = max(0, int(xs.min()) - pad)
            cx2 = min(rgb.shape[1], int(xs.max()) + pad)

            crop_mask = interior_mask[cy1:cy2, cx1:cx2].copy()
            crop_rgb = rgb[cy1:cy2, cx1:cx2].copy()

            best, _ = smart_bubble_layout(
                text=translation,
                interior_mask=crop_mask,
                measure_fn=measure_fn,
                get_line_height_fn=get_lh_fn,
                init_font_size=float(max_font_size),
                min_font_size=float(min_font_size),
                is_fixed_font=is_fixed,
                is_russian=(target_lang == "ru"),
                init_line_spacing=line_spacing,
            )

            center, row_intervals = get_mask_profile(crop_mask)
            cx, cy = center if center else (0.0, 0.0)

            if best is not None:
                g_top, g_bot, g_left, g_right = _calculate_4way_gaps(
                    crop_mask, row_intervals, best.lines, best.font_size,
                    best.line_spacing, cx, cy, measure_fn, get_lh_fn
                )
                overflow_flag = (not best.fits) or (best.ink_outside_ratio > 0.0)

                # Symmetry / systematic offset
                # Text block geometric center in crop
                lh = get_lh_fn(best.font_size, best.line_spacing)
                text_block_cy = cy
                text_block_cx = cx
                dx = text_block_cx - cx
                dy = text_block_cy - cy

                # Draw overlay for block
                overlay = crop_rgb.copy()
                mask_idx = crop_mask > 0
                overlay[mask_idx] = (overlay[mask_idx].astype(float) * 0.7 + np.array([0, 180, 0]) * 0.3).astype(np.uint8)

                # Mask contours
                contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (0, 220, 0), 2)

                # Eroded mask (blue/cyan)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * best.margin + 1, 2 * best.margin + 1))
                eroded = cv2.erode(crop_mask, k)
                e_contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, e_contours, -1, (255, 120, 0), 1)

                # Mask center (yellow cross)
                cv2.drawMarker(overlay, (int(round(cx)), int(round(cy))), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

                # Draw text lines
                y_start = cy - (len(best.lines) * lh) / 2.0
                for line_i, line_str in enumerate(best.lines):
                    line_w = measure_fn(line_str, best.font_size)
                    y_t = int(round(y_start + line_i * lh))
                    y_b = int(round(y_t + lh))
                    x_l = int(round(cx - line_w / 2.0))
                    x_r = int(round(cx + line_w / 2.0))
                    cv2.rectangle(overlay, (x_l, y_t), (x_r, y_b), (0, 0, 255), 1)
                    cv2.putText(
                        overlay, line_str, (x_l + 2, y_b - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, best.font_size / 36.0,
                        (0, 0, 0), 1, cv2.LINE_AA
                    )

                # Save block overlay
                block_overlay_path = os.path.join(fixture_dir, f"overlay_block_{idx}.png")
                cv2.imwrite(block_overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

                # Draw on full page overlay
                full_cx = cx1 + cx
                full_cy = cy1 + cy
                full_y_start = full_cy - (len(best.lines) * lh) / 2.0
                for line_i, line_str in enumerate(best.lines):
                    line_w = measure_fn(line_str, best.font_size)
                    y_t = int(round(full_y_start + line_i * lh))
                    y_b = int(round(y_t + lh))
                    x_l = int(round(full_cx - line_w / 2.0))
                    x_r = int(round(full_cx + line_w / 2.0))
                    cv2.rectangle(full_page_overlay, (x_l, y_t), (x_r, y_b), (0, 0, 255), 1)

                # Print report for this block
                print(f"\n--- Block #{idx} ---")
                print(f"repr(translation):         {repr(translation)}")
                print(f"Punctuation check:         space_before_punct={has_space_before_punct}, spaced_hyphen={has_spaced_hyphen}")
                print(f"Tokens:                    {tokens}")
                print(f"Step applied:              {best.step_name}")
                print(f"Font size:                 Smart: {best.font_size:.1f} px | Legacy: {legacy_font:.1f} px")
                print(f"Gaps (T, B, L, R):         Top: {g_top:.1f}px, Bottom: {g_bot:.1f}px, Left: {g_left:.1f}px, Right: {g_right:.1f}px")
                print(f"Center offset (dx, dy):    dx={dx:.1f}px, dy={dy:.1f}px, symmetry_metric={best.symmetry:.2f}px")
                print(f"Lines count:               {best.n_lines} lines (Legacy had {len(legacy_text.splitlines())} lines)")
                print(f"Overflow flag:             {overflow_flag} (ink_outside: {best.ink_outside_ratio * 100:.2f}%)")
                print(f"Saved block overlay to:    {block_overlay_path}")
            else:
                print(f"\n--- Block #{idx} ---")
                print(f"repr(translation):         {repr(translation)}")
                print(f"Smart layout failed to find candidate!")
        else:
            print(f"\n--- Block #{idx} ---")
            print(f"repr(translation):         {repr(translation)}")
            print(f"recover_bubble returned None (no contour/interior found)")

    full_page_path = os.path.join(fixture_dir, "overlay_page_all.png")
    cv2.imwrite(full_page_path, cv2.cvtColor(full_page_overlay, cv2.COLOR_RGB2BGR))
    print(f"\nSaved full page overlay to: {full_page_path}")
    print("=" * 70 + "\n")


def run_debug(
    image_path: str = "docs/clean_bublles_test/03.png",
    text: str = "Привет, бро! Мы тестируем экспериментальную раскладку текста в облачке диалога.",
    output_dir: str = "scratch/smart_layout_debug",
    font_family: str = "Arial",
    font_size: float = 24.0,
    line_spacing: float = 1.15,
    is_fixed: bool = False,
):
    app = QApplication.instance() or QApplication(["debug", "-platform", "offscreen"])
    os.makedirs(output_dir, exist_ok=True)

    if os.path.exists(image_path):
        import imkit as imk
        rgb = imk.read_image(image_path)
        print(f"Loaded image: {image_path} ({rgb.shape[1]}x{rgb.shape[0]})")
        h, w = rgb.shape[:2]
        text_xyxy = (w // 3, h // 3, 2 * w // 3, h // 2)
        bubble_xyxy = (w // 4, h // 4, 3 * w // 4, 3 * h // 5)
        text_mask = get_inpaint_mask(list(text_xyxy), rgb)
        res = br.recover_bubble(rgb, text_xyxy, bubble_xyxy=bubble_xyxy, text_mask=text_mask)
        if res is not None and res.get("interior") is not None and res["interior"].any():
            mask = res["interior"]
            print("Successfully recovered bubble from image using recover_bubble.")
        else:
            print("recover_bubble did not find bubble at default coords, creating synthetic bubble on image.")
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mask, (w // 2, h // 2), (w // 4, h // 5), 0, 0, 360, 255, -1)
    else:
        print(f"Image {image_path} not found. Generating synthetic page.")
        h, w = 800, 600
        rgb = np.full((h, w, 3), 245, dtype=np.uint8)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (w // 2, h // 2), (180, 130), 0, 0, 360, 255, -1)
        cv2.ellipse(rgb, (w // 2, h // 2), (180, 130), 0, 0, 360, (20, 20, 20), 4)

    ys, xs = np.where(mask > 0)
    pad = 25
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(rgb.shape[0], int(ys.max()) + pad)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(rgb.shape[1], int(xs.max()) + pad)

    crop_rgb = rgb[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2].copy()

    measure_fn, get_lh_fn = make_qt_text_measurer(
        font_family=font_family,
        bold=False,
        italic=False,
        underline=False,
        outline_width=1.0,
        letter_spacing=0.0,
        word_spacing=0.0,
    )

    best, _ = smart_bubble_layout(
        text=text,
        interior_mask=crop_mask,
        measure_fn=measure_fn,
        get_line_height_fn=get_lh_fn,
        init_font_size=font_size,
        min_font_size=10.0,
        is_fixed_font=is_fixed,
        is_russian=True,
        init_line_spacing=line_spacing,
    )

    if best is None:
        print("ERROR: Smart bubble layout produced no candidate!")
        return

    center, row_intervals = get_mask_profile(crop_mask)
    cx, cy = center
    g_top, g_bot, g_left, g_right = _calculate_4way_gaps(
        crop_mask, row_intervals, best.lines, best.font_size,
        best.line_spacing, cx, cy, measure_fn, get_lh_fn
    )

    overlay = crop_rgb.copy()
    mask_indices = crop_mask > 0
    overlay[mask_indices] = (
        overlay[mask_indices].astype(float) * 0.7 + np.array([0, 180, 0]) * 0.3
    ).astype(np.uint8)

    contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 200, 0), 2)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * best.margin + 1, 2 * best.margin + 1))
    eroded = cv2.erode(crop_mask, k)
    e_contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, e_contours, -1, (255, 150, 0), 1)

    icx, icy = int(round(cx)), int(round(cy))
    cv2.drawMarker(overlay, (icx, icy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

    lh = get_lh_fn(best.font_size, best.line_spacing)
    y_start = cy - (len(best.lines) * lh) / 2.0
    for i, line in enumerate(best.lines):
        line_w = measure_fn(line, best.font_size)
        y_top = int(round(y_start + i * lh))
        y_bottom = int(round(y_top + lh))
        lx1 = int(round(cx - line_w / 2.0))
        lx2 = int(round(cx + line_w / 2.0))
        cv2.rectangle(overlay, (lx1, y_top), (lx2, y_bottom), (0, 0, 255), 1)
        cv2.putText(
            overlay,
            line,
            (lx1 + 2, y_bottom - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            best.font_size / 36.0,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    out_file = os.path.join(output_dir, "overlay_debug.png")
    cv2.imwrite(out_file, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"\nOverlay saved to: {out_file}")

    print("\n" + "=" * 50)
    print("SMART BUBBLE LAYOUT METRICS REPORT")
    print("=" * 50)
    print(f"Ladder step applied:       {best.step_name}")
    print(f"Fits within mask:          {best.fits}")
    print(f"Font size:                 {best.font_size:.1f} px (init: {font_size})")
    print(f"Line count:                {best.n_lines}")
    print(f"Hyphens count:             {best.hyphen_count}")
    print(f"Ink outside ratio:         {best.ink_outside_ratio * 100:.2f}%")
    print(f"Gaps (T, B, L, R):         Top: {g_top:.1f}px, Bottom: {g_bot:.1f}px, Left: {g_left:.1f}px, Right: {g_right:.1f}px")
    print(f"Roughness (margin std):    {best.roughness:.2f}")
    print(f"Symmetry offset:           {best.symmetry:.2f} px")
    print(f"Total candidate score:     {best.total_score:.2f}")
    print("\nFormatted text lines:")
    for idx, l in enumerate(best.lines, 1):
        print(f"  Line {idx}: {l}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Debug Smart Bubble Layout")
    parser.add_argument("--fixture", help="Path to dumped fixture directory (contains page.png and blocks.json)")
    parser.add_argument("--image", default="docs/clean_bublles_test/03.png", help="Path to comic image")
    parser.add_argument("--text", default="Привет, бро! Мы тестируем экспериментальную раскладку текста в облачке диалога.", help="Text to render")
    parser.add_argument("--font-size", type=float, default=24.0, help="Initial font size")
    parser.add_argument("--fixed", action="store_true", help="Fixed font size flag")
    args = parser.parse_args()

    if args.fixture:
        run_fixture(args.fixture)
    else:
        run_debug(
            image_path=args.image,
            text=args.text,
            font_size=args.font_size,
            is_fixed=args.fixed,
        )
