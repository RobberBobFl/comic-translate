#!/usr/bin/env python3
"""Debug script to inspect and visualize Smart Bubble Layout on real or synthetic pages.

Computes metrics and draws an overlay with:
- Bubble interior mask (green translucent fill + green contour)
- Eroded mask (cyan contour)
- Bubble center from distance transform (yellow crosshair)
- Text line bounding boxes (red rectangles)
- Rendered text with syllable hyphenation

Outputs visual artifacts to scratch/smart_layout_debug/ and prints metrics:
- ink_outside_ratio
- min_gap_px
- center_offset (dx, dy, dist)
- lines count & hyphens count
"""
import argparse
import os
import sys
import cv2
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QFontMetricsF

from modules.rendering.smart_bubble_layout import (
    smart_bubble_layout,
    get_mask_profile,
    compute_line_bounds,
)
from modules.rendering.render import make_qt_text_measurer
import modules.bubble.recovery as br
from modules.detection.utils.content import get_inpaint_mask


def run_debug(
    image_path: str = "docs/clean_bublles_test/03.png",
    text: str = "Привет, бро! Мы тестируем экспериментальную раскладку текста в облачке диалога.",
    output_dir: str = "scratch/smart_layout_debug",
    font_family: str = "Arial",
    font_size: float = 24.0,
    line_spacing: float = 1.15,
    is_fixed: bool = False,
):
    app = QApplication.instance() or QApplication([])
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load or synthesize image
    if os.path.exists(image_path):
        import imkit as imk
        rgb = imk.read_image(image_path)
        print(f"Loaded image: {image_path} ({rgb.shape[1]}x{rgb.shape[0]})")
        # Find a bubble or use center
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
        # Draw ellipse bubble
        cv2.ellipse(mask, (w // 2, h // 2), (180, 130), 0, 0, 360, 255, -1)
        # Draw comic-like outline on rgb
        cv2.ellipse(rgb, (w // 2, h // 2), (180, 130), 0, 0, 360, (20, 20, 20), 4)

    # Crop to mask bounding box for fast processing & clean overlay
    ys, xs = np.where(mask > 0)
    pad = 25
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(rgb.shape[0], int(ys.max()) + pad)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(rgb.shape[1], int(xs.max()) + pad)

    crop_rgb = rgb[y1:y2, x1:x2].copy()
    crop_mask = mask[y1:y2, x1:x2].copy()

    # 2. Measurer setup
    measure_fn, get_lh_fn = make_qt_text_measurer(
        font_family=font_family,
        bold=False,
        italic=False,
        underline=False,
        outline_width=1.0,
        letter_spacing=0.0,
        word_spacing=0.0,
    )

    # 3. Run smart layout
    best, top_k = smart_bubble_layout(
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

    # 4. Compute metrics
    center, row_intervals = get_mask_profile(crop_mask)
    cx, cy = center
    lh = get_lh_fn(best.font_size, best.line_spacing)
    total_h = len(best.lines) * lh
    y_start = cy - total_h / 2.0

    # Calculate min gap to boundary & center offset
    min_gap = float("inf")
    dt = cv2.distanceTransform((crop_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)

    for i, line in enumerate(best.lines):
        line_w = measure_fn(line, best.font_size)
        y_top = y_start + i * lh
        y_bottom = y_top + lh
        xl, xr = compute_line_bounds(row_intervals, y_top, y_bottom)
        line_left = cx - line_w / 2.0
        line_right = cx + line_w / 2.0

        gap_left = line_left - xl
        gap_right = xr - line_right
        min_gap = min(min_gap, gap_left, gap_right)

    # 5. Draw overlay
    overlay = crop_rgb.copy()
    # Green translucent mask overlay
    mask_indices = crop_mask > 0
    overlay[mask_indices] = (
        overlay[mask_indices].astype(float) * 0.7 + np.array([0, 180, 0]) * 0.3
    ).astype(np.uint8)

    # Contours of mask
    contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 200, 0), 2)

    # Eroded mask contour (blue/cyan)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * best.margin + 1, 2 * best.margin + 1))
    eroded = cv2.erode(crop_mask, k)
    e_contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, e_contours, -1, (255, 150, 0), 1)

    # Bubble center (yellow cross)
    icx, icy = int(round(cx)), int(round(cy))
    cv2.drawMarker(overlay, (icx, icy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

    # Line bounding boxes (red)
    for i, line in enumerate(best.lines):
        line_w = measure_fn(line, best.font_size)
        y_top = int(round(y_start + i * lh))
        y_bottom = int(round(y_top + lh))
        lx1 = int(round(cx - line_w / 2.0))
        lx2 = int(round(cx + line_w / 2.0))
        cv2.rectangle(overlay, (lx1, y_top), (lx2, y_bottom), (0, 0, 255), 1)

        # Draw line text via cv2 for quick preview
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
    print(f"Min gap to boundary:       {min_gap:.1f} px")
    print(f"Roughness (margin std):    {best.roughness:.2f}")
    print(f"Symmetry offset:           {best.symmetry:.2f} px")
    print(f"Total candidate score:     {best.total_score:.2f}")
    print("\nFormatted text lines:")
    for idx, l in enumerate(best.lines, 1):
        print(f"  Line {idx}: {l}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Debug Smart Bubble Layout")
    parser.add_argument("--image", default="docs/clean_bublles_test/03.png", help="Path to comic image")
    parser.add_argument("--text", default="Привет, бро! Мы тестируем экспериментальную раскладку текста в облачке диалога.", help="Text to render")
    parser.add_argument("--font-size", type=float, default=24.0, help="Initial font size")
    parser.add_argument("--fixed", action="store_true", help="Fixed font size flag")
    args = parser.parse_args()

    run_debug(
        image_path=args.image,
        text=args.text,
        font_size=args.font_size,
        is_fixed=args.fixed,
    )
