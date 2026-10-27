#!/usr/bin/env python3
"""Benchmark and mask dumper for bubble text layout and bubble recovery.

Implements Задача 0 (Метрики) and Задача 0.5 (Дамп промежуточных масок).
"""

import os
import sys
import json
import argparse
import subprocess
import cv2
import numpy as np

# Ensure comic-translate root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QColor, QTextOption

from modules.detection.processor import TextBlockDetector
from modules.rendering.render import (
    wrap_and_layout_block,
    _is_bubble_shared,
    make_qt_text_measurer,
)
from modules.rendering.smart_bubble_layout import (
    GLOBAL_MASK_CACHE,
    get_mask_profile,
    compute_line_bounds,
)
from modules.bubble import recovery as br


class MockSettings:
    def is_gpu_enabled(self):
        return False

    def get_tool_selection(self, k):
        return "RT-DETR-v2"


def get_ocr_text(crop_bgr):
    tmp_path = f"/tmp/crop_ocr_{os.getpid()}_{np.random.randint(100000)}.png"
    cv2.imwrite(tmp_path, crop_bgr)
    txt = ""
    try:
        raw = subprocess.check_output(
            ["tesseract", tmp_path, "stdout", "-l", "rus+eng", "--psm", "6"],
            stderr=subprocess.DEVNULL,
        )
        txt = raw.decode("utf-8").strip().replace("\n", " ")
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return txt


def draw_dashed_rect(img, pt1, pt2, color, thickness=1, dash_len=5):
    x1, y1 = pt1
    x2, y2 = pt2
    # top and bottom
    for x in range(x1, x2, dash_len * 2):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, thickness)
    # left and right
    for y in range(y1, y2, dash_len * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, thickness)


def main():
    parser = argparse.ArgumentParser(description="Bubble Layout Metrics & Mask Dumper")
    parser.add_argument("--pages-dir", default="scratch/test_centre_text", help="Pages directory")
    parser.add_argument("--out-dir", default="scratch/test_centre_text/out", help="Output directory")
    parser.add_argument("--dump-masks", action="store_true", help="Dump intermediate masks and overlays")
    parser.add_argument("--baseline-name", default="baseline.json", help="Baseline output json name")
    args = parser.parse_args()

    app = QApplication.instance() or QApplication(["offscreen"])

    pages_dir = args.pages_dir
    out_dir = args.out_dir
    masks_dir = os.path.join(out_dir, "masks")
    os.makedirs(out_dir, exist_ok=True)
    if args.dump_masks:
        os.makedirs(masks_dir, exist_ok=True)

    det = TextBlockDetector(MockSettings())

    page_files = sorted([
        f for f in os.listdir(pages_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg")) and not f.startswith(".")
    ])

    print(f"Running benchmark on {len(page_files)} pages from {pages_dir}...")

    all_line_asyms = []
    block_records = []
    worst_asym_bubbles = []

    measure_fn, get_lh_fn = make_qt_text_measurer(
        font_family="Arial",
        bold=True,
        italic=False,
        underline=False,
        outline_width=1.0,
        letter_spacing=0.0,
        word_spacing=0.0,
    )

    for page_idx, page_file in enumerate(page_files):
        page_name = os.path.splitext(page_file)[0]
        page_path = os.path.join(pages_dir, page_file)
        img_bgr = cv2.imread(page_path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H, W = img_rgb.shape[:2]

        blks = det.detect(img_bgr)
        bubble_blks = [b for b in blks if b.text_class == "text_bubble" and getattr(b, "bubble_xyxy", None) is not None]

        print(f"[{page_idx+1}/{len(page_files)}] {page_file}: {len(bubble_blks)} bubbles detected")

        # Invalidate mask cache for clean run
        GLOBAL_MASK_CACHE.invalidate()

        for b_idx, b in enumerate(bubble_blks):
            x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy]
            bx1, by1, bx2, by2 = [int(round(v)) for v in b.bubble_xyxy]

            crop = img_bgr[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
            txt = getattr(b, "translation", "") or getattr(b, "text", "")
            if not txt:
                txt = get_ocr_text(crop)
                b.translation = txt
            if not txt:
                txt = "Текст"
                b.translation = txt

            neighbor_boxes = [tuple(int(round(v)) for v in other.xyxy)
                              for other in bubble_blks if other is not b]

            is_shared = _is_bubble_shared(b, bubble_blks)

            # 1. Recover bubble and intermediate stages
            res_rec = br.recover_bubble(
                img_rgb,
                tuple(int(v) for v in b.xyxy),
                bubble_xyxy=tuple(int(v) for v in b.bubble_xyxy),
                other_texts=neighbor_boxes,
            )

            merged_mask = None
            keep_mask = None
            cut_mask = None
            outer_mask = None
            exp5_mask = None
            exp10_mask = None
            split_reason = "recover_failed"
            leak = False
            leak_px = 0
            leak_ratio = 0.0

            if res_rec is not None:
                merged_mask = res_rec.get("merged")
                keep_mask = res_rec.get("keep")
                cut_mask = res_rec.get("cut")
                outer_mask = res_rec.get("outer")
                split_reason = res_rec.get("split_reason", "unknown")

                if outer_mask is not None and outer_mask.any():
                    barrier = None
                    if cut_mask is not None and (cut_mask > 0).any():
                        barrier = cv2.dilate((cut_mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
                    elif neighbor_boxes:
                        barrier = np.zeros((H, W), dtype=np.uint8)
                        for (nx1, ny1, nx2, ny2) in neighbor_boxes:
                            barrier[max(0, ny1):min(H, ny2), max(0, nx1):min(W, nx2)] = 1
                    exp5_mask = br.expand_mask(outer_mask, 5, fragments=res_rec.get("fragments"), barrier_mask=barrier)
                    exp10_mask = br.expand_mask(outer_mask, 10, fragments=res_rec.get("fragments"), barrier_mask=barrier)

                # Check leak: pixels of keep_mask that intersect neighbor text boxes
                if keep_mask is not None and keep_mask.any():
                    total_keep_px = int(np.count_nonzero(keep_mask))
                    leak_canvas = np.zeros((H, W), dtype=bool)
                    for (nx1, ny1, nx2, ny2) in neighbor_boxes:
                        leak_canvas[max(0, ny1):min(H, ny2), max(0, nx1):min(W, nx2)] = True
                    leaked_in_neighbors = int(np.count_nonzero((keep_mask > 0) & leak_canvas))
                    leak_px = leaked_in_neighbors
                    leak_ratio = (leaked_in_neighbors / total_keep_px) if total_keep_px > 0 else 0.0
                    if leaked_in_neighbors > 0:
                        leak = True

            # 2. Run layout
            res_layout = wrap_and_layout_block(
                blk=b,
                blk_list=bubble_blks,
                image_rgb=img_rgb,
                image_path=page_path,
                font_family="Arial",
                line_spacing=1.05,
                outline_width=1.0,
                bold=True,
                italic=False,
                underline=False,
                alignment=Qt.AlignmentFlag.AlignCenter,
                direction=Qt.LayoutDirection.LeftToRight,
                max_font_size=18,
                min_font_size=12,
                target_lang_code="ru",
                smart_bubble_layout_enabled=True,
            )
            rendered_text, chosen_font_sz, rend_w, rend_h, r_box, v_margin, is_smart = res_layout
            pos_x, pos_y, box_w, box_h = r_box

            lines = rendered_text.split("\n") if rendered_text else []
            lh = get_lh_fn(chosen_font_sz, 1.05)

            # Calculate gap_asym
            crop_entry = GLOBAL_MASK_CACHE.get(page_path, b.bubble_xyxy, b.xyxy)
            block_line_asyms = []

            if crop_entry is not None and lines:
                ox, oy, cropped_mask = crop_entry
                if is_shared:
                    axis_x = ox + cropped_mask.shape[1] / 2.0
                    axis_y = oy + cropped_mask.shape[0] / 2.0
                else:
                    axis_x = (bx1 + bx2) / 2.0
                    axis_y = (by1 + by2) / 2.0

                _, row_intervals = get_mask_profile(cropped_mask, target_center=(axis_x - ox, axis_y - oy))

                for l_idx, line_str in enumerate(lines):
                    line_w = measure_fn(line_str, chosen_font_sz)
                    line_left = pos_x + (rend_w - line_w) / 2.0
                    line_right = line_left + line_w

                    y_top = pos_y + l_idx * lh
                    y_bottom = y_top + lh

                    xl, xr = compute_line_bounds(row_intervals, y_top - oy, y_bottom - oy)
                    if xr > xl:
                        full_xl = ox + xl
                        full_xr = ox + xr
                        gap_left = line_left - full_xl
                        gap_right = full_xr - line_right
                        asym = abs(gap_left - gap_right)
                        block_line_asyms.append(asym)
                        all_line_asyms.append(asym)

            mean_asym = float(np.mean(block_line_asyms)) if block_line_asyms else 0.0
            max_asym = float(np.max(block_line_asyms)) if block_line_asyms else 0.0

            record = {
                "page": page_name,
                "block_idx": b_idx,
                "bubble_xyxy": [int(bx1), int(by1), int(bx2), int(by2)],
                "text_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                "neighbor_boxes": [list(nb) for nb in neighbor_boxes],
                "is_bubble_shared": bool(is_shared),
                "is_smart": bool(is_smart),
                "split_reason": split_reason,
                "has_cut": bool(cut_mask is not None and cut_mask.any()),
                "leak": bool(leak),
                "leak_pixel_count": int(leak_px),
                "leak_ratio": float(leak_ratio),
                "n_lines": len(lines),
                "gap_asym_mean": round(mean_asym, 2),
                "gap_asym_max": round(max_asym, 2),
                "line_asyms": [round(a, 2) for a in block_line_asyms],
                "rendered_text": rendered_text,
            }
            block_records.append(record)

            if max_asym > 0:
                worst_asym_bubbles.append({
                    "page": page_name,
                    "block_idx": b_idx,
                    "max_asym": round(max_asym, 2),
                    "mean_asym": round(mean_asym, 2),
                    "text": rendered_text[:40],
                })

            # 3. Dump masks and overlay if requested
            if args.dump_masks:
                prefix = f"{page_name}_{b_idx}"
                if merged_mask is not None:
                    cv2.imwrite(os.path.join(masks_dir, f"{prefix}_merged.png"), merged_mask)
                if keep_mask is not None:
                    cv2.imwrite(os.path.join(masks_dir, f"{prefix}_keep.png"), keep_mask)
                if cut_mask is not None and cut_mask.any():
                    cv2.imwrite(os.path.join(masks_dir, f"{prefix}_cut.png"), cut_mask)
                if exp5_mask is not None:
                    cv2.imwrite(os.path.join(masks_dir, f"{prefix}_expanded_p5.png"), exp5_mask)
                if exp10_mask is not None:
                    cv2.imwrite(os.path.join(masks_dir, f"{prefix}_expanded_p10.png"), exp10_mask)
                if res_rec is not None and res_rec.get("interior") is not None:
                    cv2.imwrite(os.path.join(masks_dir, f"{prefix}_final.png"), res_rec["interior"])

                # Build overlay
                pad = 40
                c_x1 = max(0, bx1 - pad)
                c_y1 = max(0, by1 - pad)
                c_x2 = min(W, bx2 + pad)
                c_y2 = min(H, by2 + pad)

                crop_rgb = img_rgb[c_y1:c_y2, c_x1:c_x2].copy()

                # Blend keep in green (0, 255, 0)
                if keep_mask is not None:
                    k_crop = keep_mask[c_y1:c_y2, c_x1:c_x2] > 0
                    crop_rgb[k_crop] = (0.6 * crop_rgb[k_crop] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)

                # Blend cut in red (255, 0, 0)
                if cut_mask is not None and cut_mask.any():
                    c_crop = cut_mask[c_y1:c_y2, c_x1:c_x2] > 0
                    crop_rgb[c_crop] = (0.2 * crop_rgb[c_crop] + 0.8 * np.array([255, 0, 0])).astype(np.uint8)

                crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)

                # Neighbor text boxes in blue (255, 0, 0 in BGR)
                for nb in neighbor_boxes:
                    nx1, ny1, nx2, ny2 = nb
                    cv2.rectangle(
                        crop_bgr,
                        (nx1 - c_x1, ny1 - c_y1),
                        (nx2 - c_x1, ny2 - c_y1),
                        (255, 0, 0),
                        2,
                    )

                # bubble_xyxy in dashed yellow
                draw_dashed_rect(
                    crop_bgr,
                    (bx1 - c_x1, by1 - c_y1),
                    (bx2 - c_x1, by2 - c_y1),
                    (0, 255, 255),
                    thickness=1,
                    dash_len=6,
                )

                # Text axis vertical line in magenta
                ax_crop = int(round(axis_x - c_x1))
                if 0 <= ax_crop < crop_bgr.shape[1]:
                    cv2.line(
                        crop_bgr,
                        (ax_crop, by1 - c_y1),
                        (ax_crop, by2 - c_y1),
                        (255, 0, 255),
                        1,
                    )

                # Rendered lines bounding box
                for l_idx, line_str in enumerate(lines):
                    l_w = measure_fn(line_str, chosen_font_sz)
                    lx1 = int(round(pos_x + (rend_w - l_w) / 2.0 - c_x1))
                    lx2 = int(round(lx1 + l_w))
                    ly1 = int(round(pos_y + l_idx * lh - c_y1))
                    ly2 = int(round(ly1 + lh))
                    cv2.rectangle(crop_bgr, (lx1, ly1), (lx2, ly2), (0, 165, 255), 1)

                cv2.imwrite(os.path.join(masks_dir, f"{prefix}_overlay.png"), crop_bgr)

    # Sort index.json: leak: true first!
    sorted_records = sorted(block_records, key=lambda r: (not r["leak"], -r["gap_asym_max"]))
    if args.dump_masks:
        with open(os.path.join(masks_dir, "index.json"), "w", encoding="utf-8") as f:
            json.dump(sorted_records, f, ensure_ascii=False, indent=2)

    worst_asym_bubbles = sorted(worst_asym_bubbles, key=lambda x: x["max_asym"], reverse=True)[:10]

    baseline_stats = {
        "total_pages": len(page_files),
        "total_blocks": len(block_records),
        "smart_blocks_count": sum(1 for r in block_records if r["is_smart"]),
        "shared_bubble_blocks_count": sum(1 for r in block_records if r["is_bubble_shared"]),
        "leak_blocks_count": sum(1 for r in block_records if r["leak"]),
        "gap_asym": {
            "mean": round(float(np.mean(all_line_asyms)), 2) if all_line_asyms else 0.0,
            "p90": round(float(np.percentile(all_line_asyms, 90)), 2) if all_line_asyms else 0.0,
            "max": round(float(np.max(all_line_asyms)), 2) if all_line_asyms else 0.0,
        },
        "worst_10_gap_asym_bubbles": worst_asym_bubbles,
        "leak_bubbles": [
            {
                "page": r["page"],
                "block_idx": r["block_idx"],
                "leak_px": r["leak_pixel_count"],
                "leak_ratio": r["leak_ratio"],
                "split_reason": r["split_reason"],
            }
            for r in block_records if r["leak"]
        ],
    }

    baseline_file = os.path.join(out_dir, args.baseline_name)
    with open(baseline_file, "w", encoding="utf-8") as f:
        json.dump(baseline_stats, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("BASELINE REPORT COMPLETE:")
    print(f"Total Blocks: {baseline_stats['total_blocks']}")
    print(f"Smart Blocks: {baseline_stats['smart_blocks_count']} / {baseline_stats['total_blocks']}")
    print(f"Shared Bubble Blocks: {baseline_stats['shared_bubble_blocks_count']}")
    print(f"Leak Blocks: {baseline_stats['leak_blocks_count']}")
    print(f"Gap Asym - Mean: {baseline_stats['gap_asym']['mean']} px, P90: {baseline_stats['gap_asym']['p90']} px, Max: {baseline_stats['gap_asym']['max']} px")
    print(f"Saved baseline to {baseline_file}")
    if args.dump_masks:
        print(f"Saved masks & overlays to {masks_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
