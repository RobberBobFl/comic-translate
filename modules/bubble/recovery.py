"""Experimental manual bubble recovery + expansion (no ML, no new deps).

Ports the validated recipe from ``scratch/bubble_research`` (REPORT.md):

recovery   interior mask via C (white-threshold connected components inside the
           detector bubble box), falling back to C2 (colour-adaptive) when the
           text is not contained, then expanding through the stroke to the
           outer contour (Cx / C2x) with an auto-estimated stroke width.
expansion  dilate the outer mask, flat-fill the interior and transplant the
           original outline outward: the new edge ring is a copy of the true
           edge strip, shifted along the boundary normals by the expansion
           distance, so width / colour / anti-aliasing match the original
           balloon instead of a uniform synthetic band.

Inputs are only what the editor already holds: page RGB, text bbox and the
optional detector bubble box. Nothing here touches the automatic pipeline.
"""
from __future__ import annotations

import cv2
import heapq
import numpy as np
import scipy.ndimage as ndi

WHITE = 185          # "bubble interior" grey threshold
DARK_STROKE = 100    # strong-stroke grey threshold
STROKE_GRAY = 120    # outline detection limit (covers the anti-aliased edge)
COLOR_MAX_DIST = 95  # L1 distance to the estimated fill colour (C2)

# Safety limits for the recovered region (see plausible_size / measure_stroke_width).
# A balloon interior never dwarfs its own text/box, and a balloon always has an
# ink outline; without these guards a white page margin is mistaken for a bubble
# and the expander floods the whole panel with white.
MAX_INNER_FRAC = 8.0      # interior area / text-box area
MAX_INNER_VS_BOX = 1.8    # interior area / detector bubble-box area
FALLBACK_STROKE = 4       # width when the outline merges into surrounding ink
MIN_STROKE = 2            # outline thinner than this -> not a balloon we can repaint
MAX_STROKE = 12           # G-pen outlines are much wider than the old 6px cap
MIN_OUTLINE_COVER = 0.55  # share of the boundary that must sit on ink
LIGHT_EDGE = 200          # grey here counts as background beyond an outline
REL_STROKE_TOL = 55       # background this much lighter than the stroke ends it
MIN_REL_RUN = 3           # need some ink on record before trusting that rule
MAX_HALO = 3              # a.a. pixels allowed between the ink and the light edge
NEAR_WHITE = 235          # interior at least this light stays pure white on repaint
ELL3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


# ------------------------------------------------------------------ utilities
def inflate(xyxy, frac: float, min_px: int, shape=None) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    w, h = x2 - x1, y2 - y1
    dx = max(min_px, int(w * frac))
    dy = max(min_px, int(h * frac))
    x1 -= dx
    y1 -= dy
    x2 += dx
    y2 += dy
    if shape is not None:
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(shape[1], x2)
        y2 = min(shape[0], y2)
    return x1, y1, x2, y2


def fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, contours, -1, 255, -1)
    return out


def smooth_mask(mask: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    """Smooth the contour of a binary mask using a continuous Signed Distance Field (SDF).

    Unlike polygon vertex filtering, which must rasterize smoothed coordinates
    back to a discrete integer grid (re-introducing staircase steps and pinch
    artifacts), SDF computes the signed distance field (positive inside, negative
    outside), filters the continuous surface with a 2D Gaussian, and takes the
    zero level set.  This yields perfectly organic, smooth boundaries without
    corners or pixel-grid aliasing.
    """
    m = (mask > 0).astype(np.uint8)
    if not m.any():
        return mask.copy()
    dt_in = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    dt_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    sdf = dt_in - dt_out
    sdf_smooth = cv2.GaussianBlur(sdf, (0, 0), float(sigma))
    out = (sdf_smooth >= 0.0).astype(np.uint8) * 255
    return fill_holes(out)


def _center(xyxy) -> tuple[int, int]:
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    return (x1 + x2) // 2, (y1 + y2) // 2


def _pick_component(binary: np.ndarray, roi: tuple[int, int, int, int],
                    center_xy, text_xyxy=None) -> np.ndarray | None:
    """Component that best *covers the text* inside the ROI.

    A balloon interior surrounds its text, so the right component is the one
    covering most of the light pixels inside the text box. Picking instead the
    largest component whose bounding box merely *contains* the text centre is
    what used to select the light page margin wrapping the balloon (its bbox
    spans the whole ROI while its pixels are all outside the text) and fed the
    expander a page-wide mask. The centre test is kept as a cheap gate; the
    largest-area fallback only fires when no bbox contains the centre.
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if n <= 1:
        return None
    x1, y1, _, _ = roi
    cx, cy = center_xy
    lx, ly = cx - x1, cy - y1
    areas = stats[1:, cv2.CC_STAT_AREA]

    # reference = every candidate (light) pixel inside the text box, ROI-local
    ref = 0.0
    rx1 = ry1 = rx2 = ry2 = 0
    if text_xyxy is not None:
        tx1, ty1, tx2, ty2 = (int(v) for v in text_xyxy)
        rx1, ry1 = max(0, tx1 - x1), max(0, ty1 - y1)
        rx2 = min(binary.shape[1], tx2 - x1)
        ry2 = min(binary.shape[0], ty2 - y1)
        if rx2 > rx1 and ry2 > ry1:
            ref = float(binary[ry1:ry2, rx1:rx2].sum())

    best = None
    best_score = None
    for i in range(n - 1):
        bx = int(stats[i + 1, cv2.CC_STAT_LEFT])
        by = int(stats[i + 1, cv2.CC_STAT_TOP])
        bw = int(stats[i + 1, cv2.CC_STAT_WIDTH])
        bh = int(stats[i + 1, cv2.CC_STAT_HEIGHT])
        if not (bx <= lx < bx + bw and by <= ly < by + bh):
            continue
        if ref > 0:
            inside = int((lab[ry1:ry2, rx1:rx2] == (i + 1)).sum())
            score = (inside / ref, int(areas[i]))
        else:
            score = (-1.0, int(areas[i]))
        if best_score is None or score > best_score:
            best_score, best = score, i
    if best is None:
        best = int(np.argmax(areas))
    return (lab == (best + 1)).astype(np.uint8)


def containment(mask: np.ndarray, text_xyxy) -> float:
    x1, y1, x2, y2 = (int(v) for v in text_xyxy)
    sub = (mask > 0)[y1:y2, x1:x2]
    return float(sub.mean()) if sub.size else 0.0


# ------------------------------------------------------------------ interior C
def _interior_roi(text_xyxy, bubble_xyxy, shape):
    if bubble_xyxy is None or np.array_equal(np.asarray(bubble_xyxy, dtype=int),
                                             np.asarray(text_xyxy, dtype=int)):
        # no detector bubble box (or a user-drawn box where bubble == text):
        # search a generous region around the text instead
        return inflate(text_xyxy, 0.6, 30, shape=shape)
    return inflate(bubble_xyxy, 0.55, 70, shape=shape)


def _union_roi(text_xyxy, others, shape, pad: int = 30, bubble_xyxy=None):
    """ROI covering the selected text plus nearby texts (for merged splits).

    Starts from the standard bubble-box ROI so nothing is lost when no
    neighbour is close, then grows to include nearby texts.
    """
    if bubble_xyxy is not None:
        bx1, by1, bx2, by2 = _interior_roi(text_xyxy, bubble_xyxy, shape)
        xs = [bx1, bx2]
        ys = [by1, by2]
    else:
        xs = [text_xyxy[0], text_xyxy[2]]
        ys = [text_xyxy[1], text_xyxy[3]]
    w = text_xyxy[2] - text_xyxy[0]
    h = text_xyxy[3] - text_xyxy[1]
    cx = (text_xyxy[0] + text_xyxy[2]) / 2
    cy = (text_xyxy[1] + text_xyxy[3]) / 2
    for o in others:
        ox = (o[0] + o[2]) / 2
        oy = (o[1] + o[3]) / 2
        if abs(ox - cx) < 2 * w + 120 and abs(oy - cy) < 2 * h + 120:
            xs += [o[0], o[2]]
            ys += [o[1], o[3]]
    x1, y1 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
    x2, y2 = min(shape[1], int(max(xs)) + pad), min(shape[0], int(max(ys)) + pad)
    return (x1, y1, x2, y2)


def interior_white(gray: np.ndarray, text_xyxy, bubble_xyxy,
                   roi=None) -> np.ndarray | None:
    """C: threshold + connected components inside the ROI around the text."""
    if roi is None:
        roi = _interior_roi(text_xyxy, bubble_xyxy, gray.shape)
    x1, y1, x2, y2 = roi
    binw = (gray[y1:y2, x1:x2] >= WHITE).astype(np.uint8)
    comp = _pick_component(binw, roi, _center(text_xyxy), text_xyxy)
    if comp is None:
        return None
    mask = np.zeros(gray.shape, np.uint8)
    mask[y1:y2, x1:x2] = comp
    mask = fill_holes(mask)
    return mask if mask.any() else None


# ------------------------------------------------------------------ interior C2
def _fill_color(rgb: np.ndarray, text_xyxy, bubble_xyxy, text_mask) -> np.ndarray:
    """Dominant quantised colour of the bubble interior (frame sampling)."""
    H, W = rgb.shape[:2]
    if bubble_xyxy is not None and not np.array_equal(
            np.asarray(bubble_xyxy, dtype=int), np.asarray(text_xyxy, dtype=int)):
        bx1, by1, bx2, by2 = (int(v) for v in bubble_xyxy)
        tx1, ty1, tx2, ty2 = inflate(text_xyxy, 0.10, 4, shape=(H, W))
        frame = np.zeros((H, W), np.uint8)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), 1, -1)
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), 0, -1)
        px = rgb[frame > 0].reshape(-1, 3)
        if len(px) >= 100:
            q = (px.astype(np.int16) // 24) * 24
            keys, counts = np.unique(q, axis=0, return_counts=True)
            return keys[int(np.argmax(counts))].astype(np.int16)
    x1, y1, x2, y2 = inflate(text_xyxy, 0.10, 4, shape=(H, W))
    crop = rgb[y1:y2, x1:x2].reshape(-1, 3)
    if text_mask is not None and text_mask.any():
        tm = cv2.dilate((text_mask > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
        keep = tm[y1:y2, x1:x2].reshape(-1) == 0
    else:
        keep = np.ones(crop.shape[0], bool)
    px = crop[keep]
    if len(px) < 20:
        return np.array([255, 255, 255])
    q = (px.astype(np.int16) // 24) * 24
    keys, counts = np.unique(q, axis=0, return_counts=True)
    return keys[int(np.argmax(counts))].astype(np.int16)


def interior_color(rgb: np.ndarray, gray: np.ndarray, text_xyxy, bubble_xyxy,
                   text_mask, roi=None) -> np.ndarray | None:
    """C2: colour-adaptive interior (white / cream / yellow bubbles)."""
    fill = _fill_color(rgb, text_xyxy, bubble_xyxy, text_mask)
    if roi is None:
        roi = _interior_roi(text_xyxy, bubble_xyxy, gray.shape)
    x1, y1, x2, y2 = roi
    dist = np.abs(rgb[y1:y2, x1:x2].astype(np.int16) - fill).sum(2)
    comp = _pick_component((dist <= COLOR_MAX_DIST).astype(np.uint8), roi,
                           _center(text_xyxy), text_xyxy)
    if comp is None:
        return None
    mask = np.zeros(gray.shape, np.uint8)
    mask[y1:y2, x1:x2] = comp
    mask = fill_holes(mask)
    return mask if mask.any() else None


# ------------------------------------------------------------------- outer Cx
def _stroke_profile(gray: np.ndarray, interior: np.ndarray,
                    max_r: int = MAX_STROKE,
                    ignore_dt: np.ndarray | None = None,
                    ignore_r: float = 4.0) -> dict:
    """Sample the outline along the interior boundary normals.

    From evenly arc-length-resampled boundary points a short walk goes outward
    along the local normal, skipping the anti-aliased shoulder
    (grey ``[STROKE_GRAY, 200)`` within 2 steps) and counting the run of ink.
    Half a pixel is added when the run stops on a soft outer edge, so a
    4px+a.a. stroke measures ~4.5 instead of snapping.

    A walk only counts towards the width when it ends in *background*: either a
    light pixel (``LIGHT_EDGE``) or a pixel clearly lighter than the stroke
    itself (``ink_ref + REL_STROKE_TOL``). That second rule is what tells a
    black outline apart from the dark artwork standing behind it - without it
    the walk slides off the outline into brown/blue backdrop and reports a
    10px "stroke" for a 4px line. Runs that end in a second dark band (two
    outlines touching) are dropped for the same reason. Runs that *do* contact
    ink still count towards ``coverage`` (the share of the boundary that sits on
    ink), so a balloon over a black panel is not punished.

    ``ignore_dt`` is an optional distance transform of "cut" pixels (e.g. the
    watershed seam where a merged bubble was split from its neighbour):
    sample points closer than ``ignore_r`` to a cut are skipped entirely, so
    the seam - which has no ink by construction - does not drag ``coverage``
    down and the split balloon is judged by its true outline only.
    """
    prof = {"n": 0, "runs": np.empty(0), "clean": np.empty(0), "blocked": 0,
            "coverage": 0.0, "med": 0.0, "p25": 0.0}
    m = (interior > 0).astype(np.uint8)
    if not m.any():
        return prof
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return prof
    c = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    if len(c) < 12:
        return prof

    ys, xs = np.where(m > 0)
    cen = np.array([float(xs.mean()), float(ys.mean())], np.float32)

    loop = np.vstack([c, c[:1]])
    seg = np.linalg.norm(np.diff(loop, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 16:
        return prof
    n = int(np.clip(total, 48, 480))
    si = np.linspace(0.0, total, n, endpoint=False)
    px = np.interp(si, s, loop[:, 0])
    py = np.interp(si, s, loop[:, 1])

    # smooth the sampled contour so the tangent (and thus the normal) is stable
    k = 2
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    px = np.convolve(np.concatenate([px[-k:], px, px[:k]]), ker, "same")[k:-k]
    py = np.convolve(np.concatenate([py[-k:], py, py[:k]]), ker, "same")[k:-k]

    H, W = gray.shape
    if ignore_dt is not None:
        ign = ignore_dt
    else:
        ign = None
    hits = []
    clean = []
    blocked = 0
    ink_contact = 0
    counted = 0
    for i in range(n):
        if ign is not None:
            xi = int(round(px[i]))
            yi = int(round(py[i]))
            if 0 <= xi < ign.shape[1] and 0 <= yi < ign.shape[0]:
                if float(ign[yi, xi]) < ignore_r:
                    continue
        counted += 1
        j, h = (i + 1) % n, (i - 1) % n
        tx, ty = float(px[j] - px[h]), float(py[j] - py[h])
        nt = float(np.hypot(tx, ty))
        if nt < 1e-3:
            continue
        nx, ny = -ty / nt, tx / nt
        if nx * (px[i] - cen[0]) + ny * (py[i] - cen[1]) < 0:
            nx, ny = -nx, -ny
        run = 0.0
        halo = 0
        saw_ink = False
        ink_ref = 255          # darkest of the first ink pixels (the stroke core)
        n_ink = 0
        hit_clean = False       # ended on a genuinely light pixel
        verdict = "blocked"      # never reached background
        for step in range(1, max_r + 1):
            x = int(round(px[i] + nx * step))
            y = int(round(py[i] + ny * step))
            if not (0 <= x < W and 0 <= y < H):
                verdict = "ok"   # left the image: it was background
                break
            g = gray[y, x]
            if n_ink >= MIN_REL_RUN and g > ink_ref + REL_STROKE_TOL:
                # back to background that is clearly lighter than the stroke:
                # a dark *art* backdrop behind the outline is not stroke width
                verdict = "ok"
                if g < LIGHT_EDGE:
                    run += 0.5   # that pixel was the soft outer edge, not backdrop
                break
            if g >= LIGHT_EDGE:
                verdict = "ok"
                hit_clean = True
                break
            if g < STROKE_GRAY:
                if halo:
                    # a second dark band right behind the first one: two
                    # outlines touching - not a measurable stroke here
                    verdict = "drop"
                    break
                saw_ink = True
                run += 1.0
                n_ink += 1
                if n_ink <= 3:
                    ink_ref = min(ink_ref, g)
            elif run == 0.0 and step <= 2:
                continue          # anti-aliased inner shoulder: keep walking
            else:
                halo += 1         # soft outer edge of the stroke
                if halo > MAX_HALO:
                    verdict = "drop"  # never got to a light pixel
                    break
        if saw_ink:
            ink_contact += 1
        if verdict == "blocked":
            blocked += 1
            continue
        if verdict == "drop" or run <= 0.0:
            continue
        hits.append(run + (0.5 if halo else 0.0))
        clean.append(hit_clean)

    hits = np.asarray(hits)
    prof["runs"] = hits
    prof["clean"] = np.asarray(clean, dtype=bool)
    prof["blocked"] = blocked
    prof["n"] = counted
    prof["coverage"] = float(ink_contact) / counted if counted else 0.0
    if hits.size:
        prof["med"] = float(np.median(hits))
        prof["p25"] = float(np.percentile(hits, 25))
    return prof


def measure_stroke_width(gray: np.ndarray, interior: np.ndarray,
                         max_r: int = MAX_STROKE,
                         ignore_dt: np.ndarray | None = None,
                         ignore_r: float = 4.0) -> int:
    """Outline width in px (median of the normal runs).

    Samples whose walk ends in a *light* background are the unambiguous ones,
    so they win when there are enough of them; samples that had to stop on a
    relative-darkness rule (dark artwork behind the outline) are only a
    fallback, because their length includes a bit of that backdrop. The width
    is the median - robust against tail tips and jagged corners, unlike the old
    ring count which accumulated one full ring per step. Returns 0 when the
    outline is absent on too much of the boundary (``MIN_OUTLINE_COVER``), and
    ``FALLBACK_STROKE`` when there are too few usable samples to measure.
    """
    prof = _stroke_profile(gray, interior, max_r, ignore_dt, ignore_r)
    runs = prof["runs"]
    n = prof["n"]
    if prof["coverage"] < MIN_OUTLINE_COVER:
        return 0
    need = max(6, int(0.15 * n))
    src = runs
    if prof["clean"].size and int(prof["clean"].sum()) >= need:
        src = runs[prof["clean"]]
    if src.size < need:
        return FALLBACK_STROKE
    return int(np.clip(round(float(np.median(src))), 0, max_r))


def expand_to_outer(interior: np.ndarray, k: int, gray: np.ndarray | None = None) -> np.ndarray:
    """Expand interior mask to outer boundary of the outline stroke.

    If ``gray`` is provided, uses morphological gradient watershed to snap
    the boundary precisely to the outer edge of the ink stroke, followed by
    SDF smoothing. Otherwise falls back to isotropic dilation.
    """
    m = (interior > 0).astype(np.uint8)
    r = int(max(1, round(k)))
    if gray is not None and m.any():
        pad = min(3, max(1, r))
        band_in = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*max(0, r - pad)+1, 2*max(0, r - pad)+1)))
        band_out = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*(r + pad)+1, 2*(r + pad)+1)))
        ys, xs = np.where(band_out > 0)
        if len(xs) > 0:
            x1, y1 = max(0, xs.min() - 5), max(0, ys.min() - 5)
            x2, y2 = min(gray.shape[1], xs.max() + 6), min(gray.shape[0], ys.max() + 6)
            sub_g = gray[y1:y2, x1:x2]
            sub_in = band_in[y1:y2, x1:x2]
            sub_out = band_out[y1:y2, x1:x2]
            grad = cv2.morphologyEx(sub_g, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
            markers = np.zeros_like(sub_g, dtype=np.int32)
            markers[sub_in > 0] = 1
            markers[sub_out == 0] = 2
            cv2.watershed(cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR), markers)
            snapped = np.zeros_like(gray, dtype=np.uint8)
            snapped[y1:y2, x1:x2] = (markers == 1).astype(np.uint8) * 255
            return smooth_mask(fill_holes(snapped))

    cur = m
    for _ in range(max(0, k)):
        cur = cv2.dilate(cur, ELL3)
    return smooth_mask(fill_holes(cur.astype(np.uint8) * 255))


def _max_cross_width(frag: np.ndarray, origin: np.ndarray, axis: np.ndarray,
                     bins: int = 16) -> float:
    """Max cross-section width of `frag` along `axis`, in pixels. Bin counts
    are bin-length normalised: raw counts measure bin AREA, which skews the
    frag-vs-mask comparison when their axial depths differ."""
    ys, xs = np.where(frag)
    if ys.size == 0:
        return 0.0
    t = (xs - origin[0]) * axis[0] + (ys - origin[1]) * axis[1]
    t = t - t.min()
    depth = max(1.0, float(t.max()))
    idx = np.clip((t / depth * bins).astype(int), 0, bins - 1)
    return float(np.bincount(idx, minlength=bins).max()) / (depth / bins)


def _narrows_to_tip(frag: np.ndarray, origin: np.ndarray, axis: np.ndarray,
                    bins: int = 12) -> bool:
    """True when `frag` is tail-like: its widest cross-section sits AT the
    cut line and the width tapers toward the tip.

    A real speech-bubble tail is widest at the cut and narrows to the tip.
    A body wedge cut by an angular notch is widest in the MIDDLE of its
    profile (the cut runs along the balloon body, page 19, bubble
    "Я же говорю...") - such pieces stay in the mask.

    `axis` points from the cut line toward the piece tip.
    """
    ys, xs = np.where(frag)
    if ys.size == 0:
        return True
    dx = xs - origin[0]
    dy = ys - origin[1]
    t = dx * axis[0] + dy * axis[1]
    t = t - t.min()
    depth = float(t.max())
    if depth < 1.0:
        return True  # degenerate sliver: cut as before
    idx = np.clip((t / depth * bins).astype(int), 0, bins - 1)
    widths = np.bincount(idx, minlength=bins).astype(float)
    if widths.argmax() >= bins // 3:
        return False  # widest away from the cut: a wedge along the body
    q = max(1, bins // 4)
    base = widths[:q].mean()
    tip = widths[-q:].mean()
    return tip < base * 0.65


def geodesic_distance_tail(mask: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
    """Compute exact 8-connected geodesic distance inside binary mask from seed_mask."""
    H, W = mask.shape
    dist = np.full((H, W), np.inf, dtype=np.float32)
    ys, xs = np.where(seed_mask & mask)
    if len(ys) == 0:
        return dist
    pq = []
    for y, x in zip(ys, xs):
        dist[y, x] = 0.0
        heapq.heappush(pq, (0.0, y, x))
    moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
             (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    while pq:
        d, y, x = heapq.heappop(pq)
        if d > dist[y, x]:
            continue
        for dy, dx, w in moves:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and mask[ny, nx]:
                nd = d + w
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    heapq.heappush(pq, (nd, ny, nx))
    return dist


def extract_tail_robust(white_region: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int] | None, tuple[int, int] | None, float, np.ndarray | None, np.ndarray]:
    """Robust tail separation using morphological opening and geodesic distance.

    1. Fills holes in the interior white region (e.g. from internal text).
    2. Performs morphological opening with r ~ 0.45 * r_inscribed (distance transform max)
       so the tail cleanly detaches from the convex balloon body.
    3. Finds tail components that touch the dilated body, with area >= 35 px.
    4. Computes geodesic distance inside the tail from the junction base seed.
    5. Returns (tail_mask, base_point, tip_point, L_tail, geodesic_dist_map, body_mask).
    """
    white_filled = fill_holes(white_region)
    dt = cv2.distanceTransform(white_filled, cv2.DIST_L2, 5)
    rmax = float(dt.max())
    if rmax < 8.0:
        return None, None, None, 0.0, None, white_filled

    r = max(4, int(round(0.45 * rmax)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    body = cv2.morphologyEx(white_filled, cv2.MORPH_OPEN, k)
    nb, lb, sb, _ = cv2.connectedComponentsWithStats(body)
    if nb <= 1:
        return None, None, None, 0.0, None, white_filled
    main_idx = 1 + np.argmax(sb[1:, cv2.CC_STAT_AREA])
    body = (lb == main_idx).astype(np.uint8) * 255

    tail_candidates = white_filled & (~body)
    k_touch = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    body_dil = cv2.dilate(body, k_touch)

    nt, lt, st, _ = cv2.connectedComponentsWithStats(tail_candidates)
    best_tail = None
    best_L = 0.0
    best_tip = None
    best_base = None
    best_gdist = None

    for c in range(1, nt):
        cmask = (lt == c).astype(np.uint8)
        if not (cmask & (body_dil > 0)).any() or st[c, cv2.CC_STAT_AREA] < 35:
            continue
        base_seed = cmask & (body_dil > 0)
        if not base_seed.any():
            continue
        gdist = geodesic_distance_tail(cmask > 0, base_seed > 0)
        valid = gdist[cmask > 0]
        finite = valid[np.isfinite(valid)]
        if len(finite) == 0:
            continue
        L = float(finite.max())
        if L > best_L and L >= 10.0:
            best_L = L
            best_tail = cmask
            best_gdist = gdist
            tip_idx = np.where(gdist == L)
            best_tip = (int(tip_idx[1][0]), int(tip_idx[0][0]))
            curr_bys, curr_bxs = np.where(base_seed > 0)
            best_base = (int(round(float(curr_bxs.mean()))), int(round(float(curr_bys.mean()))))

    return best_tail, best_base, best_tip, best_L, best_gdist, body


def trim_fragments(outer: np.ndarray, text_xyxy, thresh: float = 0.22,
                   max_frag_frac: float = 0.4, min_cont: float = 0.85,
                   cut_fragments: bool = False):
    """Drop mask regions beyond deep convexity-defect necks (tails, merged blobs).

    A deep defect marks a neck where the mask protrudes away from the body
    (a speech-bubble tail, or a neighbouring white region the recovery leaked
    into). Tail trimming cuts across the neck between the defect notches
    (paired defects at the tail tip, or perpendicular to the protrusion direction
    for deep unpaired defects). The side away from the mask centroid is discarded
    and left as original pixels (never expanded, never repainted).

    Guards: a candidate cut is skipped when it would remove more than
    ``max_frag_frac`` of the mask or drop the text containment below
    ``min_cont``. Returns ``(kept, fragments, stats)``; when nothing passes
    the guards the original mask comes back untouched.
    """
    mask = (outer > 0).astype(np.uint8)
    orig_cont = containment(mask, text_xyxy)
    stats = {"trimmed": False, "fragments": 0.0, "containment": orig_cont}
    if mask.sum() == 0:
        return outer, np.zeros_like(mask), stats

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return outer, np.zeros_like(mask), stats
    c = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(c, returnPoints=False)
    if hull is None or len(hull) < 3:
        return outer, np.zeros_like(mask), stats
    defects = cv2.convexityDefects(c, hull)
    if defects is None:
        return outer, np.zeros_like(mask), stats

    H, W = mask.shape
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dmax = max(1.0, float(dt.max()))
    ys, xs = np.where(mask > 0)
    centre = np.array([float(xs.mean()), float(ys.mean())])
    total = int(mask.sum())
    yy, xx = np.mgrid[0:H, 0:W]

    kept = mask.copy()
    fragments = np.zeros_like(mask)
    frag_px = 0
    handled_defects = set()

    # Pass 1: paired defects sharing a tail tip vertex on the convex hull
    for i in range(len(defects)):
        if i in handled_defects:
            continue
        d1 = defects[i, 0]
        p_tip1 = c[int(d1[1])][0].astype(float)
        depth1 = float(d1[3]) / 256.0
        for j in range(len(defects)):
            if i == j or j in handled_defects:
                continue
            d2 = defects[j, 0]
            p_tip2 = c[int(d2[0])][0].astype(float)
            depth2 = float(d2[3]) / 256.0
            if np.linalg.norm(p_tip1 - p_tip2) <= max(16.0, 0.15 * dmax):
                if depth1 >= 4.0 and depth2 >= 4.0 and max(depth1, depth2) / dmax >= 0.16:
                    tip_pt = (p_tip1 + p_tip2) / 2.0
                    far1 = c[int(d1[2])][0].astype(float)
                    far2 = c[int(d2[2])][0].astype(float)

                    # Ensure tip protrudes farther from center than the notches
                    dtip = np.linalg.norm(tip_pt - centre)
                    if dtip <= np.linalg.norm(far1 - centre) or dtip <= np.linalg.norm(far2 - centre):
                        continue

                    v = far2 - far1
                    vn = float(np.linalg.norm(v))
                    if vn < 1e-6:
                        continue
                    n = np.array([-v[1], v[0]]) / vn
                    if np.dot(n, tip_pt - far1) < 0:
                        n = -n

                    side = n[0] * (xx - far1[0]) + n[1] * (yy - far1[1])
                    frag = (kept > 0) & (side > 0)
                    area = int(frag.sum())
                    if area == 0 or area > max_frag_frac * total:
                        continue
                    trial = kept & (frag == 0)
                    if containment(trial, text_xyxy) < min(min_cont, orig_cont):
                        continue
                    if not _narrows_to_tip(frag, far1, n):
                        continue  # a widening body wedge, not a tail
                    # a tail is much narrower than the balloon itself; a cut
                    # fragment as wide as the mask is a body piece
                    if _max_cross_width(frag, far1, n) > \
                            0.45 * _max_cross_width(kept, far1, n):
                        continue

                    kept = trial
                    fragments |= frag
                    frag_px += area
                    handled_defects.add(i)
                    handled_defects.add(j)

    # Pass 2: unpaired deep defects (e.g. leaked blob or single notch)
    for i in range(len(defects)):
        if i in handled_defects:
            continue
        d = defects[i, 0]
        depth = float(d[3]) / 256.0
        if depth < 6.0 or depth / dmax < thresh:
            continue
        p0 = c[int(d[0])][0].astype(float)
        p1 = c[int(d[1])][0].astype(float)
        far = c[int(d[2])][0].astype(float)

        dist0 = np.linalg.norm(p0 - centre)
        dist1 = np.linalg.norm(p1 - centre)
        tip_pt = p1 if dist1 > dist0 else p0
        dist_tip = max(dist0, dist1)
        dist_far = np.linalg.norm(far - centre)
        if dist_tip <= dist_far:
            continue

        n = tip_pt - far
        vn = float(np.linalg.norm(n))
        if vn < 1e-6:
            continue
        n /= vn

        side = n[0] * (xx - far[0]) + n[1] * (yy - far[1])
        frag = (kept > 0) & (side > 0)
        area = int(frag.sum())
        if area == 0 or area > max_frag_frac * total:
            continue
        trial = kept & (frag == 0)
        if containment(trial, text_xyxy) < min(min_cont, orig_cont):
            continue
        if not _narrows_to_tip(frag, far, n):
            continue  # a widening body wedge, not a tail
        if _max_cross_width(frag, far, n) > \
                0.45 * _max_cross_width(kept, far, n):
            continue  # a cut fragment as wide as the mask is a body piece

        kept = trial
        fragments |= frag
        frag_px += area

    if frag_px == 0:
        return outer, np.zeros_like(mask), stats
    stats = {
        "trimmed": True,
        "fragments": round(100.0 * frag_px / total, 1),
        "containment": round(containment(kept, text_xyxy), 3),
    }
    return (kept.astype(np.uint8) * 255 if cut_fragments else outer.copy()), fragments, stats


MERGE_COVER = 0.3  # neighbour-text containment above this means one merged blob


def _segments_intersect(p1, p2, p3, p4) -> bool:
    """Return True if segment p1-p2 strictly or weakly intersects p3-p4."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def split_merged(merged: np.ndarray, gray: np.ndarray, text_xyxy,
                 others, return_reason: bool = False) -> tuple:
    """Split a merged white mask so only the selected text's balloon is kept.

    Uses topological watershed on inverted distance-transform relief of the merged mask,
    with compact seeds positioned at deepest interior points within text boxes.
    Falls back to convexity defects cut across the neck if watershed fails.
    """
    H, W = merged.shape
    sel = tuple(int(v) for v in text_xyxy)
    near = []
    w = sel[2] - sel[0]
    h = sel[3] - sel[1]
    cx = (sel[0] + sel[2]) / 2.0
    cy = (sel[1] + sel[3]) / 2.0
    for o in others:
        o = tuple(int(v) for v in o)
        if o == sel:
            continue
        ox = (o[0] + o[2]) / 2.0
        oy = (o[1] + o[3]) / 2.0
        # Include if geometrically close OR if inside the same merged white blob
        if (abs(ox - cx) < 2 * w + 120 and abs(oy - cy) < 2 * h + 120) or containment(merged, o) > 0.08:
            near.append(o)

    if not near:
        return (merged, None, "no_near_marker") if return_reason else (merged, None)

    xs = [sel[0], sel[2]] + [o[0] for o in near] + [o[2] for o in near]
    ys = [sel[1], sel[3]] + [o[1] for o in near] + [o[3] for o in near]
    x1, y1 = max(0, min(xs) - 30), max(0, min(ys) - 30)
    x2, y2 = min(W, max(xs) + 30), min(H, max(ys) + 30)
    g = gray[y1:y2, x1:x2]
    m_crop = (merged[y1:y2, x1:x2] > 0).astype(np.uint8)

    # 2.1: Inverted distance transform relief for watershed (valleys at lobe centers, ridge at neck)
    dt_merged = cv2.distanceTransform(m_crop, cv2.DIST_L2, 5)
    max_dt = float(dt_merged.max()) if dt_merged.any() else 1.0
    if max_dt > 0:
        topo_gray = np.clip((max_dt - dt_merged) / max_dt * 255.0, 0, 255).astype(np.uint8)
    else:
        topo_gray = np.zeros_like(m_crop, dtype=np.uint8)
    topo_bgr = cv2.cvtColor(topo_gray, cv2.COLOR_GRAY2BGR)

    markers = np.zeros((y2 - y1, x2 - x1), np.int32)

    # 2.2: Compact seed markers at deepest point inside each text box
    def put_seed(o, val):
        ox1, oy1 = max(0, o[0] - x1), max(0, o[1] - y1)
        ox2, oy2 = min(x2 - x1, o[2] - x1), min(y2 - y1, o[3] - y1)
        if ox2 <= ox1 or oy2 <= oy1:
            return False
        box_dt = dt_merged[oy1:oy2, ox1:ox2]
        if box_dt.any():
            max_pos = np.unravel_index(np.argmax(box_dt), box_dt.shape)
            sy = oy1 + int(max_pos[0])
            sx = ox1 + int(max_pos[1])
        else:
            sx = int((ox1 + ox2) / 2)
            sy = int((oy1 + oy2) / 2)
        r = 3
        sy1, sy2 = max(0, sy - r), min(y2 - y1, sy + r + 1)
        sx1, sx2 = max(0, sx - r), min(x2 - x1, sx + r + 1)
        if sx2 > sx1 and sy2 > sy1 and not (markers[sy1:sy2, sx1:sx2] != 0).any():
            markers[sy1:sy2, sx1:sx2] = val
            return True
        return False

    put_seed(sel, 1)
    n_mark = 1
    for i, o in enumerate(near):
        if put_seed(o, i + 2):
            n_mark += 1
    if n_mark < 2:
        return (merged, None, "n_mark < 2") if return_reason else (merged, None)

    # 2.3: Ink walls and outer boundary walls outside seeds
    boxes = cv2.dilate((markers != 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    ink = (g < DARK_STROKE).astype(np.uint8)
    outer_wall = (m_crop == 0).astype(np.uint8)
    markers[(ink > 0) & (boxes == 0)] = 99
    markers[(outer_wall > 0) & (boxes == 0)] = 99

    cv2.watershed(topo_bgr, markers)
    m1 = (markers == 1).astype(np.uint8)
    moth = (((markers >= 2) & (markers != 99)).astype(np.uint8))
    k5 = np.ones((5, 5), np.uint8)
    seam = (cv2.dilate(m1, k5) & cv2.dilate(moth, k5)).astype(bool)
    keep = np.zeros_like(merged)
    keep[y1:y2, x1:x2] = m1
    keep = keep & (merged > 0).astype(np.uint8)

    # 2.4: Fallback on convexity defects if watershed failed
    if not keep.any() or containment(keep.astype(np.uint8) * 255, sel) < 0.5:
        cnts, _ = cv2.findContours(m_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = cnts[0]
            hull = cv2.convexHull(cnt, returnPoints=False)
            if len(cnt) > 3 and hull is not None and len(hull) > 3:
                defects = cv2.convexityDefects(cnt, hull)
                if defects is not None:
                    min_dim = min(x2 - x1, y2 - y1)
                    cand_pts = []
                    for d in defects:
                        s_idx, e_idx, f_idx, fix_depth = d[0]
                        depth = fix_depth / 256.0
                        if depth >= 0.08 * min_dim:
                            cand_pts.append((tuple(cnt[f_idx][0]), depth))

                    if len(cand_pts) >= 2 and near:
                        sel_c = ((sel[0] + sel[2]) / 2.0 - x1, (sel[1] + sel[3]) / 2.0 - y1)
                        near_c = ((near[0][0] + near[0][2]) / 2.0 - x1, (near[0][1] + near[0][3]) / 2.0 - y1)
                        for i1 in range(len(cand_pts)):
                            for i2 in range(i1 + 1, len(cand_pts)):
                                p1 = cand_pts[i1][0]
                                p2 = cand_pts[i2][0]
                                if _segments_intersect(p1, p2, sel_c, near_c):
                                    cut_mask_crop = np.zeros_like(m_crop)
                                    cv2.line(cut_mask_crop, p1, p2, 255, 3)
                                    split_crop = m_crop.copy()
                                    split_crop[cut_mask_crop > 0] = 0
                                    n_c, l_c, s_c, c_c = cv2.connectedComponentsWithStats(split_crop)
                                    iy = int(np.clip(round(sel_c[1]), 0, y2 - y1 - 1))
                                    ix = int(np.clip(round(sel_c[0]), 0, x2 - x1 - 1))
                                    label_sel = l_c[iy, ix]
                                    if label_sel > 0:
                                        keep_defect = (l_c == label_sel).astype(np.uint8) * 255
                                        if containment(keep_defect, (sel[0] - x1, sel[1] - y1, sel[2] - x1, sel[3] - y1)) >= 0.5:
                                            keep_full = np.zeros_like(merged)
                                            keep_full[y1:y2, x1:x2] = (keep_defect > 0).astype(np.uint8)
                                            cut_full = np.zeros_like(merged)
                                            cut_full[y1:y2, x1:x2] = cut_mask_crop
                                            return (keep_full.astype(np.uint8) * 255, cut_full, "success_defect") if return_reason else (keep_full.astype(np.uint8) * 255, cut_full)

        return (merged, None, "containment < 0.5") if return_reason else (merged, None)

    cut = np.zeros_like(merged)
    cut[y1:y2, x1:x2] = seam.astype(np.uint8) * 255
    res_keep = keep.astype(np.uint8) * 255
    return (res_keep, cut, "success") if return_reason else (res_keep, cut)


def plausible_size(inner: np.ndarray, text_xyxy, bubble_xyxy) -> bool:
    """Reject page-fill masks: a balloon interior cannot dwarf its own box."""
    area = int((inner > 0).sum())
    if area == 0:
        return False
    tx1, ty1, tx2, ty2 = (int(v) for v in text_xyxy)
    t_area = max(1, (tx2 - tx1) * (ty2 - ty1))
    if area > MAX_INNER_FRAC * t_area:
        return False
    if bubble_xyxy is not None and not np.array_equal(
            np.asarray(bubble_xyxy, dtype=int), np.asarray(text_xyxy, dtype=int)):
        bx1, by1, bx2, by2 = (int(v) for v in bubble_xyxy)
        b_area = max(1, (bx2 - bx1) * (by2 - by1))
        if area > MAX_INNER_VS_BOX * b_area:
            return False
    return True


def has_bubble_box(text_xyxy, bubble_xyxy) -> bool:
    """True when the detector/user gave a box enclosing the text.

    This is the strongest balloon prior the pipeline holds. Text printed
    directly on the page background (credits, captions, signs, onomatopoeia)
    is classified ``text_free`` and carries no bubble box - its light
    surroundings are geometrically indistinguishable from an enclosed balloon,
    so the only safe answer is to refuse instead of flooding the panel white.
    A box equal to the text box is accepted: the detector emits that for small
    SFX balloons, and it is what a user-drawn rectangle produces.
    """
    if bubble_xyxy is None:
        return False
    t = np.asarray(text_xyxy, dtype=int)
    b = np.asarray(bubble_xyxy, dtype=int)
    slack = 3
    return (b[0] - slack <= t[0] and b[1] - slack <= t[1]
            and b[2] + slack >= t[2] and b[3] + slack >= t[3])


def estimate_fill(rgb: np.ndarray, inner: np.ndarray,
                  gray: np.ndarray) -> tuple[int, int, int]:
    """Flat colour of the balloon interior (median of its light pixels).

    A bubble is repainted with a flat fill; using a hard-coded white destroyed
    cream / yellow / red balloons. The median is taken over interior pixels
    that pass the interior grey threshold, so glyph pixels do not drag it
    towards black. Very light interiors snap to pure white so white balloons
    keep a clean plate instead of a faintly grey one.
    """
    m = (inner > 0) & (gray >= WHITE)
    px = rgb[m]
    if px.shape[0] < 20:
        return (255, 255, 255)
    med = np.median(px, axis=0)
    if float(med.min()) >= NEAR_WHITE:
        return (255, 255, 255)
    return tuple(int(round(float(v))) for v in med)


def ink_inner_snap(mask: np.ndarray, gray: np.ndarray, text_xyxy,
                   fill_gray: float = 255.0, snap_dist: int = 3,
                   dark_margin: float = 35.0) -> np.ndarray:
    """Geodesic snap of bubble interior to the ink outline wall.

    1. Cuts mask along closed ink barrier (gray < fill_gray - dark_margin).
    2. Keeps strictly the connected component containing text seed,
       eliminating any islands in neighboring bubbles or panel gutters.
    3. Dilates up to snap_dist px stopping strictly at ink pixels.
    4. Fills holes and applies continuous SDF level-set smoothing.
    """
    if mask is None or not mask.any():
        return mask
    ink_raw = (gray < (fill_gray - dark_margin)).astype(np.uint8)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    ink = cv2.morphologyEx(ink_raw, cv2.MORPH_CLOSE, k3)

    cut_mask = np.where(ink > 0, 0, mask).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cut_mask, connectivity=8)
    if num_labels <= 1:
        return mask
    tx1, ty1, tx2, ty2 = (int(v) for v in text_xyxy)
    H, W = mask.shape
    tx1, ty1 = max(0, tx1), max(0, ty1)
    tx2, ty2 = min(W, tx2), min(H, ty2)
    t_crop = labels[ty1:ty2, tx1:tx2]
    counts = np.bincount(t_crop.flatten(), minlength=num_labels)
    counts[0] = 0
    best_label = int(np.argmax(counts)) if len(counts) > 1 and counts.max() > 0 else 0
    if best_label == 0:
        return mask
    snapped = (labels == best_label).astype(np.uint8) * 255

    for _ in range(snap_dist):
        dilated = cv2.dilate(snapped, k3)
        snapped = np.where(ink == 0, dilated, snapped)

    return smooth_mask(fill_holes(snapped))


def find_panel_borders(gray: np.ndarray, mask: np.ndarray, dark_thresh: int = 70) -> dict[str, int]:
    """Detect straight panel frame borders that the bubble touches or rests against.

    When a bubble rests against a continuous panel border (e.g. at the right edge
    of a frame or top/bottom border), expanding the mask isotropically would leak
    past the frame line into the gutter. Furthermore, repainting an outline across
    that border would draw an artificial round arc over the straight panel line.

    Returns a dict with detected borders, e.g. {'right': 596, 'top': 123}.
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return {}
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    h_bubble = y_max - y_min + 1
    w_bubble = x_max - x_min + 1
    H, W = gray.shape

    borders: dict[str, int] = {}
    # 1. Right edge
    for x in range(x_max - 2, min(W, x_max + 4)):
        in_b = np.sum(gray[y_min:y_max+1, x] < dark_thresh)
        above = np.sum(gray[max(0, y_min - 60):y_min, x] < dark_thresh)
        below = np.sum(gray[y_max+1:min(H, y_max + 61), x] < dark_thresh)
        line_above = (above >= 20) and (
            (np.sum(gray[max(0, y_min - 60):y_min, max(0, x - 8)] > dark_thresh) > 10) or
            (np.sum(gray[max(0, y_min - 60):y_min, min(W - 1, x + 8)] > dark_thresh) > 10)
        )
        line_below = (below >= 20) and (
            (np.sum(gray[y_max+1:min(H, y_max + 61), max(0, x - 8)] > dark_thresh) > 10) or
            (np.sum(gray[y_max+1:min(H, y_max + 61), min(W - 1, x + 8)] > dark_thresh) > 10)
        )
        if in_b >= 0.45 * h_bubble and (line_above or line_below):
            borders["right"] = x
            break

    # 2. Left edge
    for x in range(max(0, x_min - 3), x_min + 3):
        in_b = np.sum(gray[y_min:y_max+1, x] < dark_thresh)
        above = np.sum(gray[max(0, y_min - 60):y_min, x] < dark_thresh)
        below = np.sum(gray[y_max+1:min(H, y_max + 61), x] < dark_thresh)
        line_above = (above >= 20) and (
            (np.sum(gray[max(0, y_min - 60):y_min, max(0, x - 8)] > dark_thresh) > 10) or
            (np.sum(gray[max(0, y_min - 60):y_min, min(W - 1, x + 8)] > dark_thresh) > 10)
        )
        line_below = (below >= 20) and (
            (np.sum(gray[y_max+1:min(H, y_max + 61), max(0, x - 8)] > dark_thresh) > 10) or
            (np.sum(gray[y_max+1:min(H, y_max + 61), min(W - 1, x + 8)] > dark_thresh) > 10)
        )
        if in_b >= 0.45 * h_bubble and (line_above or line_below):
            borders["left"] = x
            break

    # 3. Top edge
    for y in range(max(0, y_min - 3), y_min + 3):
        in_b = np.sum(gray[y, x_min:x_max+1] < dark_thresh)
        left = np.sum(gray[y, max(0, x_min - 60):x_min] < dark_thresh)
        right = np.sum(gray[y, x_max+1:min(W, x_max + 61)] < dark_thresh)
        line_left = (left >= 20) and (
            (np.sum(gray[max(0, y - 8), max(0, x_min - 60):x_min] > dark_thresh) > 10) or
            (np.sum(gray[min(H - 1, y + 8), max(0, x_min - 60):x_min] > dark_thresh) > 10)
        )
        line_right = (right >= 20) and (
            (np.sum(gray[max(0, y - 8), x_max+1:min(W, x_max + 61)] > dark_thresh) > 10) or
            (np.sum(gray[min(H - 1, y + 8), x_max+1:min(W, x_max + 61)] > dark_thresh) > 10)
        )
        if in_b >= 0.45 * w_bubble and (line_left or line_right):
            borders["top"] = y
            break

    # 4. Bottom edge
    for y in range(y_max - 2, min(H, y_max + 4)):
        in_b = np.sum(gray[y, x_min:x_max+1] < dark_thresh)
        left = np.sum(gray[y, max(0, x_min - 60):x_min] < dark_thresh)
        right = np.sum(gray[y, x_max+1:min(W, x_max + 61)] < dark_thresh)
        line_left = (left >= 20) and (
            (np.sum(gray[max(0, y - 8), max(0, x_min - 60):x_min] > dark_thresh) > 10) or
            (np.sum(gray[min(H - 1, y + 8), max(0, x_min - 60):x_min] > dark_thresh) > 10)
        )
        line_right = (right >= 20) and (
            (np.sum(gray[max(0, y - 8), x_max+1:min(W, x_max + 61)] > dark_thresh) > 10) or
            (np.sum(gray[min(H - 1, y + 8), x_max+1:min(W, x_max + 61)] > dark_thresh) > 10)
        )
        if in_b >= 0.45 * w_bubble and (line_left or line_right):
            borders["bottom"] = y
            break

    return borders


def recover_bubble(rgb: np.ndarray, text_xyxy, bubble_xyxy=None,
                   text_mask=None, other_texts=None) -> dict | None:
    """Recommended path: C -> Cx, falling back to C2 -> C2x.

    Returns ``{"interior", "outer", "fragments", "stroke_w", "method", "fill",
    "trim", "split"}`` or ``None`` when no plausible bubble was found.
    ``stroke_w`` is the measured outline width in px; ``outer`` is the body
    mask after tail/fragment trimming, ``fragments`` marks what was cut,
    ``fill`` is the interior colour, ``split`` tells whether a merged blob
    was cut away from a neighbouring balloon.

    ``other_texts`` lists the remaining text boxes on the page: when the
    white component around this text also covers a neighbour (adjacent
    balloons joined by a neck), the blob is watershed-split and only this
    text's basin is kept.

    Two guards separate a balloon from the page background before any repaint:
    the interior must be plausibly sized (``plausible_size``) and must sit on an
    ink outline (``measure_stroke_width`` >= ``MIN_STROKE``). Without them a
    white page margin / caption strip was classified as a bubble and the
    expander flooded the panel with white.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    others = [tuple(int(v) for v in o) for o in (other_texts or [])]
    roi = (_union_roi(text_xyxy, others, gray.shape, bubble_xyxy=bubble_xyxy)
           if others else None)
    inner = interior_white(gray, text_xyxy, bubble_xyxy, roi)
    if inner is not None and containment(inner, text_xyxy) < 0.5:
        inner = None  # the white blob found is not the bubble around this text

    if inner is not None:
        method = "C->Cx"
    else:
        inner = interior_color(rgb, gray, text_xyxy, bubble_xyxy, text_mask, roi)
        if inner is not None and containment(inner, text_xyxy) < 0.5:
            inner = None
        method = "C2->C2x"
    if inner is None:
        return None
    if not has_bubble_box(text_xyxy, bubble_xyxy):
        return None  # no balloon prior: page background / open art

    split = False
    ignore_dt = None
    cut = None
    split_reason = "not_called"
    sel_box = tuple(int(v) for v in text_xyxy)
    merged_pre = inner.copy() if inner is not None else None
    if others and any(containment(inner, o) > MERGE_COVER
                     for o in others if tuple(int(v) for v in o) != sel_box):
        inner, cut, split_reason = split_merged(inner, gray, text_xyxy, others, return_reason=True)
        if cut is not None:
            split = True
            ignore_dt = cv2.distanceTransform(
                (cut == 0).astype(np.uint8), cv2.DIST_L2, 5)
    if not plausible_size(inner, text_xyxy, bubble_xyxy):
        return None

    # Geodesic ink-inner snap: clean boundary and stop at ink stroke
    fill_pre = estimate_fill(rgb, inner, gray)
    fill_g = 0.299 * fill_pre[0] + 0.587 * fill_pre[1] + 0.114 * fill_pre[2]
    inner = ink_inner_snap(inner, gray, text_xyxy, fill_gray=fill_g)
    if not inner.any():
        return None

    stroke_w = measure_stroke_width(gray, inner, ignore_dt=ignore_dt)
    if stroke_w < MIN_STROKE:
        # no ink outline -> page background / screentone, not a balloon
        return None
    outer = expand_to_outer(inner, stroke_w, gray=gray)
    if not outer.any():
        return None
    outer, _, _ = trim_fragments(outer, text_xyxy, cut_fragments=False)

    # Robust whole-tail extraction via morphological opening & geodesic distance
    tail, base_pt, tip_pt, L_tail, gdist, body_mask = extract_tail_robust(inner)
    fragments = tail if tail is not None else np.zeros_like(inner)
    tail_info = (tail, base_pt, tip_pt, L_tail, gdist, body_mask)
    trim_stats = {
        "trimmed": False,
        "fragments": float(fragments.sum()),
        "containment": containment(outer, text_xyxy),
        "L_tail": L_tail,
    }

    borders = find_panel_borders(gray, outer)
    return {
        "interior": inner,
        "outer": outer,
        "fragments": fragments,
        "tail_info": tail_info,
        "stroke_w": stroke_w,
        "method": method,
        "fill": estimate_fill(rgb, inner, gray),
        "trim": trim_stats,
        "split": split,
        "borders": borders,
        "other_texts": others,
        "merged": merged_pre,
        "keep": inner,
        "cut": cut,
        "split_reason": split_reason,
    }


# ------------------------------------------------------------------ expansion
def expand_mask(outer: np.ndarray, px: int, borders: dict[str, int] | None = None,
                fragments: np.ndarray | None = None, sigma: float = 3.8,
                barrier_mask: np.ndarray | None = None) -> np.ndarray:
    """Grow the bubble mask by ``px`` px (isotropic), clamped at panel borders.

    Smoothly expands the bubble body in continuous Signed Distance Field (SDF) space,
    uniting with unexpanded tail fragments (expand = 0) via smooth SDF union (smax).
    """
    if px <= 0:
        return outer.copy()
    has_tail = fragments is not None and (fragments > 0).any()
    body = (outer > 0) & (fragments == 0) if has_tail else (outer > 0)
    if not body.any():
        body = (outer > 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    body_exp = cv2.dilate(body.astype(np.uint8) * 255, kernel)

    m_body = (body_exp > 0).astype(np.uint8)
    dt_in_body = cv2.distanceTransform(m_body, cv2.DIST_L2, 5)
    dt_out_body = cv2.distanceTransform((m_body == 0).astype(np.uint8), cv2.DIST_L2, 5)
    sdf_body = dt_in_body - dt_out_body

    if fragments is not None and (fragments > 0).any():
        m_tail = (fragments > 0).astype(np.uint8)
        dt_in_tail = cv2.distanceTransform(m_tail, cv2.DIST_L2, 5)
        dt_out_tail = cv2.distanceTransform((m_tail == 0).astype(np.uint8), cv2.DIST_L2, 5)
        sdf_tail = dt_in_tail - dt_out_tail
        k = max(8.0, 2.0 * float(px))
        h = np.clip(0.5 + 0.5 * (sdf_body - sdf_tail) / k, 0.0, 1.0)
        sdf = h * sdf_body + (1.0 - h) * sdf_tail + k * h * (1.0 - h)
    else:
        sdf = sdf_body

    if sigma > 0:
        sdf = cv2.GaussianBlur(sdf, (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    expanded = (sdf >= 0.0).astype(np.uint8) * 255
    res = fill_holes(expanded)

    if borders:
        if "right" in borders:
            res[:, borders["right"] + 1:] = 0
        if "left" in borders:
            res[:, :borders["left"]] = 0
        if "top" in borders:
            res[:borders["top"], :] = 0
        if "bottom" in borders:
            res[borders["bottom"] + 1:, :] = 0

    if barrier_mask is not None and (barrier_mask > 0).any():
        res[barrier_mask > 0] = 0

    return res


def repaint(rgb: np.ndarray, expanded: np.ndarray, stroke_r: int,
            fill: tuple[int, int, int] = (255, 255, 255),
            sigma: float = 0.8) -> np.ndarray:
    """Flat fill + outline ring at exactly ``stroke_r`` px (variant B from Stage 7).

    ``fill`` is the interior colour from ``estimate_fill`` (defaults to white),
    so cream / tinted balloons keep their tone instead of being flattened white.

    The ring is ``stroke_r`` deep from the mask edge: a distance transform of
    the mask gives every interior pixel its depth from the boundary, and the
    ring alpha ramps 1 -> 0 across the outermost pixel
    (``clip(stroke_r + 1 - dist)``). The dark core (alpha > 0.5) is therefore
    exactly ``stroke_r`` px wide everywhere - the supersampled
    ``expanded - erode(expanded, r)`` band it replaces picked up a sub-pixel
    phase of the boundary through INTER_AREA and rendered 3-7 px for a 4 px
    stroke. The blurred tail of the ring is multiplied by the softly blurred
    mask, so the alpha fades to zero at the smoothed mask boundary: nothing
    bleeds in from the background and no fill-coloured halo is painted over
    it. A slight blur keeps the edge anti-aliased and comic-crisp.
    """
    out = rgb.copy()
    m = (expanded > 0)
    if not m.any():
        return out
    f = tuple(int(np.clip(v, 0, 255)) for v in fill)
    r = int(stroke_r)
    if r <= 0:
        out[m] = f
        return out  # no dark outline on this bubble: repaint the fill only

    x1, y1, x2, y2 = mask_bbox(expanded, pad=r + 6, shape=rgb.shape[:2])
    sub = out[y1:y2, x1:x2]
    subm = m[y1:y2, x1:x2]
    sub[subm] = f

    dist = cv2.distanceTransform(subm.astype(np.uint8), cv2.DIST_L2, 5)
    alpha = np.clip(r + 1.0 - dist, 0.0, 1.0).astype(np.float32)
    alpha[~subm] = 0.0  # dist is 0 outside the mask: keep the ring inside it
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)

    # The blurred ring still leaks a tail ~1px outside the mask that darkens
    # light background art. Multiply by the mask blurred with a NARROW
    # gaussian (0.5): the tail is suppressed to ~0.03 (invisible) while the
    # fringe inside stays anti-aliased - no bleed-in, no fill-coloured halo.
    m_soft = cv2.GaussianBlur(subm.astype(np.float32), (0, 0), 0.5)
    alpha = alpha * m_soft

    a = alpha[..., None]
    sub[:] = (sub * (1 - a)).astype(np.uint8)
    return out


def repaint_transplant(rgb: np.ndarray, outer: np.ndarray, expanded: np.ndarray,
                       px: int, fill: tuple[int, int, int] = (255, 255, 255),
                       stroke_w: float | None = None, wmax: int = 6,
                       aa_width: float = 1.4,
                       fragments: np.ndarray | None = None,
                       inner: np.ndarray | None = None,
                       borders: dict[str, int] | None = None,
                       tail_info: tuple | None = None,
                       other_texts: list | None = None) -> np.ndarray:
    """Flat fill + original outline transplanted outward by ``px`` (diffeomorphic image warping).

    Uses continuous smooth displacement field remap with:
    - Body-only SDF and normal field calculation
    - Nearest-body displacement extrapolation into tail zone
    - Geodesic tail distance and smoothstep decay along the tail spine
    - INTER_CUBIC remap in the tail zone with zero Lanczos ringing
    - Strict zero tip diff in window +-(stroke_w + 3)
    - Smoothstep neighbor bubble ink avoidance
    """
    out = rgb.copy()
    if px <= 0:
        return out
    subm = (expanded > 0).astype(np.uint8)
    if not subm.any():
        return out

    H, W = rgb.shape[:2]
    grid_y, grid_x = np.mgrid[0:H, 0:W].astype(np.float32)
    f = tuple(int(np.clip(v, 0, 255)) for v in fill)

    effective_stroke_w = float(stroke_w) if (stroke_w is not None and stroke_w > 0) else float(wmax)
    effective_stroke_w = max(effective_stroke_w, 0.0)
    win = int(round(effective_stroke_w + 3.0))

    # Base inner and full inner (with tails)
    if inner is not None:
        base_inner = inner
    else:
        dt_in_m = cv2.distanceTransform((outer > 0).astype(np.uint8), cv2.DIST_L2, 5)
        dt_out_m = cv2.distanceTransform((outer == 0).astype(np.uint8), cv2.DIST_L2, 5)
        band_in_m = (dt_in_m > 0.5) & (dt_in_m <= max(2.0, effective_stroke_w))
        band_out_m = (dt_out_m > 0.5) & (dt_out_m <= max(2.0, effective_stroke_w))
        gray_src = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        l_in = float(gray_src[band_in_m].mean()) if band_in_m.any() else 255.0
        l_out = float(gray_src[band_out_m].mean()) if band_out_m.any() else 255.0
        if l_in < l_out and l_in < 180.0:
            rad = int(round(effective_stroke_w))
            k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
            base_inner = cv2.erode((outer > 0).astype(np.uint8), k_erode)
        else:
            base_inner = outer

    has_tail = fragments is not None and (fragments > 0).any()
    tail_mask = fragments if has_tail else None
    base_pt = None
    tip_pt = None
    L_tail = 0.0
    gdist = None

    if tail_info is not None:
        tail_mask, base_pt, tip_pt, L_tail, gdist, _ = tail_info
        has_tail = tail_mask is not None and (tail_mask > 0).any()
    elif not has_tail:
        tail_mask, base_pt, tip_pt, L_tail, gdist, _ = extract_tail_robust(base_inner)
        has_tail = tail_mask is not None and (tail_mask > 0).any()

    body_mask = (base_inner > 0) & (tail_mask == 0) if has_tail else (base_inner > 0)
    if not (body_mask > 0).any():
        body_mask = (base_inner > 0)

    if has_tail and (base_pt is None or tip_pt is None or L_tail <= 0.0):
        body_dil_temp = cv2.dilate(body_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        base_seed = (tail_mask > 0) & (body_dil_temp > 0)
        if base_seed.any():
            gdist = geodesic_distance_tail(tail_mask > 0, base_seed > 0)
            valid = gdist[tail_mask > 0]
            finite = valid[np.isfinite(valid)]
            L_tail = float(finite.max()) if len(finite) > 0 else 0.0
            tip_idx = np.where(gdist == L_tail)
            tip_pt = (int(tip_idx[1][0]), int(tip_idx[0][0]))
            bys, bxs = np.where(base_seed > 0)
            base_pt = (int(round(float(bxs.mean()))), int(round(float(bys.mean()))))
        else:
            has_tail = False

    # 1. Tail metrics: L_tail, px_eff, use_tail_anchor
    px_eff = float(px)
    use_tail_anchor = True
    if has_tail:
        if L_tail < 2.0 * px:
            # Rule C: short tail shifts entirely without anchor
            use_tail_anchor = False
        else:
            # Rule D: Jacobian limit to ensure max |dD| in tail <= 0.45
            if px_eff > 0.4 * L_tail:
                px_eff = 0.4 * L_tail

    # 2. Step A: Phi and normal direction field computed ONLY on body_mask
    dt_out = cv2.distanceTransform((body_mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    dt_in = cv2.distanceTransform((body_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    phi_body = dt_out - dt_in

    phi_smooth = cv2.GaussianBlur(phi_body, (0, 0), sigmaX=8.0, sigmaY=8.0)
    gy, gx = np.gradient(phi_smooth)
    hyp = np.hypot(gx, gy)
    hyp[hyp < 1e-6] = 1.0
    nx = (gx / hyp).astype(np.float32)
    ny = (gy / hyp).astype(np.float32)

    nx = cv2.GaussianBlur(nx, (0, 0), sigmaX=6.0, sigmaY=6.0)
    ny = cv2.GaussianBlur(ny, (0, 0), sigmaX=6.0, sigmaY=6.0)
    hyp2 = np.hypot(nx, ny)
    hyp2[hyp2 < 1e-6] = 1.0
    nx /= hyp2
    ny /= hyp2

    Dx_body = px_eff * nx
    Dy_body = px_eff * ny

    Dx = Dx_body.copy()
    Dy = Dy_body.copy()

    tail_zone = np.zeros((H, W), dtype=bool)
    w_tail = np.ones((H, W), dtype=np.float32)

    if has_tail:
        k_stroke = int(round(effective_stroke_w)) + 3
        k_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_stroke + 1, 2 * k_stroke + 1))
        tail_zone = cv2.dilate((tail_mask > 0).astype(np.uint8), k_elem) > 0

        # Nearest body point via distance_transform_edt
        _, indices = ndi.distance_transform_edt(~body_mask, return_indices=True)
        iy, ix = indices[0], indices[1]

        Dx_tail = Dx_body[iy, ix]
        Dy_tail = Dy_body[iy, ix]

        v_axis = np.array([tip_pt[0] - base_pt[0], tip_pt[1] - base_pt[1]], dtype=np.float32)
        v_axis /= max(1e-4, np.linalg.norm(v_axis))

        base_seed_zone = (tail_mask > 0) & cv2.dilate(body_mask.astype(np.uint8), np.ones((3, 3), np.uint8))
        gdist_zone = geodesic_distance_tail(tail_zone, base_seed_zone > 0)
        t = np.clip(gdist_zone / max(1.0, L_tail), 0.0, 1.0)

        # Smoothly align displacement along the tail with the tail axis
        body_disp_mag = np.hypot(Dx_tail, Dy_tail)
        Dx_axis = body_disp_mag * v_axis[0]
        Dy_axis = body_disp_mag * v_axis[1]

        dir_blend = np.clip(t / 0.35, 0.0, 1.0)
        Dx_tail = (1.0 - dir_blend) * Dx_tail + dir_blend * Dx_axis
        Dy_tail = (1.0 - dir_blend) * Dy_tail + dir_blend * Dy_axis

        # Step B: w_tail smoothstep decay along tail
        if use_tail_anchor:
            w_smoothstep = 1.0 - (3.0 * t**2 - 2.0 * t**3)
            Dx_tail = Dx_tail * w_smoothstep
            Dy_tail = Dy_tail * w_smoothstep
            w_tail[tail_zone] = w_smoothstep[tail_zone]

        Dx[tail_zone] = Dx_tail[tail_zone]
        Dy[tail_zone] = Dy_tail[tail_zone]

        if use_tail_anchor:
            tip_win_mask = (abs(grid_x - tip_pt[0]) <= win) & (abs(grid_y - tip_pt[1]) <= win)
            Dx[tip_win_mask] = 0.0
            Dy[tip_win_mask] = 0.0
            w_tail[tip_win_mask] = 0.0

    # Neighbor bubble avoidance (item 6)
    if other_texts:
        gray_page = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ink_page = (gray_page < 85).astype(np.uint8)
        neighbor_mask = np.zeros((H, W), dtype=bool)
        for nb in other_texts:
            nx1, ny1, nx2, ny2 = (int(v) for v in nb)
            nx1, ny1 = max(0, nx1 - 15), max(0, ny1 - 15)
            nx2, ny2 = min(W, nx2 + 15), min(H, ny2 + 15)
            neighbor_mask[ny1:ny2, nx1:nx2] = True
        neighbor_ink = (ink_page > 0) & neighbor_mask
        if neighbor_ink.any():
            dist_to_neighbor = cv2.distanceTransform((neighbor_ink == 0).astype(np.uint8), cv2.DIST_L2, 5)
            d_thresh = px + effective_stroke_w + 2.0
            s_nb = np.clip(dist_to_neighbor / max(1.0, d_thresh), 0.0, 1.0)
            w_neighbor = (3.0 * s_nb**2 - 2.0 * s_nb**3).astype(np.float32)
            Dx *= w_neighbor
            Dy *= w_neighbor

    # Panel border clamping
    if borders:
        if "right" in borders:
            Dx = np.where(grid_x >= borders["right"] - 1, 0.0, Dx).astype(np.float32)
        if "left" in borders:
            Dx = np.where(grid_x <= borders["left"] + 1, 0.0, Dx).astype(np.float32)
        if "top" in borders:
            Dy = np.where(grid_y <= borders["top"] + 1, 0.0, Dy).astype(np.float32)
        if "bottom" in borders:
            Dy = np.where(grid_y >= borders["bottom"] - 1, 0.0, Dy).astype(np.float32)

    Dx = cv2.GaussianBlur(Dx, (0, 0), sigmaX=3.0, sigmaY=3.0)
    Dy = cv2.GaussianBlur(Dy, (0, 0), sigmaX=3.0, sigmaY=3.0)

    # Re-apply strict tip zero after gaussian blur
    if has_tail and use_tail_anchor:
        tip_win_mask = (abs(grid_x - tip_pt[0]) <= win) & (abs(grid_y - tip_pt[1]) <= win)
        Dx[tip_win_mask] = 0.0
        Dy[tip_win_mask] = 0.0

    map_x = (grid_x - Dx).astype(np.float32)
    map_y = (grid_y - Dy).astype(np.float32)

    # 3. Clean source (wipe inside text, avoid wiping inside tail_zone)
    src_clean = rgb.copy()
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner_eroded = cv2.erode((base_inner > 0).astype(np.uint8), k3)
    if has_tail:
        inner_eroded = inner_eroded & (~tail_zone)
    src_clean[inner_eroded > 0] = f

    # Item 5: Use INTER_CUBIC for tail zone to eliminate Lanczos ringing
    warped_lanczos = cv2.remap(src_clean, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    warped_cubic = cv2.remap(src_clean, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    warped_rgb = warped_lanczos.copy()
    if has_tail:
        warped_rgb[tail_zone] = warped_cubic[tail_zone]

    alpha_tail_blend = np.clip(w_tail / 0.15, 0.0, 1.0)[:, :, None]
    warped_rgb = (alpha_tail_blend * warped_rgb.astype(np.float32) + (1.0 - alpha_tail_blend) * rgb.astype(np.float32)).astype(np.uint8)

    # 4. Layered compositing: soft alpha mask of full bubble (body + tail) + stroke + AA
    inner_full = base_inner.copy()
    if has_tail:
        inner_full = cv2.bitwise_or(inner_full, tail_mask)
    dt_out_f = cv2.distanceTransform((inner_full == 0).astype(np.uint8), cv2.DIST_L2, 5)
    dt_in_f = cv2.distanceTransform((inner_full > 0).astype(np.uint8), cv2.DIST_L2, 5)
    phi_full = dt_out_f - dt_in_f

    bubble_alpha_src = np.clip((effective_stroke_w + 0.8 - phi_full) / 1.4, 0.0, 1.0).astype(np.float32)
    bubble_alpha_warped = cv2.remap(bubble_alpha_src, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    bubble_alpha_warped = np.clip(bubble_alpha_warped, 0.0, 1.0).astype(np.float32)

    if borders:
        if "right" in borders:
            bubble_alpha_warped[:, borders["right"] + 1:] = 0.0
        if "left" in borders:
            bubble_alpha_warped[:, :borders["left"]] = 0.0
        if "top" in borders:
            bubble_alpha_warped[:borders["top"], :] = 0.0
        if "bottom" in borders:
            bubble_alpha_warped[borders["bottom"] + 1:, :] = 0.0

    if other_texts and neighbor_ink.any():
        bubble_alpha_warped[dist_to_neighbor <= 1.0] = 0.0

    alpha_3d = bubble_alpha_warped[..., None]
    out = alpha_3d * warped_rgb.astype(np.float32) + (1.0 - alpha_3d) * rgb.astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)

    # 5. Core flat fill: do NOT apply forced fill inside tail_zone!
    phi_warped = cv2.remap(phi_full, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    body_fill_area = (phi_warped < -1.5) & (~tail_zone)
    out[body_fill_area] = f
    if inner is not None:
        inner_body_area = (inner > 0) & (phi_warped < 0) & (~tail_zone)
        out[inner_body_area] = f

    # 6. Tail tip preservation (strictly diff=0 in tip window)
    if has_tail and use_tail_anchor:
        tip_win_mask = (abs(grid_x - tip_pt[0]) <= win) & (abs(grid_y - tip_pt[1]) <= win)
        out[tip_win_mask] = rgb[tip_win_mask]

    # 7. Exact frame line and gutter preservation
    if borders:
        if "right" in borders:
            out[:, borders["right"]:] = rgb[:, borders["right"]:]
        if "left" in borders:
            out[:, :borders["left"] + 1] = rgb[:, :borders["left"] + 1]
        if "top" in borders:
            out[:borders["top"] + 1, :] = rgb[:borders["top"] + 1, :]
        if "bottom" in borders:
            out[borders["bottom"]:, :] = rgb[borders["bottom"]:, :]

    # 8. Strict neighbor text box preservation
    if other_texts:
        for nb in other_texts:
            nx1, ny1, nx2, ny2 = (int(v) for v in nb)
            out[ny1:ny2, nx1:nx2] = rgb[ny1:ny2, nx1:nx2]

    return out


def mask_bbox(mask: np.ndarray, pad: int = 0, shape=None) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)
    if pad:
        x1 -= pad
        y1 -= pad
        x2 += pad
        y2 += pad
    if shape is not None:
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(shape[1], x2)
        y2 = min(shape[0], y2)
    return x1, y1, x2, y2
