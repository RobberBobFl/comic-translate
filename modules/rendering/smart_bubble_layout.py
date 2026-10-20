"""Pure-logic standalone module for smart text layout inside speech bubbles.

This module has NO dependencies on Qt or GUI widgets. It relies only on Python standard
library, numpy, cv2, and optionally pyphen.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, List, Tuple, Dict, Any, Optional

import cv2
import numpy as np

# Try importing pyphen for Russian syllable hyphenation
try:
    import pyphen
    _HAS_PYPHEN = "ru_RU" in pyphen.LANGUAGES
    _PYPHEN_RU = pyphen.Pyphen(lang="ru_RU") if _HAS_PYPHEN else None
except Exception:
    _HAS_PYPHEN = False
    _PYPHEN_RU = None

# -----------------------------------------------------------------------------
# Tunable Constants
# -----------------------------------------------------------------------------
PAD_STEP_A = 3               # Step A: 3px padding
PAD_STEP_D = 1               # Step D: 1px padding
MIN_LINE_SPACING = 0.85      # Minimum proportional line spacing
FONT_SHRINK_LIMIT = 0.85     # Maximum shrink (15%) before enabling hyphenation in step B

# Scoring & Penalties
PENALTY_OVERFLOW_PER_PX = 1000.0   # Large penalty for text exceeding line bounds
PENALTY_HYPHEN = 8.0               # Penalty per hyphenated word
PENALTY_DOUBLE_HYPHEN = 30.0       # Penalty for consecutive hyphenated lines
PENALTY_LAST_WORD_HYPHEN = 60.0    # Heavy penalty for hyphenating the last word
PENALTY_SHORT_LAST_LINE = 12.0     # Penalty for last line <= 3 chars
PENALTY_ROUGHNESS = 2.0            # Penalty for jagged margins
PENALTY_ASYMMETRY = 1.5            # Penalty for asymmetry relative to center

# Russian glue words (prepositions & conjunctions to not leave at end of line)
RU_GLUE_NEXT = {
    "в", "на", "и", "к", "с", "у", "о", "от", "до", "по", "за", "из",
    "но", "а", "же", "ли", "бы", "об", "со", "ко", "во", "под", "над",
    "при", "про", "без", "для"
}


@dataclass
class LayoutCandidate:
    lines: list[str]
    font_size: float
    line_spacing: float
    margin: int
    n_lines: int
    fits: bool
    ink_outside_ratio: float
    roughness: float
    symmetry: float
    hyphen_count: int
    total_score: float
    center_x: float
    center_y: float
    lines_info: list[dict] = field(default_factory=list)
    step_name: str = ""

    def to_rendered_text(self) -> str:
        return "\n".join(self.lines)


# -----------------------------------------------------------------------------
# 1. Bubble Mask Cache
# -----------------------------------------------------------------------------
class BubbleMaskCache:
    """In-memory cache for cropped bubble masks.
    
    Keys on (page_path, bubble_xyxy, text_xyxy). Stores cropped interior mask
    with (offset_x, offset_y) so memory overhead is negligible and TextBlock
    objects remain clean.
    """
    def __init__(self, max_entries: int = 256):
        self._cache: Dict[tuple, Tuple[int, int, np.ndarray]] = {}
        self._max_entries = max_entries

    def _make_key(self, page_path: str, bubble_xyxy: Optional[tuple], text_xyxy: tuple) -> tuple:
        b_key = tuple(int(round(v)) for v in bubble_xyxy[:4]) if bubble_xyxy is not None else None
        t_key = tuple(int(round(v)) for v in text_xyxy[:4])
        return (str(page_path), b_key, t_key)

    def get(self, page_path: str, bubble_xyxy: Optional[tuple], text_xyxy: tuple) -> Optional[Tuple[int, int, np.ndarray]]:
        key = self._make_key(page_path, bubble_xyxy, text_xyxy)
        return self._cache.get(key)

    def put(self, page_path: str, bubble_xyxy: Optional[tuple], text_xyxy: tuple,
            full_mask: np.ndarray) -> None:
        if full_mask is None or not full_mask.any():
            return
        # Crop mask to non-zero bounding rect to save RAM
        ys, xs = np.where(full_mask > 0)
        if len(ys) == 0:
            return
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        cropped = (full_mask[y1:y2, x1:x2] > 0).astype(np.uint8)

        if len(self._cache) >= self._max_entries:
            # Drop oldest entry
            oldest = next(iter(self._cache))
            del self._cache[oldest]

        key = self._make_key(page_path, bubble_xyxy, text_xyxy)
        self._cache[key] = (x1, y1, cropped)

    def invalidate(self, page_path: Optional[str] = None) -> None:
        if page_path is None:
            self._cache.clear()
        else:
            p_str = str(page_path)
            keys_to_del = [k for k in self._cache if k[0] == p_str]
            for k in keys_to_del:
                del self._cache[k]


GLOBAL_MASK_CACHE = BubbleMaskCache()


# -----------------------------------------------------------------------------
# 2. Mask Profile & Geometry Analysis
# -----------------------------------------------------------------------------
def get_mask_profile(mask: np.ndarray) -> Tuple[Optional[Tuple[float, float]], Dict[int, Tuple[int, int]]]:
    """Calculate the central point and the horizontal interval for each row.
    
    Returns:
        ((cx, cy), row_intervals)
        where row_intervals is {y: (x_min, x_max)} for rows that intersect
        the connected horizontal span containing (or closest to) cx.
    """
    if mask is None or not mask.any():
        return None, {}

    # Find center via distance transform (center of maximal inscribed disk)
    dt = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    max_idx = np.unravel_index(np.argmax(dt), dt.shape)
    cy, cx = float(max_idx[0]), float(max_idx[1])

    H, W = mask.shape
    row_intervals: Dict[int, Tuple[int, int]] = {}

    for y in range(H):
        row = mask[y]
        if not np.any(row > 0):
            continue
        # Find contiguous segments of 1s in row
        diff = np.diff(np.pad((row > 0).astype(np.int8), (1, 1), 'constant'))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]  # non-inclusive

        best_interval = None
        best_dist = float('inf')

        for s, e in zip(starts, ends):
            # Check if this segment contains cx
            if s <= cx <= e:
                best_interval = (int(s), int(e))
                break
            # Otherwise track the one closest to cx
            dist = s - cx if s > cx else cx - e
            if dist < best_dist:
                best_dist = dist
                best_interval = (int(s), int(e))

        if best_interval is not None:
            row_intervals[y] = best_interval

    return (cx, cy), row_intervals


def compute_line_bounds(
    row_intervals: Dict[int, Tuple[int, int]],
    y_top: float,
    y_bottom: float
) -> Tuple[float, float]:
    """Calculate the available (X_left, X_right) for a line spanning y_top to y_bottom.
    
    The available span is the strict intersection of all row spans.
    """
    y_start = int(math.floor(y_top))
    y_end = int(math.ceil(y_bottom))

    x_left = -float('inf')
    x_right = float('inf')

    has_any = False
    for y in range(y_start, y_end):
        interval = row_intervals.get(y)
        if interval is None:
            return 0.0, 0.0
        has_any = True
        x_left = max(x_left, interval[0])
        x_right = min(x_right, interval[1])

    if not has_any or x_right <= x_left:
        return 0.0, 0.0

    return float(x_left), float(x_right)


# -----------------------------------------------------------------------------
# 3. Russian Hyphenation & Word Splitting Rules
# -----------------------------------------------------------------------------
def get_syllable_hyphenations(word: str) -> list[tuple[str, str]]:
    """Return valid (prefix, suffix) hyphenation splits for a Russian word.
    
    Rules enforced:
    - Minimum 2 letters before and after.
    - Do not detach й, ь, ъ from preceding letter (suffix cannot start with й, ь, ъ).
    - Words with hyphens (e.g. кто-то) split ONLY by the existing hyphen.
    - Abbreviations (e.g. СССР), numbers, URLs are NOT split.
    """
    # Clean trailing punctuation for syllable inspection
    m = re.match(r"^([^\w]*)([\w-]+)([^\w]*)$", word, re.UNICODE)
    if not m:
        return []
    lead_punct, core, trail_punct = m.groups()

    # Rule: words with existing hyphen split only at existing hyphens
    if "-" in core:
        splits = []
        parts = core.split("-")
        for i in range(1, len(parts)):
            p1 = "-".join(parts[:i]) + "-"
            p2 = "-".join(parts[i:])
            if len(p1.rstrip("-")) >= 2 and len(p2) >= 2:
                splits.append((lead_punct + p1, p2 + trail_punct))
        return splits

    # Rule: numbers or abbreviations or URLs
    if re.search(r"\d", core) or core.isupper() and len(core) >= 2 or core.startswith(("http", "www")):
        return []

    # Russian word check
    if not re.search(r"[а-яёА-ЯЁ]", core):
        return []

    if _PYPHEN_RU is None or len(core) < 4:
        return []

    # Get pyphen splits
    hyphenated = _PYPHEN_RU.inserted(core, hyphen="·")
    syllables = hyphenated.split("·")
    if len(syllables) <= 1:
        return []

    splits = []
    forbidden_suffix_start = {"й", "ь", "ъ", "Й", "Ь", "Ъ"}

    for i in range(1, len(syllables)):
        pref = "".join(syllables[:i])
        suff = "".join(syllables[i:])

        # Rule: min 2 letters before and after
        if len(pref) < 2 or len(suff) < 2:
            continue

        # Rule: do not detach й, ь, ъ (suffix cannot start with them)
        if suff[0] in forbidden_suffix_start:
            continue

        # Valid hyphenation
        splits.append((lead_punct + pref + "-", suff + trail_punct))

    return splits


def prepare_tokens_with_glue(text: str, is_russian: bool = True) -> list[str]:
    """Tokenize text into words, respecting Russian glue rules.
    
    Glue rules for Russian:
    - Prepositions & conjunctions (в, на, и, к, с, ...) cannot end a line (glued to next word with NBSP).
    - Em-dash (—) and dash glued to previous word.
    - Punctuation (!, ?, ..., :, ;, ,, .) glued to previous word.
    """
    # Normalize newlines and consecutive spaces
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []

    raw_tokens = clean.split(" ")
    if not is_russian:
        return raw_tokens

    glued_tokens: list[str] = []
    i = 0
    while i < len(raw_tokens):
        token = raw_tokens[i]

        # Em-dash or punctuation floating alone -> glue to previous token
        if token in {"—", "–", "-", "!", "?", "...", "…", ":", ";", ",", "."}:
            if glued_tokens:
                glued_tokens[-1] = glued_tokens[-1] + " " + token
            else:
                glued_tokens.append(token)
            i += 1
            continue

        # Check if this token is a preposition/conjunction to glue to next
        lower_token = re.sub(r"[^\wа-яёА-ЯЁ]", "", token.lower())
        if lower_token in RU_GLUE_NEXT and i + 1 < len(raw_tokens):
            next_token = raw_tokens[i + 1]
            glued_tokens.append(token + " " + next_token)
            i += 2
            continue

        glued_tokens.append(token)
        i += 1

    return glued_tokens


# -----------------------------------------------------------------------------
# 4. DP Line Layout Algorithm
# -----------------------------------------------------------------------------
def solve_dp_layout(
    tokens: list[str],
    line_avail_widths: list[float],
    measure_fn: Callable[[str], float],
    allow_hyphenation: bool = False,
    is_russian: bool = False,
) -> Optional[Tuple[list[str], list[dict], float]]:
    """Solve line layout using Dynamic Programming.
    
    Partitions tokens into len(line_avail_widths) lines minimizing:
    sum((slack / avail_width)^2) + penalties.
    """
    n_lines = len(line_avail_widths)
    if n_lines == 0 or not tokens:
        return None

    # Pre-calculate possible splits for tokens if hyphenation is enabled
    # token_options[idx] = list of (word_candidate, next_token_idx, is_hyphen)
    # where next_token_idx is idx + 1 normally, or idx with remainder word
    # For simplicity and speed in DP: a token can either be placed whole,
    # or if it's the last word on a line, split into prefix- and suffix for next line.
    
    # Memoized measure
    measure_cache: Dict[str, float] = {}
    def measure(txt: str) -> float:
        if txt not in measure_cache:
            measure_cache[txt] = measure_fn(txt)
        return measure_cache[txt]

    # Pre-generate valid hyphenation choices for each token
    hyphen_options: Dict[str, list[tuple[str, str]]] = {}
    if allow_hyphenation and is_russian:
        for t in tokens:
            hyphen_options[t] = get_syllable_hyphenations(t)

    # State: (line_idx, token_idx, pending_prefix)
    # To keep DP tractable and fast:
    # dp[token_idx] = (cost, lines_list, prev_state)
    # We solve line by line for line 0 to n_lines - 1.
    
    # State key: (token_idx, pending_word_or_empty)
    # Map state -> (cost, last_line_had_hyphen, list_of_lines_so_far, line_infos)
    current_states: Dict[Tuple[int, Optional[str]], Tuple[float, bool, list[str], list[dict]]] = {
        (0, None): (0.0, False, [], [])
    }

    for line_idx in range(n_lines):
        avail_w = line_avail_widths[line_idx]
        if avail_w <= 0:
            return None
        next_states: Dict[Tuple[int, Optional[str]], Tuple[float, bool, list[str], list[dict]]] = {}
        is_last_line = (line_idx == n_lines - 1)

        for (t_idx, pending), (cost, prev_hyphen, lines_so_far, infos_so_far) in current_states.items():
            if t_idx >= len(tokens) and pending is None:
                continue

            # Accumulate words on this line
            line_words = []
            curr_t = t_idx
            if pending is not None:
                line_words.append(pending)

            while True:
                # Can we stop this line with line_words?
                if line_words:
                    line_str = " ".join(line_words)
                    w = measure(line_str)
                    slack = avail_w - w

                    if slack < 0:
                        overflow = -slack
                        line_cost = (overflow / avail_w) * PENALTY_OVERFLOW_PER_PX
                    else:
                        line_cost = (slack / avail_w) ** 2

                    # Short last line penalty
                    if is_last_line and len(line_str.strip()) <= 3 and len(tokens) > 1:
                        line_cost += PENALTY_SHORT_LAST_LINE

                    total_cost = cost + line_cost
                    info = {
                        "text": line_str,
                        "width": w,
                        "avail_width": avail_w,
                        "slack": slack,
                        "has_hyphen": False,
                    }
                    state_key = (curr_t, None)
                    if state_key not in next_states or total_cost < next_states[state_key][0]:
                        next_states[state_key] = (
                            total_cost,
                            False,
                            lines_so_far + [line_str],
                            infos_so_far + [info]
                        )

                # Can we try hyphenating the next word at the end of this line?
                if not is_last_line and curr_t < len(tokens) and allow_hyphenation and is_russian:
                    next_word = tokens[curr_t]
                    splits = hyphen_options.get(next_word, [])
                    for pref, suff in splits:
                        candidate_words = line_words + [pref]
                        cand_str = " ".join(candidate_words)
                        cand_w = measure(cand_str)
                        cand_slack = avail_w - cand_w

                        if cand_slack < 0:
                            cand_cost = (-cand_slack / avail_w) * PENALTY_OVERFLOW_PER_PX
                        else:
                            cand_cost = (cand_slack / avail_w) ** 2

                        cand_cost += PENALTY_HYPHEN
                        if prev_hyphen:
                            cand_cost += PENALTY_DOUBLE_HYPHEN
                        if curr_t == len(tokens) - 1:
                            cand_cost += PENALTY_LAST_WORD_HYPHEN

                        total_cand_cost = cost + cand_cost
                        info = {
                            "text": cand_str,
                            "width": cand_w,
                            "avail_width": avail_w,
                            "slack": cand_slack,
                            "has_hyphen": True,
                        }
                        cand_key = (curr_t + 1, suff)
                        if cand_key not in next_states or total_cand_cost < next_states[cand_key][0]:
                            next_states[cand_key] = (
                                total_cand_cost,
                                True,
                                lines_so_far + [cand_str],
                                infos_so_far + [info]
                            )

                # Add next whole token
                if curr_t < len(tokens):
                    line_words.append(tokens[curr_t])
                    curr_t += 1
                    # If line already exceeds avail_w by far, prune
                    if measure(" ".join(line_words)) > avail_w * 1.5:
                        break
                else:
                    break

        current_states = next_states
        if not current_states:
            break

    # Look for completed states: (len(tokens), None)
    goal_key = (len(tokens), None)
    if goal_key not in current_states:
        return None

    cost, _, final_lines, final_infos = current_states[goal_key]
    return final_lines, final_infos, cost


# -----------------------------------------------------------------------------
# 5. Candidate Evaluation & Ladder Execution
# -----------------------------------------------------------------------------
def evaluate_candidate(
    lines: list[str],
    lines_info: list[dict],
    line_bounds: list[Tuple[float, float]],
    eroded_mask: np.ndarray,
    cx: float,
    cy: float,
    font_size: float,
    line_spacing: float,
    margin: int,
    step_name: str,
) -> LayoutCandidate:
    """Evaluate quality metrics for a layout candidate."""
    fits = all(info["width"] <= info["avail_width"] for info in lines_info)
    hyphen_count = sum(1 for info in lines_info if info.get("has_hyphen", False))

    # Roughness: variance of slacks
    slacks = [max(0.0, info["avail_width"] - info["width"]) for info in lines_info]
    avg_slack = sum(slacks) / len(slacks) if slacks else 0.0
    roughness = math.sqrt(sum((s - avg_slack) ** 2 for s in slacks) / len(slacks)) if len(slacks) > 1 else 0.0

    # Symmetry: average offset between line center and bubble center cx
    asymmetries = []
    for info, (x_left, x_right) in zip(lines_info, line_bounds):
        line_center = (x_left + x_right) / 2.0
        asymmetries.append(abs(line_center - cx))
    symmetry = sum(asymmetries) / len(asymmetries) if asymmetries else 0.0

    # Ink outside ratio (fraction of total width exceeding bounds)
    total_w = sum(info["width"] for info in lines_info)
    overflow_w = sum(max(0.0, info["width"] - info["avail_width"]) for info in lines_info)
    ink_outside_ratio = (overflow_w / total_w) if total_w > 0 else 0.0

    # Total score (lower is better)
    base_cost = sum(((max(0.0, s) / max(1.0, info["avail_width"])) ** 2) for s, info in zip(slacks, lines_info))
    overflow_penalty = overflow_w * PENALTY_OVERFLOW_PER_PX
    hyphen_penalty = hyphen_count * PENALTY_HYPHEN
    total_score = base_cost + overflow_penalty + hyphen_penalty + roughness * PENALTY_ROUGHNESS + symmetry * PENALTY_ASYMMETRY

    return LayoutCandidate(
        lines=lines,
        font_size=font_size,
        line_spacing=line_spacing,
        margin=margin,
        n_lines=len(lines),
        fits=fits,
        ink_outside_ratio=ink_outside_ratio,
        roughness=roughness,
        symmetry=symmetry,
        hyphen_count=hyphen_count,
        total_score=total_score,
        center_x=cx,
        center_y=cy,
        lines_info=lines_info,
        step_name=step_name,
    )


def smart_bubble_layout(
    text: str,
    interior_mask: np.ndarray,
    measure_fn: Callable[[str, float], float],  # (text, font_size) -> width in px
    get_line_height_fn: Callable[[float, float], float],  # (font_size, line_spacing) -> height in px
    init_font_size: float = 40.0,
    min_font_size: float = 9.0,
    is_fixed_font: bool = False,
    is_russian: bool = True,
    init_line_spacing: float = 1.2,
    top_k: int = 5,
) -> Tuple[Optional[LayoutCandidate], list[LayoutCandidate]]:
    """Main entry point for smart bubble layout (pure logic).
    
    Tries the step ladder:
      Step A: pad=3px, no hyphenation
      Step B: shrink font up to 15% (if not fixed)
      Step C: enable hyphenation (if Russian)
      Step D: pad=1px
      Step E: reduce line_spacing to MIN_LINE_SPACING (0.85)
      Step F: overflow fallback / reduce to min_font
    """
    if interior_mask is None or not interior_mask.any() or not text.strip():
        return None, []

    candidates: list[LayoutCandidate] = []
    tokens = prepare_tokens_with_glue(text, is_russian=is_russian)
    if not tokens:
        return None, []

    # Ladder configurations to evaluate
    ladder_steps = []
    
    # Step A: 3px pad, original font, original spacing, no hyphens
    ladder_steps.append({
        "name": "Step A (pad 3px)",
        "pad": PAD_STEP_A,
        "font_size": init_font_size,
        "line_spacing": init_line_spacing,
        "hyphen": False,
    })

    # Step B: shrink font by up to 15% before hyphens (only if not fixed)
    if not is_fixed_font:
        b_font = max(min_font_size, init_font_size * FONT_SHRINK_LIMIT)
        if b_font < init_font_size:
            ladder_steps.append({
                "name": "Step B (font -15%)",
                "pad": PAD_STEP_A,
                "font_size": b_font,
                "line_spacing": init_line_spacing,
                "hyphen": False,
            })

    # Step C: enable hyphenation
    if is_russian:
        ladder_steps.append({
            "name": "Step C (hyphenation)",
            "pad": PAD_STEP_A,
            "font_size": init_font_size if is_fixed_font else max(min_font_size, init_font_size * FONT_SHRINK_LIMIT),
            "line_spacing": init_line_spacing,
            "hyphen": True,
        })

    # Step D: pad 1px
    ladder_steps.append({
        "name": "Step D (pad 1px)",
        "pad": PAD_STEP_D,
        "font_size": init_font_size if is_fixed_font else max(min_font_size, init_font_size * FONT_SHRINK_LIMIT),
        "line_spacing": init_line_spacing,
        "hyphen": is_russian,
    })

    # Step E: line spacing reduction
    if init_line_spacing > MIN_LINE_SPACING:
        ladder_steps.append({
            "name": "Step E (line spacing 0.85)",
            "pad": PAD_STEP_D,
            "font_size": init_font_size if is_fixed_font else max(min_font_size, init_font_size * FONT_SHRINK_LIMIT),
            "line_spacing": MIN_LINE_SPACING,
            "hyphen": is_russian,
        })

    # Step F: further font size reduction if not fixed
    if not is_fixed_font:
        for f in np.linspace(max(min_font_size, init_font_size * FONT_SHRINK_LIMIT - 1.0), min_font_size, 4):
            ladder_steps.append({
                "name": f"Step F (font {f:.1f})",
                "pad": PAD_STEP_D,
                "font_size": float(f),
                "line_spacing": MIN_LINE_SPACING,
                "hyphen": is_russian,
            })

    # Try steps in order
    best_candidate: Optional[LayoutCandidate] = None

    for step in ladder_steps:
        pad = step["pad"]
        font_sz = step["font_size"]
        l_spacing = step["line_spacing"]
        allow_hyphen = step["hyphen"]
        step_name = step["name"]

        # Erode mask by pad
        if pad > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            eroded = cv2.erode((interior_mask > 0).astype(np.uint8), k)
        else:
            eroded = (interior_mask > 0).astype(np.uint8)

        if not eroded.any():
            continue

        center, row_intervals = get_mask_profile(eroded)
        if center is None:
            continue
        cx, cy = center

        lh = get_line_height_fn(font_sz, l_spacing)
        measure_word_fn = lambda w: measure_fn(w, font_sz)

        # Estimate range of line counts n: from 1 up to (mask_height // lh)
        ys = np.where(eroded > 0)[0]
        mask_h = ys.max() - ys.min() if len(ys) > 0 else 0
        max_n = max(1, int(mask_h // lh))

        step_candidates = []
        for n in range(1, max_n + 1):
            total_h = n * lh
            y_start = cy - total_h / 2.0

            avail_widths = []
            bounds_list = []
            valid_geometry = True

            for i in range(n):
                y_top = y_start + i * lh
                y_bottom = y_top + lh
                xl, xr = compute_line_bounds(row_intervals, y_top, y_bottom)
                w = xr - xl
                if w <= 0:
                    valid_geometry = False
                    break
                avail_widths.append(w)
                bounds_list.append((xl, xr))

            if not valid_geometry:
                continue

            res = solve_dp_layout(
                tokens=tokens,
                line_avail_widths=avail_widths,
                measure_fn=measure_word_fn,
                allow_hyphenation=allow_hyphen,
                is_russian=is_russian,
            )
            if res is None:
                continue

            lines, infos, _ = res
            cand = evaluate_candidate(
                lines=lines,
                lines_info=infos,
                line_bounds=bounds_list,
                eroded_mask=eroded,
                cx=cx,
                cy=cy,
                font_size=font_sz,
                line_spacing=l_spacing,
                margin=pad,
                step_name=step_name,
            )
            candidates.append(cand)
            step_candidates.append(cand)

        # Check if we found a candidate in this step that fits without overflow
        fitting = [c for c in step_candidates if c.fits]
        if fitting:
            fitting.sort(key=lambda c: c.total_score)
            best_candidate = fitting[0]
            break

    # If nothing fit, take the best candidate overall (minimal overflow)
    if candidates:
        candidates.sort(key=lambda c: (c.ink_outside_ratio, c.total_score))
        if best_candidate is None:
            best_candidate = candidates[0]

    # Return top_k unique candidates
    top_candidates = candidates[:top_k]
    return best_candidate, top_candidates
