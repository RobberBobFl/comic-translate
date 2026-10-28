"""Pure-logic standalone module for smart text layout inside speech bubbles.

This module has NO dependencies on Qt or GUI widgets. It relies only on Python standard
library, numpy, cv2, and optionally pyphen.
"""
from __future__ import annotations

import math
import os
import re
import logging
from dataclasses import dataclass, field
from typing import Callable, Tuple, Dict, Optional, Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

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
AIR_FONT_HEIGHT_RATIO = 0.65        # k * font_size for minimum padding air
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
    not_fitting: bool = False
    failure_reason: str = ""

    def to_rendered_text(self) -> str:
        return "\n".join([line.rstrip() for line in self.lines])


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
def get_mask_profile(
    mask: np.ndarray,
    target_center: Optional[Tuple[float, float]] = None,
) -> Tuple[Optional[Tuple[float, float]], Dict[int, Tuple[int, int]]]:
    """Calculate the central point and the horizontal interval for each row.

    If target_center=(tc_x, tc_y) is provided (e.g. from the bubble detector's bbox),
    and has adequate clearance inside the mask, it is used as the anchor center (cx, cy).
    Otherwise, falls back to the mask's maximal inscribed disk / centroid blend.

    Returns:
        ((cx, cy), row_intervals)
        where row_intervals is {y: (x_min, x_max)} for rows that intersect
        the connected horizontal span containing (or closest to) cx.
    """
    if mask is None or not mask.any():
        return None, {}

    H, W = mask.shape

    # Find center via distance transform (center of maximal inscribed disk)
    dt = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    max_idx = np.unravel_index(np.argmax(dt), dt.shape)
    cy_dt, cx_dt = float(max_idx[0]), float(max_idx[1])
    max_radius = float(dt[max_idx])

    # Also compute centroid (moments) of the mask
    M = cv2.moments((mask > 0).astype(np.uint8))
    if M["m00"] > 0:
        cx_mom = float(M["m10"] / M["m00"])
        cy_mom = float(M["m01"] / M["m00"])
        mom_y = int(np.clip(round(cy_mom), 0, H - 1))
        mom_x = int(np.clip(round(cx_mom), 0, W - 1))
        # If centroid is well inside the interior (clearance >= 70% of max radius),
        # use a centroid-dominant blend to avoid tail/oval skew while remaining deep inside:
        if max_radius > 0 and dt[mom_y, mom_x] >= 0.70 * max_radius:
            cx_fallback = 0.80 * cx_mom + 0.20 * cx_dt
            cy_fallback = 0.80 * cy_mom + 0.20 * cy_dt
        else:
            cx_fallback, cy_fallback = cx_dt, cy_dt
    else:
        cx_fallback, cy_fallback = cx_dt, cy_dt

    cx, cy = cx_fallback, cy_fallback

    # If target_center is provided, strictly anchor center to bubble_xyxy without clearance or blend
    if target_center is not None:
        cx, cy = float(target_center[0]), float(target_center[1])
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
def _glued_hyphens_enabled() -> bool:
    return os.environ.get("CT_SMART_GLUED_HYPHENS", "1").strip() not in ("0", "false", "False", "")


def get_syllable_hyphenations(word: str, tier: int = 0, allow_glued: bool = True) -> list[tuple[str, str]]:
    """Return valid (prefix, suffix) hyphenation splits for a Russian word.

    ``tier`` relaxes the typographic rules stepwise:
      0 (strict): at least 2 letters before and after (default).
      1: at least 2 letters before, 1 after.
      2: at least 1 letter before and after.

    Tokens produced by RU glue (e.g. "и отполировать") contain a space. Only
    the last sub-word is hyphenated; the glue words stay on the same line, so
    a preposition still cannot end a line. ``allow_glued`` lets strict ladder
    steps keep their historical behaviour and reserves glued splits for the
    fallback pass.
    """
    if " " in word.strip():
        if not (allow_glued and _glued_hyphens_enabled()):
            return []
        lead, last = word.rsplit(" ", 1)
        return [(f"{lead} {pref}", suff)
                for pref, suff in _hyphenate_single_word(last, tier)]
    return _hyphenate_single_word(word, tier)


def _hyphenate_single_word(word: str, tier: int = 0) -> list[tuple[str, str]]:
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
    min_pref = 1 if tier >= 2 else 2
    min_suff = 1 if tier >= 1 else 2

    for i in range(1, len(syllables)):
        pref = "".join(syllables[:i])
        suff = "".join(syllables[i:])

        # Rule: minimum letters before and after (relaxed by tier)
        if len(pref) < min_pref or len(suff) < min_suff:
            continue

        # Rule: do not detach й, ь, ъ (suffix cannot start with them)
        if suff[0] in forbidden_suffix_start:
            continue

        # Valid hyphenation
        splits.append((lead_punct + pref + "-", suff + trail_punct))

    return splits


def prepare_tokens_with_glue(
    text: str,
    is_russian: bool = True,
    return_forced_breaks: bool = False,
) -> Any:
    """Tokenize text into words, respecting Russian glue rules and explicit line breaks.

    Glue rules:
    - Preserves explicit newlines (e.g. from manual breaks) as forced line boundaries.
    - Normalizes leading spaces before ? ! . , ; : …
    - Punctuation tokens (!, ?, ..., :, ;, ,, .) glued directly to previous word (NO leading space).
    - Em-dash (—), en-dash (–), and spaced hyphen (-) glued to previous word (dash stays on previous line).
    - Prepositions & short conjunctions in Russian (в, на, и, к, с, ...) cannot end a line (glued to next word).
    """
    normalized = re.sub(r"\s+([?!.,;:…])", r"\1", text)
    paragraphs = normalized.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    glued_tokens: list[str] = []
    forced_breaks: set[int] = set()

    for p_idx, para in enumerate(paragraphs):
        clean = re.sub(r"[ \t]+", " ", para).strip()
        if not clean:
            continue
        raw_tokens = clean.split(" ")
        para_tokens: list[str] = []

        if not is_russian:
            for tok in raw_tokens:
                if tok in {"!", "?", "...", "…", ":", ";", ",", "."}:
                    if para_tokens:
                        para_tokens[-1] = para_tokens[-1] + tok
                    else:
                        para_tokens.append(tok)
                elif tok in {"—", "–", "-"}:
                    if para_tokens:
                        para_tokens[-1] = para_tokens[-1] + " " + tok
                    else:
                        para_tokens.append(tok)
                else:
                    para_tokens.append(tok)
        else:
            i = 0
            while i < len(raw_tokens):
                token = raw_tokens[i]

                if token in {"!", "?", "...", "…", ":", ";", ",", "."}:
                    if para_tokens:
                        para_tokens[-1] = para_tokens[-1] + token
                    else:
                        para_tokens.append(token)
                    i += 1
                    continue

                if token in {"—", "–", "-"}:
                    if para_tokens:
                        para_tokens[-1] = para_tokens[-1] + " " + token
                    else:
                        para_tokens.append(token)
                    i += 1
                    continue

                lower_token = re.sub(r"[^\wа-яёА-ЯЁ]", "", token.lower())
                if lower_token in RU_GLUE_NEXT and i + 1 < len(raw_tokens):
                    next_token = raw_tokens[i + 1]
                    para_tokens.append(token + " " + next_token)
                    i += 2
                    continue

                para_tokens.append(token)
                i += 1

        if para_tokens:
            glued_tokens.extend(para_tokens)
            if p_idx < len(paragraphs) - 1:
                forced_breaks.add(len(glued_tokens) - 1)

    if return_forced_breaks:
        return glued_tokens, forced_breaks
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
    forced_breaks: Optional[set[int]] = None,
    hyphen_tier: int = 0,
    allow_glued_hyphens: bool = True,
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
            hyphen_options[t] = get_syllable_hyphenations(
                t, tier=hyphen_tier, allow_glued=allow_glued_hyphens)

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

                    # If the last token added was a forced break, stop this line immediately
                    if forced_breaks and (curr_t - 1 in forced_breaks):
                        break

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
                            "hyphen_tier": hyphen_tier,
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
    mask_w: float = 100.0,
    mask_h: float = 100.0,
    lh: float = 20.0,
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

    # Base cost: normalized sum of squared slacks
    base_cost = sum(((max(0.0, s) / max(1.0, info["avail_width"])) ** 2) for s, info in zip(slacks, lines_info))

    # Aspect ratio harmony:
    text_w = max((info["width"] for info in lines_info), default=1.0)
    text_h = len(lines) * lh
    ar_text = text_w / max(1.0, text_h)
    ar_bubble = mask_w / max(1.0, mask_h)
    ar_diff = abs(ar_text - ar_bubble) / max(ar_text, ar_bubble)
    ar_penalty = ar_diff * 4.0

    # Clearance penalty: penalize text getting within 8px of the boundary
    min_gap = (min(slacks) / 2.0) if slacks else 0.0
    gap_penalty = max(0.0, 8.0 - min_gap) * 5.0

    # Penalty for isolated tiny single-word lines (e.g. "Ты" or "Я" alone on a line)
    isolated_word_penalty = 0.0
    for l in lines:
        words = l.strip().split()
        if len(words) == 1 and len(words[0].rstrip("?!.,;…")) <= 3:
            isolated_word_penalty += 8.0

    # Preference for fewer lines: wide bubbles get wider lines, fewer rows
    line_count_cost = len(lines) * 0.40

    overflow_penalty = overflow_w * PENALTY_OVERFLOW_PER_PX
    hyphen_penalty = hyphen_count * PENALTY_HYPHEN
    total_score = (
        base_cost
        + overflow_penalty
        + hyphen_penalty
        + roughness * PENALTY_ROUGHNESS
        + symmetry * PENALTY_ASYMMETRY
        + ar_penalty
        + gap_penalty
        + isolated_word_penalty
        + line_count_cost
    )

    cleaned_lines = [l.rstrip() for l in lines]
    return LayoutCandidate(
        lines=cleaned_lines,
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


def _ink_strip_span(
    row_intervals: Dict[int, Tuple[int, int]],
    y_top: float,
    y_bottom: float,
    cx: float,
    trim_top: int = 0,
    trim_bottom: int = 0,
    union: bool = False,
) -> Tuple[float, Tuple[float, float]]:
    """Symmetric line width available on the ink strip of a single line.

    The cap strip of a line reaches into the bubble shoulders, where the mask
    is narrower than where the glyphs actually live. ``trim_top``/``trim_bottom``
    drop the rows of the shoulder; ``union`` uses the bbox of the strip instead
    of the strict intersection. Returns (width, (x_left, x_right)) or (0, (0, 0)).
    """
    ys = list(range(int(math.floor(y_top)), int(math.ceil(y_bottom))))
    if trim_top:
        ys = ys[trim_top:]
    if trim_bottom:
        ys = ys[:-trim_bottom] if trim_bottom < len(ys) else []
    if not ys:
        return 0.0, (0.0, 0.0)

    x_left, x_right = -float("inf"), float("inf")
    lefts: list[int] = []
    rights: list[int] = []
    for y in ys:
        interval = row_intervals.get(y)
        if interval is None:
            return 0.0, (0.0, 0.0)
        lefts.append(interval[0])
        rights.append(interval[1])
        x_left = max(x_left, interval[0])
        x_right = min(x_right, interval[1])

    if union:
        x_left, x_right = float(min(lefts)), float(max(rights))

    if x_right <= x_left or cx <= x_left or cx >= x_right:
        return 0.0, (0.0, 0.0)

    w = 2.0 * min(cx - x_left, x_right - cx)
    if w <= 0.0:
        return 0.0, (0.0, 0.0)
    return w, (cx - w / 2.0, cx + w / 2.0)


def smart_bubble_layout(
    text: str,
    interior_mask: np.ndarray,
    measure_fn: Callable[[str, float], float],  # (text, font_size) -> width in px
    get_line_height_fn: Callable[[float, float], float],  # (font_size, line_spacing) -> height in px
    get_cap_height_fn: Optional[Callable[[float], float]] = None,
    init_font_size: float = 40.0,
    min_font_size: float = 9.0,
    is_fixed_font: bool = False,
    is_russian: bool = True,
    init_line_spacing: float = 1.2,
    top_k: int = 5,
    target_center: Optional[Tuple[float, float]] = None,
    optical_vertical_center: bool = False,
    bubble_center_mode: str = "bbox",
    enable_vertical_search: bool = False,
    get_line_step_fn: Optional[Callable[[float, float], float]] = None,
    enable_ink_strip_fallback: Optional[bool] = None,
) -> Tuple[Optional[LayoutCandidate], list[LayoutCandidate]]:
    """Main entry point for smart bubble layout (pure logic).
    
    Comfort-First Ladder:
      1. Primary steps: base_pad = ~10-12% of min(mask_w, mask_h) (clamped [8, 24] px).
         - Step A: base_pad, initial font, initial spacing, no hyphens
         - Step B: base_pad, gentle font reduction (-10%, -20%)
         - Step C: base_pad, enable hyphenation (if Russian)
      2. Emergency steps (triggered ONLY if no candidate fits in primary steps):
         - Step D: pad 3px, font shrink
         - Step E: pad 1px
         - Step F: line_spacing 0.85
         - Step G: reduction down to min_font_size
    """
    if interior_mask is None or not interior_mask.any() or not text.strip():
        return None, []

    candidates: list[LayoutCandidate] = []
    tokens, forced_breaks = prepare_tokens_with_glue(text, is_russian=is_russian, return_forced_breaks=True)
    if not tokens:
        return None, []

    ys, xs = np.where(interior_mask > 0)
    mask_w = float(xs.max() - xs.min() + 1)
    mask_h = float(ys.max() - ys.min() + 1)
    min_dim = min(mask_w, mask_h)

    # Base padding: max(~11% of min_dim, k * font_size), clamped between 8 and 26 px
    bubble_ratio_pad = 0.11 * min_dim
    font_pad = AIR_FONT_HEIGHT_RATIO * init_font_size
    base_pad = int(round(np.clip(max(bubble_ratio_pad, font_pad), 8.0, 26.0)))

    primary_steps = []
    # Step A: comfort padding, initial font, initial spacing, no hyphens
    primary_steps.append({
        "name": f"Step A (comfort pad {base_pad}px)",
        "pad": base_pad,
        "font_size": init_font_size,
        "line_spacing": init_line_spacing,
        "hyphen": False,
    })

    # Step B: gentle font reduction with base_pad (only if not fixed)
    if not is_fixed_font:
        for shrink in [0.90, 0.80]:
            f_sz = round(max(min_font_size, init_font_size * shrink), 1)
            if f_sz < init_font_size:
                primary_steps.append({
                    "name": f"Step B (font {f_sz:.1f}px)",
                    "pad": base_pad,
                    "font_size": f_sz,
                    "line_spacing": init_line_spacing,
                    "hyphen": False,
                })

    # Step C: enable hyphenation with base_pad
    if is_russian:
        primary_steps.append({
            "name": f"Step C (hyphenation, pad {base_pad}px)",
            "pad": base_pad,
            "font_size": init_font_size if is_fixed_font else round(max(min_font_size, init_font_size * 0.85), 1),
            "line_spacing": init_line_spacing,
            "hyphen": True,
        })

    # Emergency steps (triggered ONLY if no candidate fits in primary steps)
    emergency_steps = []
    em_pad = max(3, base_pad // 2)
    emergency_steps.append({
        "name": f"Step D (emergency pad {em_pad}px)",
        "pad": em_pad,
        "font_size": init_font_size if is_fixed_font else round(max(min_font_size, init_font_size * 0.75), 1),
        "line_spacing": init_line_spacing,
        "hyphen": is_russian,
    })
    emergency_steps.append({
        "name": "Step E (emergency pad 1px)",
        "pad": 1,
        "font_size": init_font_size if is_fixed_font else round(max(min_font_size, init_font_size * 0.75), 1),
        "line_spacing": init_line_spacing,
        "hyphen": is_russian,
    })
    allow_emergency_spacing = bool(
        not is_fixed_font or os.environ.get("CT_ALLOW_EMERGENCY_SPACING") == "1"
    )
    if allow_emergency_spacing:
        emergency_steps.append({
            "name": "Step F (emergency spacing 0.85)",
            "pad": 1,
            "font_size": init_font_size if is_fixed_font else round(max(min_font_size, init_font_size * 0.75), 1),
            "line_spacing": MIN_LINE_SPACING,
            "hyphen": is_russian,
        })
    if not is_fixed_font:
        for f in np.linspace(max(min_font_size, init_font_size * 0.70), min_font_size, 3):
            f_round = round(float(f), 1)
            emergency_steps.append({
                "name": f"Step G (emergency font {f_round:.1f})",
                "pad": 1,
                "font_size": f_round,
                "line_spacing": MIN_LINE_SPACING,
                "hyphen": is_russian,
            })

    def _eval_steps(step_list):
        best_cand = None
        for step in step_list:
            pad = step["pad"]
            font_sz = step["font_size"]
            l_spacing = step["line_spacing"]
            allow_hyphen = step["hyphen"]
            step_name = step["name"]

            if pad > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
                eroded = cv2.erode((interior_mask > 0).astype(np.uint8), k)
            else:
                eroded = (interior_mask > 0).astype(np.uint8)

            if not eroded.any():
                continue

            center, row_intervals = get_mask_profile(eroded, target_center=target_center)
            if center is None:
                continue
            cx, cy = center

            lh = get_line_height_fn(font_sz, l_spacing)
            measure_word_fn = lambda w: measure_fn(w, font_sz)
            if optical_vertical_center:
                cap_h = get_cap_height_fn(font_sz) if get_cap_height_fn is not None else font_sz * 0.9 + 2.8
            else:
                cap_h = None

            ys_e = np.where(eroded > 0)[0]
            m_h = ys_e.max() - ys_e.min() if len(ys_e) > 0 else 0
            max_n = max(1, int(m_h // lh))

            min_n = max(1, len(forced_breaks) + 1)
            step_candidates = []
            axis = cx

            # Vertical search (Fix 4.1): disabled by default, enabled only if enable_vertical_search=True or CT_SMART_VERTICAL_SEARCH=1
            allow_v_search = bool(enable_vertical_search or os.environ.get("CT_SMART_VERTICAL_SEARCH") == "1")
            if allow_v_search and not optical_vertical_center:
                max_v_shift = min(6.0, lh * 0.25)
                shifts_to_try = [0.0]
                if max_v_shift >= 1.0:
                    for s in range(1, int(round(max_v_shift)) + 1):
                        shifts_to_try.extend([-float(s), float(s)])
            else:
                shifts_to_try = [0.0]

            for n in range(min_n, max_n + 1):
                if optical_vertical_center and cap_h is not None:
                    total_h = cap_h + (n - 1) * lh
                else:
                    total_h = n * lh

                best_dy = 0.0
                best_score = -float('inf')
                avail_widths = []
                bounds_list = []

                for dy in shifts_to_try:
                    curr_y_start = (cy + dy) - total_h / 2.0
                    curr_widths = []
                    curr_bounds = []
                    geom_ok = True

                    for i in range(n):
                        y_top = curr_y_start + i * lh
                        if optical_vertical_center and cap_h is not None:
                            y_bottom = y_top + cap_h
                        else:
                            y_bottom = y_top + lh
                        xl, xr = compute_line_bounds(row_intervals, y_top, y_bottom)
                        # 1.2: If axis exits [xl, xr], width is 0 and configuration is invalid
                        if axis <= xl or axis >= xr:
                            geom_ok = False
                            break
                        # 1.1: Shared center axis: 2 * min(axis - xl, xr - axis)
                        w_sym = 2.0 * min(axis - xl, xr - axis)
                        if w_sym <= 0.0:
                            geom_ok = False
                            break
                        curr_widths.append(w_sym)
                        # 1.4: Line bounds strictly centered on axis
                        curr_bounds.append((axis - w_sym / 2.0, axis + w_sym / 2.0))

                    if geom_ok:
                        min_w = min(curr_widths)
                        # Score: maximize bottleneck width with slight preference for dy=0
                        score = min_w - abs(dy) * 0.15
                        if score > best_score:
                            best_score = score
                            best_dy = dy
                            avail_widths = curr_widths
                            bounds_list = curr_bounds

                if not avail_widths:
                    continue

                res = solve_dp_layout(
                    tokens=tokens,
                    line_avail_widths=avail_widths,
                    measure_fn=measure_word_fn,
                    allow_hyphenation=allow_hyphen,
                    is_russian=is_russian,
                    forced_breaks=forced_breaks,
                    allow_glued_hyphens=False,
                )
                if res is None:
                    continue

                lines, infos, _ = res
                cand = evaluate_candidate(
                    lines=lines,
                    lines_info=infos,
                    line_bounds=bounds_list,
                    eroded_mask=eroded,
                    cx=axis,
                    cy=cy + best_dy,
                    font_size=font_sz,
                    line_spacing=l_spacing,
                    margin=pad,
                    step_name=step_name,
                    mask_w=mask_w,
                    mask_h=mask_h,
                    lh=lh,
                )
                candidates.append(cand)
                step_candidates.append(cand)

            fitting = [c for c in step_candidates if c.fits]
            if fitting:
                fitting.sort(key=lambda c: c.total_score)
                best_cand = fitting[0]
                break
        return best_cand

    # 1. Execute primary steps
    best_candidate = _eval_steps(primary_steps)

    # 2. Only if no candidate fits in primary steps, execute emergency steps
    if best_candidate is None:
        best_candidate = _eval_steps(emergency_steps)

    # 2b. Step H: rebuild availability from the real ink strips of each line.
    # Only runs when every strict candidate failed, so fitting blocks keep the
    # exact layout they had before. The strict line-box intersection over the
    # full cap strip reaches into the bubble shoulders; the ink strip trims the
    # shoulder rows on the first/last line and uses the strip bbox in between.
    if best_candidate is None:
        if enable_ink_strip_fallback is None:
            env = os.environ.get("CT_SMART_INK_STRIP_AVAIL")
            ink_strip_enabled = (env is None or env.strip() not in ("0", "false", "False"))
        else:
            ink_strip_enabled = bool(enable_ink_strip_fallback)

        if ink_strip_enabled and is_russian and optical_vertical_center:
            pad = 1
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            eroded_h = cv2.erode((interior_mask > 0).astype(np.uint8), k)
            center_h, rows_h = get_mask_profile(eroded_h, target_center=target_center)
            if eroded_h.any() and center_h is not None:
                cx_h, cy_h = center_h
                font_sz = init_font_size
                l_spacing = init_line_spacing
                if get_line_step_fn is not None:
                    step_h = float(get_line_step_fn(font_sz, l_spacing))
                else:
                    step_h = float(get_line_height_fn(font_sz, l_spacing))
                cap_h = get_cap_height_fn(font_sz) if get_cap_height_fn is not None else font_sz * 0.9 + 2.8
                measure_word_fn = lambda w: measure_fn(w, font_sz)
                ys_h = np.where(eroded_h > 0)[0]
                m_h = ys_h.max() - ys_h.min() if len(ys_h) > 0 else 0
                max_n_h = max(1, int(max(0.0, m_h - cap_h) // max(1.0, step_h)) + 1)
                min_n_h = max(1, len(forced_breaks) + 1)

                fitting_h: list[LayoutCandidate] = []
                for n in range(min_n_h, max_n_h + 1):
                    total_h = cap_h + (n - 1) * step_h
                    y0 = cy_h - total_h / 2.0
                    widths: list[float] = []
                    bounds: list[Tuple[float, float]] = []
                    geom_ok = True
                    for i in range(n):
                        y_top = y0 + i * step_h
                        y_bottom = y_top + cap_h
                        if i == 0:
                            w, b = _ink_strip_span(rows_h, y_top, y_bottom, cx_h,
                                                   trim_top=3, union=False)
                        elif i == n - 1:
                            w, b = _ink_strip_span(rows_h, y_top, y_bottom, cx_h,
                                                   trim_bottom=1, union=False)
                        else:
                            w, b = _ink_strip_span(rows_h, y_top, y_bottom, cx_h,
                                                   union=True)
                        if w <= 0.0:
                            geom_ok = False
                            break
                        widths.append(w)
                        bounds.append(b)
                    if not geom_ok:
                        continue

                    for tier in (0, 1, 2):
                        res = solve_dp_layout(
                            tokens=tokens,
                            line_avail_widths=widths,
                            measure_fn=measure_word_fn,
                            allow_hyphenation=True,
                            is_russian=is_russian,
                            forced_breaks=forced_breaks,
                            hyphen_tier=tier,
                            allow_glued_hyphens=True,
                        )
                        if res is None:
                            continue
                        lines, infos, _ = res
                        cand = evaluate_candidate(
                            lines=lines,
                            lines_info=infos,
                            line_bounds=bounds,
                            eroded_mask=eroded_h,
                            cx=cx_h,
                            cy=cy_h,
                            font_size=font_sz,
                            line_spacing=l_spacing,
                            margin=pad,
                            step_name=f"Step H (ink strip, n={n}, tier {tier})",
                            mask_w=mask_w,
                            mask_h=mask_h,
                            lh=step_h,
                        )
                        if cand.fits:
                            fitting_h.append(cand)
                            candidates.append(cand)

                if fitting_h:
                    fitting_h.sort(key=lambda c: c.total_score)
                    best_candidate = fitting_h[0]

    # 3. Fallback to candidate with minimal overflow. If nothing fits even after
    # Step H, keep the least-overflowing candidate but mark it as not fitting;
    # the font size and spacing are never changed automatically beyond the
    # fixed-font ladder above.
    if candidates:
        candidates.sort(key=lambda c: (c.ink_outside_ratio, c.total_score))
        if best_candidate is None:
            best_candidate = candidates[0]
            best_candidate.not_fitting = True
            best_candidate.failure_reason = (
                f"no candidate fits; tried {len(candidates)} candidates, "
                f"best overflow {best_candidate.ink_outside_ratio:.4f} "
                f"at {best_candidate.step_name}"
            )
            logger.warning(
                "smart layout not fitting: %s (mask %.0fx%.0f, font %.1f, lines %d)",
                best_candidate.failure_reason, mask_w, mask_h,
                best_candidate.font_size, best_candidate.n_lines,
            )

    top_candidates = candidates[:top_k]
    return best_candidate, top_candidates
