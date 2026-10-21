"""Utilities for manual word hyphenation / line breaks.

Handles:
- Generating hyphenation options for words (pyphen rule-compliant + arbitrary positions).
- Mapping rendered text selection (which may already contain wrap-inserted hyphens/newlines)
  back to clean translation text offsets and full words.
- Applying manual breaks to clean text for rendering.
- Reconciling manual breaks when translation text is edited.
"""
from __future__ import annotations

import re
from typing import List, Dict, Tuple, Any

try:
    import pyphen
    _PYPHEN_RU = pyphen.Pyphen(lang="ru_RU")
except Exception:
    pyphen = None
    _PYPHEN_RU = None

_PYPHEN_CACHE: Dict[str, Any] = {}


def get_pyphen_for_lang(lang_code: str):
    """Get or instantiate a Pyphen dictionary for a given language code."""
    if pyphen is None:
        return None
    lang_key = (lang_code or "ru").lower()
    if lang_key in {"ru", "russian"}:
        return _PYPHEN_RU
    if lang_key in _PYPHEN_CACHE:
        return _PYPHEN_CACHE[lang_key]
    # Map common lang codes to pyphen locale codes
    mapping = {
        "en": "en_US", "es": "es", "fr": "fr", "de": "de",
        "it": "it", "pt": "pt_PT", "uk": "uk_UA", "pl": "pl_PL",
    }
    pyphen_lang = mapping.get(lang_key, lang_key)
    try:
        dic = pyphen.Pyphen(lang=pyphen_lang)
    except Exception:
        dic = None
    _PYPHEN_CACHE[lang_key] = dic
    return dic


def get_word_hyphenation_options(word: str, lang_code: str = "ru") -> List[Dict[str, Any]]:
    """Return all hyphenation points for a single word.

    Format of returned list of dicts:
    [
        {"break_offset": None, "display": "Без переноса", "valid": True, "hint": ""},
        {"break_offset": 4, "display": "пере-|водчик", "valid": True, "hint": "По слогам"},
        ...
        {"break_offset": 3, "display": "пер-|еводчик", "valid": False, "hint": "Не по слогам"},
    ]
    """
    m = re.match(r"^([^\w]*)([\w-]+)([^\w]*)$", word, re.UNICODE)
    if not m:
        return [{"break_offset": None, "display": "Без переноса", "valid": True, "hint": ""}]

    lead, core, trail = m.groups()
    if len(core) <= 1:
        return [{"break_offset": None, "display": "Без переноса", "valid": True, "hint": ""}]

    dic = get_pyphen_for_lang(lang_code)
    syllable_splits = set()
    if dic:
        try:
            hyphenated = dic.inserted(core, hyphen="·")
            curr = 0
            for part in hyphenated.split("·")[:-1]:
                curr += len(part)
                syllable_splits.add(curr)
        except Exception:
            pass

    options = [{"break_offset": None, "display": "Без переноса", "valid": True, "hint": ""}]
    valid_options: List[Dict[str, Any]] = []
    other_options: List[Dict[str, Any]] = []

    forbidden_suffix_start = set("йьъЙЬЪ")

    for k in range(1, len(core)):
        pref = core[:k]
        suff = core[k:]
        sep = "-|" if not pref.endswith("-") else "|"
        disp = f"{lead}{pref}{sep}{suff}{trail}"

        violations: List[str] = []
        if len(pref.rstrip("-")) < 2:
            violations.append("Менее 2 букв до переноса")
        if len(suff.lstrip("-")) < 2:
            violations.append("Менее 2 букв после переноса")
        if suff and suff[0] in forbidden_suffix_start:
            violations.append(f"Нельзя отрывать букву «{suff[0]}»")
        if "-" in core and not pref.endswith("-"):
            violations.append("Перенос только по дефису")

        is_hyphen_break = pref.endswith("-")
        is_syllable = (k in syllable_splits)
        is_rule_compliant = (not violations) and (is_syllable or is_hyphen_break)

        if is_rule_compliant:
            hint = "По дефису" if is_hyphen_break else "По слогам"
            valid_options.append({
                "break_offset": k,
                "display": disp,
                "valid": True,
                "hint": hint,
            })
        else:
            hint = ", ".join(violations) if violations else "Не по слогам"
            other_options.append({
                "break_offset": k,
                "display": disp,
                "valid": False,
                "hint": hint,
            })

    return options + valid_options + other_options


def build_rendered_to_clean_map(clean: str, rendered: str) -> Dict[int, int]:
    """Map character offsets in rendered_text back to offsets in clean_text.

    Handles layout-inserted newlines and hyphenation ('-\\n' and '\\n').
    """
    rend_to_clean: Dict[int, int] = {}
    i = 0
    j = 0
    clean_len = len(clean)
    rend_len = len(rendered)

    while i < rend_len and j < clean_len:
        if rendered[i] == clean[j]:
            rend_to_clean[i] = j
            i += 1
            j += 1
        elif rendered[i] == "\n" and clean[j] == " ":
            rend_to_clean[i] = j
            i += 1
            j += 1
        elif rendered[i:i + 2] == "-\n":
            # Hyphen and newline inserted by layout wrapping
            rend_to_clean[i] = j
            rend_to_clean[i + 1] = j
            i += 2
        elif rendered[i] == " " and clean[j] != " ":
            rend_to_clean[i] = j
            i += 1
        else:
            rend_to_clean[i] = j
            i += 1
            j += 1

    while i < rend_len:
        rend_to_clean[i] = min(j, max(0, clean_len - 1))
        i += 1

    return rend_to_clean


def find_clean_word_and_offset(clean_text: str, clean_char_idx: int) -> Tuple[str, int]:
    """Find the full clean word (and its start offset in clean_text) containing clean_char_idx.

    Returns (word, start_offset). If not on a word, returns ('', -1).
    """
    if not clean_text or clean_char_idx < 0:
        return "", -1

    idx = min(clean_char_idx, len(clean_text) - 1)
    # If on whitespace/punctuation, search backwards or forwards slightly
    if not re.match(r"[\w-]", clean_text[idx], re.UNICODE):
        if idx > 0 and re.match(r"[\w-]", clean_text[idx - 1], re.UNICODE):
            idx -= 1
        elif idx + 1 < len(clean_text) and re.match(r"[\w-]", clean_text[idx + 1], re.UNICODE):
            idx += 1
        else:
            return "", -1

    # Expand left
    start = idx
    while start > 0 and re.match(r"[\w-]", clean_text[start - 1], re.UNICODE):
        start -= 1

    # Expand right
    end = idx + 1
    while end < len(clean_text) and re.match(r"[\w-]", clean_text[end], re.UNICODE):
        end += 1

    word = clean_text[start:end]
    return word, start


def apply_manual_breaks_to_clean_text(
    clean_text: str,
    manual_breaks: List[Dict[str, Any]],
) -> str:
    """Insert forced breaks ('\\n') into clean_text at manual_breaks positions.

    Each break inserts a hyphen and a newline: 'prefix-\\nsuffix'.
    Breaks are applied from right to left so offsets remain valid.
    """
    if not clean_text or not manual_breaks:
        return clean_text

    # Filter and sort by offset descending
    valid_breaks = []
    for b in manual_breaks:
        off = b.get("clean_offset")
        w = b.get("word")
        k = b.get("break_offset")
        if off is not None and w and k is not None and 1 <= k < len(w):
            valid_breaks.append((off, w, k))

    valid_breaks.sort(key=lambda x: x[0], reverse=True)

    result = clean_text
    for off, w, k in valid_breaks:
        if off + len(w) <= len(result) and result[off:off + len(w)] == w:
            pref = w[:k]
            if not pref.endswith("-"):
                pref += "-"
            suff = w[k:]
            result = result[:off] + pref + "\n" + suff + result[off + len(w):]

    return result


def validate_and_reconcile_manual_breaks(
    clean_text: str,
    manual_breaks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Validate that stored manual breaks still match clean_text words.

    If words have shifted slightly, attempts to reconcile by searching near the offset.
    Drops any breaks whose target word is completely gone.
    """
    if not clean_text or not manual_breaks:
        return []

    reconciled: List[Dict[str, Any]] = []
    for b in manual_breaks:
        w = b.get("word")
        k = b.get("break_offset")
        off = b.get("clean_offset")
        if not w or k is None or off is None:
            continue

        # 1. Exact match at offset
        if off + len(w) <= len(clean_text) and clean_text[off:off + len(w)] == w:
            reconciled.append(b)
            continue

        # 2. Search nearby within +/- 15 chars
        search_start = max(0, off - 15)
        search_end = min(len(clean_text), off + len(w) + 15)
        sub = clean_text[search_start:search_end]
        found = sub.find(w)
        if found != -1:
            new_off = search_start + found
            reconciled.append({
                "word": w,
                "clean_offset": new_off,
                "break_offset": k,
            })
            continue

        # 3. Word was removed or modified -> drop break
    return reconciled
