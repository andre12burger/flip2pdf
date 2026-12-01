"""Correct OCR word spellings using a reference text (e.g., the original PDF text exposed by flipbook CDNs).

OCR provides *where* each word is; the reference provides *what* the word is. Word sequences are
aligned with difflib; OCR words inside equal-length 'replace' blocks are swapped for the reference
spelling when they are similar enough, so positions stay exact while misspellings get fixed.
"""

import difflib
import re
from flip2pdf.models import OcrLine, OcrWord

_NORM = re.compile(r"[^0-9a-z]")


def _norm(token: str) -> str:
    return _NORM.sub("", token.lower())


def _clean_ref(token: str) -> str:
    # Soft hyphens (U+00AD) from the source PDF become visible hyphens, matching the page image.
    return token.replace("\u00ad", "-")


def _safe_swap(ocr_norm: str, ref_norm: str, min_ratio: float) -> bool:
    """Reject swaps caused by letter-spaced/decorative reference text (e.g., 'of' -> 'o', 'Dragons' -> 'fDragons')."""
    if len(ref_norm) < 2 or ocr_norm in ref_norm or ref_norm in ocr_norm:
        return False
    return difflib.SequenceMatcher(None, ocr_norm, ref_norm).ratio() >= min_ratio


def correct_with_reference(
    lines: list[OcrLine], reference_text: str, min_ratio: float = 0.6
) -> int:
    """Fix OCR word texts in-place using reference_text. Returns the number of corrected words."""
    ref_tokens = [_clean_ref(t) for t in reference_text.split() if _norm(t)]
    words = [w for ln in lines for w in ln.words if _norm(w.text)]
    if not ref_tokens or not words:
        return 0

    a = [_norm(w.text) for w in words]
    b = [_norm(t) for t in ref_tokens]
    corrected = 0
    touched_lines: set[int] = set()
    word_to_line = {id(w): li for li, ln in enumerate(lines) for w in ln.words}

    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    split_replacements: dict[int, list[OcrWord]] = {}
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            pairs = zip(range(i1, i2), range(j1, j2))
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            pairs = (
                (i, j)
                for i, j in zip(range(i1, i2), range(j1, j2))
                if _safe_swap(a[i], b[j], min_ratio)
            )
        elif tag == "replace" and (i2 - i1) == 1 and 2 <= (j2 - j1) <= 3:
            # Split glued OCR token (e.g. 'ofthe' -> 'of' + 'the') proportionally across its box width
            joined_ref = "".join(b[j1:j2])
            if difflib.SequenceMatcher(None, a[i1], joined_ref).ratio() >= 0.8:
                orig_w = words[i1]
                tokens_new = ref_tokens[j1:j2]
                total_len = max(1, sum(len(t) for t in tokens_new))
                cur_x = orig_w.x
                parts: list[OcrWord] = []
                for t in tokens_new:
                    pw = max(1.0, orig_w.w * (len(t) / total_len))
                    parts.append(OcrWord(t, cur_x, orig_w.y, pw, orig_w.h))
                    cur_x += pw
                split_replacements[id(orig_w)] = parts
                corrected += 1
                touched_lines.add(word_to_line[id(orig_w)])
            continue
        else:
            continue
        for i, j in pairs:
            if words[i].text != ref_tokens[j]:
                words[i].text = ref_tokens[j]
                corrected += 1
                touched_lines.add(word_to_line[id(words[i])])

    for li in touched_lines:
        if split_replacements:
            rebuilt: list[OcrWord] = []
            for w in lines[li].words:
                rebuilt.extend(split_replacements.get(id(w), [w]))
            lines[li].words = rebuilt
        lines[li].text = " ".join(w.text for w in lines[li].words)
    return corrected
