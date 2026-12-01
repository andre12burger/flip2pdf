"""Offline dictionary-based OCR post-correction (works without bookText.xml).

Fixes common WinRT/OCR character confusions (e.g. 'thc' -> 'the', 'frec' -> 'free',
'Rcd' -> 'Red') and glued common words ('ofthe' -> 'of' + 'the') while preserving
word bounding boxes and leaving proper nouns/fantasy names untouched.
"""

import importlib.resources
import re
from functools import lru_cache
from symspellpy import SymSpell, Verbosity

from flip2pdf.models import OcrLine, OcrWord

_STRIP_RE = re.compile(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$")
_GLUED_PREPOSITIONS = ("of", "in", "to", "on", "at", "by", "as", "is", "or", "an")


@lru_cache(maxsize=1)
def _get_symspell() -> SymSpell:
    sym = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
    dict_path = importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
    sym.load_dictionary(str(dict_path), term_index=0, count_index=1)
    return sym


def _match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _try_split_glued(
    word_obj: OcrWord, core: str, prefix: str, suffix: str, sym: SymSpell
) -> list[OcrWord] | None:
    low = core.lower()
    if len(low) < 4 or low in sym.words:
        return None
    for head in _GLUED_PREPOSITIONS:
        if low.startswith(head) and len(low) - len(head) >= 2:
            tail = low[len(head) :]
            if tail in sym.words and sym.words[tail] >= 100_000:
                first_txt = _match_case(core[: len(head)], head)
                second_txt = _match_case(core[len(head) :], tail)
                ratio = len(head) / float(len(low))
                w1 = max(1.0, word_obj.w * ratio)
                w2 = max(1.0, word_obj.w - w1)
                return [
                    OcrWord(f"{prefix}{first_txt}", word_obj.x, word_obj.y, w1, word_obj.h),
                    OcrWord(f"{second_txt}{suffix}", word_obj.x + w1, word_obj.y, w2, word_obj.h),
                ]
    return None


def correct_ocr_spelling(lines: list[OcrLine]) -> int:
    """Apply conservative edit-distance-1 English dictionary correction in-place."""
    sym = _get_symspell()
    corrected = 0

    for line in lines:
        if not line.words:
            continue
        new_words: list[OcrWord] = []
        changed = False

        for w_obj in line.words:
            m = _STRIP_RE.match(w_obj.text.strip())
            if not m:
                new_words.append(w_obj)
                continue
            prefix, core, suffix = m.groups()
            if not core.isalpha() or len(core) < 3:
                new_words.append(w_obj)
                continue

            low = core.lower()
            if low in sym.words:
                new_words.append(w_obj)
                continue

            split = _try_split_glued(w_obj, core, prefix, suffix, sym)
            if split is not None:
                new_words.extend(split)
                corrected += 1
                changed = True
                continue

            # Skip likely capitalized proper nouns (e.g. 'Waterdeep', 'Tiamat') unless very short/common
            if core[0].isupper() and len(core) > 4:
                new_words.append(w_obj)
                continue

            suggestions = sym.lookup(low, Verbosity.TOP, max_edit_distance=1)
            if suggestions and suggestions[0].count >= 50_000:
                fixed = _match_case(core, suggestions[0].term)
                w_obj.text = f"{prefix}{fixed}{suffix}"
                corrected += 1
                changed = True
            new_words.append(w_obj)

        if changed:
            line.words = new_words
            line.text = " ".join(w.text for w in new_words)

    return corrected
