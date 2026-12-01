"""Paragraph reflow and multilingual de-hyphenation (EN & PT-BR) for DocumentIR."""

from __future__ import annotations

import re
from statistics import median

from flip2pdf.domain.ir import LayoutRegion, LineNode, RegionKind

_NON_FLOW_KINDS = frozenset(
    {
        RegionKind.TITLE,
        RegionKind.SECTION_HEADING,
        RegionKind.HEADER,
        RegionKind.FOOTER,
        RegionKind.CAPTION,
    }
)
_LIST_PREFIX_RE = re.compile(r"^(?:[•\*\-♦▪▸]|\d{1,3}[.)]|[a-zA-Z][.)])\s+")
_NUMERIC_PREFIX_RE = re.compile(r"^\d+(?:st|nd|rd|th)?$", re.IGNORECASE)
_PT_ENCLITICS = frozenset({"se", "lo", "la", "los", "las", "me", "te", "nos", "lhe", "lhes"})
_REAL_COMPOUNDS = frozenset(
    {
        "boas-vindas",
        "bem-vindo",
        "bem-vinda",
        "bem-vindos",
        "segunda-feira",
        "terça-feira",
        "quarta-feira",
        "quinta-feira",
        "sexta-feira",
        "meio-elfo",
        "meio-orc",
        "long-term",
        "short-term",
        "well-known",
        "real-time",
        "one-handed",
        "two-handed",
        "full-time",
        "part-time",
        "1st-level",
        "2nd-level",
        "3rd-level",
    }
)


def _should_keep_hyphen(left_stem: str, right_word: str, language: str) -> bool:
    if not left_stem or not right_word:
        return True
    combined = f"{left_stem}-{right_word}".lower()
    if combined in _REAL_COMPOUNDS:
        return True
    if _NUMERIC_PREFIX_RE.match(left_stem):
        return True
    return bool(language.strip().lower().startswith("pt") and right_word.lower() in _PT_ENCLITICS)


def _starts_new_paragraph(
    prev_ln: LineNode, cur_ln: LineNode, med_h: float, left_margin: float
) -> bool:
    cur_txt = cur_ln.text.strip()
    if _LIST_PREFIX_RE.match(cur_txt):
        return True
    v_gap = cur_ln.bbox.y0 - prev_ln.bbox.y1
    if v_gap > max(4.0, med_h * 0.65):
        return True
    prev_txt = prev_ln.text.strip()
    indented = (cur_ln.bbox.x0 - left_margin) > max(8.0, med_h * 0.85)
    return bool(indented and prev_txt.endswith((".", "!", "?", ":")))


def reflow_region_paragraphs(
    region: LayoutRegion,
    language: str = "en",
    enable_reflow: bool = True,
) -> tuple[str, ...]:
    """Merge continuous wrapped lines into paragraphs and rejoin broken line-end hyphens."""
    raw_lines = [ln for ln in region.lines if ln.text.strip()]
    if not raw_lines:
        return ()

    if not enable_reflow or region.kind in _NON_FLOW_KINDS:
        return tuple(ln.text.strip() for ln in raw_lines)

    med_h = float(median(max(2.0, ln.bbox.height) for ln in raw_lines))
    left_margin = min(ln.bbox.x0 for ln in raw_lines)

    paragraphs: list[str] = []
    cur_text = raw_lines[0].text.strip()
    prev_ln = raw_lines[0]

    for cur_ln in raw_lines[1:]:
        line_txt = cur_ln.text.strip()
        if _starts_new_paragraph(prev_ln, cur_ln, med_h, left_margin):
            paragraphs.append(cur_text)
            cur_text = line_txt
            prev_ln = cur_ln
            continue

        # Check end-of-line hyphenation (ASCII '-' or soft hyphen U+00AD)
        if (cur_text.endswith("-") or cur_text.endswith("\u00ad")) and not cur_text.endswith(" -"):
            is_soft = cur_text.endswith("\u00ad")
            head_tokens = cur_text[:-1].rsplit(maxsplit=1)
            tail_tokens = line_txt.split(maxsplit=1)
            left_stem = head_tokens[-1] if head_tokens else ""
            right_first = tail_tokens[0] if tail_tokens else ""
            right_clean = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ0-9]", "", right_first)

            if (
                left_stem
                and right_clean
                and right_clean[0].islower()
                and (is_soft or not _should_keep_hyphen(left_stem, right_clean, language))
            ):
                cur_text = f"{cur_text[:-1]}{line_txt}"
            else:
                cur_text = f"{cur_text}{line_txt}" if not is_soft else f"{cur_text[:-1]}{line_txt}"
        else:
            cur_text = f"{cur_text} {line_txt}"
        prev_ln = cur_ln

    if cur_text:
        paragraphs.append(cur_text)

    return tuple(paragraphs)
