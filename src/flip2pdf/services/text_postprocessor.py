"""Multilingual post-processing: region-scoped reference alignment + glossary-safe spelling."""

from __future__ import annotations

import difflib
import importlib.resources
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from symspellpy import SymSpell, Verbosity

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    PageDocument,
    TextProvenance,
    WordNode,
)

_NORM_RE = re.compile(r"[^0-9a-zA-ZÀ-ÖØ-öø-ÿ]")
_STRIP_EN_RE = re.compile(r"^([^A-Za-z0-9]*)(.*?)([^A-Za-z0-9]*)$")
_STRIP_LATIN_RE = re.compile(r"^([^A-Za-zÀ-ÖØ-öø-ÿ0-9]*)(.*?)([^A-Za-zÀ-ÖØ-öø-ÿ0-9]*)$")
_GLUED_PREPOSITIONS = ("of", "in", "to", "on", "at", "by", "as", "is", "or", "an")

# Conservative PT-BR OCR diacritic restoration table (never applied to English).
_PT_BR_ACCENT_FIXES: dict[str, str] = {
    "acao": "ação",
    "acoes": "ações",
    "ancora": "âncora",
    "ate": "até",
    "atras": "atrás",
    "bencao": "bênção",
    "capitulo": "capítulo",
    "capitulos": "capítulos",
    "carater": "caráter",
    "cenario": "cenário",
    "combate": "combate",
    "condicao": "condição",
    "condicoes": "condições",
    "conjuracao": "conjuração",
    "constituicao": "constituição",
    "coracao": "coração",
    "criacao": "criação",
    "dano": "dano",
    "descricao": "descrição",
    "dificil": "difícil",
    "direcao": "direção",
    "dragao": "dragão",
    "dragoes": "dragões",
    "edicao": "edição",
    "entao": "então",
    "espirito": "espírito",
    "estao": "estão",
    "excecao": "exceção",
    "feitico": "feitiço",
    "forca": "força",
    "ha": "há",
    "heroi": "herói",
    "historia": "história",
    "informacao": "informação",
    "informacoes": "informações",
    "inicio": "início",
    "inteligencia": "inteligência",
    "ja": "já",
    "magica": "mágica",
    "magico": "mágico",
    "mao": "mão",
    "maos": "mãos",
    "medio": "médio",
    "minimo": "mínimo",
    "missao": "missão",
    "monstro": "monstro",
    "nao": "não",
    "nivel": "nível",
    "niveis": "níveis",
    "numero": "número",
    "numeros": "números",
    "opcao": "opção",
    "opcoes": "opções",
    "pagina": "página",
    "paginas": "páginas",
    "padrao": "padrão",
    "percepcao": "percepção",
    "personagem": "personagem",
    "posicao": "posição",
    "possivel": "possível",
    "proximo": "próximo",
    "reacao": "reação",
    "regiao": "região",
    "resistencia": "resistência",
    "sabedoria": "sabedoria",
    "sao": "são",
    "secao": "seção",
    "serao": "serão",
    "so": "só",
    "solucao": "solução",
    "tambem": "também",
    "tesouro": "tesouro",
    "tres": "três",
    "unico": "único",
    "ultimo": "último",
    "varios": "vários",
    "visao": "visão",
    "voce": "você",
    "voces": "vocês",
}


@lru_cache(maxsize=1)
def _get_en_symspell() -> SymSpell:
    sym = SymSpell(max_dictionary_edit_distance=1, prefix_length=7)
    dict_path = importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
    sym.load_dictionary(str(dict_path), term_index=0, count_index=1)
    return sym


def load_glossary(path: Path | None) -> frozenset[str]:
    """Load case-insensitive protected terms from a newline-delimited glossary file."""
    if path is None or not path.is_file():
        return frozenset()
    terms: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        terms.add(line.lower())
    return frozenset(terms)


def _norm(token: str) -> str:
    return _NORM_RE.sub("", token.lower())


def _safe_swap(ocr_norm: str, ref_norm: str, min_ratio: float) -> bool:
    if len(ref_norm) < 2 or ocr_norm in ref_norm or ref_norm in ocr_norm:
        return False
    return difflib.SequenceMatcher(None, ocr_norm, ref_norm).ratio() >= min_ratio


def _match_case(original: str, replacement: str) -> str:
    if not original:
        return replacement
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _interpolate_inserted_words(
    tokens: list[str],
    left_anchor: WordNode | None,
    right_anchor: WordNode | None,
    region_bbox: BBox,
) -> list[WordNode]:
    """Interpolate BBoxes proportionally between anchor words on the same line."""
    if not tokens:
        return []

    total_chars = max(1, sum(len(t) for t in tokens))
    if left_anchor is not None and right_anchor is not None:
        y0 = (left_anchor.bbox.y0 + right_anchor.bbox.y0) * 0.5
        y1 = (left_anchor.bbox.y1 + right_anchor.bbox.y1) * 0.5
        gap = right_anchor.bbox.x0 - left_anchor.bbox.x1
        if gap >= len(tokens) * 3.0:
            x_start = left_anchor.bbox.x1 + 1.0
            span = max(float(len(tokens)) * 3.0, gap - 2.0)
        else:
            # Tiny visual gap (anchor tight): carve trailing space from left/right bounds safely
            x_start = left_anchor.bbox.x1
            span = max(float(total_chars) * 4.0, 12.0)
    elif left_anchor is not None:
        y0, y1 = left_anchor.bbox.y0, left_anchor.bbox.y1
        x_start = left_anchor.bbox.x1 + 2.0
        max_avail = max(4.0, region_bbox.x1 - x_start)
        span = min(
            max_avail, max(8.0, float(total_chars) * max(3.5, left_anchor.bbox.height * 0.45))
        )
    elif right_anchor is not None:
        y0, y1 = right_anchor.bbox.y0, right_anchor.bbox.y1
        est_w = max(8.0, float(total_chars) * max(3.5, right_anchor.bbox.height * 0.45))
        x_start = max(region_bbox.x0, right_anchor.bbox.x0 - est_w - 2.0)
        span = max(4.0, right_anchor.bbox.x0 - x_start - 1.0)
    else:
        return []

    out: list[WordNode] = []
    cur_x = x_start
    for tok in tokens:
        w = max(2.0, span * (len(tok) / float(total_chars)))
        out.append(
            WordNode(
                text=tok,
                bbox=BBox(x0=cur_x, y0=y0, x1=cur_x + w, y1=y1),
                confidence=1.0,
                provenance=TextProvenance.REFERENCE_ALIGNED,
            )
        )
        cur_x += w
    return out


def align_region_with_reference(
    region: LayoutRegion,
    reference_text: str,
    min_ratio: float = 0.60,
) -> tuple[LayoutRegion, int]:
    """Align words inside a LayoutRegion with reference_text, interpolating dropped words."""
    ref_tokens = [t.replace("\u00ad", "-") for t in reference_text.split() if _norm(t)]
    if not ref_tokens or not region.lines:
        return region, 0

    flat_refs: list[tuple[int, int, WordNode]] = []
    for li, ln in enumerate(region.lines):
        for wi, wd in enumerate(ln.words):
            if _norm(wd.text):
                flat_refs.append((li, wi, wd))

    if not flat_refs:
        return region, 0

    a = [_norm(item[2].text) for item in flat_refs]
    b = [_norm(tok) for tok in ref_tokens]
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)

    line_lists: list[list[WordNode]] = [list(ln.words) for ln in region.lines]
    # Track inserts anchored AFTER (li, wi) or BEFORE (li, wi)
    inserts_after: dict[tuple[int, int], list[WordNode]] = {}
    updates_count = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2), strict=True):
                li, wi, orig_w = flat_refs[i]
                if orig_w.text != ref_tokens[j]:
                    line_lists[li][wi] = orig_w.model_copy(
                        update={
                            "text": ref_tokens[j],
                            "provenance": TextProvenance.REFERENCE_ALIGNED,
                        }
                    )
                    updates_count += 1
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2), strict=True):
                if _safe_swap(a[i], b[j], min_ratio):
                    li, wi, orig_w = flat_refs[i]
                    if orig_w.text != ref_tokens[j]:
                        line_lists[li][wi] = orig_w.model_copy(
                            update={
                                "text": ref_tokens[j],
                                "provenance": TextProvenance.REFERENCE_ALIGNED,
                            }
                        )
                        updates_count += 1
        elif tag == "insert" and j2 > j1:
            missing_tokens = ref_tokens[j1:j2]
            left_anchor = flat_refs[i1 - 1][2] if i1 > 0 else None
            right_anchor = flat_refs[i1][2] if i1 < len(flat_refs) else None

            if i1 > 0 and i1 < len(flat_refs) and flat_refs[i1 - 1][0] == flat_refs[i1][0]:
                target_li, target_wi = flat_refs[i1 - 1][0], flat_refs[i1 - 1][1]
                interp = _interpolate_inserted_words(
                    missing_tokens, left_anchor, right_anchor, region.bbox
                )
            elif i1 > 0:
                target_li, target_wi = flat_refs[i1 - 1][0], flat_refs[i1 - 1][1]
                interp = _interpolate_inserted_words(missing_tokens, left_anchor, None, region.bbox)
            elif flat_refs:
                target_li, target_wi = flat_refs[0][0], -1
                interp = _interpolate_inserted_words(
                    missing_tokens, None, right_anchor, region.bbox
                )
            else:
                interp = []
                target_li, target_wi = 0, 0

            if interp:
                key = (target_li, target_wi)
                inserts_after.setdefault(key, []).extend(interp)
                updates_count += len(interp)

    new_lines: list[LineNode] = []
    for li, ln in enumerate(region.lines):
        rebuilt: list[WordNode] = []
        if (-1 if li == 0 else -999) == -1 and (li, -1) in inserts_after:
            rebuilt.extend(inserts_after[(li, -1)])
        for wi, wd in enumerate(line_lists[li]):
            rebuilt.append(wd)
            if (li, wi) in inserts_after:
                rebuilt.extend(inserts_after[(li, wi)])
        new_lines.append(
            ln.model_copy(
                update={
                    "words": tuple(rebuilt),
                    "bbox": BBox(
                        x0=min(w.bbox.x0 for w in rebuilt),
                        y0=min(w.bbox.y0 for w in rebuilt),
                        x1=max(w.bbox.x1 for w in rebuilt),
                        y1=max(w.bbox.y1 for w in rebuilt),
                    ),
                }
            )
        )

    return region.model_copy(update={"lines": tuple(new_lines)}), updates_count


def _try_split_glued_en(
    word: WordNode,
    core: str,
    prefix: str,
    suffix: str,
    sym: SymSpell,
) -> list[WordNode] | None:
    low = core.lower()
    if len(low) < 4 or low in sym.words:
        return None
    for head in _GLUED_PREPOSITIONS:
        if low.startswith(head) and len(low) - len(head) >= 2:
            tail = low[len(head) :]
            if tail in sym.words and sym.words[tail] >= 100_000:
                t1 = _match_case(core[: len(head)], head)
                t2 = _match_case(core[len(head) :], tail)
                ratio = len(head) / float(len(low))
                w1 = max(1.0, word.bbox.width * ratio)
                return [
                    word.model_copy(
                        update={
                            "text": f"{prefix}{t1}",
                            "bbox": BBox(
                                x0=word.bbox.x0,
                                y0=word.bbox.y0,
                                x1=word.bbox.x0 + w1,
                                y1=word.bbox.y1,
                            ),
                        }
                    ),
                    word.model_copy(
                        update={
                            "text": f"{t2}{suffix}",
                            "bbox": BBox(
                                x0=word.bbox.x0 + w1,
                                y0=word.bbox.y0,
                                x1=word.bbox.x1,
                                y1=word.bbox.y1,
                            ),
                        }
                    ),
                ]
    return None


def _correct_word_en(
    word: WordNode,
    sym: Any,
    glossary: frozenset[str],
) -> tuple[list[WordNode], int]:
    match = _STRIP_EN_RE.match(word.text.strip())
    if not match:
        return [word], 0
    prefix, core, suffix = match.groups()
    if not core.isalpha() or len(core) < 3:
        return [word], 0

    low = core.lower()
    if low in glossary or low in sym.words:
        return [word], 0

    split = _try_split_glued_en(word, core, prefix, suffix, sym)
    if split is not None:
        return split, 1

    if core[0].isupper() and len(core) > 4:
        return [word], 0

    suggestions = sym.lookup(low, Verbosity.TOP, max_edit_distance=1)
    if suggestions and suggestions[0].count >= 50_000:
        fixed = _match_case(core, str(suggestions[0].term))
        return [word.model_copy(update={"text": f"{prefix}{fixed}{suffix}"})], 1
    return [word], 0


def _correct_word_pt_br(
    word: WordNode,
    glossary: frozenset[str],
) -> tuple[list[WordNode], int]:
    match = _STRIP_LATIN_RE.match(word.text.strip())
    if not match:
        return [word], 0
    prefix, core, suffix = match.groups()
    if not core or len(core) < 2:
        return [word], 0

    low = core.lower()
    if low in glossary:
        return [word], 0

    replacement = _PT_BR_ACCENT_FIXES.get(low)
    if replacement and replacement != low:
        fixed = _match_case(core, replacement)
        return [word.model_copy(update={"text": f"{prefix}{fixed}{suffix}"})], 1
    return [word], 0


def postprocess_spelling(
    page: PageDocument,
    language: str = "en",
    glossary: frozenset[str] = frozenset(),
) -> tuple[PageDocument, int]:
    """Apply glossary-aware, language-isolated spelling/diacritic post-correction."""
    low_lang = language.strip().lower()
    is_pt = low_lang.startswith("pt")
    sym = None if is_pt else _get_en_symspell()

    corrected_total = 0
    new_regions: list[LayoutRegion] = []

    for reg in page.regions:
        new_lines: list[LineNode] = []
        for ln in reg.lines:
            new_words: list[WordNode] = []
            for wd in ln.words:
                if wd.provenance == TextProvenance.NATIVE_VECTOR:
                    new_words.append(wd)
                    continue
                if is_pt:
                    fixed_list, delta = _correct_word_pt_br(wd, glossary)
                else:
                    fixed_list, delta = _correct_word_en(wd, sym, glossary)
                new_words.extend(fixed_list)
                corrected_total += delta
            new_lines.append(ln.model_copy(update={"words": tuple(new_words)}))
        new_regions.append(reg.model_copy(update={"lines": tuple(new_lines)}))

    return page.model_copy(update={"regions": tuple(new_regions)}), corrected_total
