"""Adapter for browser-saved HTML + _files directory (Ctrl+S -> Webpage, Complete)."""

import re
from pathlib import Path
from flip2pdf.adapters.anyflip import fetch_book_text, parse_anyflip_config
from flip2pdf.adapters.base import SourceAdapter
from flip2pdf.models import SourceSpec

_CDN_URL_RE = re.compile(r"https?://online\.anyflip\.com/[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+")


class SavedHtmlAdapter(SourceAdapter):
    """Resolves a locally saved flipbook HTML page and its sibling _files folder."""

    name = "saved_html"

    def can_handle(self, source: str) -> bool:
        p = Path(source)
        return p.is_file() and p.suffix.lower() in {".html", ".htm"}

    def resolve(self, source: str) -> SourceSpec:
        html_path = Path(source)
        html_text = html_path.read_text(encoding="utf-8", errors="ignore")

        files_dir = html_path.parent / f"{html_path.stem}_files"
        config_candidates = [
            files_dir / "config.js.download",
            files_dir / "config.js",
        ]
        config_path = next((c for c in config_candidates if c.is_file()), None)

        cdn_match = _CDN_URL_RE.search(html_text)
        if config_path:
            js_text = config_path.read_text(encoding="utf-8", errors="ignore")
            if not cdn_match:
                cdn_match = _CDN_URL_RE.search(js_text.replace("\\/", "/"))
            if cdn_match:
                spec = parse_anyflip_config(js_text, cdn_match.group(0), adapter_name=self.name)
                spec.page_texts = fetch_book_text(cdn_match.group(0))
                return spec

        raise ValueError(
            f"Could not find flipbook config.js or CDN URL in saved HTML: {html_path}"
        )
