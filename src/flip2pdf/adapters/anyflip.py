"""AnyFlip CDN adapter (resolves book URLs via online.anyflip.com config.js)."""

import json
import re
import httpx
from flip2pdf.adapters.base import SourceAdapter
from flip2pdf.models import PageAsset, SourceSpec

_ANYFLIP_RE = re.compile(
    r"https?://(?:online\.)?anyflip\.com/([a-zA-Z0-9_-]+)/([a-zA-Z0-9_-]+)"
)


def parse_anyflip_config(
    js_text: str,
    base_cdn_url: str,
    adapter_name: str = "anyflip",
    prefer_large: bool = True,
) -> SourceSpec:
    """Parse AnyFlip config.js text into a SourceSpec."""
    match = re.search(r"var\s+htmlConfig\s*=\s*(\{.*\})\s*;?\s*$", js_text, re.DOTALL)
    if not match:
        raise ValueError("Could not locate htmlConfig JSON in config.js")

    cfg = json.loads(match.group(1))
    meta = cfg.get("meta") or {}
    title = meta.get("title") or "Untitled Flipbook"
    pages_raw = cfg.get("fliphtml5_pages") or []
    page_count = int(meta.get("pageCount") or len(pages_raw) or 0)

    base = base_cdn_url.rstrip("/")
    pages: list[PageAsset] = []
    if pages_raw:
        for idx, entry in enumerate(pages_raw, start=1):
            rel = (entry.get("n") or [""])[0].replace("\\/", "/").lstrip("./")
            if prefer_large:
                rel = rel.replace("files/mobile/", "files/large/")
            if not rel.startswith("files/"):
                rel = f"files/large/{idx}.webp" if prefer_large else f"files/mobile/{idx}.webp"
            pages.append(PageAsset(index=idx, url=f"{base}/{rel}"))
    elif page_count > 0:
        folder = "large" if prefer_large else "mobile"
        for idx in range(1, page_count + 1):
            pages.append(PageAsset(index=idx, url=f"{base}/files/{folder}/{idx}.webp"))

    return SourceSpec(adapter_name=adapter_name, title=title, pages=pages)


def resolve_html_config_cdn(base_cdn: str, adapter_name: str) -> SourceSpec:
    """Fetch mobile/javascript/config.js from a FlipHTML5/AnyFlip CDN and probe /files/large/."""
    config_url = f"{base_cdn.rstrip('/')}/mobile/javascript/config.js"
    resp = httpx.get(config_url, timeout=20.0, follow_redirects=True)
    resp.raise_for_status()
    spec = parse_anyflip_config(resp.text, base_cdn, adapter_name=adapter_name, prefer_large=True)
    if spec.pages and spec.pages[0].url and "/files/large/" in spec.pages[0].url:
        try:
            head = httpx.head(spec.pages[0].url, timeout=10.0, follow_redirects=True)
            if head.status_code >= 400:
                spec = parse_anyflip_config(
                    resp.text, base_cdn, adapter_name=adapter_name, prefer_large=False
                )
                spec.warnings.append("/files/large/ unavailable; fell back to /files/mobile/.")
        except httpx.HTTPError:
            pass
    return spec


class AnyFlipAdapter(SourceAdapter):
    """Resolves AnyFlip URLs directly from the public online.anyflip.com CDN."""

    name = "anyflip"

    def can_handle(self, source: str) -> bool:
        return bool(_ANYFLIP_RE.match(source.strip()))

    def resolve(self, source: str) -> SourceSpec:
        m = _ANYFLIP_RE.match(source.strip())
        if not m:
            raise ValueError(f"Invalid AnyFlip URL: {source}")
        base_cdn = f"https://online.anyflip.com/{m.group(1)}/{m.group(2)}"
        return resolve_html_config_cdn(base_cdn, adapter_name=self.name)
