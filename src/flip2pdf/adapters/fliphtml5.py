"""FlipHTML5 CDN adapter sharing the htmlConfig config.js format."""

import re
from flip2pdf.adapters.anyflip import parse_anyflip_config, resolve_html_config_cdn
from flip2pdf.adapters.base import SourceAdapter
from flip2pdf.models import SourceSpec

_FLIPHTML5_RE = re.compile(
    r"https?://(?:online\.)?fliphtml5\.com/([a-zA-Z0-9_-]+)/([a-zA-Z0-9_-]+)"
)


class FlipHtml5Adapter(SourceAdapter):
    """Resolves FlipHTML5 URLs from the public online.fliphtml5.com CDN."""

    name = "fliphtml5"

    def can_handle(self, source: str) -> bool:
        return bool(_FLIPHTML5_RE.match(source.strip()))

    def resolve(self, source: str) -> SourceSpec:
        m = _FLIPHTML5_RE.match(source.strip())
        if not m:
            raise ValueError(f"Invalid FlipHTML5 URL: {source}")
        base_cdn = f"https://online.fliphtml5.com/{m.group(1)}/{m.group(2)}"
        return resolve_html_config_cdn(base_cdn, adapter_name=self.name)
