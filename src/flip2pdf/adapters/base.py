"""Base interface for source adapters."""

from abc import ABC, abstractmethod
from flip2pdf.models import SourceSpec


class SourceAdapter(ABC):
    """Discovers ordered page assets from a URL, file, or directory."""

    name: str = "base"

    @abstractmethod
    def can_handle(self, source: str) -> bool:
        """Return True if this adapter can resolve the given source."""

    @abstractmethod
    def resolve(self, source: str) -> SourceSpec:
        """Resolve the source into an ordered SourceSpec."""
