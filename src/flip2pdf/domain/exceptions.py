"""Custom domain exception hierarchy for flip2pdf v2."""


class Flip2PdfError(Exception):
    """Base exception for all domain and pipeline errors in flip2pdf."""


class BrokenCMapError(Flip2PdfError):
    """Raised when an existing PDF text stream has an unreadable or corrupted CMap."""


class PdfStripError(Flip2PdfError):
    """Raised when surgical text stripping fails or alters embedded image streams."""


class GlyphlessFontError(Flip2PdfError):
    """Raised when constructing or attaching the shared Type0/CID GlyphlessFont fails."""


class OcrBackendError(Flip2PdfError):
    """Raised when text detection or recognition backend execution fails."""


class SourceAdapterError(Flip2PdfError):
    """Raised when resolving or streaming pages from an external or local source fails."""


class ExportError(Flip2PdfError):
    """Raised when serializing or exporting a DocumentIR artifact fails."""


class BatchWorkerError(Flip2PdfError):
    """Raised when batch queue validation, staging, or manifest handling fails."""


class InvalidQuadError(Flip2PdfError):
    """Raised when a 4-point polygon quad is malformed or has zero area."""


class BatchGateError(Flip2PdfError):
    """Raised when a processed PDF fails pre-promotion regression checks."""
