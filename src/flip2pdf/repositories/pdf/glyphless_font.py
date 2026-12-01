"""Shared minimal Type0/CID GlyphlessFont builder (~232B sfnt + dynamic ToUnicode CMap)."""

from __future__ import annotations

import struct

import pikepdf

from flip2pdf.domain.exceptions import GlyphlessFontError

GLYPHLESS_FONT_RESOURCE_NAME = "/FGLY"
GLYPHLESS_DEFAULT_WIDTH = 500


def build_minimal_glyphless_ttf() -> bytes:
    """Build a minimal valid headless TrueType font (~232 bytes, 1 empty .notdef glyph).

    Used exclusively with PDF text rendering mode 3 (invisible text), giving OCRmyPDF-style
    near-zero font overhead while supporting full Unicode via /ToUnicode CMap.
    """

    def _tbl_checksum(data: bytes) -> int:
        pad = data + b"\x00" * ((4 - len(data) % 4) % 4)
        word_count = len(pad) // 4
        total = sum(int(val) for val in struct.unpack(f">{word_count}I", pad))
        return total & 0xFFFFFFFF

    head = bytearray(54)
    struct.pack_into(">IIHH", head, 0, 0x00010000, 0x00010000, 0, 0)
    struct.pack_into(">IHH", head, 12, 0x5F0F3CF5, 0, 1000)
    struct.pack_into(">hhhh", head, 36, 0, 0, 1000, 1000)
    struct.pack_into(">Hhh", head, 48, 8, 0, 0)

    hhea = struct.pack(
        ">IhhhHhhhhhhhhhhhh",
        0x00010000,
        800,
        -200,
        0,
        GLYPHLESS_DEFAULT_WIDTH,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
    )
    maxp = struct.pack(">IH", 0x00005000, 1)
    hmtx = struct.pack(">Hh", GLYPHLESS_DEFAULT_WIDTH, 0)
    loca = struct.pack(">HH", 0, 0)
    glyf = b"\x00\x00\x00\x00"

    tables = sorted(
        [
            (b"glyf", glyf),
            (b"head", bytes(head)),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
        ],
        key=lambda entry: entry[0],
    )

    num_tables = len(tables)
    entry_selector = 2
    search_range = (1 << entry_selector) * 16
    range_shift = num_tables * 16 - search_range
    header = struct.pack(
        ">IHHHH", 0x00010000, num_tables, search_range, entry_selector, range_shift
    )

    offset = 12 + num_tables * 16
    records = bytearray()
    body = bytearray()
    for tag, data in tables:
        padded = data + b"\x00" * ((4 - len(data) % 4) % 4)
        records.extend(struct.pack(">4sIII", tag, _tbl_checksum(data), offset, len(data)))
        body.extend(padded)
        offset += len(padded)

    return bytes(header + records + body)


class SharedGlyphlessFontBuilder:
    """Builds a single shared Type0/CID GlyphlessFont reused across all pages in a PDF."""

    def __init__(self) -> None:
        self._char_to_cid: dict[str, int] = {}
        self._cid_to_char: dict[int, str] = {}
        self._next_cid = 1

    @property
    def unique_glyph_count(self) -> int:
        """Return the number of unique Unicode characters registered so far."""
        return len(self._char_to_cid)

    def register_text(self, text: str) -> str:
        """Register characters from text into the CID table and return uppercase 4-hex CIDs."""
        if not text:
            return ""
        hex_parts: list[str] = []
        for ch in text:
            cid = self._char_to_cid.get(ch)
            if cid is None:
                if self._next_cid > 0xFFFF:
                    raise GlyphlessFontError("Exceeded 65,535 unique CIDs in shared GlyphlessFont.")
                cid = self._next_cid
                self._char_to_cid[ch] = cid
                self._cid_to_char[cid] = ch
                self._next_cid += 1
            hex_parts.append(f"{cid:04X}")
        return "".join(hex_parts)

    def build_tounicode_cmap(self) -> bytes:
        """Build the Adobe-Identity-UCS /ToUnicode CMap stream mapping CIDs to UTF-16BE."""
        lines = [
            "/CIDInit /ProcSet findresource begin",
            "12 dict begin",
            "begincmap",
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
            "/CMapName /Adobe-Identity-UCS def",
            "/CMapType 2 def",
            "1 begincodespacerange",
            "<0001> <FFFF>",
            "endcodespacerange",
        ]
        entries = sorted(self._cid_to_char.items())
        for start in range(0, len(entries), 100):
            chunk = entries[start : start + 100]
            lines.append(f"{len(chunk)} beginbfchar")
            for cid, ch in chunk:
                utf16_hex = ch.encode("utf-16-be").hex().upper()
                lines.append(f"<{cid:04X}> <{utf16_hex}>")
            lines.append("endbfchar")
        lines.extend(["endcmap", "CMapName currentdict /CMap defineresource pop", "end", "end"])
        return ("\n".join(lines) + "\n").encode("ascii")

    def build_pdf_font_object(self, pdf: pikepdf.Pdf) -> pikepdf.Object:
        """Create one indirect /Type0 GlyphlessFont object to be shared by all pages."""
        if not self._cid_to_char:
            self.register_text(" ")

        ttf_bytes = build_minimal_glyphless_ttf()
        font_file = pdf.make_stream(ttf_bytes)
        font_file["/Length1"] = len(ttf_bytes)

        font_desc = pdf.make_indirect(
            pikepdf.Dictionary(
                {
                    "/Type": pikepdf.Name("/FontDescriptor"),
                    "/FontName": pikepdf.Name("/GlyphlessFont"),
                    "/Flags": 4,
                    "/FontBBox": pikepdf.Array([0, -200, 1000, 800]),
                    "/ItalicAngle": 0,
                    "/Ascent": 800,
                    "/Descent": -200,
                    "/CapHeight": 700,
                    "/StemV": 80,
                    "/FontFile2": font_file,
                }
            )
        )
        cid_font = pdf.make_indirect(
            pikepdf.Dictionary(
                {
                    "/Type": pikepdf.Name("/Font"),
                    "/Subtype": pikepdf.Name("/CIDFontType2"),
                    "/BaseFont": pikepdf.Name("/GlyphlessFont"),
                    "/CIDSystemInfo": pikepdf.Dictionary(
                        {"/Registry": "Adobe", "/Ordering": "Identity", "/Supplement": 0}
                    ),
                    "/FontDescriptor": font_desc,
                    "/DW": GLYPHLESS_DEFAULT_WIDTH,
                }
            )
        )
        to_unicode = pdf.make_stream(self.build_tounicode_cmap())
        return pdf.make_indirect(
            pikepdf.Dictionary(
                {
                    "/Type": pikepdf.Name("/Font"),
                    "/Subtype": pikepdf.Name("/Type0"),
                    "/BaseFont": pikepdf.Name("/GlyphlessFont"),
                    "/Encoding": pikepdf.Name("/Identity-H"),
                    "/DescendantFonts": pikepdf.Array([cid_font]),
                    "/ToUnicode": to_unicode,
                }
            )
        )

    @staticmethod
    def attach_font_to_page(
        pdf: pikepdf.Pdf,
        page: pikepdf.Page,
        font_obj: pikepdf.Object,
        font_name: str = GLYPHLESS_FONT_RESOURCE_NAME,
    ) -> None:
        """Attach the shared /Type0 font object to a page's /Resources/Font dictionary."""
        res = page.get("/Resources", None)
        if not isinstance(res, pikepdf.Dictionary):
            res = pdf.make_indirect(pikepdf.Dictionary())
            page["/Resources"] = res

        font_dict = res.get("/Font", None)
        if not isinstance(font_dict, pikepdf.Dictionary):
            font_dict = pikepdf.Dictionary()
            res["/Font"] = font_dict

        key = font_name if font_name.startswith("/") else f"/{font_name}"
        font_dict[key] = font_obj
