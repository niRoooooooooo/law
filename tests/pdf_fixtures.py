"""
Synthetic PDF builders for tests (no real documents).

make_fragmented_pdf() mimics the operator pattern of the Google Docs
PDF renderer seen in real uploads: every word is its own BT/ET block
with a flipped text matrix and a Td that carries a vertical offset,
and every glyph is a separate Tj. pypdf's default text extraction
turns such pages into one word per line.
"""

GLYPH_ADVANCE = 6.6   # Courier 11 pt: 600/1000 em
LINE_HEIGHT = 17


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _word_block(word: str, line_x: float, line_y: float, word_x: float) -> str:
    parts = [
        "BT /F1 11 Tf",
        f"1 0 0 -1 {line_x:.0f} {line_y:.0f} Tm",
        f"{word_x:.1f} -{LINE_HEIGHT} Td",
    ]
    for index, char in enumerate(word):
        if index:
            parts.append(f"{GLYPH_ADVANCE:.1f} 0 Td")
        parts.append(f"({_escape(char)}) Tj")
    parts.append("ET")
    return " ".join(parts)


def _pdf_from_streams(streams: list[bytes]) -> bytes:
    page_ids = [3 + 2 * i for i in range(len(streams))]
    font_id = 3 + 2 * len(streams)
    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: (b"<< /Type /Pages /Kids ["
            + b" ".join(f"{p} 0 R".encode() for p in page_ids)
            + f"] /Count {len(streams)} >>".encode()),
    }
    for page_id, stream in zip(page_ids, streams):
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {page_id + 1} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        ).encode()
        objects[page_id + 1] = (
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )
    objects[font_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>"

    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for number in sorted(objects):
        out += f"{offsets[number]:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


def make_fragmented_pdf(pages: list[list[str]]) -> bytes:
    """
    pages: list of pages, each a list of lines. Leading spaces in a
    line become horizontal indentation (one space = one glyph width).
    """
    streams = []
    for lines in pages:
        ops = ["1 0 0 -1 0 792 cm"]
        for row, line in enumerate(lines):
            if not line.strip():
                continue
            line_y = 40 + row * (LINE_HEIGHT + 3)
            indent = len(line) - len(line.lstrip(" "))
            word_x = indent * GLYPH_ADVANCE
            for word in line.strip().split(" "):
                if word:
                    ops.append(_word_block(word, 40, line_y, word_x))
                    word_x += GLYPH_ADVANCE * len(word)
                ops.append(_word_block(" ", 40, line_y, word_x))
                word_x += GLYPH_ADVANCE
        streams.append("\n".join(ops).encode("cp1252"))   # WinAnsiEncoding
    return _pdf_from_streams(streams)
