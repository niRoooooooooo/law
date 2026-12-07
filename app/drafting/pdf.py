"""
Legal-size PDF (8.5 x 14 in) with stamp-paper space on EVERY page.

Layout (points; 72 pt = 1 in):
- The top STAMP_SPACE_PT of every page is left completely blank for the
  stamp paper. Nothing is drawn there: no header, page number or text.
- Page 1: the title starts directly below the stamp space.
- Page 2+: "Page/0N" (bold, underlined, centred) directly below the stamp
  space, then the text.
- Every page except the last: "Continued Page/0N" at the bottom right.
- Body: Liberation Sans (Arial metrics, bundled) 11.5 pt, line spacing 1.4,
  justified; numbered conditions with a hanging indent; a condition is
  kept on one page where possible; table rows never split; the closing
  paragraph, signatures and witnesses are kept together on the last page.

ReportLab is pure Python and needs no system libraries on Windows.
"""

import io
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import LEGAL
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from app.drafting.document import to_reportlab
from app.drafting.formatting import page_label

# ------------------------------------------
# Page geometry
# ------------------------------------------

PAGE_WIDTH, PAGE_HEIGHT = LEGAL            # 612 x 1008 pt

# Blank stamp-paper space at the top of EVERY page. The two sample
# agreements were not available on this machine to measure; the value is
# the team's stated measurement (about 4.3 in from the top of the page to
# the top of the page-1 title and of "Page/02"). 4.3 in = 309.6 pt.
STAMP_SPACE_PT = 310

MARGIN_X = 54                               # 0.75 in left and right
MARGIN_BOTTOM = 54                          # 0.75 in
CONTENT_TOP = PAGE_HEIGHT - STAMP_SPACE_PT  # first y below the stamp space

PAGE_LABEL_SIZE = 12
PAGE_LABEL_BASELINE = CONTENT_TOP - 13      # "Page/0N" just below the stamp space
LATER_FRAME_TOP = CONTENT_TOP - 32          # text starts below "Page/0N"
CONTINUED_SIZE = 11
CONTINUED_BASELINE = MARGIN_BOTTOM + 2
FRAME_BOTTOM = MARGIN_BOTTOM + 22           # keeps text clear of "Continued Page/0N"
FRAME_WIDTH = PAGE_WIDTH - 2 * MARGIN_X

BODY_SIZE = 11.5
LEADING = round(BODY_SIZE * 1.4, 1)         # 16.1
TITLE_SIZE = 14

# ------------------------------------------
# Fonts (bundled, OFL; see fonts/LICENSE-liberation-sans.txt)
# ------------------------------------------

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT = "LiberationSans"
FONT_BOLD = "LiberationSans-Bold"
_FONT_FILES = {
    FONT: "LiberationSans-Regular.ttf",
    FONT_BOLD: "LiberationSans-Bold.ttf",
    "LiberationSans-Italic": "LiberationSans-Italic.ttf",
    "LiberationSans-BoldItalic": "LiberationSans-BoldItalic.ttf",
}


def _register_fonts() -> None:
    registered = set(pdfmetrics.getRegisteredFontNames())
    for name, filename in _FONT_FILES.items():
        if name not in registered:
            pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))
    addMapping(FONT, 0, 0, FONT)
    addMapping(FONT, 1, 0, FONT_BOLD)
    addMapping(FONT, 0, 1, "LiberationSans-Italic")
    addMapping(FONT, 1, 1, "LiberationSans-BoldItalic")


_register_fonts()

# ------------------------------------------
# Styles
# ------------------------------------------

_BASE = dict(fontName=FONT, fontSize=BODY_SIZE, leading=LEADING,
             allowWidows=0, allowOrphans=0,
             bulletFontName=FONT, bulletFontSize=BODY_SIZE)

STYLES = {
    "title": ParagraphStyle("title", **{**_BASE, "fontName": FONT_BOLD,
                            "fontSize": TITLE_SIZE, "leading": 18},
                            alignment=TA_CENTER, spaceAfter=16),
    "para": ParagraphStyle("para", **_BASE, alignment=TA_JUSTIFY, spaceAfter=9),
    "center": ParagraphStyle("center", **{**_BASE, "fontName": FONT_BOLD},
                             alignment=TA_CENTER, spaceBefore=2, spaceAfter=9,
                             keepWithNext=1),
    "right": ParagraphStyle("right", **_BASE, alignment=TA_RIGHT, spaceAfter=8),
    "heading": ParagraphStyle("heading", **{**_BASE, "fontName": FONT_BOLD},
                              alignment=TA_LEFT, spaceBefore=4, spaceAfter=7,
                              keepWithNext=1),
    "subheading": ParagraphStyle("subheading", **{**_BASE, "fontName": FONT_BOLD},
                                 alignment=TA_LEFT, spaceBefore=2, spaceAfter=2,
                                 keepWithNext=1),
    "item": ParagraphStyle("item", **_BASE, alignment=TA_LEFT, leftIndent=44,
                           bulletIndent=22, spaceAfter=0),
    "condition": ParagraphStyle("condition", **_BASE, alignment=TA_JUSTIFY,
                                leftIndent=36, bulletIndent=12, spaceAfter=7),
    "cell": ParagraphStyle("cell", **_BASE, alignment=TA_LEFT),
    "cell_bold": ParagraphStyle("cell_bold", **{**_BASE, "fontName": FONT_BOLD},
                                alignment=TA_CENTER),
    "sign": ParagraphStyle("sign", **_BASE, alignment=TA_LEFT),
    "witness_head": ParagraphStyle("witness_head", **{**_BASE, "fontName": FONT_BOLD},
                                   alignment=TA_LEFT, spaceBefore=22, spaceAfter=4,
                                   keepWithNext=1),
}

SIGN_LINE = "_" * 30
SIGNATURE_LINE = "_" * 24          # fits beside "Signature:" in a half column


# ------------------------------------------
# Flowables that remember their block (for preview pagination)
# ------------------------------------------

class _Para(Paragraph):
    block_index: int | None = None

    def split(self, avail_width, avail_height):
        parts = super().split(avail_width, avail_height)
        for part in parts:
            part.block_index = self.block_index
        return parts


def _para(text_markup: str, style: str, index: int | None, **kw) -> _Para:
    p = _Para(text_markup, STYLES[style], **kw)
    p.block_index = index
    return p


def _table(data, col_widths, style_cmds, index):
    t = Table(data, colWidths=col_widths, repeatRows=0, splitByRow=1)
    t.setStyle(TableStyle(style_cmds))
    t.block_index = index
    return t


# ------------------------------------------
# Blocks -> flowables
# ------------------------------------------

def _rl(text: str) -> str:
    return to_reportlab(text or "")


def _block_flowables(block: dict, index: int) -> list:
    kind = block["kind"]
    if kind == "title":
        return [_para(f"<u>{_rl(block['text'])}</u>", "title", index)]
    if kind in ("para", "center", "right", "heading", "subheading"):
        return [_para(_rl(block["text"]), kind, index)]
    if kind == "list":
        items = [_para(_rl(text), "item", index if n == 1 else None, bulletText=f"{n}.")
                 for n, text in enumerate(block["items"], 1)]
        items[-1].style = ParagraphStyle("item_last", parent=STYLES["item"], spaceAfter=6)
        return [KeepTogether(items)]
    if kind == "condition":
        p = _para(_rl(block["text"]), "condition", index, bulletText=f"{block['number']}.")
        return [KeepTogether([p])]
    if kind == "table":
        return [_rent_table(block, index)]
    if kind == "signatures":
        return [_signatures(block, index)]
    if kind == "witnesses":
        return _witnesses(block, index)
    return []   # condition_off, group_end: preview only


def _rent_table(block: dict, index: int) -> Table:
    columns = len(block["header"])
    label_width = 112
    value_width = (FRAME_WIDTH - label_width) / max(1, columns - 1)
    header = [_para(xml_escape(h), "cell_bold", None) for h in block["header"]]
    rows = [header]
    for row in block["rows"]:
        rows.append([_para(xml_escape(row[0]), "cell", None)]
                    + [_para(xml_escape(c), "cell_bold", None) for c in row[1:]])
    return _table(rows, [label_width] + [value_width] * (columns - 1), [
        ("GRID", (0, 0), (-1, -1), 0.75, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ], index)


def _sign_cell(side: dict | None) -> str:
    if not side:
        return ""
    return f"{_rl(side['label'])} {_rl(side['name'])}"


def _signatures(block: dict, index: int) -> Table:
    half = FRAME_WIDTH / 2
    data = [
        [_para(_sign_cell(block.get("left")), "sign", None),
         _para(_sign_cell(block.get("right")), "sign", None)],
        [_para(f"Signature: {SIGNATURE_LINE}", "sign", None),
         _para(f"Signature: {SIGNATURE_LINE}", "sign", None)],
    ]
    return _table(data, [half, half], [
        ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, 0), 14),
        ("TOPPADDING", (0, 1), (-1, 1), 34),      # space to sign
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ], index)


def _witnesses(block: dict, index: int) -> list:
    half = FRAME_WIDTH / 2
    cells = []
    for number, name in enumerate(block["names"], 1):
        name_text = f"<b>{xml_escape(name)}</b>" if name else SIGN_LINE
        cells.append((f"{number}. {SIGN_LINE}", f"Name: {name_text}"))
    data = [
        [_para(cells[0][0], "sign", None), _para(cells[1][0], "sign", None)],
        [_para(cells[0][1], "sign", None), _para(cells[1][1], "sign", None)],
    ]
    table = _table(data, [half, half], [
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, 0), 30),      # space to sign
        ("TOPPADDING", (0, 1), (-1, 1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ], None)
    return [_para("WITNESSES:", "witness_head", index), table]


def build_story(document: dict) -> list:
    story, closing = [], []
    for index, block in enumerate(document["blocks"]):
        flowables = _block_flowables(block, index)
        if block.get("keep"):
            closing.extend(flowables)
        else:
            if closing:          # @closing only ever ends the document
                story.append(KeepTogether(closing))
                closing = []
            story.extend(flowables)
    if closing:
        story.append(KeepTogether([Spacer(1, 4)] + closing))
    return story


# ------------------------------------------
# Page markers drawn once the page count is known
# ------------------------------------------

class _MarkedCanvas(canvas.Canvas):
    """Draws "Page/0N" and "Continued Page/0N" after the last page is known."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._page_states: list[dict] = []

    def showPage(self):
        self._page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._page_states)
        for number, state in enumerate(self._page_states, 1):
            self.__dict__.update(state)
            self._draw_markers(number, total)
            super().showPage()
        super().save()

    def _draw_markers(self, number: int, total: int) -> None:
        if number > 1:
            label = page_label(number)
            self.setFont(FONT_BOLD, PAGE_LABEL_SIZE)
            self.drawCentredString(PAGE_WIDTH / 2, PAGE_LABEL_BASELINE, label)
            width = pdfmetrics.stringWidth(label, FONT_BOLD, PAGE_LABEL_SIZE)
            self.setLineWidth(0.8)
            y = PAGE_LABEL_BASELINE - 2
            self.line(PAGE_WIDTH / 2 - width / 2, y, PAGE_WIDTH / 2 + width / 2, y)
        if number < total:
            self.setFont(FONT, CONTINUED_SIZE)
            self.drawRightString(PAGE_WIDTH - MARGIN_X, CONTINUED_BASELINE,
                                 f"Continued {page_label(number + 1)}")


class _AgreementDoc(BaseDocTemplate):

    def __init__(self, buffer, title: str):
        super().__init__(
            buffer, pagesize=LEGAL,
            leftMargin=MARGIN_X, rightMargin=MARGIN_X,
            topMargin=STAMP_SPACE_PT, bottomMargin=MARGIN_BOTTOM,
            title=title, author="", subject="", creator="", keywords="",
        )
        frame_args = dict(leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        first = Frame(MARGIN_X, FRAME_BOTTOM, FRAME_WIDTH, CONTENT_TOP - FRAME_BOTTOM,
                      id="first", **frame_args)
        later = Frame(MARGIN_X, FRAME_BOTTOM, FRAME_WIDTH, LATER_FRAME_TOP - FRAME_BOTTOM,
                      id="later", **frame_args)
        self.addPageTemplates([
            PageTemplate(id="First", frames=[first], autoNextPageTemplate="Later"),
            PageTemplate(id="Later", frames=[later]),
        ])
        self.block_pages: dict[int, int] = {}

    def afterFlowable(self, flowable):
        index = getattr(flowable, "block_index", None)
        if index is not None:
            self.block_pages.setdefault(index, self.page)


def render_pdf(document: dict) -> tuple[bytes, dict[int, int], int]:
    """Document -> (PDF bytes, {block index: page number}, page count)."""
    buffer = io.BytesIO()
    doc = _AgreementDoc(buffer, document["title"])
    doc.build(build_story(document), canvasmaker=_MarkedCanvas)
    return buffer.getvalue(), doc.block_pages, doc.page


def paginate(document: dict) -> list[list[tuple[int, dict]]]:
    """
    Blocks grouped by the PDF page they start on, so the HTML preview
    shows the same page breaks as the PDF. Blocks that are not printed
    (removed conditions, group ends) stay with the block before them.
    """
    _, block_pages, total = render_pdf(document)
    pages: list[list[tuple[int, dict]]] = [[] for _ in range(max(1, total))]
    current = 1
    for index, block in enumerate(document["blocks"]):
        current = block_pages.get(index, current)
        pages[min(current, len(pages)) - 1].append((index, block))
    return pages
