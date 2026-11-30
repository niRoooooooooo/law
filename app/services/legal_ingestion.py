
"""
Legal-source ingestion: PDF/DOCX text -> statutory units.

Phase L2: structure-aware indexing. The text is never rewritten:
every indexed character comes from the source text layer (only
repeated page headers/footers, page numbers and page-bottom
footnotes are separated out, and footnotes are kept as
annotations). Nothing is reconstructed, translated or generated.
No OCR: a PDF without a usable text layer is rejected or warned.

Public interface (unchanged): extract_document_pages,
split_legal_sections, ingest_legal_document, LegalSection,
LegalIngestionResult, MAX_FILE_SIZE, MAX_PDF_PAGES. New section
fields are optional and only add keys to the stored index.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import math
import re

from docx import Document
from pypdf import PdfReader


# Maximum file size for our initial MVP
MAX_FILE_SIZE = 15 * 1024 * 1024

# Safety limit for PDF processing (administrator legal sources only;
# the agreement upload limit lives in document_parser.MAX_PAGES and is
# unchanged). Raised from 150 for full official Acts (e.g. the 179-page
# Labour Act). Pages are read one at a time; the 15 MB file limit and
# MAX_EXTRACTED_CHARACTERS keep memory bounded.
MAX_PDF_PAGES = 300

# Upper bound on extracted text for one legal source (about 3x a dense
# 300-page Act); extraction stops with an error instead of growing
MAX_EXTRACTED_CHARACTERS = 4_000_000

SUPPORTED_FORMATS = {".pdf", ".docx"}


# ----------------------------------------
# Section identifiers
# ----------------------------------------

_BN_DIGITS = "০১২৩৪৫৬৭৮৯"
_TO_ASCII = str.maketrans(_BN_DIGITS, "0123456789")

# English: 1, 19A, 30B (at most 3 digits, so wrapped years such as
# "1991." are never headings). Bangla: ১, ২ক, ৩খ.
_EN_ID = r"\d{1,3}[A-Z]{0,2}"
_BN_ID = r"[০-৯]{1,3}[ক-হ]?"
_END = r"(?=\s*(?:[.:।\-–—]|$))"

# "Section 3. Title", "Section 1: Title", "Sec. 4 - Title"
EXPLICIT_EN = re.compile(rf"^(?:Section|SECTION|Sec\.)\s+(?P<id>{_EN_ID}){_END}")
# "ধারা ৫।", "ধারা ২ক - শিরোনাম"
EXPLICIT_BN = re.compile(rf"^ধারা\s*(?P<id>{_BN_ID}|{_EN_ID}){_END}")
# "1. Short title", "19A. When consent", "1[3. ..." (footnote marker)
BARE_EN = re.compile(
    rf"^(?P<fn>\d{{1,2}}\[)?(?P<id>{_EN_ID})\.\s+(?P<rest>[A-Z\"“‘'(\[].*)$"
)
# "১। সংক্ষিপ্ত শিরোনাম", "২ক। ..."
BARE_BN = re.compile(rf"^(?P<fn>\d{{1,2}}\[)?(?P<id>{_BN_ID})\s*[।.]\s*(?P<rest>\S.*)$")
# Marginal-note layout: "Short title     1. This Act may be called"
MARGINAL_EN = re.compile(
    rf"^(?P<note>[A-Z][A-Za-z ,'’\-]{{1,60}}?)\s{{3,}}"
    rf"(?P<fn>\d{{1,2}}\[)?(?P<id>{_EN_ID})\.\s+(?P<rest>\S.*)$"
)
# "76-123. [Repealed]"
REPEALED_RANGE = re.compile(
    rf"^(?P<id>{_EN_ID}\s*[-–]\s*{_EN_ID})\.\s*\[?\s*(?:Repealed|Omitted)",
    re.IGNORECASE,
)

# Kept for backward compatibility (any line that may start a section)
SECTION_PATTERN = re.compile(
    rf"^(?:(?:section|sec\.?)\s+[0-9]+[a-z]?|ধারা\s*[০-৯0-9]+|{_EN_ID}\.\s+\S|{_BN_ID}\s*[।.]\s*\S)",
    re.IGNORECASE,
)

CHAPTER = re.compile(
    r"^(?P<kw>CHAPTER|Chapter|PART|Part|অধ্যায়|অংশ)\s*"
    r"(?P<id>[IVXLCDM]+|\d{1,2}|[০-৯]{1,2})\b(?P<rest>.*)$"
)
SCHEDULE = re.compile(
    r"^(?:THE\s+)?(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH\s+)?\s*SCHEDULE\b"
    r"|^(?:First|Second|Third|Fourth|Fifth|Sixth)?\s*Schedule\s*$"
    r"|^তফসিল"
)
PREAMBLE = re.compile(r"^(?:Preamble\s+)?(?:WHEREAS|Whereas|যেহেতু)\b")
# Explicit end of the statute ("The End"); anything after it is a
# publisher note, never statutory text
END_MARKER = re.compile(r"^(?:the\s+end|end\s+of\s+(?:the\s+)?(?:act|document))\.?$", re.IGNORECASE)
END_MATTER_HEADING = "Document end matter"
_SMALL_WORDS = {"of", "and", "the", "to", "for", "in", "on", "or", "by", "a", "an"}

CONTENTS = re.compile(
    r"^(?:CONTENTS|TABLE OF CONTENTS|ARRANGEMENT OF SECTIONS|সূচি(?:পত্র)?)\s*$",
    re.IGNORECASE,
)

# Title separators: "Definitions.- In this Act", "Scope.—(1)"
# also "Title._ (1)" (scanned editions) and "Title. (1) Unless"
_TITLE_SPLIT = re.compile(r"\._\s*|\.\s+(?=\(\d)|"
    r"\.?\s*[-–—]+\s*(?=[(\[A-Z“\"]|$)|\.\s*-")

AMENDMENT_TITLE = re.compile(
    r"^(?:Amendment|Substitution|Insertion|Omission|Addition|Repeal|"
    r"Re-?numbering)\s+of\s+(?:new\s+)?(?:section|sections|sub-?section|"
    r"chapter|schedule)s?\s+(?P<target>[\wঀ-৿]+)"
    r"(?:.*?\bof\s+(?P<act>(?:the\s+)?[A-Z][^,]*?(?:Act|Ordinance)[^,]*?"
    r"(?:\d{4})|Act\s+No\.?\s*\S+\s+of\s+\d{4}))?",
    re.IGNORECASE,
)

_RANGE_TAIL = re.compile(r"^\(\w+\)\s*(?:and|or|to|[-–])\s*\(\w+\)")

SUBSECTION = re.compile(r"^\((?P<id>\d{1,3}[A-Z]?|[০-৯]{1,3}[ক-হ]?)\)")
_COMPONENTS = (
    ("proviso", re.compile(r"^(?:Provided\b|তবে\s+শর্ত)", re.MULTILINE)),
    ("explanation", re.compile(r"^(?:Explanation\b|ব্যাখ্যা)", re.MULTILINE)),
    ("illustration", re.compile(r"^(?:Illustrations?\b|দৃষ্টান্ত)", re.MULTILINE)),
    ("exception", re.compile(r"^(?:Exceptions?\b|ব্যতিক্রম)", re.MULTILINE)),
)
_DEFINITION = re.compile(r"[“\"][^”\"\n]{1,60}[”\"]\s+(?:means|includes)\b")
_REPEALED = re.compile(r"^\W{0,4}(?:Repealed|Omitted)\b|^\[\s*(?:Repealed|Omitted)", re.I)

# Page furniture
# Copyright notices only ("©", "(c) 2024", "All rights reserved"),
# never a statute that merely mentions copyright
_COPYRIGHT = re.compile(r"©|\(c\)\s*\d{4}|\ball rights reserved\b", re.IGNORECASE)
_BARE_PAGE_NUMBER = re.compile(
    r"^(?:page\s*)?[-–(]?\s*[0-9০-৯]{1,4}\s*[-–)]?"
    r"(?:\s*(?:of|/)\s*[0-9০-৯]{1,4})?$",
    re.IGNORECASE,
)
_FOOTNOTE_START = re.compile(r"^(?:\d{1,2}|\*{1,3})\s+\S")
_AMEND_WORDS = re.compile(
    r"\b(?:inserted|substituted|omitted|added|repealed|amended|"
    r"re-?numbered|renumbered)\b",
    re.IGNORECASE,
)
_FOOTNOTE_LINE = re.compile(r"^\d{1,2}\s{1,3}\S.*", re.IGNORECASE)
_ACT_NUMBER = re.compile(
    r"\bAct\s+No\.?\s*(?P<no>[IVXLCDM]+|\d{1,3})\s+of\s+(?P<year>\d{4})",
    re.IGNORECASE,
)
_ACT_TITLE = re.compile(
    r"^(?:THE\s+)?[A-Z][^\n|]{2,120}?\b(?:Act|ACT|Ordinance|ORDINANCE)\b"
    r"(?:\s*\([^)]*\))?,?\s*\d{4}"
)


# One extracted legal unit (section, preamble, schedule, ...)
@dataclass
class LegalSection:
    heading: str
    content: str
    page_start: int | None = None
    page_end: int | None = None
    # Phase L2 (optional; older index files simply lack them)
    kind: str = "section"
    section_number: str | None = None
    title: str | None = None
    chapter: str | None = None
    provision_type: str = "statutory_text"
    status: str | None = None
    amends: dict | None = None
    subsections: list[str] = field(default_factory=list)
    components: list[str] = field(default_factory=list)
    annotations: list[dict] = field(default_factory=list)


# Complete ingestion result
@dataclass
class LegalIngestionResult:
    filename: str
    total_characters: int
    sections: list[LegalSection] = field(default_factory=list)
    unreadable_pages: list[int] = field(default_factory=list)
    # Phase L2
    warnings: list[str] = field(default_factory=list)
    document_profile: dict = field(default_factory=dict)


# ----------------------------------------
# FUNCTION 1: READ PDF OR DOCX
# ----------------------------------------

def extract_document_pages(
    file_path: Path
) -> tuple[list[tuple[int | None, str]], list[int]]:

    extension = file_path.suffix.lower()
    pages = []
    unreadable_pages = []

    if extension == ".pdf":

        reader = PdfReader(str(file_path))

        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(
                "PDF exceeds the current page limit."
            )

        extracted = 0

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            extracted += len(text)
            if extracted > MAX_EXTRACTED_CHARACTERS:
                raise ValueError(
                    "PDF text exceeds the legal-source extraction limit."
                )

            if text.strip():
                pages.append((page_number, text))
            else:
                unreadable_pages.append(page_number)

    elif extension == ".docx":

        document = Document(str(file_path))

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        # DOCX pages cannot be reliably determined
        pages.append((None, "\n".join(paragraphs)))

    else:
        raise ValueError(
            "Only PDF and DOCX files are supported."
        )

    return pages, unreadable_pages


# ----------------------------------------
# Page cleaning (headers, footers, footnotes)
# ----------------------------------------

def _furniture_key(line: str) -> str:
    key = line.strip().translate(_TO_ASCII).casefold()
    key = re.sub(r"\d+", "#", key)
    return re.sub(r"\s+", " ", key)


def _strip_page_furniture(pages):
    """
    Remove lines that repeat at the top or bottom of many pages
    (running headers/footers, browser print headers, copyright
    lines) and bare page numbers. Returns (pages, removed_count).
    """
    edge = 3
    counts = Counter()
    for _, text in pages:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        keys = {_furniture_key(ln) for ln in lines[:edge] + lines[-edge:]}
        counts.update(keys)

    threshold = max(2, math.ceil(0.3 * len(pages))) if len(pages) >= 2 else None
    removed = 0
    cleaned = []

    for page_number, text in pages:
        lines = text.splitlines()
        positions = [i for i, ln in enumerate(lines) if ln.strip()]
        edges = set(positions[:edge] + positions[-edge:])
        outer = set(positions[:1] + positions[-1:])
        kept = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            # Statutory structure is never treated as page furniture
            protected = (
                len(stripped) > 120 or SUBSECTION.match(stripped)
                or _match_heading(line) or CHAPTER.match(stripped)
            )
            if i in edges and not protected:
                key = _furniture_key(line)
                if (
                    (threshold and counts[key] >= threshold and len(key) > 1)
                    or (i in outer and _BARE_PAGE_NUMBER.match(stripped))
                    or _COPYRIGHT.search(stripped)
                ):
                    removed += 1
                    continue
            kept.append(line)
        cleaned.append((page_number, "\n".join(kept)))

    return cleaned, removed


def _split_footnotes(text: str) -> tuple[str, list[str]]:
    """
    Separate page-bottom footnotes (amendment history etc.) from the
    statutory text. Footnotes are returned, never discarded.
    """
    lines = text.splitlines()
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    if not non_empty:
        return text, []

    start = None

    # 1. A footnote rule rendered as a long run of spaces
    for i, line in enumerate(lines):
        if line and not line.strip() and len(line) >= 20:
            after = [ln.strip() for ln in lines[i + 1:] if ln.strip()]
            if (
                after and len(after) <= 15
                and (_FOOTNOTE_START.match(after[0]) or _AMEND_WORDS.search(after[0]))
                and not _starts_unit(after[0])
            ):
                start = i + 1
                break

    # 2. Otherwise: numbered amendment notes at the very bottom
    if start is None:
        tail = non_empty[-8:]
        for i in tail:
            stripped = lines[i].strip()
            if _FOOTNOTE_LINE.match(stripped) and _AMEND_WORDS.search(
                " ".join(ln.strip() for ln in lines[i:i + 3])
            ) and not _starts_unit(stripped):
                start = i
                break

    if start is None:
        return text, []

    notes = []
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if _FOOTNOTE_START.match(stripped) or not notes:
            notes.append(stripped)
        else:
            notes[-1] += " " + stripped

    return "\n".join(lines[:start]), notes


def _starts_unit(line: str) -> bool:
    return bool(
        EXPLICIT_EN.match(line) or EXPLICIT_BN.match(line)
        or CHAPTER.match(line) or REPEALED_RANGE.match(line)
    )


# ----------------------------------------
# Heading recognition
# ----------------------------------------

def _id_key(identifier: str) -> tuple[int, str]:
    ascii_id = identifier.translate(_TO_ASCII)
    match = re.match(r"(\d+)(.*)", ascii_id)
    return (int(match.group(1)), match.group(2)) if match else (0, ascii_id)


def _match_heading(raw_line: str):
    """(kind, identifier, rest, marginal_note, footnote_marker) or None."""
    line = raw_line.strip()
    if not line:
        return None

    match = REPEALED_RANGE.match(line)
    if match:
        return "repealed_range", re.sub(r"\s+", "", match.group("id")), line, None, False

    for pattern in (EXPLICIT_EN, EXPLICIT_BN):
        match = pattern.match(line)
        if match:
            return "explicit", match.group("id"), line[match.end():], None, False

    match = MARGINAL_EN.match(raw_line.lstrip())
    if match:
        return ("bare", match.group("id"), match.group("rest"),
                match.group("note").strip(), bool(match.group("fn")))

    if len(line) > 140:
        return None

    for pattern in (BARE_EN, BARE_BN):
        match = pattern.match(line)
        if match:
            return "bare", match.group("id"), match.group("rest"), None, bool(match.group("fn"))

    return None


def _title_key(text: str) -> str:
    text = re.sub(r"-\s+", "", text.casefold())
    return re.sub(r"[^\w]+", "", text)


def _title_from(rest: str, need_separator: bool = False) -> str | None:
    rest = rest.strip().lstrip(".:।-–— ").strip()
    if not rest:
        return None
    parts = _TITLE_SPLIT.split(rest, maxsplit=1)
    title = parts[0].strip().rstrip(".:")
    if len(parts) == 1 and (need_separator or len(title) > 100):
        return None  # body text, not a title
    return title or None


# ----------------------------------------
# FUNCTION 2: DIVIDE TEXT INTO SECTIONS
# ----------------------------------------

class _Builder:

    def __init__(self):
        self.units: list[dict] = []
        self.chapter: str | None = None
        self.in_schedule = False
        self.sequence: list[dict] = []      # units of the current numbering run
        self.last_key = None
        self.preamble_seen = False
        self.toc_titles: dict[tuple, str] = {}
        self.ended = False
        self.contents_seen = False
        self.new_unit("introduction", "Document introduction", None)

    @property
    def current(self) -> dict:
        return self.units[-1]

    def new_unit(self, kind, heading, page, **extra):
        unit = {
            "kind": kind, "heading": heading, "lines": [], "page_start": page,
            "page_end": page, "chapter": self.chapter, "markers": set(),
            "annotations": [], **extra,
        }
        self.units.append(unit)
        return unit

    def add_line(self, line, page):
        unit = self.current
        unit["lines"].append(line)
        if unit["page_start"] is None:
            unit["page_start"] = page
        if page is not None:
            unit["page_end"] = page
        unit["markers"].update(
            (page, int(m)) for m in re.findall(r"(?<![\d\w])(\d{1,2})\[", line)
        )

    def take_marginal_note(self, key) -> str | None:
        """
        Short trailing lines just before a heading may be that
        section's margin note. Accepted only when they match the
        title given in the document's own contents list, because in
        some layouts the note follows the first line instead.
        """
        expected = self.toc_titles.get(key)
        if not expected:
            return None
        lines = self.current["lines"]
        block = []
        for line in reversed(lines):
            if (
                len(line) <= 20 and not line.startswith("(")
                and not line.rstrip().endswith((".", ";", ":"))
            ):
                block.insert(0, line)
            else:
                break
        if len(block) >= 2 and len(block) < len(lines):
            note = " ".join(block)
            if _title_key(note) == _title_key(expected):
                del lines[-len(block):]
                return note
        return None

    def close_contents_run(self):
        """Numbering restarted: the run so far was a contents list."""
        for unit in self.sequence:
            unit["toc"] = True
            number = unit.get("section_number")
            if number and unit["kind"] == "section":
                title = _title_from(unit["heading"].split(".", 1)[-1])
                if title and unit["lines"] and unit["lines"][0][:1].islower():
                    title += " " + unit["lines"][0]
                if title:
                    self.toc_titles[_id_key(number)] = title
        self.sequence = []

    def toc_like_run(self) -> bool:
        """
        Is the numbering run so far a contents list? Needs a contents
        header ("CONTENTS", "ARRANGEMENT OF SECTIONS") before it, or a
        long run of entries that carry almost no text.
        """
        if len(self.sequence) < 5:
            return False
        sizes = [sum(len(ln) for ln in unit["lines"]) for unit in self.sequence]
        average = sum(sizes) / len(sizes)
        if self.contents_seen:
            return average < 150
        return len(self.sequence) >= 10 and average < 60


def split_legal_sections(
    pages: list[tuple[int | None, str]],
    footnotes: dict | None = None,
) -> list[LegalSection]:

    return _split(pages, footnotes)[0]


def _split(pages, footnotes=None) -> tuple[list[LegalSection], int]:
    """(sections, number of table-of-contents entries excluded)"""

    builder = _Builder()
    pending_title_line = False

    for page_number, text in pages:

        lines = text.splitlines()
        index = 0

        while index < len(lines):
            raw_line = lines[index]
            index += 1
            line = raw_line.strip()

            if not line:
                continue

            # Wrapped heading title, e.g. "Section 4. ... — subsections"
            # followed by "(1) and (2) only" or "employment"
            if pending_title_line:
                pending_title_line = False
                unit = builder.current
                if (
                    not unit["lines"] and len(line) <= 60
                    and (line[:1].islower() or _RANGE_TAIL.match(line))
                    and not _match_heading(raw_line)
                ):
                    unit["heading"] += " " + line
                    explicit = EXPLICIT_EN.match(unit["heading"]) or EXPLICIT_BN.match(unit["heading"])
                    if explicit:
                        unit["title"] = _title_from(unit["heading"][explicit.end():])
                    continue

            if builder.ended:
                builder.add_line(line, page_number)
                continue

            if END_MARKER.match(line) and len(builder.units) > 1:
                builder.ended = True
                builder.new_unit("end_matter", END_MATTER_HEADING, page_number, chapter=None)
                builder.add_line(line, page_number)
                continue

            # Chapters / parts
            chapter = CHAPTER.match(line)
            if chapter:
                rest = chapter.group("rest")
                rest_text = rest.strip(" .:-–—")
                if not rest_text or not rest_text[:1].islower():
                    inline = re.search(r"\bSection\s+\d", rest)
                    name = f"{chapter.group('kw')} {chapter.group('id')}"
                    title = (rest[:inline.start()] if inline else rest).strip(
                        " .:-–—")
                    if not title:
                        caps = []
                        while index < len(lines) and len(caps) < 3:
                            nxt = lines[index].strip()
                            if not nxt:
                                index += 1
                                continue
                            letters = [c for c in nxt if c.isalpha()]
                            words = re.findall(r"[^\W\d_]+", nxt)
                            upper = letters and sum(c.isupper() for c in letters) / len(letters) > 0.8
                            title_case = not caps and words and all(
                                w[0].isupper() or w in _SMALL_WORDS for w in words
                            ) and not nxt.endswith(".")
                            if (
                                (upper or title_case)
                                and not _match_heading(lines[index])
                                and not CHAPTER.match(nxt)
                                and len(nxt) <= 80
                            ):
                                caps.append(nxt)
                                index += 1
                                if not upper:
                                    break
                            else:
                                break
                        title = " ".join(caps)
                    builder.chapter = f"{name} — {title}" if title else name
                    builder.in_schedule = False
                    if inline:
                        lines.insert(index, rest[inline.start():])
                    continue

            if SCHEDULE.match(line):
                builder.sequence.append(
                    builder.new_unit("schedule", line, page_number, chapter=None)
                )
                builder.in_schedule = True
                continue

            if PREAMBLE.match(line) and not builder.preamble_seen:
                builder.preamble_seen = True
                builder.chapter = None
                builder.in_schedule = False
                builder.new_unit("preamble", "Preamble", page_number)
                builder.add_line(line, page_number)
                continue

            if CONTENTS.match(line) and not builder.sequence:
                builder.contents_seen = True

            heading = _match_heading(raw_line)
            accepted = False

            if heading:
                kind, identifier, rest, note, footnoted = heading
                key = _id_key(identifier.split("-")[0])

                if kind == "explicit":
                    accepted = True
                elif kind == "repealed_range":
                    accepted = not builder.in_schedule
                elif not builder.in_schedule:
                    last = builder.last_key
                    if last is None or (key > last and key[0] - last[0] <= 60):
                        accepted = True
                    elif key == (1, "") and builder.toc_like_run():
                        accepted = True      # numbering restarts after contents
                        builder.close_contents_run()

            if not accepted:
                builder.add_line(line, page_number)
                continue

            margin = note or builder.take_marginal_note(key)
            # A bare "3. The communication of ..." line is body text;
            # only take a title when a separator ("Title.-") shows one
            title = (
                margin or builder.toc_titles.get(key)
                or _title_from(rest, need_separator=kind != "explicit")
            )
            unit = builder.new_unit(
                "repealed_range" if kind == "repealed_range" else "section",
                line, page_number,
                section_number=identifier, title=title,
                footnoted=footnoted,
            )
            if kind == "repealed_range":
                unit["status"] = "repealed"
            builder.sequence.append(unit)
            builder.last_key = _id_key(identifier.split("-")[-1])

            # A title-only explicit heading may wrap onto one more line
            pending_title_line = (
                kind == "explicit" and not re.search(r"[.:;]\s*$|[-–—]\s*\(", line)
            )

        # Attach this page's footnotes to the unit whose marker they explain
        for note in (footnotes or {}).get(page_number, []):
            number = re.match(r"\d{1,2}", note)
            target = builder.current
            if number:
                for unit in builder.units:
                    if (page_number, int(number.group())) in unit["markers"]:
                        target = unit
                        break
            target["annotations"].append({"page": page_number, "text": note})

    return _finalise(builder.units)


def _finalise(units: list[dict]) -> tuple[list[LegalSection], int]:

    # Contents-page entries: a numbered unit whose number reappears
    # later with real text is a table-of-contents line, not a section
    by_number: dict[tuple, list[int]] = {}
    for position, unit in enumerate(units):
        if unit.get("section_number"):
            by_number.setdefault(_id_key(unit["section_number"]), []).append(position)
        elif unit["kind"] == "schedule":
            by_number.setdefault(("schedule", unit["heading"].casefold()), []).append(position)

    def size(unit):
        return sum(len(line) for line in unit["lines"])

    drop = {p for p, unit in enumerate(units) if unit.get("toc")}
    for positions in by_number.values():
        if len(positions) < 2:
            continue
        main = max(positions, key=lambda p: size(units[p]) + len(units[p]["heading"]))
        for position in positions:
            if position < main and size(units[position]) < 300:
                drop.add(position)

    sections = []
    for position, unit in enumerate(units):
        if position in drop:
            continue

        content = "\n".join(unit["lines"]).strip()
        if unit["kind"] == "introduction" and not content:
            continue

        number = unit.get("section_number")
        duplicate = bool(
            number and len([p for p in by_number.get(_id_key(number), [])
                            if p not in drop]) > 1
        )
        title = unit.get("title")
        provision_type = "statutory_text"
        amends = None
        status = unit.get("status")

        if unit["kind"] in ("introduction", "end_matter"):
            provision_type = "front_matter" if unit["kind"] == "introduction" else "end_matter"
        elif title:
            amendment = AMENDMENT_TITLE.match(title)
            if amendment:
                provision_type = "amendment_instruction"
                amends = {"section": amendment.group("target")}
                if amendment.group("act"):
                    amends["act"] = amendment.group("act").strip()

        first_text = (unit["heading"] if unit["kind"] == "section" else "")
        rest_text = first_text.split(".", 1)[-1] if number else ""
        if status is None and (
            _REPEALED.search(rest_text.strip()) or _REPEALED.search(content[:80])
        ):
            status = "repealed"

        components = [name for name, pattern in _COMPONENTS if pattern.search(content)]
        if _DEFINITION.search(content) and len(_DEFINITION.findall(content)) >= 2:
            components.append("definitions")

        subsections = []
        for line in content.splitlines():
            match = SUBSECTION.match(line.strip())
            if match and match.group("id") not in subsections:
                subsections.append(match.group("id"))

        annotations = list(unit["annotations"])
        if unit.get("footnoted"):
            annotations.insert(0, {
                "page": unit["page_start"],
                "text": "Section text carries an amendment marker; see footnote.",
            })

        sections.append(LegalSection(
            heading=unit["heading"],
            content=content,
            page_start=unit["page_start"],
            page_end=unit["page_end"],
            kind=unit["kind"],
            section_number=number,
            title=title,
            chapter=unit.get("chapter"),
            provision_type=provision_type,
            status=status,
            amends=amends,
            subsections=subsections,
            components=components,
            annotations=annotations + (
                [{"page": None, "text": "Duplicate section number in this document."}]
                if duplicate else []
            ),
        ))

    return sections, len(drop)


# ----------------------------------------
# Document profile and text-quality checks
# ----------------------------------------

def _profile(pages, sections) -> dict:
    first = "\n".join(text for _, text in pages[:2])
    head = first[:4000]

    profile: dict = {}

    for line in head.splitlines():
        line = line.strip()
        if "|" in line or re.search(r"\bpage\s*\d", line, re.IGNORECASE):
            continue
        if _ACT_TITLE.match(line):
            profile["detected_title"] = re.sub(r"\s+", " ", line)
            break

    act = _ACT_NUMBER.search(head)
    if act:
        profile["detected_act_number"] = f"Act No. {act.group('no')} of {act.group('year')}"

    lowered = head.casefold()
    if re.search(r"unofficial[^\n]{0,60}translation", lowered):
        profile["text_status"] = "unofficial_translation"
    elif "translation" in lowered:
        profile["text_status"] = "translation"
    else:
        profile["text_status"] = "unspecified"

    if "selected provisions" in lowered:
        profile["coverage"] = "selected_provisions"

    numbered = [s for s in sections if s.kind == "section"]
    amending = [s for s in numbered if s.provision_type == "amendment_instruction"]
    title = profile.get("detected_title", "")
    profile["document_role"] = (
        "amending_act"
        if re.search(r"\(?amendment\)?\s+(?:act|ordinance)", title, re.IGNORECASE)
        or (numbered and len(amending) * 2 >= len(numbered))
        else "principal_or_unspecified"
    )

    letters = [c for _, text in pages for c in text if c.isalpha()]
    bangla = sum(1 for c in letters if "ঀ" <= c <= "৿")
    if letters:
        share = bangla / len(letters)
        profile["language"] = "bn" if share > 0.6 else "mixed" if share > 0.05 else "en"

    profile["section_count"] = len(numbered)
    return profile


def _text_warnings(pages, unreadable, page_total) -> list[str]:
    warnings = []
    text = "\n".join(t for _, t in pages)

    if unreadable:
        warnings.append(
            f"{len(unreadable)} page(s) have no text layer and were not indexed "
            f"(pages {', '.join(map(str, unreadable[:20]))}). OCR is not available."
        )
    if page_total and len(unreadable) * 2 > page_total:
        warnings.append("Most pages have no usable text layer; the index is incomplete.")
    if "�" in text:
        warnings.append("Text contains replacement characters (U+FFFD): some characters were not decoded.")
    if re.search(r"[-]", text):
        warnings.append(
            "Text contains private-use characters (symbol-font bullets or a "
            "legacy non-Unicode font); affected characters may be wrong."
        )
    corrupted = sorted({
        page for page, t in pages
        if re.search(r"([ঀ-৿])\1{3,}", t)
    }, key=lambda p: (p is None, p))
    if corrupted:
        warnings.append(
            "Possible Bangla font-encoding corruption (repeated glyphs) on page(s): "
            + ", ".join(str(p) for p in corrupted)
        )
    return warnings


# ----------------------------------------
# FUNCTION 3: MAIN INGESTION FUNCTION
# ----------------------------------------

def ingest_legal_document(
    file_path: str | Path
) -> LegalIngestionResult:

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            "Legal document was not found."
        )

    if file_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            "Unsupported document format."
        )

    if file_path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError(
            "File is larger than 15 MB."
        )

    pages, unreadable_pages = extract_document_pages(file_path)

    total_characters = sum(len(text) for _, text in pages)

    if total_characters == 0:
        raise ValueError(
            "No readable text found. "
            "The document may require OCR."
        )

    page_total = len(pages) + len(unreadable_pages)
    warnings = _text_warnings(pages, unreadable_pages, page_total)

    cleaned, removed = _strip_page_furniture(pages)

    footnotes = {}
    body_pages = []
    for page_number, text in cleaned:
        body, notes = _split_footnotes(text) if page_number is not None else (text, [])
        if notes:
            footnotes[page_number] = notes
        body_pages.append((page_number, body))

    if not any(text.strip() for _, text in body_pages):
        raise ValueError(
            "No usable text found after removing page headers and footers. "
            "The document may require OCR."
        )

    sections, dropped = _split(body_pages, footnotes)

    if removed:
        warnings.append(f"Removed {removed} repeated page header/footer or page-number line(s).")
    if dropped:
        warnings.append(f"Excluded {dropped} table-of-contents entr{'y' if dropped == 1 else 'ies'}.")
    if footnotes:
        warnings.append(
            f"Separated {sum(map(len, footnotes.values()))} footnote(s) from statutory "
            "text; they are kept as section annotations."
        )
    if not any(s.kind == "section" for s in sections):
        warnings.append("No statutory section headings were recognised.")

    profile = _profile(pages, sections)
    if profile.get("coverage") == "selected_provisions":
        warnings.append("Document states it contains selected provisions only (incomplete Act).")
    if profile["text_status"] != "unspecified":
        status = profile["text_status"].replace("_", " ")
        article = "an" if status[0] in "aeiou" else "a"
        warnings.append(f"Document describes itself as {article} {status}.")

    return LegalIngestionResult(
        filename=file_path.name,
        total_characters=total_characters,
        sections=sections,
        unreadable_pages=unreadable_pages,
        warnings=warnings,
        document_profile=profile,
    )
