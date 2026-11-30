"""
Phase F2: deterministic, source-grounded clause segmentation.

Agent 1 extracts clauses with Qwen plus a simple numbered-heading rule
("1. Heading" followed by a body). Real agreements also use numbered
paragraphs that start with the provision itself ("1. That the Tenant
shall ..."), several numbered lists that each restart at 1, and
numbered lists that are NOT obligations (vehicle details, bank
details, witnesses). This module finds contractual provisions in the
document text without any model call and never invents text:

- every clause text is a slice of the source (whitespace normalised,
  invisible formatting characters removed);
- numbered lists of attributes, signature/witness blocks, tables and
  page markers are kept separately as document details;
- headings are used as titles; untitled provisions get a short
  descriptive label, with the exact text kept separately.

It is used by app.services.clause_recovery as a recovery layer after
Agent 1; Agent 1 itself is unchanged.
"""

import re
from dataclasses import dataclass, field


# Invisible formatting characters removed for detection and output
_INVISIBLE = dict.fromkeys(
    map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None
)
_ODD_SPACES = dict.fromkeys(
    map(ord, "\u00a0\u2007\u2009\u202f\u3000"), " "
)

# Top-level markers: "1.", "1)", "12 .", "Clause 3.", Bangla digits.
# "1.1" (nested) and "(a)" / "i." are sub-items, kept in the parent.
_TOP_MARKER = re.compile(
    r"^(?:(?:clause|section|article)\s+)?"
    r"(?P<num>\d{1,2}|[\u09e6-\u09ef]{1,2})\s*[.)](?![\d\u09e6-\u09ef])"
    r"[\s\u200b]*(?P<rest>.*)$",
    re.IGNORECASE,
)
_PAREN_MARKER = re.compile(r"^\((?P<num>\d{1,2})\)\s*(?P<rest>.*)$")
_MD_HEADING = re.compile(r"^#{1,6}\s+(?P<title>\S.*)$")

_PAGE_MARKER = re.compile(
    r"(?i)^(?:continued\b.*|page\s*[/:#.-]?\s*\d+(?:\s*(?:of|/)\s*\d+)?"
    r"|\d+\s*/\s*\d+|-\s*\d+\s*-|<<<page>>>)$"
)
_BLOCK_START = re.compile(
    r"(?i)^(?:in\s+witness|witness(?:es)?\b|signatures?\s*:|signed\b"
    r"|rent\s+chart|payment\s+chart|schedule\b|annex|appendix"
    r"|test\s+note\s*:|note\s*:|first\s+party\s*(?:\(|:)|second\s+party\s*(?:\(|:))"
)
_SIGNATURE_WORDS = re.compile(r"(?i)\b(witness|signature|signed|sign here)\b")
_TABLE_LABEL = re.compile(r"(?i)\b(chart|schedule|table|rates?)\b")
_AMOUNT = re.compile(r"(?i)\d[\d,]*(?:\.\d+)?\s*(?:bdt|tk|taka)|(?:bdt|tk)\s*\d")
_ATTRIBUTE = re.compile(r"^[^:]{1,40}\s:\s*\S|^[^:]{1,40}:\s+\S")
_OBLIGATION = re.compile(
    r"(?i)\b(shall|will|must|may|can(?:not)?|has to|have to|needs? to|"
    r"agrees?|is to|are to|responsible|liable|entitled|prohibited|"
    r"not allowed|pay(?:s|able)?|valid|terminat\w*|cancel\w*|renew\w*)\b"
)
_TERMINAL = re.compile(r"[.;:!?)\"\u201d']\s*$")

CONTINUATION_WINDOW = 16
MAX_HEADING_WORDS = 10
MAX_LABEL_WORDS = 10


@dataclass
class _Line:
    index: int
    text: str          # cleaned, stripped
    indent: int
    kind: str          # blank | page | marker | md | content
    num: int | None = None
    rest: str = ""


@dataclass
class SegmentedClause:
    title: str
    text: str                          # exact source text (normalised spaces)
    title_is_generated: bool
    number: int | None = None
    list_label: str | None = None
    page: int | None = None


@dataclass
class DetailBlock:
    kind: str     # preamble | attributes | table | signatures | page_marker | other
    label: str | None
    lines: list[str] = field(default_factory=list)
    page: int | None = None


@dataclass
class SegmentationResult:
    clauses: list[SegmentedClause] = field(default_factory=list)
    details: list[DetailBlock] = field(default_factory=list)
    contractual_lists: int = 0
    method: str = "none"               # numbered | headings | none


# ------------------------------------------
# Helpers
# ------------------------------------------

def clean_text(text: str) -> str:
    """Remove invisible formatting characters; unify odd spaces."""
    return text.translate(_INVISIBLE).translate(_ODD_SPACES).replace("\t", "    ")


def _normalise(text: str) -> str:
    return " ".join(text.split())


def _to_int(num: str) -> int:
    digits = "".join(
        str(ord(c) - 0x09E6) if "\u09e6" <= c <= "\u09ef" else c for c in num
    )
    return int(digits)


def _words(text: str) -> int:
    return len(text.split())


def _lines(text: str, paren_top: bool) -> list[_Line]:
    raw = clean_text(text).splitlines()
    counts: dict[str, int] = {}
    for line in raw:
        key = _normalise(line)
        if 8 <= len(key) <= 80:
            counts[key] = counts.get(key, 0) + 1

    result = []
    for index, line in enumerate(raw):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if not stripped:
            result.append(_Line(index, "", indent, "blank"))
            continue

        if _PAGE_MARKER.match(stripped):
            result.append(_Line(index, stripped, indent, "page"))
            continue

        marker = _TOP_MARKER.match(stripped) or (
            _PAREN_MARKER.match(stripped) if paren_top else None
        )
        if marker:
            result.append(_Line(index, stripped, indent, "marker",
                                _to_int(marker.group("num")),
                                marker.group("rest").strip()))
            continue

        heading = _MD_HEADING.match(stripped)
        if heading:
            result.append(_Line(index, stripped, indent, "md",
                                rest=heading.group("title").strip()))
            continue

        # Running header/footer repeated on several pages
        if counts.get(_normalise(stripped), 0) >= 2 and not _OBLIGATION.search(stripped):
            result.append(_Line(index, stripped, indent, "page"))
            continue

        result.append(_Line(index, stripped, indent, "content"))

    return result


def _is_label_line(line: _Line) -> bool:
    return (
        line.kind == "content"
        and _words(line.text) <= MAX_LABEL_WORDS
        and (line.text.endswith(":") or line.text.rstrip(" :").istitle()
             or line.text.isupper() or bool(_BLOCK_START.match(line.text)))
    )


# ------------------------------------------
# Numbered items
# ------------------------------------------

@dataclass
class _Item:
    num: int
    marker_line: _Line
    lines: list[_Line] = field(default_factory=list)   # content lines (incl. first)
    first_text: str = ""

    @property
    def text(self) -> str:
        parts = [self.first_text] + [l.text for l in self.lines]
        return _normalise(" ".join(p for p in parts if p))

    @property
    def line_indexes(self) -> list[int]:
        return [self.marker_line.index] + [l.index for l in self.lines]


def _collect_items(lines: list[_Line]) -> list[_Item]:
    items: list[_Item] = []
    position = 0

    while position < len(lines):
        line = lines[position]
        if line.kind != "marker":
            position += 1
            continue

        item = _Item(line.num, line, first_text=line.rest)
        base = line.indent
        layout = base >= 2
        continuation_indent = None
        position += 1

        # "1." alone on its line: text starts on the next content line
        if not item.first_text:
            look = position
            while look < len(lines) and lines[look].kind in ("blank", "page"):
                look += 1
            if look < len(lines) and lines[look].kind == "content" and not _BLOCK_START.match(lines[look].text):
                item.lines.append(lines[look])
                position = look + 1

        while position < len(lines):
            current = lines[position]

            if current.kind == "page":
                position += 1
                continue

            if current.kind in ("marker", "md"):
                break

            if current.kind == "blank":
                look = position
                while look < len(lines) and lines[look].kind in ("blank", "page"):
                    look += 1
                if look >= len(lines):
                    position = look
                    break
                following = lines[look]
                if not _continues(item, following, base, layout,
                                  continuation_indent, after_blank=True):
                    break
                position = look
                continue

            if not _continues(item, current, base, layout,
                              continuation_indent, after_blank=False):
                break

            if layout and continuation_indent is None and current.indent > base:
                continuation_indent = current.indent
            item.lines.append(current)
            position += 1

        items.append(item)

    return items


def _continues(item, line, base, layout, continuation_indent, after_blank) -> bool:
    if line.kind != "content" or _BLOCK_START.match(line.text):
        return False

    if layout:
        if not base < line.indent <= base + CONTINUATION_WINDOW:
            return False
        if continuation_indent is not None and abs(line.indent - continuation_indent) > 3:
            return False
        return True

    # Flat text (no indentation information)
    if after_blank:
        text_so_far = item.text
        return line.text[:1].islower() or (
            bool(text_so_far) and not _TERMINAL.search(text_so_far)
        )

    return not (line.text.endswith(":") and _words(line.text) <= MAX_LABEL_WORDS)


# ------------------------------------------
# Item and list classification
# ------------------------------------------

_SMALL_WORDS = {"a", "an", "and", "of", "the", "to", "for", "in", "on", "or",
                "with", "by", "at", "&"}


def _looks_like_heading(text: str) -> bool:
    """Short title-case / upper-case line without sentence punctuation."""
    if _words(text) > MAX_HEADING_WORDS or _TERMINAL.search(text.rstrip(":")):
        return False
    if text.lower().startswith("that "):
        return False
    words = [w for w in re.findall(r"[^\W\d_][\w'\-]*", text)
             if w.lower() not in _SMALL_WORDS]
    if not words:
        return False
    capitalised = sum(w[0].isupper() for w in words)
    return text.isupper() or capitalised / len(words) >= 0.6


def _item_kind(item: _Item) -> str:
    first = item.first_text
    full = item.text

    if not full or _words(full) <= 2 or re.fullmatch(r"[\d\s.,()\-]*", full):
        return "empty"

    if first and _ATTRIBUTE.match(first) and _words(full) <= 14:
        return "attribute"

    if first and item.lines and _looks_like_heading(first):
        return "heading"

    if _words(full) >= 5 and (full.lower().startswith("that ") or _OBLIGATION.search(full)):
        return "provision"

    return "other"


def _group_lists(items: list[_Item]) -> list[list[_Item]]:
    groups: list[list[_Item]] = []
    for item in items:
        if groups and item.num == groups[-1][-1].num + 1:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def _is_contractual(group: list[_Item]) -> bool:
    kinds = [_item_kind(i) for i in group]
    useful = sum(k in ("provision", "heading") for k in kinds)
    attributes = sum(k == "attribute" for k in kinds)
    return useful >= max(1, 0.6 * len(group)) and attributes < 0.4 * len(group)


def _list_label_line(lines: list[_Line], group: list[_Item]) -> _Line | None:
    """The short line introducing a list (e.g. "Conditions of rent:")."""
    start = group[0].marker_line.index
    for line in reversed(lines[:start]):
        if line.kind in ("blank", "page"):
            continue
        if line.kind == "content" and _words(line.text) <= MAX_LABEL_WORDS:
            return line
        return None
    return None


def _list_label(lines: list[_Line], group: list[_Item]) -> str | None:
    line = _list_label_line(lines, group)
    if line is None:
        return None
    return re.sub(r"\s*:\s*-?$", "", line.text).strip() or None


# ------------------------------------------
# Titles for untitled provisions
# ------------------------------------------

_TOPICS = [
    (r"read over|understood|have signed|acknowledg", "Signatures and acknowledgment"),
    (r"sub[\s\-\u2013\u2014]*let|sublet|assign", "Subletting restriction"),
    (r"bye[\s\-]*laws|rules and regulation|local authorit", "Compliance with local rules"),
    (r"advance", "Advance rent"),
    (r"\bdeposit", "Security deposit"),
    (r"dangerous|explosive|inflammable|hazardous", "Dangerous materials"),
    (r"driver", "Driver change notification"),
    (r"documents?\b.*(up to date|serviced)|servic\w* regularly", "Vehicle documents and maintenance"),
    (r"accident|damage", "Accident and damage responsibility"),
    (r"replacement|not available", "Replacement obligation"),
    (r"terminat|cancel", "Termination notice"),
    (r"valid (till|until|up to)|validity", "Agreement validity"),
    (r"period of|renew|extended", "Agreement period and renewal"),
    (r"will be used by|used (only )?for|purpose", "Designated usage"),
    (r"bank account|bank transfer", "Payment to bank account"),
    (r"monthly rent|rent of|rented amount|rent shall", "Monthly rent"),
    (r"electricity|water|gas|utilit", "Utility payments"),
    (r"addition|alteration", "Alterations"),
    (r"clean|hygien", "Cleanliness"),
    (r"minor repair", "Minor repairs"),
    (r"repair|maintenance", "Repairs and maintenance"),
    (r"notice", "Notice"),
]


def descriptive_label(text: str) -> str:
    """Short deterministic label for an untitled provision."""
    lowered = text.lower()
    for pattern, label in _TOPICS:
        if re.search(pattern, lowered):
            return label

    words = re.sub(r"^(?:(?:that|the)\s+)+", "", text, flags=re.IGNORECASE).split()
    snippet = " ".join(words[:6]).rstrip(".,;:")
    snippet = snippet[:1].upper() + snippet[1:]
    return snippet + ("..." if len(words) > 6 else "")


# ------------------------------------------
# Unnumbered headings (fallback)
# ------------------------------------------

def _heading_sections(lines: list[_Line]) -> list[tuple[str, list[_Line], _Line]]:
    sections = []
    current = None
    first_content_seen = False

    for line in lines:
        if line.kind in ("blank", "page"):
            continue
        is_heading = line.kind == "md" or (
            line.kind == "content" and first_content_seen
            and _words(line.text) <= 8 and not _TERMINAL.search(line.text.rstrip(":"))
            and (line.text.isupper() or line.text.endswith(":"))
            and not _BLOCK_START.match(line.text)
        )
        first_content_seen = True
        if is_heading:
            title = line.rest if line.kind == "md" else line.text.rstrip(" :")
            current = (title, [], line)
            sections.append(current)
        elif current is not None and line.kind == "content":
            if _BLOCK_START.match(line.text):
                current = None
                continue
            current[1].append(line)

    return [
        s for s in sections
        if s[1] and _OBLIGATION.search(" ".join(l.text for l in s[1]))
    ]


# ------------------------------------------
# Pages
# ------------------------------------------

def _page_of(text: str, pages: list[str] | None) -> int | None:
    if not pages or not text:
        return None
    probe = _normalise(clean_text(text))[:60]
    for number, page in enumerate(pages, start=1):
        if probe and probe in _normalise(clean_text(page)):
            return number
    return None


# ------------------------------------------
# Main entry point
# ------------------------------------------

def segment_agreement(text: str, pages: list[str] | None = None) -> SegmentationResult:
    """
    Split agreement text into contractual clauses and other document
    details. Deterministic; never adds words that are not in `text`.
    """
    plain_markers = any(
        _TOP_MARKER.match(l.strip()) for l in clean_text(text).splitlines()
    )
    lines = _lines(text, paren_top=not plain_markers)
    items = _collect_items(lines)
    groups = _group_lists(items)
    contractual = [g for g in groups if _is_contractual(g)]

    result = SegmentationResult(contractual_lists=len(contractual))
    used: set[int] = set()

    if contractual:
        result.method = "numbered"
        multi = len(contractual) > 1
        for group in contractual:
            label = _list_label(lines, group)
            label_line = _list_label_line(lines, group)
            if label_line is not None:
                used.add(label_line.index)     # heading of the clause list
            seen_texts = set()
            for item in group:
                kind = _item_kind(item)
                if kind == "empty":
                    continue
                if kind == "heading":
                    title = item.first_text.rstrip(" :")
                    body = _normalise(" ".join(l.text for l in item.lines))
                    generated = False
                else:
                    body = item.text
                    title = descriptive_label(body)
                    generated = True
                if not body or body.casefold() in seen_texts:
                    continue
                seen_texts.add(body.casefold())
                if multi and label:
                    title = f"{label} {item.num}: {title}"
                result.clauses.append(SegmentedClause(
                    title=title, text=body, title_is_generated=generated,
                    number=item.num, list_label=label,
                    page=_page_of(body, pages),
                ))
                used.update(item.line_indexes)
    else:
        sections = _heading_sections(lines)
        if len(sections) >= 2:
            result.method = "headings"
            for title, body_lines, heading_line in sections:
                body = _normalise(" ".join(l.text for l in body_lines))
                result.clauses.append(SegmentedClause(
                    title=title, text=body, title_is_generated=False,
                    page=_page_of(body, pages),
                ))
                used.add(heading_line.index)
                used.update(l.index for l in body_lines)

    result.details = _details(lines, groups, contractual, used, pages)
    return result


def _details(lines, groups, contractual, used, pages) -> list[DetailBlock]:
    """Everything that is not a clause, grouped and labelled."""
    blocks: list[DetailBlock] = []
    list_of_line: dict[int, int] = {}
    for number, group in enumerate(groups):
        if group in contractual:
            continue
        for item in group:
            for index in item.line_indexes:
                list_of_line[index] = number

    first_clause_line = min(used) if used else None
    current: DetailBlock | None = None
    current_list = None
    mode = None   # signatures / table once started

    def start(kind, label=None):
        nonlocal current
        current = DetailBlock(kind=kind, label=label)
        blocks.append(current)

    for line in lines:
        if line.kind == "blank" or line.index in used:
            if line.index in used:
                current, current_list = None, None
            continue

        text = line.text

        if line.kind == "page":
            blocks.append(DetailBlock(kind="page_marker", label=None, lines=[text]))
            current, current_list = None, None
            continue

        if line.index in list_of_line:
            number = list_of_line[line.index]
            if number != current_list:
                group = groups[number]
                kinds = [_item_kind(i) for i in group]
                label = _list_label(lines, group)
                if mode == "signatures" or _SIGNATURE_WORDS.search(label or ""):
                    kind = "signatures"
                elif kinds.count("attribute") >= len(kinds) / 2:
                    kind = "attributes"
                else:
                    kind = "other"
                label_line = _list_label_line(lines, group)
                if (
                    label_line is not None and current is not None
                    and current.lines and current.lines[-1] == label_line.text
                ):
                    current.lines.pop()        # label belongs to the list
                    if not current.lines:
                        blocks.remove(current)
                start(kind, label)
                current_list = number
            current.lines.append(text)
            continue

        current_list = None
        if _SIGNATURE_WORDS.search(text) and _BLOCK_START.match(text):
            mode = "signatures"
        elif _TABLE_LABEL.search(text) and _words(text) <= 4 and mode != "signatures":
            mode = "table"
            start("table", text)
            current.lines.append(text)
            continue

        if mode == "signatures":
            kind = "signatures"
        elif mode == "table":
            kind = "table"                    # every row until the signatures
        elif first_clause_line is None or line.index < first_clause_line:
            kind = "preamble"
        else:
            kind = "other"

        if current is None or current.kind != kind:
            start(kind, None)
        current.lines.append(text)

    page_lines = [
        {_normalise(l) for l in clean_text(p).splitlines()} for p in (pages or [])
    ]
    for block in blocks:
        block.lines = [_normalise(l) for l in block.lines]
        first = block.lines[0] if block.lines else ""
        block.page = next(
            (n for n, found in enumerate(page_lines, start=1) if first in found),
            None,
        )
    return [b for b in blocks if b.lines]
