"""
Phase 2R: automatic clause-based legal evidence retrieval.

Deterministic and lightweight: no LLM calls, no new dependencies.
Reads the existing Legal Knowledge Base through LegalRepository
(read-only) and ranks indexed sections for each Agent 1 clause.

Results are keyword-relevance SEARCH RESULTS, never legal
conclusions. Callable on its own (e.g. by a future Agent 2):

    report = retrieve_clause_evidence(intake_result, agreement_text)

Source selection mirrors app.services.law_search exactly:
  verified mode -> real (non-demo) sources with lawyer_verified status
  demo mode     -> demo sources only
There is never a fallback from verified to demo.
"""

import logging
import math
import os
import re
from collections import Counter
from collections.abc import Mapping

from app.schemas.evidence import (
    ClauseEvidence,
    EvidenceItem,
    EvidenceReport,
    RetrievalMode,
)
from app.schemas.intake import IntakeResult
from app.services.legal_repository import LegalRepository


logger = logging.getLogger(__name__)

# Tor Lawyer targets Bangladesh
DEFAULT_JURISDICTION = "BD"

DEFAULT_PER_CLAUSE_LIMIT = 3

MAX_EXCERPT_CHARS = 450

# Relevance thresholds (BM25 units), tuned conservatively so weak,
# single-common-word overlaps are not shown as evidence
MIN_SCORE = 2.0
MIN_RELATIVE_SCORE = 0.5
MIN_DISTINCT_TERMS = 2
# At least one matched term must be distinctive: present in at most
# this share of indexed sections (so "landlord"/"tenant" alone, found
# almost everywhere, never counts as evidence)
MAX_DISTINCTIVE_SHARE = 0.5

# BM25 parameters
K1 = 1.2
B = 0.75

# Query term weights
TITLE_WEIGHT = 2.0
CONTENT_WEIGHT = 1.0
EXPANSION_WEIGHT = 0.8

# Phase 2R.1 focus factor: a section whose provisions mention the
# clause's title terms TOGETHER (in one subsection, or in its heading)
# is more directly relevant than one where they are scattered or
# absent. score *= FOCUS_FLOOR + (1 - FOCUS_FLOOR) * coverage
FOCUS_FLOOR = 0.4

# Same heading rule and footer rule as Agent 1's numbered-clause
# extraction (app.agents.intake); duplicated so Agent 1 is untouched
_CLAUSE_HEADING = re.compile(
    r"(?m)^[ \t]*(\d{1,2})\.[ \t]+([^\r\n]{3,100})[ \t]*\r?$"
)
_TEST_FOOTER = re.compile(r"(?im)^\s*TEST NOTE:")

# F2.1: non-substantive legal-source text. Text before a source's
# first heading ("Document introduction": title page, source ID,
# disclaimers) is not a provision, and page headers / footers /
# disclaimer lines inside a section are not part of the provision.
NON_PROVISION_HEADINGS = frozenset({"document introduction"})
_PAGE_MARKER = re.compile(
    r"^(page\s*\d+(\s*(of|/)\s*\d+)?|.{0,60}\|\s*page\s*\d+|"
    r"\d+\s*/\s*\d+|-\s*\d+\s*-)$",
    re.IGNORECASE,
)
_DISCLAIMER_LINE = re.compile(
    r"\bnot legal advice\b|\bfictional demo\b|\bsimulation only\b",
    re.IGNORECASE,
)
BOILERPLATE_MAX_WORDS = 12

# F2.1: words the clause expressly excludes ("rent ... excluding
# electricity and water charge") say what the clause is NOT about,
# so they are not used as search terms for it
_EXCLUDED_PHRASE = re.compile(
    r"\b(excluding|except(\s+for)?|exclusive\s+of|other\s+than|"
    r"not\s+including|apart\s+from)\b[^.;:\n]*",
    re.IGNORECASE,
)

# F2.1: a section that is clearly another clause's best match is not
# repeated as a weaker, secondary result for this clause (a clause's
# own best match is always kept)
OWNED_BY_OTHER_RATIO = 1.5

_TOKEN = re.compile(r"[\wঀ-৿]+")
_SUBSECTION = re.compile(r"(?m)^[ \t]*\(\d{1,2}\)")
_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")

_STOPWORDS = frozenset("""
a about above after again against all also an and any are as at be
because been before being below between both but by can could did do
does doing down during each either else every few for from further had
has have having he her here hereby herein hereof hereto hereunder him
his how i if in into is it its itself just may me might more most must
my no nor not of off on once only or other our out over own per same
shall she should so some such than that the their them then there
these they this those through to too under until up upon very was we
were what when where which while who whom why will with within without
would you your agreement agreements clause clauses section sections
said such also etc made make makes whereas
""".split())

# Domain terminology, triggered by words in the clause TITLE only,
# so a word like "rent" in every clause body does not pull every
# clause towards the same section.
_TERMINOLOGY = {
    "deposit": ["security", "deposit", "refund", "return", "deduction"],
    # F2.1: no "advance" entry. "Advance" alone means neither a
    # security deposit nor rent: an advance adjusted against rent is
    # prepaid rent, a refundable one is a deposit. The clause's own
    # words decide (previously "advance" -> security, deposit).
    "party": ["parties", "identify", "names"],
    "termination": ["termination", "notice", "vacate", "eviction"],
    "premises": ["premises", "property", "address"],
    "vacate": ["vacate", "handover", "keys", "termination"],
    "rent": ["rent", "payment", "due", "receipt"],
    "payment": ["payment", "due", "receipt", "late", "fee"],
    "increase": ["increase", "notice", "percent"],
    "escalation": ["increase", "notice", "percent"],
    "utility": ["utilities", "electricity", "water", "gas", "charges", "bill"],
    "electricity": ["utilities", "electricity", "charges", "bill"],
    "repair": ["repairs", "maintenance", "habitability", "damage", "defects"],
    "maintenance": ["repairs", "maintenance", "habitability", "damage"],
    "damage": ["damage", "repairs", "wear", "tear"],
    "entry": ["entry", "entering", "inspection", "notice", "privacy"],
    "inspection": ["entry", "inspection", "notice", "privacy"],
    "access": ["entry", "access", "notice", "privacy"],
    "privacy": ["entry", "privacy", "notice"],
    "notice": ["notice", "written", "termination"],
    "eviction": ["eviction", "termination", "notice", "lockout"],
    "term": ["term", "period", "renewal", "start"],
    "duration": ["term", "period", "renewal"],
    "renewal": ["renewal", "term", "handover"],
    "dispute": ["dispute", "mediation", "evidence"],
    "arbitration": ["dispute", "arbitration", "mediation"],
    "property": ["premises", "property", "address"],
    "sublet": ["sublet", "assignment"],
    "late": ["late", "fee", "due"],
    "penalty": ["late", "fee", "penalty"],
    "salary": ["salary", "wage", "payment"],
    "wage": ["wage", "salary", "payment"],
    "leave": ["leave", "holiday", "absence"],
    "hour": ["hours", "working", "overtime"],
    "probation": ["probation", "period"],
    "confidential": ["confidentiality", "information"],
    "fee": ["fee", "payment", "invoice"],
}

# F2.1: all 64 districts of Bangladesh (English spellings, with common
# alternatives). Before F2.1 only 15 places were listed, so an
# agreement naming e.g. Noakhali was reported as naming no place.
_BD_DISTRICTS = (
    "bagerhat", "bandarban", "barguna", "barishal", "barisal", "bhola",
    "bogura", "bogra", "brahmanbaria", "chandpur", "chapai nawabganj",
    "chapainawabganj", "chattogram", "chatogram", "chittagong",
    "chuadanga", "cox's bazar", "cox’s bazar", "coxs bazar",
    "cumilla", "comilla", "dhaka", "dinajpur", "faridpur", "feni",
    "gaibandha", "gazipur", "gopalganj", "habiganj", "hobiganj",
    "jamalpur", "jashore", "jessore", "jhalokathi", "jhalokati",
    "jhalakathi", "jhenaidah", "joypurhat", "jaipurhat", "khagrachhari",
    "khagrachari", "khulna", "kishoreganj", "kishorganj", "kurigram",
    "kushtia", "lakshmipur", "laxmipur", "lalmonirhat", "madaripur",
    "magura", "manikganj", "meherpur", "moulvibazar", "maulvibazar",
    "munshiganj", "mymensingh", "naogaon", "narail", "narayanganj",
    "narsingdi", "netrokona", "netrakona", "nilphamari", "noakhali",
    "pabna", "panchagarh", "patuakhali", "pirojpur", "rajbari",
    "rajshahi", "rangamati", "rangpur", "satkhira", "shariatpur",
    "sherpur", "sirajganj", "sunamganj", "sylhet", "tangail",
    "thakurgaon",
)

_JURISDICTION_PATTERNS = {
    "BD": [
        r"\bbangladesh\b", "বাংলাদেশ", "ঢাকা", "নোয়াখালী",
        "চট্টগ্রাম", "খুলনা", "রাজশাহী", "সিলেট", "বরিশাল", "রংপুর",
        "ময়মনসিংহ",
        *(r"\b" + r"\s+".join(map(re.escape, name.split())) + r"\b"
          for name in _BD_DISTRICTS),
    ],
    "IN": [r"\bindia\b", r"\bkolkata\b", r"\bmumbai\b", r"\bdelhi\b"],
    "GB": [r"\bunited kingdom\b", r"\bengland\b", r"\blondon\b"],
    "US": [r"\bunited states\b", r"\bu\.s\.a\b", r"\bnew york\b"],
}


# ------------------------------------------
# Text helpers
# ------------------------------------------

def _stem(token: str) -> str:
    """
    Tiny deterministic English stemmer so that e.g. increase /
    increases / increased, notice / notices and terminate /
    termination share a stem. Other scripts are matched exactly.
    """
    if not token.isascii():
        return token

    for suffix in ("ations", "ation", "ions", "ion",
                   "ating", "ated", "ates", "ate",
                   "ments", "ment", "ings", "ing", "ies", "ied", "ed", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "s" and token.endswith(("ss", "us", "is")):
                break
            token = token[: -len(suffix)]
            if suffix in ("ies", "ied"):
                token += "y"
            break

    if token.endswith("e") and len(token) >= 5:
        token = token[:-1]

    return token


def _terms(text: str) -> list[str]:
    """Lower-cased, stemmed, stop-word-free terms (numbers dropped)."""
    result = []
    for raw in _TOKEN.findall(text.casefold()):
        if raw.isdigit() or raw.replace("_", "").isdigit():
            continue
        if any("০" <= c <= "৯" for c in raw) and not any(
            "অ" <= c <= "হ" for c in raw
        ):
            continue  # Bangla numerals
        if len(raw) < 2 or raw in _STOPWORDS:
            continue
        result.append(_stem(raw))
    return result


def _normalise_space(text: str) -> str:
    return " ".join(text.split())


def _unique(items):
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# Terminology keys stemmed with the same rules as the text
_TERMINOLOGY_STEMS: dict[str, list[str]] = {}
for _key, _words in _TERMINOLOGY.items():
    _TERMINOLOGY_STEMS.setdefault(_stem(_key), []).extend(_words)


# ------------------------------------------
# Full clause text
# ------------------------------------------

def _numbered_segments(agreement_text: str) -> list[tuple[str, str]]:
    """(title, full body) for each numbered clause, untruncated."""
    matches = list(_CLAUSE_HEADING.finditer(agreement_text))
    segments = []

    for index, match in enumerate(matches):
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches) else len(agreement_text)
        )
        body = agreement_text[match.end():end]
        body = _TEST_FOOTER.split(body, maxsplit=1)[0]
        segments.append((match.group(2).strip(), _normalise_space(body)))

    return segments


def _full_clause_texts(intake: IntakeResult, agreement_text: str):
    """
    Agent 1 shortens long numbered clauses for display. Recover the
    full text from the original agreement when the clause can be
    matched unambiguously (same title, Agent 1 text is a prefix).
    """
    segments = _numbered_segments(agreement_text)
    used: set[int] = set()
    result = []

    for clause in intake.clauses:
        quote = _normalise_space(clause.exact_text)
        found = None

        for index, (title, body) in enumerate(segments):
            if index in used:
                continue
            if title == clause.title.strip() and quote and body.startswith(quote):
                found = index
                break

        if found is not None:
            used.add(found)
            result.append((segments[found][1], "agreement_text"))
        else:
            result.append((quote, "agent1_clause"))

    return result


# ------------------------------------------
# Jurisdiction
# ------------------------------------------

def detect_agreement_jurisdiction(agreement_text: str) -> tuple[str | None, str]:
    """
    Jurisdiction named explicitly in the agreement text, or None.
    Never inferred from the agreement type. Currency alone is not
    treated as conclusive.
    """
    lowered = agreement_text.casefold()
    found = {}

    for code, patterns in _JURISDICTION_PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, lowered)
            if match:
                found.setdefault(code, match.group(0))

    if len(found) == 1:
        code, word = next(iter(found.items()))
        return code, f"agreement text names '{word}'"

    if len(found) > 1:
        names = ", ".join(sorted(found))
        return None, f"agreement mentions several jurisdictions ({names})"

    if re.search(r"\btaka\b|\bbdt\b|৳|টাকা", lowered):
        return None, (
            "no place named; taka currency mentioned "
            "(not conclusive on its own)"
        )

    return None, "agreement does not name a jurisdiction"


# ------------------------------------------
# Source selection (mirrors law_search.search_legal_sections)
# ------------------------------------------

def _mode_allows(document, mode: RetrievalMode) -> bool:
    if mode == "demo":
        return document.is_demo
    return (
        not document.is_demo
        and document.verification_status == "lawyer_verified"
    )


def _source_label(document, jurisdiction_confirmed: bool) -> str:
    if document.is_demo:
        label = "DEMO SOURCE - fictional test material, not law"
    elif document.verification_status == "lawyer_verified":
        label = "Lawyer-verified source"
    else:
        label = "UNVERIFIED source - pending legal review"

    if not jurisdiction_confirmed:
        label += "; agreement jurisdiction unconfirmed"

    return label


# ------------------------------------------
# Excerpts
# ------------------------------------------

def _norm_line(line: str) -> str:
    return _normalise_space(line).casefold()


def _document_boilerplate(sections) -> frozenset[str]:
    """Short lines repeated in two or more sections of one source
    (running page headers / footers)."""
    seen = Counter()
    for section in sections:
        seen.update({
            _norm_line(line) for line in section["content"].splitlines()
            if line.strip()
            and len(line.split()) <= BOILERPLATE_MAX_WORDS
        })
    return frozenset(line for line, n in seen.items() if n >= 2)


def _is_boilerplate(line: str, repeated: frozenset[str] = frozenset()) -> bool:
    text = _normalise_space(line)
    if not text or len(text.split()) > BOILERPLATE_MAX_WORDS:
        return False
    return (
        text.casefold() in repeated
        or bool(_PAGE_MARKER.match(text))
        or bool(_DISCLAIMER_LINE.search(text))
    )


def _boilerplate_spans(content: str, repeated=frozenset()) -> list[tuple[int, int]]:
    spans, position = [], 0
    for line in content.splitlines(keepends=True):
        if _is_boilerplate(line, repeated):
            spans.append((position, position + len(line)))
        position += len(line)
    return spans


def _substantive_text(content: str, repeated=frozenset()) -> str:
    return "".join(
        line for line in content.splitlines(keepends=True)
        if not _is_boilerplate(line, repeated)
    )


def _units(content: str, skip=()) -> list[tuple[int, int]]:
    """Subsections '(1) ...' if present, otherwise sentences, with
    the `skip` spans (boilerplate lines) cut out."""
    starts = [m.start() for m in _SUBSECTION.finditer(content)]

    if len(starts) < 2:
        starts = [0] + [m.end() for m in _SENTENCE_END.finditer(content)]

    if not starts or starts[0] != 0:
        starts = [0] + starts

    starts = sorted(set(starts))
    ends = starts[1:] + [len(content)]
    units = []
    for start, end in zip(starts, ends):
        pieces = [(start, end)]
        for cut_start, cut_end in skip:
            next_pieces = []
            for s, e in pieces:
                if cut_end <= s or cut_start >= e:
                    next_pieces.append((s, e))
                    continue
                if s < cut_start:
                    next_pieces.append((s, cut_start))
                if cut_end < e:
                    next_pieces.append((cut_end, e))
            pieces = next_pieces
        units.extend(p for p in pieces if content[p[0]:p[1]].strip())
    return units


def _excerpt(content: str, weights: dict[str, float], skip=()) -> str:

    if not skip and len(content.strip()) <= MAX_EXCERPT_CHARS:
        return content.strip()

    units = _units(content, skip)
    if not units:
        return ""

    def unit_score(span):
        terms = set(_terms(content[span[0]:span[1]]))
        return sum(weights.get(t, 0.0) for t in terms)

    scores = [unit_score(u) for u in units]
    best = max(range(len(units)), key=lambda i: (scores[i], -i))
    start, end = units[best]

    # Grow with neighbouring units that also match, within the limit
    left, right = best - 1, best + 1
    while True:
        grown = False
        for neighbour in (right, left):
            if 0 <= neighbour < len(units) and scores[neighbour] > 0:
                gap = (
                    content[end:units[neighbour][0]] if neighbour == right
                    else content[units[neighbour][1]:start]
                )
                if gap.strip():
                    continue   # never bridge over a skipped line
                s = min(start, units[neighbour][0])
                e = max(end, units[neighbour][1])
                if len(content[s:e].strip()) <= MAX_EXCERPT_CHARS:
                    start, end = s, e
                    if neighbour == right:
                        right += 1
                    else:
                        left -= 1
                    grown = True
        if not grown:
            break

    excerpt = content[start:end].strip()

    if len(excerpt) > MAX_EXCERPT_CHARS:
        # Very long single unit: cut at a word boundary (still a substring)
        cut = excerpt[:MAX_EXCERPT_CHARS]
        excerpt = cut.rsplit(" ", 1)[0] if " " in cut else cut

    return excerpt


# ------------------------------------------
# Queries
# ------------------------------------------

def _build_queries(title: str, text: str):
    title_terms = _unique(_terms(title))
    content_terms = _unique(_terms(_EXCLUDED_PHRASE.sub(" ", text)))

    expansions = []
    for term in title_terms:
        for key, words in _TERMINOLOGY_STEMS.items():
            # Short keys must match exactly ("term" must not match
            # "termin" from "termination")
            if term == key or (len(key) >= 5 and term.startswith(key)):
                expansions.extend(words)
    expansion_terms = _unique(
        t for t in _terms(" ".join(expansions)) if t not in title_terms
    )

    weights: dict[str, float] = {}
    for term in expansion_terms:
        weights[term] = max(weights.get(term, 0), EXPANSION_WEIGHT)
    for term in content_terms:
        weights[term] = max(weights.get(term, 0), CONTENT_WEIGHT)
    for term in title_terms:
        weights[term] = max(weights.get(term, 0), TITLE_WEIGHT)

    queries = [title.strip()]
    if content_terms:
        queries.append(" ".join(content_terms[:40]))
    if expansion_terms:
        queries.append(" ".join(expansion_terms))

    # Title words and their terminology: what the clause is about
    focus = set(title_terms) | set(expansion_terms)

    return [q for q in queries if q], weights, focus


# ------------------------------------------
# Main entry point
# ------------------------------------------

def get_repository() -> LegalRepository:
    return LegalRepository()


def retrieval_mode_from_env(
    environ: Mapping[str, str] | None = None
) -> RetrievalMode:
    """TOR_LAW_EVIDENCE_MODE: 'verified' (default) or 'demo'."""
    env = os.environ if environ is None else environ
    value = (env.get("TOR_LAW_EVIDENCE_MODE") or "verified").strip().lower()

    if value not in ("verified", "demo"):
        logger.warning(
            "Invalid TOR_LAW_EVIDENCE_MODE; using verified sources only."
        )
        return "verified"

    return value  # type: ignore[return-value]


def retrieve_clause_evidence(
    intake: IntakeResult,
    agreement_text: str,
    *,
    mode: RetrievalMode = "verified",
    jurisdiction: str | None = None,
    per_clause_limit: int = DEFAULT_PER_CLAUSE_LIMIT,
    repository: LegalRepository | None = None,
) -> EvidenceReport:
    """
    Retrieve up to `per_clause_limit` relevant indexed legal sections
    for every Agent 1 clause. Read-only; never modifies `intake`.

    `jurisdiction`: pass a code (e.g. "BD") only when it is known
    from a trusted source; otherwise it is taken from the agreement
    text when stated explicitly, else marked unconfirmed.
    """
    if mode not in ("verified", "demo"):
        raise ValueError("mode must be 'verified' or 'demo'.")
    if per_clause_limit < 1:
        raise ValueError("per_clause_limit must be at least 1.")

    repo = repository or get_repository()

    # 1. Jurisdiction
    if jurisdiction:
        searched = jurisdiction.strip().upper()
        status, basis = "established", "provided by caller"
    else:
        detected, basis = detect_agreement_jurisdiction(agreement_text)
        if detected:
            searched, status = detected, "established"
        else:
            searched, status = DEFAULT_JURISDICTION, "unconfirmed"
            basis += (
                f"; searched {DEFAULT_JURISDICTION} sources (platform "
                "target) without asserting they apply"
            )
    confirmed = status == "established"

    # 2. Eligible sources (same rules as law_search)
    matching = [
        doc for doc in repo.list_documents()
        if doc.jurisdiction == searched
        and doc.agreement_type == intake.agreement_type
    ]
    eligible = [doc for doc in matching if _mode_allows(doc, mode)]
    excluded_by_mode = len(matching) - len(eligible)

    # 3. Corpus of indexed sections
    corpus = []  # (document, section_index, section, term Counter)
    for doc in sorted(eligible, key=lambda d: d.document_id):
        data = repo.get_document(doc.document_id)
        repeated = _document_boilerplate(data["sections"])
        for index, section in enumerate(data["sections"]):
            if _norm_line(section["heading"]) in NON_PROVISION_HEADINGS:
                continue
            skip = tuple(_boilerplate_spans(section["content"], repeated))
            substantive = _substantive_text(section["content"], repeated)
            if not _terms(substantive):
                continue
            heading_terms = _terms(section["heading"])
            # Heading words count double: they describe the section
            counts = Counter(_terms(substantive) + heading_terms * 2)
            corpus.append((doc, index, section, counts, skip))

    total = len(corpus)
    avg_len = (
        sum(sum(entry[3].values()) for entry in corpus) / total if total else 0
    )
    doc_freq = Counter()
    for entry in corpus:
        doc_freq.update(entry[3].keys())

    def bm25(weights, counts):
        length = sum(counts.values()) or 1
        score, matched = 0.0, []
        for term, weight in weights.items():
            tf = counts.get(term, 0)
            if not tf:
                continue
            df = doc_freq[term]
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            score += weight * idf * (tf * (K1 + 1)) / (
                tf + K1 * (1 - B + B * length / (avg_len or 1))
            )
            matched.append(term)
        return score, matched

    def idf(term):
        df = doc_freq[term]
        return math.log(1 + (total - df + 0.5) / (df + 0.5))

    def focus_factor(section, matched, weights, focus, skip=()):
        """
        Share of the matched title-derived weight found together in
        the best single subsection (heading terms count for every
        subsection). 1.0 = all together; 0 = only body words matched.
        """
        wanted = {t: weights[t] * idf(t) for t in matched if t in focus}
        total_weight = sum(wanted.values())

        if total_weight <= 0:
            return FOCUS_FLOOR

        heading_terms = set(_terms(section["heading"]))
        content = section["content"]
        best = 0.0

        for start, end in _units(content, skip) or [(0, len(content))]:
            present = set(_terms(content[start:end])) | heading_terms
            best = max(best, sum(v for t, v in wanted.items() if t in present))

        return FOCUS_FLOOR + (1 - FOCUS_FLOOR) * (best / total_weight)

    def score_sections(weights, focus):
        scored = []
        for doc, index, section, counts, skip in corpus:
            score, matched = bm25(weights, counts)
            if score > 0:
                score *= focus_factor(section, matched, weights, focus, skip)
                scored.append((score, matched, doc, index, section, skip))
        scored.sort(key=lambda r: (-r[0], r[2].document_id, r[3]))
        return scored

    # 4. Per clause
    clause_results = []
    full_texts = _full_clause_texts(intake, agreement_text)

    # Each clause's best-matching section (for OWNED_BY_OTHER_RATIO)
    ranked: dict[int, tuple] = {}
    primary: dict[tuple, tuple[int, float]] = {}
    for number, (clause, (full_text, _source)) in enumerate(
        zip(intake.clauses, full_texts), start=1
    ):
        if not corpus or not _terms(clause.title + " " + full_text):
            continue
        queries, weights, focus = _build_queries(clause.title, full_text)
        scored = score_sections(weights, focus)
        ranked[number] = (queries, weights, focus, scored)
        if scored and scored[0][0] >= MIN_SCORE:
            key = (scored[0][2].document_id, scored[0][3])
            if key not in primary or scored[0][0] > primary[key][1]:
                primary[key] = (number, scored[0][0])

    for number, (clause, (full_text, text_source)) in enumerate(
        zip(intake.clauses, full_texts), start=1
    ):
        base = dict(
            clause_id=f"clause-{number}",
            clause_title=clause.title,
            clause_exact_text=full_text,
            clause_text_source=text_source,
        )

        if not _terms(clause.title + " " + full_text):
            clause_results.append(ClauseEvidence(
                **base, retrieval_status="skipped_empty_clause",
                note="Clause has no searchable words.",
            ))
            continue

        if number in ranked:
            queries, weights, focus, scored = ranked[number]
        else:
            queries, weights, focus = _build_queries(clause.title, full_text)
            scored = []

        if not corpus:
            clause_results.append(ClauseEvidence(
                **base, search_queries=queries,
                retrieval_status="no_eligible_sources",
                note=_no_sources_note(mode, searched, intake.agreement_type,
                                      excluded_by_mode),
            ))
            continue

        top = scored[0][0] if scored else 0.0

        items: list[EvidenceItem] = []
        seen_text: set[str] = set()

        for score, matched, doc, index, section, skip in scored:
            if len(items) >= per_clause_limit:
                break
            if score < MIN_SCORE or score < MIN_RELATIVE_SCORE * top:
                break  # sorted: everything after is weaker
            if len(matched) < MIN_DISTINCT_TERMS:
                continue
            owner = primary.get((doc.document_id, index))
            if (
                items and owner and owner[0] != number
                and owner[1] >= OWNED_BY_OTHER_RATIO * score
            ):
                continue
            # Terminology expansions can boost, but never be the only
            # link: at least one word must come from the clause itself
            if not any(weights[t] >= CONTENT_WEIGHT for t in matched):
                continue
            if total >= 4 and not any(
                doc_freq[t] <= MAX_DISTINCTIVE_SHARE * total for t in matched
            ):
                continue

            # Duplicate passages (e.g. same text uploaded twice)
            fingerprint = _normalise_space(section["content"]).casefold()
            if fingerprint in seen_text:
                continue
            seen_text.add(fingerprint)

            content = section["content"]
            excerpt = _excerpt(content, weights, skip)

            if not excerpt or excerpt not in content:  # invariant; never show altered text
                logger.error("Excerpt was not a substring; skipped.")
                continue

            # Defence in depth: mode separation re-checked per item
            if not _mode_allows(doc, mode):
                continue

            items.append(EvidenceItem(
                source_document_id=doc.document_id,
                source_title=doc.title,
                version=doc.version,
                section_id=f"{doc.document_id}:v{doc.version}:s{index}",
                section_index=index,
                section_heading=section["heading"],
                excerpt=excerpt,
                excerpt_is_full_section=excerpt == content.strip(),
                page_start=section.get("page_start"),
                page_end=section.get("page_end"),
                relevance_score=round(score, 2),
                matched_terms=sorted(matched),
                jurisdiction=doc.jurisdiction,
                verification_status=doc.verification_status,
                is_demo=doc.is_demo,
                source_label=_source_label(doc, confirmed),
            ))

        clause_results.append(ClauseEvidence(
            **base,
            search_queries=queries,
            retrieved_evidence=items,
            retrieval_status=(
                "evidence_found" if items else "no_relevant_evidence"
            ),
            note=None if items else (
                "No indexed section was relevant enough to show."
            ),
        ))

    return EvidenceReport(
        mode=mode,
        agreement_type=intake.agreement_type,
        jurisdiction=searched,
        jurisdiction_status=status,
        jurisdiction_basis=basis,
        eligible_source_count=len(eligible),
        excluded_by_mode_count=excluded_by_mode,
        clauses=clause_results,
    )


def _no_sources_note(mode, jurisdiction, agreement_type, excluded_by_mode):

    if agreement_type == "unknown":
        return "Agreement type is unknown, so no legal sources were searched."

    if mode == "verified":
        note = (
            f"No lawyer-verified {jurisdiction} sources exist yet for "
            f"'{agreement_type}' agreements."
        )
        if excluded_by_mode:
            note += (
                f" {excluded_by_mode} demo/unverified source(s) exist but "
                "are not used in verified mode."
            )
        return note

    return (
        f"No demo {jurisdiction} sources exist for "
        f"'{agreement_type}' agreements."
    )


def retrieve_clause_evidence_safely(
    intake: IntakeResult,
    agreement_text: str,
    **kwargs,
) -> EvidenceReport | None:
    """
    For the web flow: never raises. On failure returns a report with
    `error` set (no clauses), so Agent 1 results are still shown.
    """
    try:
        return retrieve_clause_evidence(intake, agreement_text, **kwargs)
    except Exception as error:
        # Type only: messages may quote agreement text
        logger.error("Legal evidence retrieval failed (%s)", type(error).__name__)
        return EvidenceReport(
            mode=kwargs.get("mode", "verified"),
            agreement_type=intake.agreement_type,
            jurisdiction=DEFAULT_JURISDICTION,
            jurisdiction_status="unconfirmed",
            jurisdiction_basis="retrieval failed",
            eligible_source_count=0,
            excluded_by_mode_count=0,
            error="Legal evidence retrieval is temporarily unavailable.",
        )
