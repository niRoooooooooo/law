"""
Phase F2.1: source-grounded clarification questions.

Before F2.1 questions were either Qwen's (which, once its schema let
it answer, also asked for details the document already states, and
repeated names, addresses and account numbers) or a generic
"Could you clarify the missing details in the 'X' clause?".

Questions are now built only from what the agreement itself shows:

  * Explicit gaps: a source sentence states that a detail is not
    specified / not stated / not provided / not completed, etc. A
    Qwen question is used for such a gap only when it shares the
    gap's distinctive words; otherwise the question quotes the
    sentence. Qwen questions that match no stated gap are dropped
    (they cannot be told apart from fabricated omissions).
  * Checked gaps: a small set of deterministic checks for details
    that are absent from the whole text (a periodic payment with no
    due date; a deposit with no return or adjustment term).
  * The party-role question when the user's role is unknown.

Questions never contain party names, long numbers (account, ID,
phone), e-mail addresses or phone numbers.
"""

import re

from app.schemas.intake import ExtractedClause

ROLE_QUESTION = "Which party do you represent in this agreement?"

_MISSING = re.compile(
    r"\b("
    r"(?:is|are|was|were|has|have|been)\s+not\s+(?:yet\s+)?(?:been\s+)?"
    r"(?:specified|stated|explained|defined|provided|completed|"
    r"identified|described|named|mentioned)"
    # "not included" only as an omission ("have not been included"),
    # never "not included in the rent" (= paid separately)
    r"|(?:has|have)\s+not\s+(?:yet\s+)?been\s+included"
    r"|not\s+specified|not\s+stated"
    r"|does\s+not\s+(?:specify|state|explain|define|identify|describe|"
    r"name|mention|say)"
    r"|do\s+not\s+(?:specify|state|explain|define)"
    r"|without\s+(?:specifying|defining|describing|stating)"
    r"|no\s+[\w\s,'-]{1,160}?\s+(?:is|are)\s+(?:specified|provided|stated|given)"
    r"|left\s+blank|to\s+be\s+(?:decided|determined|confirmed)\s+later"
    r"|missing"
    r")\b",
    re.IGNORECASE,
)

# Test-document notes and disclaimers are not agreement terms
_NON_TERMS = re.compile(
    r"^\s*(TEST NOTE:|FICTIONAL SAMPLE|NOT LEGAL ADVICE)|"
    r"\b(deliberately|this (sample|test) document|for testing)\b",
    re.IGNORECASE,
)

_SENTENCE = re.compile(r"[^.!?।]+[.!?।]?")
_WORD = re.compile(r"[a-zঀ-৿]+", re.IGNORECASE)
_STOP = frozenset("""
a an and any are as at be been by can could do does for from has have
how if in is it its may must no not of on or shall should that the
their them there these this to under was were what when where which
who whom why will with would agreement clause clauses specify specified
state stated explain explained define defined provide provided include
included complete completed identify identified describe described
name named mention yet whether also other any exact specific detail
details please confirm party parties
""".split())

# Personal identifiers must never appear in a question
_IDENTIFIER = re.compile(
    r"\d[\d\s-]{5,}\d"                       # account / ID / phone numbers
    r"|[\w.+-]+@[\w-]+\.[\w.]+"              # e-mail
    r"|\+\d"                                 # international phone
    r"|\b(nid|national id|account (number|no)|routing|license no|"
    r"mobile|phone)\b",
    re.IGNORECASE,
)

_MIN_SHARED_TERMS = 2
MAX_QUESTIONS = 12

_ROLE_HINT = re.compile(r"\b(represent|your role)\b", re.IGNORECASE)
_QUESTION_TITLE = re.compile(r"^(?P<title>[^:\n]{1,100}): (?P<body>.+)$", re.S)

# Checked gaps
_PERIODIC_PAYMENT = re.compile(
    r"\b(monthly rent|rent of|monthly rented amount|per month|monthly|"
    r"salary|fees?)\b",
    re.IGNORECASE,
)
_DUE_TIME = re.compile(
    r"\b(by|on or before|before|within|no later than|not later than)\s+"
    r"(the\s+)?(\d{1,2}(st|nd|rd|th)?|first|second|third|fifth|seventh|"
    r"tenth|[a-z]+\s+calendar|\d+\s+(calendar\s+|working\s+)?days?)\b"
    r"|\bday of (each|every|the) (month|following month)\b"
    r"|\bin advance (each|every) month\b"
    r"|\bdue (on|by)\b",
    re.IGNORECASE,
)
_DEPOSIT = re.compile(r"\b(security deposit|deposit)\b", re.IGNORECASE)
_DEPOSIT_RETURN = re.compile(
    r"\b(return|returned|refund|refunded|refundable|adjust|adjusted)\b",
    re.IGNORECASE,
)

DUE_DATE_QUESTION = (
    "The agreement sets a periodic payment but does not state the day "
    "it is due. By which date must each payment be made?"
)
DEPOSIT_RETURN_QUESTION = (
    "The agreement mentions a deposit but not when or how it is "
    "returned or adjusted. What was agreed?"
)


def _norm(text: str) -> str:
    return " ".join(text.split())


def _stem(word: str) -> str:
    word = word.casefold()
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def _terms(text: str) -> set[str]:
    return {
        _stem(w) for w in _WORD.findall(text)
        if len(w) > 2 and w.casefold() not in _STOP
    }


def contains_identifier(text: str, parties: list[str] | None = None) -> bool:
    if _IDENTIFIER.search(text):
        return True
    lowered = text.casefold()
    for party in parties or []:
        party = _norm(party).casefold()
        if len(party) >= 3 and party in lowered:
            return True
    return False


def _sentences(agreement_text: str) -> list[str]:
    """
    Sentences, with short unpunctuated lines (clause headings such as
    "5. Utilities") kept apart from the sentence that follows them.
    """
    blocks, current = [], []
    for line in agreement_text.splitlines():
        stripped = line.strip()
        is_heading = (
            stripped
            and len(stripped.split()) <= 8
            and not re.search(r"[.,;!?।]$", stripped)
        )
        if not stripped or is_heading:
            if current:
                blocks.append(" ".join(current))
            current = []
            if is_heading:
                blocks.append(stripped)
            continue
        current.append(stripped)
    if current:
        blocks.append(" ".join(current))

    sentences = []
    for block in blocks:
        sentences.extend(
            m.group(0).strip() for m in _SENTENCE.finditer(_norm(block))
            if m.group(0).strip()
        )
    return sentences


def stated_gaps(agreement_text: str) -> list[tuple[int, str]]:
    """(position in normalised text, sentence) for each explicit gap."""
    text = _norm(agreement_text)
    gaps, offset = [], 0
    for sentence in _sentences(agreement_text):
        position = text.find(sentence, offset)
        if position < 0:
            continue
        offset = position + len(sentence)
        if _MISSING.search(sentence) and not _NON_TERMS.search(sentence):
            gaps.append((position, sentence))
    return gaps


def _clause_starts(clauses: list[ExtractedClause], text: str) -> list[tuple[int, str]]:
    """Position of each clause in the normalised text (by its opening)."""
    lowered = text.casefold()
    starts = []
    for clause in clauses:
        opening = _norm(clause.exact_text)[:60].casefold()
        position = lowered.find(opening) if opening else -1
        if position >= 0:
            starts.append((position, clause.title))
    return sorted(starts)


def _clause_title_at(position: int, starts) -> str | None:
    title = None
    for start, clause_title in starts:
        if start <= position + 1:
            title = clause_title
        else:
            break
    return title


def _strip_title(question: str, old_titles: set[str]) -> str:
    match = _QUESTION_TITLE.match(question)
    if match and match.group("title") in old_titles:
        return match.group("body")
    return question


def build_questions(
    clauses: list[ExtractedClause],
    agreement_text: str,
    candidates: list[str],
    *,
    user_role: str = "unknown",
    parties: list[str] | None = None,
    previous_titles: set[str] | None = None,
) -> list[str]:
    """
    Final clarification questions. `candidates` are Qwen's questions
    (or a previous result's questions, whose clause prefixes in
    `previous_titles` are removed first). Deterministic.
    """
    text = _norm(agreement_text)
    starts = _clause_starts(clauses, text)
    old_titles = previous_titles or set()

    pool = []
    for raw in candidates:
        question = _norm(_strip_title(raw, old_titles))
        if not question or _ROLE_HINT.search(question):
            continue
        if question in (DUE_DATE_QUESTION, DEPOSIT_RETURN_QUESTION):
            continue
        if contains_identifier(question, parties):
            continue
        pool.append(question)

    questions: list[str] = []
    if user_role == "unknown":
        questions.append(ROLE_QUESTION)

    gaps = stated_gaps(agreement_text)
    gap_terms = [_terms(sentence) for _, sentence in gaps]

    # Each Qwen question may only answer the gap it matches BEST
    # (so a question about overtime pay is never attached to a leave
    # gap just because both mention "paid"); one question per gap
    chosen: dict[int, tuple[int, int]] = {}   # gap -> (shared, question)
    for index, question in enumerate(pool):
        terms = _terms(question)
        shared = [len(g & terms) for g in gap_terms]
        if not shared or max(shared) < _MIN_SHARED_TERMS:
            continue
        gap = shared.index(max(shared))
        if gap not in chosen or shared[gap] > chosen[gap][0]:
            chosen[gap] = (shared[gap], index)

    for gap_index, (position, sentence) in enumerate(gaps):
        if gap_index in chosen:
            body = pool[chosen[gap_index][1]]
        elif contains_identifier(sentence, parties):
            continue
        else:
            body = f'The agreement says: "{sentence}" What was agreed on this point?'

        title = _clause_title_at(position, starts)
        question = f"{title}: {body}" if title else body
        if question not in questions:
            questions.append(question)

    lowered = text.casefold()
    if (
        _PERIODIC_PAYMENT.search(lowered)
        and not _DUE_TIME.search(lowered)
    ):
        questions.append(DUE_DATE_QUESTION)

    if _DEPOSIT.search(lowered) and not any(
        _DEPOSIT_RETURN.search(sentence)
        for sentence in _sentences(agreement_text)
        if _DEPOSIT.search(sentence)
    ) and not any(_DEPOSIT.search(s) for _, s in stated_gaps(agreement_text)):
        questions.append(DEPOSIT_RETURN_QUESTION)

    return questions[:MAX_QUESTIONS]
