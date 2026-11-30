"""
Agent 2 deterministic checks (no model calls):

- boilerplate clauses (signatures, witnesses, party details, date and
  place, language, copies) are answered by code: green, fixed reason;
- citation relevance gate: definitions / short-title / commencement
  sections, sections sharing no topic keyword with the clause, and
  citations with an empty or generic reason are dropped;
- legal-claim filter: a sentence that states what the law says without
  a supplied, cited section behind it is removed.
"""

import re
import unicodedata

from app.schemas.evidence import EvidenceItem
from app.services.query_preparation import GLOSSARY, glossary_terms


# ------------------------------------------
# Boilerplate clauses
# ------------------------------------------

BOILERPLATE_REASON = (
    "Standard formal clause (signatures, witnesses, party details, date, "
    "place, language or copies); no legal risk assessed."
)

_BOILERPLATE_TITLE = re.compile(
    r"^(?:the\s+)?(?:"
    r"signatures?(?:\s*(?:and|&)\s*witness(?:es)?)?|signed|execution|"
    r"witness(?:es)?(?:\s*(?:and|&)\s*signatures?)?|"
    r"(?:the\s+)?parties|party details|details of (?:the )?parties|"
    r"date(?:\s*(?:and|&)\s*place)?(?:\s+of\s+(?:agreement|execution))?|"
    r"place(?:\s*(?:and|&)\s*date)?|"
    r"language|governing language|copies|counterparts|number of copies|"
    r"স্বাক্ষর|সাক্ষী|স্বাক্ষর ও সাক্ষী|সাক্ষী ও স্বাক্ষর|পক্ষ|পক্ষগণ|পক্ষসমূহ|"
    r"পক্ষগণের বিবরণ|তারিখ|তারিখ ও স্থান|স্থান ও তারিখ|ভাষা|কপি|অনুলিপি"
    r")\s*$",
    re.IGNORECASE,
)

# Words that make a "formal" clause substantive after all
_RISK_WORDS = re.compile(
    r"pay|rent|deposit|fee|salary|wage|terminat|evict|notice|penalt|fine|"
    r"liab|damage|forfeit|waive|refund|dispute|arbitrat|court|interest|"
    r"টাকা|ভাড়া(?!টিয়া|টে)|জামানত|বেতন|মজুরি|জরিমানা|উচ্ছেদ|নোটিশ|বাতিল|ক্ষতিপূরণ",
    re.IGNORECASE,
)

MAX_BOILERPLATE_CHARS = 600


def _clean_title(title: str) -> str:
    title = unicodedata.normalize("NFC", title or "")
    title = re.sub(r"^[\s\d০-৯().:\-–—]+", "", title)          # numbering
    title = re.sub(r"^(?:clause|ধারা|অনুচ্ছেদ)\s*[\d০-৯]*[.:\-–—]?\s*", "",
                   title, flags=re.IGNORECASE)
    return " ".join(title.strip(" .:-–—").split())


def is_boilerplate(title: str, text: str) -> bool:
    """A purely formal clause: matching title, short, no money/risk words."""
    if not _BOILERPLATE_TITLE.match(_clean_title(title)):
        return False
    text = text or ""
    return len(text) <= MAX_BOILERPLATE_CHARS and not _RISK_WORDS.search(text)


# ------------------------------------------
# Topic keywords (glossary + clause and section titles)
# ------------------------------------------

# Glossary words too generic to show two texts share a topic
_GENERIC = {
    "agreement", "contract", "party", "term", "period", "written", "due",
    "letter", "standard", "service", "controller", "minor", "consent",
    "clause", "section", "act", "shall", "may", "any", "other", "the",
    "and", "of", "for", "to", "by", "in", "on", "or", "with", "be", "is",
    "are", "this", "that", "under", "provided", "person", "such", "said",
    "details", "general", "terms", "conditions",
}

_GLOSSARY_WORDS = {w for _, words in GLOSSARY for w in words} - _GENERIC
_WORD = re.compile(r"[a-z]+")


def _norm(word: str) -> str:
    return word[:5]


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower())
            if len(w) > 2 and w not in _GENERIC}


def _topics(text: str, vocabulary: set[str]) -> set[str]:
    words = {_norm(w) for w in _WORD.findall((text or "").lower())}
    words |= {_norm(t) for t in glossary_terms(text or "")}
    return words & vocabulary


def clause_topic_terms(title: str, text: str, extra_terms=()) -> set[str]:
    """English topic stems of a clause (Bangla via the glossary)."""
    vocabulary = {_norm(w) for w in _GLOSSARY_WORDS | _content_words(title)}
    vocabulary |= {_norm(t) for t in extra_terms if t.lower() not in _GENERIC}
    found = _topics(f"{title} {text}", vocabulary)
    found |= {_norm(t) for t in extra_terms if _norm(t) in vocabulary}
    return found


def section_topic_terms(item: EvidenceItem) -> set[str]:
    title = item.section_title or item.section_heading or ""
    vocabulary = {_norm(w) for w in _GLOSSARY_WORDS | _content_words(title)}
    return _topics(f"{title} {item.excerpt}", vocabulary)


_EXCLUDED_SECTION = re.compile(
    r"definition|interpretation|short title|commencement|"
    r"সংজ্ঞা|সংক্ষিপ্ত শিরোনাম|প্রবর্তন",
    re.IGNORECASE,
)
_DEFINITIONS_TEXT = re.compile(
    r"^\s*(?:\(?\d+\)?\s*)?in this (?:act|ordinance)[,\s]+unless",
    re.IGNORECASE,
)

_GENERIC_REASON = re.compile(
    r"^(?:it |this )?(?:section |provision )?(?:is |are )?"
    r"(?:relevant|applies|applicable|related|relates|supports?|see above|"
    r"same as above|as above|n/?a|none)"
    r"(?: to (?:this|the) clause)?\.?$",
    re.IGNORECASE,
)


def citation_rejection(item: EvidenceItem, how_it_applies: str,
                       clause_topics: set[str]) -> str | None:
    """Why a citation may not be relied on, or None when it may."""
    title = item.section_title or item.section_heading or ""
    if _EXCLUDED_SECTION.search(title) or _DEFINITIONS_TEXT.search(item.excerpt or ""):
        return "definitions or short title section"
    if not (clause_topics & section_topic_terms(item)):
        return "not the same topic"
    reason = " ".join((how_it_applies or "").split())
    if len(reason) < 15 or len(reason.split()) < 3 or _GENERIC_REASON.match(reason):
        return "weak reason"
    return None


# ------------------------------------------
# Legal claims outside citations
# ------------------------------------------

_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

_SECTION_REF = re.compile(
    r"(?:\bsections?\b|\bsecs?\b\.?|\bs\.|\bss\.|ধারা|সেকশন|অনুচ্ছেদ)\s*"
    r"((?:[0-9০-৯]+[A-Za-z]?(?:\([0-9০-৯a-z]+\))*"
    r"(?:\s*(?:,|and|or|&|to|ও|এবং|-|–)\s*)?)+)",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"[0-9]+[A-Za-z]?")
# Bangla word order: number before the word ("১৩ ধারা", "১৩ নম্বর ধারার")
_SECTION_REF_BN = re.compile(
    r"([0-9০-৯]+)\s*(?:নং|নম্বর|নম্বরের)?\s*(?:ধারা|সেকশন|অনুচ্ছেদ)")

_LAW_NAME = re.compile(r"\bAct\b|\bOrdinance\b|\bCode\b")   # case-sensitive
_LAW_CLAIM = re.compile(
    r"\bby law\b|\blegally\b|\bunder the (?:act|law)\b|"
    r"\b(?:bangladesh|labour|labor|rent|contract) law\b|\bthe law\b|\blaw (?:says|requires|"
    r"allows|provides|states|prohibits|mandates)\b|\brequired by law\b|\bstatut|"
    r"\bentitled to\b|\billegal\b|\bunlawful\b|\blawful\b|"
    r"আইন(?!জীবী)|বেআইনি|অবৈধ|বিধিবদ্ধ|অধিকারী",
    re.IGNORECASE,
)

_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")

LEGAL_CLAIM_NOTE = (
    "A statement about what the law says was removed because no supplied "
    "legal section was cited for it."
)


def section_numbers_in(sentence: str) -> set[str]:
    numbers = set()
    for match in _SECTION_REF.finditer(sentence):
        group = match.group(1).translate(_BN_DIGITS)
        # Only the leading number of each item: 18(1) -> 18
        group = re.sub(r"\([^)]*\)", "", group)
        numbers |= {n.upper() for n in _NUMBER.findall(group)}
    for match in _SECTION_REF_BN.finditer(sentence):
        numbers.add(match.group(1).translate(_BN_DIGITS))
    return numbers


# Quoted text is clause words or proposed contract wording, not a claim
# about the law (an apostrophe inside a word does not open a quote)
_QUOTED = re.compile(
    r"\"[^\"]*\"|“[^”]*”|‘[^’]*’|(?<![A-Za-z])'[^']{3,}'(?![A-Za-z])")


def strip_legal_claims(text: str, cited_numbers: set[str],
                       cited_titles: list[str], protected=(),
                       drafting: bool = False) -> tuple[str, int]:
    """
    Remove sentences that (a) mention a section number not cited for the
    finding, or (b) make a law claim with no cited section in the
    sentence. Quoted wording, and the whole text when `drafting` (proposed
    contract wording), is checked for (a) only. Returns (new text,
    sentences removed).
    """
    if not text:
        return text, 0
    cited_numbers = {n.upper() for n in cited_numbers}
    kept, removed = [], 0
    for sentence in _SENTENCE_END.split(text.strip()):
        if not sentence or sentence.strip() in protected:
            kept.append(sentence)
            continue
        numbers = section_numbers_in(sentence)
        if numbers - cited_numbers:
            removed += 1
            continue
        claim_text = "" if drafting else _QUOTED.sub(" ", sentence)
        if _LAW_NAME.search(claim_text) or _LAW_CLAIM.search(claim_text):
            backed = bool(numbers & cited_numbers) or any(
                t and t.lower() in sentence.lower() for t in cited_titles)
            if not (cited_numbers and backed):
                removed += 1
                continue
        kept.append(sentence)
    return " ".join(s for s in kept if s).strip(), removed


def lower_confidence(confidence: str) -> str:
    return {"high": "medium", "medium": "low"}.get(confidence, "low")


# ------------------------------------------
# Trigger quote (clause words that caused the flag)
# ------------------------------------------

_QUOTE_EDGES = "\"'“”‘’«»…. "
MIN_QUOTE_CHARS = 4


def verified_quote(quote: str, clause_text: str) -> str | None:
    """
    The clause's own words matching `quote` (whitespace-insensitive), or
    None when the quote does not appear in the clause. Never returns
    text that is not in the clause.
    """
    quote = unicodedata.normalize("NFC", quote or "").strip().strip(_QUOTE_EDGES)
    words = quote.split()
    if len(quote) < MIN_QUOTE_CHARS or not words:
        return None
    pattern = r"\s+".join(re.escape(w) for w in words)
    match = re.search(pattern, unicodedata.normalize("NFC", clause_text or ""))
    return " ".join(match.group(0).split()) if match else None


# ------------------------------------------
# Excerpt shown on a card (most relevant sentence first)
# ------------------------------------------

_EXCERPT_SPLIT = re.compile(r"(?<=[.;:।])\s+")
# Ingestion markers that are not part of the law's text
_INDEX_NOISE = re.compile(r"Source PDF page\(s\):\s*[\d,\s\-–]+", re.IGNORECASE)


def ordered_excerpt(text: str, focus_text: str, limit: int = 600) -> str:
    """
    The section text with its sentence sharing most words with
    `focus_text` (clause + how it applies) moved first, then the rest in
    order, cut to about `limit` characters.
    """
    # Lines are joined first: a line break inside a sentence is not a split
    text = " ".join(_INDEX_NOISE.sub(" ", text or "").split())
    parts = [p.strip() for p in _EXCERPT_SPLIT.split(text)]
    parts = [p for p in parts if p]
    if not parts:
        return ""
    focus = {w for w in re.findall(r"\w{4,}", (focus_text or "").lower())}

    def score(part):
        return len(focus & set(re.findall(r"\w{4,}", part.lower())))

    best = max(range(len(parts)), key=lambda i: (score(parts[i]), -i))
    ordered = [parts[best]] + [p for i, p in enumerate(parts) if i != best]
    out = ordered[0] if best == 0 else ordered[0] + " … "
    for part in ordered[1:]:
        joiner = "" if out.endswith("… ") else " "
        if len(out) + len(part) + 1 > limit:
            break
        out += joiner + part
    out = out.strip()
    if len(out) > limit:
        out = out[:limit].rsplit(" ", 1)[0] + " …"
    elif sum(len(p) + 1 for p in parts) > len(out) + 2 and not out.endswith("…"):
        out += " …"
    return out
