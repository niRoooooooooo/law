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


_FORMAL_TITLES = (
    (r"witness|সাক্ষী", r"sign|স্বাক্ষর", "Signatures and witnesses"),
    (r"sign|execution|স্বাক্ষর", None, "Signatures"),
    (r"witness|সাক্ষী", None, "Witnesses"),
    (r"part(?:y|ies)|পক্ষ", None, "Parties"),
    (r"date|place|তারিখ|স্থান", None, "Date and place"),
    (r"language|ভাষা", None, "Language"),
    (r"cop(?:y|ies)|counterpart|কপি|অনুলিপি", None, "Copies"),
)


def boilerplate_title(title: str) -> str:
    """English title for a formal clause card."""
    clean = _clean_title(title)
    for first, second, label in _FORMAL_TITLES:
        if re.search(first, clean, re.IGNORECASE) and (
                second is None or re.search(second, clean, re.IGNORECASE)):
            return label
    return "Formal clause"


def is_boilerplate(title: str, text: str) -> bool:
    """A purely formal clause: matching title, short, no money/risk words."""
    if not _BOILERPLATE_TITLE.match(_clean_title(title)):
        return False
    text = text or ""
    return len(text) <= MAX_BOILERPLATE_CHARS and not _RISK_WORDS.search(text)


# ------------------------------------------
# Topic map (clause subject vs. section TITLE)
# ------------------------------------------

# A citation is allowed only when the clause and the section title share
# one of these topics. Generic words (rent, tenant, landlord, premises,
# agreement, party, employer, employee, worker, service, client,
# contract, payment alone, month, day) belong to no topic.
TOPIC_MAP: dict[str, tuple[str, ...]] = {
    # not "deposited rent" or "deposit of costs"
    "deposit": (r"deposit(?!ed| of costs)", r"security (?:money|sum)", r"advance rent",
                r"premium", r"salami", "জামানত", "অগ্রিম"),
    "eviction": (r"evict", r"possession", r"vacate", r"ejectment", "উচ্ছেদ",
                 "বের করে"),
    "receipt": (r"receipt", "রসিদ"),
    "rent increase": (r"increase", r"enhance", r"standard rent", r"fair rent",
                      r"rent (?:revision|review)", "বৃদ্ধি", "বাড়ানো", "মানসম্মত ভাড়া"),
    "repairs": (r"repair", r"maintenance", r"necessary work", "মেরামত", "রক্ষণাবেক্ষণ"),
    "notice and termination": (r"notice", r"terminat", r"cancel", r"resign",
                               r"dismiss", r"discharge", r"end (?:this|the) agreement",
                               "নোটিশ", "ইস্তফা", "বাতিল", "অবসান", "বরখাস্ত", "ছাঁটাই"),
    "wages and salary": (r"wage", r"salary", r"remuneration", r"overtime pay",
                         "বেতন", "মজুরি"),
    "leave": (r"\bleave\b", r"holiday", r"vacation", "ছুটি"),
    "working hours": (r"working hours", r"hours of work", r"work(?:ing)? time",
                      r"overtime", r"\bshift", "কর্মঘণ্টা", "অতিরিক্ত সময়"),
    "arbitration and disputes": (r"arbitrat", r"dispute", r"salish", r"\bmediat",
                                 r"conciliat", "সালিশ", "বিরোধ", "বিবাদ"),
    "bailment and vehicles": (r"bail", r"vehicle", r"\bcar\b", r"hire", r"\bdriver",
                              "গাড়ি", "যানবাহন"),
    "agency": (r"\bagen(?:t|ts|t's|cy|cies)\b", r"\bprincipal\b", "এজেন্ট", "প্রতিনিধি"),
}
_TOPIC_PATTERNS = {
    topic: re.compile("|".join(words), re.IGNORECASE)
    for topic, words in TOPIC_MAP.items()
}


def topics_in(text: str) -> set[str]:
    """Topics from the map whose keywords appear in `text` (EN + BN)."""
    text = unicodedata.normalize("NFC", text or "")
    return {t for t, pattern in _TOPIC_PATTERNS.items() if pattern.search(text)}


def clause_topic_terms(title: str, text: str, extra_terms=()) -> set[str]:
    """The clause's subject topics (title, text and English search terms)."""
    return topics_in(" ".join([title or "", text or "", *extra_terms]))


def section_topic_terms(item: EvidenceItem) -> set[str]:
    """Topics of a section, from its TITLE only."""
    return topics_in(item.section_title or item.section_heading or "")


# A section titled about one of these matters (e.g. "Termination of
# arbitrator's mandate") only fits a clause on that same matter
DOMAIN_TOPICS = {"arbitration and disputes", "bailment and vehicles", "agency"}


def topics_match(clause_topics: set[str], item: EvidenceItem) -> bool:
    section = section_topic_terms(item)
    if not clause_topics & section:
        return False
    return not ((section & DOMAIN_TOPICS) - clause_topics)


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


def is_excluded_section(item: EvidenceItem) -> bool:
    title = item.section_title or item.section_heading or ""
    return bool(_EXCLUDED_SECTION.search(title)
                or _DEFINITIONS_TEXT.search(item.excerpt or ""))


def closest_reference(evidence: list[EvidenceItem], clause_topics: set[str]):
    """
    Display-only fallback when nothing was cited: the highest-ranked
    retrieved section whose TITLE shares a topic with the clause and is
    not a definitions / short title / commencement section.
    """
    for item in evidence:
        if not is_excluded_section(item) and topics_match(clause_topics, item):
            return item
    return None


def citation_rejection(item: EvidenceItem, how_it_applies: str,
                       clause_topics: set[str]) -> str | None:
    """Why a citation may not be relied on, or None when it may."""
    if is_excluded_section(item):
        return "definitions or short title section"
    if not topics_match(clause_topics, item):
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
    r"\bentitled to\b|\blegal (?:way|right)s?\b|\blegally entitled\b|"
    r"\bthe law protects\b|\blegal recourse\b|\blegal action is possible\b|"
    r"\b(?:common |standard )?practice in bangladesh\b|\bstandard practice\b|"
    r"\bindefinitely\b|\bcourt will\b|\bcourts\b|\blegal ground|\blegal basis to\b|"
    r"\blegally binding\b|\benforceable\b|\bnot valid in law\b|\billegal\b|\bunlawful\b|\blawful\b|"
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


# ------------------------------------------
# English-only output
# ------------------------------------------

# Bangla letters (not Bangla digits or the taka sign, which English text may use)
_BANGLA = re.compile(r"[\u0980-\u09E5\u09F0-\u09F2\u09F4-\u09FF]")
NOT_ENGLISH_NOTE = ("Text the AI wrote in Bangla was removed: explanations are "
                    "shown in English only.")


def strip_non_english(text: str, drafting: bool = False) -> tuple[str, int]:
    """
    English-only model text: drop sentences with Bangla script outside
    quotation marks (quoted clause words may stay in the agreement's
    language). Proposed wording (`drafting`) is dropped entirely when it
    is in Bangla.
    """
    if not text:
        return text, 0
    if drafting:
        return ("", 1) if _BANGLA.search(_QUOTED.sub(" ", text)) else (text, 0)
    kept, removed = [], 0
    for sentence in _SENTENCE_END.split(text.strip()):
        if _BANGLA.search(_QUOTED.sub(" ", sentence)):
            removed += 1
            continue
        kept.append(sentence)
    return " ".join(k for k in kept if k).strip(), removed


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


def excerpt_parts(text: str, focus_text: str, limit: int = 600) -> dict:
    """
    The section from its start, in its own order, with the sentence that
    shares most words with `focus_text` marked bold. Cut to about `limit`
    characters around that sentence, only at sentence ends. Returns
    {"parts": [{"text", "bold"}], "lead": bool, "trail": bool} where lead /
    trail say text was left out before / after.
    """
    text = " ".join(_INDEX_NOISE.sub(" ", text or "").split())
    parts = [p.strip() for p in _EXCERPT_SPLIT.split(text) if p.strip()]
    if not parts:
        return {"parts": [], "lead": False, "trail": False}
    focus = {w for w in re.findall(r"\w{4,}", (focus_text or "").lower())}

    def score(part):
        return len(focus & set(re.findall(r"\w{4,}", part.lower())))

    best = max(range(len(parts)), key=lambda k: (score(parts[k]), -k))
    if score(parts[best]) == 0:
        best = -1                                   # nothing to highlight

    def length(a, b):
        return sum(len(p) + 1 for p in parts[a:b + 1])

    start, end = 0, max(best, 0)
    while start < end and length(start, end) > limit:
        start += 1                                  # drop from the front
    while end + 1 < len(parts) and length(start, end + 1) <= limit:
        end += 1                                    # add following sentences
    chosen = [{"text": p, "bold": k == best}
              for k, p in enumerate(parts) if start <= k <= end]
    if len(chosen) == 1 and len(chosen[0]["text"]) > limit:
        # One very long sentence: the only case cut inside a sentence
        chosen[0]["text"] = chosen[0]["text"][:limit].rsplit(" ", 1)[0] + " …"
    return {"parts": chosen, "lead": start > 0, "trail": end < len(parts) - 1}


def excerpt_text(parts: dict) -> str:
    """Plain-text form of excerpt_parts (for places without bold)."""
    body = " ".join(p["text"] for p in parts["parts"])
    return ("… " if parts["lead"] else "") + body + (" …" if parts["trail"] else "")


# ------------------------------------------
# Exaggeration and generic problems
# ------------------------------------------

_EXAGGERATION = re.compile(r"\b(forever|no way|always|never)\b", re.IGNORECASE)
EXAGGERATION_NOTE = ("An overstated sentence (forever / always / never / no way) "
                     "was removed because the clause does not say so.")


def strip_exaggeration(text: str, clause_text: str) -> tuple[str, int]:
    """Remove sentences using forever / no way / always / never unless the
    clause itself uses that word. Quoted wording is left alone."""
    if not text:
        return text, 0
    clause = (clause_text or "").lower()
    kept, removed = [], 0
    for sentence in _SENTENCE_END.split(text.strip()):
        words = {w.lower() for w in _EXAGGERATION.findall(_QUOTED.sub(" ", sentence))}
        if any(w not in clause for w in words):
            removed += 1
            continue
        kept.append(sentence)
    return " ".join(k for k in kept if k).strip(), removed


_GENERIC_PROBLEM = re.compile(
    r"could be (?:clearer|more (?:detailed|specific|clear))|may need review|"
    r"might need review|\bfair\b|\bstandard\b|\bcommon\b|\breasonable\b|"
    r"no (?:major |material |real )?(?:issue|problem)|\bnone\b|\bok(?:ay)?\b",
    re.IGNORECASE,
)
_SPECIFIC_PROBLEM = re.compile(
    r"\bnot\b|\bno\b|n't|missing|vague|unclear|undefined|unspecified|"
    r"one-sided|only\b|without|any reason|unlimited|sole|discretion|"
    r"allows? (?:the|them|him|her)|can (?:keep|end|stop|change|increase)",
    re.IGNORECASE,
)


def is_generic_problem(problem: str) -> bool:
    """True when a yellow's `problem` does not name a specific issue."""
    problem = " ".join((problem or "").split())
    if len(problem.split()) < 4:
        return True
    if _GENERIC_PROBLEM.search(problem) and not _SPECIFIC_PROBLEM.search(problem):
        return True
    return False


_NEGATIVE = re.compile(r"vague|unclear|missing|risk|harm|lose|problem|one-sided|"
                       r"not (?:specified|stated|clear)|undefined", re.IGNORECASE)


def is_positive(text: str) -> bool:
    return bool(text) and not _NEGATIVE.search(text)


# ------------------------------------------
# Missing important clauses (fixed checklist, keyword double-check)
# ------------------------------------------

_MONEY = r"(?:BDT|Tk\.?|৳|taka|টাকা)\s*[\d০-৯]|[\d০-৯][\d০-৯,]*\s*(?:BDT|Tk|taka|টাকা)"

# item -> (presence patterns: ALL groups must match somewhere, topic, is_payment)
CHECKLIST: dict[str, list[tuple[str, tuple[str, ...], str | None, bool]]] = {
    "house_rent": [
        ("rent amount", (r"(?:rent|ভাড়া)[^.।]{0,60}(?:" + _MONEY + ")",), None, True),
        ("rent due date", (r"(?:by|before|within|on or before)\s+(?:the\s+)?[\d০-৯]+"
                           r"(?:st|nd|rd|th)?|due date|তারিখের মধ্যে|তারিখে",), None, False),
        ("security deposit and its return",
         (r"deposit|জামানত|অগ্রিম",
          r"(?:return|refund)(?:ed)?\s+(?:the\s+)?(?:security\s+)?deposit|"
          r"deposit\s+(?:will|shall|is to)\s+be\s+(?:returned|refunded)|ফেরত"),
         "deposit", False),
        ("tenancy period", (r"(?:tenancy|term|period|agreement)[^.।]{0,80}"
                            r"(?:months?|years?|[12][09]\d\d)|মেয়াদ",), None, False),
        ("notice period", (r"[\d০-৯]+\s*(?:days?|months?)['’]?\s*(?:written\s+|prior\s+)?"
                           r"notice|notice of [\d০-৯]+|নোটিশ",), "notice and termination", False),
        ("repairs", (r"repair|maintenance|মেরামত",), "repairs", False),
        ("utilities", (r"electricity|water|\bgas\b|utilit|বিদ্যুৎ|পানি|গ্যাস",), None, False),
        ("rent increase", (r"increase|revis|বৃদ্ধি|বাড়ানো",), "rent increase", False),
    ],
    "employment": [
        ("salary and payment date", (r"salary|wage|বেতন|মজুরি",), "wages and salary", True),
        ("working hours", (r"working hours|hours of work|\bhours\b|কর্মঘণ্টা|ঘণ্টা",),
         "working hours", False),
        ("probation", (r"probation|শিক্ষানবিশ",), None, False),
        ("leave", (r"\bleave\b|holiday|ছুটি",), "leave", False),
        ("notice and termination", (r"terminat|notice|resign|ইস্তফা|নোটিশ|অবসান|বরখাস্ত",),
         "notice and termination", False),
        ("duties", (r"duties|\brole\b|responsib|position|designation|দায়িত্ব|পদ",), None, False),
    ],
    # service agreements that are really vehicle rental / hire
    "rental": [
        ("rental fee and payment date",
         (r"rent(?:al|ed)?\s+(?:fee|amount|charge)|monthly rent|hire charge|"
          r"(?:fee|rent)[^.।]{0,40}(?:" + _MONEY + ")|ভাড়ার পরিমাণ|মাসিক ভাড়া",), None, True),
        ("rental period", (r"valid (?:till|until)|rental period|period of|"
                           r"from\s+[^.]{0,30}\s+(?:to|until)\s|মেয়াদ",), None, False),
        ("deposit and its return",
         (r"deposit|জামানত|অগ্রিম",
          r"(?:return|refund)(?:ed)?\s+(?:the\s+)?(?:security\s+)?deposit|"
          r"deposit\s+(?:will|shall|is to)\s+be\s+(?:returned|refunded)|ফেরত"),
         "deposit", False),
        ("damage and accident responsibility", (r"accident|damage|দুর্ঘটনা|ক্ষতি",),
         None, False),
        ("maintenance and fuel", (r"maint|servic(?:ed|ing)\b|\bfuel|repair|জ্বালানি|মেরামত",),
         "repairs", False),
        ("insurance", (r"insur|বীমা",), None, False),
        ("early return and termination", (r"terminat|cancel|early return|notice|বাতিল|নোটিশ",),
         "notice and termination", False),
    ],
    "service": [
        ("scope of work", (r"services?\b|scope|deliverable|সেবা|কাজের পরিধি",), None, False),
        ("payment amount and schedule", (r"fee|payment|\bpay\b|" + _MONEY,), None, True),
        ("deadlines", (r"deadline|deliver(?:y|ed)?\s+(?:by|within)|within\s+[\d০-৯]+\s+days|"
                       r"সময়সীমা",), None, False),
        ("revisions and acceptance", (r"revision|accept|approv|সংশোধন|অনুমোদন",), None, False),
        ("termination", (r"terminat|cancel|বাতিল",), "notice and termination", False),
        ("ownership of work", (r"\bowns?\b|ownership|intellectual property|copyright|মালিকানা",),
         None, False),
    ],
}


_RENTAL_HINT = re.compile(r"vehicle|\bcars?\b|\bhire\b|rent-?a-?car|গাড়ি|ভাড়া",
                          re.IGNORECASE)


def checklist_key(agreement_type: str, clause_texts=()) -> str:
    """
    Which checklist applies. A "service" agreement whose clauses are about
    renting / hiring a vehicle uses the rental checklist (Agent 1's
    classification itself is not changed).
    """
    if agreement_type == "service" and _RENTAL_HINT.search(
            unicodedata.normalize("NFC", "\n".join(clause_texts))):
        return "rental"
    return agreement_type


def checklist_for(agreement_type: str) -> list[str]:
    """Items of a checklist key (see checklist_key)."""
    return [item for item, *_ in CHECKLIST.get(agreement_type, [])]


def _entry(agreement_type: str, item: str):
    for entry in CHECKLIST.get(agreement_type, []):
        if entry[0] == item:
            return entry
    return None


def clearly_present(agreement_type: str, item: str, clause_texts: list[str]) -> bool:
    """Keyword double-check: True when the agreement clearly has the item."""
    entry = _entry(agreement_type, item)
    if entry is None:
        return False
    text = unicodedata.normalize("NFC", "\n".join(clause_texts))
    return all(re.search(p, text, re.IGNORECASE) for p in entry[1])


def missing_item_topic(agreement_type: str, item: str) -> set[str]:
    entry = _entry(agreement_type, item)
    if entry and entry[2]:
        return {entry[2]}
    return topics_in(item)


def is_payment_item(agreement_type: str, item: str) -> bool:
    entry = _entry(agreement_type, item)
    return bool(entry and entry[3])


def shared_topics(groups: list[set[str]], all_clause_topics: list[set[str]]) -> set[str]:
    """
    Topics every clause of a group shares, ignoring a subject topic that
    runs through most of the agreement (e.g. "vehicle" in a vehicle
    rental), which says nothing about two clauses covering the same matter.
    """
    if not groups:
        return set()
    common = set.intersection(*groups)
    n = len(all_clause_topics)
    if n >= 3:
        # Only subject-of-the-agreement topics (vehicle, arbitration,
        # agency) can be pervasive; a matter like notice is never ignored
        pervasive = {t for t in set().union(*all_clause_topics) & DOMAIN_TOPICS
                     if sum(t in topics for topics in all_clause_topics) > n / 2}
        common -= pervasive
    return common


def has_money_terms(clause_texts: list[str]) -> bool:
    return bool(re.search(_MONEY, "\n".join(clause_texts), re.IGNORECASE))
