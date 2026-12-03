"""
Role mapping for Agent 2: how does the agreement itself name the user?

The user picks a role ("Tenant") or "I am <party name>" on the intake
page. Agent 1's party names rarely match the labels the clauses use
("the first party", "the Lessee", "দ্বিতীয় পক্ষ"), so the model can
misread which side it is reviewing for. This module finds the label next
to the party's name in the agreement text (or the role word used in the
clauses) and builds one explicit line for Agent 2:

  You are reviewing for <name>, called '<label>' in this agreement. The
  other side is <other name>, called '<other label>'. ...

When no label can be found, the intake page asks for it (a second small
dropdown). Agent 1 is not changed.
"""

import re
import unicodedata

# Position labels (strongest evidence)
_POSITION = re.compile(
    r"\b(first|second|third)\s+party\b|\bparty\s+(?:no\.?\s*)?([AB12])\b|"
    r"(প্রথম|দ্বিতীয়|তৃতীয়)\s*পক্ষ",
    re.IGNORECASE,
)
# Role words count as a label only when DEFINED as one: in brackets or
# quotes, or after "hereinafter called / referred to as"
_ROLE_WORDS = (r"tenant|landlord|owner|lessor|lessee|employer|employee|worker|"
               r"client|customer|service provider|contractor|renter|hirer|"
               r"বাড়িওয়ালা|ভাড়াটিয়া|ভাড়াটে|মালিক|নিয়োগকর্তা|শ্রমিক|গ্রাহক")
_DEFINED_ROLE = re.compile(
    r"[(\"“'‘]\s*(?:the\s+)?(" + _ROLE_WORDS + r")\s*[)\"”'’]|"
    r"(?:hereinafter|herein after)\s+(?:called|referred\s+to\s+as)\s+(?:the\s+)?[\"“']?(" +
    _ROLE_WORDS + r")",
    re.IGNORECASE,
)
_BN_POSITION = {"প্রথম": "প্রথম পক্ষ (First Party)", "দ্বিতীয়": "দ্বিতীয় পক্ষ (Second Party)",
                "তৃতীয়": "তৃতীয় পক্ষ (Third Party)"}
_HONORIFIC = re.compile(r"^(?:mr|mrs|ms|miss|dr|md|mohammad|জনাব|মোঃ|মোছাঃ|বেগম)\.?\s+",
                        re.IGNORECASE)

# Role words for each choice in the role dropdown (EN + BN)
ROLE_WORDS = {
    "tenant": (r"tenant|lessee|renter|ভাড়াটিয়া|ভাড়াটে", r"landlord|owner|lessor|বাড়িওয়ালা|মালিক"),
    "landlord": (r"landlord|owner|lessor|বাড়িওয়ালা|মালিক", r"tenant|lessee|renter|ভাড়াটিয়া|ভাড়াটে"),
    "employee": (r"employee|worker|শ্রমিক|কর্মচারী", r"employer|company|নিয়োগকর্তা|মালিক"),
    "employer": (r"employer|company|নিয়োগকর্তা|মালিক", r"employee|worker|শ্রমিক|কর্মচারী"),
    "client": (r"client|customer|গ্রাহক", r"service provider|provider|contractor|সেবাদাতা"),
    "service_provider": (r"service provider|provider|contractor|সেবাদাতা", r"client|customer|গ্রাহক"),
}

FALLBACK_LABELS = ("First Party", "Second Party")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


# Where the name ends in Agent 1's party text (relation, address, ID,
# age ...). English words need word boundaries; Bangla ones do not.
_NAME_END_EN = (r"son of|daughter of|wife of|husband of|s\s*/\s*o|d\s*/\s*o|w\s*/\s*o|"
                r"c\s*/\s*o|father|mother|address|residing|resident of|of village|vill|"
                r"nid|national id|age|owner of|proprietor of")
_NAME_END = re.compile(
    r"\b(?:" + _NAME_END_EN + r")\b|[,(;:]|"
    r"পিতা|মাতা|স্বামী|স্ত্রী|ঠিকানা|সাং|গ্রাম|জাতীয় পরিচয়পত্র|বয়স|আইডি",
    re.IGNORECASE)
_DISPLAY_HONORIFIC = re.compile(
    r"^(?:mr|mrs|ms|miss|dr|md|mohammad|জনাব|মোঃ|মোছাঃ|বেগম|শ্রী|শ্রীমতী)\.?\s+",
    re.IGNORECASE)
MAX_NAME_WORDS = 6


def short_party_name(party: str) -> str:
    """
    The party's name without relations, address, ID or age:
    'Makhan Lal Roy, son of …, address …' -> 'Makhan Lal Roy',
    'Mr. Alpha Bravo S/O Charlie, Vill …' -> 'Mr. Alpha Bravo',
    'মাখন লাল রায়, পিতা: …' -> 'মাখন লাল রায়'.
    The honorific is kept for display (ignored for matching); at most
    six words. Agent 1's text itself is never changed.
    """
    text = " ".join(_nfc(party).split())
    honorific = _DISPLAY_HONORIFIC.match(text)
    lead = honorific.group(0) if honorific else ""
    body = text[len(lead):]
    cut = _NAME_END.search(body)
    if cut:
        body = body[:cut.start()]
    words = body.strip(" -–—").split()[:MAX_NAME_WORDS]
    if not words:                                 # nothing before the cut
        words = text.split()[:MAX_NAME_WORDS]
        lead = ""
    return (lead + " ".join(words)).strip()[:80]


def short_name(party: str) -> str:
    """Kept for existing callers: same as short_party_name."""
    return short_party_name(party)


def _name_pattern(party: str, full: bool = False):
    """Matches the party's name in the agreement text: the short name by
    default, the first words of Agent 1's full text when `full`."""
    source = " ".join(_nfc(party).split()) if full else short_party_name(party)
    words = _HONORIFIC.sub("", source).replace(".", " ").replace(",", " ").split()[:4]
    if not words:
        return None
    return re.compile(r"[\s.,]+".join(re.escape(w) for w in words), re.IGNORECASE)


def _format_label(match: re.Match) -> str:
    if match.group(1):
        return f"{match.group(1).capitalize()} Party"
    if match.group(2):
        return f"Party {match.group(2).upper()}"
    return _BN_POSITION.get(match.group(3), match.group(0))


def _label_in(window: str) -> str | None:
    position = _POSITION.search(window)
    defined = _DEFINED_ROLE.search(window)
    if position and (not defined or position.start() <= defined.start() + 40):
        return _format_label(position)
    if defined:
        word = defined.group(1) or defined.group(2)
        return word if not word.isascii() else word.title()
    return None


def label_for_party(party: str, others: list[str], text: str) -> str | None:
    """The label the agreement gives this party, found next to its name."""
    text = _nfc(text)
    pattern = _name_pattern(party)
    match = pattern.search(text) if pattern else None
    if match is None:                       # short name first, then full text
        pattern = _name_pattern(party, full=True)
        match = pattern.search(text) if pattern else None
    if match is None:
        return None
    # After the name, up to where another party's name starts
    end = min(len(text), match.end() + 500)
    for other in others:
        other_pattern = _name_pattern(other)
        hit = other_pattern.search(text, match.end()) if other_pattern else None
        if hit and hit.start() < end:
            end = hit.start()
    after = _label_in(text[match.end():end])
    if after:
        return after
    # A role word that is part of the name itself ("শ্রমিক কাল্পনিক বেগম")
    lead = re.match(r"(?:the\s+)?(" + _ROLE_WORDS + r")\b", short_name(party), re.IGNORECASE)
    if lead is None:
        lead = re.match(r"(" + _ROLE_WORDS + r")", short_name(party), re.IGNORECASE)
    if lead:
        word = lead.group(1)
        return word.title() if word.isascii() else word
    # "First Party: <name>" style (label just before the name), never
    # reaching back into another party's name and label
    start = max(0, match.start() - 60)
    for other in others:
        other_pattern = _name_pattern(other)
        for hit in (other_pattern.finditer(text, 0, match.start()) if other_pattern else []):
            start = max(start, hit.end())
        for label in _DEFINED_ROLE.finditer(text, start, match.start()):
            start = max(start, label.end())
    before = text[start:match.start()]
    labels = list(_POSITION.finditer(before)) or list(_DEFINED_ROLE.finditer(before))
    if labels:
        last = labels[-1]
        if last.re is _POSITION:
            return _format_label(last)
        word = last.group(1) or last.group(2)
        return word.title() if word.isascii() else word
    # A bare role word directly before the name, honorific allowed
    # ("বাড়িওয়ালা জনাব কাল্পনিক রহমান", "the Landlord Mr. X")
    bare = _BARE_ROLE_BEFORE.search(before)
    if bare:
        word = bare.group(1)
        return word.title() if word.isascii() else word
    return None


_BARE_ROLE_BEFORE = re.compile(
    r"(?:^|[\s(,])(?:the\s+)?(" + _ROLE_WORDS + r")\s*[:\-–]?\s*"
    r"(?:(?:mr|mrs|ms|miss|dr|md|জনাব|মোঃ|মোছাঃ|শ্রী|শ্রীমতী)\.?\s*)?$",
    re.IGNORECASE)


def labels_in_text(text: str) -> list[str]:
    """Every party label used in the agreement (for the second dropdown)."""
    text = _nfc(text)
    found = []
    for match in _POSITION.finditer(text):
        label = _format_label(match)
        if label not in found:
            found.append(label)
    for match in _DEFINED_ROLE.finditer(text):
        word = match.group(1) or match.group(2)
        label = word.title() if word.isascii() else word
        if label not in found:
            found.append(label)
    return found


def _role_word_in(pattern: str, text: str) -> str | None:
    match = re.search(r"\b(?:" + pattern + r")\b" if pattern.isascii() else pattern,
                      _nfc(text), re.IGNORECASE)
    if match is None:
        # Bangla words have no \b boundaries
        match = re.search(pattern, _nfc(text), re.IGNORECASE)
    if match is None:
        return None
    word = match.group(0)
    return word.title() if word.isascii() else word


def role_context(choice: str, agreement_type: str, parties: list[str], text: str,
                 chosen_label: str | None = None) -> dict:
    """
    Who the user is in the agreement. `choice` is a role key ("tenant")
    or "party-<n>". Returns name / label / other_name / other_label and
    `label_found` (False when the intake page must ask for the label).
    """
    names = [short_name(p) for p in parties]
    context = {"name": None, "label": None, "other_name": None,
               "other_label": None, "label_found": False}
    if choice.startswith("party-"):
        index = int(choice.split("-", 1)[1])
        if index >= len(parties):
            return context
        others = [p for i, p in enumerate(parties) if i != index]
        context["name"] = names[index]
        context["label"] = label_for_party(parties[index], others, text)
        if others:
            context["other_name"] = short_name(others[0])
            context["other_label"] = label_for_party(others[0], [parties[index]], text)
    elif choice in ROLE_WORDS:
        mine, theirs = ROLE_WORDS[choice]
        context["label"] = _role_word_in(mine, text)
        context["other_label"] = _role_word_in(theirs, text)
        # Which named party carries that label, if the text says so
        for i, party in enumerate(parties):
            label = label_for_party(party, [p for j, p in enumerate(parties) if j != i], text)
            if label and context["label"] and label.lower() == context["label"].lower():
                context["name"] = names[i]
            elif label and context["other_label"] and label.lower() == context["other_label"].lower():
                context["other_name"] = names[i]
    context["label_found"] = bool(context["label"])
    if chosen_label and not context["label"]:
        context["label"] = chosen_label
    if context["label"] and not context["other_label"]:
        pair = {"First Party": "Second Party", "Second Party": "First Party",
                "Party A": "Party B", "Party B": "Party A"}
        context["other_label"] = pair.get(context["label"])
    return context


def role_note(context: dict) -> str | None:
    """The explicit line given to Agent 2 and the agreement check."""
    if not context.get("label"):
        return None
    you = context.get("name") or "the user"
    note = f"You are reviewing for {you}, called '{context['label']}' in this agreement."
    if context.get("other_label") or context.get("other_name"):
        other = context.get("other_name") or "the other party"
        note += f" The other side is {other}"
        note += (f", called '{context['other_label']}'." if context.get("other_label") else ".")
    note += " A clause that limits YOUR duties or protects YOU is GREEN for you."
    return note


# ------------------------------------------
# Who must act in a clause (duty_on)
# ------------------------------------------

_DUTY_VERB_EN = (r"(?:has to|have to|must|shall|will|is responsible|are responsible|"
                 r"agrees? to|is liable|are liable|is required to|is obliged to|should)")
# "will not be responsible" removes a duty; "shall not / must not" is still one
_NO_DUTY = re.compile(
    r"^\s*(?:will|is|are)\s+not\b|"
    # A power or right over the user is not a duty ("shall have the right
    # to evict", "will be entitled to keep")
    r"^\s*\w+\s+(?:have|has)\s+(?:the\s+)?(?:right|power|option|discretion)\b|"
    r"^\s*\w+\s+(?:be\s+)?(?:entitled|allowed|permitted|free)\b",
    re.IGNORECASE)
_DUTY_VERB_BN = r"(?:করিতে হইবে|করতে হবে|দিতে হবে|বাধ্য|দায়ী|দিবেন|করবেন|করিবেন)"
_MUTUAL = re.compile(r"either party|both parties|each party|any party|each of the parties|"
                     r"উভয় পক্ষ|যেকোনো পক্ষ|প্রত্যেক পক্ষ", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.!?।;])\s+")


def _subject_duty(sentence: str, names: list[str]) -> bool:
    """True when one of `names` is the subject of a duty verb in the sentence."""
    for name in names:
        if not name:
            continue
        words = _HONORIFIC.sub("", name).replace(".", " ").split()
        if not words:
            continue
        who = r"(?:the\s+)?" + r"[\s.]+".join(re.escape(w) for w in words[:4])
        for match in re.finditer(who + r"\s+(" + _DUTY_VERB_EN + r")", sentence,
                                 re.IGNORECASE):
            rest = sentence[match.start(1):]
            if not _NO_DUTY.search(rest):
                return True
        # Bangla: verb at the end, after the subject (not when negated: "… না")
        if re.search(who + r"[^।.]{0,80}?" + _DUTY_VERB_BN + r"(?!\s*না)", sentence,
                     re.IGNORECASE) and \
                not re.search(who, sentence, re.IGNORECASE).group(0).isascii():
            return True
    return False


def duty_on(clause_text: str, context: dict | None) -> str:
    """
    "you", "other side", "both" or "unclear": who the clause puts the duty
    on, from the labels / names found by role_context. Only clear
    subject + duty-verb patterns count; anything else is "unclear".
    """
    if not context or not context.get("label"):
        return "unclear"
    mine = [context.get("label"), context.get("name")]
    theirs = [context.get("other_label"), context.get("other_name")]
    found = set()
    for sentence in _SENTENCES.split(_nfc(clause_text)):
        if _MUTUAL.search(sentence):
            found.add("both")
            continue
        if _subject_duty(sentence, mine):
            found.add("you")
        if _subject_duty(sentence, theirs):
            found.add("other side")
    if "both" in found or {"you", "other side"} <= found:
        return "both"
    if found:
        return found.pop()
    return "unclear"
