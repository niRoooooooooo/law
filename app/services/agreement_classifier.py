"""
Phase F2.1: source-grounded agreement-type classification.

Qwen's agreement type depended on the form's type hint: the same
vehicle-rental agreement came back as `service` with the hint
"service" but `unknown` with the default hint "house_rent", because a
vehicle rental is not one of the supported types and the model had
no rule for it. This module decides the type from the document's own
words, using only the existing supported types:

  1. The document title (a short line naming the agreement) wins
     when it points to exactly one type.
  2. Otherwise Qwen's answer is kept when it is not `unknown`.
  3. Otherwise body keywords decide, only with a clear margin.
  4. Otherwise `unknown` (uncertainty is preserved).

Vehicle / equipment rental or hire is a `service` arrangement: the
owner provides the vehicle (and usually its driver and upkeep) for a
fee; it is never `house_rent`, which is limited to premises.

Deterministic. Returns a short basis string; never logs document text.
"""

import re

SUPPORTED_TYPES = ("house_rent", "employment", "service")

# Title lines: short lines near the top that name the agreement
_TITLE_WORD = re.compile(r"\b(agreement|contract|deed)\b", re.IGNORECASE)
_TITLE_MAX_WORDS = 10
_TITLE_SEARCH_LINES = 15

_TITLE_RULES = {
    "service": re.compile(
        r"\b(car|cars|vehicle|vehicles|motor|microbus|bus|truck|van|"
        r"transport|equipment|service|services|consultancy|maintenance)\b",
        re.IGNORECASE,
    ),
    "house_rent": re.compile(
        r"\b(house|flat|apartment|tenancy|residential|premises|shop|"
        r"room)\b",
        re.IGNORECASE,
    ),
    "employment": re.compile(
        r"\b(employment|appointment|job)\b",
        re.IGNORECASE,
    ),
}

_BODY_RULES = {
    "service": re.compile(
        r"\b(vehicles?|cars?|drivers?|chassis|engine number|fuel|"
        r"registration number|service provider|deliverables?|invoices?)\b",
        re.IGNORECASE,
    ),
    "house_rent": re.compile(
        r"\b(tenants?|lessees?|landlords?|lessors?|premises|flat|"
        r"apartment|tenancy)\b",
        re.IGNORECASE,
    ),
    "employment": re.compile(
        r"\b(employer|employee|salary|probation|working hours)\b",
        re.IGNORECASE,
    ),
}
_BODY_MIN_HITS = 4
_BODY_MARGIN = 2.0


def _title_lines(text: str) -> list[str]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return [
        line for line in lines[:_TITLE_SEARCH_LINES]
        if _TITLE_WORD.search(line) and len(line.split()) <= _TITLE_MAX_WORDS
    ]


def title_type(text: str) -> str | None:
    """Type named by the document title, or None if absent/ambiguous."""
    for line in _title_lines(text):
        found = {t for t, rule in _TITLE_RULES.items() if rule.search(line)}
        if len(found) == 1:
            return found.pop()
        if found:
            return None   # e.g. "House and car rent agreement"
    return None


def body_type(text: str) -> str | None:
    """Type with clearly more distinctive body words than any other."""
    hits = {t: len(rule.findall(text)) for t, rule in _BODY_RULES.items()}
    ranked = sorted(hits.items(), key=lambda item: -item[1])
    (best, best_hits), (_, second_hits) = ranked[0], ranked[1]
    if best_hits >= _BODY_MIN_HITS and best_hits >= _BODY_MARGIN * second_hits:
        return best
    return None


def classify_agreement(text: str, model_type: str) -> tuple[str, str]:
    """(agreement_type, basis). `model_type` is Qwen's answer."""
    titled = title_type(text)
    if titled:
        return titled, "document title"

    if model_type in SUPPORTED_TYPES:
        return model_type, "model"

    bodied = body_type(text)
    if bodied:
        return bodied, "document wording"

    return "unknown", "not established"
