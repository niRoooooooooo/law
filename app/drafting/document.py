"""
Template engine: fixed Jinja2 text templates -> a list of document blocks.

Template markup (one directive per line; following lines continue the
text of the directive above, joined with a space):

    @title TEXT             centred, bold, underlined title
    @para TEXT              justified paragraph
    @center TEXT            centred bold line ("AND", "Rent Chart")
    @right TEXT             right-aligned line ("(First party)")
    @heading TEXT           section heading ("Conditions of rent:")
    @subheading TEXT        bold line above a numbered list
    @item TEXT              numbered list item (consecutive items = one list)
    @conditions GROUP       place of an editable, numbered condition group
    @condition ID           one default condition of the current group
    @table NAME             table supplied by code (context["tables"][NAME])
    @closing                everything after this is kept on one page
    @sign-left LABEL        signature column; next line = printed name
    @sign-right LABEL
    @witnesses              witness block (names from the form)

Bold text inside a line is wrapped in BOLD_ON / BOLD_OFF control
characters by the `b` filter. User values can never contain control
characters or line breaks (see schemas.clean_text), so they cannot inject
directives or markers.
"""

import re
import secrets
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup, escape

from app.drafting import formatting as fmt
from app.drafting.catalog import TYPES

BOLD_ON = "\x01"
BOLD_OFF = "\x02"

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

_TEXT_KINDS = {"title", "para", "center", "right", "heading", "subheading", "item"}
_ARG_KINDS = {"conditions", "condition", "table", "closing", "sign-left",
              "sign-right", "witnesses"}

MAX_CONDITION_CHARS = 2000
CUSTOM_PREFIX = "custom-"
_CUSTOM_ID = re.compile(r"^custom-[0-9a-f]{8}$")


# ------------------------------------------
# Filters used by the templates
# ------------------------------------------

def bold(value) -> str:
    text = str(value)
    return f"{BOLD_ON}{text}{BOLD_OFF}" if text else ""


def plain(text: str) -> str:
    """Text without bold markers (for editing and AI input)."""
    return text.replace(BOLD_ON, "").replace(BOLD_OFF, "")


def person_name(party) -> str:
    title = getattr(party, "title", "")
    return f"{title} {party.full_name}".strip()


def party_text(party) -> str:
    """Printed description of a party: only filled fields appear."""
    parts = [bold(person_name(party))]
    if party.relation and party.relative_name:
        parts[0] += f" {party.relation} {party.relative_name}"
    if party.business_name:
        parts[0] += f" owner of {bold(party.business_name)}"
    if party.nid:
        parts.append(f"National ID: {party.nid}")
    parts.append(f"Address- {_no_end_dot(party.address)}")
    if party.trade_licence:
        parts.append(f"Trade Licence No: {party.trade_licence}")
    if party.mobile:
        parts.append(f"Mobile No: {party.mobile}")
    return ", ".join(parts)


def employer_text(employer) -> str:
    rep = f"{employer.representative_title} {employer.representative_name}".strip()
    parts = [bold(employer.company_name), f"Address- {_no_end_dot(employer.address)}"]
    if employer.trade_licence:
        parts.append(f"Trade Licence No: {employer.trade_licence}")
    text = ", ".join(parts)
    return f"{text}, represented by its {employer.representative_designation}, {bold(rep)}"


def _no_end_dot(value: str) -> str:
    return str(value).rstrip().rstrip(".").rstrip()


def months(n: int) -> str:
    return f"{fmt.count_words(n)} {'month' if n == 1 else 'months'}"


def days(n: int) -> str:
    return f"{fmt.count_words(n)} {'day' if n == 1 else 'days'}"


def lettered(items) -> str:
    """'(a) first; (b) second' from strings or ListItem models."""
    texts = [_no_end_dot(getattr(i, "text", i)) for i in items]
    return "; ".join(f"({chr(97 + n)}) {t}" for n, t in enumerate(texts))


def _environment() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=False,          # plain text; escaped when rendered to HTML/PDF
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    env.filters.update(
        b=bold,
        money=fmt.money,
        chart_money=fmt.chart_money,
        words=fmt.amount_in_words,
        date_long=fmt.date_long,
        date_short=fmt.date_short,
        ordinal_day=fmt.ordinal_day,
        count_words=fmt.count_words,
        months=months,
        days=days,
        party=party_text,
        name=person_name,
        employer=employer_text,
        nodot=_no_end_dot,
        lettered=lettered,
    )
    return env


_ENV = _environment()


# ------------------------------------------
# Template rendering and parsing
# ------------------------------------------

class TemplateError(RuntimeError):
    pass


def render_template_text(agreement_type: str, form, extra: dict | None = None) -> str:
    template = _ENV.get_template(f"{agreement_type}.txt")
    context = {"f": form, "tables": {}}
    context.update(extra or {})
    return template.render(**context)


def parse_markup(text: str) -> tuple[list[dict], list[dict]]:
    """
    Markup -> (blocks, default conditions).

    Condition blocks are not in `blocks`: a {'kind': 'conditions',
    'group': g} placeholder marks where the group is printed.
    """
    blocks: list[dict] = []
    conditions: list[dict] = []
    current: dict | None = None
    group: str | None = None
    closing = False

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("@"):
            kind, _, rest = line[1:].partition(" ")
            rest = rest.strip()
            if kind not in _TEXT_KINDS and kind not in _ARG_KINDS:
                raise TemplateError(f"Unknown directive @{kind}")
            if kind != "condition":
                group = None if kind != "conditions" else group
            if kind == "closing":
                closing = True
                current = None
                continue
            if kind == "conditions":
                group = rest
                current = {"kind": "conditions", "group": rest}
            elif kind == "condition":
                if group is None:
                    raise TemplateError("@condition outside a @conditions group")
                current = {"id": rest, "group": group, "text": ""}
                conditions.append(current)
                continue
            elif kind in _TEXT_KINDS:
                current = {"kind": kind, "text": rest}
            elif kind in ("sign-left", "sign-right"):
                current = {"kind": kind, "label": rest, "text": ""}
            elif kind == "table":
                current = {"kind": "table", "name": rest}
            else:   # witnesses
                current = {"kind": kind}
            if closing:
                current["keep"] = True
            blocks.append(current)
        else:
            if current is None:
                raise TemplateError("Text outside a directive")
            current["text"] = f"{current.get('text', '')} {line}".strip()

    return _group_blocks(blocks), conditions


def _group_blocks(blocks: list[dict]) -> list[dict]:
    """Consecutive @item lines -> one list; sign-left/right -> one block."""
    result: list[dict] = []
    for block in blocks:
        kind = block["kind"]
        if kind == "item":
            if result and result[-1]["kind"] == "list" and result[-1].get("_open"):
                result[-1]["items"].append(block["text"])
            else:
                result.append({"kind": "list", "items": [block["text"]], "_open": True,
                               **({"keep": True} if block.get("keep") else {})})
            continue
        if kind in ("sign-left", "sign-right"):
            side = "left" if kind == "sign-left" else "right"
            if not (result and result[-1]["kind"] == "signatures"):
                result.append({"kind": "signatures", "keep": True})
            result[-1][side] = {"label": block["label"], "name": block.get("text", "")}
            continue
        if result and result[-1].get("_open"):
            result[-1].pop("_open")
        result.append(block)
    for block in result:
        block.pop("_open", None)
    return result


# ------------------------------------------
# Conditions: defaults merged with the user's edits
# ------------------------------------------

def default_conditions(agreement_type: str, parsed: list[dict], include: dict) -> list[dict]:
    optional = TYPES[agreement_type].optional
    result = []
    for c in parsed:
        is_optional = c["id"] in optional
        result.append({
            "id": c["id"], "group": c["group"], "text": c["text"],
            "optional": is_optional,
            "enabled": bool(include.get(c["id"], True)) if is_optional else True,
            "custom": False, "edited": False,
        })
    return result


def merge_conditions(defaults: list[dict], stored: list[dict] | None,
                     include: dict) -> list[dict]:
    """
    New default texts (from the latest form data) merged with the saved
    list: the user's order, edits, removals and custom conditions are kept;
    unedited defaults get the new text; new defaults are inserted after
    their predecessor; defaults that no longer apply are dropped. The
    form's switches decide whether optional conditions are included.
    """
    if not stored:
        return defaults

    by_default = {d["id"]: d for d in defaults}
    merged: list[dict] = []
    for c in stored:
        if c.get("custom"):
            merged.append(dict(c))
            continue
        d = by_default.get(c["id"])
        if d is None:
            continue
        item = dict(d)
        item["enabled"] = c.get("enabled", True)
        if c.get("edited"):
            item["text"] = c["text"]
            item["edited"] = True
        merged.append(item)

    present = {c["id"] for c in merged}
    for index, d in enumerate(defaults):
        if d["id"] in present:
            continue
        position = 0
        for previous in reversed(defaults[:index]):
            ids = [c["id"] for c in merged]
            if previous["id"] in ids:
                position = ids.index(previous["id"]) + 1
                break
        else:
            same_group = [i for i, c in enumerate(merged) if c["group"] == d["group"]]
            position = same_group[0] if same_group else len(merged)
        merged.insert(position, dict(d))
        present.add(d["id"])

    for c in merged:
        if c.get("optional") and c["id"] in include:
            c["enabled"] = bool(include[c["id"]])
    return merged


_MONEY = re.compile(r"BDT [0-9][0-9,]*\.[0-9]{2}/- \(BDT [A-Za-z ]+ only\)")


def clean_condition_text(text: str) -> str:
    """User-edited condition text: one line, no markers; money re-bolded."""
    from app.drafting.schemas import clean_text

    value = clean_text(text)[:MAX_CONDITION_CHARS]
    return _MONEY.sub(lambda m: bold(m.group(0)), value)


def new_custom_id() -> str:
    return CUSTOM_PREFIX + secrets.token_hex(4)


def is_custom_id(value: str) -> bool:
    return bool(_CUSTOM_ID.match(value or ""))


# ------------------------------------------
# Inline markup -> HTML / ReportLab
# ------------------------------------------

def runs(text: str) -> list[tuple[str, bool]]:
    """[(text, is_bold), ...]"""
    result, is_bold, buf = [], False, []
    for ch in text:
        if ch in (BOLD_ON, BOLD_OFF):
            if buf:
                result.append(("".join(buf), is_bold))
                buf = []
            is_bold = ch == BOLD_ON
        else:
            buf.append(ch)
    if buf:
        result.append(("".join(buf), is_bold))
    return result


def to_html(text: str) -> Markup:
    parts = []
    for chunk, is_bold in runs(text):
        safe = str(escape(chunk))
        parts.append(f"<strong>{safe}</strong>" if is_bold else safe)
    return Markup("".join(parts))


def to_reportlab(text: str) -> str:
    from xml.sax.saxutils import escape as xml_escape

    parts = []
    for chunk, is_bold in runs(text):
        safe = xml_escape(chunk)
        parts.append(f"<b>{safe}</b>" if is_bold else safe)
    return "".join(parts)
