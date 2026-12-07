"""
Form data -> finished document (title + flat list of blocks).

    validate_form()    raw form dict -> validated Pydantic model
    fresh_conditions() default conditions for a form, merged with edits
    assemble()         blocks with conditions numbered, tables and
                       witnesses filled in; ready for HTML and PDF
"""

from app.drafting import formatting as fmt
from app.drafting.catalog import TYPES
from app.drafting.document import (
    default_conditions,
    merge_conditions,
    parse_markup,
    render_template_text,
)
from app.drafting.schemas import FORM_MODELS


def validate_form(agreement_type: str, data: dict):
    """Raises pydantic.ValidationError."""
    return FORM_MODELS[agreement_type].model_validate(data)


# ------------------------------------------
# Vehicle rent chart
# ------------------------------------------

def _starting_fuel(v) -> str | None:
    amount, litres = v.starting_fuel_amount, v.starting_fuel_litres
    if amount is None and litres is None:
        return None
    litre_text = f"{fmt.format_number(litres, decimals=False)} LITER" if litres is not None else ""
    if amount is None:
        return litre_text
    text = fmt.chart_money(amount)
    return f"{text} ({litre_text})" if litre_text else text


_CHART_ROWS = (
    ("Monthly Rent", lambda v: v.monthly_rent and fmt.chart_money(v.monthly_rent)),
    ("CNG Per KM", lambda v: v.cng_per_km and fmt.chart_money(v.cng_per_km)),
    ("Octane Per KM", lambda v: v.octane_per_km and fmt.chart_money(v.octane_per_km)),
    ("Starting Fuel", _starting_fuel),
    ("Tour allowance", lambda v: v.tour_allowance and fmt.chart_money(v.tour_allowance)),
)


def rent_chart(form) -> dict | None:
    """{'header': [...], 'rows': [[label, cell, ...], ...]} or None if empty."""
    rows = []
    for label, getter in _CHART_ROWS:
        cells = [getter(v) or None for v in form.vehicles]
        if any(cells):
            rows.append([label] + [c or "-" for c in cells])
    if not rows:
        return None
    header = ["Details"] + [v.registration_number for v in form.vehicles]
    return {"header": header, "rows": rows}


def _extra_context(agreement_type: str, form) -> dict:
    if agreement_type != "vehicle_rental":
        return {"tables": {}}
    chart = rent_chart(form)
    fuel_rates = any(v.cng_per_km or v.octane_per_km for v in form.vehicles)
    return {"tables": {"rent_chart": chart} if chart else {}, "fuel_in_chart": fuel_rates}


def _render(agreement_type: str, form):
    extra = _extra_context(agreement_type, form)
    text = render_template_text(agreement_type, form, extra)
    blocks, parsed = parse_markup(text)
    return blocks, parsed, extra


def fresh_conditions(agreement_type: str, form, stored: list[dict] | None) -> list[dict]:
    _, parsed, _ = _render(agreement_type, form)
    include = dict(form.include)
    defaults = default_conditions(agreement_type, parsed, include)
    return merge_conditions(defaults, stored, include)


def assemble(agreement_type: str, form, conditions: list[dict]) -> dict:
    blocks, _, extra = _render(agreement_type, form)
    out: list[dict] = []
    for block in blocks:
        kind = block["kind"]
        if kind == "conditions":
            number = 0
            for c in conditions:
                if c["group"] != block["group"]:
                    continue
                item = {"kind": "condition", "id": c["id"], "group": c["group"],
                        "text": c["text"], "custom": c.get("custom", False),
                        "optional": c.get("optional", False)}
                if c.get("enabled", True):
                    number += 1
                    item["number"] = number
                else:
                    item["kind"] = "condition_off"
                out.append(item)
            # Empty marker so the preview can add the first condition of a group
            out.append({"kind": "group_end", "group": block["group"]})
        elif kind == "table":
            table = extra["tables"].get(block["name"])
            if table:
                out.append({"kind": "table", **table})
        elif kind == "witnesses":
            names = [form.witnesses.witness_1, form.witnesses.witness_2]
            out.append({"kind": "witnesses", "names": names, "keep": True})
        else:
            out.append(dict(block))
    return {"title": TYPES[agreement_type].title, "blocks": out}
