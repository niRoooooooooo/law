"""
Guided-form layout for each agreement type: sections, fields, help text,
defaults and repeatable groups. Field names are the dotted paths of the
Pydantic schemas (app/drafting/schemas.py), which do the validation.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from app.drafting.catalog import TYPES
from app.drafting.schemas import FUEL_TYPES


@dataclass
class F:
    name: str
    label: str
    kind: str = "text"      # text textarea int money date select radio check
    required: bool = False
    help: str = ""
    default: Any = ""
    options: list[tuple[str, str]] = field(default_factory=list)
    placeholder: str = ""
    width: int = 6          # Bootstrap columns (of 12)
    min: int | None = None
    max: int | None = None
    show_if: tuple[str, str] | None = None   # (sibling path, value)


@dataclass
class Group:
    name: str
    label: str              # "Vehicle"
    fields: list[F]
    add_label: str
    help: str = ""
    min_items: int = 1


@dataclass
class Section:
    id: str
    title: str
    items: list
    help: str = ""


PARTY = "party"             # shared party fields (rendered by a macro)
EMPLOYER = "employer"
CONDITIONS = "conditions"   # optional condition switches of the type

TITLE_OPTIONS = [("", "none"), ("Mr.", "Mr."), ("Ms.", "Ms."), ("Mrs.", "Mrs.")]
RELATION_OPTIONS = [("", "none"), ("son of", "son of"), ("daughter of", "daughter of"),
                    ("wife of", "wife of")]
SIDE_OPTIONS = [("owner", "Owner of the vehicle"), ("renter", "Party renting the vehicle")]


def party_fields(prefix: str) -> list[F]:
    return [
        F(f"{prefix}.title", "Title", "select", options=TITLE_OPTIONS, width=2),
        F(f"{prefix}.full_name", "Full name", required=True, width=6,
          placeholder="e.g. Rahim Uddin"),
        F(f"{prefix}.relation", "Relation", "select", options=RELATION_OPTIONS, width=4,
          help="Printed as “son of …”. Choose none to leave it out."),
        F(f"{prefix}.relative_name", "Relative's name", width=6,
          show_if=(f"{prefix}.relation", "*")),
        F(f"{prefix}.nid", "NID number", width=6, help="Optional. 10, 13 or 17 digits."),
        F(f"{prefix}.address", "Address", "textarea", required=True, width=12),
        F(f"{prefix}.mobile", "Mobile", width=6, help="Optional."),
        F(f"{prefix}.business_name", "Business name", width=6,
          help="Optional, for a business: printed as “owner of …”."),
        F(f"{prefix}.trade_licence", "Trade licence no.", width=6, help="Optional."),
    ]


def employer_fields(prefix: str) -> list[F]:
    return [
        F(f"{prefix}.company_name", "Company name", required=True, width=6),
        F(f"{prefix}.trade_licence", "Trade licence no.", width=6, help="Optional."),
        F(f"{prefix}.address", "Company address", "textarea", required=True, width=12),
        F(f"{prefix}.representative_title", "Title", "select", options=TITLE_OPTIONS, width=2),
        F(f"{prefix}.representative_name", "Authorised representative", required=True, width=5,
          help="The person who signs for the company."),
        F(f"{prefix}.representative_designation", "Designation", required=True, width=5,
          placeholder="e.g. Managing Director"),
    ]


def _details(extra: list[F] | None = None) -> Section:
    return Section("details", "Agreement details", [
        F("details.agreement_date", "Agreement date", "date", required=True, width=4,
          default=date.today().isoformat()),
        F("details.place", "Place of signing", width=8,
          help="Optional, e.g. the owner's residence or a city."),
        *(extra or []),
    ])


def _parties(agreement_type: str) -> list[Section]:
    info = TYPES[agreement_type]
    first = EMPLOYER if agreement_type == "employment" else PARTY
    return [
        Section("first_party", info.first_party_label, [first]),
        Section("second_party", info.second_party_label, [PARTY]),
    ]


_WITNESSES = Section("witnesses", "Witnesses", [
    F("witnesses.witness_1", "Witness 1 name", width=6),
    F("witnesses.witness_2", "Witness 2 name", width=6),
], help="Optional. Blank lines are printed for any witness left empty.")


def _conditions(extra: list[F]) -> Section:
    return Section("conditions", "Conditions", [*extra, CONDITIONS],
                   help="Optional conditions can be switched off here. In the preview "
                        "you can also edit, remove, reorder and add conditions.")


SECTIONS: dict[str, list[Section]] = {
    "house_rent": [
        _details(),
        *_parties("house_rent"),
        Section("property", "Property and term", [
            F("property.address", "Property address", "textarea", required=True, width=12),
            F("property.floor", "Floor", required=True, width=4, placeholder="e.g. 1st Floor"),
            F("property.flat_no", "Apartment / flat no.", width=4, help="Optional."),
            F("property.term_months", "Term (months)", "int", required=True, default=12,
              min=1, max=120, width=4),
            F("property.start_date", "Start date", "date", required=True, width=4),
            F("property.extension", "Extension", "select", width=8, default="market",
              options=[("market", "By mutual written consent, on the prevailing market rent"),
                       ("same", "By mutual written consent, on the same rent")]),
        ]),
        Section("payment", "Payment", [
            F("payment.monthly_rent", "Monthly rent (BDT)", "money", required=True, width=4),
            F("payment.due_day", "Rent due by day of month", "int", default=5,
              min=1, max=31, width=4),
            F("payment.utilities", "Utilities (electricity, water, gas)", "select", width=4,
              default="excluded", options=[("excluded", "Excluded from rent"),
                                           ("included", "Included in rent")]),
            F("payment.utilities_charge", "How utilities are charged", "select", width=6,
              default="meter", show_if=("payment.utilities", "excluded"),
              options=[("meter", "Proportionate meter consumption"),
                       ("fixed", "Fixed amount per month")]),
            F("payment.utilities_fixed_amount", "Fixed utility amount (BDT)", "money",
              width=6, show_if=("payment.utilities_charge", "fixed")),
            F("payment.advance_months", "Advance rent (months)", "int", default=1,
              min=0, max=12, width=4, help="0 for no advance."),
            F("payment.advance_handling", "Advance rent is", "select", width=4,
              default="adjust", options=[("adjust", "Adjusted against the last rent"),
                                         ("return", "Returned after the tenant leaves")]),
            F("payment.advance_return_days", "Returned within (days)", "int", default=30,
              min=1, max=90, width=4, help="After the tenant leaves."),
        ]),
        _conditions([
            F("terms.notice_months", "Notice period (months, both parties)", "int",
              default=1, min=1, max=12, width=6),
        ]),
        _WITNESSES,
    ],
    "vehicle_rental": [
        _details([
            F("terms.direction", "Direction of the lease", "select", width=6,
              default="second_to_first",
              options=[("second_to_first", "Leased from Second Party to First Party"),
                       ("first_to_second", "Leased from First Party to Second Party")]),
            F("terms.valid_until", "Valid until", "date", required=True, width=6),
        ]),
        *_parties("vehicle_rental"),
        Section("vehicles", "Vehicles and rent chart", [
            Group("vehicles", "Vehicle", [
                F("registration_number", "Registration number", required=True, width=6,
                  placeholder="e.g. Dhaka Metro-Ga-11-1111"),
                F("colour", "Colour", required=True, width=3),
                F("model_year", "Model year", "int", required=True, min=1950, max=2100, width=3),
                F("fuel_type", "Fuel type", "select", required=True, width=4,
                  default="Octane", options=[(f, f) for f in FUEL_TYPES]),
                F("brand", "Brand", required=True, width=4),
                F("engine_number", "Engine number", required=True, width=4),
                F("chassis_number", "Chassis number", required=True, width=6),
                F("zone", "Zone / area of use", width=6, help="Optional."),
                F("used_by", "Used by (company)", width=6, help="Optional."),
                F("monthly_rent", "Monthly rent (BDT)", "money", width=6,
                  help="Rent chart. Any row may be left out."),
                F("cng_per_km", "CNG per km (BDT)", "money", width=4),
                F("octane_per_km", "Octane per km (BDT)", "money", width=4),
                F("tour_allowance", "Tour allowance (BDT)", "money", width=4),
                F("starting_fuel_amount", "Starting fuel (BDT)", "money", width=6),
                F("starting_fuel_litres", "Starting fuel (litres)", "money", width=6),
            ], add_label="Add another vehicle"),
        ]),
        Section("payment", "Payment", [
            F("payment.method", "Payment method", "select", width=6, default="bank",
              options=[("bank", "Bank transfer"), ("cash", "Cash"),
                       ("mobile", "Mobile banking")]),
            F("payment.account_name", "Account name", width=6,
              show_if=("payment.method", "bank"), help="Optional."),
            F("payment.account_number", "Account number", width=4,
              show_if=("payment.method", "bank")),
            F("payment.routing_number", "Routing no.", width=4,
              show_if=("payment.method", "bank")),
            F("payment.bank_name", "Bank name", width=4, show_if=("payment.method", "bank")),
        ]),
        _conditions([
            F("terms.notice_days", "Notice period (days, both parties)", "int", default=30,
              min=1, max=365, width=4),
            F("terms.fix_days", "Days to fix documents / servicing", "int", default=7,
              min=1, max=90, width=4, help="After a written notice, before any action."),
            F("terms.repairs_by", "Repairs paid by", "select", default="owner",
              options=SIDE_OPTIONS, width=4),
            F("terms.fuel_by", "Fuel paid by", "select", default="renter",
              options=SIDE_OPTIONS, width=4),
            F("terms.insurance_by", "Insurance paid by", "select", default="owner",
              options=SIDE_OPTIONS, width=4),
        ]),
        _WITNESSES,
    ],
    "employment": [
        _details(),
        *_parties("employment"),
        Section("job", "Job details", [
            F("job.position", "Position", required=True, width=6),
            F("job.department", "Department", width=6, help="Optional."),
            F("job.place_of_work", "Place of work", required=True, width=12),
            F("job.joining_date", "Joining date", "date", required=True, width=4),
            F("job.probation_months", "Probation (months)", "int", min=1, max=12, width=4,
              help="Optional. Leave empty for no probation."),
            F("job.working_days", "Working days", required=True, width=6,
              default="Sunday to Thursday"),
            F("job.working_hours", "Working hours", required=True, width=6,
              default="9:00 AM to 6:00 PM"),
            Group("job.duties", "Duty", [F("text", "Main duty", required=True, width=12)],
                  add_label="Add another duty"),
        ]),
        Section("payment", "Payment", [
            F("payment.monthly_salary", "Monthly salary (BDT)", "money", required=True, width=6),
            F("payment.payment_day", "Paid by day of the following month", "int", default=7,
              min=1, max=31, width=6),
            F("payment.overtime", "Overtime", "select", width=6, default="paid",
              options=[("paid", "Paid at an hourly rate"), ("none", "Not applicable")]),
            F("payment.overtime_rate", "Overtime rate per hour (BDT)", "money", width=6,
              show_if=("payment.overtime", "paid")),
            F("payment.other_benefits", "Other benefits", "textarea", width=12,
              help="Optional, e.g. festival bonus, transport."),
        ]),
        _conditions([
            F("terms.annual_leave_days", "Annual leave (days per year)", "int", required=True,
              min=0, max=365, width=4, help="Enter the days agreed with the employee."),
            F("terms.casual_leave_days", "Casual leave (days per year)", "int", required=True,
              min=0, max=365, width=4),
            F("terms.sick_leave_days", "Sick leave (days per year)", "int", required=True,
              min=0, max=365, width=4),
            F("terms.notice_value", "Notice period (either side)", "int", default=1,
              min=1, max=365, width=4),
            F("terms.notice_unit", "Unit", "select", default="months", width=4,
              options=[("months", "months"), ("days", "days")]),
            F("terms.confidentiality", "Confidentiality condition", "check", default=True,
              width=4),
        ]),
        _WITNESSES,
    ],
    "service": [
        _details(),
        *_parties("service"),
        Section("work", "Work", [
            F("work.scope", "Scope of work", "textarea", required=True, width=12),
            Group("work.deliverables", "Deliverable",
                  [F("text", "Deliverable", required=True, width=12)],
                  add_label="Add another deliverable"),
            F("work.start_date", "Start date", "date", required=True, width=4),
            F("work.deadline", "Final deadline", "date", required=True, width=4),
            F("work.revisions", "Revisions included", "int", default=2, min=0, max=50, width=4),
            F("work.acceptance_days", "Acceptance period (days)", "int", default=7,
              min=1, max=90, width=4),
        ]),
        Section("payment", "Payment", [
            F("payment.total_fee", "Total fee (BDT)", "money", required=True, width=6),
            Group("payment.milestones", "Milestone", [
                F("description", "Description", required=True, width=6,
                  placeholder="e.g. Advance"),
                F("amount", "Amount (BDT)", "money", required=True, width=3),
                F("due", "Due date", "date", required=True, width=3),
            ], add_label="Add another milestone",
                help="The milestone amounts must add up to the total fee."),
        ]),
        _conditions([
            F("terms.ownership", "Ownership of the final work", "select", width=6,
              default="client_after_payment",
              options=[("client_after_payment", "Client, after full payment"),
                       ("provider", "Service provider keeps ownership")]),
            F("terms.termination_days", "Termination notice (days)", "int", default=15,
              min=1, max=180, width=3),
            F("terms.confidentiality", "Confidentiality condition", "check", default=True,
              width=3),
        ]),
        _WITNESSES,
    ],
}


def get_value(data: dict | None, path: str, default=""):
    value: Any = data or {}
    for part in path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return default
        if value is None:
            return default
    return value
