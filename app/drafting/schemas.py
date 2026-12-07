"""
Form schemas for the four agreement types.

Every user value is cleaned before validation: control characters are
removed and all whitespace (including new lines) is collapsed to single
spaces, so a value can never break the line-based template markup or the
inline bold markers (see app/drafting/document.py).
"""

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

from app.drafting.formatting import MAX_AMOUNT

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")

AGREEMENT_TYPES = ("house_rent", "vehicle_rental", "employment", "service")


# ------------------------------------------
# Cleaning helpers
# ------------------------------------------

def clean_text(value) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    return " ".join(_CONTROL.sub(" ", value).split())


def _required(value: str) -> str:
    if not value:
        raise ValueError("This field is required.")
    return value


def _empty_to_none(value):
    if isinstance(value, str) and not value.strip():
        return None
    return value


def _clean_number(value):
    """'7,000' / ' 7000.50 ' -> Decimal; '' -> None."""
    value = _empty_to_none(value)
    if value is None or isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise ValueError("Enter a valid number.")
    text = str(value).replace(",", "").replace(" ", "")
    try:
        number = Decimal(text)
    except InvalidOperation:
        raise ValueError("Enter a valid number.") from None
    if not number.is_finite():
        raise ValueError("Enter a valid number.")
    return number


def _check_money(value: Decimal | None) -> Decimal | None:
    if value is None:
        return None
    if value < 0:
        raise ValueError("The amount cannot be negative.")
    if value > MAX_AMOUNT:
        raise ValueError("The amount is too large.")
    if value != value.quantize(Decimal("0.01")):
        raise ValueError("Use at most two decimal places (paisa).")
    return value


def _positive(value: Decimal | None) -> Decimal | None:
    if value is not None and value <= 0:
        raise ValueError("The amount must be more than zero.")
    return value


def _check_nid(value: str) -> str:
    if not value:
        return value
    digits = value.replace(" ", "").replace("-", "")
    if not digits.isdigit() or len(digits) not in (10, 13, 17):
        raise ValueError("An NID number has 10, 13 or 17 digits.")
    return digits


_MOBILE = re.compile(r"^\+?[0-9][0-9 -]{6,19}$")


def _check_mobile(value: str) -> str:
    if value and not _MOBILE.match(value):
        raise ValueError("Enter a phone number with digits only (a leading + is allowed).")
    return value


def _text(max_length: int, required: bool):
    validators = [BeforeValidator(clean_text)]
    if required:
        validators.append(AfterValidator(_required))
    return Annotated[str, *validators, Field(max_length=max_length)]


ReqText = _text(200, True)
OptText = _text(200, False)
ReqLong = _text(1000, True)
OptLong = _text(1000, False)

Money = Annotated[Decimal, BeforeValidator(_clean_number),
                  AfterValidator(_check_money), AfterValidator(_positive)]
OptMoney = Annotated[Decimal | None, BeforeValidator(_clean_number),
                     AfterValidator(_check_money), AfterValidator(_positive)]
OptDate = Annotated[date | None, BeforeValidator(_empty_to_none)]
NID = Annotated[str, BeforeValidator(clean_text), AfterValidator(_check_nid)]
Mobile = Annotated[str, BeforeValidator(clean_text), AfterValidator(_check_mobile),
                   Field(max_length=25)]


def _int(minimum: int, maximum: int):
    return Annotated[int, BeforeValidator(_empty_to_none), Field(ge=minimum, le=maximum)]


def _opt_int(minimum: int, maximum: int):
    return Annotated[int | None, BeforeValidator(_empty_to_none),
                     Field(ge=minimum, le=maximum)]


class _Form(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


# ------------------------------------------
# Shared parts
# ------------------------------------------

class Party(_Form):
    title: Literal["Mr.", "Ms.", "Mrs.", ""] = ""
    full_name: ReqText
    relation: Literal["son of", "daughter of", "wife of", ""] = ""
    relative_name: OptText = ""
    nid: NID = ""
    address: ReqLong
    mobile: Mobile = ""
    business_name: OptText = ""
    trade_licence: OptText = ""

    @model_validator(mode="after")
    def _relation_pair(self):
        if self.relation and not self.relative_name:
            raise ValueError("relative_name|Enter the relative's name, or choose 'none'.")
        if self.relative_name and not self.relation:
            raise ValueError("relation|Choose the relation (son of / daughter of / wife of).")
        if self.trade_licence and not self.business_name:
            raise ValueError("business_name|Enter the business name for this trade licence.")
        return self


class Employer(_Form):
    company_name: ReqText
    address: ReqLong
    trade_licence: OptText = ""
    representative_title: Literal["Mr.", "Ms.", "Mrs.", ""] = ""
    representative_name: ReqText
    representative_designation: ReqText


class AgreementDetails(_Form):
    agreement_date: date
    place: OptText = ""


class Witnesses(_Form):
    witness_1: OptText = ""
    witness_2: OptText = ""


class ListItem(_Form):
    text: _text(400, True)


class _AgreementForm(_Form):
    details: AgreementDetails
    witnesses: Witnesses = Field(default_factory=Witnesses)
    # Optional condition switches: {condition_id: included}
    include: dict[str, bool] = Field(default_factory=dict)


# ------------------------------------------
# A. House rent
# ------------------------------------------

class HouseProperty(_Form):
    address: ReqLong
    floor: _text(40, True)
    flat_no: _text(40, False) = ""
    term_months: _int(1, 120) = 12
    start_date: date
    extension: Literal["market", "same"] = "market"


class HousePayment(_Form):
    monthly_rent: Money
    due_day: _int(1, 31) = 5
    utilities: Literal["excluded", "included"] = "excluded"
    utilities_charge: Literal["meter", "fixed"] = "meter"
    utilities_fixed_amount: OptMoney = None
    advance_months: _int(0, 12) = 1
    advance_handling: Literal["adjust", "return"] = "adjust"
    advance_return_days: _int(1, 90) = 30

    @model_validator(mode="after")
    def _fixed_amount(self):
        if (self.utilities == "excluded" and self.utilities_charge == "fixed"
                and self.utilities_fixed_amount is None):
            raise ValueError("utilities_fixed_amount|Enter the fixed monthly utility amount.")
        return self


class HouseTerms(_Form):
    notice_months: _int(1, 12) = 1


class HouseRentForm(_AgreementForm):
    first_party: Party
    second_party: Party
    property: HouseProperty
    payment: HousePayment
    terms: HouseTerms = Field(default_factory=HouseTerms)


# ------------------------------------------
# B. Vehicle rental
# ------------------------------------------

FUEL_TYPES = ("Octane", "Petrol", "Diesel", "CNG", "Octane and CNG", "Hybrid", "Electric")


class Vehicle(_Form):
    registration_number: _text(60, True)
    colour: _text(40, True)
    model_year: _int(1950, 2100)
    fuel_type: Literal[FUEL_TYPES]
    brand: _text(60, True)
    engine_number: _text(60, True)
    chassis_number: _text(60, True)
    zone: OptText = ""
    used_by: OptText = ""
    # Rent chart row values (each may be left out)
    monthly_rent: OptMoney = None
    cng_per_km: OptMoney = None
    octane_per_km: OptMoney = None
    starting_fuel_amount: OptMoney = None
    starting_fuel_litres: Annotated[Decimal | None, BeforeValidator(_clean_number),
                                    AfterValidator(_check_money),
                                    AfterValidator(_positive)] = None
    tour_allowance: OptMoney = None


PartySide = Literal["owner", "renter"]


class VehicleTerms(_Form):
    direction: Literal["second_to_first", "first_to_second"] = "second_to_first"
    valid_until: date
    notice_days: _int(1, 365) = 30
    fix_days: _int(1, 90) = 7
    repairs_by: PartySide = "owner"
    fuel_by: PartySide = "renter"
    insurance_by: PartySide = "owner"


class VehiclePayment(_Form):
    method: Literal["bank", "cash", "mobile"] = "bank"
    account_name: OptText = ""
    account_number: _text(40, False) = ""
    routing_number: _text(20, False) = ""
    bank_name: OptText = ""


class VehicleRentalForm(_AgreementForm):
    first_party: Party
    second_party: Party
    vehicles: list[Vehicle] = Field(min_length=1, max_length=6)
    terms: VehicleTerms
    payment: VehiclePayment = Field(default_factory=VehiclePayment)

    @model_validator(mode="after")
    def _dates(self):
        if self.terms.valid_until <= self.details.agreement_date:
            raise ValueError("terms.valid_until|The end date must be after the agreement date.")
        return self


# ------------------------------------------
# C. Employment
# ------------------------------------------

class EmploymentJob(_Form):
    position: ReqText
    department: OptText = ""
    place_of_work: ReqLong
    joining_date: date
    probation_months: _opt_int(1, 12) = None
    working_days: ReqText = "Sunday to Thursday"
    working_hours: ReqText = "9:00 AM to 6:00 PM"
    duties: list[ListItem] = Field(min_length=1, max_length=20)


class EmploymentPayment(_Form):
    monthly_salary: Money
    payment_day: _int(1, 31) = 7
    overtime: Literal["paid", "none"] = "paid"
    overtime_rate: OptMoney = None
    other_benefits: OptLong = ""

    @model_validator(mode="after")
    def _rate(self):
        if self.overtime == "paid" and self.overtime_rate is None:
            raise ValueError("overtime_rate|Enter the overtime rate per hour.")
        return self


class EmploymentTerms(_Form):
    # Entered by the user; no figures are suggested or presented as law
    annual_leave_days: _int(0, 365)
    casual_leave_days: _int(0, 365)
    sick_leave_days: _int(0, 365)
    notice_value: _int(1, 365) = 1
    notice_unit: Literal["months", "days"] = "months"
    confidentiality: bool = True


class EmploymentForm(_AgreementForm):
    first_party: Employer
    second_party: Party
    job: EmploymentJob
    payment: EmploymentPayment
    terms: EmploymentTerms


# ------------------------------------------
# D. Service / freelance
# ------------------------------------------

class ServiceWork(_Form):
    scope: ReqLong
    deliverables: list[ListItem] = Field(min_length=1, max_length=20)
    start_date: date
    deadline: date
    revisions: _int(0, 50) = 2
    acceptance_days: _int(1, 90) = 7

    @model_validator(mode="after")
    def _deadline(self):
        if self.deadline < self.start_date:
            raise ValueError("deadline|The deadline cannot be before the start date.")
        return self


class Milestone(_Form):
    description: ReqText
    amount: Money
    due: date


class ServicePayment(_Form):
    total_fee: Money
    milestones: list[Milestone] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def _sum(self):
        total = sum((m.amount for m in self.milestones), Decimal("0"))
        if total != self.total_fee:
            raise ValueError("milestones|The milestone amounts must add up to the total fee.")
        return self


class ServiceTerms(_Form):
    ownership: Literal["client_after_payment", "provider"] = "client_after_payment"
    confidentiality: bool = True
    termination_days: _int(1, 180) = 15


class ServiceForm(_AgreementForm):
    first_party: Party
    second_party: Party
    work: ServiceWork
    payment: ServicePayment
    terms: ServiceTerms = Field(default_factory=ServiceTerms)


FORM_MODELS: dict[str, type[_AgreementForm]] = {
    "house_rent": HouseRentForm,
    "vehicle_rental": VehicleRentalForm,
    "employment": EmploymentForm,
    "service": ServiceForm,
}


# ------------------------------------------
# Validation errors -> {field path: message}
# ------------------------------------------

_MESSAGES = {
    "missing": "This field is required.",
    "date_from_datetime_parsing": "Enter a valid date.",
    "date_parsing": "Enter a valid date.",
    "date_type": "Enter a valid date.",
    "int_parsing": "Enter a whole number.",
    "int_from_float": "Enter a whole number.",
    "int_type": "Enter a whole number.",
    "decimal_parsing": "Enter a valid number.",
    "decimal_type": "Enter a valid number.",
    "literal_error": "Choose one of the options.",
    "bool_parsing": "Choose yes or no.",
    "model_type": "This section is incomplete.",
    "list_type": "Add at least one entry.",
}


def error_map(exc) -> dict[str, str]:
    """
    Pydantic ValidationError -> {'first_party.full_name': 'message'}.

    Model validators raise 'field|message' so the message is shown under
    the right input of that section.
    """
    errors: dict[str, str] = {}
    for err in exc.errors():
        loc = [str(p) for p in err["loc"]]
        kind = err["type"]
        ctx = err.get("ctx") or {}
        message = err.get("msg", "")
        if err.get("input", 0) in (None, "") and kind not in ("value_error", "missing"):
            message = "This field is required."
        elif kind == "value_error":
            message = str(ctx.get("error", message))
            if "|" in message:
                field_name, message = message.split("|", 1)
                loc = loc + field_name.split(".")
            message = message.removeprefix("Value error, ")
        elif kind == "too_short" and loc and loc[-1] in (
                "vehicles", "duties", "deliverables", "milestones"):
            message = "Add at least one entry."
        elif kind == "too_long" and "max_length" in ctx and kind != "string_too_long":
            message = f"At most {ctx['max_length']} entries."
        elif kind == "string_too_long":
            message = f"Use at most {ctx.get('max_length')} characters."
        elif kind in ("greater_than_equal", "less_than_equal"):
            low = ctx.get("ge")
            high = ctx.get("le")
            message = (f"Enter a number of at least {low}." if low is not None
                       else f"Enter a number no more than {high}.")
        else:
            message = _MESSAGES.get(kind, message)
        errors.setdefault(".".join(loc), message)
    return errors
