"""
Agreement types shown on the chooser, and the OPTIONAL conditions of each
type (the ones a user can switch on or off in the form; every condition
can still be removed, edited or moved in the preview).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AgreementType:
    key: str
    name: str
    title: str                      # printed title of the agreement
    description: str
    icon: str                       # id in partials/icons.html
    filename: str                   # PDF download name
    # Optional conditions: id -> label shown in the form
    optional: dict[str, str] = field(default_factory=dict)
    # Conditions group heading in the form ("Conditions" section help)
    first_party_label: str = "First Party"
    second_party_label: str = "Second Party"


TYPES: dict[str, AgreementType] = {
    "house_rent": AgreementType(
        key="house_rent",
        name="House rent",
        title="HOUSE RENT AGREEMENT",
        description="Rent a flat, apartment or house: rent, advance, utilities and notice.",
        icon="i-landmark",
        filename="house-rent-agreement.pdf",
        first_party_label="First Party (Owner / Lessor)",
        second_party_label="Second Party (Tenant / Lessee)",
        optional={
            "receipt": "Owner gives a signed receipt for every rent payment",
            "subletting": "No subletting without the owner's written consent",
            "bylaws": "Tenant follows the local authority's bye-laws and rules",
            "alterations": "No additions or alterations without written consent",
            "cleanliness": "Tenant keeps the premises clean and avoids nuisance",
            "minor_repairs": "Tenant pays for day to day minor repairs",
            "major_repairs": "Owner is responsible for major and structural repairs",
            "hazardous": "No dangerous or inflammable articles kept in the premises",
        },
    ),
    "vehicle_rental": AgreementType(
        key="vehicle_rental",
        name="Vehicle rental",
        title="MONTHLY CAR RENT AGREEMENT",
        description="Monthly rent of one or more cars: vehicle details, rent chart and service terms.",
        icon="i-clock",
        filename="monthly-car-rent-agreement.pdf",
        first_party_label="First Party",
        second_party_label="Second Party",
        optional={
            "driver": "Owner informs the renter when the driver changes",
            "accident": "Renter is not responsible for accidents or damage",
            "replacement": "Owner provides a replacement when a vehicle is unavailable",
        },
    ),
    "employment": AgreementType(
        key="employment",
        name="Employment",
        title="EMPLOYMENT AGREEMENT",
        description="Hire an employee: position, salary, working hours, leave and notice.",
        icon="i-user",
        filename="employment-agreement.pdf",
        first_party_label="First Party (Employer)",
        second_party_label="Second Party (Employee)",
        optional={
            "rules": "Employee follows the employer's written rules and policies",
            "settlement": "Dues are paid and property returned when employment ends",
        },
    ),
    "service": AgreementType(
        key="service",
        name="Service / freelance",
        title="SERVICE AGREEMENT",
        description="Engage a freelancer or service provider: scope, deliverables, milestones.",
        icon="i-file",
        filename="service-agreement.pdf",
        first_party_label="First Party (Client)",
        second_party_label="Second Party (Service Provider)",
        optional={
            "revisions": "Number of revisions included in the fee",
            "acceptance": "Acceptance period for each deliverable",
            "disputes": "Disputes are first settled by discussion",
        },
    ),
}


def get_type(key: str) -> AgreementType | None:
    return TYPES.get(key)
