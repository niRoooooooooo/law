"""
Drafting Agent ("Create agreement") tests.

All data here is FICTIONAL. No real names, NIDs, phone numbers, bank
accounts or licence numbers from the sample agreements are used.
"""

import copy
import json
import os
import re
import subprocess
from decimal import Decimal
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pypdf import PdfReader

from app.config import SecuritySettings
from app.drafting import builder, improve
from app.drafting import formatting as fmt
from app.drafting.document import plain
from app.drafting.pdf import CONTENT_TOP, PAGE_HEIGHT, PAGE_WIDTH, STAMP_SPACE_PT, render_pdf
from app.drafting.schemas import error_map
from app.drafting.storage import DRAFT_TTL_SECONDS, DraftStore
from app.main import create_app
from app.services.analysis_jobs import STORE_TTL_SECONDS

PROJECT = Path(__file__).resolve().parents[1]


# ------------------------------------------
# Fictional data
# ------------------------------------------

OWNER = {"title": "Mr.", "full_name": "Rahim Uddin", "relation": "son of",
         "relative_name": "Karim Uddin", "nid": "1234567890",
         "address": "House 12, Road 3, Fictional Town, Dhaka-1000", "mobile": "01700000000"}
TENANT = {"title": "Ms.", "full_name": "Nasima Akter",
          "address": "House 45, Road 6, Sample Para, Dhaka-1200"}

FORMS = {
    "house_rent": {
        "details": {"agreement_date": "2025-04-01"},
        "first_party": OWNER, "second_party": TENANT,
        "property": {"address": "House 12, Road 3, Fictional Town, Dhaka-1000",
                     "floor": "1st Floor", "start_date": "2025-04-01"},
        "payment": {"monthly_rent": "7000"},
    },
    "vehicle_rental": {
        "details": {"agreement_date": "2025-05-01"},
        "first_party": {"title": "Mr.", "full_name": "Rahim Uddin",
                        "business_name": "Fictional Transport", "trade_licence": "TL-000123",
                        "address": "House 12, Road 3, Fictional Town"},
        "second_party": {"full_name": "Karim Mia", "address": "House 7, Example Nagar"},
        "vehicles": [
            {"registration_number": "Dhaka Metro-Ga-11-1111", "colour": "Silver",
             "model_year": 2015, "fuel_type": "Octane", "brand": "Fictional Motors",
             "engine_number": "ENG-0001", "chassis_number": "CHS-0001",
             "monthly_rent": "50000", "cng_per_km": "9.50"},
            {"registration_number": "Dhaka Metro-Kha-22-2222", "colour": "Grey",
             "model_year": 2012, "fuel_type": "Octane", "brand": "Sample Auto",
             "engine_number": "ENG-0002", "chassis_number": "CHS-0002",
             "monthly_rent": "42000"},
        ],
        "terms": {"valid_until": "2026-01-30"},
        "payment": {"method": "bank", "account_name": "Karim Mia",
                    "bank_name": "Fictional Bank PLC"},
    },
    "employment": {
        "details": {"agreement_date": "2025-05-01"},
        "first_party": {"company_name": "Fictional Tech Ltd", "address": "Plot 5, Example Avenue",
                        "representative_name": "Kamal Hossain",
                        "representative_designation": "Managing Director"},
        "second_party": {"full_name": "Farzana Rahman", "address": "Flat 3B, Sample Para"},
        "job": {"position": "Junior Accountant", "place_of_work": "Head office",
                "joining_date": "2025-05-04", "duties": [{"text": "Keep the daily accounts"}]},
        "payment": {"monthly_salary": "35000", "overtime": "none"},
        "terms": {"annual_leave_days": 14, "casual_leave_days": 0, "sick_leave_days": 10},
    },
    "service": {
        "details": {"agreement_date": "2025-06-01"},
        "first_party": {"full_name": "Rahim Uddin", "address": "House 12, Fictional Town"},
        "second_party": {"full_name": "Nusrat Jahan", "address": "House 8, Sample Para"},
        "work": {"scope": "Build a five-page website", "deliverables": [{"text": "Working website"}],
                 "start_date": "2025-06-05", "deadline": "2025-07-31"},
        "payment": {"total_fee": "150000", "milestones": [
            {"description": "Advance", "amount": "50000", "due": "2025-06-05"},
            {"description": "On delivery", "amount": "100000", "due": "2025-07-31"}]},
    },
}

TITLES = {"house_rent": "HOUSE RENT AGREEMENT", "vehicle_rental": "MONTHLY CAR RENT AGREEMENT",
          "employment": "EMPLOYMENT AGREEMENT", "service": "SERVICE AGREEMENT"}


def build(agreement_type, data=None, extra_conditions=0):
    form = builder.validate_form(agreement_type, data or FORMS[agreement_type])
    conditions = builder.fresh_conditions(agreement_type, form, None)
    for n in range(extra_conditions):
        conditions.insert(-1, {"id": f"custom-{n:08x}", "group": conditions[0]["group"],
                               "text": "That the Tenant/Lessee shall keep the garden and the "
                                       "common stairs tidy and shall inform the Owner/Lessor "
                                       "in writing of any problem in the premises. " * 2,
                               "enabled": True, "optional": False, "custom": True,
                               "edited": True})
    return form, builder.assemble(agreement_type, form, conditions)


def document_text(document) -> str:
    parts = []
    for b in document["blocks"]:
        if b["kind"] == "condition_off":
            continue
        parts.append(b.get("text", ""))
        parts.extend(b.get("items", []))
        for side in ("left", "right"):
            if b.get(side):
                parts.append(b[side]["label"] + " " + b[side]["name"])
        if b["kind"] == "table":
            parts.extend(" ".join(r) for r in [b["header"], *b["rows"]])
    return plain("\n".join(parts))


# ------------------------------------------
# Numbers, money and dates
# ------------------------------------------

@pytest.mark.parametrize("number, words", [
    (7000, "Seven Thousand"),
    (150000, "One Lakh Fifty Thousand"),
    (25000000, "Two Crore Fifty Lakh"),
    (42000, "Forty Two Thousand"),
    (101, "One Hundred One"),
    (12, "Twelve"),
])
def test_number_to_words_bangladeshi_system(number, words):
    assert fmt.number_to_words(number) == words


def test_amount_with_paisa_and_money_format():
    assert fmt.amount_in_words(Decimal("7000.50")) == "Seven Thousand and Fifty Paisa"
    assert fmt.money(7000) == "BDT 7,000.00/- (BDT Seven Thousand only)"
    assert fmt.money(Decimal("7000.50")) == "BDT 7,000.50/- (BDT Seven Thousand and Fifty Paisa only)"
    assert fmt.money(150000) == "BDT 1,50,000.00/- (BDT One Lakh Fifty Thousand only)"
    assert fmt.chart_money(50000) == "50,000 BDT"
    assert fmt.chart_money(Decimal("9.50")) == "9.50 BDT"
    assert fmt.group_digits(25000000) == "2,50,00,000"


@pytest.mark.parametrize("day, text", [
    (1, "01st"), (2, "02nd"), (3, "03rd"), (4, "04th"), (11, "11th"), (12, "12th"),
    (13, "13th"), (21, "21st"), (22, "22nd"), (23, "23rd"), (31, "31st"),
])
def test_ordinal_days(day, text):
    assert fmt.ordinal_day(day) == text


def test_date_formats():
    assert fmt.date_long(date(2025, 4, 1)) == "01st April 2025"
    assert fmt.date_short(date(2025, 4, 1)) == "01-04-2025"
    assert fmt.count_words(12) == "Twelve (12)"
    assert fmt.page_label(2) == "Page/02"


# ------------------------------------------
# Templates
# ------------------------------------------

@pytest.mark.parametrize("agreement_type", list(FORMS))
def test_each_template_renders_without_empty_labels(agreement_type):
    _, document = build(agreement_type)
    text = document_text(document)
    assert document["title"] == TITLES[agreement_type]
    assert document["blocks"][0]["kind"] == "title"
    for bad in ("None", "National ID: ,", "Mobile No: ,", "Mobile No: \n", "owner of ,",
                "Trade Licence No: ,", "  ", " ,", "{{", "{%", "@"):
        assert bad not in text, bad
    assert not re.search(r"(National ID|Mobile No|Trade Licence No):\s*($|,)", text, re.M)
    numbers = [b["number"] for b in document["blocks"] if b["kind"] == "condition"]
    assert numbers and numbers[0] == 1
    kinds = [b["kind"] for b in document["blocks"]]
    assert kinds[-2:] == ["signatures", "witnesses"]


def test_house_rent_wording_and_defaults():
    _, document = build("house_rent")
    text = document_text(document)
    assert "made on this 01st April 2025 by Mr. Rahim Uddin son of Karim Uddin" in text
    assert "BDT 7,000.00/- (BDT Seven Thousand only)" in text
    assert "Twelve (12) months only commencing from 01-04-2025" in text
    assert "mutual written consent" in text and "verbal" not in text
    assert "signed receipt for every rent payment" in text
    assert "major and structural repairs" in text
    assert "within Thirty (30) days after the Tenant/Lessee leaves" in text
    # Only filled fields: no relation, NID or mobile for the tenant
    assert "Ms. Nasima Akter, Address- House 45, Road 6, Sample Para, Dhaka-1200 called" in text
    # Bold markers around money and names
    para = document["blocks"][1]["text"]
    assert "\x01Mr. Rahim Uddin\x02" in para and "\x0101st April 2025\x02" in para
    # No statements about the law, no citations
    assert not re.search(r"\b(Act|section|Ordinance)\b", text)


def test_vehicle_fair_process_and_rent_chart():
    _, document = build("vehicle_rental")
    text = document_text(document)
    assert "has to accept any decision" not in text
    assert "written notice" in text and "Seven (07) days" in text
    assert "repairs and maintenance of the vehicles will be borne by the second party" in text
    assert "fuel will be borne by the first party" in text
    table = next(b for b in document["blocks"] if b["kind"] == "table")
    assert table["header"] == ["Details", "Dhaka Metro-Ga-11-1111", "Dhaka Metro-Kha-22-2222"]
    assert table["rows"][0] == ["Monthly Rent", "50,000 BDT", "42,000 BDT"]
    assert ["CNG Per KM", "9.50 BDT", "-"] in table["rows"]
    assert all(r[0] != "Tour allowance" for r in table["rows"])      # row left out
    assert "Details of the vehicle 02 :" in text


def test_employment_leave_uses_only_entered_values():
    _, document = build("employment")
    text = document_text(document)
    assert "Fourteen (14) days of annual leave and Ten (10) days of sick leave" in text
    assert "casual leave" not in text
    assert "overtime is not applicable" in text
    assert "probation" not in text.lower()


def test_optional_conditions_switch_off_and_merge_keeps_edits():
    data = copy.deepcopy(FORMS["house_rent"])
    data["include"] = {"receipt": False}
    form, document = build("house_rent", data)
    assert "signed receipt" not in document_text(document)

    conditions = builder.fresh_conditions("house_rent", form, None)
    conditions[0]["text"] = "That the rent is paid by bank transfer."
    conditions[0]["edited"] = True
    data["payment"]["monthly_rent"] = "9000"
    form2 = builder.validate_form("house_rent", data)
    merged = builder.fresh_conditions("house_rent", form2, conditions)
    assert merged[0]["text"] == "That the rent is paid by bank transfer."
    advance = next(c for c in merged if c["id"] == "advance")
    assert "9,000.00" in advance["text"]


# ------------------------------------------
# Validation
# ------------------------------------------

def errors_for(agreement_type, data):
    with pytest.raises(ValidationError) as info:
        builder.validate_form(agreement_type, data)
    return error_map(info.value)


def test_validation_required_fields():
    data = copy.deepcopy(FORMS["house_rent"])
    data["first_party"]["full_name"] = "  "
    del data["property"]["start_date"]
    errors = errors_for("house_rent", data)
    assert errors["first_party.full_name"] == "This field is required."
    assert errors["property.start_date"] == "This field is required."


def test_validation_bad_numbers_and_dates():
    data = copy.deepcopy(FORMS["house_rent"])
    data["payment"]["monthly_rent"] = "seven thousand"
    data["details"]["agreement_date"] = "2025-13-45"
    data["property"]["term_months"] = "0"
    data["first_party"]["nid"] = "12345"
    errors = errors_for("house_rent", data)
    assert errors["payment.monthly_rent"] == "Enter a valid number."
    assert errors["details.agreement_date"] == "Enter a valid date."
    assert "at least 1" in errors["property.term_months"]
    assert "10, 13 or 17" in errors["first_party.nid"]

    data = copy.deepcopy(FORMS["house_rent"])
    data["payment"]["monthly_rent"] = "7000.555"
    assert "two decimal" in errors_for("house_rent", data)["payment.monthly_rent"]


def test_validation_empty_repeatable_groups_and_cross_checks():
    data = copy.deepcopy(FORMS["vehicle_rental"])
    data["vehicles"] = []
    assert errors_for("vehicle_rental", data)["vehicles"] == "Add at least one entry."

    data = copy.deepcopy(FORMS["service"])
    data["payment"]["milestones"][1]["amount"] = "90000"
    assert "add up" in errors_for("service", data)["payment.milestones"]

    data = copy.deepcopy(FORMS["employment"])
    data["job"]["duties"] = []
    assert errors_for("employment", data)["job.duties"] == "Add at least one entry."

    data = copy.deepcopy(FORMS["house_rent"])
    data["first_party"]["relative_name"] = ""
    assert "relative" in errors_for("house_rent", data)["first_party.relative_name"]


def test_user_values_cannot_inject_markup():
    data = copy.deepcopy(FORMS["house_rent"])
    data["second_party"]["full_name"] = "Nasima\n@title FAKE\x01 Akter"
    _, document = build("house_rent", data)
    assert sum(b["kind"] == "title" for b in document["blocks"]) == 1
    assert "Nasima @title FAKE Akter" in document_text(document)


# ------------------------------------------
# PDF layout
# ------------------------------------------

def text_items(pdf: bytes):
    """[(page number, text, baseline y, font size)] for every text run."""
    reader = PdfReader(__import__("io").BytesIO(pdf))
    items = []
    for number, page in enumerate(reader.pages, 1):
        def visit(text, cm, tm, _font, size, number=number):
            if not text.strip():
                return
            y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
            scale = abs(tm[3] * cm[3]) or 1
            items.append((number, text.strip(), y, size * scale))
        page.extract_text(visitor_text=visit)
    return reader, items


@pytest.mark.parametrize("agreement_type", list(FORMS))
def test_pdf_page_size_and_stamp_space_on_every_page(agreement_type):
    _, document = build(agreement_type)
    pdf, _, total = render_pdf(document)
    reader, items = text_items(pdf)
    assert reader.metadata.title == TITLES[agreement_type]
    for page in reader.pages:
        assert (float(page.mediabox.width), float(page.mediabox.height)) == (612, 1008)
    assert STAMP_SPACE_PT == 310 and CONTENT_TOP == PAGE_HEIGHT - STAMP_SPACE_PT
    for number, text, y, size in items:
        assert y + size <= CONTENT_TOP + 0.5, (number, text, y)
    # Title starts just below the stamp space on page 1
    title = next(i for i in items if i[0] == 1 and TITLES[agreement_type] in i[1])
    assert CONTENT_TOP - 30 < title[2] + title[3] <= CONTENT_TOP + 0.5
    assert not any(b"Tor Lawyer" in pdf for _ in [0])


def test_long_agreement_page_markers_and_last_page_signatures():
    _, document = build("house_rent", extra_conditions=16)
    pdf, _, total = render_pdf(document)
    reader, items = text_items(pdf)
    assert total >= 3 and len(reader.pages) == total
    for n in range(1, total + 1):
        page_texts = [t for p, t, _, _ in items if p == n]
        joined = " ".join(page_texts)
        if n > 1:
            label = next(i for i in items if i[0] == n and i[1] == f"Page/{n:02d}")
            assert CONTENT_TOP - 20 < label[2] + label[3] <= CONTENT_TOP + 0.5
            # Nothing above the page label
            assert all(y <= label[2] + 0.5 for p, _, y, _ in items if p == n)
        else:
            assert "Page/01" not in joined
        if n < total:
            assert f"Continued Page/{n + 1:02d}" in joined
            assert "WITNESSES:" not in joined
        else:
            assert "Continued" not in joined
            assert "WITNESSES:" in joined and "Signature:" in joined
            assert "First Party (Owner):" in joined
    # A condition never leaves a single line on the next page: every
    # numbered condition starts and ends on the same page here
    text = "\n".join(page.extract_text() for page in reader.pages)
    assert text.count("Signature:") == 2


def test_pdf_has_no_branding_or_notice():
    _, document = build("service")
    pdf, _, _ = render_pdf(document)
    reader, items = text_items(pdf)
    words = " ".join(t for _, t, _, _ in items)
    assert "Tor Lawyer" not in words and "template" not in words.lower()


# ------------------------------------------
# Improve wording (fake model)
# ------------------------------------------

def fake_chat(reply):
    async def chat(_messages):
        return json.dumps({"text": reply})
    return chat


ORIGINAL = "tenant cant keep pets in the flat and must pay for damage by pets"


@pytest.mark.anyio
@pytest.mark.parametrize("reply, accepted", [
    ("That the Tenant shall not keep pets in the flat and shall pay for any damage caused by pets.", True),
    ("That the Tenant shall not keep pets and shall pay BDT 5,000 for any damage.", False),
    ("That the Tenant shall pay for pet damage within thirty days.", False),
    ("That the Tenant shall not keep pets in the flat, as required by law.", False),
    ("That under the Act the Tenant shall not keep pets and must pay for damage.", False),
    ("That the Tenant shall not keep pets; Mr. Jamal Hossain shall assess damage.", False),
    ("", False),
])
async def test_improve_wording_checks(reply, accepted):
    result = await improve.improve_wording(ORIGINAL, chat=fake_chat(reply))
    assert result.improved is accepted
    if not accepted:
        assert result.text == ORIGINAL and result.note


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ------------------------------------------
# Routes, storage and privacy
# ------------------------------------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TOR_LAW_DRAFTS_DIR", str(tmp_path / "drafts"))
    with TestClient(create_app(SecuritySettings()), client=("127.0.0.1", 5000)) as c:
        yield c


def test_full_flow_create_edit_improve_pdf_delete(client, tmp_path, monkeypatch):
    for page in ("/create-agreement", "/create-agreement/new/house_rent",
                 "/create-agreement/new/vehicle_rental", "/create-agreement/new/employment",
                 "/create-agreement/new/service"):
        assert client.get(page).status_code == 200
    assert "Create agreement" in client.get("/").text

    r = client.post("/create-agreement/api/drafts", json={"type": "house_rent",
                                                          "form": FORMS["house_rent"]})
    draft_id = r.json()["id"]
    path = tmp_path / "drafts" / f"{draft_id}.json"
    assert path.is_file()
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["type"] == "house_rent" and "created_at" in stored

    page = client.get(f"/create-agreement/drafts/{draft_id}")
    assert page.status_code == 200 and "Stamp paper area (left blank)" in page.text
    assert "Draft prepared from a template" in page.text
    assert page.headers["cache-control"] == "no-store"

    api = f"/create-agreement/api/drafts/{draft_id}"
    assert client.post(api + "/conditions", json={"op": "add", "group": "main",
                                                  "text": ORIGINAL}).json()["ok"]
    custom = [c for c in json.loads(path.read_text(encoding="utf-8"))["conditions"]
              if c["custom"]][0]
    monkeypatch.setattr(improve, "ollama_chat", fake_chat("That the Tenant shall keep pets and pay BDT 900."))
    result = client.post(api + "/improve", json={"id": custom["id"]}).json()
    assert result["ok"] and not result["improved"] and result["text"] == ORIGINAL
    # Template (non-custom) conditions cannot use the AI
    assert client.post(api + "/improve", json={"id": "rent"}).status_code == 400

    assert client.post(api + "/conditions", json={"op": "move", "id": "receipt",
                                                  "direction": "up"}).json()["ok"]
    assert client.post(api + "/conditions", json={"op": "remove", "id": "hazardous"}).json()["ok"]
    assert client.post(api + "/conditions", json={"op": "edit", "id": "rent",
                                                  "text": "That the rent is BDT 7,000.00/- (BDT Seven Thousand only)."}).json()["ok"]
    conditions = json.loads(path.read_text(encoding="utf-8"))["conditions"]
    assert conditions[0]["id"] == "receipt"
    assert next(c for c in conditions if c["id"] == "hazardous")["enabled"] is False
    assert "\x01BDT 7,000.00/-" in next(c for c in conditions if c["id"] == "rent")["text"]

    # Back to form keeps entered data
    assert "Rahim Uddin" in client.get(f"/create-agreement/drafts/{draft_id}/edit").text

    pdf = client.get(f"/create-agreement/drafts/{draft_id}/agreement.pdf")
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")

    # JSON is required on the API (cross-site form posts are refused)
    assert client.post(api + "/delete", data={"x": "1"}).status_code == 415
    assert client.post(api + "/delete", json={}).json()["ok"]
    assert not path.exists()
    assert client.get(f"/create-agreement/drafts/{draft_id}").status_code == 404


def test_invalid_form_returns_field_errors(client):
    r = client.post("/create-agreement/api/drafts", json={"type": "service", "form": {}})
    assert r.status_code == 422 and "details" in r.json()["errors"]
    assert client.post("/create-agreement/api/drafts",
                       json={"type": "unknown", "form": {}}).status_code == 400


def test_drafts_expire_after_analysis_ttl(tmp_path):
    assert DRAFT_TTL_SECONDS == STORE_TTL_SECONDS
    now = [1000.0]
    store = DraftStore(tmp_path, clock=lambda: now[0])
    draft = store.create("house_rent", {}, [])
    assert store.get(draft["id"]) is not None
    now[0] += STORE_TTL_SECONDS + 1
    assert store.get(draft["id"]) is None
    assert not (tmp_path / f"{draft['id']}.json").exists()
    assert store.get("../../etc/passwd") is None


def test_drafts_folder_is_gitignored():
    result = subprocess.run(["git", "check-ignore", "-q", "data/drafts/x.json"],
                            cwd=PROJECT, capture_output=True)
    assert result.returncode == 0


def test_no_real_sample_data_in_repo():
    """
    TOR_LAW_DRAFTING_SAMPLES_DIR may point to the two real sample PDFs
    (kept OUTSIDE the repo). Long digit runs from them (NIDs, phones,
    account and licence numbers) must not appear in any tracked file.
    """
    folder = os.getenv("TOR_LAW_DRAFTING_SAMPLES_DIR")
    pdfs = list(Path(folder).glob("*.pdf")) if folder and Path(folder).is_dir() else []
    if not pdfs:
        pytest.skip("Sample agreements not available on this machine.")
    numbers = set()
    for pdf in pdfs:
        for page in PdfReader(str(pdf)).pages:
            numbers |= {n for n in re.findall(r"\d{9,}", (page.extract_text() or "")
                                              .replace(" ", "").replace("-", ""))}
    tracked = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                             cwd=PROJECT, capture_output=True, text=True).stdout.split()
    for name in tracked:
        path = PROJECT / name
        if path.suffix.lower() in (".ttf", ".woff2", ".png", ".pdf") or not path.is_file():
            continue
        content = path.read_bytes().decode("utf-8", "ignore").replace(" ", "")
        for number in numbers:
            assert number not in content, f"sample number found in {name}"
