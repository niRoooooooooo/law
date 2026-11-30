"""
Phase L1: legal repository management (archive, restore, permanent
deletion, filtering).

Every test uses a temporary repository and fictional documents. The
real data/ folder is never written; a fingerprint test proves it.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

from app.routes import legal_sources as legal_sources_route
from app.schemas.intake import ExtractedClause, IntakeResult
from app.schemas.legal_source import LegalSourceCreate, LegalSourceRecord
from app.services import evidence_retrieval as er
from app.services import legal_repository as lr
from app.services.law_search import search_legal_sections
from app.services.legal_repository import (
    DeletionBlocked,
    LegalRepository,
    LegalSourceConflict,
)
from tests.test_evidence_retrieval import make_docx
from tests.test_regression import make_pdf
from tests.test_security import ADMIN_KEY, CSRF, login, make_client


ROOT = Path(__file__).resolve().parent.parent
REAL_DATA = ROOT / "data"

RENT_LAW = [
    "Fictional Rent Rules",
    "Section 1: Security deposit",
    "(1) A security deposit must be returned within 14 days.",
    "Section 2: Rent payment",
    "(1) Rent is due on the fifth day of each month.",
]
OTHER_LAW = [
    "Fictional Employment Rules",
    "Section 1: Salary",
    "(1) Salary is paid monthly.",
]
KEY = {"X-Admin-Key": ADMIN_KEY}


def real_data_fingerprint() -> dict:
    result = {}
    for folder in ("legal_index", "legal_sources"):
        base = REAL_DATA / folder
        if base.is_dir():
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    result[path.relative_to(REAL_DATA).as_posix()] = (
                        hashlib.sha256(path.read_bytes()).hexdigest()
                    )
    return result


@pytest.fixture(scope="module", autouse=True)
def real_data_untouched():
    before = real_data_fingerprint()
    yield
    assert real_data_fingerprint() == before
    assert not (REAL_DATA / lr.TRASH_FOLDER).exists()


def upload(repo, tmp_path, name, lines, kind="docx", **meta):
    path = tmp_path / f"{name}.{kind}"
    path.write_bytes(make_docx(lines) if kind == "docx" else make_pdf(lines))
    defaults = dict(title=f"Fictional {name}", jurisdiction="BD",
                    agreement_type="house_rent", is_demo=True)
    defaults.update(meta)
    return repo.add_document(path, LegalSourceCreate(**defaults)).document_id


def all_files(repo) -> set[str]:
    return {
        p.relative_to(repo.data_dir).as_posix()
        for p in repo.data_dir.rglob("*") if p.is_file()
    }


def set_verified(repo, document_id, version=1):
    """Test-only: simulate a completed lawyer review (temp repo)."""
    path = repo.index_dir / document_id / f"v{version}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["source"]["is_demo"] = False
    data["source"]["verification_status"] = "lawyer_verified"
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    return LegalRepository(data_dir=tmp_path / "repo")


@pytest.fixture
def client(repo, monkeypatch):
    monkeypatch.setattr(legal_sources_route, "repository", repo)
    return make_client()


# ------------------------------------------
# Upload, view, replace (existing behaviour preserved)
# ------------------------------------------

@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_upload_and_view(client, kind, tmp_path):
    body = make_pdf(RENT_LAW) if kind == "pdf" else make_docx(RENT_LAW)
    response = client.post(
        "/admin/legal-sources/", headers=KEY,
        data={"title": "Fictional Rent Rules", "jurisdiction": "BD",
              "agreement_type": "house_rent", "is_demo": "true"},
        files={"file": (f"rules.{kind}", body)},
    )
    assert response.status_code == 200
    document_id = response.json()["document"]["document_id"]

    listed = client.get("/admin/legal-sources/", headers=KEY).json()
    item = listed["documents"][0]
    assert item["file_format"] == kind.upper()
    assert item["section_count"] == 3          # introduction + 2 sections
    assert item["version_count"] == 1
    assert item["archived"] is False and item["uploaded_at"]

    viewed = client.get(f"/admin/legal-sources/{document_id}", headers=KEY).json()
    assert [s["heading"] for s in viewed["sections"]] == [
        "Document introduction", "Section 1: Security deposit",
        "Section 2: Rent payment"]


def test_replace_keeps_history(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    response = client.post(
        f"/admin/legal-sources/{document_id}/replace", headers=KEY,
        files={"file": ("v2.docx", make_docx(RENT_LAW + ["Section 3: Repairs",
                                                       "(1) Landlord repairs."]))},
    )
    assert response.status_code == 200
    assert repo.version_numbers(document_id) == [1, 2]
    assert len(repo.get_document(document_id, 1)["sections"]) == 3
    assert len(repo.get_document(document_id)["sections"]) == 4


def test_old_pointer_without_archive_keys_is_active(repo, tmp_path):
    # Backward compatibility: existing records have no archive keys
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    pointer = json.loads((repo.index_dir / document_id / "current.json")
                         .read_text(encoding="utf-8"))
    assert pointer == {"current_version": 1}
    stored = json.loads((repo.index_dir / document_id / "v1.json")
                        .read_text(encoding="utf-8"))
    assert "archived" not in stored["source"]
    assert repo.list_documents()[0].archived is False


# ------------------------------------------
# Archive / restore
# ------------------------------------------

def test_archive_excludes_from_retrieval_but_keeps_files(repo, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    files_before = all_files(repo)

    record = repo.archive_document(document_id)
    assert record.archived and record.archived_at is not None

    # Files, versions and metadata kept; still viewable for history
    assert all_files(repo) == files_before
    assert repo.get_document(document_id)["source"]["archived"] is True

    # Excluded from active listing, law search and evidence retrieval
    assert repo.list_documents() == []
    assert [d.document_id for d in repo.list_documents(include_archived=True)] == [document_id]
    assert search_legal_sections("deposit", "BD", "house_rent", mode="demo",
                                 repository=repo) == []
    intake = IntakeResult(agreement_type="house_rent", language="en", clauses=[
        ExtractedClause(title="Security Deposit",
                        exact_text="The tenant pays a security deposit.")])
    report = er.retrieve_clause_evidence(intake, "Dhaka", mode="demo", repository=repo)
    assert report.eligible_source_count == 0


def test_restore_reactivates_without_changing_status(repo, tmp_path):
    demo_id = upload(repo, tmp_path, "demo", RENT_LAW)
    repo.archive_document(demo_id)
    restored = repo.restore_document(demo_id)

    assert restored.archived is False
    assert restored.verification_status == "demo" and restored.is_demo
    assert search_legal_sections("deposit", "BD", "house_rent", mode="demo",
                                 repository=repo)
    # A demo source never appears in verified mode
    assert search_legal_sections("deposit", "BD", "house_rent", mode="verified",
                                 repository=repo) == []


def test_restore_refused_when_file_changed(repo, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    repo.archive_document(document_id)
    stored = repo.data_dir / repo.get_document(document_id)["source"]["stored_path"]
    stored.write_bytes(b"tampered")

    with pytest.raises(ValueError, match="does not match"):
        repo.restore_document(document_id)
    assert repo.get_document(document_id)["source"]["archived"] is True


def test_restore_refused_when_file_missing(repo, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    repo.archive_document(document_id)
    (repo.data_dir / repo.get_document(document_id)["source"]["stored_path"]).unlink()

    with pytest.raises(ValueError, match="missing"):
        repo.restore_document(document_id)
    assert repo.list_documents() == []


def test_archive_restore_state_conflicts(repo, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    with pytest.raises(LegalSourceConflict):
        repo.restore_document(document_id)
    repo.archive_document(document_id)
    with pytest.raises(LegalSourceConflict):
        repo.archive_document(document_id)


def test_archived_source_cannot_be_replaced(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    repo.archive_document(document_id)
    response = client.post(
        f"/admin/legal-sources/{document_id}/replace", headers=KEY,
        files={"file": ("v2.docx", make_docx(RENT_LAW))},
    )
    assert response.status_code == 409
    assert repo.version_numbers(document_id) == [1]


def test_archive_and_restore_routes(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    archived = client.post(f"/admin/legal-sources/{document_id}/archive", headers=KEY)
    assert archived.status_code == 200 and archived.json()["document"]["archived"]
    assert client.post(f"/admin/legal-sources/{document_id}/archive",
                       headers=KEY).status_code == 409

    restored = client.post(f"/admin/legal-sources/{document_id}/restore", headers=KEY)
    assert restored.status_code == 200
    assert "(demo)" in restored.json()["message"]


# ------------------------------------------
# Permanent deletion
# ------------------------------------------

def test_delete_removes_every_version_and_nothing_else(repo, client, tmp_path):
    target = upload(repo, tmp_path, "rent", RENT_LAW)
    repo.replace_document(target, tmp_path / "rent.docx")       # version 2
    other = upload(repo, tmp_path, "other", OTHER_LAW, agreement_type="employment")
    other_files = {f for f in all_files(repo) if other in f}

    preview = client.get(f"/admin/legal-sources/{target}/deletion-preview",
                         headers=KEY).json()
    assert preview["title"] == "Fictional rent"
    assert [v["version"] for v in preview["versions"]] == [1, 2]
    assert preview["total_sections"] == 6 and preview["deletable"]
    assert "stored_path" not in json.dumps(preview)          # no storage paths

    response = client.request(
        "DELETE", f"/admin/legal-sources/{target}", headers=KEY,
        json={"confirm_title": "Fictional rent"},
    )
    assert response.status_code == 200
    result = response.json()["result"]
    assert result["versions_removed"] == [1, 2] and result["sections_removed"] == 6
    assert result["cleanup_pending"] is False

    remaining = all_files(repo)
    assert not any(target in f for f in remaining)            # files, index, pointer
    assert {f for f in remaining if other in f} == other_files
    assert [d.document_id for d in repo.list_documents()] == [other]
    assert not (repo.data_dir / lr.TRASH_FOLDER).exists()
    assert client.get(f"/admin/legal-sources/{target}", headers=KEY).status_code == 404


def test_delete_requires_exact_title_confirmation(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    for body in ({"confirm_title": "fictional RENT"}, {"confirm_title": "x"}, {}):
        response = client.request("DELETE", f"/admin/legal-sources/{document_id}",
                                  headers=KEY, json=body)
        assert response.status_code == 422
    assert repo.version_numbers(document_id) == [1]


def test_delete_blocked_for_verified_versions(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "real", RENT_LAW, is_demo=False)
    set_verified(repo, document_id)

    preview = repo.deletion_plan(document_id)
    assert not preview["deletable"] and "lawyer-verified" in preview["blocked_reasons"][0]

    response = client.request("DELETE", f"/admin/legal-sources/{document_id}",
                              headers=KEY, json={"confirm_title": "Fictional real"})
    assert response.status_code == 409
    assert "Archive this source instead" in response.json()["detail"]
    assert repo.version_numbers(document_id) == [1]


def test_delete_blocked_by_citation_checker(repo, tmp_path, monkeypatch):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    monkeypatch.setattr(repo, "citation_checkers",
                        (lambda doc_id: ["Cited by saved report R-1."],))
    with pytest.raises(DeletionBlocked, match="R-1"):
        repo.delete_document(document_id, "Fictional rent")
    assert repo.version_numbers(document_id) == [1]


def test_failed_deletion_is_rolled_back(repo, tmp_path, monkeypatch):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    files_before = all_files(repo)
    real_replace = os.replace
    calls = []

    def failing_replace(src, dst):
        calls.append(src)
        if len(calls) == 2:                 # index moved, source move fails
            raise PermissionError("locked")
        return real_replace(src, dst)

    monkeypatch.setattr(lr.os, "replace", failing_replace)
    with pytest.raises(RuntimeError, match="no changes were made"):
        repo.delete_document(document_id, "Fictional rent")
    monkeypatch.setattr(lr.os, "replace", real_replace)

    assert all_files(repo) == files_before
    assert [d.document_id for d in repo.list_documents()] == [document_id]
    assert not (repo.data_dir / lr.TRASH_FOLDER).exists()


def test_failed_deletion_via_api_returns_500_and_keeps_document(
        repo, client, tmp_path, monkeypatch):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    monkeypatch.setattr(lr.os, "replace",
                        lambda *a: (_ for _ in ()).throw(PermissionError("x")))
    response = client.request("DELETE", f"/admin/legal-sources/{document_id}",
                              headers=KEY, json={"confirm_title": "Fictional rent"})
    assert response.status_code == 500
    assert repo.version_numbers(document_id) == [1]


def test_deleted_source_excluded_from_retrieval(repo, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    repo.delete_document(document_id, "Fictional rent")
    assert search_legal_sections("deposit", "BD", "house_rent", mode="demo",
                                 repository=repo) == []


# ------------------------------------------
# Identifiers, traversal, authorization
# ------------------------------------------

@pytest.mark.parametrize("path", [
    "/admin/legal-sources/not-a-uuid/archive",
    "/admin/legal-sources/..%2F..%2Fdata/archive",
    "/admin/legal-sources/%2E%2E/restore",
])
def test_invalid_identifiers_rejected(client, path):
    assert client.post(path, headers=KEY).status_code in (404, 422)


@pytest.mark.parametrize("bad", ["../../etc", "..\\x", "not-a-uuid", ""])
def test_repository_rejects_non_uuid_ids(repo, bad):
    for call in (repo.archive_document, repo.restore_document, repo.deletion_plan):
        with pytest.raises((ValueError, FileNotFoundError)):
            call(bad)
    with pytest.raises((ValueError, FileNotFoundError)):
        repo.delete_document(bad, "x")


def test_unknown_document_is_404(client):
    missing = "00000000-0000-4000-8000-000000000000"
    assert client.post(f"/admin/legal-sources/{missing}/archive", headers=KEY).status_code == 404
    assert client.request("DELETE", f"/admin/legal-sources/{missing}", headers=KEY,
                          json={"confirm_title": "x"}).status_code == 404


@pytest.mark.parametrize("method,suffix", [
    ("POST", "/archive"), ("POST", "/restore"), ("DELETE", ""),
    ("GET", "/deletion-preview"),
])
def test_anonymous_and_wrong_key_rejected(repo, client, tmp_path, method, suffix):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    url = f"/admin/legal-sources/{document_id}{suffix}"
    for headers in ({}, {"X-Admin-Key": "wrong-key-0123456789abcdef0123456789"}):
        response = client.request(method, url, headers=headers,
                                  json={"confirm_title": "Fictional rent"})
        assert response.status_code == 403
    assert repo.version_numbers(document_id) == [1]
    assert repo.list_documents()[0].archived is False


def test_session_requires_csrf_header_for_changes(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    login(client)
    url = f"/admin/legal-sources/{document_id}"
    assert client.post(url + "/archive").status_code == 403
    assert client.request("DELETE", url, json={"confirm_title": "Fictional rent"}
                          ).status_code == 403
    assert client.post(url + "/archive", headers=CSRF).status_code == 200
    assert client.post(url + "/restore", headers=CSRF).status_code == 200
    assert client.request("DELETE", url, headers=CSRF,
                          json={"confirm_title": "Fictional rent"}).status_code == 200


def test_routes_absent_when_admin_disabled(repo, monkeypatch, tmp_path):
    monkeypatch.setattr(legal_sources_route, "repository", repo)
    document_id = upload(repo, tmp_path, "rent", RENT_LAW)
    client = make_client(admin_enabled=False)
    assert client.post(f"/admin/legal-sources/{document_id}/archive",
                       headers=KEY).status_code == 404
    assert client.request("DELETE", f"/admin/legal-sources/{document_id}",
                          headers=KEY, json={"confirm_title": "x"}).status_code == 404


# ------------------------------------------
# Search and filtering
# ------------------------------------------

def test_list_filters(repo, client, tmp_path):
    rent = upload(repo, tmp_path, "rent rules", RENT_LAW)
    upload(repo, tmp_path, "salary rules", OTHER_LAW, agreement_type="employment")
    real = upload(repo, tmp_path, "pending act", RENT_LAW, is_demo=False)
    repo.archive_document(rent)

    def titles(**params):
        data = client.get("/admin/legal-sources/", headers=KEY, params=params).json()
        return [d["title"] for d in data["documents"]]

    # Active first, archived last
    assert titles() == ["Fictional pending act", "Fictional salary rules",
                        "Fictional rent rules"]
    assert titles(q="  SALARY ") == ["Fictional salary rules"]
    assert titles(agreement_type="employment") == ["Fictional salary rules"]
    assert titles(verification_status="pending_legal_review") == ["Fictional pending act"]
    assert titles(status="archived") == ["Fictional rent rules"]
    assert "Fictional rent rules" not in titles(status="active")
    assert client.get("/admin/legal-sources/", headers=KEY,
                      params={"status": "deleted"}).status_code == 422
    assert real


def test_upload_never_marks_verified(repo, tmp_path):
    document_id = upload(repo, tmp_path, "real act", RENT_LAW, is_demo=False)
    assert repo.get_document(document_id)["source"]["verification_status"] == (
        "pending_legal_review")


def test_record_schema_backward_compatible():
    record = LegalSourceRecord(title="Old record", jurisdiction="BD",
                               agreement_type="house_rent",
                               original_filename="a.pdf", stored_path="demo/a.pdf")
    assert record.archived is False and record.archived_at is None


# ------------------------------------------
# Phase L1.1: real legal source classification
# ------------------------------------------

def post_upload(client, lines, **form):
    data = {"title": "Placeholder Act", "jurisdiction": "BD",
            "agreement_type": "house_rent"}
    data.update(form)
    return client.post("/admin/legal-sources/", headers=KEY, data=data,
                       files={"file": ("act.docx", make_docx(lines))})


def test_upload_defaults_to_pending_legal_review(client):
    response = post_upload(client, RENT_LAW)          # no is_demo sent
    assert response.status_code == 200
    doc = response.json()["document"]
    assert doc["verification_status"] == "pending_legal_review"
    assert doc["is_demo"] is False
    assert doc["stored_path"].startswith("legal_sources/bangladesh/")


def test_fictional_upload_must_be_explicit(client):
    doc = post_upload(client, RENT_LAW, is_demo="true").json()["document"]
    assert doc["verification_status"] == "demo" and doc["is_demo"] is True


def test_upload_cannot_request_verified_status(client):
    response = post_upload(client, RENT_LAW, verification_status="lawyer_verified")
    assert response.json()["document"]["verification_status"] == "pending_legal_review"


def reclassify(client, document_id, status, headers=KEY):
    return client.post(f"/admin/legal-sources/{document_id}/classification",
                       headers=headers, json={"verification_status": status})


def test_reclassify_demo_to_pending_preserves_everything(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    repo.replace_document(document_id, tmp_path / "act.docx")   # v2
    repo.archive_document(document_id)
    index_dir = repo.index_dir / document_id
    version_files = {p.name: p.read_bytes() for p in index_dir.glob("v*.json")}
    before = {v: repo.get_document(document_id, v) for v in (1, 2)}
    files_before = {p: (repo.data_dir / p).read_bytes()
                    for p in all_files(repo) if p.startswith("legal_sources/")}

    response = reclassify(client, document_id, "pending_legal_review")
    assert response.status_code == 200
    doc = response.json()["document"]
    assert doc["verification_status"] == "pending_legal_review"
    assert doc["is_demo"] is False and doc["reclassified_at"]

    # Original files and version index files are byte-identical
    assert {p.name: p.read_bytes() for p in index_dir.glob("v*.json")} == version_files
    assert {p: (repo.data_dir / p).read_bytes() for p in all_files(repo)
            if p.startswith("legal_sources/")} == files_before

    # ID, title, type, sections, versions, upload date, archive state kept
    for v in (1, 2):
        after = repo.get_document(document_id, v)
        assert after["sections"] == before[v]["sections"]
        assert after["sha256"] == before[v]["sha256"]
        for key in ("document_id", "title", "agreement_type", "version",
                    "uploaded_at", "stored_path", "original_filename",
                    "archived", "archived_at"):
            assert after["source"][key] == before[v]["source"][key]
        assert after["source"]["verification_status"] == "pending_legal_review"
    assert repo.version_numbers(document_id) == [1, 2]
    assert repo.get_document(document_id)["source"]["archived"] is True


def test_reclassify_can_be_reverted_and_rejects_noop(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    assert reclassify(client, document_id, "demo").status_code == 409
    assert reclassify(client, document_id, "pending_legal_review").status_code == 200
    assert reclassify(client, document_id, "pending_legal_review").status_code == 409
    assert reclassify(client, document_id, "demo").json()["document"]["is_demo"] is True


def test_reclassify_never_sets_or_changes_verified(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    assert reclassify(client, document_id, "lawyer_verified").status_code == 422
    with pytest.raises(ValueError):
        repo.reclassify_document(document_id, "lawyer_verified")
    assert repo.get_document(document_id)["source"]["verification_status"] == "demo"

    verified = upload(repo, tmp_path, "verified act", RENT_LAW, is_demo=False)
    set_verified(repo, verified)
    assert reclassify(client, verified, "demo").status_code == 409
    assert reclassify(client, verified, "pending_legal_review").status_code == 409
    assert repo.get_document(verified)["source"]["verification_status"] == "lawyer_verified"


def test_stale_override_never_downgrades_verified_record(repo, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    repo.reclassify_document(document_id, "pending_legal_review")
    set_verified(repo, document_id)          # simulated later verification
    assert repo.get_document(document_id)["source"]["verification_status"] == (
        "lawyer_verified")


def test_reclassification_is_admin_only(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    for headers in ({}, {"X-Admin-Key": "wrong-key-0123456789abcdef0123456789"}):
        assert reclassify(client, document_id, "pending_legal_review",
                          headers=headers).status_code == 403
    login(client)
    assert reclassify(client, document_id, "pending_legal_review",
                      headers={}).status_code == 403            # no CSRF header
    assert repo.get_document(document_id)["source"]["verification_status"] == "demo"
    assert reclassify(client, document_id, "pending_legal_review",
                      headers=CSRF).status_code == 200


def test_reclassification_route_absent_when_admin_disabled(repo, monkeypatch, tmp_path):
    monkeypatch.setattr(legal_sources_route, "repository", repo)
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    assert reclassify(make_client(admin_enabled=False), document_id,
                      "pending_legal_review").status_code == 404


@pytest.mark.parametrize("path", [
    "/admin/legal-sources/..%2F..%2Fetc/classification",
    "/admin/legal-sources/not-a-uuid/classification"])
def test_reclassification_rejects_bad_ids(client, path):
    response = client.post(path, headers=KEY,
                           json={"verification_status": "pending_legal_review"})
    assert response.status_code in (404, 422)


def test_reclassified_source_and_replacement_stay_pending(repo, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    repo.reclassify_document(document_id, "pending_legal_review")
    record = repo.replace_document(document_id, tmp_path / "act.docx")
    assert record.verification_status == "pending_legal_review"
    assert not record.is_demo
    # Deletion preview reflects the corrected status for every version
    plan = repo.deletion_plan(document_id)
    assert {v["verification_status"] for v in plan["versions"]} == {
        "pending_legal_review"}
    assert plan["deletable"]


def rent_intake():
    return IntakeResult(agreement_type="house_rent", language="en", clauses=[
        ExtractedClause(title="Security Deposit",
                        exact_text="The tenant pays a security deposit.")])


def test_retrieval_by_status(repo, tmp_path):
    demo = upload(repo, tmp_path, "demo act", RENT_LAW)
    pending = upload(repo, tmp_path, "pending act", RENT_LAW)
    repo.reclassify_document(pending, "pending_legal_review")
    verified = upload(repo, tmp_path, "verified act", RENT_LAW, is_demo=False)
    set_verified(repo, verified)

    def sources(mode):
        report = er.retrieve_clause_evidence(
            rent_intake(), "Dhaka, Bangladesh", mode=mode, jurisdiction="BD",
            repository=repo)
        return {i.source_document_id: i for c in report.clauses
                for i in c.retrieved_evidence}

    assert set(sources("verified")) == {verified}
    assert set(sources("demo")) == {demo}
    pending_items = sources("pending_review")
    assert set(pending_items) == {pending}
    for item in pending_items.values():
        assert item.verification_status == "pending_legal_review"
        assert not item.is_demo
        assert item.source_label.startswith("UNVERIFIED")

    def law_ids(mode):
        return {r["document_id"] for r in search_legal_sections(
            "deposit", "BD", "house_rent", mode=mode, repository=repo)}

    assert law_ids("verified") == {verified}
    assert law_ids("demo") == {demo}
    assert law_ids("pending_review") == {pending}


def test_verified_mode_never_falls_back_to_pending(repo, tmp_path):
    upload(repo, tmp_path, "pending act", RENT_LAW, is_demo=False)
    report = er.retrieve_clause_evidence(
        rent_intake(), "Dhaka", mode="verified", jurisdiction="BD", repository=repo)
    assert report.eligible_source_count == 0
    assert report.excluded_by_mode_count == 1
    assert all(not c.retrieved_evidence for c in report.clauses)


def test_pending_mode_only_by_explicit_setting():
    assert er.retrieval_mode_from_env({}) == "verified"
    assert er.retrieval_mode_from_env({"TOR_LAW_EVIDENCE_MODE": "bogus"}) == "verified"
    assert er.retrieval_mode_from_env(
        {"TOR_LAW_EVIDENCE_MODE": "pending_review"}) == "pending_review"


# ------------------------------------------
# Phase L2: statutory structure recognition and indexing
# (synthetic placeholder statutes only; real uploads are read
# from temporary copies and never written)
# ------------------------------------------

from app.services import legal_ingestion as li  # noqa: E402


def make_pdf_pages(pages) -> bytes:
    """Multi-page text PDF; an empty list makes a page with no text."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", None]
    kids = []
    for lines in pages:
        ops = "BT /F1 11 Tf 40 760 Td 13 TL " + " ".join(
            "(" + line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            + ") Tj T*" for line in lines) + " ET" if lines else ""
        stream = ops.encode("latin-1")
        page_no = len(objects) + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents "
            f"{page_no + 1} 0 R /Resources << /Font << /F1 FONT 0 R >> >> >>".encode())
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
                       + stream + b"\nendstream")
        kids.append(page_no)
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font = len(objects)
    objects = [o.replace(b"FONT", str(font).encode()) if o else o for o in objects]
    objects[1] = (f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] "
                  f"/Count {len(kids)} >>").encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    return bytes(out)


def sections_of(lines, page=None):
    return li.split_legal_sections([(page, "\n".join(lines))])


def numbered(sections):
    return [s for s in sections if s.kind == "section"]


PLACEHOLDER_ACT = [
    "THE PLACEHOLDER ACT, 2099",
    "[Act No. 99 of 2099]",
    "Whereas it is expedient to make placeholder provisions;",
    "CHAPTER I",
    "PRELIMINARY",
    "1. Short title.-(1) This Act may be called the Placeholder Act, 2099.",
    "(2) It extends to the whole of the placeholder territory.",
    "2. Definitions.- In this Act, unless the context otherwise requires,-",
    "(a) “holder” means a placeholder person;",
    "(b) “place” includes any placeholder premises;",
    "CHAPTER II",
    "General Provisions",
    "3. Deposits.-(1) A deposit shall be returned within thirty days:",
    "Provided that a deduction may be made for proven damage.",
    "(2) The amount shall be stated in writing.",
    "1991. Placeholder words that wrap onto a line starting with a year.",
    "Explanation.- A deposit includes any advance.",
    "3A. Receipts.- A receipt shall be issued for every payment.",
    "Illustrations",
    "(a) A pays B; B issues a receipt.",
    "4. Notices.- Every notice shall list:",
    "1. Apples of the placeholder kind.",
    "2. Pears of the placeholder kind.",
    "Exception.- Oral notice is valid in an emergency.",
    "30B. Lettered section.- Placeholder text for a lettered section.",
]


def test_english_sections_chapters_and_components():
    result = sections_of(PLACEHOLDER_ACT)
    units = numbered(result)
    assert [s.section_number for s in units] == ["1", "2", "3", "3A", "4", "30B"]
    by = {s.section_number: s for s in units}

    # Subsections, provisos and explanations stay with their parent
    assert by["1"].subsections == ["2"] or by["1"].subsections == ["1", "2"]
    assert "proviso" in by["3"].components and "explanation" in by["3"].components
    assert "(2) The amount shall be stated in writing." in by["3"].content
    # A wrapped line starting with a year is not a heading
    assert "1991. Placeholder words" in by["3"].content
    # Numbered list items inside a section are not sections
    assert "1. Apples of the placeholder kind." in by["4"].content
    assert "exception" in by["4"].components
    assert "illustration" in by["3A"].components
    assert "definitions" in by["2"].components

    assert by["1"].title == "Short title" and by["3A"].title == "Receipts"
    assert by["1"].chapter == "CHAPTER I — PRELIMINARY"
    assert by["3"].chapter == "CHAPTER II — General Provisions"
    # Chapter lines are not appended to the previous section's text
    assert "CHAPTER II" not in by["2"].content
    assert result[1].kind == "preamble"


def test_explicit_section_forms_and_cross_references():
    units = numbered(sections_of([
        "Section 1: Scope", "(1) Applies to placeholders.",
        "Section 19A. Lettered", "(1) Placeholder text.",
        "section 47 of this Act applies to this line, which is body text.",
        "Sec. 20 - Short form", "Placeholder.",
    ]))
    assert [s.section_number for s in units] == ["1", "19A", "20"]
    assert "section 47 of this Act" in units[1].content


def test_bangla_sections_subsections_and_chapters():
    units = sections_of([
        "অধ্যায় ১",
        "১। সংক্ষিপ্ত শিরোনাম।-(১) এই আইন স্থানধারক আইন নামে অভিহিত হইবে।",
        "(২) ইহা অবিলম্বে কার্যকর হইবে।",
        "২। সংজ্ঞা।- এই আইনে স্থানধারক অর্থ কাল্পনিক ব্যক্তি।",
        "২ক। নতুন ধারা।- কাল্পনিক বিধান।",
        "ধারা ৩।",
        "(১) কাল্পনিক উপধারা।",
        "তবে শর্ত থাকে যে, কাল্পনিক শর্ত।",
        "৩খ। আরেকটি ধারা।- কাল্পনিক বিধান।",
        "২০২৪ সালে কাল্পনিক বছর দিয়ে শুরু হওয়া লাইন।",
    ])
    sections = numbered(units)
    assert [s.section_number for s in sections] == ["১", "২", "২ক", "৩", "৩খ"]
    assert sections[0].subsections == ["২"] or "(২) ইহা অবিলম্বে কার্যকর হইবে।" in sections[0].content
    assert sections[3].subsections == ["১"] and "proviso" in sections[3].components
    assert sections[0].chapter.startswith("অধ্যায় ১")
    assert "২০২৪ সালে" in sections[4].content


def test_contents_list_is_excluded_and_titles_reused():
    contents = ["CONTENTS"] + [f"{n}. Placeholder heading {n}" for n in range(1, 7)]
    body = []
    for n in range(1, 7):
        body += [f"Placeholder heading {n}".split(" ", 1)[0] + "  ", ""]
        body.append(f"{n}. Placeholder body text of section {n} that says enough.")
        body.append("(1) More placeholder text that belongs to this section.")
    result, dropped = li._split([(1, "\n".join(contents)), (2, "\n".join(body))])
    units = numbered(result)
    assert dropped == 6
    assert [s.section_number for s in units] == ["1", "2", "3", "4", "5", "6"]
    assert all(s.page_start == 2 for s in units)
    assert units[2].title == "Placeholder heading 3"


def test_headers_footers_page_numbers_and_copyright_removed(tmp_path):
    pages = []
    for page in range(1, 5):
        pages.append([
            f"Placeholder Act, 2099  Page {page}",
            f"{page}. Section {page} title.- Placeholder text for page {page}.",
            "(1) Subsection text on this page.",
            "© 2099 Placeholder Publisher. All rights reserved.",
            str(page),
        ])
    pages[0].insert(1, "THE PLACEHOLDER COPYRIGHT ACT, 2099")
    path = tmp_path / "act.pdf"
    path.write_bytes(make_pdf_pages(pages))
    result = li.ingest_legal_document(path)
    text = "\n".join(s.heading + "\n" + s.content for s in result.sections)
    assert "Page 2" not in text and "Publisher" not in text
    assert "THE PLACEHOLDER COPYRIGHT ACT, 2099" in text   # statute title kept
    assert [s.section_number for s in numbered(result.sections)] == ["1", "2", "3", "4"]
    assert all(s.page_start == int(s.section_number) for s in numbered(result.sections))
    assert any("header/footer" in w for w in result.warnings)


def test_amendment_footnotes_become_annotations():
    page = "\n".join([
        "18. Placeholder.- Existing placeholder text.",
        " 1[19A. When placeholder consent is caused, the agreement is voidable.",
        "(1) Placeholder subsection.",
        " " * 40,
        "1  Section 19A was inserted by section 3 of the Placeholder (Amendment) Act, 2100.",
    ])
    sections = numbered(li._split([(7, b) for b in [li._split_footnotes(page)[0]]],
                                  {7: li._split_footnotes(page)[1]})[0])
    by = {s.section_number: s for s in sections}
    assert set(by) == {"18", "19A"}
    assert "inserted by section 3" not in by["19A"].content
    assert any("inserted by section 3" in a["text"] for a in by["19A"].annotations)
    # Original wording, including the printed marker, is preserved
    assert by["19A"].heading.startswith("1[19A. When placeholder consent")


def test_amending_act_sections_are_not_principal_act_sections():
    units = numbered(sections_of([
        "Placeholder Labour (Amendment) Act, 2100",
        "Section 1. Short title",
        "(1) This Act may be called the Placeholder Labour (Amendment) Act, 2100.",
        "Section 5. Amendment of section 3 of Act No. 42 of 2099",
        "In section 3 of the said Act, for the word “ninety” the word “sixty” shall be substituted.",
        "Section 10. Substitution of section 17 of Act No. 42 of 2099",
        "For section 17 of the said Act, the following section shall be substituted, namely:—",
        "“17. Register.—The employer shall maintain a register.”",
    ]))
    assert [s.section_number for s in units] == ["1", "5", "10"]
    assert units[1].provision_type == "amendment_instruction"
    assert units[1].amends == {"section": "3", "act": "Act No. 42 of 2099"}
    assert units[2].amends["section"] == "17"
    # The quoted substituted text stays inside the amending section
    assert "“17. Register." in units[2].content
    assert units[0].provision_type == "statutory_text"


def test_wrapped_explicit_heading_is_joined():
    units = numbered(sections_of([
        "Section 18. Protection against placeholder eviction — subsections",
        "(1) and (2) only",
        "(1) Placeholder subsection text.",
        "Chapter II — Placeholder chapter. Section 19. Conditions of",
        "employment",
        "(1) Placeholder text.",
    ]))
    assert units[0].heading.endswith("subsections (1) and (2) only")
    assert units[0].subsections == ["1"]
    assert units[1].title == "Conditions of employment"
    assert units[1].chapter == "Chapter II — Placeholder chapter"


def test_duplicate_section_numbers_are_kept_and_flagged():
    long_text = "Placeholder words that make this a real provision. " * 8
    units = numbered(sections_of([
        "Section 4. First", long_text, "Section 4. Second", long_text,
    ]))
    assert len(units) == 2
    assert all(any("Duplicate section number" in a["text"] for a in s.annotations)
               for s in units)


def test_end_matter_and_document_profile(tmp_path):
    path = tmp_path / "act.docx"
    path.write_bytes(make_docx([
        "Placeholder Act, 2099",
        "Act No. 9 of 2099",
        "UNOFFICIAL PLACEHOLDER TRANSLATION — SELECTED PROVISIONS ONLY",
        "Section 1. Short title", "(1) This Act may be called the Placeholder Act.",
        "The End",
        "This version is provided by a placeholder publisher.",
    ]))
    result = li.ingest_legal_document(path)
    profile = result.document_profile
    assert profile["detected_title"] == "Placeholder Act, 2099"
    assert profile["detected_act_number"] == "Act No. 9 of 2099"
    assert profile["text_status"] == "unofficial_translation"
    assert profile["coverage"] == "selected_provisions"
    assert any("selected provisions" in w for w in result.warnings)
    end = result.sections[-1]
    assert end.kind == "end_matter" and "publisher" in end.content
    assert "publisher" not in numbered(result.sections)[0].content


def test_unreadable_pdf_rejected_and_partial_pdf_warned(tmp_path):
    empty = tmp_path / "scan.pdf"
    empty.write_bytes(make_pdf_pages([[], []]))
    with pytest.raises(ValueError, match="OCR"):
        li.ingest_legal_document(empty)

    partial = tmp_path / "partial.pdf"
    partial.write_bytes(make_pdf_pages([["Section 1. Scope", "(1) Placeholder."], [], []]))
    result = li.ingest_legal_document(partial)
    assert result.unreadable_pages == [2, 3]
    assert any("no text layer" in w for w in result.warnings)
    assert any("Most pages" in w for w in result.warnings)


def test_bangla_glyph_corruption_is_warned():
    warnings = li._text_warnings([(3, "কাল্পনিক মমমমমমম শব্দ")], [], 1)
    assert any("Bangla font-encoding" in w for w in warnings)


def test_indexed_text_is_verbatim_source_text(tmp_path):
    path = tmp_path / "act.docx"
    path.write_bytes(make_docx(PLACEHOLDER_ACT))
    source_lines = set(PLACEHOLDER_ACT)
    for section in li.ingest_legal_document(path).sections:
        for line in section.content.splitlines():
            assert line in source_lines


def test_new_index_fields_reach_evidence_with_labels(repo, tmp_path):
    lines = ["Placeholder Rent Act, 2099", "UNOFFICIAL TRANSLATION — SELECTED PROVISIONS ONLY",
             "CHAPTER III", "DEPOSITS",
             "Section 12. Security deposit",
             "(1) A security deposit paid by the tenant must be returned to the tenant.",
             "The End", "A placeholder publisher note about security deposit tenant returns."]
    document_id = upload(repo, tmp_path, "rent act", lines, is_demo=False)
    stored = repo.get_document(document_id)
    assert stored["document_profile"]["text_status"] == "unofficial_translation"
    assert stored["extraction_warnings"]
    assert stored["source"]["verification_status"] == "pending_legal_review"

    def evidence(mode):
        report = er.retrieve_clause_evidence(
            rent_intake(), "Dhaka", mode=mode, jurisdiction="BD", repository=repo)
        return [i for c in report.clauses for i in c.retrieved_evidence]

    items = evidence("pending_review")
    assert items and all(i.section_heading != "Document end matter" for i in items)
    item = items[0]
    assert item.section_number == "12" and item.chapter == "CHAPTER III — DEPOSITS"
    assert item.provision_type == "statutory_text"
    assert item.text_status == "unofficial_translation"
    assert "UNVERIFIED" in item.source_label and "UNOFFICIAL translation" in item.source_label
    assert item.excerpt in stored["sections"][item.section_index]["content"]
    # Verified mode never falls back to pending-review sources
    assert evidence("verified") == []
    # Archived and deleted sources stay excluded
    repo.archive_document(document_id)
    assert evidence("pending_review") == []
    repo.restore_document(document_id)
    repo.delete_document(document_id, "Fictional rent act")
    assert evidence("pending_review") == []


def test_index_written_before_l2_still_retrievable(repo, tmp_path):
    document_id = upload(repo, tmp_path, "old act", RENT_LAW, is_demo=False)
    path = repo.index_dir / document_id / "v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("extraction_warnings", "document_profile"):
        data.pop(key)
    data["sections"] = [{k: s[k] for k in ("heading", "content", "page_start", "page_end")}
                        for s in data["sections"]]
    path.write_text(json.dumps(data), encoding="utf-8")
    repo.reclassify_document(document_id, "demo")
    report = er.retrieve_clause_evidence(rent_intake(), "Dhaka", mode="demo",
                                         jurisdiction="BD", repository=repo)
    items = [i for c in report.clauses for i in c.retrieved_evidence]
    assert items and items[0].section_number is None and items[0].text_status is None


def test_reindex_by_replace_keeps_classification_override(repo, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)          # stored as demo
    repo.reclassify_document(document_id, "pending_legal_review")
    pointer_before = json.loads((repo.index_dir / document_id / "current.json")
                                .read_text(encoding="utf-8"))
    v1_before = (repo.index_dir / document_id / "v1.json").read_bytes()
    record = repo.replace_document(document_id, tmp_path / "act.docx")
    pointer = json.loads((repo.index_dir / document_id / "current.json")
                         .read_text(encoding="utf-8"))
    assert record.version == 2 and record.verification_status == "pending_legal_review"
    assert pointer["classification"] == pointer_before["classification"]
    assert (repo.index_dir / document_id / "v1.json").read_bytes() == v1_before


UPLOADED_INDEXES = sorted((REAL_DATA / "legal_index").glob("*/v*.json"))


@pytest.mark.skipif(not UPLOADED_INDEXES, reason="no uploaded legal sources")
@pytest.mark.parametrize("index_path", UPLOADED_INDEXES,
                         ids=lambda p: p.parent.name[:8] + "-" + p.stem)
def test_uploaded_sources_reingest_from_temporary_copies(index_path, tmp_path):
    """Generic invariants on TEMP COPIES of whatever has been uploaded."""
    source = json.loads(index_path.read_text(encoding="utf-8"))["source"]
    original = REAL_DATA / source["stored_path"]
    if not original.is_file():
        pytest.skip("stored file missing")
    copy = tmp_path / ("copy" + original.suffix)
    copy.write_bytes(original.read_bytes())

    result = li.ingest_legal_document(copy)
    pages, _ = li.extract_document_pages(copy)
    source_lines = {ln.strip() for _, text in pages for ln in text.splitlines()}

    units = numbered(result.sections)
    assert units, "no statutory sections recognised"
    keys = [li._id_key(s.section_number) for s in units]
    assert keys == sorted(keys), "section numbers out of order"
    assert len(set(keys)) == len(keys), "duplicate section numbers"
    for section in result.sections:
        for line in section.content.splitlines():
            assert line.strip() in source_lines   # never altered or invented



# ------------------------------------------
# Phase L2.1: metadata correction (title, agreement type)
# ------------------------------------------

def edit_metadata(client, doc_id, headers=KEY, **body):
    current = client.get(f"/admin/legal-sources/{doc_id}",
                         headers=KEY).json()["source"]
    payload = {
        "title": current["title"],
        "agreement_type": current["agreement_type"],
        "expected_title": current["title"],
        "expected_agreement_type": current["agreement_type"],
        "confirm": True,
    }
    payload.update(body)
    payload = {k: v for k, v in payload.items() if v is not ...}
    return client.post(f"/admin/legal-sources/{doc_id}/metadata",
                       headers=headers, json=payload)


def pointer_of(repo, document_id):
    return json.loads(
        (repo.index_dir / document_id / "current.json").read_text(encoding="utf-8"))


def test_edit_metadata_preserves_files_index_history_and_state(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW, title="Wrong Title Act")
    repo.replace_document(document_id, tmp_path / "act.docx")   # v2
    repo.reclassify_document(document_id, "pending_legal_review")
    repo.archive_document(document_id)
    index_dir = repo.index_dir / document_id
    version_files = {p.name: p.read_bytes() for p in index_dir.glob("v*.json")}
    source_files = {p: (repo.data_dir / p).read_bytes()
                    for p in all_files(repo) if p.startswith("legal_sources/")}
    before = {v: repo.get_document(document_id, v) for v in (1, 2)}
    pointer_before = pointer_of(repo, document_id)

    response = edit_metadata(client, document_id, title="  Contract   Act, 1872 ",
                             agreement_type="service")
    assert response.status_code == 200, response.text
    doc = response.json()["document"]
    assert doc["title"] == "Contract Act, 1872"          # whitespace normalised
    assert doc["agreement_type"] == "service"
    assert doc["indexed_title"] == "Wrong Title Act"
    assert doc["indexed_agreement_type"] == "house_rent"
    assert doc["metadata_updated_at"]

    # Original files and version index files are byte-identical
    assert {p.name: p.read_bytes() for p in index_dir.glob("v*.json")} == version_files
    assert {p: (repo.data_dir / p).read_bytes() for p in all_files(repo)
            if p.startswith("legal_sources/")} == source_files

    # Everything except title / type is unchanged, on every version
    for v in (1, 2):
        after = repo.get_document(document_id, v)
        assert after["sections"] == before[v]["sections"]
        assert after["sha256"] == before[v]["sha256"]
        for key in ("document_id", "version", "uploaded_at", "stored_path",
                    "original_filename", "jurisdiction", "verification_status",
                    "is_demo", "reclassified_at", "archived", "archived_at",
                    "is_active"):
            assert after["source"][key] == before[v]["source"][key], key
        assert after["source"]["title"] == "Contract Act, 1872"
        assert after["source"]["indexed_title"] == "Wrong Title Act"
    assert repo.version_numbers(document_id) == [1, 2]

    # Pointer: prior keys (version, classification, archive) kept
    pointer = pointer_of(repo, document_id)
    for key, value in pointer_before.items():
        assert pointer[key] == value
    assert pointer["metadata"] == {"title": "Contract Act, 1872",
                                   "agreement_type": "service",
                                   "agreement_types": ["service"]}
    history = client.get(f"/admin/legal-sources/{document_id}/metadata-history",
                         headers=KEY).json()["history"]
    assert len(history) == 1
    assert history[0]["previous"] == {"title": "Wrong Title Act",
                                      "agreement_type": "house_rent",
                                      "agreement_types": ["house_rent"]}
    assert history[0]["new"] == {"title": "Contract Act, 1872",
                                 "agreement_type": "service",
                                 "agreement_types": ["service"]}
    assert history[0]["current_version"] == 2


def test_edit_metadata_history_accumulates_and_can_revert(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW, title="Original Title")
    assert edit_metadata(client, document_id, title="Second Title").status_code == 200
    assert edit_metadata(client, document_id, title="Original Title").status_code == 200
    source = repo.get_document(document_id)["source"]
    assert source["title"] == "Original Title"
    assert "indexed_title" not in source           # matches the index again
    assert [h["new"]["title"] for h in repo.metadata_history(document_id)] == [
        "Second Title", "Original Title"]


def test_edit_metadata_reflected_in_listing_and_filters(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW, title="house")
    edit_metadata(client, document_id, title="Contract Act, 1872",
                  agreement_type="service")
    listed = client.get("/admin/legal-sources/?q=contract", headers=KEY).json()
    assert [d["document_id"] for d in listed["documents"]] == [document_id]
    assert listed["documents"][0]["indexed_title"] == "house"
    assert client.get("/admin/legal-sources/?q=house", headers=KEY).json()["total"] == 0
    assert client.get("/admin/legal-sources/?agreement_type=service",
                      headers=KEY).json()["total"] == 1
    assert client.get("/admin/legal-sources/?agreement_type=house_rent",
                      headers=KEY).json()["total"] == 0


def test_edited_metadata_drives_retrieval_with_attribution(repo, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW, title="Mislabelled Act",
                         agreement_type="employment")

    def items():
        report = er.retrieve_clause_evidence(
            rent_intake(), "Dhaka", mode="demo", jurisdiction="BD", repository=repo)
        return [i for c in report.clauses for i in c.retrieved_evidence]

    assert items() == []                        # wrong agreement type

    repo.update_metadata(document_id, "Fictional Rent Rules Act", "house_rent",
                         "Mislabelled Act", "employment")
    found = items()
    assert found
    for item in found:
        assert item.source_title == "Fictional Rent Rules Act"
        assert item.source_title_at_indexing == "Mislabelled Act"
        assert item.metadata_updated_at is not None
        assert 'indexed as "Mislabelled Act"' in item.source_label
        assert item.source_label.startswith("DEMO SOURCE")
        # Stable citation: same document, version and section IDs
        assert item.section_id.startswith(f"{document_id}:v1:s")
    results = search_legal_sections("deposit", "BD", "house_rent", mode="demo",
                                    repository=repo)
    assert {r["document_title"] for r in results} == {"Fictional Rent Rules Act"}
    assert search_legal_sections("deposit", "BD", "employment", mode="demo",
                                 repository=repo) == []


def test_unedited_sources_have_no_correction_label(repo, tmp_path):
    upload(repo, tmp_path, "act", RENT_LAW)
    report = er.retrieve_clause_evidence(
        rent_intake(), "Dhaka", mode="demo", jurisdiction="BD", repository=repo)
    for item in (i for c in report.clauses for i in c.retrieved_evidence):
        assert item.source_title_at_indexing is None
        assert "corrected" not in item.source_label


def test_replace_after_edit_indexes_corrected_title_and_keeps_v1_attribution(
        repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW, title="Wrong Title")
    edit_metadata(client, document_id, title="Right Title")
    repo.replace_document(document_id, tmp_path / "act.docx")
    v2 = repo.get_document(document_id, 2)["source"]
    v1 = repo.get_document(document_id, 1)["source"]
    assert v2["title"] == "Right Title" and "indexed_title" not in v2
    assert v1["title"] == "Right Title" and v1["indexed_title"] == "Wrong Title"
    stored_v1 = json.loads((repo.index_dir / document_id / "v1.json")
                           .read_text(encoding="utf-8"))
    assert stored_v1["source"]["title"] == "Wrong Title"
    stored_v2 = json.loads((repo.index_dir / document_id / "v2.json")
                           .read_text(encoding="utf-8"))
    assert "indexed_title" not in stored_v2["source"]
    assert "metadata_updated_at" not in stored_v2["source"]
    # Deletion confirmation uses the corrected (current) title
    assert repo.deletion_plan(document_id)["title"] == "Right Title"


def test_edit_metadata_keeps_verified_status(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW, is_demo=False)
    set_verified(repo, document_id)
    response = edit_metadata(client, document_id, title="Verified Act, Corrected")
    assert response.status_code == 200
    assert response.json()["document"]["verification_status"] == "lawyer_verified"
    assert repo.get_document(document_id)["source"]["verification_status"] == (
        "lawyer_verified")


@pytest.mark.parametrize("body", [
    {"title": "ab"},
    {"title": "   "},
    {"title": "x" * 201},
    {"title": "Bad\x00Title"},
    {"title": "Bad\nTitle"},
    {"agreement_type": "lease"},
    {"agreement_type": ["house_rent", "service"]},   # no multi-category
    {"expected_agreement_type": "lease"},
    {"confirm": False},
    {"confirm": "yes"},
    {"confirm": ...},
    {"title": ...},
    {"verification_status": "lawyer_verified"},
    {"is_demo": False},
    {"document_id": "11111111-1111-4111-8111-111111111111"},
])
def test_edit_metadata_rejects_invalid_input(repo, client, tmp_path, body):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    pointer = pointer_of(repo, document_id)
    body.setdefault("title", "Valid New Title")
    response = edit_metadata(client, document_id, **body)
    assert response.status_code == 422, response.text
    assert pointer_of(repo, document_id) == pointer


def test_edit_metadata_conflicts(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW, title="Current Title")
    pointer = pointer_of(repo, document_id)
    # No change
    assert edit_metadata(client, document_id).status_code == 409
    # Stale form (values changed since it was opened)
    stale = edit_metadata(client, document_id, title="New Title",
                          expected_title="Older Title")
    assert stale.status_code == 409
    stale = edit_metadata(client, document_id, title="New Title",
                          expected_agreement_type="service")
    assert stale.status_code == 409
    assert pointer_of(repo, document_id) == pointer


@pytest.mark.parametrize("path", [
    "/admin/legal-sources/not-a-uuid/metadata",
    "/admin/legal-sources/..%2F..%2Fetc/metadata",
])
def test_edit_metadata_rejects_bad_ids(client, path):
    response = client.post(path, headers=KEY, json={
        "title": "Valid Title", "agreement_type": "service",
        "expected_title": "x", "expected_agreement_type": "service",
        "confirm": True})
    assert response.status_code in (404, 422)


def test_edit_metadata_unknown_document_is_404(client):
    missing = "11111111-1111-4111-8111-111111111111"
    response = client.post(f"/admin/legal-sources/{missing}/metadata", headers=KEY,
                           json={"title": "Valid Title", "agreement_type": "service",
                                 "expected_title": "x",
                                 "expected_agreement_type": "service",
                                 "confirm": True})
    assert response.status_code == 404
    assert client.get(f"/admin/legal-sources/{missing}/metadata-history",
                      headers=KEY).status_code == 404


def test_edit_metadata_is_admin_only(repo, client, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    pointer = pointer_of(repo, document_id)
    body = {"title": "New Title", "agreement_type": "service",
            "expected_title": "Fictional act", "expected_agreement_type": "house_rent",
            "confirm": True}
    url = f"/admin/legal-sources/{document_id}/metadata"
    for headers in ({}, {"X-Admin-Key": "wrong-key-0123456789abcdef0123456789"}):
        assert client.post(url, headers=headers, json=body).status_code == 403
        assert client.get(url + "-history", headers=headers).status_code == 403
    assert pointer_of(repo, document_id) == pointer

    # Browser session: CSRF header required for the change
    login(client)
    assert client.post(url, json=body).status_code == 403
    assert pointer_of(repo, document_id) == pointer
    assert client.post(url, headers=CSRF, json=body).status_code == 200


def test_edit_metadata_route_absent_when_admin_disabled(repo, monkeypatch, tmp_path):
    monkeypatch.setattr(legal_sources_route, "repository", repo)
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    client = make_client(admin_enabled=False)
    response = client.post(f"/admin/legal-sources/{document_id}/metadata",
                           headers=KEY, json={})
    assert response.status_code == 404


def test_repository_metadata_validation(repo, tmp_path):
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    pointer = pointer_of(repo, document_id)
    for title, kind in (("ab", "service"), ("Valid Title", "lease"),
                        ("Tab\tTitle", "service")):
        with pytest.raises((ValueError, LegalSourceConflict)):
            repo.update_metadata(document_id, title, kind,
                                 "Fictional act", "house_rent")
    with pytest.raises(ValueError):
        repo.update_metadata("../x", "Valid Title", "service", "a", "service")
    assert pointer_of(repo, document_id) == pointer


def test_invalid_stored_override_is_ignored(repo, tmp_path):
    """A hand-edited pointer can never inject an unsupported value."""
    document_id = upload(repo, tmp_path, "act", RENT_LAW)
    path = repo.index_dir / document_id / "current.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["metadata"] = {"title": "x", "agreement_type": "lease"}
    path.write_text(json.dumps(data), encoding="utf-8")
    source = repo.get_document(document_id)["source"]
    assert source["title"] == "Fictional act"
    assert source["agreement_type"] == "house_rent"
    assert repo.list_documents()[0].document_id == document_id
