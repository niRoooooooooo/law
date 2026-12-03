"""
Simplified user flow: upload -> one background job (Agent 1 -> retrieval
-> ONE role question -> Agent 2 -> Agent 3) -> results, flags first.

Every model is a FAKE (Agent 1 is replaced at its module; Agents 2 and 3
use the fakes from their own tests).
"""

import asyncio
import io
import json
import time

import pytest
from docx import Document

from app.agents import intake as intake_agent
from app.agents import legal_analysis as la
from app.agents import verifier as v
from app.schemas.intake import ExtractedClause, IntakeResult
from app.services import analysis_flow, party_roles
from tests.test_agent2 import FakeChat, model_finding, part_b_reply, summary_reply
from tests.test_agent3 import FakeVerifier, ok
from tests.test_security import make_client


AGREEMENT_LINES = [
    "HOUSE RENT AGREEMENT",
    "This agreement is made between Makhan Lal Roy, son of Late Hari Roy, "
    "address: 12 Lake Road, Dhaka (First Party) and Rahim Uddin, S/O Karim Uddin, "
    "Vill Sonapur (Second Party).",
    "1. Rent: The Second Party shall pay rent of BDT 15,000 by the 5th of each month.",
    "2. Repairs: The First Party has to repair the roof within 7 days of notice.",
]
PARTIES = ["Makhan Lal Roy, son of Late Hari Roy, address: 12 Lake Road, Dhaka",
           "Rahim Uddin, S/O Karim Uddin, Vill Sonapur"]
CLAUSES = [("Rent", AGREEMENT_LINES[2][9:]), ("Repairs", AGREEMENT_LINES[3][12:])]


def docx_bytes(lines=AGREEMENT_LINES) -> bytes:
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def fake_agent1(monkeypatch, parties=PARTIES, calls=None):
    async def run(text, hint):
        if calls is not None:
            calls.append(text)
        return IntakeResult(
            agreement_type="house_rent", language="en", user_role="unknown",
            parties=list(parties),
            clauses=[ExtractedClause(title=t, exact_text=x) for t, x in CLAUSES],
            clarification_questions=["Which party do you represent in this agreement?"])
    monkeypatch.setattr(intake_agent, "run_intake_agent", run)


def fakes(monkeypatch):
    chat = FakeChat({"findings": [model_finding("clause-1", "red")]},
                    {"findings": [model_finding("clause-2", "green")]},
                    part_b_reply(), summary_reply())
    monkeypatch.setattr(la, "chat_with_ollama", chat)
    check = FakeVerifier(ok(), ok(side="yes"), ok())
    monkeypatch.setattr(v, "chat_with_ollama", check)
    return chat, check


def wait(client, url, stop=("needs_role", "done", "failed", "expired")):
    status = {}
    for _ in range(300):
        status = client.get(url).json()
        if status["status"] in stop:
            return status
        time.sleep(0.03)
    return status


def upload(client, data=None):
    return client.post("/analysis/start", data={"agreement_type": "house_rent"},
                       files={"document": ("agreement.docx", data or docx_bytes(),
                                           "application/vnd.openxmlformats-officedocument."
                                           "wordprocessingml.document")},
                       follow_redirects=False)


# ------------------------------------------
# Upload page
# ------------------------------------------

def test_upload_page_is_file_only_with_no_role_question():
    html = make_client(client_host="127.0.0.1").get("/review").text
    assert 'action="/analysis/start"' in html and 'type="file"' in html
    assert "<textarea" not in html and "paste" not in html.lower()
    assert 'name="user_role"' not in html and 'name="party_label"' not in html
    assert "/intake/analyze" not in html            # old page not linked


# ------------------------------------------
# Party names
# ------------------------------------------

@pytest.mark.parametrize("raw, short", [
    ("Makhan Lal Roy, son of Late Hari Roy, address: Dhaka", "Makhan Lal Roy"),
    ("Mr. Alpha Bravo S/O Charlie, Vill Kilo", "Mr. Alpha Bravo"),
    ("মাখন লাল রায়, পিতা: হরি রায়, সাং: ঢাকা", "মাখন লাল রায়"),
    ("Kamal Fictional age 45 years NID 1234567", "Kamal Fictional"),
    ("শ্রীমতী রীতা দাস, স্বামী: সুনীল দাস", "শ্রীমতী রীতা দাস"),
    ("Md. Rahim Uddin residing at 5 Lake Road", "Md. Rahim Uddin"),
    ("One Two Three Four Five Six Seven Eight", "One Two Three Four Five Six"),
])
def test_short_party_name(raw, short):
    assert party_roles.short_party_name(raw) == short


def test_label_matching_uses_the_short_name_first():
    text = " ".join(AGREEMENT_LINES)
    assert party_roles.label_for_party(PARTIES[0], [PARTIES[1]], text) == "First Party"
    assert party_roles.label_for_party(PARTIES[1], [PARTIES[0]], text) == "Second Party"


# ------------------------------------------
# The one role question
# ------------------------------------------

def test_role_options_one_per_party_plus_not_a_party():
    text = " ".join(AGREEMENT_LINES)
    options = analysis_flow.role_options(PARTIES, text)
    assert [o["text"] for o in options] == [
        "First Party — Makhan Lal Roy", "Second Party — Rahim Uddin",
        "I'm not either party (just checking)"]
    bn = ["মাখন লাল রায়, পিতা: হরি রায়", "রহিম উদ্দিন, পিতা: করিম"]
    bn_text = "এই চুক্তি মাখন লাল রায় (প্রথম পক্ষ) এবং রহিম উদ্দিন (দ্বিতীয় পক্ষ) এর মধ্যে।"
    assert [o["text"] for o in analysis_flow.role_options(bn, bn_text)][:2] == [
        "প্রথম পক্ষ (First Party) — মাখন লাল রায়", "দ্বিতীয় পক্ষ (Second Party) — রহিম উদ্দিন"]
    # No label in the text: First / Second Party by Agent 1's order
    assert [o["label"] for o in analysis_flow.role_options(["A Person", "B Person"], "x")][:2] \
        == ["First Party", "Second Party"]


def test_choice_sets_role_note_and_context_with_short_names():
    options = analysis_flow.role_options(PARTIES, " ".join(AGREEMENT_LINES))
    chosen = analysis_flow.apply_choice(options, "party-1")
    assert chosen["user_role"] == "Second Party — Rahim Uddin"
    assert chosen["context"] == {"name": "Rahim Uddin", "label": "Second Party",
                                 "other_name": "Makhan Lal Roy", "other_label": "First Party"}
    assert "called 'Second Party'" in chosen["note"] and "S/O" not in chosen["note"]
    none = analysis_flow.apply_choice(options, "none")
    assert none["context"] is None and "weaker party" in none["note"]
    assert analysis_flow.apply_choice(options, "party-9") is None


def test_upload_to_results_with_one_role_question(monkeypatch):
    agent1_calls = []
    fake_agent1(monkeypatch, calls=agent1_calls)
    chat, check = fakes(monkeypatch)
    with make_client(client_host="127.0.0.1") as client:
        started = upload(client)
        assert started.status_code == 303
        view_url = started.headers["location"]
        assert view_url.startswith("/legal-analysis/jobs/") and view_url.endswith("/view")
        status_url = view_url[:-len("/view")]

        asked = wait(client, status_url)
        assert asked["status"] == "needs_role" and asked["phase"] == "role"
        assert asked["progress"]["text"] == "Which side are you in this agreement?"
        page = client.get(view_url).text
        assert page.count("Which side are you in this agreement?") == 1
        assert page.count('name="choice"') == 3
        assert "First Party — Makhan Lal Roy" in page and "son of" not in page
        assert chat.calls == []                        # paused before Agent 2

        answered = client.post(f"{status_url}/role", data={"choice": "party-0"},
                               follow_redirects=False)
        assert answered.status_code == 303
        done = wait(client, status_url, stop=("done", "failed", "expired"))
        assert done["status"] == "done", done
        html = client.get(view_url).text

    assert len(agent1_calls) == 1                      # Agent 1 ran inside the job
    note = json.loads(chat.calls[0]["messages"][1]["content"])["agreement"]["role_note"]
    assert "You are reviewing for Makhan Lal Roy, called 'First Party'" in note
    assert "called 'First Party'" in check.calls[0]["role_note"]      # Agent 3 too
    assert done["result"]["user_role"] == "First Party — Makhan Lal Roy"
    # 7c: per-agent model calls and seconds saved with the result (not shown)
    timings = done["result"]["timings"]
    assert timings["agent1"]["calls"] == 1 and timings["agent2"]["calls"] == 4
    assert timings["agent3"]["calls"] >= 1 and "total_seconds" in timings
    assert "total_seconds" not in html and "Agent 2:" not in html

    # Results: verdict -> overall summary -> flags; summary button; no check shown
    assert html.index("Overall:") < html.index("la-overall-summary") < html.index("la-panels")
    assert "See agreement summary" in html
    for hidden in ("Second check", "Checked:", "Adjusted after", "Originally:", "✅", "⚠️",
                   "🔎", "⏸", "Agent 3", "verifier", "double-check", "Double-check"):
        assert hidden not in html, hidden


def test_agreement_summary_shows_agent1_extraction(monkeypatch):
    fake_agent1(monkeypatch)
    fakes(monkeypatch)
    with make_client(client_host="127.0.0.1") as client:
        view_url = upload(client).headers["location"]
        status_url = view_url[:-len("/view")]
        wait(client, status_url)
        client.post(f"{status_url}/role", data={"choice": "party-1"})
        wait(client, status_url, stop=("done", "failed"))
        html = client.get(view_url).text
    summary = html[html.index('id="la-agreement-summary"'):]
    assert "You are</dt>" in summary and "Second Party — Rahim Uddin" in summary
    assert ">Makhan Lal Roy" in summary and "Full details" in summary
    assert "son of Late Hari Roy" in summary            # under the toggle only
    assert "The Second Party shall pay rent of BDT 15,000" in summary
    # Agent 1's role question is not repeated (the user already answered it)
    assert "Which party do you represent in this agreement?" not in summary
    assert "House rent" in summary and "English" in summary


def test_saved_json_keeps_the_internal_check(monkeypatch):
    from app.services.analysis_jobs import analysis_results_dir
    fake_agent1(monkeypatch)
    fakes(monkeypatch)
    with make_client(client_host="127.0.0.1") as client:
        view_url = upload(client).headers["location"]
        status_url = view_url[:-len("/view")]
        wait(client, status_url)
        client.post(f"{status_url}/role", data={"choice": "party-0"})
        wait(client, status_url, stop=("done", "failed"))
    job_id = status_url.rsplit("/", 1)[-1]
    saved = json.loads((analysis_results_dir() / f"{job_id}.json").read_text(encoding="utf-8"))
    assert saved["result"]["verification_status"] == "done"
    assert all(f["verification"]["original_risk_level"] for f in saved["result"]["findings"])
    assert saved["result"]["timings"]["agent2"]["calls"] == 4


def test_not_either_party_and_single_party(monkeypatch):
    fake_agent1(monkeypatch)
    chat, _ = fakes(monkeypatch)
    with make_client(client_host="127.0.0.1") as client:
        view_url = upload(client).headers["location"]
        status_url = view_url[:-len("/view")]
        wait(client, status_url)
        client.post(f"{status_url}/role", data={"choice": "none"})
        done = wait(client, status_url, stop=("done", "failed"))
    assert done["result"]["user_role"] == "Not a party (just checking)"
    note = json.loads(chat.calls[0]["messages"][1]["content"])["agreement"]["role_note"]
    assert "weaker party" in note

    # Exactly one party: no question, that party is the user
    fake_agent1(monkeypatch, parties=[PARTIES[0]])
    fakes(monkeypatch)
    with make_client(client_host="127.0.0.1") as client:
        view_url = upload(client).headers["location"]
        done = wait(client, view_url[:-len("/view")], stop=("done", "failed", "needs_role"))
    assert done["status"] == "done"
    assert done["result"]["user_role"].endswith("— Makhan Lal Roy")


def test_paused_job_expires_with_upload_again_message():
    from app.services.analysis_jobs import JobStore

    async def scenario():
        store = JobStore()

        async def runner(job, flow):
            await analysis_flow.run_pipeline(job, flow, role_wait_seconds=0.05)

        async def agent1(text, hint):
            return IntakeResult(agreement_type="house_rent", language="en",
                                parties=PARTIES, clauses=[ExtractedClause(
                                    title=t, exact_text=x) for t, x in CLAUSES])
        import unittest.mock as mock
        with mock.patch.object(intake_agent, "run_intake_agent", agent1):
            job = store.start_flow("k" * 32, analysis_flow.FlowInput(
                agreement_text=" ".join(AGREEMENT_LINES)), runner)
            await job.task
        return job

    job = asyncio.run(scenario())
    assert job.status == "expired"
    assert job.error == analysis_flow.EXPIRED_MESSAGE
    from app.config import templates
    from app.services.analysis_view import FLAG_META
    html = templates.get_template("legal_analysis/results.html").render(
        request=None, flag_meta=FLAG_META,
        job={"status": "expired", "error": job.error, "status_url": "/x"})
    assert "upload the agreement again" in html.lower() and 'href="/review"' in html


def test_progress_wording_never_mentions_the_check():
    from types import SimpleNamespace
    steps = [SimpleNamespace(status="running", phase="reading", done=0, total=0),
             SimpleNamespace(status="needs_role", phase="role", done=0, total=0),
             SimpleNamespace(status="running", phase="checking", done=2, total=5),
             SimpleNamespace(status="running", phase="finishing", done=1, total=9)]
    texts = [analysis_flow.progress_view(s)["text"] for s in steps]
    assert texts == ["Reading your agreement…", "Which side are you in this agreement?",
                     "Checking each clause… (2 of 5)", "Finishing up…"]
    percents = [analysis_flow.progress_view(s)["percent"] for s in steps]
    assert percents == sorted(percents)
    assert not any("check" in t.lower() and "clause" not in t.lower() for t in texts)


def test_agent3_failure_still_shows_agent2_results(monkeypatch):
    fake_agent1(monkeypatch)
    fakes(monkeypatch)

    async def broken(*_args, **_kwargs):
        raise RuntimeError("verifier down")
    monkeypatch.setattr(v, "deterministic_checks", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("crash")))
    with make_client(client_host="127.0.0.1") as client:
        view_url = upload(client).headers["location"]
        status_url = view_url[:-len("/view")]
        wait(client, status_url)
        client.post(f"{status_url}/role", data={"choice": "party-0"})
        done = wait(client, status_url, stop=("done", "failed"))
        html = client.get(view_url).text
    assert done["status"] == "done"
    assert done["result"]["verification_status"] == "failed"
    assert "Avoid signing as written" in html and "second check" not in html.lower()


def test_upload_route_keeps_ai_access_rules():
    remote = make_client(client_host="203.0.113.9")
    assert upload(remote).status_code == 503
    with make_client(client_host="127.0.0.1") as client:
        bad = client.post("/analysis/start", data={"agreement_type": "house_rent"},
                          files={"document": ("a.txt", b"hello", "text/plain")})
        assert bad.status_code == 400 and "Only PDF and DOCX" in bad.text


def test_items_7a_7b_still_hold():
    """7a contradiction never downgraded by the model; 7b too_mild ignored
    on the other side's duty (full tests in test_agent3)."""
    from tests import test_agent3 as t3
    t3.test_1_model_never_downgrades_a_contradiction()
    t3.test_3_too_mild_is_ignored_on_the_other_sides_duty()


def test_bare_role_word_before_a_name_is_the_label():
    text = ("এই চুক্তি ঢাকা, বাংলাদেশে বাড়িওয়ালা জনাব কাল্পনিক রহমান এবং "
            "ভাড়াটিয়া জনাব কাল্পনিক হোসেনের মধ্যে সম্পাদিত হলো।")
    options = analysis_flow.role_options(["জনাব কাল্পনিক রহমান", "জনাব কাল্পনিক হোসেন"], text)
    assert [o["text"] for o in options][:2] == [
        "বাড়িওয়ালা — জনাব কাল্পনিক রহমান", "ভাড়াটিয়া — জনাব কাল্পনিক হোসেন"]
    en = "This agreement is between the Landlord Mr. Arif Hasan and the Tenant Ms. Nila Rahman."
    assert [o["label"] for o in analysis_flow.role_options(
        ["Mr. Arif Hasan", "Ms. Nila Rahman"], en)][:2] == ["Landlord", "Tenant"]
