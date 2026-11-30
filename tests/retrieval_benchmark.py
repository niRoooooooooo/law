"""
Pre-Agent 2 retrieval benchmark (manually reviewed, small).

Fictional clauses in English, Bangla and mixed Bangla/English. Each
case lists the sections a reviewer judged relevant after reading the
provisions in the six uploaded sources (pending legal review). Cases
with no expected sections cover topics the six-document repository
does not legislate on (unavailable legislation, not retrieval failure).

Scoring (conservative): a returned item counts as relevant only when
its (law, section) is in the expected set; anything else is counted as
irrelevant even if loosely related.

Run (reads the real repository read-only; translation uses the local
Ollama model configured for Agent 1):

    .venv/Scripts/python.exe -m tests.retrieval_benchmark            # both
    .venv/Scripts/python.exe -m tests.retrieval_benchmark offline    # no model
"""

import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass, field

from app.schemas.intake import ExtractedClause, IntakeResult
from app.services import evidence_retrieval as er
from app.services import query_preparation as qp

# Document IDs of the six uploaded sources (see final report)
LAWS = {
    "contract": {"abaee63e-ab3e-420f-9a8e-97323481e76f"},
    "rent": {"6ed7b53a-93fd-4b44-b1cb-f7bbd062fd0f"},
    "labour": {"7a3369d9-0122-4f61-9ed4-c36530eb98e6"},
    "labour_amendment": {"1d8d2f12-385d-4a78-be5b-b8344db788e7"},
    "arbitration": {"58e603c8-a486-469e-983b-71a409d45383",
                    "948142df-4ac0-4f69-bc49-2aeee1332240"},
}


@dataclass
class Case:
    case_id: str
    language: str          # en | bn | mixed
    agreement_type: str
    topic: str
    title: str
    text: str
    expected: set = field(default_factory=set)   # {(law, section)}


def _e(law, *sections):
    return {(law, s) for s in sections}


CASES = [
    # ---------------- House rent ----------------
    Case("H1", "en", "house_rent", "security deposit", "Security Deposit",
         "The Tenant shall pay the Landlord a security deposit equal to six "
         "months' rent in addition to the monthly rent before taking possession.",
         _e("rent", "10")),
    Case("H2", "en", "house_rent", "rent receipts", "Rent Receipts",
         "The Landlord shall issue a signed receipt to the Tenant for every "
         "rent payment received.", _e("rent", "13", "27")),
    Case("H3", "en", "house_rent", "rent increase", "Rent Increase",
         "The Landlord may increase the rent by 20 percent every year above "
         "the standard rent fixed for the premises.", _e("rent", "7", "15", "16")),
    Case("H4", "en", "house_rent", "eviction", "Eviction",
         "The Landlord may evict the Tenant at any time without a court order "
         "even if the Tenant pays rent regularly.", _e("rent", "18")),
    Case("H5", "en", "house_rent", "maintenance", "Repairs and Maintenance",
         "The Landlord shall carry out necessary repairs and shall not cut off "
         "water, electricity or other facilities enjoyed by the Tenant.",
         _e("rent", "24")),
    Case("H6", "bn", "house_rent", "security deposit", "জামানত",
         "ভাড়াটিয়া বাড়িওয়ালাকে মাসিক ভাড়ার অতিরিক্ত ছয় মাসের ভাড়ার সমপরিমাণ "
         "জামানত প্রদান করবেন।", _e("rent", "10")),
    Case("H7", "bn", "house_rent", "rent receipts", "ভাড়ার রসিদ",
         "বাড়িওয়ালা প্রতি মাসে ভাড়া গ্রহণের পর ভাড়াটিয়াকে স্বাক্ষরিত রসিদ "
         "প্রদান করবেন।", _e("rent", "13", "27")),
    Case("H8", "bn", "house_rent", "eviction", "উচ্ছেদ",
         "ভাড়াটিয়া নিয়মিত ভাড়া পরিশোধ করলেও বাড়িওয়ালা যেকোনো সময় আদালতের "
         "আদেশ ছাড়াই ভাড়াটিয়াকে উচ্ছেদ করতে পারবেন।", _e("rent", "18")),
    Case("H9", "bn", "house_rent", "maintenance", "মেরামত ও রক্ষণাবেক্ষণ",
         "বাড়িওয়ালা প্রয়োজনীয় মেরামত করবেন এবং ভাড়াটিয়ার পানি, বিদ্যুৎ ও "
         "গ্যাস সংযোগ বিচ্ছিন্ন করবেন না।", _e("rent", "24")),
    Case("H10", "bn", "house_rent", "rent increase", "ভাড়া বৃদ্ধি",
         "বাড়িওয়ালা প্রতি বছর মানসম্মত ভাড়ার চেয়ে ২০ শতাংশ ভাড়া বৃদ্ধি "
         "করতে পারবেন।", _e("rent", "7", "15", "16")),
    Case("H11", "mixed", "house_rent", "advance rent", "Advance rent",
         "ভাড়াটিয়া চুক্তি স্বাক্ষরের সময় 3 months advance rent প্রদান করবেন, "
         "যা মাসিক ভাড়ার সাথে সমন্বয় করা হবে।", _e("rent", "10")),
    Case("H12", "mixed", "house_rent", "rent receipts", "Rent payment",
         "মাসিক ভাড়া প্রতি মাসের ৫ তারিখের মধ্যে পরিশোধ করতে হবে এবং landlord "
         "প্রতিবার rent receipt দেবেন।", _e("rent", "13", "27")),
    Case("H13", "mixed", "house_rent", "termination by notice", "Termination",
         "যেকোনো পক্ষ ২ মাসের written notice দিয়ে এই চুক্তি terminate করতে "
         "পারবেন।", set()),   # notice-to-quit rules are not in the six sources
    # ---------------- Employment ----------------
    Case("E1", "en", "employment", "probation", "Probation Period",
         "The employee shall serve a probation period of six months, after "
         "which the employee may be confirmed as a permanent worker.",
         _e("labour", "4")),
    Case("E2", "en", "employment", "appointment letter", "Appointment Letter",
         "The employer shall issue an appointment letter and a photo identity "
         "card to the worker on joining.", _e("labour", "5")),
    Case("E3", "en", "employment", "resignation", "Resignation",
         "A permanent worker may resign by giving the employer 60 days' "
         "written notice, and the employer shall pay compensation for each "
         "completed year of service.", _e("labour_amendment", "13")),
    Case("E4", "en", "employment", "leave", "Unused Leave",
         "On termination or resignation, the employer shall pay wages for any "
         "annual leave not taken by the worker.", _e("labour", "11")),
    Case("E5", "en", "employment", "service book", "Service Book",
         "The employer shall maintain a service book for the worker at its "
         "own cost.", _e("labour", "6")),
    Case("E6", "en", "employment", "maternity (amendment)", "Maternity Leave",
         "A female worker shall be entitled to eight weeks of maternity "
         "benefit before and after childbirth.",
         _e("labour_amendment", "15", "16")),
    Case("E7", "en", "employment", "non-compete", "Non-Competition",
         "After leaving employment, the employee shall not carry on any "
         "competing trade or business in Bangladesh for five years.",
         _e("contract", "27")),
    Case("E8", "en", "employment", "lay-off (amendment)", "Lay-off",
         "If work is stopped for more than three working days, the workers "
         "shall be laid off and paid compensation.",
         _e("labour_amendment", "7")),
    Case("E9", "bn", "employment", "probation", "শিক্ষানবিশকাল",
         "শ্রমিকের শিক্ষানবিশকাল হবে ছয় মাস, এরপর তাকে স্থায়ী শ্রমিক হিসেবে "
         "নিয়োগ করা হবে।", _e("labour", "4")),
    Case("E10", "bn", "employment", "appointment letter", "নিয়োগপত্র",
         "নিয়োগকর্তা শ্রমিককে যোগদানের সময় নিয়োগপত্র ও ছবিযুক্ত পরিচয়পত্র "
         "প্রদান করবেন।", _e("labour", "5")),
    Case("E11", "bn", "employment", "resignation", "ইস্তফা",
         "স্থায়ী শ্রমিক ৬০ দিনের লিখিত নোটিশ দিয়ে চাকরি থেকে ইস্তফা দিতে "
         "পারবেন এবং প্রতি পূর্ণ বছরের চাকরির জন্য ক্ষতিপূরণ পাবেন।",
         _e("labour_amendment", "13")),
    Case("E12", "bn", "employment", "leave", "ছুটির মজুরি",
         "চাকরি অবসানের সময় শ্রমিকের পাওনা বাৎসরিক ছুটির জন্য মজুরি প্রদান "
         "করা হবে।", _e("labour", "11")),
    Case("E13", "mixed", "employment", "working hours", "Working hours",
         "শ্রমিকের দৈনিক কর্মঘণ্টা হবে ৮ ঘণ্টা and overtime will be paid at "
         "double rate.", set()),   # hours / overtime sections not in the selection
    Case("E14", "mixed", "employment", "compensation for breach", "Compensation",
         "Employer চুক্তি ভঙ্গ করলে employee ক্ষতির জন্য ক্ষতিপূরণ পাবেন।",
         _e("contract", "73")),
    # ---------------- Service / freelance ----------------
    Case("S1", "en", "service", "payment", "Payment Terms",
         "The client shall pay the service provider's invoice within 30 days "
         "of delivery; time of payment is of the essence.",
         _e("contract", "46", "47", "55")),
    Case("S2", "en", "service", "breach", "Liability for Breach",
         "If either party breaches this agreement, it shall compensate the "
         "other party for any loss or damage caused by the breach.",
         _e("contract", "73")),
    Case("S3", "en", "service", "penalty", "Liquidated Damages",
         "If the contractor delays delivery, a penalty of 5 percent of the "
         "contract price per week shall be payable.", _e("contract", "74")),
    Case("S4", "en", "service", "arbitration", "Arbitration",
         "Any dispute arising out of this agreement shall be referred to "
         "arbitration by a sole arbitrator.",
         _e("arbitration", "9", "10", "11", "12")),
    Case("S5", "en", "service", "termination", "Termination",
         "Either party may put an end to this contract if the other party "
         "refuses to perform its promise in its entirety.",
         _e("contract", "39", "75", "64", "62")),
    Case("S6", "en", "service", "restraint of legal proceedings",
         "No Court Proceedings",
         "The service provider shall not enforce any rights under this "
         "contract by legal proceedings in any court.", _e("contract", "28")),
    Case("S7", "bn", "service", "payment", "পারিশ্রমিক পরিশোধ",
         "সেবা প্রদানকারী কাজ সম্পন্ন করার ৩০ দিনের মধ্যে ক্লায়েন্ট পারিশ্রমিক "
         "পরিশোধ করবেন।", _e("contract", "46", "47", "55")),
    Case("S8", "bn", "service", "breach", "চুক্তি ভঙ্গ",
         "কোনো পক্ষ চুক্তি ভঙ্গ করলে অপর পক্ষের ক্ষতির জন্য ক্ষতিপূরণ দিতে "
         "বাধ্য থাকবে।", _e("contract", "73")),
    Case("S9", "bn", "service", "arbitration", "সালিশ",
         "এই চুক্তি থেকে উদ্ভূত যেকোনো বিরোধ একজন সালিশকারীর মাধ্যমে সালিশে "
         "নিষ্পত্তি করা হবে।", _e("arbitration", "9", "10", "11", "12")),
    Case("S10", "mixed", "service", "penalty", "Late delivery জরিমানা",
         "Service provider দেরিতে delivery দিলে প্রতি সপ্তাহে চুক্তিমূল্যের "
         "৫% জরিমানা দিতে হবে।", _e("contract", "74")),
    Case("S11", "mixed", "service", "dispute resolution", "Dispute resolution",
         "যেকোনো dispute প্রথমে আলোচনার মাধ্যমে, তারপর arbitration এর মাধ্যমে "
         "নিষ্পত্তি হবে।", _e("arbitration", "9", "10", "22")),
    # ---------------- Vehicle rental (classified as service) ----------------
    Case("V1", "en", "service", "vehicle return / damage", "Vehicle Return",
         "The hirer shall return the vehicle on the agreed date in the same "
         "condition and shall be responsible for loss or damage caused by "
         "the hirer's negligence.", _e("contract", "151", "152", "160", "161")),
    Case("V2", "bn", "service", "vehicle return / damage", "গাড়ি ফেরত",
         "ভাড়াগ্রহীতা নির্ধারিত তারিখে গাড়িটি একই অবস্থায় ফেরত দেবেন এবং "
         "অবহেলার কারণে ক্ষতির জন্য দায়ী থাকবেন।",
         _e("contract", "151", "152", "160", "161")),
    Case("V3", "en", "service", "vehicle registration", "Registration and Tax",
         "The owner shall keep the vehicle's registration, fitness "
         "certificate and road tax up to date.", set()),   # no motor-vehicle law
    # ---------------- Irrelevant clause ----------------
    Case("N1", "en", "house_rent", "signatures (irrelevant)", "Signatures",
         "Signed by both parties in the presence of two witnesses.", set()),
]


def _law_of(document_id):
    return next((law for law, ids in LAWS.items() if document_id in ids), "?")


def run(*, translate: bool, repository=None, limit: int = 5) -> dict:
    repo = repository or er.get_repository()
    rows, times, calls, failures = [], [], 0, 0

    for case in CASES:
        intake = IntakeResult(
            agreement_type=case.agreement_type, language=case.language,
            clauses=[ExtractedClause(title=case.title, exact_text=case.text)])
        started = time.perf_counter()
        prepared = asyncio.run(qp.prepare_clause_queries(
            intake, case.text, sources_available=True, translate=translate))
        report = er.retrieve_clause_evidence(
            intake, case.text, mode="pending_review", jurisdiction="BD",
            per_clause_limit=limit, repository=repo, prepared_queries=prepared)
        times.append(time.perf_counter() - started)
        calls += prepared.llm_calls
        clause = report.clauses[0]
        prep = clause.query_preparation
        failures += prep.translation_status == "failed"

        results = [(_law_of(i.source_document_id), i.section_number)
                   for i in clause.retrieved_evidence]
        relevant = [r in case.expected for r in results]
        first_hit = next((n for n, ok in enumerate(relevant, 1) if ok), None)
        rows.append({
            "case": case.case_id, "language": case.language,
            "agreement_type": case.agreement_type, "topic": case.topic,
            "expected": sorted(f"{l} s.{s}" for l, s in case.expected) or ["(none in repository)"],
            "retrieved": [f"{l} s.{s}" for l, s in results],
            "rank_of_first_relevant": first_hit,
            "irrelevant_returned": sum(1 for ok in relevant if not ok),
            "missed": bool(case.expected) and first_hit is None,
            "translation_status": prep.translation_status,
        })

    def metrics(subset):
        supported = [r for r in subset if r["expected"] != ["(none in repository)"]]
        unsupported = [r for r in subset if r["expected"] == ["(none in repository)"]]
        n = len(supported)
        hit = lambda k: sum(1 for r in supported
                            if r["rank_of_first_relevant"] and r["rank_of_first_relevant"] <= k)
        return {
            "cases": len(subset), "supported": n,
            "top1": round(hit(1) / n, 3) if n else None,
            "recall@3": round(hit(3) / n, 3) if n else None,
            "recall@5": round(hit(5) / n, 3) if n else None,
            "unsupported_cases": len(unsupported),
            "unsupported_with_results": sum(1 for r in unsupported if r["retrieved"]),
            "irrelevant_items": sum(r["irrelevant_returned"] for r in subset),
            "returned_items": sum(len(r["retrieved"]) for r in subset),
        }

    return {
        "translate": translate,
        "model": qp.translation_model() if translate else None,
        "per_language": {lang: metrics([r for r in rows if r["language"] == lang])
                         for lang in ("en", "bn", "mixed")},
        "overall": metrics(rows),
        "cross_language": metrics([r for r in rows if r["language"] != "en"]),
        "llm_calls": calls,
        "translation_failures": failures,
        "avg_seconds_per_clause": round(statistics.mean(times), 3),
        "rows": rows,
    }


if __name__ == "__main__":
    modes = sys.argv[1:] or ["offline", "translated"]
    for mode in modes:
        print(json.dumps(run(translate=mode == "translated"),
                         ensure_ascii=False, indent=1))
