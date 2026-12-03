
import os

# Set safe test values BEFORE app.main is imported, because
# app.main builds the module-level app at import time.
# load_dotenv() never overrides variables that are already set,
# so the real .env does not affect these tests.
os.environ["TOR_LAW_ADMIN_ENABLED"] = "0"
os.environ["TOR_LAW_ADMIN_KEY"] = "test-admin-key-not-real-0123456789abcdef"
os.environ["TOR_LAW_ADMIN_SESSION_MINUTES"] = "30"
os.environ["TOR_LAW_ADMIN_COOKIE_SECURE"] = "1"
os.environ["TOR_LAW_DEBUG"] = "0"

# Agent 2 results saved by tests never go to the real data/ folder
import tempfile  # noqa: E402

os.environ["TOR_LAW_ANALYSIS_RESULTS_DIR"] = tempfile.mkdtemp(prefix="tor-law-results-")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_evidence_repository(tmp_path, monkeypatch):
    """
    Phase 2R: evidence retrieval runs after every successful Agent 1
    request. Point it at an empty temporary repository so tests never
    read the real data/ folder (tests that need sources patch this).
    """
    from app.services import evidence_retrieval
    from app.services.legal_repository import LegalRepository

    repo = LegalRepository(data_dir=tmp_path / "evidence_repo")
    monkeypatch.setattr(evidence_retrieval, "get_repository", lambda: repo)
    return repo


@pytest.fixture(autouse=True)
def _no_real_query_translation(monkeypatch):
    """
    Pre-Agent 2: Bangla query translation calls the local Ollama model.
    Tests never do; a test needing translation passes a fake translator.
    """
    from app.services import query_preparation

    async def blocked(_batch):
        raise RuntimeError("Model calls are disabled in tests.")

    monkeypatch.setattr(query_preparation, "translate_with_ollama", blocked)


@pytest.fixture(autouse=True)
def _no_real_agent2_model(monkeypatch):
    """Agent 2 tests inject a fake chat function; the real one is blocked."""
    from app.agents import legal_analysis

    async def blocked(*_args, **_kwargs):
        raise RuntimeError("Model calls are disabled in tests.")

    async def no_op(*_args, **_kwargs):
        return None

    monkeypatch.setattr(legal_analysis, "chat_with_ollama", blocked)
    monkeypatch.setattr(legal_analysis, "free_other_models", no_op)
    monkeypatch.setattr(legal_analysis, "unload_model", no_op)

    # Agent 3 (verifier) has its own model access: blocked the same way
    from app.agents import verifier
    monkeypatch.setattr(verifier, "chat_with_ollama", blocked)
