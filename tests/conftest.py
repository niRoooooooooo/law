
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
