"""
The admin "Manage legal sources" link lives on the home page only, and only
when the admin portal is enabled (TOR_LAW_ADMIN_ENABLED). It is never on
the review page or in the top navigation.
"""

import re

from fastapi.testclient import TestClient

from app.config import SecuritySettings
from app.main import create_app

ADMIN_KEY = "test-admin-key-not-real-0123456789abcdef"
ADMIN_HREF = 'href="/admin/laws"'


def client(admin_enabled: bool) -> TestClient:
    settings = (SecuritySettings(admin_enabled=True, admin_key=ADMIN_KEY)
                if admin_enabled else SecuritySettings())
    return TestClient(create_app(settings), base_url="https://testserver")


def nav(html: str) -> str:
    return re.search(r'<nav[^>]*aria-label="Main".*?</nav>', html, re.S).group(0)


def test_review_page_has_no_admin_link():
    for enabled in (True, False):
        html = client(enabled).get("/review").text
        assert ADMIN_HREF not in html
        assert "Manage legal sources" not in html
        assert "Manage Legal Sources" not in html
        assert "For administrators" not in html


def test_home_page_shows_admin_section_when_enabled():
    html = client(True).get("/").text
    assert "For administrators" in html
    assert "Manage legal sources" in html
    assert ("Upload and manage the Bangladesh law documents used for reviews "
            "(admin login required).") in html
    section = html[html.index("For administrators"):]
    assert ADMIN_HREF in section
    assert 'class="btn btn-outline-primary' in section
    # Not in the top navigation
    assert ADMIN_HREF not in nav(html)


def test_home_page_hides_admin_section_when_disabled():
    html = client(False).get("/").text
    assert ADMIN_HREF not in html
    assert "For administrators" not in html
    assert "Manage legal sources" not in html
