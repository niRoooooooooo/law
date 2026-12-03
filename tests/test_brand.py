"""Brand text comes from ONE config value (app.config.APP_NAME / APP_TAGLINE)."""

from pathlib import Path

from app import config
from app.config import templates
from tests.test_security import make_client

APP = Path(__file__).resolve().parents[1] / "app"


def test_changing_app_name_in_config_changes_it_everywhere(monkeypatch):
    monkeypatch.setattr(config, "APP_NAME", "Lawyer Buddy")
    monkeypatch.setattr(config, "APP_TAGLINE", "Read It Before You Sign.")
    client = make_client(client_host="127.0.0.1")
    pages = {path: client.get(path).text for path in ("/", "/review", "/admin/login")}
    pages["admin_laws"] = templates.get_template("admin_laws.html").render()
    from tests.fixtures.agent2_preview_mock import build_preview_context
    pages["results"] = templates.get_template("legal_analysis/results.html").render(
        **build_preview_context(), request=None)
    for name, html in pages.items():
        assert "Lawyer Buddy" in html, name
        assert "Tor Lawyer" not in html, name
    for name in ("/", "/review", "results"):
        assert "Read It Before You Sign." in pages[name], name
    assert "<title>Review an agreement · Lawyer Buddy</title>" in pages["/review"]


def test_no_hard_coded_app_name_in_templates_css_or_js():
    for folder, pattern in ((APP / "templates", "*.html"), (APP / "static", "*.css"),
                            (APP / "static", "*.js")):
        for path in folder.rglob(pattern):
            text = path.read_text(encoding="utf-8")
            assert "Tor Lawyer" not in text and "Lawyer Buddy" not in text, path
