"""Home page hero: ink drawing, brand text from config, and the calls to action."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from app import config
from app.config import SecuritySettings
from app.main import create_app

SVG = Path(__file__).resolve().parents[1] / "app" / "static" / "img" / "supreme-court-ink.svg"


def home(monkeypatch=None, name=None) -> str:
    if monkeypatch and name:
        monkeypatch.setattr(config, "APP_NAME", name)
    return TestClient(create_app(SecuritySettings())).get("/").text


def hero(html: str) -> str:
    return re.search(r'<section class="hm-hero.*?</section>', html, re.S).group(0)


def test_home_renders_the_ink_drawing():
    section = hero(home())
    assert re.search(r'<img class="hm-drawing" src="/static/img/supreme-court-ink\.svg[^"]*"', section)
    assert 'alt="Ink drawing of the Supreme Court of Bangladesh"' in section


def test_svg_file_is_line_art_only():
    svg = SVG.read_text(encoding="utf-8")
    assert len(svg.encode("utf-8")) < 25 * 1024
    assert 'role="img"' in svg
    assert 'aria-label="Ink drawing of the Supreme Court of Bangladesh"' in svg
    assert 'viewBox="0 0 620 210"' in svg
    assert 'fill="none"' in svg and 'stroke="#5C4636"' in svg
    assert "<image" not in svg and "<text" not in svg and "base64" not in svg


def test_hero_uses_app_name_from_config(monkeypatch):
    section = hero(home(monkeypatch, "Lawyer Buddy"))
    assert '<h1 class="hm-title" id="hm-title">Lawyer Buddy</h1>' in section
    assert "Tor Lawyer" not in section


def test_hero_links_and_disclaimer():
    section = hero(home())
    assert re.search(r'<a href="/review" class="btn btn-primary[^"]*">Review an agreement</a>', section)
    # Secondary button (not a text link) to the drafting flow
    assert re.search(r'<a href="/create-agreement" class="btn [^"]*hm-btn-secondary[^"]*">'
                     r'Create an agreement</a>', section)
    assert "or create one" not in section
    # Title-page look: no arrows or icons on the hero buttons
    assert "tl-arrow" not in section and "<svg" not in section
    assert section.index('href="/review"') < section.index('href="/create-agreement"')
    assert "Independent tool. Not affiliated with any court." in section
    assert "AGREEMENT REVIEW · BANGLADESH" in section.upper()


def test_red_pen_example_is_present():
    html = home()
    assert "We read the fine print with you" in html
    assert "BDT 45,000/-" in html and "hm-circle-ink" in html
    assert '<span class="hm-underline">the Owner may keep the deposit at the end of the tenancy</span>' in html
    assert "Every risky clause, marked up and explained in plain words." in html


def test_new_fonts_are_self_hosted():
    css = (SVG.parents[1] / "css" / "home.css").read_text(encoding="utf-8")
    fonts = SVG.parents[1] / "fonts"
    for name in re.findall(r'url\("/static/fonts/([^"]+)"\)', css):
        assert (fonts / name).is_file(), name
    assert "http" not in css


def test_flag_on_the_building_is_the_only_colour():
    svg = SVG.read_text(encoding="utf-8")
    colours = set(re.findall(r'(?:fill|stroke)="(#[0-9A-Fa-f]{6})"', svg))
    assert colours == {"#5C4636", "#006A4E", "#F42A41"}
    field = re.search(r'<path d="M([\d.]+) ([\d.]+)C[^"]*L([\d.]+) [\d.]+L?[^"]*?([\d.]+)Z" fill="#006A4E"', svg)
    disc = re.search(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="([\d.]+)" fill="#F42A41"', svg)
    assert field and disc
    x0, y0, x1 = float(field.group(1)), float(field.group(2)), float(field.group(3))
    length = x1 - x0
    cx, cy, r = (float(v) for v in disc.groups())
    assert abs(r - length / 5) < 0.11                      # disc radius 1/5 of the length
    assert abs((cx - x0) - length * 9 / 20) < 0.11         # disc centre 9/20 from the pole
    assert abs((cy - y0) - length * 6 / 10 / 2) < 0.11     # 10:6, disc vertically centred


def test_footer_credit_from_config_on_every_page(monkeypatch):
    from app import config as cfg
    app_client = TestClient(create_app(SecuritySettings()))
    for path in ("/", "/review", "/create-agreement"):
        assert f"Built by {cfg.APP_TEAM}" in app_client.get(path).text, path
    # Admin pages are standalone templates; they carry the same credit
    admin = TestClient(create_app(SecuritySettings(
        admin_enabled=True, admin_key="test-admin-key-not-real-0123456789abcdef")),
        base_url="https://testserver")
    assert f"Built by {cfg.APP_TEAM}" in admin.get("/admin/login").text
    monkeypatch.setattr(cfg, "APP_TEAM", "Team Example")
    assert "Built by Team Example" in app_client.get("/").text
    assert "Built by Team Example" in app_client.get("/review").text


def test_footer_credit_not_in_generated_pdfs():
    from app.drafting import builder
    from app.drafting.pdf import render_pdf
    from tests.test_drafting import FORMS
    form = builder.validate_form("service", FORMS["service"])
    document = builder.assemble("service", form, builder.fresh_conditions("service", form, None))
    pdf, _, _ = render_pdf(document)
    assert b"Built by" not in pdf
