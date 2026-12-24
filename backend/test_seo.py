"""Search and link-preview setup: robots.txt, the sitemap, noindex on private
pages, preview tags, and the tutor page's structured data. No API calls."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api

WEB = Path(__file__).resolve().parent.parent / "web"
TUTOR = (WEB / "tutor.html").read_text(encoding="utf-8")
PAGES = {"/": "landing.html", "/start": "index.html",
         "/student": "student.html", "/tutor": "tutor.html"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api.store, "DEFAULT_PATH", tmp_path / "ownit.db")
    return TestClient(api.app)


def test_robots_allows_the_site_and_points_at_the_sitemap(client):
    text = client.get("/robots.txt").text
    assert "Allow: /" in text and "Disallow: /api/" in text
    assert "Sitemap: https://ownitmaths.com/sitemap.xml" in text
    # Not blocked here, or crawlers would never see the noindex header.
    assert "/admin" not in text


def test_the_sitemap_lists_the_public_pages_and_nothing_else(client):
    response = client.get("/sitemap.xml")
    assert response.headers["content-type"].startswith("application/xml")
    listed = re.findall(r"<loc>https://ownitmaths.com([^<]*)</loc>", response.text)
    assert listed == list(api.PUBLIC_PAGES) == list(PAGES)
    assert "admin" not in response.text and "/api" not in response.text


def test_every_listed_page_really_is_served(client):
    for path in api.PUBLIC_PAGES:
        assert client.get(path).status_code == 200, path


@pytest.mark.parametrize("path", ["/admin/feedback", "/admin/email",
                                  "/admin/numbers", "/admin/bank.jsonl", "/api/health"])
def test_private_pages_say_noindex(client, path):
    assert client.get(path).headers.get("x-robots-tag") == "noindex, nofollow"


def test_public_pages_are_not_noindexed(client):
    for path in PAGES:
        assert "x-robots-tag" not in client.get(path).headers, path


@pytest.mark.parametrize("path,name", PAGES.items())
def test_every_public_page_has_a_link_preview(path, name):
    page = (WEB / name).read_text(encoding="utf-8")
    url = "https://ownitmaths.com" + path
    assert f'<link rel="canonical" href="{url}">' in page
    assert f'<meta property="og:url" content="{url}">' in page
    for tag in ('property="og:title"', 'property="og:description"',
                'name="twitter:card"', 'name="description"'):
        assert tag in page, tag


def test_tutor_title_description_and_heading_are_erics_words():
    assert ("<title>Online Maths Tutor | GCSE, A-level &amp; Further Maths | "
            "Eric Ezenwa</title>") in TUTOR
    assert ('<meta name="description" content="One-to-one online Maths tutoring '
            'for GCSE, A-level and Further Maths, &pound;25 an hour. AQA, Edexcel '
            'and OCR. English to GCSE too.">') in TUTOR
    assert "<h1>Online Maths and English tutor</h1>" in TUTOR
    hero = TUTOR.split('<header class="hero">', 1)[1].split("</header>", 1)[0]
    assert "Eric Ezenwa" in hero  # his name stays near the top


def test_the_tutor_preview_uses_his_photo():
    assert '<meta property="og:image" content="https://ownitmaths.com/eric.jpg">' in TUTOR
    assert '<meta name="twitter:image" content="https://ownitmaths.com/eric.jpg">' in TUTOR


def _structured():
    raw = re.search(r'<script type="application/ld\+json">(.*?)</script>', TUTOR, re.S).group(1)
    return json.loads(raw)


def test_structured_data_is_a_person_and_a_service():
    kinds = [node["@type"] for node in _structured()["@graph"]]
    assert kinds == ["Person", "Service"]


def _keys_and_types(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key.lower()
            if key == "@type":
                yield str(value).lower()
            yield from _keys_and_types(value)
    elif isinstance(node, list):
        for item in node:
            yield from _keys_and_types(item)


def test_structured_data_has_no_ratings_and_no_location():
    names = set(_keys_and_types(_structured()))
    for banned in ("aggregaterating", "rating", "review", "address", "geo",
                   "areaserved", "location", "postaladdress", "place"):
        assert banned not in names, banned


def test_every_fact_in_the_structured_data_is_on_the_page():
    person, service = _structured()["@graph"]
    visible = re.sub(r"<[^>]+>", " ", TUTOR.split("<body>", 1)[1])
    visible = " ".join(visible.replace("&pound;", "\u00a3").replace("&middot;", " ").split())
    assert person["name"] in visible
    assert "drericezenwa@gmail.com" in visible
    assert "Coventry University" in visible
    for degree in ("MSc Data Science and Computational Intelligence", "BSc (Hons) Computer Science"):
        assert degree in visible
    assert "Further Maths" in visible and "Key Stage 3 to GCSE" in visible
    price = service["offers"]["priceSpecification"]
    assert (price["price"], price["priceCurrency"]) == ("25", "GBP")
    assert "\u00a325 per hour" in visible
    hours = service["hoursAvailable"]
    assert hours["dayOfWeek"][0] == "Monday" and hours["dayOfWeek"][-1] == "Saturday"
    assert "Monday to Saturday" in visible and "9am to 8pm" in visible
