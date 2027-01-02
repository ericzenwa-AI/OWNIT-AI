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
         "/student": "student.html", "/tutor": "tutor.html",
         "/learn/multiplying-decimals": "learn/multiplying-decimals.html"}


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
            'for GCSE, A-level and Further Maths, &pound;35 an hour. AQA, Edexcel '
            'and OCR. English to GCSE too.">') in TUTOR
    assert ('<h1>Stuck on GCSE or <span class="nb">A-level</span> Maths? I find what&rsquo;s missing '
            "and we fix it.</h1>") in TUTOR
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
    assert (price["price"], price["priceCurrency"]) == ("35", "GBP")
    assert "\u00a335 per hour" in visible
    hours = service["hoursAvailable"]
    assert hours["dayOfWeek"][0] == "Monday" and hours["dayOfWeek"][-1] == "Saturday"
    assert "Monday to Saturday" in visible and "9am to 8pm" in visible


# ---- the fonts, stored on this site -------------------------------------------

ALL_PAGES = [WEB / name for name in PAGES.values()]


def test_no_page_fetches_fonts_from_google():
    for page in ALL_PAGES:
        text = page.read_text(encoding="utf-8")
        assert "fonts.googleapis.com" not in text and "fonts.gstatic.com" not in text, page.name


def test_every_font_a_page_names_is_served_with_its_licence(client):
    for page in ALL_PAGES:
        text = page.read_text(encoding="utf-8")
        for name in set(re.findall(r"/fonts/([a-z-]+\.woff2)", text)):
            response = client.get(f"/fonts/{name}")
            assert response.status_code == 200, name
            assert response.headers["content-type"] == "font/woff2"
            assert response.content[:4] == b"wOF2"
            assert "max-age=" in response.headers["cache-control"]
        assert "font-display: swap;" in text, page.name
    for family in ("GoogleSans", "GoogleSansCode", "Outfit"):
        licence = client.get(f"/fonts/OFL-{family}.txt")
        assert licence.status_code == 200
        assert "SIL Open Font License, Version 1.1" in licence.text


@pytest.mark.parametrize("name", ["../api.py", "..%2Fapi.py", "x.ttf", "OFL.txt.bak", ".env"])
def test_only_font_files_are_served_from_fonts(client, name):
    assert client.get(f"/fonts/{name}").status_code == 404


# ---- /learn ------------------------------------------------------------------------

LEARN = (WEB / "learn" / "multiplying-decimals.html").read_text(encoding="utf-8")


def _learn_text():
    body = LEARN.split("<body>", 1)[1].split("<script>", 1)[0]
    text = re.sub(r"<[^>]+>", " ", body)
    for entity, char in (("&times;", "\u00d7"), ("&rsquo;", "\u2019")):
        text = text.replace(entity, char)
    return " ".join(text.split())


def test_the_learn_page_is_erics_text_word_for_word():
    text = _learn_text()
    for line in (
        "Why is 0.3 \u00d7 0.2 = 0.06 and not 0.6?",
        "0.3 \u00d7 0.2 = 0.06 .",
        "A common wrong answer is 0.6. You do 3 \u00d7 2 = 6 , then keep one decimal "
        "place, because the question looks like it has one.",
        "Why it\u2019s 0.06",
        "0.3 is 3 tenths. 0.2 is 2 tenths. A tenth of a tenth is a hundredth. So "
        "3 tenths \u00d7 2 tenths is 6 hundredths, which is 0.06.",
        "The quick way",
        "Do 3 \u00d7 2 = 6 . Count the decimal places in the question: 0.3 has one "
        "and 0.2 has one, so two in total. Your answer needs two as well: 0.06.",
        "A quick check",
        "0.2 is less than 1, so the answer must be smaller than 0.3. 0.6 is bigger, "
        "so it can\u2019t be right.",
        "Other wrong answers",
        "0.5 means you added instead of multiplying.",
        "6 means you ignored the decimal points.",
        "Try one: 0.4 \u00d7 0.03",
        "Still stuck? Try ownIT, free and in beta",
        "Looking for a tutor? Work with me",
    ):
        assert line in text, line


def test_the_learn_title_is_the_question():
    assert "<title>Why is 0.3 &times; 0.2 = 0.06 and not 0.6?</title>" in LEARN


def test_the_answer_to_try_one_is_hidden_until_tapped():
    tried = re.search(r'<details id="try">(.*?)</details>', LEARN, re.S).group(1)
    assert "<summary>Show the answer</summary>" in tried
    assert "0.012" in tried and "open" not in tried.split(">", 1)[0]


def test_the_learn_page_ends_with_both_links():
    footer = LEARN.split("<footer>", 1)[1].split("</footer>", 1)[0]
    assert '<a href="/start" data-track="cta_start">Try ownIT, free and in beta</a>' in footer
    assert '<a href="/tutor" data-track="cta_work_with_me">Work with me</a>' in footer


def test_the_learn_page_is_served_and_in_the_sitemap(client):
    assert client.get("/learn/multiplying-decimals").status_code == 200
    assert client.get("/learn/no-such-page").status_code == 404
    assert client.get("/learn/..%2Ftutor").status_code == 404
    assert "/learn/multiplying-decimals</loc>" in client.get("/sitemap.xml").text


def test_tracked_names_on_the_learn_page_are_ones_the_server_accepts():
    used = set(re.findall(r'data-track="([a-z_]+)"', LEARN))
    used |= set(re.findall(r"track\('([a-z_]+)'", LEARN))
    assert used and not used - set(api.store.EVENTS)
