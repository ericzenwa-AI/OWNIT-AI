"""Tests for /tutor: Eric's tutoring page and its enquiry form. No API calls."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api
import bank
import notify
import reset_analytics
import store
from test_pages_parse import read

PAGE = Path(__file__).resolve().parent.parent / "web" / "tutor.html"

GOOD = {"name": "Ada", "email": "ada@example.com",
        "level": "Year 11, GCSE Higher", "message": "Help with algebra, please."}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DEFAULT_PATH", tmp_path / "tutor.db")
    monkeypatch.setattr(bank, "SHELF_FILE", tmp_path / "question_bank.jsonl")
    monkeypatch.setattr(bank, "_looked_in_the_file", False)
    return TestClient(api.app)


@pytest.fixture
def sent(monkeypatch):
    """Records enquiry emails instead of sending them."""
    emails = []
    monkeypatch.setattr(notify, "tutoring_enquiry",
                        lambda *args: emails.append(args))
    return emails


def saved():
    connection = store.connect()
    try:
        return store.enquiries(connection)
    finally:
        connection.close()


# ---- the page ----------------------------------------------------------------

def test_the_page_is_served(client):
    response = client.get("/tutor")
    assert response.status_code == 200
    assert "Eric Ezenwa" in response.text


def test_the_photo_the_page_shows_is_served(client):
    assert 'src="/eric.jpg"' in client.get("/tutor").text
    photo = client.get("/eric.jpg")
    assert photo.status_code == 200
    assert photo.headers["content-type"] == "image/jpeg"
    assert len(photo.content) < 150_000  # small enough to load fast on a phone


def test_ownit_is_always_called_beta():
    visible = read(PAGE).visible
    assert visible.count("ownIT") >= 2
    assert "beta" in visible.lower()


def test_the_confirmed_details_are_on_the_page():
    visible = read(PAGE).visible
    for fact in ("£35 per hour", "Monday to Saturday", "9am to 8pm UK time",
                 "Not available on Sundays", "Further Maths",
                 "AQA, OCR and Edexcel", "drericezenwa@gmail.com",
                 "Message me on WhatsApp", "All subjects, all levels",
                 "Maths and English tutor"):
        assert fact in visible, fact


def test_maths_is_always_written_with_a_capital_m():
    """Eric's choice for this page. The web address is the one exception."""
    visible = read(PAGE).visible
    assert "maths" not in visible.replace("ownitmaths.com", "")


def test_whatsapp_opens_the_chat_without_printing_the_number():
    page = PAGE.read_text(encoding="utf-8")
    assert 'href="https://wa.me/447552977038"' in page
    visible = read(PAGE).visible
    assert "7552977038" not in visible and "07552" not in visible


# Copied from the review screenshots Eric sent, typos and all. Quoted word for
# word, so a review must never be tidied up.
REVIEWS = (
    "It's been almost 2 months since Eric started tutoring my son (Year 8) and I am genuinely pleased with the progress made so far. Eric found a way to connect with him instantly and has used this method successfully to deliver lessons. The school report confirms improvement in English and other subjects due to better comprehension. Thanks Eric",
    "I had a really good first lesson with my tutor. He was patient, friendly and explained everything clearly in a way that was easy for me to understand. I felt comfortable asking questions whenever I was unsure, and the session was really helpful. I'm looking forward to having more lessons with him!",
    "Have worked extensively with Eric - very professional and a skilled communicator.",
    "Very encouraging and adaptable tutor",
    "Eric is an amazing tutor that provides an excellent feedback",
    "He is a Great teacher!",
    "Eric is is good tutor I recommend him , he patient and supportive.",
    "My son seems to like Eric. They got on well. Unfortunately we have not continued with the lessons due to some logistics problem.",
)


def _squash(text):
    return " ".join(text.split())


def test_every_review_is_on_the_page_word_for_word():
    visible = _squash(read(PAGE).visible)
    for review in REVIEWS:
        assert review in visible, review[:40]
    assert PAGE.read_text(encoding="utf-8").count('class="review"') == len(REVIEWS)


def test_nothing_unconfirmed_is_on_the_page():
    """The free 15-minute call is Eric's offer. Nothing else is: no free or
    trial lessons, packages or discounts, and the page must not say where Eric
    is based. Reviews are the reviewers' own words, so they're left out."""
    visible = _squash(read(PAGE).visible)
    for review in REVIEWS:
        visible = visible.replace(review, "")
    visible = visible.lower()
    assert visible.count("£") == 2  # the hourly price, at the top and in Price
    assert visible.count("£35") == 2
    for unconfirmed in ("free lesson", "free first lesson", "trial", "package", "discount"):
        assert unconfirmed not in visible, unconfirmed
    for place in ("coventry-based", "based in", "near you", "in person"):
        assert place not in visible


def test_the_front_page_links_to_tutor_quietly():
    landing = (PAGE.parent / "landing.html").read_text(encoding="utf-8")
    assert 'Looking for a tutor? <a href="/tutor" data-track="cta_work_with_me">Work with me</a>' in landing
    assert landing.count('href="/tutor"') == 1  # one small link, not a banner


def test_no_javascript_leaks_onto_the_page():
    reader = read(PAGE)
    assert "api/enquiry" in max(reader.scripts, key=len)
    for giveaway in ("function ", "=>", "document.getElementById"):
        assert giveaway not in reader.visible


def test_every_tracked_name_is_one_the_server_accepts():
    page = PAGE.read_text(encoding="utf-8")
    used = set(re.findall(r'data-track="([a-z_]+)"', page))
    used |= set(re.findall(r"track\('([a-z_]+)'", page))
    assert used and not used - set(store.EVENTS)


# ---- the enquiry form ----------------------------------------------------------

def test_an_enquiry_is_saved_and_emailed(client, sent):
    response = client.post("/api/enquiry", json=GOOD)
    assert response.status_code == 200 and response.json()["sent"] is True

    [row] = saved()
    assert (row["name"], row["email"], row["level"], row["message"]) == (
        "Ada", "ada@example.com", "Year 11, GCSE Higher", "Help with algebra, please.")
    assert sent == [("Ada", "ada@example.com", "Year 11, GCSE Higher",
                     "Help with algebra, please.")]


@pytest.mark.parametrize("change", [
    {"email": "not an email"}, {"name": "  "}, {"message": ""}])
def test_a_bad_enquiry_is_refused_and_nothing_is_kept(client, sent, change):
    response = client.post("/api/enquiry", json={**GOOD, **change})
    assert response.status_code == 400
    assert saved() == [] and sent == []


def test_a_bot_filling_the_hidden_box_is_thanked_and_ignored(client, sent):
    response = client.post("/api/enquiry", json={**GOOD, "website": "spam.example"})
    assert response.status_code == 200 and response.json()["sent"] is True
    assert saved() == [] and sent == []


def test_a_broken_mail_setting_never_loses_an_enquiry(client, monkeypatch):
    def broken(*args):
        raise ValueError("bad port")
    monkeypatch.setattr(notify, "tutoring_enquiry", broken)

    assert client.post("/api/enquiry", json=GOOD).status_code == 200
    assert len(saved()) == 1


def test_enquiries_show_on_the_admin_page_escaped(client, sent, monkeypatch):
    monkeypatch.setenv("OWNIT_ADMIN_PASSWORD", "letmein")
    client.post("/api/enquiry", json={**GOOD, "message": "<script>alert(1)</script>"})

    page = client.get("/admin/feedback", auth=("", "letmein")).text
    assert "Tutoring enquiries" in page and "ada@example.com" in page
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page


def test_the_reset_script_can_never_clear_enquiries():
    assert "enquiry" in reset_analytics.NEVER

# ---- Results ----------------------------------------------------------------


def _results_section():
    html = PAGE.read_text(encoding="utf-8")
    start = html.index('<section id="results">')
    return html[start:html.index("</section>", start)]


def test_the_a_level_result_is_first_and_word_for_word():
    section = _results_section()
    first = section[section.index('<li class="result"'):section.index("</li>")]
    assert "An A in A-level Maths" in first
    assert "One of my students got an A in A-level Maths." in first


def test_the_no_promise_line_comes_after_every_result():
    section = _results_section()
    assert section.rindex("</li>") < section.index("so I can&rsquo;t promise a grade.")


def test_the_screenshot_stays_hidden_until_permission():
    """Eric shows it once the student has agreed. Until then it is hidden on the
    page, and the file is kept out of the public GitHub repo."""
    section = _results_section()
    tag = re.search(r'<img class="proof"[^>]*>', section).group(0)
    assert " hidden" in tag
    assert 'alt="WhatsApp message from a student saying their exams went well and they got an A"' in tag
    ignore = (PAGE.parent.parent / ".gitignore").read_text(encoding="utf-8")
    assert "web/results/" in ignore.splitlines()


@pytest.mark.parametrize("name", ["..%2Feric.jpg", "..%2F..%2Fbackend%2F.env", "x.jpg", "Result.png", "nothing-here.png"])
def test_only_result_screenshots_are_served(client, name):
    assert client.get(f"/results/{name}").status_code == 404


def test_the_a_comes_first_then_c_to_b_then_the_passes():
    section = _results_section()
    order = [section.index(h) for h in (
        "An A in A-level Maths", "From a C to a B", "At least 10 A-level Maths passes")]
    assert order == sorted(order)
    assert "One Year 12 student was on a C in A-level Maths. They finished" in section
    assert "At least 10 of my students have passed A-level Maths." in section
    assert "English" not in section  # the first review covers it


def test_both_screenshots_are_hidden():
    tags = re.findall(r'<img class="proof"[^>]*>', _results_section())
    assert len(tags) == 2 and all(" hidden" in tag for tag in tags)
    assert any('alt="WhatsApp message from a student saying they got a B and their '
               'university accepted them"' in tag for tag in tags)


def test_results_come_straight_after_the_facts():
    html = PAGE.read_text(encoding="utf-8")
    facts_end = html.index('<div class="facts">')
    assert html.index("<section", facts_end) == html.index('<section id="results">')


def test_the_top_offers_the_free_call_first_and_whatsapp_second():
    html = PAGE.read_text(encoding="utf-8")
    hero = html.split('<header class="hero">', 1)[1].split("</header>", 1)[0]
    buttons = re.findall(r'<a class="button (\w+)"[^>]*>([^<]+)</a>', hero)
    assert buttons == [("primary", "Book a free 15-minute call"),
                       ("secondary", "Message me on WhatsApp")]
    assert 'href="#enquire" data-track="cta_free_call"' in hero
    assert "/start" not in hero  # Try ownIT has its own section lower down
    for step in ("Message me or send the form. I reply within 24 hours.",
                 "If we&rsquo;re a good fit, we book the first lesson."):
        assert step in hero
    assert 'id="ownit"' in html


def test_the_parent_section_and_common_questions_are_erics_words():
    visible = _squash(read(PAGE).visible)
    for line in (
        "After each lesson, I message you about what we worked on.",
        "ownIT is in beta, so I check what it finds myself.",
        "It isn’t ready yet.",
        "One-to-one on Microsoft Teams, with a whiteboard.",
        "Tell me at least an hour before the lesson.",
        "No. ownIT helps find the gap. I do the teaching.",
    ):
        assert line in visible, line
    html = PAGE.read_text(encoding="utf-8")
    assert html.index('id="paying"') < html.index('id="questions"') < html.index('id="enquire"')


def test_the_phone_bar_never_covers_the_form():
    """Phones only, and it steps aside while the enquiry section is on screen."""
    html = PAGE.read_text(encoding="utf-8")
    assert '<div class="phone-bar" id="phone-bar">' in html
    assert ".phone-bar { display: none; }" in html
    assert "bar.classList.toggle('away', entries[0].isIntersecting)" in html
    assert ").observe(enquire);" in html
