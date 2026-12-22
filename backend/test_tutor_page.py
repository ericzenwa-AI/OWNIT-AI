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


def test_nothing_unconfirmed_is_on_the_page():
    """Price and availability aren't given yet, and the page must not say where
    Eric is based."""
    visible = read(PAGE).visible
    assert "£" not in visible and "&pound;" not in PAGE.read_text(encoding="utf-8")
    for place in ("Coventry-based", "based in", "near you", "in person"):
        assert place not in visible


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
