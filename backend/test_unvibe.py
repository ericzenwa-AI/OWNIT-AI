"""The UNVIBE.md fixes Eric asked for, kept from creeping back. No API calls."""

import re
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
FRONT = (WEB / "landing.html").read_text(encoding="utf-8")
START = (WEB / "index.html").read_text(encoding="utf-8")
TUTOR = (WEB / "tutor.html").read_text(encoding="utf-8")


def _tokens(page):
    """The light colour tokens at the top of a page's stylesheet."""
    block = re.search(r":root \{(.*?)\}", page, re.S).group(1)
    return dict(re.findall(r"--([a-z-]+):\s*(#[0-9A-Fa-f]{6})", block))


def test_start_uses_the_front_pages_colours_and_font():
    front, start = _tokens(FRONT), _tokens(START)
    for name in ("bg", "card", "sunk", "ink", "muted", "faint", "line", "accent"):
        assert start[name] == front[name], name
    assert "font-family: 'Google Sans';" in START and "Outfit" not in START
    assert "/fonts/google-sans-latin.woff2" in START
    for gone in ("--accent-2", "--glow", "#8B7CFF", "backdrop-filter"):
        assert gone not in START, gone


def test_no_small_spaced_capitals_anywhere():
    for page in (FRONT, START, TUTOR):
        assert "text-transform: uppercase" not in page
    assert "eyebrow" not in FRONT and "kicker" not in TUTOR


def test_no_middot_pill_on_the_front_page():
    assert 'class="pill"' not in FRONT
    assert "Free &middot; No sign-up" not in FRONT


def test_no_long_dashes_joining_sentences_on_the_front_page():
    body = FRONT.split("<body>", 1)[1]
    visible = re.sub(r"<!--.*?-->|<script.*?</script>", "", body, flags=re.S)
    assert "&mdash;" not in visible and "\u2014" not in visible


def test_the_examiner_quote_is_type_not_a_box():
    rule = re.search(r"\n  blockquote \{(.*?)\}", FRONT, re.S).group(1)
    for boxy in ("border", "background", "box-shadow"):
        assert boxy not in rule, boxy
    assert '<span class="open">&ldquo;</span>' in FRONT


def test_the_waiting_mark_is_calm_and_still_with_reduced_motion():
    assert "@keyframes pulse" not in START
    reduced = re.findall(r"prefers-reduced-motion: reduce\) \{(.*?)\n  \}", START, re.S)
    assert any(".waiting::before { animation: none; }" in block for block in reduced)


def test_accent_is_only_for_the_main_action():
    for page in (FRONT, START, TUTOR):
        style = page.split("</style>", 1)[0]
        uses = [line.strip() for line in style.splitlines()
                if "var(--accent)" in line]
        for line in uses:
            assert re.match(r"(\.button\.primary|border: 1px solid|background|"
                            r"(input|textarea|button\.option)?:?.*focus|:focus-visible|"
                            r"textarea:focus|input:focus)", line), line
    # Only one kind of blue button on the front page: the way into the tool.
    primaries = re.findall(r'<a class="button primary[^"]*" href="([^"]+)"', FRONT)
    assert set(primaries) == {"/start"}
    assert 'class="button primary"' not in FRONT.split('id="comment-form"', 1)[1].split("</form>")[0]


def test_beta_is_still_said_wherever_ownit_is_described_on_tutor():
    assert TUTOR.count('class="beta">beta</span>') == 1  # on the Try ownIT heading
    assert "ownIT is in beta, so I check what it finds myself." in TUTOR
    assert "ownIT</a> is in beta" in TUTOR


def test_the_three_reasons_lead_with_one_and_have_no_boxes():
    rules = re.findall(r"\n  \.three[^{]*\{(.*?)\}", FRONT, re.S)
    assert rules and not any("border" in rule for rule in rules)
    assert re.search(r'class="reveal lead-reason">\s*<h3>Finds the first thing in the way</h3>', FRONT)
    assert FRONT.count("lead-reason\">") == 1
