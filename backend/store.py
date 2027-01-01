"""Keeps what every diagnosis learned, so the tool gets better at doing them.

A walk currently prints to a terminal and evaporates. What it knew at that
moment - that this student picked "3 to the power 0 is 3" - is the one thing
nobody else has and nobody can copy out of the code, because it is not in the
code. It only exists if it is written down.

Four things come out of keeping it:

  - Distractors stop being invented. After a few hundred walks we know which
    wrong beliefs are real and how common, and can ask for those instead.
  - The graph can be checked. A prerequisite that never turns out to be the gap
    is either wrong or unreachable, and the data says which.
  - Fewer questions. If failing one skill reliably predicts failing another,
    the second can be inferred rather than asked.
  - The teaching that comes later has something to teach against. "Missing
    index laws" is a topic. "Believes a^0 = a" is a lesson.

This is a plain SQLite file - one file on disk, no server, nothing to install.
Moving to a proper database later is routine and changes nothing written here.

Nothing in this module is student-identifying. Sessions carry a reference you
choose, like "student_7", and the point is that it should not be a name.
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Where the answers live. Overridable because a hosting platform wipes its
# filesystem on every deploy - there the path has to point at a mounted disk
# that survives, or every session ever recorded disappears with the next push.
DEFAULT_PATH = Path(
    os.environ.get(
        "OWNIT_DB", Path(__file__).resolve().parent.parent / "data" / "ownit.db"
    )
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id                INTEGER PRIMARY KEY,
    created_at        TEXT    NOT NULL,
    student_ref       TEXT,
    role              TEXT,
    question          TEXT,
    attempt           TEXT,
    entry_skill_id    TEXT    NOT NULL,
    entry_confidence  TEXT,
    -- What the model read the question as, in a line a student would recognise.
    -- The only record of the question when it arrived as a photo: the image is
    -- read once and deleted, and `question` above is empty in that case. Costs
    -- nothing to keep - it is computed for the screen either way.
    plain_summary     TEXT,
    entry_confirmed   INTEGER,
    root_gaps         TEXT,
    chain             TEXT,
    unchecked         TEXT,
    stopped_early     TEXT,
    -- What reading the attempt established. Decided once, then carried, so a
    -- walk resumed tomorrow narrows the same way it did today.
    reading           TEXT,
    -- True when this walk started at a skill we already knew, so nothing was
    -- paid to read the question: a retake of the same question, or a move to
    -- another part of it. Counted against its own daily ceiling rather than the
    -- one protecting the expensive path.
    reused_reading    INTEGER NOT NULL DEFAULT 0,
    finished          INTEGER NOT NULL DEFAULT 0
);

-- The question currently on a student's screen. One per session, so answering
-- can be scored against exactly what they were shown rather than against a
-- fresh shuffle. Cleared as soon as it is answered.
CREATE TABLE IF NOT EXISTS pending (
    session_id INTEGER PRIMARY KEY REFERENCES sessions(id),
    skill_id   TEXT    NOT NULL,
    question   TEXT    NOT NULL,
    options    TEXT    NOT NULL,
    banked_id  INTEGER
);

CREATE TABLE IF NOT EXISTS answers (
    id            INTEGER PRIMARY KEY,
    session_id    INTEGER NOT NULL REFERENCES sessions(id),
    position      INTEGER NOT NULL,
    skill_id      TEXT    NOT NULL,
    question      TEXT,
    chosen        TEXT,
    outcome       TEXT    NOT NULL,
    misconception TEXT,
    seconds       REAL
);

-- Filled in afterwards by whoever knows: was this diagnosis actually right?
-- Without it, beta testers can only have opinions about the graph. With it,
-- they can correct it.
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY,
    session_id  INTEGER NOT NULL REFERENCES sessions(id),
    created_at  TEXT    NOT NULL,
    verdict     TEXT    NOT NULL,
    actual_gap  TEXT,
    note        TEXT
);

-- One row every time a page is opened.
--
-- The top of the funnel, and the only part of it that was missing. Without it
-- a link posted somewhere tells you nothing: a hundred people opening the page
-- and three starting is a completely different problem from a hundred opening
-- it and ninety starting, and both look identical from the sessions table.
--
-- Nothing about who. No address, no cookie, no identifier - just that a page
-- was asked for and which one. That is enough to divide by.
CREATE TABLE IF NOT EXISTS page_view (
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    page       TEXT NOT NULL,
    -- Where they came from: a utm_source on the link, or the site that linked
    -- here. "direct" when there is neither. This is what makes a round of
    -- emails measurable rather than a guess.
    source     TEXT,
    -- Which visit belongs with which, WITHOUT knowing who anybody is. See
    -- visitor_salt below: this is a hash that stops meaning anything at
    -- midnight, so it can count people today and cannot follow them to
    -- tomorrow.
    visitor    TEXT
);

-- Something somebody did, rather than a page they loaded.
--
-- The funnel could already see pages and sessions. What it could not see is
-- the space between them - somebody who read the whole front page and never
-- pressed the button looks exactly like somebody who closed it immediately.
CREATE TABLE IF NOT EXISTS event (
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    name       TEXT NOT NULL,
    page       TEXT,
    source     TEXT,
    visitor    TEXT,
    session_id INTEGER,
    detail     TEXT
);

CREATE INDEX IF NOT EXISTS event_when ON event (created_at);
CREATE INDEX IF NOT EXISTS page_view_when ON page_view (created_at);

-- The lesson that runs after the diagnosis, one exchange per row.
--
-- Kept for the same reason the walk's answers are kept rather than held in
-- memory: a student can shut the tab in the middle and come back to where
-- they were, and a lesson nobody can leave is a lesson nobody finishes.
--
-- `stage` is where the lesson had got to when this turn was written, and the
-- server owns it - see teach.advance. `read` and `why` are the tutor's
-- judgement of the reply and the words that justify it; neither is shown to
-- the student.
CREATE TABLE IF NOT EXISTS lesson_turn (
    id          INTEGER PRIMARY KEY,
    session_id  INTEGER NOT NULL REFERENCES sessions(id),
    position    INTEGER NOT NULL,
    created_at  TEXT    NOT NULL,
    stage       TEXT    NOT NULL,
    said        TEXT,
    say         TEXT,
    ask         TEXT,
    read        TEXT,
    why         TEXT,
    -- The worked demonstration shown on this turn, as JSON, or NULL on the
    -- turns that were only words. Kept so that coming back to a lesson shows
    -- the same demonstration rather than a differently worded new one.
    demo        TEXT,
    understood  INTEGER NOT NULL DEFAULT 0,
    finished    INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS lesson_of ON lesson_turn (session_id, position);

-- The one question put to them at the end of a lesson, on their own.
--
-- Being taught something and being able to do it are different, and the
-- lesson cannot tell them apart by itself: by the end the tutor has hinted,
-- halved the numbers and walked beside them. So the last thing is a question
-- out of the same checked bank the diagnostic uses, with no help attached.
--
-- One row per session, replaced if they ask for another, and the options are
-- kept because the answer has to be scored against exactly what was shown.
CREATE TABLE IF NOT EXISTS check_question (
    session_id INTEGER PRIMARY KEY REFERENCES sessions(id),
    created_at TEXT    NOT NULL,
    skill_id   TEXT    NOT NULL,
    banked_id  INTEGER,
    question   TEXT    NOT NULL,
    options    TEXT    NOT NULL
);

-- The random number that makes a visitor hash mean nothing tomorrow.
--
-- Counting people instead of page loads needs some way to tell one browser
-- from another, and the usual answers are a cookie or a stored IP address.
-- Neither is kept here. Instead the hash is taken over the address, the
-- browser string and a random value that is thrown away and replaced every
-- day - so two visits in one day can be recognised as one person, and nobody,
-- including us, can connect that to the same person a day later or to any
-- real identity.
CREATE TABLE IF NOT EXISTS visitor_salt (
    day   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Whether the person it was for thought it was any use.
--
-- Kept apart from `feedback`, which is a tutor judging whether the diagnosis
-- was correct. These are different questions - a diagnosis can be right and
-- unhelpful, or wrong and still worth their time - and only one of them can be
-- answered by everybody in one tap.
CREATE TABLE IF NOT EXISTS rating (
    id         INTEGER PRIMARY KEY,
    created_at TEXT    NOT NULL,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    useful     INTEGER NOT NULL
);

-- One row every time a question is read by the model.
--
-- This is what the daily ceiling counts, because this is what costs money. It
-- used to count walks and refusals instead, which stood in for the same thing
-- right up until a question could be read without either happening - someone
-- sending a multi-part question and never choosing a part would have been read
-- for free, forever.
CREATE TABLE IF NOT EXISTS question_read (
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    -- Whether we could place it. Not used for the ceiling, but it makes the
    -- table answer "how often do we turn people away" without a join.
    placed     INTEGER NOT NULL DEFAULT 0
);

-- Anything a tutor wanted to say that was not a verdict on one diagnosis.
--
-- Kept apart from `feedback` rather than folded into it. That table requires a
-- session and a verdict, both of which are exactly right for judging a
-- diagnosis and neither of which a general comment has. Relaxing them in place
-- would mean a create-copy-drop-rename on a live database, and since the
-- schema runs as CREATE TABLE IF NOT EXISTS, a deployed file would quietly
-- keep the old shape while a fresh one got the new. The admin page reads both.
CREATE TABLE IF NOT EXISTS comments (
    id          INTEGER PRIMARY KEY,
    created_at  TEXT    NOT NULL,
    -- Set when the comment came from someone who had just run a diagnosis.
    -- Absent otherwise, which is the whole point of this table existing.
    session_id  INTEGER REFERENCES sessions(id),
    comment     TEXT    NOT NULL,
    -- What they named as missing, put through the same matching the verdict
    -- form uses: a skill id when we recognise one, their own words when not.
    about_skill TEXT,
    matched     INTEGER NOT NULL DEFAULT 0,
    -- Optional, and only so a question can be answered. Never used for
    -- anything else.
    contact     TEXT
);

-- Questions we could not place. Every one is a coverage gap named by someone
-- who teaches the subject, and it costs them nothing to report - they report it
-- by pasting a question. Fifty tutors using this writes the backlog by itself,
-- ordered by what students actually bring.
CREATE TABLE IF NOT EXISTS unplaced (
    id               INTEGER PRIMARY KEY,
    created_at       TEXT    NOT NULL,
    question         TEXT,
    from_image       INTEGER,
    role             TEXT,
    student_ref      TEXT,
    guessed          TEXT,
    confidence       TEXT,
    looks_incomplete INTEGER,
    recognised_as    TEXT,
    reason           TEXT
);

-- Questions we have already written, ready to ask again. A question belongs to
-- a skill, not to a student, so writing a fresh one for every teenager who
-- reaches index laws is paying repeatedly for the same thing. Generating is
-- most of the cost of a session; taking one off the shelf is free.
--
-- times_asked and times_correct are what let a bad question be found later: one
-- everybody gets right is not discriminating, and one nobody gets right is
-- probably broken rather than hard.
CREATE TABLE IF NOT EXISTS question_bank (
    id             INTEGER PRIMARY KEY,
    skill_id       TEXT    NOT NULL,
    question       TEXT    NOT NULL,
    correct_option TEXT    NOT NULL,
    distractors    TEXT    NOT NULL,
    model          TEXT,
    created_at     TEXT    NOT NULL,
    times_asked    INTEGER NOT NULL DEFAULT 0,
    times_correct  INTEGER NOT NULL DEFAULT 0,
    -- Kept rather than deleted, so the answers already given still make sense.
    retired        INTEGER NOT NULL DEFAULT 0
);

-- People who asked to be told when it opens.
--
-- These are children's email addresses. They stay in this file, which never
-- goes to GitHub, they are never handed to anyone else, and the only thing
-- they are for is one message saying it is ready. UNIQUE on email so someone
-- signing up twice is one person, not two.
CREATE TABLE IF NOT EXISTS waitlist (
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    email      TEXT NOT NULL UNIQUE,
    -- Free text: which exam board, which year, what they are stuck on. Optional,
    -- and the most useful thing on the form for deciding what to build next.
    studying   TEXT
);

-- Tutoring enquiries from /tutor. Somebody asking for lessons: as
-- irreplaceable as the waitlist, so reset_analytics never clears it.
CREATE TABLE IF NOT EXISTS enquiry (
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    name       TEXT NOT NULL,
    email      TEXT NOT NULL,
    -- Who the lessons are for and at what level, in their words. Optional.
    level      TEXT,
    message    TEXT NOT NULL
);

-- Every time a question had to be written live because nothing was banked for
-- that skill. Each row is a call to the model that the shelf was supposed to
-- have made unnecessary, so a skill appearing here repeatedly is either new or
-- has had everything under it retired.
CREATE TABLE IF NOT EXISTS live_generation (
    id         INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    skill_id   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS answers_by_skill ON answers(skill_id);
CREATE INDEX IF NOT EXISTS bank_by_skill ON question_bank(skill_id, retired);
"""


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open the store, creating the file and tables the first time.

    The default is read now rather than bound when this file was imported, so
    the store can be pointed somewhere else - a test's temporary file, or a
    different database later - without threading a path through every caller.
    """
    path = Path(path or DEFAULT_PATH)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    _add_later_columns(connection)
    return connection


# Columns added to a table after it first shipped. The schema above runs as
# CREATE TABLE IF NOT EXISTS, which does nothing at all to a database that
# already has the table - so a column added there reaches a fresh database and
# never reaches the deployed one, and the mismatch only shows up as an error on
# the first query that names it.
#
# ALTER TABLE ADD COLUMN is the one migration shape SQLite does cheaply and
# safely on every open: additive, idempotent, no table rewrite, no lock worth
# worrying about. Anything that drops or retypes a column is not this, and
# should not be done here.
LATER_COLUMNS = {
    "sessions": (
        ("reused_reading", "INTEGER NOT NULL DEFAULT 0"),
        ("plain_summary", "TEXT"),
    ),
    # Added once the funnel needed to know where a visit came from. Every row
    # already in the table keeps its NULL and simply counts as unattributed.
    "page_view": (
        ("source", "TEXT"),
        ("visitor", "TEXT"),
    ),
    # lesson_turn shipped before demonstrations existed, so the deployed table
    # is already out there without this column.
    "lesson_turn": (
        ("demo", "TEXT"),
    ),
    # A second question on a skill about to be named as the gap. On both the
    # question on screen and the answer it becomes, because the walk reads an
    # answer differently depending on whether it was the first on its skill.
    "pending": (
        ("follow_up", "INTEGER NOT NULL DEFAULT 0"),
    ),
    "answers": (
        ("follow_up", "INTEGER NOT NULL DEFAULT 0"),
    ),
}


def _add_later_columns(connection: sqlite3.Connection) -> None:
    for table, columns in LATER_COLUMNS.items():
        have = {
            row["name"] for row in connection.execute(f"PRAGMA table_info({table})")
        }
        for name, kind in columns:
            if name not in have:
                connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
    connection.commit()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _outcome(result) -> str:
    if result.held:
        return "correct"
    return "dont_know" if result.dont_know else "wrong"


def save_session(
    connection: sqlite3.Connection,
    diagnosis,
    *,
    question: str | None = None,
    attempt: str | None = None,
    student_ref: str | None = None,
    role: str | None = None,
    entry_confidence: str | None = None,
    entry_confirmed: bool | None = None,
) -> int:
    """Write one finished walk, and every answer in it. Returns the session id."""
    cursor = connection.execute(
        """INSERT INTO sessions (created_at, student_ref, role, question, attempt,
               entry_skill_id, entry_confidence, entry_confirmed,
               root_gaps, chain, unchecked, stopped_early)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            _now(),
            student_ref,
            role,
            question,
            attempt,
            diagnosis.entry_skill_id,
            entry_confidence,
            None if entry_confirmed is None else int(entry_confirmed),
            ",".join(diagnosis.root_gaps),
            " -> ".join(diagnosis.chains[0]) if diagnosis.chains else "",
            ",".join(diagnosis.unchecked),
            diagnosis.stopped_early,
        ),
    )
    session_id = cursor.lastrowid

    # The entry node is not asked about - being stuck is the premise - so there
    # is no answer to record for it. Nor is anything carried over from an
    # earlier part of the same question: it was answered once, so it is stored
    # once.
    asked = [r for r in diagnosis.results if r.asked and not r.reused]
    asked += [r for r in getattr(diagnosis, "follow_ups", []) if not r.reused]
    connection.executemany(
        """INSERT INTO answers (session_id, position, skill_id, question,
               chosen, outcome, misconception, seconds, follow_up)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                session_id,
                position,
                result.skill_id,
                result.question,
                result.chosen,
                _outcome(result),
                result.mistake,
                result.seconds,
                int(getattr(result, "follow_up", False)),
            )
            for position, result in enumerate(asked, start=1)
        ],
    )

    connection.commit()
    return session_id


def record_feedback(
    connection: sqlite3.Connection,
    session_id: int,
    verdict: str,
    *,
    actual_gap: str | None = None,
    note: str | None = None,
) -> None:
    """Say whether a diagnosis was right, and what the real gap was if not.

    This is how a tutor corrects the graph rather than just disagreeing with it.
    """
    if verdict not in ("right", "wrong"):
        raise ValueError("verdict must be 'right' or 'wrong'")

    connection.execute(
        """INSERT INTO feedback (session_id, created_at, verdict, actual_gap, note)
           VALUES (?, ?, ?, ?, ?)""",
        (session_id, _now(), verdict, actual_gap, note),
    )
    connection.commit()


def record_unplaced(
    connection: sqlite3.Connection,
    question: str,
    match,
    *,
    from_image: bool = False,
    role: str | None = None,
    student_ref: str | None = None,
) -> int:
    """Note a question we could not diagnose, and why.

    This is the cheapest contribution anyone can make, because it is not a
    contribution - it is a side effect of trying to use the tool. A question
    nobody could place is a doorway that does not exist yet.
    """
    cursor = connection.execute(
        """INSERT INTO unplaced (created_at, question, from_image, role,
               student_ref, guessed, confidence, looks_incomplete,
               recognised_as, reason)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            _now(),
            question,
            int(from_image),
            role,
            student_ref,
            getattr(match, "skill_id", None),
            getattr(match, "confidence", None),
            int(bool(getattr(match, "looks_incomplete", False))),
            getattr(match, "recognised_as", None),
            getattr(match, "reason", None),
        ),
    )
    connection.commit()
    return cursor.lastrowid


# ---- Reading it back ------------------------------------------------------


@dataclass(frozen=True)
class SkillStats:
    skill_id: str
    asked: int
    held: int
    wrong: int
    dont_know: int

    @property
    def held_rate(self) -> float:
        return self.held / self.asked if self.asked else 0.0


def skill_stats(connection: sqlite3.Connection) -> list[SkillStats]:
    """How every skill is performing, most-asked first."""
    rows = connection.execute(
        """SELECT skill_id,
                  COUNT(*)                                          AS asked,
                  SUM(outcome = 'correct')                          AS held,
                  SUM(outcome = 'wrong')                            AS wrong,
                  SUM(outcome = 'dont_know')                        AS dont_know
           FROM answers
           GROUP BY skill_id
           ORDER BY asked DESC"""
    ).fetchall()

    return [
        SkillStats(
            skill_id=row["skill_id"],
            asked=row["asked"],
            held=row["held"] or 0,
            wrong=row["wrong"] or 0,
            dont_know=row["dont_know"] or 0,
        )
        for row in rows
    ]


def common_misconceptions(
    connection: sqlite3.Connection, skill_id: str, limit: int = 5
) -> list[tuple[str, int]]:
    """The wrong beliefs students actually hold about one skill, commonest first.

    This is what eventually replaces invented distractors, and what the teaching
    layer will need in order to correct a belief rather than fill a blank.
    """
    rows = connection.execute(
        """SELECT misconception, COUNT(*) AS times
           FROM answers
           WHERE skill_id = ? AND outcome = 'wrong' AND misconception IS NOT NULL
           GROUP BY misconception
           ORDER BY times DESC
           LIMIT ?""",
        (skill_id, limit),
    ).fetchall()

    return [(row["misconception"], row["times"]) for row in rows]


def unplaced_questions(
    connection: sqlite3.Connection, limit: int = 50
) -> list[sqlite3.Row]:
    """Questions nobody could diagnose, newest first.

    Read this as the coverage backlog. A question here is one a real person
    brought and the graph had no doorway for.
    """
    return connection.execute(
        """SELECT created_at, question, from_image, looks_incomplete,
                  recognised_as, reason
           FROM unplaced
           ORDER BY id DESC
           LIMIT ?""",
        (limit,),
    ).fetchall()


def gaps_by_topic(connection: sqlite3.Connection) -> list[tuple[str, int]]:
    """Which topics people keep asking for that we cannot answer, commonest first.

    This is the coverage backlog in priority order. Nobody filled in a form to
    produce it - they pasted questions and we could not help.
    """
    rows = connection.execute(
        """SELECT recognised_as AS topic, COUNT(*) AS times
           FROM unplaced
           WHERE recognised_as IS NOT NULL AND recognised_as != ''
           GROUP BY recognised_as
           ORDER BY times DESC, topic"""
    ).fetchall()
    return [(row["topic"], row["times"]) for row in rows]


# ---- The question bank ----------------------------------------------------


def bank_question(
    connection: sqlite3.Connection,
    skill_id: str,
    question,
    *,
    model: str | None = None,
) -> int:
    """Put a written question on the shelf for the next student."""
    connection.execute(
        """INSERT INTO question_bank (skill_id, question, correct_option,
               distractors, model, created_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            skill_id,
            question.question,
            question.correct_option,
            json.dumps([d.model_dump() for d in question.distractors]),
            model,
            _now(),
        ),
    )
    connection.commit()
    return connection.execute("SELECT last_insert_rowid() AS id").fetchone()["id"]


def take_question(connection: sqlite3.Connection, skill_id: str):
    """A banked question for this skill, or None if the shelf is empty.

    Least-used first, ties broken at random. Least-used spreads students across
    the variants instead of hammering one, which both slows memorisation and
    gathers evidence about every question rather than one.
    """
    row = connection.execute(
        """SELECT * FROM question_bank
           WHERE skill_id = ? AND retired = 0
           ORDER BY times_asked ASC, RANDOM()
           LIMIT 1""",
        (skill_id,),
    ).fetchone()

    if row is None:
        return None

    from questions import Distractor, MultipleChoiceQuestion

    question = MultipleChoiceQuestion(
        question=row["question"],
        correct_option=row["correct_option"],
        distractors=[Distractor(**d) for d in json.loads(row["distractors"])],
    )
    return row["id"], question


def mark_asked(connection: sqlite3.Connection, question_id: int, correct: bool) -> None:
    """Record that a question was put to someone, and how it went."""
    connection.execute(
        """UPDATE question_bank
           SET times_asked = times_asked + 1,
               times_correct = times_correct + ?
           WHERE id = ?""",
        (1 if correct else 0, question_id),
    )
    connection.commit()


def retire_question(connection: sqlite3.Connection, question_id: int) -> None:
    """Stop asking a question without deleting the answers already given."""
    connection.execute(
        "UPDATE question_bank SET retired = 1 WHERE id = ?", (question_id,)
    )
    connection.commit()


def bank_counts(connection: sqlite3.Connection) -> dict[str, int]:
    """How many live questions each skill has on the shelf."""
    rows = connection.execute(
        """SELECT skill_id, COUNT(*) AS held
           FROM question_bank WHERE retired = 0
           GROUP BY skill_id"""
    ).fetchall()
    return {row["skill_id"]: row["held"] for row in rows}


def bank_evidence(connection: sqlite3.Connection, min_asked: int = 10) -> dict:
    """What students have said about the questions, without being asked.

    `min_asked` is the point below which a pass rate is noise rather than
    evidence. It is deliberately a floor and not a rate: at four answers, one
    student having a bad day is 25%.
    """
    asked = connection.execute(
        """SELECT id, skill_id, question, times_asked, times_correct
             FROM question_bank
            WHERE retired = 0 AND times_asked >= ?
            ORDER BY times_asked DESC""",
        (min_asked,),
    ).fetchall()

    # Which option was actually picked, per question. A distractor with no
    # answers against it has never been chosen by anybody.
    picked: dict = {}
    for row in connection.execute(
        """SELECT b.id AS banked_id, a.chosen AS chosen, COUNT(*) AS times
             FROM answers a
             JOIN question_bank b ON b.question = a.question
            WHERE a.chosen IS NOT NULL
            GROUP BY b.id, a.chosen"""
    ).fetchall():
        picked.setdefault(row["banked_id"], {})[row["chosen"]] = row["times"]

    # How long they took. A median rather than a mean: one student who left the
    # tab open over lunch should not move it.
    times: dict = {}
    for row in connection.execute(
        """SELECT b.id AS banked_id, a.seconds AS seconds
             FROM answers a
             JOIN question_bank b ON b.question = a.question
            WHERE a.seconds IS NOT NULL"""
    ).fetchall():
        times.setdefault(row["banked_id"], []).append(row["seconds"])

    import json as _json

    questions = []
    for row in asked:
        options = [row["question"]] and [
            d["option"] for d in _json.loads(
                connection.execute(
                    "SELECT distractors FROM question_bank WHERE id = ?",
                    (row["id"],)).fetchone()["distractors"])
        ]
        chosen = picked.get(row["id"], {})
        seen = sorted(times.get(row["id"], []))
        middle = seen[len(seen) // 2] if seen else None
        questions.append({
            "id": row["id"],
            "skill_id": row["skill_id"],
            "question": row["question"],
            "asked": row["times_asked"],
            "correct": row["times_correct"],
            "pass_rate": row["times_correct"] / row["times_asked"],
            "dead_options": [o for o in options if o not in chosen],
            "median_seconds": middle,
        })

    return {
        "min_asked": min_asked,
        "judged": len(questions),
        "waiting": connection.execute(
            "SELECT COUNT(*) AS n FROM question_bank WHERE retired = 0 AND times_asked < ?",
            (min_asked,)).fetchone()["n"],
        "questions": questions,
    }


def misconceptions_seen(connection: sqlite3.Connection, limit: int = 12) -> list:
    """The wrong beliefs students have actually shown, commonest first.

    Every distractor claims to be a mistake a real student makes. This is the
    only place that claim ever gets tested.
    """
    return connection.execute(
        """SELECT misconception, skill_id, COUNT(*) AS times
             FROM answers
            WHERE outcome = 'wrong' AND misconception IS NOT NULL
            GROUP BY misconception, skill_id
            ORDER BY times DESC
            LIMIT ?""",
        (limit,),
    ).fetchall()


def weak_questions(
    connection: sqlite3.Connection, min_asked: int = 10
) -> list[sqlite3.Row]:
    """Questions that are not telling us anything, once enough students have
    seen them.

    One everybody gets right does not discriminate; one nobody gets right is
    more likely broken than hard. Both are worth a human eye.
    """
    return connection.execute(
        """SELECT id, skill_id, question, times_asked, times_correct,
                  CAST(times_correct AS REAL) / times_asked AS pass_rate
           FROM question_bank
           WHERE retired = 0 AND times_asked >= ?
             AND (pass_rate > 0.95 OR pass_rate < 0.05)
           ORDER BY times_asked DESC""",
        (min_asked,),
    ).fetchall()


# ---- A walk in progress ---------------------------------------------------
#
# The terminal keeps a walk alive inside one running function. A server cannot,
# so these let a walk live entirely in the database: opened, answered a question
# at a time, and closed. Nothing is held between requests, which is what lets a
# student shut the tab and come back.


def open_walk(
    connection: sqlite3.Connection,
    *,
    entry_skill_id: str,
    reading,
    question: str | None = None,
    attempt: str | None = None,
    student_ref: str | None = None,
    role: str | None = None,
    match=None,
    reused_reading: bool = False,
) -> int:
    """Start a walk and return the id everything else refers to."""
    from dataclasses import asdict

    cursor = connection.execute(
        """INSERT INTO sessions (created_at, student_ref, role, question, attempt,
               entry_skill_id, entry_confidence, entry_confirmed, plain_summary,
               reading, reused_reading)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            _now(),
            student_ref,
            role,
            question,
            attempt,
            entry_skill_id,
            getattr(match, "confidence", None),
            1 if match is not None else None,
            # The only record of the question when it came as a photo: the
            # image is read once and deleted, and `question` is empty. Already
            # computed for the screen, so keeping it costs nothing.
            (getattr(match, "plain_summary", "") or "").strip() or None,
            json.dumps(asdict(reading)),
            1 if reused_reading else 0,
        ),
    )
    connection.commit()
    return cursor.lastrowid


def leave_comment(
    connection: sqlite3.Connection,
    comment: str,
    *,
    session_id: int | None = None,
    about_skill: str | None = None,
    matched: bool = False,
    contact: str | None = None,
) -> int:
    """Keep something a tutor wanted to say, with or without a diagnosis."""
    cursor = connection.execute(
        """INSERT INTO comments
               (created_at, session_id, comment, about_skill, matched, contact)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            _now(),
            session_id,
            comment.strip(),
            (about_skill or "").strip() or None,
            1 if matched else 0,
            (contact or "").strip() or None,
        ),
    )
    connection.commit()
    return cursor.lastrowid


def corrections(connection: sqlite3.Connection) -> dict:
    """What tutors have said about diagnoses, gathered into evidence.

    Every `needs` link in the graph is a guess. A wrong one does not announce
    itself: the walk descends through it, finds something genuinely weak on the
    other side, and names it with the same confidence it would have had if the
    link were real. Nothing in the test suite catches that, and eval.py cannot -
    it builds its simulated student by walking the same links, so a wrong link
    makes eval wrong in the same direction and it still reports a high score.

    The one thing that can catch it is a person who teaches the subject saying
    "no, it was this instead". That has been collected since the verdict form
    shipped and never read. This reads it.

    Three views, cheapest evidence first:

      named    which skills we name, and how often a tutor disagrees. A skill
               we keep naming wrongly is either the wrong node or is being
               reached through a wrong link.
      pairs    what we said, against what it actually was. The most direct
               statement of a bad link there is: if we keep saying X when a
               tutor says Y, and Y is not under X, something in between is
               wrong.
      edges    every link the walk descended through on a judged diagnosis,
               with how many of those were later called wrong. The denominator
               is what makes it useful - a link on twenty right answers and one
               wrong is fine; one that has only ever been on wrong answers is
               the suspect.

    Counts, not rates, and no ranking by significance. At this many verdicts a
    percentage would be a way of not saying "two tutors".
    """
    rows = connection.execute(
        """SELECT f.verdict, f.actual_gap, s.root_gaps, s.chain, s.entry_skill_id
             FROM feedback f
             JOIN sessions s ON s.id = f.session_id
            ORDER BY f.id"""
    ).fetchall()

    named: dict[str, dict[str, int]] = {}
    pairs: dict[tuple[str, str], int] = {}
    edges: dict[tuple[str, str], dict[str, int]] = {}

    for row in rows:
        wrong = row["verdict"] == "wrong"
        gaps = [g for g in (row["root_gaps"] or "").split(",") if g]

        for gap in gaps:
            tally = named.setdefault(gap, {"right": 0, "wrong": 0})
            tally["wrong" if wrong else "right"] += 1

        if wrong and row["actual_gap"]:
            for gap in gaps or ["(nothing named)"]:
                key = (gap, row["actual_gap"])
                pairs[key] = pairs.get(key, 0) + 1

        # The chain is stored top-down, entry first and the named gap last, so
        # consecutive pairs are the links the walk actually went through.
        steps = [s for s in (row["chain"] or "").split(" -> ") if s]
        for parent, child in zip(steps, steps[1:]):
            tally = edges.setdefault((parent, child), {"judged": 0, "wrong": 0})
            tally["judged"] += 1
            if wrong:
                tally["wrong"] += 1

    return {
        "verdicts": {
            "right": sum(1 for r in rows if r["verdict"] == "right"),
            "wrong": sum(1 for r in rows if r["verdict"] == "wrong"),
        },
        "named": named,
        "pairs": pairs,
        "edges": edges,
    }


def verdicts_by_entry(connection: sqlite3.Connection) -> dict:
    """Verdicts grouped by the doorway the session started at.

    corrections() groups by the skill we NAMED, which is the right question for
    a wrong link. This asks a different one, for a fault that link-level
    evidence cannot see: a doorway whose children do not cover the act it names.

    A student with that fault answers every prerequisite correctly and still
    cannot do the question, so the tutor marks the diagnosis wrong while the
    named skill was arguably fine. That signal lands on the DOORWAY, not on the
    gap, and nothing was reading it.
    """
    rows = connection.execute(
        """SELECT s.entry_skill_id AS entry, f.verdict AS verdict,
                  f.actual_gap AS actual
             FROM feedback f JOIN sessions s ON s.id = f.session_id"""
    ).fetchall()

    found: dict[str, dict] = {}
    for row in rows:
        tally = found.setdefault(
            row["entry"], {"right": 0, "wrong": 0, "said_instead": []})
        tally["wrong" if row["verdict"] == "wrong" else "right"] += 1
        if row["verdict"] == "wrong" and row["actual"]:
            tally["said_instead"].append(row["actual"])
    return found


def suspect_edges(connection: sqlite3.Connection, at_least: int = 1) -> list[tuple]:
    """Links the walk went through that have only ever led somewhere wrong.

    Ordered by how much evidence there is against them. `at_least` is the
    number of wrong diagnoses a link has to have been on before it is worth
    showing - one is enough to look at, more is enough to act on.
    """
    found = corrections(connection)["edges"]
    suspects = [
        (parent, child, tally["wrong"], tally["judged"])
        for (parent, child), tally in found.items()
        if tally["wrong"] >= at_least and tally["wrong"] == tally["judged"]
    ]
    return sorted(suspects, key=lambda row: -row[2])


def everything_said(connection: sqlite3.Connection, limit: int = 300) -> list[sqlite3.Row]:
    """Both kinds of feedback in one list, newest first.

    Verdicts and comments are stored apart because they are shaped differently,
    but there is no reason to read them apart - what matters is what people
    said, in the order they said it.
    """
    # `asked` is what the question was, and it has to fall back: a student who
    # sent a photo leaves `question` empty, because the image is read once and
    # deleted. plain_summary is the model's reading of it, and for those
    # sessions it is the only record there is - which is most of them, since
    # photographing the question is what students actually do.
    return connection.execute(
        """SELECT f.created_at AS created_at, 'verdict' AS kind, f.session_id,
                  f.verdict AS headline, f.actual_gap AS about, f.note AS body,
                  NULL AS contact, NULL AS matched,
                  COALESCE(NULLIF(s.question, ''), s.plain_summary) AS asked
             FROM feedback f LEFT JOIN sessions s ON s.id = f.session_id
           UNION ALL
           SELECT c.created_at AS created_at, 'comment' AS kind, c.session_id,
                  NULL AS headline, c.about_skill AS about, c.comment AS body,
                  c.contact, c.matched,
                  COALESCE(NULLIF(s.question, ''), s.plain_summary) AS asked
             FROM comments c LEFT JOIN sessions s ON s.id = c.session_id
           ORDER BY created_at DESC, kind
           LIMIT ?""",
        (limit,),
    ).fetchall()


def record_live_generation(connection: sqlite3.Connection, skill_id: str) -> None:
    """Note that a question had to be written rather than taken off the shelf."""
    connection.execute(
        "INSERT INTO live_generation (created_at, skill_id) VALUES (?, ?)",
        (_now(), skill_id),
    )
    connection.commit()


def ran_dry(connection: sqlite3.Connection) -> list[sqlite3.Row]:
    """Which skills have needed a live question written, and how often."""
    return connection.execute(
        """SELECT skill_id, COUNT(*) AS times, MAX(created_at) AS last_time
           FROM live_generation
           GROUP BY skill_id
           ORDER BY times DESC, skill_id"""
    ).fetchall()


def join_waitlist(
    connection: sqlite3.Connection, email: str, studying: str | None = None
) -> bool:
    """Add someone to the waitlist. True if they were not already on it.

    Signing up twice is not an error - people forget - so the second time
    quietly updates what they told us and reports that they were already here.
    """
    email = email.strip().lower()
    studying = (studying or "").strip() or None

    already = connection.execute(
        "SELECT id FROM waitlist WHERE email = ?", (email,)
    ).fetchone()

    if already:
        if studying:
            connection.execute(
                "UPDATE waitlist SET studying = ? WHERE id = ?",
                (studying, already["id"]),
            )
            connection.commit()
        return False

    connection.execute(
        "INSERT INTO waitlist (created_at, email, studying) VALUES (?, ?, ?)",
        (_now(), email, studying),
    )
    connection.commit()
    return True


def add_enquiry(connection: sqlite3.Connection, *, name: str, email: str,
                level: str | None, message: str) -> None:
    """Save a tutoring enquiry. Saved before anyone is emailed, so a mail
    failure never loses one."""
    connection.execute(
        "INSERT INTO enquiry (created_at, name, email, level, message)"
        " VALUES (?, ?, ?, ?, ?)",
        (_now(), name.strip(), email.strip(), (level or "").strip() or None,
         message.strip()),
    )
    connection.commit()


def enquiries(connection: sqlite3.Connection) -> list:
    """Every tutoring enquiry, newest first."""
    return connection.execute(
        "SELECT name, email, level, message, created_at FROM enquiry ORDER BY id DESC"
    ).fetchall()


def waitlist_size(connection: sqlite3.Connection) -> int:
    return connection.execute("SELECT COUNT(*) AS n FROM waitlist").fetchone()["n"]


def waitlist(connection: sqlite3.Connection) -> list:
    """Who is on it, newest first.

    There was only ever a count, which meant the addresses went in and nothing
    could read them back out. A waitlist nobody can contact is not a waitlist -
    it is three people who think they signed up for something.

    `studying` is the free-text field from the form, and is usually the most
    useful thing here: which board, which year, what they are stuck on.
    """
    return connection.execute(
        "SELECT email, studying, created_at FROM waitlist ORDER BY id DESC"
    ).fetchall()


def record_page_view(connection: sqlite3.Connection, page: str,
                     source: str | None = None, visitor: str | None = None) -> None:
    """Note that a page was opened, where from, and which visit it belongs with.

    `visitor` is the day-scoped hash described on visitor_salt - enough to say
    "these four page loads were one person this morning", and useless for
    anything else. Both are optional, so a caller that does not have them still
    records the visit.
    """
    connection.execute(
        "INSERT INTO page_view (created_at, page, source, visitor) VALUES (?, ?, ?, ?)",
        (_now(), page, source, visitor),
    )
    connection.commit()


# What the pages are allowed to report. An allowlist rather than free text,
# because this endpoint is open to anybody and an open one would become a way
# to write whatever you liked into the database.
EVENTS = (
    "cta_start",        # pressed the button that opens the diagnostic
    "cta_how",          # went to read how it works first
    "cta_student",      # crossed from the tutor page to the student one
    "cta_tutor",        # the other way, or opened it in tutor mode
    "cta_badge",        # followed the CodeHype badge out
    "question_typed",   # started typing a question rather than only reading
    "photo_chosen",     # picked a photo of the question
    "sent_question",    # pressed send
    "report_seen",      # a diagnosis appeared on their screen
    "step_opened",      # opened one step of the route back up
    "precise_opened",   # opened the accurate wording under a plain one
    "retake",           # ran the same question again
    "another_question", # started a different question
    "enquiry_sent",     # sent a tutoring enquiry from /tutor
    "whatsapp",         # pressed "Message me on WhatsApp" on /tutor
    "tutor_email",      # pressed Eric's email address on /tutor
    "cta_work_with_me", # followed the front page's small link to /tutor
    "cta_free_call",    # pressed "Book a free 15-minute call" on /tutor
    "answer_shown",     # opened the answer on a /learn page
    # Written by the server rather than the page: whether the one question
    # put to them at the end of a lesson, unaided, went in.
    "check_passed",
    "check_failed",
)

MAX_DETAIL = 120


def record_event(connection: sqlite3.Connection, name: str, *, page: str | None = None,
                 source: str | None = None, visitor: str | None = None,
                 session_id: int | None = None, detail: str | None = None) -> bool:
    """Record one thing somebody did. False if the name is not one of ours."""
    if name not in EVENTS:
        return False
    connection.execute(
        """INSERT INTO event (created_at, name, page, source, visitor, session_id, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (_now(), name, page, source, visitor, session_id,
         (detail or "")[:MAX_DETAIL] or None),
    )
    connection.commit()
    return True


def lesson_so_far(connection: sqlite3.Connection, session_id: int) -> list:
    """Every turn of this lesson, oldest first."""
    import json

    turns = []
    for row in connection.execute(
        """SELECT position, stage, said, say, ask, read, why, demo, understood,
                  finished
             FROM lesson_turn WHERE session_id = ? ORDER BY position""",
            (session_id,)):
        turn = dict(row)
        # A demonstration that will not parse is dropped rather than allowed
        # to break the lesson it belongs to.
        try:
            turn["demo"] = json.loads(turn["demo"]) if turn["demo"] else []
        except ValueError:
            turn["demo"] = []
        turns.append(turn)
    return turns


def _as_json(steps) -> str | None:
    """A demonstration on its way to the database, or NULL when there is none."""
    import json

    if not steps:
        return None
    return json.dumps([
        {"show": getattr(s, "show", ""), "changed": getattr(s, "changed", ""),
         "note": getattr(s, "note", "")}
        for s in steps])


def record_turn(connection: sqlite3.Connection, session_id: int, *, stage: str,
                said: str | None, move, understood: int) -> int:
    """Keep one exchange. Returns its position."""
    row = connection.execute(
        "SELECT COALESCE(MAX(position), 0) AS last FROM lesson_turn WHERE session_id = ?",
        (session_id,)).fetchone()
    position = row["last"] + 1

    connection.execute(
        """INSERT INTO lesson_turn (session_id, position, created_at, stage, said,
                                    say, ask, read, why, demo, understood,
                                    finished)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (session_id, position, _now(), stage, said or None,
         getattr(move, "say", None), getattr(move, "ask", None),
         getattr(move, "read", None), getattr(move, "why", None),
         _as_json(getattr(move, "demo", None)),
         int(understood), int(bool(getattr(move, "finished", False)))))
    connection.commit()
    return position


def lessons_seen(connection: sqlite3.Connection) -> dict:
    """How the teaching is going, for the dashboard.

    `reached_apply` is the number that matters: a lesson that got as far as
    the student's own question is one that taught something, and one that
    stalled in `show` is one that did not.
    """
    row = connection.execute(
        """SELECT COUNT(DISTINCT session_id) AS lessons,
                  COUNT(*)                   AS turns,
                  SUM(finished)              AS finished
             FROM lesson_turn""").fetchone()
    reached = connection.execute(
        """SELECT COUNT(DISTINCT session_id) AS n FROM lesson_turn
            WHERE stage IN ('apply', 'done')""").fetchone()["n"]
    return {
        "lessons": row["lessons"] or 0,
        "turns": row["turns"] or 0,
        "finished": row["finished"] or 0,
        "reached_apply": reached,
    }


def set_check(connection: sqlite3.Connection, session_id: int, *, skill_id: str,
              question: str, options: list, banked_id: int | None) -> None:
    """Put one unaided question in front of them, and remember what it was."""
    import json

    connection.execute(
        """INSERT INTO check_question
                (session_id, created_at, skill_id, banked_id, question, options)
                VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(session_id) DO UPDATE SET
                created_at = excluded.created_at, skill_id = excluded.skill_id,
                banked_id = excluded.banked_id, question = excluded.question,
                options = excluded.options""",
        (session_id, _now(), skill_id, banked_id, question, json.dumps(options)))
    connection.commit()


def get_check(connection: sqlite3.Connection, session_id: int) -> dict | None:
    """The question they were shown, or None if they have not been given one."""
    import json

    row = connection.execute(
        "SELECT * FROM check_question WHERE session_id = ?", (session_id,)).fetchone()
    if row is None:
        return None
    got = dict(row)
    try:
        got["options"] = json.loads(got["options"])
    except ValueError:
        return None
    return got


def clear_check(connection: sqlite3.Connection, session_id: int) -> None:
    connection.execute(
        "DELETE FROM check_question WHERE session_id = ?", (session_id,))
    connection.commit()


def unasked_for(connection: sqlite3.Connection, skill_id: str,
                session_id: int) -> list:
    """Banked questions on this skill that this session has not already seen.

    Checking somebody with the question they were diagnosed on tells you they
    remember an answer, which is the one thing it must not measure.
    """
    return connection.execute(
        """SELECT id, question, correct_option, distractors
             FROM question_bank
            WHERE skill_id = ? AND retired = 0
              AND question NOT IN (SELECT question FROM answers WHERE session_id = ?)
            ORDER BY times_asked ASC""",
        (skill_id, session_id)).fetchall()


def salt_for_today(connection: sqlite3.Connection) -> str:
    """The random value today's visitor hashes are taken over.

    Made once a day and never regenerated for a day that already has one, so a
    restart does not split one person into two. Yesterday's rows keep a salt
    nobody will use again, which is the point.
    """
    import secrets

    day = _now()[:10]
    row = connection.execute(
        "SELECT value FROM visitor_salt WHERE day = ?", (day,)).fetchone()
    if row:
        return row["value"]

    value = secrets.token_hex(16)
    connection.execute(
        "INSERT OR IGNORE INTO visitor_salt (day, value) VALUES (?, ?)", (day, value))
    connection.commit()
    # Another worker may have won the race; read back whatever stuck.
    return connection.execute(
        "SELECT value FROM visitor_salt WHERE day = ?", (day,)).fetchone()["value"]


def forget_old_salts(connection: sqlite3.Connection, keep_days: int = 3) -> None:
    """Drop salts old enough that nothing will be hashed against them again."""
    connection.execute(
        "DELETE FROM visitor_salt WHERE day < date('now', ?)", (f"-{keep_days} days",))
    connection.commit()


# ---- Reading the numbers back ---------------------------------------------


def _since(days: int | None) -> tuple[str, tuple]:
    if days is None:
        return "", ()
    return " WHERE created_at >= datetime('now', ?)", (f"-{days} days",)


def visitors(connection: sqlite3.Connection, days: int | None = None) -> dict:
    """People and page loads. The gap between the two is repeat visits.

    A visit with no visitor hash - anything recorded before this existed -
    counts as a page load and not as a person, which understates people on old
    data rather than inventing them.
    """
    where, args = _since(days)
    row = connection.execute(
        f"""SELECT COUNT(*) AS loads, COUNT(DISTINCT visitor) AS people
              FROM page_view{where}""", args).fetchone()
    return {"loads": row["loads"], "people": row["people"]}


def by_source(connection: sqlite3.Connection, days: int | None = None,
              limit: int = 12) -> list:
    """Where visits came from, commonest first."""
    where, args = _since(days)
    return connection.execute(
        f"""SELECT COALESCE(source, 'unknown') AS source,
                   COUNT(*) AS loads,
                   COUNT(DISTINCT visitor) AS people
              FROM page_view{where}
             GROUP BY COALESCE(source, 'unknown')
             ORDER BY loads DESC LIMIT ?""", args + (limit,)).fetchall()


def clicks(connection: sqlite3.Connection, days: int | None = None) -> list:
    """What people pressed."""
    where, args = _since(days)
    return connection.execute(
        f"""SELECT name, COUNT(*) AS times, COUNT(DISTINCT visitor) AS people
              FROM event{where}
             GROUP BY name ORDER BY times DESC""", args).fetchall()


def by_day(connection: sqlite3.Connection, days: int = 14) -> list:
    """Visits, people and walks started, one row per day, oldest first.

    Days with nothing are filled in rather than skipped - a gap in a chart that
    silently closes up reads as a quiet day rather than as no day at all.
    """
    from datetime import date, timedelta

    views = {
        row["day"]: row for row in connection.execute(
            """SELECT substr(created_at, 1, 10) AS day,
                      COUNT(*) AS loads, COUNT(DISTINCT visitor) AS people
                 FROM page_view
                WHERE created_at >= datetime('now', ?)
                GROUP BY day""", (f"-{days} days",))
    }
    starts = {
        row["day"]: row for row in connection.execute(
            """SELECT substr(created_at, 1, 10) AS day,
                      COUNT(*) AS n,
                      SUM(finished) AS done
                 FROM sessions
                WHERE created_at >= datetime('now', ?)
                GROUP BY day""", (f"-{days} days",))
    }

    today = date.today()
    out = []
    for back in range(days - 1, -1, -1):
        day = (today - timedelta(days=back)).isoformat()
        row = views.get(day)
        began = starts.get(day)
        out.append({
            "day": day,
            "loads": row["loads"] if row else 0,
            "people": row["people"] if row else 0,
            "started": began["n"] if began else 0,
            # The number the whole dashboard is built round: walks that
            # actually reached a finding.
            "finished": (began["done"] or 0) if began else 0,
        })
    return out


def gaps_found(connection: sqlite3.Connection, days: int | None = None,
               limit: int = 10) -> list:
    """Which skills the walk actually lands on, commonest first.

    Read off finished sessions rather than from the graph, so it says what
    students are really missing instead of what the map thinks they might be.
    root_gaps is comma-separated and can hold more than one, so the splitting
    happens here rather than in SQL.
    """
    from collections import Counter

    where, args = ("", ())
    if days is not None:
        where, args = (" AND created_at >= datetime('now', ?)", (f"-{days} days",))

    counted: Counter = Counter()
    for row in connection.execute(
            f"SELECT root_gaps FROM sessions WHERE finished = 1{where}", args):
        for gap in (row["root_gaps"] or "").split(","):
            if gap:
                counted[gap] += 1
    return counted.most_common(limit)


def record_rating(connection: sqlite3.Connection, session_id: int, useful: bool) -> None:
    """Whether the person it was for thought it was any use."""
    connection.execute(
        "INSERT INTO rating (created_at, session_id, useful) VALUES (?, ?, ?)",
        (_now(), session_id, 1 if useful else 0),
    )
    connection.commit()


def how_it_is_going(
    connection: sqlite3.Connection,
    since: str | None = None,
    entry_skills: set[str] | None = None,
) -> dict:
    """The funnel, the drop-off, and what people said.

    Deliberately counts rather than rates. At twenty users a percentage is a
    way of not saying "two people", and two people is the useful fact.

    `entry_skills` narrows everything belonging to a session - walks started
    and finished, drop-off, ratings, verdicts - to walks that began at one of
    those doorways. That is how GCSE gets watched apart from A-level while it
    is new. Which qualification a session belongs to is decided by where it
    started and read off the graph rather than stored, so it stays right if a
    doorway ever changes stage.

    The top of the funnel cannot be narrowed. A page view and a question being
    read both happen before there is a session to belong to, so those numbers
    are for everybody whichever stage is asked for, and the caller is told so
    rather than left to imply a split that does not exist.
    """
    where = " WHERE created_at >= ?" if since else ""
    args = (since,) if since else ()
    base = where or " WHERE 1=1"

    if entry_skills is None:
        session_and, session_args = "", ()
    elif not entry_skills:
        # A stage with no doorways at all. Nothing can have started there.
        session_and, session_args = " AND 0", ()
    else:
        holes = ", ".join("?" for _ in entry_skills)
        session_and = f" AND entry_skill_id IN ({holes})"
        session_args = tuple(sorted(entry_skills))

    # Every session-level number hangs off this one set.
    mine = f"SELECT id FROM sessions{base}{session_and}"
    mine_args = args + session_args

    def one(sql: str, extra: tuple = ()) -> int:
        return connection.execute(sql, args + extra).fetchone()["n"]

    landing = one(f"SELECT COUNT(*) n FROM page_view{where or ' WHERE 1=1'} AND page = ?", ("/",))
    opened = one(f"SELECT COUNT(*) n FROM page_view{where or ' WHERE 1=1'} AND page = ?", ("/start",))
    # The student door. Counted since it was built, but never shown, so traffic
    # sent straight to it looked like nobody had come at all.
    student = one(
        f"SELECT COUNT(*) n FROM page_view{where or ' WHERE 1=1'} AND page = ?", ("/student",))
    read = one(f"SELECT COUNT(*) n FROM question_read{where}")
    placed = one(f"SELECT COUNT(*) n FROM question_read{where or ' WHERE 1=1'} AND placed = 1")
    started = connection.execute(
        f"SELECT COUNT(*) n FROM sessions{base}{session_and}", mine_args
    ).fetchone()["n"]
    finished = connection.execute(
        f"SELECT COUNT(*) n FROM sessions{base} AND finished = 1{session_and}", mine_args
    ).fetchone()["n"]

    # Where people stop: how many walks got at least this far. Position already
    # counts from one, so it is the question number as a person would say it.
    reached = connection.execute(
        f"""SELECT position AS q, COUNT(DISTINCT session_id) AS n
              FROM answers
             WHERE session_id IN ({mine})
             GROUP BY position ORDER BY position""",
        mine_args,
    ).fetchall()

    ratings = connection.execute(
        f"""SELECT SUM(useful) AS yes, COUNT(*) - SUM(useful) AS no
              FROM rating{base} AND session_id IN ({mine})""",
        args + mine_args,
    ).fetchone()

    verdicts = connection.execute(
        f"""SELECT SUM(verdict = 'right') AS right_, SUM(verdict = 'wrong') AS wrong_
              FROM feedback{base} AND session_id IN ({mine})""",
        args + mine_args,
    ).fetchone()

    seconds = connection.execute(
        f"""SELECT AVG(seconds) AS s FROM answers
             WHERE seconds IS NOT NULL AND session_id IN ({mine})""",
        mine_args,
    ).fetchone()["s"]

    return {
        "landing": landing,
        "student": student,
        "opened": opened,
        "read": read,
        "placed": placed,
        "refused": read - placed,
        "started": started,
        "finished": finished,
        "reached": [(row["q"], row["n"]) for row in reached],
        "useful": ratings["yes"] or 0,
        "not_useful": ratings["no"] or 0,
        "right": verdicts["right_"] or 0,
        "wrong": verdicts["wrong_"] or 0,
        "seconds_per_answer": round(seconds, 1) if seconds else None,
        "waiting": waitlist_size(connection),
        # True when the top of the funnel is for everybody rather than for the
        # stage that was asked for.
        "funnel_is_everyone": entry_skills is not None,
    }


def record_question_read(connection: sqlite3.Connection, placed: bool) -> None:
    """Note that the model was asked to read a question."""
    connection.execute(
        "INSERT INTO question_read (created_at, placed) VALUES (?, ?)",
        (_now(), 1 if placed else 0),
    )
    connection.commit()


def starts_today(connection: sqlite3.Connection) -> int:
    """How many questions have been read since midnight.

    Counts readings rather than walks, because a reading is the thing that
    costs money and a walk is not: one question can be read once and walked
    three times as someone moves between its parts, and it can be read without
    being walked at all if they never pick a part.
    """
    since = _now()[:10]
    return connection.execute(
        "SELECT COUNT(*) AS n FROM question_read WHERE created_at >= ?", (since,)
    ).fetchone()["n"]


def reuses_today(connection: sqlite3.Connection) -> int:
    """How many walks since midnight started from a reading already paid for.

    Counted separately from starts_today because they are a different thing to
    be afraid of. A reading costs money, so its ceiling is a spending limit set
    low. A reuse costs nothing - no model is called at all - so its ceiling is
    only there to stop a loop filling the database, and can be set high enough
    that no real person meets it.
    """
    since = _now()[:10]
    return connection.execute(
        "SELECT COUNT(*) AS n FROM sessions WHERE reused_reading = 1 "
        "AND created_at >= ?",
        (since,),
    ).fetchone()["n"]


def walk_state(connection: sqlite3.Connection, session_id: int):
    return connection.execute(
        "SELECT * FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()


def answers_so_far(connection: sqlite3.Connection, session_id: int) -> list:
    """Rebuild what the student has established, in the order they said it."""
    from walk import SkillResult

    rows = connection.execute(
        """SELECT * FROM answers WHERE session_id = ? ORDER BY position""",
        (session_id,),
    ).fetchall()

    return [
        SkillResult(
            row["skill_id"],
            held=row["outcome"] == "correct",
            mistake=row["misconception"],
            dont_know=row["outcome"] == "dont_know",
            question=row["question"],
            chosen=row["chosen"],
            seconds=row["seconds"],
            follow_up=bool(row["follow_up"]),
        )
        for row in rows
    ]


def set_pending(
    connection: sqlite3.Connection,
    session_id: int,
    *,
    skill_id: str,
    question: str,
    options: list[dict],
    banked_id: int | None = None,
    follow_up: bool = False,
) -> None:
    """Remember exactly what we put on screen, so the answer can be scored."""
    connection.execute(
        """INSERT INTO pending (session_id, skill_id, question, options, banked_id,
               follow_up)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT(session_id) DO UPDATE SET
               skill_id = excluded.skill_id,
               question = excluded.question,
               options  = excluded.options,
               banked_id = excluded.banked_id,
               follow_up = excluded.follow_up""",
        (session_id, skill_id, question, json.dumps(options), banked_id,
         int(follow_up)),
    )
    connection.commit()


def pending_question(connection: sqlite3.Connection, session_id: int):
    return connection.execute(
        "SELECT * FROM pending WHERE session_id = ?", (session_id,)
    ).fetchone()


def record_answer(
    connection: sqlite3.Connection,
    session_id: int,
    *,
    skill_id: str,
    question: str,
    chosen: str,
    held: bool,
    mistake: str | None,
    dont_know: bool,
    banked_id: int | None = None,
    follow_up: bool = False,
) -> None:
    """File one answer and take the question off the screen."""
    position = connection.execute(
        "SELECT COUNT(*) AS n FROM answers WHERE session_id = ?", (session_id,)
    ).fetchone()["n"] + 1

    outcome = "correct" if held else ("dont_know" if dont_know else "wrong")
    connection.execute(
        """INSERT INTO answers (session_id, position, skill_id, question,
               chosen, outcome, misconception, follow_up)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (session_id, position, skill_id, question, chosen, outcome, mistake,
         int(follow_up)),
    )
    connection.execute("DELETE FROM pending WHERE session_id = ?", (session_id,))
    connection.commit()

    if banked_id is not None:
        mark_asked(connection, banked_id, held)


def close_walk(connection: sqlite3.Connection, session_id: int, diagnosis) -> None:
    """Write the conclusion onto the session."""
    connection.execute(
        """UPDATE sessions
           SET root_gaps = ?, chain = ?, unchecked = ?, stopped_early = ?,
               finished = 1
           WHERE id = ?""",
        (
            ",".join(diagnosis.root_gaps),
            " -> ".join(diagnosis.chains[0]) if diagnosis.chains else "",
            ",".join(diagnosis.unchecked),
            diagnosis.stopped_early,
            session_id,
        ),
    )
    connection.execute("DELETE FROM pending WHERE session_id = ?", (session_id,))
    connection.commit()


# ---- Carrying the shelf between machines -----------------------------------
#
# The database holds two kinds of thing that deserve opposite treatment.
#
# Student answers are theirs. They stay on the machine that collected them and
# never go near GitHub, which is why *.db is ignored.
#
# Banked questions are not theirs. Nobody's work is in them - we paid a model
# to write them, and that money buys the same questions every time. Keeping
# them only inside an ignored file means one deletion costs it again, and a
# deployed copy starts with an empty shelf.
#
# So the shelf travels as a text file that can be committed, and the answers
# never move. What travels is the question itself; how often it has been asked
# and how often it was right stay behind, because those are facts about the
# students who saw it, not about the question.


def export_bank(connection: sqlite3.Connection) -> list[dict]:
    """Every live question on the shelf, as plain records.

    Retired questions come too. Retiring is a judgement about the question -
    it was ambiguous, or wrong - and that judgement is worth more than the
    question, because losing it means someone re-reads the same bad question.
    """
    rows = connection.execute(
        """SELECT skill_id, question, correct_option, distractors, model, retired
           FROM question_bank
           ORDER BY skill_id, id"""
    ).fetchall()
    return [
        {
            "skill_id": row["skill_id"],
            "question": row["question"],
            "correct_option": row["correct_option"],
            "distractors": json.loads(row["distractors"]),
            "model": row["model"],
            "retired": row["retired"],
        }
        for row in rows
    ]


def restore_bank(connection: sqlite3.Connection, records: list[dict]) -> int:
    """Put the committed shelf back, and make the database agree with it.

    The file is the truth about the shelf, including which questions are
    retired. Adding what is missing is not enough on its own: a question that
    was live when a machine last restored, and has since been found wrong and
    retired, is still sitting live on that machine. Adding a retired copy
    alongside it changes nothing, because the live one is what gets served.

    That is not hypothetical - it is what the deployed machine was doing with
    nineteen questions that had already been retired here for having the wrong
    answer.

    So a row already present has its retired flag brought into line with the
    file. Returns how many rows this changed, whether by adding or retiring.
    """
    changed = 0
    for record in records:
        # What makes a question the same question: the skill, the wording and
        # the answer. Retired is deliberately not part of that - it is a fact
        # about the question we are here to update, not part of its identity.
        #
        # The answer has to be in there. Two attempts at the same wording that
        # disagree about what is correct are different questions, and that is
        # exactly what a wrong question and its rewrite look like.
        retired = 1 if record.get("retired", 0) else 0
        here = connection.execute(
            """SELECT id, retired FROM question_bank
               WHERE skill_id = ? AND question = ? AND correct_option = ?""",
            (record["skill_id"], record["question"], record["correct_option"]),
        ).fetchall()

        if here:
            # Bring every copy into line. There can be more than one on a
            # machine that restored under the older rule, which added a second
            # copy instead of updating the first.
            stale = [row["id"] for row in here if row["retired"] != retired]
            if stale:
                connection.executemany(
                    "UPDATE question_bank SET retired = ? WHERE id = ?",
                    [(retired, row_id) for row_id in stale],
                )
                changed += len(stale)
            continue

        connection.execute(
            """INSERT INTO question_bank (skill_id, question, correct_option,
                   distractors, model, created_at, retired)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                record["skill_id"],
                record["question"],
                record["correct_option"],
                json.dumps(record["distractors"]),
                record.get("model"),
                _now(),
                retired,
            ),
        )
        changed += 1

    connection.commit()
    return changed
