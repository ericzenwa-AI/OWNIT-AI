"""The diagnostic over HTTP, one question per request.

A terminal program can sit in a loop waiting for someone to type. A server
cannot: between showing a question and getting an answer, a student reads,
thinks, gets interrupted, and sometimes closes the tab and comes back tomorrow.
So nothing about a walk is held in memory here.

Every request rebuilds where a student had got to from the answers already
stored, asks walk.step() what comes next, and lets go. That means a restarted
server loses nothing, two servers can serve the same student, and an abandoned
walk costs nothing to leave lying around.

    uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import base64
import binascii
import logging
import os
import re
import json
import secrets
import sys
from contextlib import asynccontextmanager
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile

from anthropic import APIError
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
)
from pydantic import BaseModel, Field

import bank
import dashboard
import notify
import practice
import visuals
import explain
import store
import teach
import walk
from entry import EntryMatch, MEDIA_TYPES, identify_entry, is_usable, out_of_scope
from graph import A_LEVEL, GCSE, SKILLS, STAGES, entry_points, reach
from questions import (
    DONT_KNOW_LABEL,
    DONT_KNOW_OPTION,
    LABELS,
    BadQuestionError,
    shuffled_options,
)

log = logging.getLogger("ownit.api")


def _set_up_logging() -> None:
    """Make sure our own messages actually reach the host's log.

    Without this the default level is WARNING, so everything that went right
    was silent and only failures showed - which makes an empty log ambiguous
    between "it worked", "it is not switched on" and "it never ran". That is
    exactly the wrong thing to be unsure about when checking whether a signup
    reached you.

    Its own handler on stdout rather than basicConfig, because uvicorn
    configures logging too and whoever runs second wins.
    """
    ours = logging.getLogger("ownit")
    if ours.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    ours.addHandler(handler)
    ours.setLevel(logging.INFO)
    ours.propagate = False


_set_up_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Fill the shelf before the first student rather than during them.

    Restocking already happens on the first question that finds nothing, so
    this is not what makes the app work - it is what makes it honest. A freshly
    deployed machine otherwise reports an empty bank until somebody uses it,
    which reads identically to the restock having failed, and the first student
    through wears the restore inside their own request.
    """
    try:
        added = bank.restock()
        if added:
            log.info("shelf restocked: %s questions", added)
    except Exception as error:  # noqa: BLE001 - never keep the app from starting
        log.warning("could not restock the shelf at startup: %s", error)

    # Said once, at startup, so "no email arrived" is never a guess about
    # whether it was ever switched on.
    where = notify.sending_to()
    if where:
        log.info("waitlist signups will be emailed to %s", where)
    else:
        log.warning(
            "waitlist signups will NOT be emailed - no OWNIT_SMTP_* settings"
        )
    yield


app = FastAPI(title="ownIT diagnostic", lifespan=lifespan)

# The page is served from the same place, so this is only for running the
# frontend separately while developing.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB = Path(__file__).resolve().parent.parent / "web"
PAGE = WEB / "index.html"
LANDING = WEB / "landing.html"
STUDENT_PAGE = WEB / "student.html"
TUTOR_PAGE = WEB / "tutor.html"

# Every start is a call to the best model, so every start costs money, and the
# page is public with no sign-in. Without a ceiling, one script - or one class
# sharing a link - empties the account overnight, and the first anyone knows is
# that the app has stopped working for everyone.
#
# A whole day is refused rather than degraded, because a diagnosis built on a
# cheaper model would be a worse diagnosis and nobody would be told.
# 200 was chosen before anyone had looked at what a reading costs. Measured
# since, against the real prompts: the entry match is about 2000 input tokens on
# Opus, so a typed question runs 1.7-4.7p and a photo 1.9-4.9p, depending on how
# much thinking it does. A question sent with the student's working is dearer -
# it adds two more Opus calls - and reaches about 12p. Thirty is a busy day for
# a beta with a handful of tutors and caps the worst case near £3.70. Raise it in
# the dashboard the moment it starts turning real people away - it is one
# environment variable and no deploy.
DAILY_STARTS = int(os.environ.get("OWNIT_DAILY_STARTS", "30"))

# The other ceiling, for walks that start somewhere we already know: a retake of
# the same question, or a move to another part of it. Neither reads anything, so
# neither calls a model, so this is not a spending limit - it is a backstop
# against a loop, and set high enough that a student working through a question
# properly will never see it.
DAILY_REUSES = int(os.environ.get("OWNIT_DAILY_RETAKES", "100"))

# Base64 of a photo. A phone picture is comfortably under this; anything much
# larger is not a question, and it is read into memory before anything checks
# what it is.
MAX_ATTACHMENT_CHARS = 8_000_000

# Long enough for any exam question, short enough that nobody is paying to have
# a novel read to them.
MAX_QUESTION_CHARS = 4_000


@app.exception_handler(APIError)
def model_unavailable(request: Request, error: APIError) -> JSONResponse:
    """The model did not answer, so say so in words a student can act on.

    Seen for real on a dropped connection: without this it is a stack trace and
    a 500. Nothing is lost when it happens - the answers already given are in
    the database, so reloading picks the walk up where it stopped.
    """
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "I could not reach the marking service just then. Nothing you "
                "have answered is lost - try again in a moment."
            )
        },
    )


@app.exception_handler(BadQuestionError)
def no_question_we_trust(request: Request, error: BadQuestionError) -> JSONResponse:
    """Nothing written for this skill survived being checked.

    Rare - it takes two whole batches solved to a different answer than their
    keys - and deliberate: asking a question we believe is marked wrong would
    record a student as missing a skill they have. So the walk pauses instead,
    with its answers kept, the same as when the model cannot be reached.
    """
    log.warning("no trustworthy question: %s", error)
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "I could not put together a question I trust for the next "
                "step just then. Nothing you have answered is lost - try "
                "again in a moment."
            )
        },
    )


# ---- What goes over the wire ----------------------------------------------


class StartRequest(BaseModel):
    question: str = Field("", max_length=MAX_QUESTION_CHARS)
    # A photo or PDF of the question, base64 encoded. Text loses powers and
    # fractions on the way out of a PDF, so this is the better route.
    attachment: str | None = Field(None, max_length=MAX_ATTACHMENT_CHARS)
    attachment_type: str | None = Field(None, max_length=100)
    attempt: str | None = Field(None, max_length=MAX_QUESTION_CHARS)
    # Working is done on paper far more often than it is typed, and typing it
    # out is where the notation goes - the same reason the question itself is
    # better sent as a photo.
    attempt_attachment: str | None = Field(None, max_length=MAX_ATTACHMENT_CHARS)
    attempt_attachment_type: str | None = Field(None, max_length=100)
    student_ref: str | None = Field(None, max_length=200)
    role: str = "student"
    # Switching to another part of a question already read. The skill is one we
    # handed over ourselves a moment ago, so reading it is free: identifying
    # the question again would be a second call to the best model for an answer
    # we already have. The page keeps the list of parts itself rather than
    # sending it back, so nothing here has to be trusted beyond a skill id that
    # is checked against the graph anyway.
    start_at: str | None = Field(None, max_length=100)
    start_summary: str | None = Field(None, max_length=500)


class AnswerRequest(BaseModel):
    session_id: int
    # Which option they picked, as shown to them.
    label: str
    # How many questions had been answered when this one was put on screen. A
    # double-tapped button would otherwise answer the *next* question with a
    # letter the student never read.
    answered_before: int


class WaitlistRequest(BaseModel):
    email: str = Field(max_length=254)
    # What they are studying, in their words. Optional, and the most useful
    # thing on the form for deciding which topic to build next.
    studying: str | None = Field(None, max_length=300)


class EnquiryRequest(BaseModel):
    name: str = Field(max_length=120)
    email: str = Field(max_length=254)
    # Who the lessons are for and the level, in their words. Optional.
    level: str | None = Field(None, max_length=300)
    message: str = Field(max_length=4000)
    # Hidden on the page. A person never fills it in; a spam bot fills in
    # every box it finds.
    website: str | None = Field(None, max_length=300)


class CommentRequest(BaseModel):
    comment: str = Field(max_length=4000)
    # Set when it came from someone who had just run a diagnosis, absent when
    # it did not. Optional is the point of this endpoint.
    session_id: int | None = None
    # A skill or topic they think is missing or wrong, put through the same
    # matching the verdict form uses.
    about: str | None = Field(None, max_length=300)
    contact: str | None = Field(None, max_length=254)


class RatingRequest(BaseModel):
    session_id: int
    # Whether it was any use to them. A different question from whether the
    # diagnosis was correct, and the only one everybody can answer.
    useful: bool


class FeedbackRequest(BaseModel):
    session_id: int
    # Whether the diagnosis was right. Nothing else is worth recording if this
    # is not answered, so it has no default.
    verdict: str
    # What the gap really was, when we got it wrong. A skill id or name is
    # matched to the graph; anything else is kept as written, because "it was
    # something you do not have a skill for" is the most useful answer there is.
    actual_gap: str | None = None
    note: str | None = None


class PartOut(BaseModel):
    """One lettered part of a question, as offered to the student."""

    label: str
    summary: str
    # The doorway it would start at. None when the part is about something the
    # map does not cover, and then it cannot be chosen.
    skill_id: str | None = None
    covered: bool = True
    # Which part the walk on screen is actually about.
    current: bool = False


class AnsweredOut(BaseModel):
    """One question already answered, for the running list."""

    skill_name: str
    held: bool
    dont_know: bool = False
    # A second question on a skill already answered once, asked before
    # naming it as the gap.
    follow_up: bool = False


class Option(BaseModel):
    label: str
    text: str


class QuestionOut(BaseModel):
    skill_name: str
    question: str
    options: list[Option]
    # Asking again on a skill they just got wrong, before calling it the gap.
    # The page says so, because otherwise it looks like the same thing twice.
    follow_up: bool = False


class StateOut(BaseModel):
    """Everything the page needs to draw itself."""

    session_id: int | None = None
    # Waiting for the student to confirm what the question is asking.
    matched: str | None = None
    asking: QuestionOut | None = None
    finished: bool = False
    report: dict | None = None
    message: str | None = None
    asked_so_far: int = 0
    # Set when the question has lettered parts. The walk is on one of them and
    # the others are offered, because the part someone is stuck on is very
    # often not the one the question opens with.
    parts: list[PartOut] | None = None
    # Every skill answered so far, in order. The descent as it happens rather
    # than only in the report at the end.
    so_far: list[AnsweredOut] = []


# ---- Starting a walk ------------------------------------------------------


def _save_attachment(encoded: str, media_type: str | None) -> Path:
    """Write an uploaded photo somewhere the matcher can read it."""
    suffix = next(
        (ext for ext, mime in MEDIA_TYPES.items() if mime == media_type), ".png"
    )
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise HTTPException(400, f"That attachment could not be read: {error}")

    handle = NamedTemporaryFile(suffix=suffix, delete=False)
    handle.write(raw)
    handle.close()
    return Path(handle.name)


@app.post("/api/start", response_model=StateOut)
def start(request: StartRequest) -> StateOut:
    """Work out what the question is asking, and ask the first thing."""
    # Moving to another part of a question already read. We handed this skill
    # over a moment ago, so identifying the whole thing again would be paying
    # the best model a second time for an answer we already have.
    #
    # This is settled before anything else is asked of the request, because
    # neither of the checks below applies to it. There is nothing to read, so
    # there is nothing to send - a question that arrived as a photo has no text
    # at all, and demanding it back was telling someone who had already sent a
    # photo to send a photo. And nothing is being paid for, so the day's
    # ceiling has no business stopping someone moving around a question they
    # are already working on.
    if request.start_at:
        if request.start_at not in SKILLS or not SKILLS[request.start_at].topic:
            raise HTTPException(400, "That is not somewhere a question can start.")

        connection = store.connect()
        try:
            reused_today = store.reuses_today(connection)
        finally:
            connection.close()

        if reused_today >= DAILY_REUSES:
            raise HTTPException(
                429,
                "ownIT has run as many repeat attempts as it can today. Your "
                "answers are saved, and it will start again tomorrow.",
            )

        match = EntryMatch(
            skill_id=request.start_at,
            confidence="high",
            plain_summary=(request.start_summary or "").strip(),
            reason="",
            recognised_as=SKILLS[request.start_at].topic or "",
        )
        return _begin(request, match, reused_reading=True)

    if not (request.question or "").strip() and not request.attachment:
        raise HTTPException(400, "Send the question, or a photo of it.")

    connection = store.connect()
    try:
        started_today = store.starts_today(connection)
    finally:
        connection.close()

    if started_today >= DAILY_STARTS:
        raise HTTPException(
            429,
            "ownIT has taken as many questions as it can today. It will start "
            "again tomorrow - and if you were part way through, your answers "
            "are saved.",
        )

    attachment = (
        _save_attachment(request.attachment, request.attachment_type)
        if request.attachment
        else None
    )

    try:
        match = identify_entry(request.question, attachment)
    except ValueError as error:
        raise HTTPException(400, str(error))
    finally:
        if attachment:
            attachment.unlink(missing_ok=True)

    connection = store.connect()
    try:
        store.record_question_read(connection, placed=is_usable(match))
    finally:
        connection.close()

    _file_uncovered_parts(request, match)

    # A question with lettered parts asks which one before starting on any of
    # them. Beginning at (a) was starting on the part they are least likely to
    # be stuck on - it is usually the one they could do - and answering two
    # questions about it before noticing the others is worse than one tap.
    parts = _parts_of(match, starting_at=None)
    if parts and any(part.covered for part in parts):
        return StateOut(parts=parts, matched=None)

    return _begin(request, match)


class _MissingPart:
    """A single part we cannot place, shaped the way record_unplaced reads."""

    def __init__(self, part):
        self.skill_id = None
        self.confidence = "high"
        self.looks_incomplete = False
        self.reason = part.plain_summary


def _file_uncovered_parts(request: StartRequest, match: EntryMatch) -> None:
    """File the parts of a question the map cannot reach.

    A question where every part is off the map already gets filed. One where
    only part (d) is - graph transformations, say - was being placed happily on
    part (a) and the gap went nowhere. That is a coverage gap somebody actually
    hit, which is the only kind worth ranking a backlog by.
    """
    missing = [part for part in match.other_parts if not part.skill_id]
    if not missing:
        return

    connection = store.connect()
    try:
        for part in missing:
            store.record_unplaced(
                connection,
                f"({part.label}) {part.plain_summary}",
                _MissingPart(part),
                from_image=bool(request.attachment),
                role=request.role,
                student_ref=request.student_ref,
            )
    except Exception as error:  # noqa: BLE001 - bookkeeping must not stop a walk
        log.warning("could not file uncovered parts: %s", error)
    finally:
        connection.close()


def _parts_of(match: EntryMatch, starting_at: str | None) -> list[PartOut] | None:
    """Every lettered part, with the one being walked marked.

    Someone who sends a whole question is rarely stuck on part (a) - it is
    usually the one they could do. Showing the others is most of the value of
    having read them.
    """
    if not match.other_parts:
        return None

    first = PartOut(
        label="a",
        summary=match.plain_summary,
        skill_id=match.skill_id,
        covered=bool(match.skill_id),
        current=match.skill_id == starting_at,
    )
    rest = [
        PartOut(
            label=part.label,
            summary=part.plain_summary,
            skill_id=part.skill_id,
            covered=bool(part.skill_id),
            current=bool(part.skill_id) and part.skill_id == starting_at,
        )
        for part in match.other_parts
    ]
    return [first] + rest


def _read_attempt(request: StartRequest, entry) -> walk.Reading:
    """Read what they tried, from text or from a photo of their working.

    A photo with nothing typed is a perfectly good attempt - it is how working
    usually exists - so either one on its own is enough to be worth reading.
    """
    typed = (request.attempt or "").strip()
    if not typed and not request.attempt_attachment:
        return walk.Reading()

    photo = (
        _save_attachment(request.attempt_attachment, request.attempt_attachment_type)
        if request.attempt_attachment
        else None
    )
    try:
        return walk.read_attempt(entry, typed, attachment=photo)
    finally:
        if photo:
            photo.unlink(missing_ok=True)


def _begin(request: StartRequest, match: EntryMatch, *,
           reused_reading: bool = False) -> StateOut:
    """Open a walk on a matched question and ask the first thing."""
    connection = store.connect()
    try:
        if not is_usable(match):
            # A question we cannot place is a missing doorway, and filing it is
            # the whole coverage backlog.
            store.record_unplaced(
                connection,
                request.question,
                match,
                from_image=bool(request.attachment),
                role=request.role,
                student_ref=request.student_ref,
            )
            return StateOut(message=out_of_scope(match), finished=True)

        # Reading the attempt costs two model calls and cannot change part
        # way through, so it is done once here and carried in the session.
        reading = _read_attempt(request, SKILLS[match.skill_id])
        session_id = store.open_walk(
            connection,
            entry_skill_id=match.skill_id,
            reading=reading,
            question=request.question,
            attempt=request.attempt,
            student_ref=request.student_ref,
            role=request.role,
            match=match,
            reused_reading=reused_reading,
        )
    finally:
        connection.close()

    state = _advance(session_id)
    state.matched = match.plain_summary
    state.parts = _parts_of(match, match.skill_id)
    return state


@app.post("/api/answer", response_model=StateOut)
def answer(request: AnswerRequest) -> StateOut:
    """Take one answer and hand back whatever comes next."""
    connection = store.connect()
    try:
        pending = store.pending_question(connection, request.session_id)
        if pending is None:
            raise HTTPException(400, "That session is not waiting for an answer.")

        already = len(store.answers_so_far(connection, request.session_id))
        if request.answered_before != already:
            raise HTTPException(
                409, "That question has already been answered - reload to catch up."
            )

        options = json.loads(pending["options"])
        chosen = next((o for o in options if o["label"] == request.label), None)
        if chosen is None:
            raise HTTPException(400, f"'{request.label}' was not one of the options.")

        store.record_answer(
            connection,
            request.session_id,
            skill_id=pending["skill_id"],
            question=pending["question"],
            chosen=chosen["text"],
            # The correct option carries no mistake - that is what scores it.
            held=chosen["mistake"] is None and not chosen["dont_know"],
            mistake=chosen["mistake"],
            dont_know=chosen["dont_know"],
            banked_id=pending["banked_id"],
            follow_up=bool(pending["follow_up"]),
        )
    finally:
        connection.close()

    return _advance(request.session_id)


def _descent(answers) -> list[AnsweredOut]:
    """What has been established, in the order it was established."""
    return [
        AnsweredOut(
            skill_name=SKILLS[result.skill_id].name,
            held=result.held,
            dont_know=result.dont_know,
            follow_up=result.follow_up,
        )
        for result in answers
        if result.skill_id in SKILLS
    ]


def _advance(session_id: int) -> StateOut:
    """Work out where this walk is up to, and either ask or finish.

    Nothing is remembered between requests - the answers already stored are
    replayed to find the next question. A restarted server loses nothing.
    """
    connection = store.connect()
    try:
        walk_row = store.walk_state(connection, session_id)
        if walk_row is None:
            raise HTTPException(404, "No such session.")

        answers = store.answers_so_far(connection, session_id)
        reading = walk.Reading(**json.loads(walk_row["reading"]))

        current = walk.step(walk_row["entry_skill_id"], answers, reading=reading)

        if current.finished:
            store.close_walk(connection, session_id, current.diagnosis)
            return StateOut(
                session_id=session_id,
                finished=True,
                report=_report(current.diagnosis, question=walk_row["question"]),
                asked_so_far=len(answers),
                so_far=_descent(answers),
            )

        skill = SKILLS[current.ask]
        if current.follow_up:
            # Must not be the question they just got wrong, or it measures
            # whether they remember what they picked.
            banked_id, question = bank.another_question_for(
                skill.id, session_id, connection=connection)
        else:
            banked_id, question = bank.question_for(skill.id, connection=connection)

        # Shuffle once, here, and keep it - the page has to show the same order
        # the answer is scored against.
        options = [
            {"label": label, "text": text, "mistake": mistake, "dont_know": False}
            for label, (text, mistake) in zip("ABCD", shuffled_options(question))
        ]
        options.append(
            {
                "label": DONT_KNOW_LABEL,
                "text": DONT_KNOW_OPTION,
                "mistake": None,
                "dont_know": True,
            }
        )

        store.set_pending(
            connection,
            session_id,
            skill_id=skill.id,
            question=question.question,
            options=options,
            banked_id=banked_id,
            follow_up=current.follow_up,
        )

        return StateOut(
            session_id=session_id,
            asking=QuestionOut(
                skill_name=skill.name,
                question=question.question,
                options=[Option(label=o["label"], text=o["text"]) for o in options],
                follow_up=current.follow_up,
            ),
            asked_so_far=len(answers),
            so_far=_descent(answers),
        )
    finally:
        connection.close()


@app.get("/api/session/{session_id}", response_model=StateOut)
def resume(session_id: int) -> StateOut:
    """Pick a walk back up from its id.

    What makes a link worth sending: the question already on screen is handed
    back exactly as it was, in the order it was shown, rather than a fresh one.
    A student who closes the tab and follows the link later sees the question
    they left, not a different one.
    """
    connection = store.connect()
    try:
        walk_row = store.walk_state(connection, session_id)
        if walk_row is None:
            raise HTTPException(404, "No such session.")

        pending = store.pending_question(connection, session_id)
        answered = store.answers_so_far(connection, session_id)

        if pending is not None:
            options = json.loads(pending["options"])
            return StateOut(
                session_id=session_id,
                asking=QuestionOut(
                    skill_name=SKILLS[pending["skill_id"]].name,
                    question=pending["question"],
                    options=[
                        Option(label=o["label"], text=o["text"]) for o in options
                    ],
                    follow_up=bool(pending["follow_up"]),
                ),
                asked_so_far=len(answered),
                # This path hands back the stored question rather than working
                # out the next one, so it has to carry the working itself -
                # otherwise following a link back shows a blank list beside a
                # walk that is several questions in.
                so_far=_descent(answered),
            )
    finally:
        connection.close()

    # Nothing waiting: either finished, or interrupted between two questions.
    # Replaying the answers settles which, and writes the next question.
    return _advance(session_id)


# ---- Saying whether it was right ------------------------------------------


def _as_known_skill(text: str) -> str | None:
    """Match what a tutor typed to a skill in the graph, if it is one."""
    wanted = text.strip().casefold()
    for skill in SKILLS.values():
        if wanted in (skill.id.casefold(), skill.name.casefold()):
            return skill.id
    return None


@app.post("/api/feedback")
def feedback(request: FeedbackRequest) -> dict:
    """Record whether a diagnosis was right, and what the real gap was.

    This is the only signal that can correct the graph. Everything else we
    measure says how the walk behaved, not whether it was correct.
    """
    if request.verdict not in ("right", "wrong"):
        raise HTTPException(400, "Verdict must be 'right' or 'wrong'.")

    connection = store.connect()
    try:
        walk_row = store.walk_state(connection, session_id=request.session_id)
        if walk_row is None:
            raise HTTPException(404, "No such session.")
        if not walk_row["finished"]:
            raise HTTPException(
                400, "That walk has not finished, so there is no diagnosis to judge."
            )

        recognised = None
        gap = (request.actual_gap or "").strip()
        if gap:
            recognised = _as_known_skill(gap)

        store.record_feedback(
            connection,
            request.session_id,
            request.verdict,
            actual_gap=recognised or (gap or None),
            note=(request.note or "").strip() or None,
        )
    finally:
        connection.close()

    return {
        "recorded": True,
        # Said plainly, so a typo is visible rather than silently filed as a
        # skill nobody has.
        "actual_gap": recognised or (gap or None),
        "matched_a_known_skill": bool(recognised),
    }


def _report(diagnosis, question: str | None = None) -> dict:
    """The diagnosis, in the words a person reads rather than skill ids."""
    gaps = []
    for gap, chain in zip(diagnosis.root_gaps, diagnosis.chains):
        result = diagnosis.result_for(gap)

        # Why this skill and not something lower: its own prerequisites were
        # asked about and held. Anything else that held is a sibling somewhere
        # else in the tree and says nothing about this gap - claiming otherwise
        # would be a false reason on the one screen that has to be trusted.
        beneath = [
            SKILLS[need].name
            for need in SKILLS[gap].needs
            if (below := diagnosis.result_for(need)) is not None and below.held
        ]
        # A possible slip counts as holding for the walk, but saying it held
        # here would be giving it as a reason, and it is not one.
        beneath = [name for name in beneath
                   if name not in {SKILLS[s].name for s in diagnosis.unsure}]

        gaps.append(
            {
                "skill": SKILLS[gap].name,
                # What to actually go and do about it. Naming the skill is
                # the diagnosis; this is the only line on the page a student
                # can act on tonight without asking anyone.
                "practice": practice.line_for(gap),
                # A picture of the thing, where there is one. The practice line
                # tells them what to go and do; this shows them what it is. Only
                # some skills have one - see visuals.py for which and why.
                "visual": visuals.for_skill(gap),
                "explanation": explain.for_skill(gap),
                # Names, exactly as they have always been. The browser is not
                # ours and we cannot make it reload: a student who has the page
                # cached from before a deploy will run old code against this
                # reply, and changing the shape of a field they already read
                # turned every step of the route into "[object Object]" on a
                # live screen. New data goes in a new key instead.
                "chain": [SKILLS[step].name for step in chain],
                # The same route, with what each step needs to be opened and
                # read. A page that does not know about this simply ignores it.
                "steps": [
                    {
                        "id": step,
                        "name": SKILLS[step].name,
                        "explanation": explain.for_skill(step),
                        "visual": visuals.for_skill(step),
                    }
                    for step in chain
                ],
                "nothing_there": bool(result and result.dont_know),
                "mistake": result.mistake if result else None,
                "held_beneath": beneath,
                # Nothing sits below it in the subject at all, so there is
                # nowhere further to look.
                "is_bedrock": not SKILLS[gap].needs,
                # How much this gap is costing them. Naming the skill says
                # what is missing; this says how much of the subject is
                # standing on it, which is the difference between an
                # afternoon's work and the reason nothing else is landing.
                "rests_on_it": reach(gap),
            }
        )

    # Stopping early means we will not name a gap, and that refusal is the only
    # thing keeping a skill the student can actually do off this page. It should
    # not also mean handing them nothing: the deepest thing that gave way is
    # known, it just has not been shown to be the cause. So it goes back as a
    # starting point rather than a diagnosis, under its own key, and the page
    # says which of the two it is looking at.
    unconfirmed = None
    if not gaps and diagnosis.deepest_failure:
        deepest = diagnosis.deepest_failure
        gave_way = diagnosis.result_for(deepest)
        unconfirmed = {
            "skill": SKILLS[deepest].name,
            "practice": practice.line_for(deepest),
            "visual": visuals.for_skill(deepest),
            "explanation": explain.for_skill(deepest),
            "nothing_there": bool(gave_way and gave_way.dont_know),
            "mistake": gave_way.mistake if gave_way else None,
            # Unconfirmed as the cause, but if it is the cause this is what
            # it is holding up, and that is worth knowing before deciding
            # whether to go and check.
            "rests_on_it": reach(deepest),
            # What sits directly under it that the walk never got to. The gap
            # may be down there, so a tutor is told to check these too.
            "check_below": [
                SKILLS[need].name for need in SKILLS[deepest].needs
                if diagnosis.result_for(need) is None
            ],
        }


    return {
        "stuck_on": SKILLS[diagnosis.entry_skill_id].name,
        # What it takes to run this same question again from the top. The
        # doorway rather than the question text, because the question has not
        # changed and having a model read it a second time buys nothing.
        "entry_skill_id": diagnosis.entry_skill_id,
        # Only what was typed. A photo is never stored, so a retake of one
        # depends on the page still holding it - see retake() on the page.
        "question": question,
        "unconfirmed": unconfirmed,
        "gaps": gaps,
        "unchecked": [SKILLS[s].name for s in diagnosis.unchecked],
        "stopped_early": diagnosis.stopped_early,
        "presentation_note": diagnosis.presentation_note,
        "narrowed_because": diagnosis.narrowed_because,
        "asked": [
            {
                "skill": SKILLS[r.skill_id].name,
                "held": r.held,
                "dont_know": r.dont_know,
                "mistake": r.mistake,
                # Wrong here, then right on a second question: its own
                # category, neither secure nor a gap.
                "unsure": r.skill_id in diagnosis.unsure,
            }
            for r in diagnosis.results
            if r.asked
        ],
        # Possibly a slip: got it wrong, then right with different numbers.
        # Listed apart from both the gap and what held, because it is neither.
        "unsure": [SKILLS[s].name for s in diagnosis.unsure],
        # Every second question, and how it went.
        "follow_ups": [
            {"skill": SKILLS[r.skill_id].name, "held": r.held,
             "dont_know": r.dont_know, "mistake": r.mistake}
            for r in diagnosis.follow_ups
        ],
    }


# ---- Odds and ends --------------------------------------------------------


# Deliberately loose. The only thing that matters is that a typo is caught
# before someone waits months for an email that was never going to arrive;
# anything stricter starts rejecting addresses that are perfectly real.
EMAIL = re.compile(r"^[^@\s]+@[^@\s.]+\.[^@\s]+$")


@app.post("/api/waitlist")
def waitlist(request: WaitlistRequest) -> dict:
    """Take an email address and say we will be in touch."""
    email = request.email.strip()
    if not EMAIL.match(email):
        raise HTTPException(400, "That does not look like an email address.")

    connection = store.connect()
    try:
        new = store.join_waitlist(connection, email, request.studying)
        waiting = store.waitlist_size(connection)
    finally:
        connection.close()

    # After the row is safely saved, and only for people who were not already
    # on the list.
    #
    # Wrapped here rather than trusting notify to behave. Sending already runs
    # on its own thread and swallows its own failures, but reading the settings
    # happens on this one - a mistyped port in the dashboard is a ValueError
    # that would turn every signup into a 500 and tell a tutor who had just
    # joined that it had not worked. Whoever signs up is on the list whether
    # this goes or not, and losing the signup is far the worse of the two.
    if new:
        try:
            notify.someone_joined(email, request.studying, waiting)
        except Exception as error:  # noqa: BLE001 - never fail a signup over this
            log.warning("could not send the signup notification: %s", error)

    return {
        "joined": True,
        "already_here": not new,
        "message": (
            "You are on the list. I will email you when it opens."
            if new
            else "You are already on the list - nothing more to do."
        ),
    }


@app.post("/api/enquiry")
def enquiry(request: EnquiryRequest) -> dict:
    """A tutoring enquiry from /tutor: saved, then emailed to Eric."""
    thanks = {"sent": True,
              "message": "Thank you. I'll reply by email."}

    # The hidden box was filled in, so this is a bot. Say thank you anyway, so
    # it learns nothing, and keep nothing.
    if (request.website or "").strip():
        return thanks

    name = request.name.strip()
    email = request.email.strip()
    message = request.message.strip()
    if not name:
        raise HTTPException(400, "Please add your name.")
    if not EMAIL.match(email):
        raise HTTPException(400, "That does not look like an email address.")
    if not message:
        raise HTTPException(400, "Please say a little about what you're looking for.")

    connection = store.connect()
    try:
        store.add_enquiry(connection, name=name, email=email,
                          level=request.level, message=message)
    finally:
        connection.close()

    # Same reasoning as the waitlist: it is saved already, so an email problem
    # must never turn a real enquiry into an error on their screen.
    try:
        notify.tutoring_enquiry(name, email, request.level, message)
    except Exception as error:  # noqa: BLE001 - never fail an enquiry over this
        log.warning("could not send the enquiry notification: %s", error)

    return thanks


@app.post("/api/comment")
def comment(request: CommentRequest) -> dict:
    """Take a comment from someone who has not just run a diagnosis.

    The verdict endpoint needs a finished walk to judge. Most of what a tutor
    wants to say is not that: a topic that is missing, a question that felt
    wrong for the level, something that simply reads badly. None of it had
    anywhere to go.
    """
    text = (request.comment or "").strip()
    if not text:
        raise HTTPException(400, "There is nothing in the comment.")

    if request.session_id is not None:
        connection = store.connect()
        try:
            if store.walk_state(connection, session_id=request.session_id) is None:
                raise HTTPException(404, "No such session.")
        finally:
            connection.close()

    about = (request.about or "").strip()
    recognised = _as_known_skill(about) if about else None

    connection = store.connect()
    try:
        store.leave_comment(
            connection,
            text,
            session_id=request.session_id,
            about_skill=recognised or (about or None),
            matched=bool(recognised),
            contact=request.contact,
        )
    finally:
        connection.close()

    return {
        "saved": True,
        "about": recognised or (about or None),
        "matched_a_known_skill": bool(recognised),
        "message": (
            "Thank you - that is noted against "
            f"{SKILLS[recognised].name}."
            if recognised
            else "Thank you. That is worth knowing."
        ),
    }


@app.post("/api/rating")
def rating(request: RatingRequest) -> dict:
    """Was it any use? One tap, from whoever it was for.

    Kept apart from the verdict a tutor gives. A diagnosis can be correct and
    unhelpful, or wrong and still worth the ten minutes, and only one of these
    two questions can be answered by everybody without thinking.
    """
    connection = store.connect()
    try:
        if store.walk_state(connection, session_id=request.session_id) is None:
            raise HTTPException(404, "No such session.")
        store.record_rating(connection, request.session_id, request.useful)
    finally:
        connection.close()

    return {
        "saved": True,
        "message": "Thank you." if request.useful else "Noted - that is useful to know.",
    }


@app.get("/api/health")
def health() -> dict:
    """Enough to tell, from outside, whether a deploy went as intended.

    The two that matter after a deploy are `storage` and `questions`. A disk
    that failed to mount looks exactly like a working app until the day
    somebody notices the waitlist is empty, so it is worth being able to ask
    rather than find out. Counts only - nothing here says who anyone is.
    """
    from graph import topics

    on_a_disk = "OWNIT_DB" in os.environ

    try:
        connection = store.connect()
        try:
            banked = connection.execute(
                "SELECT COUNT(*) AS n FROM question_bank WHERE retired = 0"
            ).fetchone()["n"]
        finally:
            connection.close()
    except Exception:  # noqa: BLE001 - health must answer even when the store cannot
        banked = None

    return {
        "status": "ok",
        "skills": len(SKILLS),
        "topics": topics(),
        # "kept" means the database was put somewhere chosen. "default" means
        # it is sitting next to the code, which on most hosts is wiped.
        "storage": "kept" if on_a_disk else "default",
        "questions": banked,
    }


# ---- Reading what came in --------------------------------------------------


def _admin_ok(request: Request) -> None:
    """Basic auth against one password held in the environment.

    There is no default and no fallback: with nothing set the page refuses to
    open at all, because the failure mode of a default is a page listing what
    tutors said sitting open on the internet.
    """
    expected = os.environ.get("OWNIT_ADMIN_PASSWORD", "")
    if not expected:
        raise HTTPException(503, "No admin password is set, so this is closed.")

    header = request.headers.get("authorization", "")
    given = ""
    if header.lower().startswith("basic "):
        try:
            decoded = base64.b64decode(header[6:]).decode("utf-8", "replace")
            given = decoded.partition(":")[2]
        except (binascii.Error, ValueError):
            given = ""

    # Constant time, so the response cannot be timed to guess the password.
    if not secrets.compare_digest(given, expected):
        raise HTTPException(
            401,
            "Not authorised.",
            headers={"WWW-Authenticate": 'Basic realm="ownIT"'},
        )


@app.get("/admin/feedback", response_class=HTMLResponse)
def admin_feedback(request: Request) -> str:
    """Everything anyone has said, newest first.

    Deliberately plain. This exists so the feedback can be read without opening
    the database by hand, not to be a dashboard.
    """
    _admin_ok(request)

    connection = store.connect()
    try:
        rows = store.everything_said(connection)
        waiting = store.waitlist_size(connection)
        joined = store.waitlist(connection)
        asked_for_lessons = store.enquiries(connection)
        judged = store.corrections(connection)
        suspects = store.suspect_edges(connection)
    finally:
        connection.close()

    def out(text) -> str:
        """Everything here was typed by someone else, including into a form
        that anyone on the internet can reach."""
        return escape("" if text is None else str(text))

    items = []
    for row in rows:
        when = out(row["created_at"][:16].replace("T", " "))
        bits = [f'<div class="when">{when}</div>']

        # What they were actually stuck on. Without it a verdict reads "session
        # 42 was wrong" and there is no way to judge whether it should have
        # been. For a photo this is the model's reading rather than their own
        # words, so it is labelled as such rather than quoted back as theirs.
        if row["asked"]:
            bits.append(f'<div class="asked">Question: {out(row["asked"])}</div>')

        if row["kind"] == "verdict":
            right = row["headline"] == "right"
            bits.append(
                f'<div class="head {"right" if right else "wrong"}">'
                f'Diagnosis marked {out(row["headline"])}'
                f' &middot; session {out(row["session_id"])}</div>'
            )
            if row["about"]:
                bits.append(f'<div class="about">Real gap: {out(row["about"])}</div>')
        else:
            where = (
                f' &middot; session {out(row["session_id"])}'
                if row["session_id"] is not None
                else " &middot; not from a diagnosis"
            )
            bits.append(f'<div class="head comment">Comment{where}</div>')
            if row["about"]:
                mark = "" if row["matched"] else " (not a skill on the map)"
                bits.append(
                    f'<div class="about">About: {out(row["about"])}{mark}</div>'
                )
            if row["contact"]:
                bits.append(f'<div class="about">Reply to: {out(row["contact"])}</div>')

        if row["body"]:
            bits.append(f'<div class="body">{out(row["body"])}</div>')

        items.append('<li>' + "".join(bits) + '</li>')

    listing = "".join(items) or "<li><em>Nothing yet.</em></li>"

    # The addresses, not just how many there are. This page is behind the admin
    # password and is the only place they can be read - the count said three
    # people had signed up and gave no way to reach any of them.
    signups = "".join(
        f'<li><div class="email">{out(row["email"])}</div>'
        f'<div class="about">{out(row["studying"]) or "&mdash;"}</div>'
        f'<div class="when">{out(row["created_at"])[:16]}</div></li>'
        for row in joined
    ) or '<li class="none">Nobody has signed up yet.</li>'

    lesson_requests = "".join(
        f'<li><div class="email">{out(row["name"])} &middot; {out(row["email"])}</div>'
        f'<div class="about">{out(row["level"]) or "&mdash;"}</div>'
        f'<div class="about">{out(row["message"])}</div>'
        f'<div class="when">{out(row["created_at"])[:16]}</div></li>'
        for row in asked_for_lessons
    ) or '<li class="none">No tutoring enquiries yet.</li>'

    # The only evidence there is about whether the graph's links are real.
    # Every one of them is a guess, and eval.py cannot check them because it
    # builds its simulated student by walking the same links. A tutor saying
    # "no, it was this instead" is the one signal from outside the guess.
    def name_of(skill_id):
        return SKILLS[skill_id].name if skill_id in SKILLS else skill_id

    verdicts = judged["verdicts"]
    if verdicts["right"] or verdicts["wrong"]:
        worst = sorted(
            judged["named"].items(), key=lambda kv: (-kv[1]["wrong"], kv[0])
        )
        named_rows = "".join(
            f'<li><div class="head">{out(name_of(skill))}</div>'
            f'<div class="about">called wrong {tally["wrong"]}, '
            f'right {tally["right"]}</div></li>'
            for skill, tally in worst if tally["wrong"]
        ) or '<li class="none">Nothing we named has been called wrong.</li>'

        pair_rows = "".join(
            f'<li><div class="head">{out(name_of(said))} '
            f'&rarr; {out(name_of(really))}</div>'
            f'<div class="about">said {count}x</div></li>'
            for (said, really), count in sorted(
                judged["pairs"].items(), key=lambda kv: -kv[1])
        ) or '<li class="none">No tutor has named a different gap yet.</li>'

        edge_rows = "".join(
            f'<li><div class="head">{out(name_of(parent))} '
            f'&rarr; {out(name_of(child))}</div>'
            f'<div class="about">on {wrong} wrong diagnosis'
            f'{"es" if wrong != 1 else ""}, and nothing else</div></li>'
            for parent, child, wrong, _ in suspects
        ) or '<li class="none">No link has only ever led somewhere wrong.</li>'

        corrections_html = f"""
<h1>What tutors corrected</h1>
<p class="count">{verdicts["right"]} called right &middot;
{verdicts["wrong"]} called wrong</p>
<p class="about">Every link in the graph is a guess, and the test suite cannot
check one - it only proves the shape is well formed. This is the only evidence
from outside.</p>
<h2>Skills we name and get told are wrong</h2>
<ul>{named_rows}</ul>
<h2>What we said, against what it was</h2>
<ul>{pair_rows}</ul>
<h2>Links that have only ever led somewhere wrong</h2>
<ul>{edge_rows}</ul>
"""
    else:
        corrections_html = """
<h1>What tutors corrected</h1>
<p class="count">Nothing judged yet.</p>
<p class="about">A tutor opening a diagnosis with ?tutor=1 can say whether it
was right, and name the real gap if not. Until someone does, the graph's links
have nothing checking them but the reasoning that built them.</p>
"""

    return f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Feedback</title>
<style>
  body {{ font: 15px/1.6 ui-monospace, Consolas, monospace; max-width: 44rem;
         margin: 2rem auto; padding: 0 1rem; background: #fff; color: #111; }}
  h1 {{ font-size: 1.1rem; margin-top: 2.5rem; }}
  h3 {{ font-size: 0.9rem; margin: 1.4rem 0 0.2rem; color: #333; }}
  h2 {{ font-size: 0.95rem; margin: 1.5rem 0 0.3rem; color: #333; }}
  ul {{ list-style: none; padding: 0; }}
  li {{ border-top: 1px solid #ddd; padding: 1rem 0; }}
  .when {{ color: #777; font-size: 0.8rem; }}
  .head {{ font-weight: 700; margin: 0.2rem 0; }}
  .right {{ color: #2F5D50; }}
  .wrong {{ color: #8C3B2E; }}
  .comment {{ color: #333; }}
  .about {{ color: #555; font-size: 0.9rem; }}
  .asked {{ color: #333; font-size: 0.9rem; font-style: italic;
            margin: 0.2rem 0; }}
  .body {{ white-space: pre-wrap; margin-top: 0.4rem; }}
  .count {{ color: #777; font-size: 0.85rem; }}
  .email {{ font-weight: 700; }}
  .none {{ color: #777; }}
</style>
<h1>Feedback</h1>
<p class="count">{len(rows)} shown</p>
<ul>{listing}</ul>
<h1>Waitlist</h1>
<p class="count">{waiting} signed up</p>
<ul>{signups}</ul>
<h1>Tutoring enquiries</h1>
<p class="count">{len(asked_for_lessons)} from /tutor</p>
<ul>{lesson_requests}</ul>
{corrections_html}
"""


# The whole app is one HTML file with the JavaScript inside it, so a cached
# copy is a cached version of the product. Without this the response carries an
# ETag and no Cache-Control, which lets a browser guess how long to keep it and
# never ask - so somebody can be running last week's build with no way to tell.
# It happened: a question that should have offered its parts went straight to
# asking, because the page offering them had not been fetched.
#
# no-cache does not mean do not store. It means ask first - and asking is
# answered below with a 304 and no body when nothing has changed, so the cost
# of always asking is a round trip rather than the whole file.
FRESH = {"Cache-Control": "no-cache, must-revalidate"}


def _days_ago(days: int) -> str:
    from datetime import datetime, timedelta, timezone

    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


class TeachRequest(BaseModel):
    session_id: int
    # Empty on the first turn, and whenever they press "I'm stuck" rather than
    # typing something.
    said: str = Field("", max_length=2_000)


@app.post("/api/teach")
def teach_turn(request: TeachRequest) -> dict:
    """One exchange of the lesson that runs after a diagnosis.

    The diagnostic is untouched by this: a lesson reads the finished session
    and writes only to its own table, so a student who never opens it has
    exactly the session they had before, and `eval.py` still measures the same
    walk.

    The stage lives here rather than in the model's reply. The model says how
    the last answer went; teach.advance decides where that leaves the lesson,
    which is what stops a confident-sounding student being hurried to the end
    and stops one right answer counting as understanding.
    """
    connection = store.connect()
    try:
        session = connection.execute(
            "SELECT id, question, plain_summary, root_gaps, entry_skill_id, finished"
            "  FROM sessions WHERE id = ?", (request.session_id,)).fetchone()
        if session is None:
            raise HTTPException(404, "No such session.")
        if not session["finished"]:
            raise HTTPException(409, "That walk has not finished yet.")

        # What to teach: the confirmed gap, or the deepest thing that gave way
        # when the walk stopped early. Either way it is a skill we hold.
        # Stored comma-separated, the same way everything else here reads it.
        gaps = [g for g in (session["root_gaps"] or "").split(",") if g]
        skill_id = next((g for g in gaps if g in SKILLS), None) or session["entry_skill_id"]

        so_far = store.lesson_so_far(connection, request.session_id)
        if len(so_far) >= teach.MAX_TURNS:
            return {
                "stage": "done", "finished": True, "say":
                    "We have gone a long way round on this one. It is worth "
                    "taking to a teacher or a tutor with the question in front "
                    "of you - that is not a failure, some things need a person.",
                "ask": "", "turns": len(so_far)}

        last = so_far[-1] if so_far else None
        stage = last["stage"] if last else "connect"

        # Somebody saying thanks is saying they are finished, and they should
        # not have to wait on a model call to be heard - nor have it read as
        # a failed attempt, which is what used to happen.
        if teach.is_a_closing(request.said):
            store.record_turn(
                connection, request.session_id, stage="done",
                said=request.said, understood=0,
                move=type("Closing", (), {
                    "say": "Any time. Come back to this whenever you want - "
                           "it picks up where you left off.",
                    "ask": "", "read": "done_for_now",
                    "why": "they signed off", "demo": [], "finished": True})())
            return {"stage": "done", "say": "Any time. Come back to this "
                    "whenever you want - it picks up where you left off.",
                    "ask": "", "demo": [], "finished": True,
                    "turns": len(so_far) + 1}
        understood = last["understood"] if last else 0

        try:
            move = teach.next_move(
                skill_id=skill_id,
                question=session["question"] or session["plain_summary"] or "",
                stage=stage,
                transcript=so_far,
                said=request.said)
        except (teach.CannotTeach, APIError) as error:
            log.warning("lesson turn failed: %s", error)
            # Nothing is stored, so pressing again picks up exactly where they
            # were rather than half a turn further on.
            raise HTTPException(
                503, "I lost my thread for a second there. Say that again?")

        # A demonstration that is malformed is dropped, not fatal: the turn
        # still has its words, and a lesson that dies because a picture was
        # wrong is worse than one without a picture.
        broken = teach.unusable_demo(move.demo)
        if broken:
            log.warning("dropped a demonstration: %s", broken)
            move.demo = []
        else:
            teach.tidy_demo(move.demo)

        moved_to, carried = teach.advance(
            stage, move.read, understood, replied=bool(request.said.strip()))
        # The model may only end a lesson from the stage that is already on
        # the student's own question. Left to itself it will finish three
        # turns in because an answer looked confident, which is the exact
        # thing the staging exists to prevent.
        if move.finished and teach.STAGES.index(stage) >= teach.STAGES.index("apply"):
            moved_to = "done"

        store.record_turn(
            connection, request.session_id,
            stage=moved_to, said=request.said, move=move, understood=carried)

        return {
            "stage": moved_to,
            "say": move.say,
            "ask": move.ask,
            "demo": [step.model_dump() for step in move.demo],
            # The stage, and only the stage. Reporting the model's own claim
            # here would walk straight past the guard above.
            "finished": moved_to == "done",
            "turns": len(so_far) + 1,
        }
    finally:
        connection.close()


class CheckAnswer(BaseModel):
    session_id: int
    label: str = Field(max_length=4)


@app.get("/api/check/{session_id}")
def check_question(session_id: int) -> dict:
    """One question on the gap, unaided, after the lesson.

    Being taught a thing and being able to do it are different, and the lesson
    cannot tell them apart: by the end it has hinted, halved the numbers and
    walked beside them. So this comes out of the same checked bank the
    diagnostic uses, with nothing attached to it - and never a question this
    session has already been asked, which would measure whether they remember
    an answer.
    """
    connection = store.connect()
    try:
        session = connection.execute(
            "SELECT root_gaps, entry_skill_id, finished FROM sessions WHERE id = ?",
            (session_id,)).fetchone()
        if session is None:
            raise HTTPException(404, "No such session.")
        if not session["finished"]:
            raise HTTPException(409, "That walk has not finished yet.")

        gaps = [g for g in (session["root_gaps"] or "").split(",") if g]
        skill_id = next((g for g in gaps if g in SKILLS), None) or session["entry_skill_id"]

        fresh = store.unasked_for(connection, skill_id, session_id)
        if fresh:
            import json as _json
            from questions import Distractor, MultipleChoiceQuestion

            row = secrets.choice(fresh[: max(3, len(fresh) // 2)])
            question = MultipleChoiceQuestion(
                question=row["question"],
                correct_option=row["correct_option"],
                distractors=[Distractor(**d) for d in _json.loads(row["distractors"])])
            banked_id = row["id"]
        else:
            # Nothing unseen on the shelf. Rather than ask them something they
            # have already answered, say so and let the lesson end cleanly.
            return {"available": False}

        options = [
            {"label": label, "text": text, "mistake": mistake,
             "correct": text == question.correct_option}
            for label, (text, mistake) in zip("ABCD", shuffled_options(question))
        ]
        store.set_check(connection, session_id, skill_id=skill_id,
                        question=question.question, options=options,
                        banked_id=banked_id)

        return {
            "available": True,
            "skill": SKILLS[skill_id].name,
            "question": question.question,
            # Which one is right, and why each wrong one is wrong, stay here.
            "options": [{"label": o["label"], "text": o["text"]} for o in options],
        }
    finally:
        connection.close()


@app.post("/api/check")
def check_answer(answer: CheckAnswer) -> dict:
    """Mark the unaided question, against what was actually shown."""
    connection = store.connect()
    try:
        shown = store.get_check(connection, answer.session_id)
        if shown is None:
            raise HTTPException(404, "There is no question waiting.")

        picked = next((o for o in shown["options"] if o["label"] == answer.label), None)
        if picked is None:
            raise HTTPException(400, "That is not one of the options.")

        right = bool(picked.get("correct"))
        if shown["banked_id"]:
            store.mark_asked(connection, shown["banked_id"], right)
        store.record_event(
            connection, "check_passed" if right else "check_failed",
            page="/start", session_id=answer.session_id, detail=shown["skill_id"])
        store.clear_check(connection, answer.session_id)

        return {
            "correct": right,
            # On a miss they get the named misconception behind the option
            # they picked, which is the one thing a bare "wrong" cannot do.
            "say": ("That is it - and you did that one on your own."
                    if right else
                    (picked.get("mistake")
                     or "Not that one. Worth another look at the step above.")),
        }
    finally:
        connection.close()


@app.get("/api/teach/{session_id}")
def teach_so_far(session_id: int) -> dict:
    """The lesson as it stands, so closing the tab does not lose it."""
    connection = store.connect()
    try:
        turns = store.lesson_so_far(connection, session_id)
    finally:
        connection.close()

    return {
        "turns": [
            {"said": turn["said"], "say": turn["say"], "ask": turn["ask"],
             "demo": turn["demo"]}
            for turn in turns
        ],
        "stage": turns[-1]["stage"] if turns else None,
        "finished": bool(turns and turns[-1]["finished"]),
    }


def _source_of(request: Request) -> str:
    """Where this visit came from, in one short word.

    A utm_source on the link wins, because that is the one we chose when we
    sent it. Failing that, the site that linked here, reduced to its host - a
    full referring URL can carry a search query or a private page title, and
    none of that is any use for counting. Failing both, they typed it in or
    followed something that sends no referrer, which is "direct".
    """
    tagged = (request.query_params.get("utm_source") or "").strip().lower()
    if tagged:
        return tagged[:40]

    referrer = request.headers.get("referer") or ""
    if referrer:
        from urllib.parse import urlparse

        host = (urlparse(referrer).hostname or "").lower().removeprefix("www.")
        if host and host not in SELF_HOSTS:
            return host[:40]
        if host:
            return "internal"
    return "direct"


# Our own hostnames, so a click from one page of the site to another is not
# filed as traffic arriving from somewhere.
SELF_HOSTS = {"ownitmaths.com", "ownit-tzsv.onrender.com", "localhost", "127.0.0.1"}


# Things that fetch pages and are not people.
#
# Matched on the browser string and then thrown away - the string itself is
# never stored, so this has to happen at the moment of counting or not at
# all. Without it the visitor count is mostly crawlers: the site is linked
# from a directory, so it is indexed, scraped and monitored around the clock,
# and every deploy check from a terminal counted as somebody new.
#
# Substrings, lower-cased. Deliberately blunt: counting a person as a bot
# loses one row, counting a bot as a person makes the only number on the page
# a lie.
NOT_A_PERSON = (
    "bot", "crawl", "spider", "slurp", "scrap", "monitor", "uptime", "ping",
    "curl", "wget", "python-requests", "httpx", "okhttp", "java/", "go-http",
    "headless", "lighthouse", "pagespeed", "preview", "facebookexternalhit",
    "whatsapp", "telegram", "discord", "embedly", "feed", "validator",
    "scanner", "semrush", "ahrefs", "dataprovider", "screaming frog",
)


def is_a_person(agent: str) -> bool:
    """Whether a browser string looks like somebody rather than something.

    An empty one counts as something: every real browser sends one, and a
    request without it is a script.
    """
    agent = (agent or "").strip().lower()
    if not agent:
        return False
    return not any(mark in agent for mark in NOT_A_PERSON)


class _NotAPerson(Exception):
    """Raised to skip counting. Never leaves this module."""


def _visitor(request: Request, connection) -> str | None:
    """A hash that says "this is the same browser as a minute ago", and expires.

    Taken over the address, the browser string and a salt that is replaced
    every day and never reused, so it can count people within a day and cannot
    recognise anybody across days or be worked backwards into an address. No
    cookie is set and no address is stored.
    """
    import hashlib

    try:
        salt = store.salt_for_today(connection)
    except Exception:  # noqa: BLE001 - counting must never break a page
        return None

    address = request.headers.get("x-forwarded-for", "")
    address = address.split(",")[0].strip() or (
        request.client.host if request.client else "")
    agent = request.headers.get("user-agent", "")
    if not address and not agent:
        return None
    return hashlib.sha256(f"{salt}|{address}|{agent}".encode()).hexdigest()[:16]


class EventRequest(BaseModel):
    name: str = Field(max_length=40)
    page: str | None = Field(None, max_length=120)
    session_id: int | None = None
    detail: str | None = Field(None, max_length=store.MAX_DETAIL)


@app.post("/api/event")
def event(request: Request, body: EventRequest) -> dict:
    """One thing somebody pressed.

    Open to anybody, so it is deliberately boring: the name has to be one of a
    fixed list, everything else is length-capped, and nothing it records is
    read by the app - only by the dashboard. An unknown name is accepted
    politely and dropped, because a page left open through a deploy should not
    start showing errors to a student.
    """
    try:
        connection = store.connect()
        try:
            store.record_event(
                connection, body.name,
                page=body.page,
                source=_source_of(request),
                visitor=_visitor(request, connection),
                session_id=body.session_id,
                detail=body.detail)
        finally:
            connection.close()
    except Exception as error:  # noqa: BLE001 - counting is never worth an error
        log.warning("could not record an event: %s", error)
    return {"ok": True}


def _page(path: Path, request: Request):
    """Serve a page, and answer "still the same?" without re-sending it.

    FileResponse puts an ETag on the way out but does nothing with the one that
    comes back - conditional responses live in StaticFiles, not here - so every
    visit was re-sending the whole file to a browser that already had it. The
    tag is built here so both halves agree on what it means.
    """
    if not path.exists():
        raise HTTPException(404, "The page has not been built yet.")

    stat = path.stat()
    etag = f'W/"{stat.st_mtime_ns:x}-{stat.st_size:x}"'

    # Counted whether the file is sent or not: a 304 still means somebody is
    # looking at the page, they just already had it.
    try:
        # A crawler is not a visit. Counted before anything is written, so
        # nothing about the request is stored either way.
        if not is_a_person(request.headers.get("user-agent", "")):
            raise _NotAPerson

        connection = store.connect()
        try:
            store.record_page_view(
                connection, request.url.path,
                source=_source_of(request),
                visitor=_visitor(request, connection))
        finally:
            connection.close()
    except _NotAPerson:
        pass
    except Exception as error:  # noqa: BLE001 - counting must not break serving
        log.warning("could not count a visit: %s", error)

    # A browser may send several, and any match means its copy is current.
    offered = request.headers.get("if-none-match", "")
    if etag in [tag.strip() for tag in offered.split(",")]:
        return Response(status_code=304, headers={**FRESH, "ETag": etag})

    return FileResponse(path, headers={**FRESH, "ETag": etag})


@app.get("/admin/email", response_class=HTMLResponse)
def admin_email(request: Request) -> str:
    """Send one email now and say what happened.

    Because "did it arrive?" was taking a log, a guess and a reload. Sending
    is deliberately quiet everywhere else - another thread, failures swallowed,
    never in the way of a signup - and that is exactly what makes it
    undiagnosable.
    """
    _admin_ok(request)
    result = notify.check()

    def row(label, value):
        return f'<tr><td>{escape(label)}</td><td>{escape(str(value))}</td></tr>'

    if not result["configured"]:
        detail = f'<p class="bad">Not switched on.</p><p>{escape(result["why"])}</p>'
    elif result["sent"]:
        detail = (
            f'<p class="good">Sent.</p>'
            f'<p>If it does not arrive, it left here and something after that '
            f'stopped it - a spam folder, or the sender not being allowed to '
            f'write to that address.</p>'
            f'<table>{row("host", result["host"])}{row("port", result["port"])}'
            f'{row("logs in as", result["username"])}{row("from", result["from"])}'
            f'{row("to", result["to"])}</table>'
        )
    else:
        detail = (
            f'<p class="bad">Not sent.</p><p>{escape(result["why"])}</p>'
            f'<table>{row("host", result["host"])}{row("port", result["port"])}'
            f'{row("logs in as", result["username"])}{row("from", result["from"])}'
            f'{row("to", result["to"])}</table>'
        )

    return f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Email</title>
<style>
  body {{ font: 15px/1.6 ui-monospace, Consolas, monospace; max-width: 40rem;
         margin: 2rem auto; padding: 0 1rem; background: #fff; color: #111; }}
  h1 {{ font-size: 1.1rem; }}
  table {{ border-collapse: collapse; margin-top: 1rem; }}
  td {{ padding: 0.3rem 0.9rem 0.3rem 0; border-bottom: 1px solid #eee; }}
  td:first-child {{ color: #777; }}
  .good {{ color: #2F6B4F; font-weight: 700; }}
  .bad {{ color: #8C3B2E; font-weight: 700; }}
  a {{ color: #2C4A7C; }}
</style>
<h1>Email</h1>
{detail}
<p><a href="/admin/email">Try again</a> &middot; <a href="/admin/numbers">Numbers</a></p>
"""


@app.get("/admin/bank.jsonl")
def admin_bank(request: Request) -> Response:
    """Every question in the live database, as a file to download.

    Questions the server writes for itself when the shelf runs dry exist only
    here, not in data/question_bank.jsonl, so this is the only way to check
    them. Same format as that file - one question per line, retired ones
    included - so anything that reads the shelf reads this.
    """
    _admin_ok(request)
    connection = store.connect()
    try:
        records = store.export_bank(connection)
    finally:
        connection.close()
    body = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in records)
    return Response(
        body, media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="live_bank.jsonl"',
                 "Cache-Control": "no-store"})


@app.get("/admin/numbers", response_class=HTMLResponse)
def admin_numbers(request: Request, stage: str | None = None,
                  days: int | None = None) -> str:
    """How it is going, drawn rather than tabulated.

    Counts, not rates, wherever the numbers are small: at twenty users a
    percentage is a way of not saying "two people". The rates that are shown
    are the ones that stay meaningful small - what each step of the funnel
    kept from the step above it.
    """
    _admin_ok(request)

    stage = stage if stage in STAGES else None
    if days not in (7, 30):
        days = None
    doors = {s.id for s in entry_points() if s.stage == stage} if stage else None
    since = _days_ago(days) if days else None

    connection = store.connect()
    try:
        now = store.how_it_is_going(connection, since=since, entry_skills=doors)
        seen = store.visitors(connection, days=days)
        daily = store.by_day(connection, days=days or 30)
        sources = store.by_source(connection, days=days)
        pressed = store.clicks(connection, days=days)
        gaps = store.gaps_found(connection, days=days)
        unplaced = store.gaps_by_topic(connection)
        lessons = store.lessons_seen(connection)
        evidence = store.bank_evidence(connection)
        dry = store.ran_dry(connection)
        store_misconceptions = store.misconceptions_seen(connection)
    finally:
        connection.close()

    finished, started = now["finished"], now["started"]

    # ---- the headline ----------------------------------------------------
    tiles = "".join([
        dashboard.tile(seen["people"], "people", kind="lead"),
        dashboard.tile(now["read"], "questions sent"),
        dashboard.tile(started, "walks started"),
        dashboard.tile(finished, "reached a finding", of=started, kind="good"),
        dashboard.tile(dashboard.rate(finished, started), "of walks got there"),
        dashboard.tile(lessons["lessons"], "opened a lesson"),
        dashboard.tile(now["useful"], "said it helped",
                       of=now["useful"] + now["not_useful"]),
    ])

    # ---- the funnel ------------------------------------------------------
    walk = dashboard.funnel([
        ("Opened a page", seen["loads"], "page loads, not people"),
        ("Opened the diagnostic", now["opened"], ""),
        ("Sent a question", now["read"], ""),
        ("...which we could place", now["placed"], ""),
        ("Started a walk", started, ""),
        ("Reached a finding", finished, ""),
        ("Opened a lesson", lessons["lessons"], ""),
        ("Got to their own question", lessons["reached_apply"], ""),
    ])

    stopped = dashboard.bars(
        [(f"Answered {q} question{'s' if q != 1 else ''}", n, "")
         for q, n in now["reached"]],
        note="Nobody has answered anything yet.")

    found = dashboard.bars(
        [(SKILLS[g].name if g in SKILLS else g, n, "") for g, n in gaps],
        colour="blue", note="No findings yet.")

    # Sorted by what is actually drawn. The query ranks by page loads, and
    # the bars show people, so the two disagreed and the chart came out with
    # a shorter bar above a longer one - which reads as broken.
    where_from = dashboard.bars(
        sorted([(row["source"], row["people"], f"of {row['loads']} loads")
                for row in sources], key=lambda r: -r[1]),
        note="Nothing recorded yet.")

    clicked = dashboard.bars(
        [(row["name"].replace("_", " "), row["times"], f"by {row['people']}")
         for row in pressed],
        colour="blue", note="Nothing pressed yet.")

    turned_away = dashboard.bars(
        [(topic, n, "") for topic, n in unplaced[:8]],
        colour="bad", note="Nothing has been turned away.")

    judged = evidence["questions"]
    dull = dashboard.bars(
        [(SKILLS[q["skill_id"]].name if q["skill_id"] in SKILLS else q["skill_id"],
          q["asked"], f'{q["correct"]}/{q["asked"]} right')
         for q in judged if q["pass_rate"] > 0.95 or q["pass_rate"] < 0.05][:6],
        colour="bad", note="Every question is telling us something.")

    dead = dashboard.bars(
        [(SKILLS[q["skill_id"]].name if q["skill_id"] in SKILLS else q["skill_id"],
          len(q["dead_options"]), "never picked: " + ", ".join(q["dead_options"]))
         for q in judged if q["dead_options"]][:6],
        colour="bad", note="Every option has been picked by somebody.")

    fast = dashboard.bars(
        [(SKILLS[q["skill_id"]].name if q["skill_id"] in SKILLS else q["skill_id"],
          round(q["median_seconds"]), "seconds, median")
         for q in judged
         if q["median_seconds"] is not None and q["median_seconds"] < 5][:6],
        colour="bad", note="Nobody is answering suspiciously fast.")

    told = dashboard.bars(
        [(row["misconception"][:46], row["times"], "")
         for row in store_misconceptions][:6],
        colour="blue", note="Nobody has got one wrong yet.")

    thin = "".join(
        f'<tr><td>{escape(row["skill_id"])}</td>'
        f'<td class="n">{row["times"]}</td></tr>' for row in dry[:8]
    ) or '<tr><td colspan="2" class="empty">The shelf has held.</td></tr>'

    window = {7: "last 7 days", 30: "last 30 days"}.get(days, "all time")
    body = f"""
  <div class="tiles">{tiles}</div>

  <h2>From arriving to being taught</h2>
  <p class="about">Each step as a share of the one above it, so the place
  people leave is the row where the share collapses. {escape(window.capitalize())}.
  {'<b>The first four rows are everyone.</b> A page view and a question being read '
   'both happen before there is a session to belong to, so they cannot be split '
   'by stage.' if now["funnel_is_everyone"] else ''}</p>
  <div class="panel">{walk}</div>

  <div class="row2">
    <div>
      <h2>People a day</h2>
      <p class="about">One browser on one day counts once.</p>
      <div class="panel">{dashboard.columns(daily, "people", label="People a day")}</div>
    </div>
    <div>
      <h2>Findings a day</h2>
      <p class="about">Walks that reached a gap. The number to watch.</p>
      <div class="panel">{dashboard.columns(daily, "finished", colour="#0E7A58",
                                            label="Findings a day")}</div>
    </div>
  </div>

  <div class="row2">
    <div>
      <h2>Where they came from</h2>
      <p class="about">The tag on a link we sent, or the site that linked here.</p>
      <div class="panel">{where_from}</div>
    </div>
    <div>
      <h2>What they pressed</h2>
      <p class="about">The space between arriving and starting lives here.</p>
      <div class="panel">{clicked}</div>
    </div>
  </div>

  <div class="row2">
    <div>
      <h2>Where people stop</h2>
      <p class="about">How many walks got at least this far.</p>
      <div class="panel">{stopped}</div>
    </div>
    <div>
      <h2>What it keeps finding</h2>
      <p class="about">The gaps real students actually land on.</p>
      <div class="panel">{found}</div>
    </div>
  </div>

  <h2>Questions we could not place</h2>
  <p class="about">Each one is a topic somebody wanted and we turned away.
  This is the coverage backlog, ordered by how often it is asked for.</p>
  <div class="panel">{turned_away}</div>

  <h2>What the questions are doing</h2>
  <p class="about">{
    f"Nothing has been answered {evidence['min_asked']} times yet, so there is "
    "nothing to judge. Every answer counts towards this without anybody being "
    "asked anything."
    if not evidence["judged"] else
    f"{evidence['judged']} questions have been answered at least "
    f"{evidence['min_asked']} times; {evidence['waiting']} are still waiting "
    "for enough answers. A question everybody gets right, or nobody does, is "
    "six questions of a student's time spent learning nothing about them."
  }</p>
  <div class="row2">
    <div class="panel">
      <p class="about"><b>Not discriminating</b> &mdash; everybody right, or
      nobody.</p>
      {dull}
    </div>
    <div class="panel">
      <p class="about"><b>Options nobody ever picks</b> &mdash; every wrong
      option claims to be a mistake a real student makes. This is the only
      place that claim is tested.</p>
      {dead}
    </div>
  </div>
  <div class="row2">
    <div class="panel">
      <p class="about"><b>Answered too fast to have been worked out</b> &mdash;
      guessing is invisible in a pass rate and obvious on a clock.</p>
      {fast}
    </div>
    <div class="panel">
      <p class="about"><b>Mistakes students actually made</b> &mdash; not what
      the generator claimed they would.</p>
      {told}
    </div>
  </div>

  <h2>Skills that cost a live question</h2>
  <p class="about">The shelf was empty, so a model had to write one. Each is a
  skill to bank.</p>
  <div class="panel"><table>{thin}</table></div>
"""

    return dashboard.page(title="ownIT numbers", body=body, days=days,
                          stage=stage, stages=list(STAGES))


@app.get("/start")
def diagnostic(request: Request):
    """The diagnostic itself."""
    return _page(PAGE, request)


@app.get("/student")
def for_students(request: Request):
    """The front door written for the student rather than for the buyer.

    Two doors on purpose. A tutor or a parent arriving at / is deciding whether
    to trust a method, and that page argues the method. A sixteen year old with
    a question in front of them is not evaluating anything - they are stuck -
    and the only line that makes them press a button is one they recognise
    themselves in.

    Its own path so the two can be told apart in the numbers: which door people
    came through is the difference between "students will use this" and
    "tutors will recommend it", and those are separate questions.
    """
    if not STUDENT_PAGE.exists():
        return _page(LANDING, request)
    return _page(STUDENT_PAGE, request)


@app.get("/tutor")
def tutoring(request: Request):
    """Eric's tutoring page: who he is, what he teaches, and an enquiry form."""
    return _page(TUTOR_PAGE, request)


# ---- What search engines are told -------------------------------------------

SITE = "https://ownitmaths.com"

# Short explanations, one file each in web/learn. A new page is a new file:
# the route and the sitemap both find it.
LEARN = WEB / "learn"
LEARN_NAME = re.compile(r"^[a-z0-9-]+$")


def learn_pages() -> tuple:
    return tuple(f"/learn/{path.stem}" for path in sorted(LEARN.glob("*.html"))
                 if LEARN_NAME.match(path.stem))


# The pages anyone may land on from a search. Admin pages and the API are not
# here, and never should be.
PUBLIC_PAGES = ("/", "/start", "/student", "/tutor") + learn_pages()


@app.get("/learn/{name}")
def learn(name: str, request: Request):
    """One explanation, for someone who searched for exactly that question."""
    path = LEARN / f"{name}.html"
    if not LEARN_NAME.match(name) or not path.is_file():
        raise HTTPException(404, "No such page.")
    return _page(path, request)


@app.middleware("http")
async def keep_private_pages_out_of_search(request: Request, call_next):
    """Tell search engines not to index the admin pages or the API.

    A header rather than a robots.txt block: a crawler that is blocked never
    fetches the page, so it never sees the "noindex" and can still list the
    bare address if something links to it.
    """
    response = await call_next(request)
    if request.url.path.startswith(("/admin", "/api")):
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
    return response


@app.get("/robots.txt", include_in_schema=False)
def robots() -> Response:
    """Crawl everything public, skip the API, and here is the sitemap."""
    body = ("User-agent: *\n"
            "Allow: /\n"
            "Disallow: /api/\n"
            f"Sitemap: {SITE}/sitemap.xml\n")
    return Response(body, media_type="text/plain", headers=ICON_CACHE)


@app.get("/sitemap.xml", include_in_schema=False)
def sitemap() -> Response:
    """The public pages, and only those.

    No last-modified dates: the honest one would be the deploy date, which
    says nothing about whether the page changed.
    """
    urls = "".join(f"  <url><loc>{SITE}{path}</loc></url>\n" for path in PUBLIC_PAGES)
    body = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            f"{urls}</urlset>\n")
    return Response(body, media_type="application/xml", headers=ICON_CACHE)


@app.get("/")
def front(request: Request, s: str | None = None):
    """The front door.

    A session id here is from a link made before the diagnostic moved to
    /start. Sending it on rather than showing the landing page means an old
    bookmark still lands on the question it was saved at.
    """
    if s:
        return RedirectResponse(f"/start?s={s}")
    if not LANDING.exists():
        return _page(PAGE, request)
    return _page(LANDING, request)


# A day. Long enough that the icon is not refetched on every page load, short
# enough that changing it reaches people without them clearing anything. The
# pages themselves stay on FRESH - a stale icon is cosmetic, a stale app is a
# bug report.
ICON_CACHE = {"Cache-Control": "public, max-age=86400"}

# Served by name rather than by mounting web/ as a static directory, because
# mounting would also expose anything else that ever lands in there.
ICONS = {
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
    "/apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
}


@app.get("/icon.svg", include_in_schema=False)
@app.get("/favicon.ico", include_in_schema=False)
@app.get("/apple-touch-icon.png", include_in_schema=False)
def icon(request: Request):
    """The tab icon.

    Deliberately not through _page(): a browser fetches these on its own,
    sometimes without anyone having opened anything, so counting them would
    put phantom visits in the numbers.
    """
    name, kind = ICONS[request.url.path]
    path = WEB / name
    if not path.exists():
        raise HTTPException(404, "No icon has been built.")
    return FileResponse(path, media_type=kind, headers=ICON_CACHE)


# The fonts, stored here rather than fetched from Google. Only files in
# web/fonts with these exact shapes of name are served, so a path like
# /fonts/../.env never reaches the disk.
FONTS = WEB / "fonts"
FONT_NAME = re.compile(r"^[a-z-]+\.woff2$|^OFL-[A-Za-z]+\.txt$")
# A month. The names never change for a different font, and a returning
# visitor should not fetch them again.
FONT_CACHE = {"Cache-Control": "public, max-age=2592000"}


@app.get("/fonts/{name}", include_in_schema=False)
def font(name: str):
    """One font file, or the licence that goes with it."""
    path = FONTS / name
    if not FONT_NAME.match(name) or not path.is_file():
        raise HTTPException(404, "No such font.")
    kind = "font/woff2" if name.endswith(".woff2") else "text/plain; charset=utf-8"
    return FileResponse(path, media_type=kind, headers=FONT_CACHE)


# Screenshots of students' results. The folder is kept out of GitHub (see
# .gitignore): a screenshot is only added to the site once the student has
# said it can be shown.
RESULTS = WEB / "results"
RESULT_NAME = re.compile(r"^[a-z0-9-]+\.png$")


@app.get("/results/{name}", include_in_schema=False)
def result_screenshot(name: str):
    path = RESULTS / name
    if not RESULT_NAME.match(name) or not path.is_file():
        raise HTTPException(404, "No such image.")
    return FileResponse(path, media_type="image/png", headers=ICON_CACHE)


@app.get("/eric.jpg", include_in_schema=False)
def tutor_photo():
    """Eric's photo on /tutor. Named, like the icons, so nothing else in web/ leaks."""
    path = WEB / "eric.jpg"
    if not path.exists():
        raise HTTPException(404, "No photo.")
    return FileResponse(path, media_type="image/jpeg", headers=ICON_CACHE)
