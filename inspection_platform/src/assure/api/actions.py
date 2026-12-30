"""What both the JSON routes and the pages do."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from fastapi import HTTPException, Request, UploadFile
from sqlalchemy import Connection

from assure import checks, reviews, second, store
from assure.api.security import Visitor, data
from assure.photos import LARGEST, BadPhotoError, read_photo

log = logging.getLogger("assure")


def add_photo(
    request: Request,
    who: Visitor,
    site: UUID,
    captured_at: datetime,
    key: str,
    models: list[str],
    file: UploadFile,
) -> tuple[UUID, bool]:
    """`captured_at` without a time zone means the clock of the site."""
    known = request.app.state.detectors
    if site not in who.sites:
        raise HTTPException(404, "This site does not exist.")
    if not models or not set(models) <= set(known):
        raise HTTPException(422, f"Choose at least one model: {', '.join(known)}.")
    try:
        photo = read_photo(file.file.read(LARGEST + 1))
    except BadPhotoError as problem:
        raise HTTPException(422, str(problem)) from None
    try:
        with data(request, who) as c:
            moment = captured_at if captured_at.tzinfo else store.moment_at(c, site, captured_at)
            if moment > datetime.now(UTC) + timedelta(minutes=5):
                raise HTTPException(422, "The photo cannot be from the future.")
            place = {"o": who.organisation, "s": site}
            return store.add_inspection(c, place, photo, moment, key, [known[m] for m in dict.fromkeys(models)])
    except store.ConflictError as problem:
        raise HTTPException(409, str(problem)) from None


ANSWER_FIRST = "Please save your own answer first. Then you see what the others and the models saw."


def must_answer_first(c: Connection, who: Visitor, number: UUID) -> bool:
    """A reviewer sees nothing of a model or of another reviewer before giving an own answer."""
    return who.role == "reviewer" and not reviews.has_answered(c, number, who.member)


@contextmanager
def open_case(request: Request, who: Visitor, number: UUID) -> Iterator[Connection]:
    """A connection for questions about results of this photo, if the visitor may already see them."""
    with data(request, who) as c:
        if store.photo_size(c, number) is None:
            raise HTTPException(404, "This inspection does not exist.")
        if must_answer_first(c, who, number):
            raise HTTPException(403, ANSWER_FIRST)
        yield c


@contextmanager
def open_run(request: Request, who: Visitor, run: UUID) -> Iterator[tuple[Connection, checks.Case]]:
    """The same for one finished run. Its own photo decides, so nobody gets in with the number of another one."""
    with data(request, who) as c:
        case = next(iter(checks.cases(c, run=run)), None)
        if case is None:
            raise HTTPException(404, "This run does not exist or has no result.")
        if must_answer_first(c, who, case.inspection):
            raise HTTPException(403, ANSWER_FIRST)
        yield c, case


def all_inspections(c: Connection, who: Visitor) -> list[dict[str, Any]]:
    return store.inspections(c, who.member if who.role == "reviewer" else None)


def look(request: Request, who: Visitor, number: UUID) -> dict[str, Any]:
    """One inspection as this visitor may see it. The routes and the pages both use this."""
    with data(request, who) as c:
        found = store.inspection(c, number)
        if found is None:
            raise HTTPException(404, "This inspection does not exist.")
        found["hidden"] = must_answer_first(c, who, number)
        shown = request.app.state.second_check and not found["hidden"]
        found["second_check"] = second.about(c, number) if shown else None
    if found["hidden"]:
        found["runs"] = []  # not even which models: a second one would tell that the first one hesitated
    return found


def decide(request: Request, who: Visitor, run: UUID) -> int:
    """The number of workers that have a decision now."""
    try:
        with data(request, who) as c:
            number = store.decide_run(c, run)
    except store.ConflictError as problem:
        raise HTTPException(409, str(problem)) from None
    except NotImplementedError:
        raise HTTPException(501, "The safety rule is not written yet.") from None
    if number is None:
        raise HTTPException(404, "This run does not exist.")
    return number


def decide_after_result(request: Request, who: Visitor, run: UUID) -> None:
    """A fault in the rule must never cost the result of the model: that is already saved, and this can be repeated."""
    try:
        decide(request, who, run)
    except HTTPException as problem:
        log.warning("run %s has no decision yet: %s", run, problem.detail)
    except Exception:
        log.exception("run %s has no decision yet", run)


def second_check_after_result(request: Request, who: Visitor, run: UUID) -> None:
    """Asked again with every repeated message, so a break between the two steps loses nothing."""
    if not request.app.state.second_check:
        return
    try:
        with data(request, who) as c:
            second.ask(c, run, request.app.state.detectors)
    except Exception:
        log.exception("run %s: the second check could not be asked for", run)
