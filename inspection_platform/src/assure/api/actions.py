"""What both the JSON routes and the pages do."""

import logging
from datetime import UTC, datetime, timedelta
from uuid import UUID

from fastapi import HTTPException, Request, UploadFile

from assure import store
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
