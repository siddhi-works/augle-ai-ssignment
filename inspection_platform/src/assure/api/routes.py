"""The routes for programs, among them the worker. Answers are JSON."""

import json
import logging
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Request, Response, UploadFile
from pydantic import AwareDatetime

from assure import assistant, checks, replay, reviews, second, store, trace
from assure.api.actions import (
    add_photo,
    all_inspections,
    decide,
    decide_after_result,
    look,
    open_case,
    open_run,
    second_check_after_result,
)
from assure.api.security import Anyone, Machine, Manager, Reviewer, Uploader, data, log_in
from assure.contract import Job, Login, NewReview, RunFailure, RunResult, TakeJob, Trial

log = logging.getLogger("assure")
api = APIRouter(prefix="/api")


@api.post("/login")
def login(request: Request, body: Login) -> dict[str, str | int]:
    token, ends = log_in(request, body)
    return {"token": token, "ends": ends}


@api.get("/me")
def me(who: Anyone) -> dict[str, Any]:
    return {"name": who.name, "role": who.role, "sites": who.sites}


@api.get("/sites")
def sites(request: Request, who: Anyone) -> list[dict[str, Any]]:
    with data(request, who) as c:
        return store.sites(c)


@api.get("/inspections")
def inspections(request: Request, who: Anyone) -> list[dict[str, Any]]:
    with data(request, who) as c:
        return all_inspections(c, who)


@api.post("/inspections", status_code=201)
def new_inspection(
    request: Request,
    response: Response,
    who: Uploader,
    site: Annotated[UUID, Form()],
    captured_at: Annotated[AwareDatetime, Form()],
    key: Annotated[str, Form(min_length=1, max_length=200)],
    model: Annotated[list[str], Form()],
    photo: UploadFile,
) -> dict[str, UUID]:
    """201 for a new inspection, 200 if the same one was sent before."""
    number, new = add_photo(request, who, site, captured_at, key, model, photo)
    response.status_code = 201 if new else 200
    return {"id": number}


@api.get("/inspections/{number}")
def inspection(request: Request, who: Anyone, number: UUID) -> dict[str, Any]:
    return look(request, who, number)


@api.post("/runs/{run}/decide")
def decide_again(request: Request, who: Manager, run: UUID) -> dict[str, int]:
    return {"workers": decide(request, who, run)}


# ---------------------------------------------------------------- reviews and comparisons
@api.post("/inspections/{number}/reviews", status_code=201)
def new_review(request: Request, response: Response, who: Reviewer, number: UUID, body: NewReview) -> dict[str, int]:
    """201 for a new answer, 200 if exactly this one was sent before."""
    try:
        with data(request, who) as c:
            saved = reviews.save(c, number, who.member, body)
    except store.ConflictError as problem:
        raise HTTPException(409, str(problem)) from None
    if saved is None:
        raise HTTPException(404, "This inspection does not exist.")
    response.status_code = 201 if saved[1] else 200
    return {"revision": saved[0]}


@api.get("/inspections/{number}/reviews")
def all_reviews(request: Request, who: Anyone, number: UUID) -> list[dict[str, Any]]:
    with open_case(request, who, number) as c:
        return reviews.all_of(c, number)


@api.get("/inspections/{number}/against-person")
def against_person(
    request: Request, who: Anyone, number: UUID, run: UUID, rules: checks.Rules = "today-1", corrected: bool = False
) -> dict[str, Any]:
    """What this run found, missed and called wrong, measured by the answer of a person."""
    with open_case(request, who, number) as c:
        wanted = [w for w in checks.cases(c, inspection=number) if w.run == run]
        if not wanted:
            raise HTTPException(404, "This run does not exist or has no result.")
        return checks.against_person(c, wanted, rules, corrected)


@api.get("/inspections/{number}/compare")
def compare_runs(
    request: Request,
    who: Anyone,
    number: UUID,
    left: UUID,
    right: UUID,
    left_rules: checks.Rules = "today-1",
    right_rules: checks.Rules = "today-1",
) -> dict[str, Any]:
    with open_case(request, who, number) as c:
        found = checks.two_runs(c, number, (left, left_rules), (right, right_rules))
    if found is None:
        raise HTTPException(404, "One of the runs does not exist or has no result.")
    return found


@api.get("/runs/{run}/worker")
def one_worker(
    request: Request,
    who: Anyone,
    run: UUID,
    box: UUID | None = None,
    review: UUID | None = None,
    tap: UUID | None = None,
    rules: checks.Rules = "today-1",
) -> dict[str, Any]:
    """Everything behind one case of a number: photo, boxes, the person's answer, the rule with its text, the decision."""
    with open_run(request, who, run) as (c, case):
        found = trace.worker(c, case, rules, box=box, review=review, tap=tap)
    if found is None:
        raise HTTPException(404, "There is no such worker in this run.")
    return found


@api.get("/runs/{run}/receipt")
def receipt(request: Request, who: Anyone, run: UUID) -> Response:
    """A file that scripts/check_receipt.py can check without this website."""
    with open_run(request, who, run) as (c, case):
        content = trace.receipt_of(c, case)
    name = {"Content-Disposition": f'attachment; filename="receipt-{run}.json"'}
    return Response(json.dumps(content, ensure_ascii=False, indent=1), media_type="application/json", headers=name)


def detector_of(request: Request, model: str) -> str:
    known: dict[str, str] = request.app.state.detectors
    if model not in known:
        raise HTTPException(422, f"Choose one model: {', '.join(known)}.")
    return known[model]


@api.get("/summary")
def summary(
    request: Request, who: Manager, model: str, rules: checks.Rules = "today-1", corrected: bool = False
) -> dict[str, Any]:
    """The same numbers over all photos of the manager's sites."""
    detector = detector_of(request, model)
    with data(request, who) as c:
        found = checks.against_person(c, checks.cases(c, detector=detector), rules, corrected)
        return {"model": model, "photos_without_a_result": checks.unfinished(c, detector)} | found


@api.get("/second-check")
def second_check(request: Request, who: Manager, corrected: bool = False) -> dict[str, Any]:
    """What the small model at the site loses, and how much of it comes back with the second check."""
    with data(request, who) as c:
        return second.report(
            c, "own-cnn-v2-edge", request.app.state.detectors, corrected, request.app.state.second_check
        )


@api.post("/replay")
def try_a_rule(request: Request, who: Manager, body: Trial) -> dict[str, Any]:
    """What would change with another rule. Saves nothing: a real decision never changes because of a trial."""
    detector = detector_of(request, body.model)
    with data(request, who) as c:
        found = replay.over(c, checks.cases(c, detector=detector), body.rule, body.worker_rules)
        return {"model": body.model, "photos_without_a_result": checks.unfinished(c, detector)} | found


@api.post("/replay/grid")
def four_answers(request: Request, who: Manager, body: Trial) -> dict[str, Any]:
    """Two versions of the worker rules times two safety rules, on the same boxes."""
    detector = detector_of(request, body.model)
    with data(request, who) as c:
        found = replay.grid(c, checks.cases(c, detector=detector), body.rule)
        return {"model": body.model, "photos_without_a_result": checks.unfinished(c, detector)} | found


# ---------------------------------------------------------------- questions
@api.post("/plan")
def run_plan(request: Request, who: Manager, body: assistant.Plan) -> dict[str, Any]:
    """The menu of the assistant without a language model: it works even if that one is switched off."""
    with data(request, who) as c:
        return assistant.answer(c, body, assistant.menu(c, request.app.state.detectors))


@api.post("/ask")
def ask(request: Request, who: Manager, body: assistant.Question) -> dict[str, Any]:
    planner: assistant.Planner | None = request.app.state.planner
    if planner is None:
        raise HTTPException(503, "The assistant is switched off. All reports work without it.")
    with data(request, who) as c:
        menu = assistant.menu(c, request.app.state.detectors)
    try:  # without a connection to the database, because this can take long
        text = planner(body.question, menu)
    except Exception:
        log.exception("the language model did not answer")
        raise HTTPException(503, "The assistant cannot be reached. All reports work without it.") from None
    with data(request, who) as c:
        return assistant.ask(c, text, menu)


# ---------------------------------------------------------------- for the worker
@api.post("/jobs/take")
def take(request: Request, who: Machine, body: TakeJob) -> Job | None:
    """The next job, or null if there is no work."""
    known = set(request.app.state.detectors.values())
    with data(request, who) as c:
        job = store.take_job(c, who.member, [d for d in body.detectors if d in known])
    return job


@api.get("/jobs/{run}/photo", response_class=Response)
def job_photo(request: Request, who: Machine, run: UUID, fence: int) -> Response:
    with data(request, who) as c:
        found = store.photo_of_job(c, run, who.member, fence)
    if found is None:
        raise HTTPException(404, "You do not hold this job.")
    return Response(bytes(found["content"]), media_type=found["mime"])


@api.post("/jobs/{run}/result")
def job_result(request: Request, who: Machine, run: UUID, body: RunResult) -> dict[str, str]:
    try:
        with data(request, who) as c:
            state = store.save_result(c, run, who.member, body, request.app.state.manifests)
    except store.ConflictError as problem:
        raise HTTPException(409, str(problem)) from None
    except ValueError as problem:
        raise HTTPException(422, f"The result holds {problem}.") from None
    if state is None:
        raise HTTPException(404, "This job does not exist.")
    decide_after_result(request, who, run)  # its own transaction
    second_check_after_result(request, who, run)
    return {"state": state}


@api.post("/jobs/{run}/failure")
def job_failure(request: Request, who: Machine, run: UUID, body: RunFailure) -> dict[str, str]:
    try:
        with data(request, who) as c:
            state = store.save_failure(c, run, who.member, body.fence, body.error, body.again)
    except store.ConflictError as problem:
        raise HTTPException(409, str(problem)) from None
    if state is None:
        raise HTTPException(404, "This job does not exist.")
    return {"state": state}
