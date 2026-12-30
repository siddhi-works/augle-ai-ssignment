"""The routes for programs, among them the worker. Answers are JSON."""

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Request, Response, UploadFile
from pydantic import AwareDatetime

from assure import store
from assure.api.actions import add_photo, decide, decide_after_result
from assure.api.security import Anyone, Machine, Manager, Uploader, data, log_in
from assure.contract import Job, Login, RunFailure, RunResult, TakeJob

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
        return store.inspections(c)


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
    with data(request, who) as c:
        found = store.inspection(c, number)
    if found is None:
        raise HTTPException(404, "This inspection does not exist.")
    return found


@api.post("/runs/{run}/decide")
def decide_again(request: Request, who: Manager, run: UUID) -> dict[str, int]:
    return {"workers": decide(request, who, run)}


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
