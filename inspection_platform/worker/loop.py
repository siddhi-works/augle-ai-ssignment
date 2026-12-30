"""Takes jobs from the website, runs a detector and sends the raw boxes back. Knows nothing about models or the database.

The worker only ever calls the website, never the other way round, so no port of this computer has to be open.
"""

import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx

from assure.contract import Found, Job, RunFailure, RunResult

log = logging.getLogger("worker")
Detector = Callable[[bytes, int, int], list[Found]]  # the photo and the size it should have


class PhotoProblemError(Exception):
    """This photo can never be used, so trying again would not help."""


class Website:
    def __init__(
        self, http: httpx.Client, email: str, password: str, wait: Callable[[float], None] = time.sleep
    ) -> None:
        self.http, self.email, self.password, self.wait = http, email, password, wait

    def log_in(self) -> None:
        answer = self.http.post("/api/login", json={"email": self.email, "password": self.password})
        answer.raise_for_status()
        self.http.headers["Authorization"] = f"Bearer {answer.json()['token']}"

    def ask(self, method: str, path: str, tries: int = 5, **more: Any) -> httpx.Response:
        """Repeats a request whose answer got lost. All routes for the worker allow that."""
        for n in range(1, tries + 1):
            try:
                answer = self.http.request(method, path, **more)
                if answer.status_code == 401:
                    self.log_in()
                    answer = self.http.request(method, path, **more)
                if answer.status_code < 500:
                    return answer
                problem = f"status {answer.status_code}"
            except httpx.TransportError as error:
                problem = type(error).__name__
            log.warning("%s: %s, try %d of %d", path.rsplit("/", 1)[-1], problem, n, tries)
            if n < tries:
                self.wait(min(2**n, 20))
        raise ConnectionError(f"no answer from the website after {tries} tries")


def work_once(website: Website, detectors: Mapping[str, Detector], device: str) -> str | None:
    """Does one job. None: there was no work. Otherwise what became of it."""
    answer = website.ask("POST", "/api/jobs/take", json={"detectors": list(detectors)})
    answer.raise_for_status()
    if answer.json() is None:
        return None
    job = Job.model_validate(answer.json())
    path = f"/api/jobs/{job.run}"
    photo = website.ask("GET", f"{path}/photo", params={"fence": job.fence})
    if photo.status_code == 404:
        return "lost"
    photo.raise_for_status()
    body: RunResult | RunFailure
    try:
        start = time.perf_counter()
        found = detectors[job.detector](photo.content, job.width, job.height)
        spent = round((time.perf_counter() - start) * 1000)
        body = RunResult(fence=job.fence, milliseconds=spent, device=device, found=tuple(found))
    except PhotoProblemError as problem:
        body = RunFailure(fence=job.fence, error=str(problem), again=False)
    except Exception as error:
        log.exception("run %s failed", job.run)
        body = RunFailure(fence=job.fence, error=f"The model stopped with {type(error).__name__}.", again=True)
    done = isinstance(body, RunResult)
    sent = website.ask("POST", f"{path}/{'result' if done else 'failure'}", json=body.model_dump(mode="json"))
    if sent.status_code == 409:  # it took too long and somebody else has the job, or our first message did arrive
        return "lost"
    if sent.status_code == 422:
        refusal = RunFailure(fence=job.fence, error="The website refused the result of the model.", again=False)
        website.ask("POST", f"{path}/failure", json=refusal.model_dump(mode="json"))
        return "failed"
    sent.raise_for_status()
    return str(sent.json()["state"])


def work(
    website: Website, detectors: Mapping[str, Detector], device: str, once: bool = False, pause: float = 3
) -> None:
    """Works until it is stopped. With `once` it ends when there is no work left."""
    while True:
        try:
            state = work_once(website, detectors, device)
        except ConnectionError as problem:
            if once:
                raise
            log.warning("%s", problem)
            state = None
        if state:
            log.info("job: %s", state)
        elif once:
            return
        else:
            website.wait(pause)
