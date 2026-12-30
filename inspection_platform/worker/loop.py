"""Takes jobs from the website, runs a detector and sends the raw boxes back. Knows nothing about models or the database.

The worker only ever calls the website, never the other way round, so no port of this computer has to be open.
Photos and results lie on the disk until the website has the answer. A broken connection or a restart loses nothing.
"""

import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from shelf import Shelf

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

    def log_in(self) -> httpx.Response:
        answer = self.http.post("/api/login", json={"email": self.email, "password": self.password})
        if answer.is_success:
            self.http.headers["Authorization"] = f"Bearer {answer.json()['token']}"
        return answer

    def ask(self, method: str, path: str, tries: int = 5, **more: Any) -> httpx.Response:
        """Repeats a request whose answer got lost. All routes for the worker allow that."""
        for n in range(1, tries + 1):
            try:
                answer = self.http.request(method, path, **more)
                if answer.status_code == 401:
                    login = self.log_in()
                    if login.status_code >= 500:  # the website is away, the password is not wrong
                        raise httpx.ConnectError("no login")
                    login.raise_for_status()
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


def send(website: Website, shelf: Shelf, tries: int) -> list[str]:
    """Sends everything that waits. What became of each one. A ConnectionError leaves the rest on the disk."""
    states = []
    for file, kind, body in shelf.waiting():
        path = f"/api/jobs/{file.stem}"
        sent = website.ask("POST", f"{path}/{kind}", tries, json=body)
        if sent.status_code == 422 and kind == "result":
            refusal = RunFailure(fence=body["fence"], error="The website refused the result of the model.", again=False)
            sent = website.ask("POST", f"{path}/failure", tries, json=refusal.model_dump(mode="json"))
        if sent.is_success:
            states.append(str(sent.json()["state"]))
            file.unlink()
        elif sent.status_code in (404, 409):  # somebody else has the job by now, and that answer counts
            states.append("lost")
            file.unlink()
        else:  # never thrown away in silence, but it must not block the others
            log.error("run %s was refused with status %d and put aside", file.stem, sent.status_code)
            states.append("put aside")
            shelf.put_aside(file)
    return states


def fetch(website: Website, detectors: Mapping[str, Detector], shelf: Shelf, ahead: int, tries: int) -> None:
    """Takes jobs with their photos, so that there is work if the connection breaks."""
    while shelf.count() < ahead:
        answer = website.ask("POST", "/api/jobs/take", tries, json={"detectors": list(detectors)})
        answer.raise_for_status()
        if answer.json() is None:
            return
        job = Job.model_validate(answer.json())
        photo = website.ask("GET", f"/api/jobs/{job.run}/photo", tries, params={"fence": job.fence})
        if photo.status_code != 404:
            photo.raise_for_status()
            shelf.keep_photo(job, photo.content)


def judge(detectors: Mapping[str, Detector], devices: Mapping[str, str], shelf: Shelf) -> bool:
    """Does the oldest job on the disk. Needs no connection. False: there was none."""
    job, photo = next(shelf.jobs(), (None, b""))
    if job is None:
        return False
    if job.detector not in detectors:  # the settings were changed: the website gives it to another computer later
        shelf.drop_photo(job)
        return True
    body: RunResult | RunFailure
    try:
        start = time.perf_counter()
        found = detectors[job.detector](photo, job.width, job.height)
        spent = round((time.perf_counter() - start) * 1000)
        body = RunResult(fence=job.fence, milliseconds=spent, device=devices[job.detector], found=tuple(found))
    except PhotoProblemError as problem:
        body = RunFailure(fence=job.fence, error=str(problem), again=False)
    except Exception as error:
        log.exception("run %s failed", job.run)
        body = RunFailure(fence=job.fence, error=f"The model stopped with {type(error).__name__}.", again=True)
    kind = "result" if isinstance(body, RunResult) else "failure"
    shelf.keep_result(job, kind, body.model_dump(mode="json"))
    return True


def work_once(
    website: Website,
    detectors: Mapping[str, Detector],
    devices: Mapping[str, str],
    shelf: Shelf,
    ahead: int = 1,
    tries: int = 5,
) -> list[str] | None:
    """One round: send what waits, fetch, judge one photo, send it. None: there was nothing to do.

    While photos lie here, a silent website is asked only once: waiting for it would stop the work.
    Sending comes first. Otherwise the website could give out a job again whose result lies here already.
    """
    states: list[str] = []
    problem: ConnectionError | None = None
    try:
        patience = 1 if shelf.count() else tries
        states += send(website, shelf, patience)
        fetch(website, detectors, shelf, ahead, patience)
    except ConnectionError as error:
        problem = error
    worked = judge(detectors, devices, shelf)
    if problem:
        if not worked:
            raise problem
        return states
    try:
        states += send(website, shelf, 1 if shelf.count() else tries)
    except ConnectionError as error:
        log.warning("%s: %d results wait on this computer", error, len(shelf.waiting()))
    return states if worked or states else None


def work(
    website: Website,
    detectors: Mapping[str, Detector],
    devices: Mapping[str, str],
    shelf: Shelf,
    ahead: int = 1,
    once: bool = False,
    pause: float = 3,
) -> None:
    """Works until it is stopped. With `once` it ends when no work is left and everything is sent."""
    tries = 5
    while True:
        try:
            states = work_once(website, detectors, devices, shelf, ahead, tries)
            tries = 5 if states or not shelf.waiting() else 1
        except ConnectionError as problem:
            if once:
                raise
            log.warning("%s", problem)
            states, tries = [], 1  # nothing left to do without a connection: ask again after a pause
            website.wait(pause)
            continue
        for state in states or ():
            log.info("job: %s", state)
        if states is None:
            if once:
                return
            website.wait(pause)
