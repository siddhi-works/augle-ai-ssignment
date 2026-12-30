"""The worker's loop against a website that is played here, with broken connections at the worst moments."""

import json
from typing import Any
from uuid import uuid4

import httpx
import pytest
from loop import PhotoProblemError, Website, work, work_once

from assure.contract import Box, Found, Kind

SHA = "a" * 64
FOUND = [Found(kind=Kind.PERSON, score=0.9, box=Box(x1=1, y1=1, x2=9, y2=9))]


class Played:
    """A website with one job. `lose` names a path whose answers get lost: the website has done the work already."""

    def __init__(self, lose: str = "", times: int = 1) -> None:
        self.lose, self.times, self.run = lose, times, str(uuid4())
        self.open, self.token, self.logins = True, "", 0
        self.saved: list[Any] = []
        self.failed: list[Any] = []
        self.waited: list[float] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        reply = self.reply(path, json.loads(request.content) if request.content else None, request.headers)
        if self.lose and path.endswith(self.lose) and self.times:
            self.times -= 1
            raise httpx.ReadError("the line broke before the answer arrived")
        return reply

    def reply(self, path: str, body: Any, headers: httpx.Headers) -> httpx.Response:
        if path == "/api/login":
            self.logins += 1
            self.token = f"token {self.logins}"
            return httpx.Response(200, json={"token": self.token, "ends": 0})
        if headers.get("authorization") != f"Bearer {self.token}" or not self.token:
            return httpx.Response(401)
        if path.endswith("/take"):
            job = {
                "run": self.run,
                "inspection": str(uuid4()),
                "detector": SHA,
                "photo": SHA,
                "width": 10,
                "height": 10,
            }
            more = {"fence": 1, "lease_until": "2026-12-30T12:00:00Z"}
            taken, self.open = self.open, False
            return httpx.Response(200, content=json.dumps(job | more if taken else None))
        if path.endswith("/photo"):
            return httpx.Response(200, content=b"photo")
        if path.endswith("/failure"):
            self.failed.append(body)
            return httpx.Response(200, json={"state": "failed"})
        if body in self.saved:
            return httpx.Response(200, json={"state": "already saved"})
        self.saved.append(body)
        return httpx.Response(200, json={"state": "saved"})

    def website(self) -> Website:
        http = httpx.Client(transport=httpx.MockTransport(self.answer), base_url="http://site.test")
        return Website(http, "worker@example.test", "word", self.waited.append)


def good(content: bytes, width: int, height: int) -> list[Found]:
    assert (content, width, height) == (b"photo", 10, 10)
    return FOUND


def test_one_job_and_then_no_work() -> None:
    played = Played()
    website = played.website()
    assert work_once(website, {SHA: good}, "test") == "saved"
    assert work_once(website, {SHA: good}, "test") is None
    assert played.saved[0]["found"][0]["kind"] == "person"
    assert played.logins == 1  # it had no token, so it logged in by itself


def test_the_answer_gets_lost_after_saving_and_nothing_is_saved_twice() -> None:
    played, calls = Played(lose="/result", times=2), []

    def counted(content: bytes, width: int, height: int) -> list[Found]:
        calls.append(1)
        return FOUND

    assert work_once(played.website(), {SHA: counted}, "test") == "already saved"
    assert (len(played.saved), len(calls), played.waited) == (1, 1, [2, 4])  # the model ran once


def test_a_photo_that_cannot_be_opened_is_not_tried_again() -> None:
    def bad(content: bytes, width: int, height: int) -> list[Found]:
        raise PhotoProblemError("The photo cannot be opened.")

    played = Played()
    assert work_once(played.website(), {SHA: bad}, "test") == "failed"
    assert played.failed == [{"fence": 1, "error": "The photo cannot be opened.", "again": False}]


def test_a_crash_of_the_model_is_reported_without_private_details() -> None:
    def crash(content: bytes, width: int, height: int) -> list[Found]:
        raise RuntimeError("C:/Users/somebody/weights.pt")

    played = Played()
    work_once(played.website(), {SHA: crash}, "test")
    assert played.failed == [{"fence": 1, "error": "The model stopped with RuntimeError.", "again": True}]


def test_a_website_that_stays_away_ends_the_single_run() -> None:
    played = Played(lose="/take", times=99)
    with pytest.raises(ConnectionError):
        work(played.website(), {SHA: good}, "test", once=True)
    assert played.waited == [2, 4, 8, 16]
