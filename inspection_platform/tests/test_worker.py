"""The worker's loop against a website that is played here, with broken connections at the worst moments."""

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from loop import PhotoProblemError, Website, fetch, work, work_once
from shelf import Shelf

from assure.contract import Box, Found, Job, Kind

SHA = "a" * 64
ON = {SHA: "test"}
FOUND = [Found(kind=Kind.PERSON, score=0.9, box=Box(x1=1, y1=1, x2=9, y2=9))]

JOB = {"inspection": str(uuid4()), "detector": SHA, "photo": SHA, "width": 10, "height": 10, "fence": 1}
JOB |= {"lease_until": "2026-12-30T12:00:00Z"}


class Played:
    """A website with one job. `lose` names a path whose answers get lost: the website has done the work already."""

    def __init__(self, lose: str = "", times: int = 1) -> None:
        self.lose, self.times, self.run = lose, times, str(uuid4())
        self.open, self.token, self.logins = True, "", 0
        self.saved: list[Any] = []
        self.failed: list[Any] = []
        self.waited: list[float] = []
        self.down = False
        self.special: dict[str, httpx.Response] = {}  # {end of a path: the answer it gives instead}

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if self.down:
            raise httpx.ConnectError("no connection")
        for end, instead in self.special.items():
            if path.endswith(end):
                return instead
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
            taken, self.open = self.open, False
            return httpx.Response(200, content=json.dumps(JOB | {"run": self.run} if taken else None))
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


@pytest.fixture
def shelf(tmp_path: Path) -> Shelf:
    return Shelf(tmp_path)


def good(content: bytes, width: int, height: int) -> list[Found]:
    assert (content, width, height) == (b"photo", 10, 10)
    return FOUND


def test_one_job_and_then_no_work(shelf: Shelf) -> None:
    played = Played()
    website = played.website()
    assert work_once(website, {SHA: good}, ON, shelf) == ["saved"]
    assert work_once(website, {SHA: good}, ON, shelf) is None
    assert played.saved[0]["found"][0]["kind"] == "person"
    assert played.logins == 1  # it had no token, so it logged in by itself


def test_the_answer_gets_lost_after_saving_and_nothing_is_saved_twice(shelf: Shelf) -> None:
    played, calls = Played(lose="/result", times=2), []

    def counted(content: bytes, width: int, height: int) -> list[Found]:
        calls.append(1)
        return FOUND

    assert work_once(played.website(), {SHA: counted}, ON, shelf) == ["already saved"]
    assert (len(played.saved), len(calls), played.waited) == (1, 1, [2, 4])  # the model ran once


def test_a_photo_that_cannot_be_opened_is_not_tried_again(shelf: Shelf) -> None:
    def bad(content: bytes, width: int, height: int) -> list[Found]:
        raise PhotoProblemError("The photo cannot be opened.")

    played = Played()
    assert work_once(played.website(), {SHA: bad}, ON, shelf) == ["failed"]
    assert played.failed == [{"fence": 1, "error": "The photo cannot be opened.", "again": False}]


def test_a_crash_of_the_model_is_reported_without_private_details(shelf: Shelf) -> None:
    def crash(content: bytes, width: int, height: int) -> list[Found]:
        raise RuntimeError("C:/Users/somebody/weights.pt")

    played = Played()
    work_once(played.website(), {SHA: crash}, ON, shelf)
    assert played.failed == [{"fence": 1, "error": "The model stopped with RuntimeError.", "again": True}]


def test_a_website_that_stays_away_ends_the_single_run(shelf: Shelf) -> None:
    played = Played(lose="/take", times=99)
    with pytest.raises(ConnectionError):
        work(played.website(), {SHA: good}, ON, shelf, once=True)
    assert played.waited == [2, 4, 8, 16]


def test_the_connection_breaks_while_the_model_works_and_the_result_is_sent_later(shelf: Shelf, tmp_path: Path) -> None:
    played, calls = Played(), []

    def then_down(content: bytes, width: int, height: int) -> list[Found]:
        calls.append(1)
        played.down = True
        return FOUND

    assert work_once(played.website(), {SHA: then_down}, ON, shelf) == []
    assert played.saved == [] and len(shelf.waiting()) == 1 and shelf.count() == 0
    with pytest.raises(ConnectionError):
        work_once(played.website(), {SHA: then_down}, ON, shelf)
    played.down = False
    after_restart = Shelf(tmp_path)  # another start of the program
    assert work_once(played.website(), {SHA: then_down}, ON, after_restart) == ["saved"]
    assert (len(played.saved), len(calls), after_restart.waiting()) == (1, 1, [])
    assert work_once(played.website(), {SHA: then_down}, ON, after_restart) is None


def test_a_photo_that_is_already_here_is_judged_without_a_connection(shelf: Shelf) -> None:
    played = Played(lose="/photo", times=0)
    website = played.website()
    fetch(website, {SHA: good}, shelf, 1, 1)
    played.down = True
    assert work_once(website, {SHA: good}, ON, shelf, tries=1) == []
    played.down = False
    assert work_once(website, {SHA: good}, ON, shelf) == ["saved"]


def test_a_result_that_somebody_else_gave_meanwhile_is_dropped(shelf: Shelf) -> None:
    played = Played()
    played.special["/result"] = httpx.Response(409)
    assert work_once(played.website(), {SHA: good}, ON, shelf) == ["lost"]
    assert shelf.waiting() == []


def test_a_result_that_the_website_refuses_becomes_a_failure(shelf: Shelf) -> None:
    played = Played()
    played.special["/result"] = httpx.Response(422)
    assert work_once(played.website(), {SHA: good}, ON, shelf) == ["failed"]
    assert played.failed[0]["again"] is False and shelf.waiting() == []


def test_an_unknown_refusal_is_put_aside_and_blocks_nothing(shelf: Shelf) -> None:
    played = Played()
    played.special["/result"] = httpx.Response(403)
    assert work_once(played.website(), {SHA: good}, ON, shelf) == ["put aside"]
    assert shelf.waiting() == [] and len(list(shelf.refused.glob("*.json"))) == 1


def test_a_login_that_fails_because_the_website_is_away_does_not_end_the_worker(shelf: Shelf) -> None:
    played = Played()
    played.special["/login"] = httpx.Response(502)
    with pytest.raises(ConnectionError):
        work_once(played.website(), {SHA: good}, ON, shelf, tries=2)
    played.special["/login"] = httpx.Response(401)  # but a wrong password does
    with pytest.raises(httpx.HTTPStatusError):
        work_once(played.website(), {SHA: good}, ON, shelf, tries=2)


def test_a_break_while_writing_leaves_no_half_photo(tmp_path: Path) -> None:
    (tmp_path / "photos").mkdir()
    (tmp_path / "photos" / f"{uuid4()}.json.half").write_bytes(b"{")
    (tmp_path / "photos" / f"{uuid4()}.photo").write_bytes(b"photo")  # its job was never written
    shelf = Shelf(tmp_path)
    assert shelf.count() == 0 and list(shelf.jobs()) == [] and list(shelf.photos.iterdir()) == []


def test_without_a_connection_the_work_on_the_photos_here_does_not_wait(shelf: Shelf) -> None:
    played = Played()
    played.down = True
    for n in range(3):
        shelf.keep_photo(Job.model_validate(JOB | {"run": str(uuid4()), "fence": n}), b"photo")
    website = played.website()
    for left in (2, 1):
        assert work_once(website, {SHA: good}, ON, shelf) == [] and shelf.count() == left
    assert played.waited == [] and len(shelf.waiting()) == 2


def test_a_damaged_file_does_not_stop_the_worker(shelf: Shelf, tmp_path: Path) -> None:
    for place in (shelf.photos, shelf.results):
        (place / f"{uuid4()}.json").write_bytes(b"")
    (shelf.results / f"{uuid4()}.json").write_bytes(b"[1]")
    shelf = Shelf(tmp_path)  # the next start
    assert work_once(Played().website(), {SHA: good}, ON, shelf) == ["saved"]
    assert len(list(shelf.refused.glob("*.json"))) == 3 and shelf.count() == 0 and shelf.waiting() == []
