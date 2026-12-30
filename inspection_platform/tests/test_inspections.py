"""From the upload to the saved result, and who may see it. The worker is played by hand here."""

import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from assure import auth, policy, store
from assure.api import security
from assure.api.app import app
from assure.auth import hash_password
from assure.contract import Decision, Evidence, PolicyRule, Result
from assure.registry import detectors
from tests.conftest import Place
from tests.samples import png

PASSWORD = "a password for tests"
with pytest.MonkeyPatch.context() as cheap:  # test_auth.py tests the real strength; here a login only has to work
    cheap.setattr(auth, "N", 2**4)
    HASH = hash_password(PASSWORD)
SHA = {m.name: key for key, m in detectors().items()}
PERSON = {"kind": "person", "score": 0.9, "box": {"x1": 10, "y1": 0, "x2": 40, "y2": 80}}
HAT = {"kind": "hard_hat", "score": 0.8, "box": {"x1": 20, "y1": 0, "x2": 30, "y2": 8}}


@pytest.fixture(scope="module")
def running(addresses: tuple[str, str]) -> Iterator[TestClient]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ASSURE_APP_URL", addresses[1])
        patch.setenv("ASSURE_TOKEN_SECRET", "only-for-tests-" * 4)
        with TestClient(app, base_url="http://site.test") as client:
            yield client


@dataclass
class World:
    http: TestClient
    owner: Engine
    place: Place

    def person(self, role: str, place: Place | None = None, sites: int = 1) -> dict[str, str]:
        """A new member with this role, logged in: the headers of the login."""
        place, email = place or self.place, f"{uuid4().hex}@example.test"
        with self.owner.begin() as c:
            member = c.execute(
                text(
                    "insert into member (organisation_id, email, display_name, role, password_hash)"
                    " values (:o, :e, '<i>Test</i>', :r, :h) returning id"
                ),
                {"o": place.organisation, "e": email, "r": role, "h": HASH},
            ).scalar_one()
            if sites:
                c.execute(
                    text("insert into member_site values (:o, :m, :s)"),
                    {"o": place.organisation, "m": member, "s": place.site},
                )
        answer = self.http.post("/api/login", json={"email": email, "password": PASSWORD})
        assert answer.status_code == 200
        return {"Authorization": f"Bearer {answer.json()['token']}", "x-email": email}

    def upload(self, who: dict[str, str], content: bytes | None = None, **change: Any) -> Any:
        form = {
            "site": str(self.place.site),
            "captured_at": "2026-12-30T09:00:00+05:30",
            "key": uuid4().hex,
            "model": ["own-cnn-v2"],
        }
        photo = content if content is not None else png(shade=uuid4().int % 256, height=80 + uuid4().int % 40)
        return self.http.post(
            "/api/inspections", data=form | change, files={"photo": ("../../x.php", photo)}, headers=who
        )

    def take(self, worker: dict[str, str], *models: str) -> Any:
        body = {"detectors": [SHA[m] for m in models or ("own-cnn-v2",)]}
        return self.http.post("/api/jobs/take", json=body, headers=worker).json()

    def result(self, worker: dict[str, str], job: Any, *found: Any, **change: Any) -> Any:
        body = {"fence": job["fence"], "milliseconds": 1234, "device": "test", "found": found} | change
        return self.http.post(f"/api/jobs/{job['run']}/result", json=body, headers=worker)

    def later(self, job: Any) -> None:
        """The lease of this job is over."""
        with self.owner.begin() as c:
            c.execute(
                text("update job set lease_until = now() - interval '1 second' where run_id = :r"), {"r": job["run"]}
            )

    def look(self, who: dict[str, str], number: str) -> Any:
        return self.http.get(f"/api/inspections/{number}", headers=who).json()


@pytest.fixture
def world(running: TestClient, owner: Engine, place: Place) -> World:
    running.cookies.clear()
    app.state.planner = None
    app.state.second_check = False
    with owner.begin() as c:
        store.sync_detectors(c, detectors())
    return World(running, owner, place)


def rule_for_tests(evidence: Evidence, rule: PolicyRule) -> Decision:
    """Not the real rule: only something that gives an answer, to test the way to the database."""
    return Decision(result=Result.CHECK, reasons=(f"{len(rule.requires)} groups",))


def add_policy(world: World, version: str, start: str, end: str | None, site: bool = False) -> None:
    with world.owner.begin() as c:
        c.execute(
            text(
                "insert into policy_version (organisation_id, site_id, name, version, rule, valid_from, valid_until,"
                " clause_id, approved_by)"
                " values (:o, :s, 'clothing', :v, '{\"requires\": [[\"hard_hat\"]]}', :a, :b, :c, :m)"
            ),
            {"o": world.place.organisation, "s": world.place.site if site else None, "v": version, "a": start, "b": end}
            | {"c": world.place.policy_clause, "m": world.place.member},
        )


def every_route(routes: Iterable[Any]) -> Iterator[tuple[str, str]]:
    """(method, path) of all routes, also of the included parts. An unknown kind of route fails the test."""
    for route in routes:
        if part := getattr(route, "original_router", None):
            yield from every_route(part.routes)
        else:
            yield from ((method, route.path) for method in route.methods)


# ---------------------------------------------------------------- login
def test_without_a_login_nothing_is_visible(world: World) -> None:
    docs = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}  # they show the shapes, no data
    open_ = {"/health", "/version", "/", "/login", "/logout", "/api/login"} | docs
    closed = [(method, path) for method, path in every_route(app.routes) if path not in open_]
    for method, path in closed:
        answer = world.http.request(method, re.sub(r"{\w+}", str(uuid4()), path), follow_redirects=False)
        assert answer.status_code == (401 if path.startswith("/api") else 303), f"{method} {path}"
        assert "Site" not in answer.text
    assert len(closed) >= 13


def test_wrong_logins_look_the_same_and_have_to_wait(world: World) -> None:
    who = world.person("inspector")
    wrong = [
        world.http.post("/api/login", json={"email": e, "password": "wrong"})
        for e in (who["x-email"], "nobody@example.test")
    ]
    assert [w.status_code for w in wrong] == [401, 401]
    assert wrong[0].json() == wrong[1].json()
    for _ in range(9):
        security.throttle.failed(who["x-email"])
    right = world.http.post("/api/login", json={"email": who["x-email"], "password": PASSWORD})
    assert right.status_code == 429


def test_a_blocked_member_is_out_at_once(world: World) -> None:
    who = world.person("inspector")
    assert world.http.get("/api/me", headers=who).json()["role"] == "inspector"
    with world.owner.begin() as c:
        c.execute(text("update member set active = false where email = :e"), {"e": who["x-email"]})
    assert world.http.get("/api/me", headers=who).status_code == 401


def test_each_role_has_its_own_doors(world: World) -> None:
    run = uuid4()
    for role, upload, decide, take, view in (
        ("inspector", 201, 403, 403, 200),
        ("reviewer", 403, 403, 403, 200),
        ("manager", 201, 404, 403, 200),
        ("worker", 403, 403, 200, 403),
    ):
        who = world.person(role)
        assert world.upload(who).status_code == upload, role
        assert world.http.post(f"/api/runs/{run}/decide", headers=who).status_code == decide, role
        assert world.http.post("/api/jobs/take", json={"detectors": ["0" * 64]}, headers=who).status_code == take, role
        assert world.http.get("/api/inspections", headers=who).status_code == view, role


def test_other_companies_and_other_sites_see_nothing(world: World, stranger: Place, sister: Place) -> None:
    who = world.person("inspector")
    number = world.upload(who).json()["id"]
    for other in (world.person("manager", stranger), world.person("manager", sister), world.person("manager", sites=0)):
        assert world.http.get(f"/api/inspections/{number}", headers=other).status_code == 404
        assert world.http.get(f"/inspections/{number}/photo", headers=other).status_code == 404
        assert number not in world.http.get("/api/inspections", headers=other).text
        assert world.upload(other).status_code == 404  # into a site that is not theirs
    job = world.take(world.person("worker"))
    assert world.result(world.person("worker", stranger), job).status_code == 404
    assert world.take(world.person("worker", stranger)) is None


# ---------------------------------------------------------------- upload
def test_the_same_upload_twice_is_one_inspection(world: World) -> None:
    who, photo = world.person("inspector"), png()
    first, second = (world.upload(who, photo, key="case 1") for _ in range(2))
    assert (first.status_code, second.status_code) == (201, 200)
    assert first.json() == second.json()
    assert len(world.look(who, first.json()["id"])["runs"]) == 1
    assert world.upload(who, png(shade=9), key="case 1").status_code == 409
    assert world.upload(who, photo, key="case 1", captured_at="2026-12-29T09:00:00Z").status_code == 409
    other = world.upload(who, photo, key="case 2")  # the same photo as another case
    assert other.status_code == 201
    assert other.json() != first.json()


def test_what_is_not_a_usable_photo_is_refused(world: World) -> None:
    who = world.person("inspector")
    assert world.upload(who, b"<script>").status_code == 422
    assert world.upload(who, captured_at="2099-01-01T00:00:00Z").status_code == 422
    assert world.upload(who, captured_at="2026-12-30T09:00:00").status_code == 422  # a program has to say the time zone
    assert world.upload(who, model=["another model"]).status_code == 422
    assert world.upload(who, b"\xff\xd8\xff" + bytes(16_000_000)).status_code == 413
    assert world.http.get("/api/inspections", headers=who).json()[0]["id"] == str(world.place.inspection)


# ---------------------------------------------------------------- the way of a job
def test_from_the_upload_to_the_result(world: World) -> None:
    who, worker, photo = world.person("inspector"), world.person("worker"), png(100, 80, 7)
    number = world.upload(who, photo).json()["id"]
    assert world.take(worker, "photo-pair") is None  # this worker has another model
    job = world.take(worker)
    assert (job["inspection"], job["width"], job["height"], job["fence"]) == (number, 100, 80, 1)
    path = f"/api/jobs/{job['run']}/photo"
    assert world.http.get(path, params={"fence": 1}, headers=worker).content == photo
    assert world.http.get(path, params={"fence": 0}, headers=worker).status_code == 404
    assert world.look(who, number)["runs"][0]["state"] == "taken"
    low = HAT | {"score": 0.06}
    assert world.result(worker, job, PERSON, HAT, low).json() == {"state": "saved"}
    run = world.look(who, number)["runs"][0]
    assert (run["state"], run["detector_sha256"], run["milliseconds"], run["boxes"]) == (
        "done",
        SHA["own-cnn-v2"],
        1234,
        3,
    )
    assert [(k, v["seen"]) for k, v in run["workers"][0]["items"].items()] == [
        ("hard_hat", "worn"),
        ("safety_vest", "not_seen"),
        ("hivis_jacket", "unsupported"),
    ]
    assert run["workers"][0]["result"] is None  # without a policy there is no decision, and the result is still saved
    assert world.take(worker) is None


def test_a_result_sent_twice_is_saved_once_and_a_late_worker_cannot_write(world: World) -> None:
    who, slow, fast = world.person("inspector"), world.person("worker"), world.person("worker")
    number = world.upload(who).json()["id"]
    old = world.take(slow)
    assert world.take(fast) is None
    world.later(old)
    new = world.take(fast)
    assert (new["run"], new["fence"]) == (old["run"], old["fence"] + 1)
    assert world.result(slow, old, PERSON).status_code == 409
    assert world.result(slow, new, PERSON).status_code == 409  # the right number, but not their job
    assert [world.result(fast, new, PERSON, HAT).json()["state"] for _ in range(2)] == ["saved", "already saved"]
    assert world.result(slow, old).status_code == 409
    assert world.look(who, number)["runs"][0]["boxes"] == 2


def test_a_silent_worker_is_not_tried_for_ever(world: World) -> None:
    who, worker = world.person("inspector"), world.person("worker")
    number = world.upload(who).json()["id"]
    for _ in range(3):
        assert world.look(who, number)["runs"][0]["state"] == "waiting"
        job = world.take(worker)
        world.later(job)
    assert world.look(who, number)["runs"][0]["state"] == "failed"  # also if nobody asks for a job again
    assert world.take(worker) is None
    run = world.look(who, number)["runs"][0]
    assert (run["state"], run["last_error"]) == ("failed", "The worker stopped 3 times without an answer.")


def test_a_fault_is_tried_again_only_if_that_can_help(world: World) -> None:
    who, worker = world.person("inspector"), world.person("worker")
    number = world.upload(who).json()["id"]

    def fail(again: bool) -> Any:
        job = world.take(worker)
        body = {"fence": job["fence"], "error": "<b>broken</b>", "again": again}
        return world.http.post(f"/api/jobs/{job['run']}/failure", json=body, headers=worker).json()["state"]

    assert fail(again=True) == "waiting"
    assert fail(again=False) == "failed"
    page = world.http.get(f"/inspections/{number}", headers=who).text
    assert "Failed" in page
    assert "&lt;b&gt;broken" in page
    assert "<b>broken" not in page


def test_a_wrong_result_is_refused_as_a_whole(world: World) -> None:
    who, worker = world.person("inspector"), world.person("worker")
    number = world.upload(who, png(100, 80, 3)).json()["id"]
    job = world.take(worker)
    outside = PERSON | {"box": {"x1": 10, "y1": 0, "x2": 400, "y2": 80}}
    for bad in (outside, HAT | {"score": 0.01}, HAT | {"kind": "cap"}, HAT | {"score": 2}):
        assert world.result(worker, job, PERSON, bad).status_code == 422
    run = world.look(who, number)["runs"][0]
    assert (run["state"], run["boxes"], run["workers"]) == ("taken", None, [])


# ---------------------------------------------------------------- the rule of the day
def test_the_policy_of_the_day_decides_and_doing_it_twice_adds_nothing(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(policy, "decide", rule_for_tests)
    add_policy(world, "1", "2026-01-01 00:00+05:30", "2026-12-01 00:00+05:30")
    add_policy(world, "2", "2026-12-01 00:00+05:30", None)
    who, manager, worker = (world.person(r) for r in ("inspector", "manager", "worker"))
    for moment, version in (
        ("2026-01-01T00:00:00+05:30", "1"),
        ("2026-11-30T23:59:59+05:30", "1"),
        ("2026-12-01T00:00:00+05:30", "2"),
    ):
        number = world.upload(who, captured_at=moment).json()["id"]
        job = world.take(worker)
        world.result(worker, job, PERSON, HAT)
        before = world.look(who, number)
        assert before["policy"]["version"] == version
        assert before["runs"][0]["workers"][0]["result"] == "check"
        assert world.http.post(f"/api/runs/{job['run']}/decide", headers=manager).json() == {"workers": 1}
        assert world.look(who, number) == before
        with world.owner.begin() as c:
            count = "select count(*) from decision d join evidence e on e.id = d.evidence_id where e.run_id = :r"
            assert c.execute(text(count), {"r": job["run"]}).scalar_one() == 1
    early = world.upload(who, captured_at="2025-12-31T23:59:59+05:30").json()["id"]
    assert world.look(who, early)["policy"] is None


def test_a_rule_of_the_site_wins(world: World) -> None:
    add_policy(world, "all", "2026-01-01Z", None)
    add_policy(world, "own", "2026-12-01Z", None, site=True)
    who = world.person("inspector")
    versions = [
        world.look(who, world.upload(who, captured_at=day).json()["id"])["policy"]["version"]
        for day in ("2026-11-30T12:00:00Z", "2026-12-02T12:00:00Z")
    ]
    assert versions == ["all", "own"]


def test_a_changed_rule_code_keeps_the_old_decision_until_it_is_applied_again(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(policy, "decide", rule_for_tests)
    monkeypatch.setattr(policy, "CODE_VERSION", "first")
    add_policy(world, "1", "2026-01-01Z", None)
    who, manager, worker = (world.person(r) for r in ("inspector", "manager", "worker"))
    number = world.upload(who).json()["id"]
    job = world.take(worker)
    world.result(worker, job, PERSON)

    def shown() -> tuple[str, str]:
        seen = world.look(who, number)["runs"][0]["workers"][0]
        return seen["result"], seen["code_version"]

    assert shown() == ("check", "first")
    monkeypatch.setattr(policy, "CODE_VERSION", "second")
    monkeypatch.setattr(
        policy, "decide", lambda evidence, rule: Decision(result=Result.VIOLATION, reasons=("<b>no hat",))
    )
    assert shown() == ("check", "first")
    form = {"inspection": number}
    assert world.http.post(f"/runs/{job['run']}/decide", data=form, headers=who).status_code == 403
    page = world.http.post(f"/runs/{job['run']}/decide", data=form, headers=manager)
    assert page.status_code == 200
    assert "Violation" in page.text
    assert "&lt;b&gt;no hat" in page.text
    assert shown() == ("violation", "second")
    assert "Apply the rule" in page.text
    assert "Apply the rule" not in world.http.get(f"/inspections/{number}", headers=who).text


def broken(evidence: Evidence, rule: PolicyRule) -> Decision:
    raise ZeroDivisionError


def not_written(evidence: Evidence, rule: PolicyRule) -> Decision:
    raise NotImplementedError


@pytest.mark.parametrize("fault", [broken, not_written])
def test_a_fault_in_the_rule_does_not_cost_the_result(
    world: World, monkeypatch: pytest.MonkeyPatch, fault: Callable[..., Decision]
) -> None:
    monkeypatch.setattr(policy, "decide", fault)
    add_policy(world, "1", "2026-01-01Z", None)
    who, worker = world.person("inspector"), world.person("worker")
    number = world.upload(who).json()["id"]
    assert world.result(worker, world.take(worker), PERSON).json() == {"state": "saved"}
    run = world.look(who, number)["runs"][0]
    assert (run["state"], len(run["workers"]), run["workers"][0]["result"]) == ("done", 1, None)


# ---------------------------------------------------------------- pages
def test_the_pages_in_a_browser(world: World) -> None:
    email, own = world.person("inspector")["x-email"], {"Origin": "http://site.test"}
    http = world.http
    assert http.get("/inspections", follow_redirects=False).headers["location"] == "/login"
    assert "wrong" in http.post("/login", data={"email": email, "password": "no"}).text
    entered = http.post("/login", data={"email": email, "password": PASSWORD}, follow_redirects=False)
    cookie = entered.headers["set-cookie"].lower()
    assert "httponly" in cookie
    assert "samesite=strict" in cookie
    page = http.get("/inspections")
    assert "&lt;i&gt;Test" in page.text  # the name of the member is text, not code
    assert "script" not in page.headers["content-security-policy"]
    key = re.search(r'name="key" value="([^"]+)"', page.text)
    assert key
    form = {"site": str(world.place.site), "captured": "2026-12-30T09:00", "key": key[1], "model": ["own-cnn-v2"]}
    files = {"photo": ("a.png", png(shade=5))}
    assert http.post("/inspections", data=form, files=files).status_code == 403  # no Origin
    assert http.post("/inspections", data=form, files=files, headers={"Origin": "http://evil.test"}).status_code == 403
    sent = http.post("/inspections", data=form, files=files, headers=own)
    assert sent.status_code == 200
    assert "Waiting for a worker" in sent.text
    assert SHA["own-cnn-v2"] in sent.text
    assert "refresh" in sent.text
    world.result(worker := world.person("worker"), world.take(worker), PERSON, HAT)
    done = http.get(str(sent.url)).text
    assert "1.2 seconds" in done
    assert "Not seen" in done
    assert "can't judge" in done
    assert "No decision yet" in done
    assert 'http-equiv="refresh"' not in done
    refused = http.post("/inspections", data=form | {"key": "new"}, files={"photo": ("a.png", b"no")}, headers=own)
    assert (refused.status_code, "Only JPEG and PNG" in refused.text) == (422, True)
    http.post("/logout", headers=own)
    assert http.get("/inspections", follow_redirects=False).status_code == 303


def test_no_person_found_is_never_shown_as_fine(world: World) -> None:
    who, worker = world.person("inspector"), world.person("worker")
    number = world.upload(who).json()["id"]
    world.result(worker, world.take(worker))
    page = world.http.get(f"/inspections/{number}", headers=who).text
    assert "Please check the photo" in page
    assert f"/inspections/{number}/photo" in page


def test_the_clock_of_the_form_is_the_clock_of_the_site(world: World, owner: Engine) -> None:
    with owner.begin() as c:
        c.execute(text("update site set timezone = 'Asia/Kolkata' where id = :s"), {"s": world.place.site})
    who = world.person("inspector")
    form = {"site": str(world.place.site), "captured": "2026-12-01T00:00", "key": "k", "model": ["own-cnn-v2"]}
    page = world.http.post("/inspections", data=form, files={"photo": ("a.png", png())}, headers=who)
    number = str(page.url).rsplit("/", 1)[-1]
    assert world.look(who, number)["captured_at"].startswith("2026-11-30T18:30:00")
    assert "01 Dec 2026, 00:00" in page.text
