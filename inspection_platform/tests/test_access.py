"""Somebody of another site or another company tries every address with real numbers.

Each address is first used by the person it is made for. Without that, a wrong address would look like a safe one.
"""

import json
from dataclasses import dataclass
from typing import Any

import pytest

from assure.api.app import app
from tests.conftest import Place
from tests.samples import png
from tests.test_inspections import World, every_route, running, world
from tests.test_replay import ONLY_A_HAT, replay
from tests.test_reviews import answer, person, send
from tests.test_trace import reviewed

__all__ = ["running", "world"]  # fixtures
OPEN = {"/health", "/version", "/", "/login", "/logout", "/api/login"}
OPEN |= {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}  # they show the shapes, no data
NOTHING = {403, 404}
COUNT = {
    "steps": [{"do": "decisions", "model": "photo-pair", "result": "violation"}, {"do": "clause", "words": "vest"}]
}
FORM = {"captured_at": "2026-12-30T09:00:00+05:30", "key": "a", "model": "own-cnn-v2"}


@dataclass
class Door:
    role: str
    path: str
    more: dict[str, Any]  # what the request carries
    good: int = 200
    empty: bool = False  # a list without own rows, instead of a refusal


def doors(world: World) -> tuple[dict[tuple[str, str], Door], set[str]]:
    """({(method, address): how it is used rightly}, all numbers that nobody else may see)"""
    number = reviewed(world)
    boss = world.person("manager")
    case = replay(world, boss).json()["same"]["ok"]["cases"][0]
    run, box = case["run"], case["box"]
    said = world.http.get(f"/api/inspections/{number}/reviews", headers=boss).json()[0]
    site, late = str(world.place.site), answer(person())
    waiting = [world.upload(world.person("inspector")).json()["id"] for _ in range(2)]
    helper = world.person("worker")
    job = world.take(helper)
    held = {"fence": job["fence"]}
    result = held | {"milliseconds": 1, "device": "x", "found": []}
    photo = {"photo": ("p.png", png(shade=9))}
    world.http.app.state.planner = lambda question, menu: json.dumps(COUNT)  # type: ignore[attr-defined]
    get: dict[str, Any] = {}
    found = {
        ("GET", "/api/me"): Door("inspector", "/api/me", get, empty=True),
        ("GET", "/api/sites"): Door("inspector", "/api/sites", get, empty=True),
        ("GET", "/api/inspections"): Door("inspector", "/api/inspections", get, empty=True),
        ("GET", "/api/summary"): Door("manager", "/api/summary?model=photo-pair", get, empty=True),
        ("GET", "/api/second-check"): Door("manager", "/api/second-check", get, empty=True),
        ("POST", "/api/replay"): Door("manager", "/api/replay", {"json": ONLY_A_HAT}, empty=True),
        ("POST", "/api/replay/grid"): Door("manager", "/api/replay/grid", {"json": ONLY_A_HAT}, empty=True),
        ("POST", "/api/plan"): Door("manager", "/api/plan", {"json": COUNT}, empty=True),
        ("POST", "/api/ask"): Door("manager", "/api/ask", {"json": {"question": "How many violations?"}}, empty=True),
        ("GET", "/inspections"): Door("inspector", "/inspections", get, empty=True),
        ("GET", "/api/inspections/{number}"): Door("inspector", f"/api/inspections/{number}", get),
        ("GET", "/api/inspections/{number}/reviews"): Door("inspector", f"/api/inspections/{number}/reviews", get),
        ("GET", "/api/inspections/{number}/against-person"): Door(
            "inspector", f"/api/inspections/{number}/against-person?run={run}", get
        ),
        ("GET", "/api/inspections/{number}/compare"): Door(
            "inspector", f"/api/inspections/{number}/compare?left={run}&right={run}", get
        ),
        ("GET", "/api/runs/{run}/worker"): Door("inspector", f"/api/runs/{run}/worker?box={box}", get),
        ("GET", "/api/runs/{run}/receipt"): Door("inspector", f"/api/runs/{run}/receipt", get),
        ("GET", "/inspections/{number}"): Door("inspector", f"/inspections/{number}", get),
        ("GET", "/inspections/{number}/photo"): Door("inspector", f"/inspections/{number}/photo", get),
        ("POST", "/api/runs/{run}/decide"): Door("manager", f"/api/runs/{run}/decide", get),
        ("POST", "/runs/{run}/decide"): Door("manager", f"/runs/{run}/decide", {"data": {"inspection": number}}, 303),
        ("POST", "/api/inspections"): Door(
            "inspector", "/api/inspections", {"data": FORM | {"site": site}, "files": photo}, 201
        ),
        ("POST", "/inspections"): Door(
            "inspector",
            "/inspections",
            {"data": {"site": site, "captured": "2026-12-30T09:00", "key": "b", "model": "own-cnn-v2"}, "files": photo},
            303,
        ),
        ("POST", "/api/inspections/{number}/reviews"): Door(
            "reviewer", f"/api/inspections/{number}/reviews", {"json": late}, 201
        ),
        # last, and in this order: they use up the jobs
        ("GET", "/api/jobs/{run}/photo"): Door("held", f"/api/jobs/{job['run']}/photo?fence={job['fence']}", get),
        ("POST", "/api/jobs/{run}/result"): Door("held", f"/api/jobs/{job['run']}/result", {"json": result}),
        ("POST", "/api/jobs/{run}/failure"): Door(
            "held", f"/api/jobs/{job['run']}/failure", {"json": held | {"error": "x", "again": False}}, 409
        ),
        ("POST", "/api/jobs/take"): Door(
            "worker", "/api/jobs/take", {"json": {"detectors": [job["detector"]]}}, empty=True
        ),
    }
    world.held = helper  # type: ignore[attr-defined]
    return found, {number, run, box, said["id"], site, job["run"], *waiting}


def knock(world: World, door: Door, method: str, who: dict[str, str]) -> Any:
    return world.http.request(method, door.path, headers=who, follow_redirects=False, **door.more)


def test_every_address_is_closed_for_others(world: World, sister: Place, stranger: Place) -> None:
    known, secrets = doors(world)
    assert set(known) == {(m, p) for m, p in every_route(app.routes) if p not in OPEN}, (
        "a new address needs a line above"
    )
    others = {
        role: [world.person(role, sister), world.person(role, stranger), world.person(role, sites=0)]
        for role in ("inspector", "reviewer", "manager", "worker")
    }
    for (method, address), door in known.items():
        role = "worker" if door.role == "held" else door.role
        for outsider in others[role]:  # first the outsiders, so that they also find what the rightful one uses up later
            said = knock(world, door, method, outsider)
            assert said.status_code == (door.good if door.empty else said.status_code), f"{method} {address}"
            assert door.empty or said.status_code in NOTHING, f"{method} {address}: {said.status_code}"
            assert not [s for s in secrets if s in said.text and s not in door.path], f"{method} {address}"
        rightful = world.held if door.role == "held" else world.person(door.role)  # type: ignore[attr-defined]
        said = knock(world, door, method, rightful)
        assert said.status_code == door.good, f"{method} {address}: {said.status_code} {said.text[:200]}"


def test_an_outsider_changed_nothing(world: World, stranger: Place) -> None:
    known, _ = doors(world)
    boss, tables = world.person("manager"), ("review", "decision", "observation", "inspection")

    def size() -> dict[str, int]:
        with world.owner.begin() as c:
            return {t: c.exec_driver_sql(f"select count(*) from {t}").scalar_one() for t in tables}

    before, seen = size(), world.http.get("/api/inspections", headers=boss).json()
    for (method, _), door in known.items():
        if method == "POST":
            knock(world, door, method, world.person("worker" if door.role == "held" else door.role, stranger))
    assert size() == before and world.http.get("/api/inspections", headers=boss).json() == seen


@pytest.mark.parametrize("role", ["inspector", "reviewer", "worker"])
def test_the_numbers_of_the_manager_stay_with_the_manager(world: World, role: str) -> None:
    known, _ = doors(world)
    for (method, address), door in known.items():
        if door.role == "manager":
            assert knock(world, door, method, world.person(role)).status_code == 403, address


def test_an_answer_does_not_tell_whether_a_number_exists_elsewhere(world: World, stranger: Place) -> None:
    number, outside = reviewed(world), world.person("reviewer", stranger)
    real = send(world, outside, number, answer(person()))
    made_up = send(world, outside, "00000000-0000-4000-8000-000000000000", answer(person()))
    assert (real.status_code, json.loads(real.text)) == (made_up.status_code, json.loads(made_up.text))
