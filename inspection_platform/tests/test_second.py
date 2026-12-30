"""Which photos of the small model go to the bigger one, and what a reviewer may not learn from it."""

from typing import Any
from uuid import UUID

import pytest

from assure import second
from assure.contract import Box, Kind, Observation, PolicyRule
from assure.evidence import build
from assure.registry import detectors
from tests.conftest import Place
from tests.test_inspections import HAT, PERSON, World, add_policy, running, world
from tests.test_reviews import answer, person, send

__all__ = ["running", "world"]  # fixtures
EDGE = next(m for m in detectors().values() if m.name == "own-cnn-v2-edge")
RULE = PolicyRule.model_validate({"requires": [["hard_hat"], ["safety_vest", "hivis_jacket"]]})
USUAL, SAMPLED = "ff" * 32, "00" * 32
VEST = HAT | {"kind": "safety_vest", "score": 0.9}


def box(n: int, kind: Kind, score: float, x: float, y: float = 0, w: float = 30, h: float = 80) -> Observation:
    return Observation(id=UUID(int=n), kind=kind, score=score, box=Box(x1=x, y1=y, x2=x + w, y2=y + h))


WORKER = box(1, Kind.PERSON, 0.9, 0)
WITH_HAT = [WORKER, box(2, Kind.HARD_HAT, 0.9, 10, 0, 10, 8)]
SAFE = [*WITH_HAT, box(3, Kind.SAFETY_VEST, 0.9, 3, 20, 24, 30)]


@pytest.mark.parametrize(
    ("found", "photo", "wanted"),
    [
        (SAFE, USUAL, []),
        ([WORKER], USUAL, []),  # no hat is a violation already: somebody is told without a second model
        (SAFE, SAMPLED, ["sample"]),
        ([], USUAL, ["nobody_found"]),
        (WITH_HAT, USUAL, ["a_person_has_to_look"]),  # no vest, and this model cannot judge jackets
        ([*SAFE, box(9, Kind.PERSON, 0.10, 60)], USUAL, ["faint_trace"]),
        ([*SAFE, box(9, Kind.PERSON, 0.0999, 60)], USUAL, []),
        ([*SAFE, box(9, Kind.PERSON, 0.2, 2)], USUAL, []),  # the same worker once more
        ([box(9, Kind.PERSON, 0.2, 60)], SAMPLED, ["nobody_found", "faint_trace", "sample"]),
    ],
)
def test_who_is_sent(found: list[Observation], photo: str, wanted: list[str]) -> None:
    assert second.reasons(found, build(found, EDGE), EDGE, RULE, photo) == wanted


def test_the_sample_is_fixed_and_about_a_tenth() -> None:
    share = sum(second.in_sample(f"{n * 2654435761 % 2**32:08x}") for n in range(10_000)) / 10_000
    assert 0.09 < share < 0.11


@pytest.fixture(autouse=True)
def switched_on(world: World) -> None:
    world.http.app.state.second_check = True  # type: ignore[attr-defined]


def small(world: World, *found: dict[str, Any]) -> tuple[str, dict[str, Any], Any]:
    """(number, job, answer) of a photo that the small model has judged."""
    number = world.upload(world.person("inspector"), model=["own-cnn-v2-edge"]).json()["id"]
    who = world.person("worker")
    job = world.take(who, "own-cnn-v2-edge")
    return number, job, lambda: world.result(who, job, *found)


def test_the_bigger_model_gets_a_job_only_if_needed_and_only_once(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(second, "SAMPLE", 0)
    add_policy(world, "1", "2026-01-01", None)
    boss = world.person("manager")
    number, _, finish = small(world, PERSON, HAT, VEST)
    assert finish().status_code == 200
    seen = world.look(boss, number)
    assert len(seen["runs"]) == 1 and seen["second_check"] == {"by": "photo-pair", "needed": False, "reasons": []}

    number, _, finish = small(world)
    assert finish().json()["state"] == "saved" and finish().json()["state"] == "already saved"
    seen = world.look(boss, number)
    assert [r["detector"] for r in seen["runs"]] == ["own-cnn-v2-edge", "photo-pair"]
    assert seen["second_check"]["reasons"] == ["The model found nobody."]


def test_a_break_before_the_second_step_loses_nothing(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    number, _, finish = small(world)
    with monkeypatch.context() as broken:
        broken.setattr(second, "ask", lambda *_: 1 / 0)
        assert finish().json()["state"] == "saved"
    assert len(world.look(world.person("manager"), number)["runs"]) == 1
    assert finish().json()["state"] == "already saved"  # the worker sends again, because the answer got lost
    assert len(world.look(world.person("manager"), number)["runs"]) == 2


def test_the_report_shows_what_comes_back(world: World, stranger: Place) -> None:
    """The small model finds nobody, the bigger one finds the worker without a vest and with no hat."""
    add_policy(world, "1", "2026-01-01", None)
    number, _, finish = small(world)
    assert finish().status_code == 200
    assert (
        send(world, world.person("reviewer"), number, answer(person(0.15, 0.4, hard_hat="not_worn"))).status_code == 201
    )
    boss, worker = world.person("manager"), world.person("worker")

    def report() -> Any:
        return world.http.get("/api/second-check", headers=boss).json()

    before = report()
    assert before["switched_on"] is True and "did not pass" in before["status"]
    assert before["sent"] == before["without_a_second_result"] == {"count": 1, "cases": [number]}
    assert before["with_second_check"]["numbers"]["violations"]["worker_not_found"]["count"] == 1
    assert world.result(worker, world.take(worker, "photo-pair"), PERSON | {"score": 0.9}).status_code == 200
    after = report()
    assert after["without_a_second_result"]["count"] == 0
    assert after["site_alone"]["numbers"]["violations"]["worker_not_found"]["count"] == 1
    assert after["with_second_check"]["numbers"]["violations"]["caught"]["count"] == 1
    assert world.http.get("/api/second-check", headers=world.person("manager", stranger)).json()["photos"] == 0


def test_a_reviewer_does_not_learn_that_the_first_model_hesitated(world: World) -> None:
    number, _, finish = small(world)
    assert finish().status_code == 200
    who = world.person("reviewer")
    line = next(i for i in world.http.get("/api/inspections", headers=who).json() if i["id"] == number)
    text = world.http.get(f"/inspections/{number}", headers=who).text + str(world.look(who, number)) + str(line)
    assert "photo-pair" not in text and "nobody" not in text and line["states"] is None
    assert send(world, who, number, answer(person())).status_code == 201
    assert len(world.look(who, number)["runs"]) == 2


def test_switched_off_nothing_is_asked_for(world: World) -> None:
    """This is how it is delivered: the rule did not pass its own test."""
    world.http.app.state.second_check = False  # type: ignore[attr-defined]
    number, _, finish = small(world)
    assert finish().json()["state"] == "saved" and finish().json()["state"] == "already saved"
    seen = world.look(world.person("manager"), number)
    assert len(seen["runs"]) == 1 and seen["second_check"] is None
