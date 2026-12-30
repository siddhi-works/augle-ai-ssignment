"""A person answers before seeing the model, corrections keep the first answer, and numbers need an answer."""

import json
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import text

from assure import evidence
from tests.test_inspections import HAT, PERSON, World, add_policy, running, world

__all__ = ["running", "world"]  # fixtures
SECRET_WORDS = ("0.9", "worn", "Violation", "Raw boxes", "numbered workers", "found no person", "<rect")
VEST_OFF = {"hard_hat": "worn", "safety_vest": "not_worn", "hivis_jacket": "not_worn"}


def person(x: float = 0.25, y: float = 0.4, **change: Any) -> dict[str, Any]:
    return {"id": str(uuid4()), "x": x, "y": y} | VEST_OFF | change


def answer(*people: dict[str, Any], base: int = 0, complete: bool = True, reason: str | None = None) -> dict[str, Any]:
    return {"base": base, "complete": complete, "reason": reason, "people": people}


def checked_photo(world: World, *found: Any) -> tuple[str, str]:
    """(inspection, run) with a finished run of the own model."""
    add_policy(world, uuid4().hex, "2026-01-01", None)
    number = world.upload(world.person("inspector")).json()["id"]
    worker = world.person("worker")
    job = world.take(worker)
    assert world.result(worker, job, *(found or (PERSON, HAT))).status_code == 200
    return number, job["run"]


def send(world: World, who: dict[str, str], number: str, body: dict[str, Any]) -> Any:
    return world.http.post(f"/api/inspections/{number}/reviews", json=body, headers=who)


def test_a_reviewer_sees_no_result_before_the_own_answer(world: World) -> None:
    number, run = checked_photo(world)
    first, second = world.person("reviewer"), world.person("reviewer")
    closed = [
        f"/api/inspections/{number}/reviews",
        f"/api/inspections/{number}/against-person?run={run}",
        f"/api/inspections/{number}/compare?left={run}&right={run}",
    ]
    assert send(world, first, number, answer(person())).status_code == 201

    # the second reviewer sees neither the model nor the first reviewer, in no form
    seen = world.look(second, number)
    assert seen["hidden"] and seen["runs"] == [] and seen["second_check"] is None
    (line,) = [i for i in world.http.get("/api/inspections", headers=second).json() if i["id"] == number]
    assert line["states"] is None
    page = world.http.get(f"/inspections/{number}", headers=second)
    assert page.status_code == 200 and "after you have saved your own answer" in page.text
    for word in SECRET_WORDS:
        assert word not in json.dumps(seen["runs"]) and word not in page.text, word
    assert {world.http.get(path, headers=second).status_code for path in closed} == {403}

    assert send(world, second, number, answer(person())).status_code == 201
    assert not world.look(second, number)["hidden"] and world.look(second, number)["runs"][0]["workers"]
    assert {world.http.get(path, headers=second).status_code for path in closed} == {200}


def test_an_answer_for_one_photo_opens_no_other_photo(world: World) -> None:
    number, _ = checked_photo(world)
    other = world.upload(world.person("inspector")).json()["id"]
    who = world.person("reviewer")
    send(world, who, number, answer(person()))
    assert not world.look(who, number)["hidden"] and world.look(who, other)["hidden"]


def test_only_reviewers_answer_and_only_for_their_own_site(world: World, sister: Any, stranger: Any) -> None:
    number, run = checked_photo(world)
    for role in ("inspector", "manager", "worker"):
        assert send(world, world.person(role), number, answer(person())).status_code == 403
    for place in (sister, stranger):
        outside = world.person("reviewer", place)
        assert send(world, outside, number, answer(person())).status_code == 404
        path = f"/api/inspections/{number}/against-person?run={run}"
        assert world.http.get(path, headers=outside).status_code == 404


def test_a_correction_keeps_the_first_answer(world: World) -> None:
    number, run = checked_photo(world)
    who, tapped = world.person("reviewer"), person()
    assert send(world, who, number, answer(tapped)).json() == {"revision": 1}
    more = answer(tapped | {"safety_vest": "worn"}, person(x=0.9), base=1, reason="I missed one worker")
    assert send(world, who, number, more).json() == {"revision": 2}
    first, second = world.http.get(f"/api/inspections/{number}/reviews", headers=who).json()
    assert (first["blind"], second["blind"]) == (True, False)
    assert [p["safety_vest"] for p in first["people"]] == ["not_worn"] and len(second["people"]) == 2

    def missed(corrected: bool) -> int:
        path = f"/api/inspections/{number}/against-person?run={run}&corrected={corrected}"
        return len(world.http.get(path, headers=who).json()["workers"])

    assert (missed(False), missed(True)) == (1, 2)


def test_sent_twice_is_one_answer_and_an_old_page_cannot_overwrite(world: World) -> None:
    number, _ = checked_photo(world)
    who, body = world.person("reviewer"), answer(person(x=0.1 + 0.2), person())
    assert [send(world, who, number, body).status_code for _ in range(2)] == [201, 200]
    assert send(world, who, number, answer(person())).status_code == 409
    assert send(world, who, number, answer(person(), base=5, reason="?")).status_code == 409
    with world.owner.begin() as c:
        assert c.execute(text("select count(*) from review where inspection_id = :i"), {"i": number}).scalar() == 1


@pytest.mark.parametrize(
    "change",
    [
        {"base": 1},  # a correction without a reason
        {"reason": "why?"},  # a first answer with one
        {"blind": True},  # the server decides that
        {"people": [person() | {"hard_hat": "not_seen"}]},  # a word that only a model may use
        {"people": [person(x=1.2)]},
        {"people": [person() | {"id": "00000000-0000-0000-0000-000000000001"}] * 2},
    ],
)
def test_answers_that_make_no_sense_are_refused(world: World, change: dict[str, Any]) -> None:
    number, _ = checked_photo(world)
    assert send(world, world.person("reviewer"), number, answer(person()) | change).status_code == 422


def test_without_an_answer_there_are_no_numbers_and_never_zeros(world: World) -> None:
    number, run = checked_photo(world)
    boss = world.person("manager")
    for path in (f"/api/inspections/{number}/against-person?run={run}", "/api/summary?model=own-cnn-v2"):
        said = world.http.get(path, headers=boss).json()
        assert said["numbers"] is None and "Nobody has checked" in said["why_no_numbers"]
        assert said["photos_without_an_answer"] == [number]
    send(world, world.person("reviewer"), number, answer())  # looked at the whole photo: nobody is there
    said = world.http.get("/api/summary?model=own-cnn-v2", headers=boss).json()
    assert said["numbers"]["violations"]["workers"]["count"] == 0
    assert said["numbers"]["only_the_model_shows_somebody"]["count"] == 1


def test_a_missed_worker_is_counted_and_named(world: World) -> None:
    number, run = checked_photo(world)
    here, away = person(hard_hat="not_worn"), person(x=0.95, hard_hat="not_worn")
    send(world, world.person("reviewer"), number, answer(here, away))
    said = world.http.get(f"/api/inspections/{number}/against-person?run={run}", headers=world.person("manager")).json()
    bad = said["numbers"]["violations"]
    assert (bad["workers"]["count"], bad["called_ok"]["count"], bad["worker_not_found"]["count"]) == (2, 1, 1)
    (case,) = bad["worker_not_found"]["cases"]
    assert (case["inspection"], case["run"], case["tap"], case["box"]) == (number, run, away["id"], None)


def test_the_summary_is_for_managers_and_ends_at_the_company(world: World, stranger: Any) -> None:
    number, _ = checked_photo(world)
    path = "/api/summary?model=own-cnn-v2"
    for role in ("inspector", "reviewer", "worker"):
        assert world.http.get(path, headers=world.person(role)).status_code == 403
    outside = world.http.get(path, headers=world.person("manager", stranger))
    assert outside.status_code == 200 and number not in outside.text
    assert world.http.get("/api/summary?model=other", headers=world.person("manager")).status_code == 422


def test_two_versions_of_the_worker_rules_use_the_same_boxes(world: World) -> None:
    number, run = checked_photo(world)
    path = f"/api/inspections/{number}/compare?left={run}&right={run}&right_rules={list(evidence.RULES)[1]}"
    said = world.http.get(path, headers=world.person("manager")).json()
    assert {k: v["count"] for k, v in said["numbers"].items()} == {
        "both_found": 1,
        "only_left": 0,
        "only_right": 0,
        "different_decision": 0,
    }
    assert said["workers"][0]["left"] == said["workers"][0]["right"]
    bad = f"/api/inspections/{number}/compare?left={run}&right={uuid4()}"
    assert world.http.get(bad, headers=world.person("manager")).status_code == 404
