"""Another rule on the same evidence: every changed worker is named, and no real decision moves."""

from typing import Any

from sqlalchemy import text

from tests.conftest import Place
from tests.test_inspections import HAT, PERSON, World, running, world

__all__ = ["running", "world"]  # fixtures
RULE = '{"requires": [["hard_hat"], ["safety_vest", "hivis_jacket"]]}'
ONLY_A_HAT = {"model": "photo-pair", "rule": {"requires": [["hard_hat"]]}}


def place_of(x: float) -> dict[str, float]:
    return {"x1": x, "y1": 0, "x2": x + 30, "y2": 80}


def company(world: World, photo: bytes | None = None) -> str:
    """One photo with three workers: hat and vest, only a hat, nothing at all. (number of the inspection)"""
    with world.owner.begin() as c:
        c.execute(
            text(
                "insert into policy_version (organisation_id, name, version, rule, valid_from, clause_id, approved_by)"
                " values (:o, 'clothing', '1', cast(:r as jsonb), '2026-01-01', :c, :m)"
            ),
            {"o": world.place.organisation, "r": RULE, "c": world.place.policy_clause, "m": world.place.member},
        )
    number: str = world.upload(world.person("inspector"), photo, model=["photo-pair"]).json()["id"]
    worker = world.person("worker")
    job = world.take(worker, "photo-pair")
    vest = {"kind": "safety_vest", "score": 0.9, "box": {"x1": 3, "y1": 20, "x2": 27, "y2": 50}}
    hats = [HAT | {"score": 0.9, "box": {"x1": x + 10, "y1": 0, "x2": x + 20, "y2": 8}} for x in (0, 35)]
    people = [PERSON | {"box": place_of(x)} for x in (0, 35, 70)]
    assert world.result(worker, job, *people, *hats, vest).status_code == 200
    return number


def replay(world: World, who: dict[str, str], **change: Any) -> Any:
    return world.http.post("/api/replay", json=ONLY_A_HAT | change, headers=who)


def same(said: Any) -> dict[str, int]:
    return {result: found["count"] for result, found in said["same"].items()}


def decisions(world: World) -> list[Any]:
    with world.owner.begin() as c:
        return list(c.execute(text("select * from decision order by id")).all())


def test_the_changed_worker_is_named_and_the_real_decision_stays(world: World) -> None:
    number = company(world)
    before, seen = decisions(world), world.look(world.person("manager"), number)
    said = replay(world, world.person("manager")).json()
    assert said["changed"]["count"] == 1 and same(said) == {"ok": 1, "violation": 1, "check": 0}
    (group,) = said["groups"]
    assert (group["real"], group["trial"], group["count"]) == ("violation", "ok", 1)
    assert group["cases"][0]["inspection"] == number
    assert group["cases"][0]["real_reasons"] == ["safety vest not seen, hivis jacket not seen"]
    assert "missed are missing here as well" in said["limit"]
    assert decisions(world) == before and world.look(world.person("manager"), number) == seen


def test_the_own_rule_as_a_trial_changes_nothing(world: World) -> None:
    company(world)
    turned = {"requires": [["safety_vest", "hivis_jacket"], ["hard_hat"]]}
    said = replay(world, world.person("manager"), rule=turned).json()
    assert said["changed"]["count"] == 0 and said["groups"] == [] and sum(same(said).values()) == 3


def test_a_trial_can_also_be_stricter(world: World) -> None:
    company(world)
    strict = {"requires": [["hard_hat"], ["safety_vest"], ["hivis_jacket"]]}
    (group,) = replay(world, world.person("manager"), rule=strict).json()["groups"]
    assert (group["real"], group["trial"], group["count"]) == ("ok", "violation", 1)


def test_a_model_that_cannot_judge_jackets_gives_a_group_of_its_own(world: World) -> None:
    company(world)
    world.upload(world.person("inspector"))
    worker = world.person("worker")
    assert world.result(worker, world.take(worker), PERSON, HAT).status_code == 200
    (group,) = replay(world, world.person("manager"), model="own-cnn-v2").json()["groups"]
    assert (group["real"], group["trial"]) == ("check", "ok")


def test_a_photo_without_anybody_is_listed_and_not_passed_over(world: World) -> None:
    company(world)
    empty = world.upload(world.person("inspector"), model=["photo-pair"]).json()["id"]
    worker = world.person("worker")
    assert world.result(worker, world.take(worker, "photo-pair")).status_code == 200
    said = replay(world, world.person("manager")).json()
    assert (said["photos"], said["photos_without_any_worker_found"]) == (2, [empty])


def test_a_decision_from_older_code_is_pointed_out(world: World) -> None:
    company(world)
    with world.owner.begin() as c:
        c.execute(
            text(
                "insert into decision (organisation_id, site_id, evidence_id, policy_version_id, purpose, code_version,"
                " result, reasons, decided_at) select organisation_id, site_id, evidence_id, policy_version_id, purpose,"
                " 'other', 'check', '{}', now() + interval '1 second' from decision"
                " where result = 'ok' and organisation_id = :o"
            ),
            {"o": world.place.organisation},
        )
    assert len(replay(world, world.person("manager")).json()["saved_decision_is_outdated"]) == 1


def test_only_the_manager_of_this_company_may_try_a_rule(world: World, stranger: Place) -> None:
    company(world)
    for role in ("inspector", "reviewer", "worker"):
        assert replay(world, world.person(role)).status_code == 403
    assert sum(same(replay(world, world.person("manager", stranger)).json()).values()) == 0
    wrongs: tuple[dict[str, Any], ...] = (
        {"model": "other"},
        {"rule": {"requires": []}},
        {"rule": {"requires": [["person"]]}},
    )
    for wrong in wrongs:
        assert replay(world, world.person("manager"), **wrong).status_code == 422
