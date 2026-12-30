"""Every number opens exactly the workers it counts, and each of them shows the same outcome again."""

from collections.abc import Iterator
from typing import Any
from uuid import uuid4

from tests.test_inspections import HAT, PERSON, World, running, world
from tests.test_replay import ONLY_A_HAT, company, replay
from tests.test_reviews import answer, person, send

__all__ = ["running", "world"]  # fixtures
OUTCOME = {
    "caught": {"violation"},
    "false_alarm": {"violation"},
    "sent_to_a_person": {"check"},
    "called_ok": {"ok"},
    "right": {"ok"},
    "worker_not_found": {"not_found"},
    "unclear_link": {"unclear_link"},
    "not_claimed": {"not_claimed"},
    "boxes_without_a_clear_worker": {"unclear_link", "not_claimed"},
    "only_the_model_shows_somebody": {"violation", "check", "ok"},
}


def numbers(found: Any, name: str = "") -> Iterator[tuple[str, dict[str, Any]]]:
    """Every number at any depth. A bare count somewhere would not be found here, so it is looked for as well."""
    if isinstance(found, dict):
        if "cases" in found or "count" in found:
            yield name, found
        else:
            for key, value in found.items():
                yield from numbers(value, key)
    elif isinstance(found, list):
        for value in found:
            yield from numbers(value, name)


def reviewed(world: World) -> str:
    """Three workers with boxes at x = 0, 35, 70 of 100, and a person who also saw a fourth one below."""
    number = company(world)
    fine = {"hard_hat": "worn", "safety_vest": "worn"}
    taps = (person(0.15, 0.4, **fine), person(0.5, 0.4, **fine), person(0.5, 0.99, hard_hat="not_worn"))
    assert send(world, world.person("reviewer"), number, answer(*taps)).status_code == 201
    return number


def open_case(world: World, who: dict[str, str], case: dict[str, Any], **change: Any) -> Any:
    wanted = {k: case.get(k) for k in ("box", "review", "tap") if case.get(k)} | change
    return world.http.get(f"/api/runs/{case['run']}/worker", params=wanted, headers=who)


def test_every_number_of_the_summary_opens_what_it_counts(world: World) -> None:
    reviewed(world)
    boss = world.person("manager")
    said = world.http.get("/api/summary?model=photo-pair", headers=boss).json()
    found = list(numbers(said["numbers"]))
    assert len(found) == 18 and sum(n["count"] for _, n in found) >= 6
    for name, n in found:
        assert n["count"] == len(n["cases"]) == len({str(case) for case in n["cases"]}), name
        for case in n["cases"]:
            opened = open_case(world, boss, case)
            assert opened.status_code == 200, (name, case)
            assert opened.json()["about"]["inspection"] == case["inspection"]
            if name in OUTCOME:
                assert opened.json()["person_said"]["outcome"] in OUTCOME[name], name
    bad = said["numbers"]["violations"]
    assert bad["workers"]["count"] == bad["worker_not_found"]["count"] == 1
    assert said["numbers"]["fine"]["false_alarm"]["count"] == 1


def test_every_number_of_a_replay_opens_what_it_counts(world: World) -> None:
    company(world)
    boss = world.person("manager")
    said = replay(world, boss).json()
    for name, n in numbers({k: said[k] for k in ("changed", "groups", "same")}):
        assert n["count"] == len(n["cases"]), name
        for case in n["cases"]:
            assert open_case(world, boss, case).json()["model_saw"]["person"]["id"] == case["box"]
    changed = open_case(world, boss, said["groups"][0]["cases"][0]).json()
    assert changed["model_saw"]["real_decision"]["result"] == said["groups"][0]["real"]


def test_the_four_answers_use_the_same_workers(world: World) -> None:
    company(world)
    said = world.http.post("/api/replay/grid", json=ONLY_A_HAT, headers=world.person("manager")).json()
    cells = {(x["worker_rules"], x["rule"]): x for x in said["cells"]}
    assert len(cells) == 4 and "did not pass" in said["note"]
    real, trial = cells["today-1", "real"], cells["today-1", "trial"]
    assert [real[r]["count"] for r in ("ok", "violation", "check")] == [1, 2, 0]
    assert [trial[r]["count"] for r in ("ok", "violation", "check")] == [2, 1, 0]
    for cell in cells.values():
        assert all(n["count"] == len(n["cases"]) for _, n in numbers(cell))


def test_a_worker_opens_with_the_rule_its_text_and_the_boxes(world: World) -> None:
    number = company(world)
    boss = world.person("manager")
    case = replay(world, boss).json()["same"]["ok"]["cases"][0]
    said = open_case(world, boss, case).json()
    assert said["rule"]["body"] == "A vest is required." and said["rule"]["section"] == "4.2"
    assert said["about"]["photo"] == world.look(boss, number)["photo"]
    assert said["model_saw"]["items"]["safety_vest"]["box"]["score"] == 0.9
    assert said["model_saw"]["items"]["hivis_jacket"] == {"seen": "not_seen", "box": None}
    assert said["model_saw"]["real_decision"]["result"] == "ok"
    other = open_case(world, boss, case, rules="candidate-1").json()
    assert other["model_saw"]["real_decision"] is None and "decide nothing" in other["model_saw"]["why_no_decision"]


def test_photos_without_a_result_are_named(world: World) -> None:
    company(world)
    waiting = world.upload(world.person("inspector"), model=["photo-pair"]).json()["id"]
    boss = world.person("manager")
    grid = world.http.post("/api/replay/grid", json=ONLY_A_HAT, headers=boss)
    for said in (replay(world, boss), grid, world.http.get("/api/summary?model=photo-pair", headers=boss)):
        assert said.json()["photos_without_a_result"] == [{"inspection": waiting, "state": "waiting"}]


def test_a_case_does_not_open_through_another_photo(world: World) -> None:
    """A reviewer who answered photo A must not open photo B, and boxes, taps and reviews must belong together."""
    first = reviewed(world)
    boss, worker = world.person("manager"), world.person("worker")
    second = world.upload(world.person("inspector"), model=["photo-pair"]).json()["id"]
    job = world.take(worker, "photo-pair")
    assert world.result(worker, job, PERSON, HAT).status_code == 200
    box = replay(world, boss).json()["same"]
    cases = [c for n in box.values() for c in n["cases"]] + replay(world, boss).json()["changed"]["cases"]
    here = next(c for c in cases if c["inspection"] == first)
    there = next(c for c in cases if c["inspection"] == second)

    who = world.person("reviewer")
    assert open_case(world, who, here).status_code == open_case(world, who, there).status_code == 403
    assert send(world, who, first, answer(person())).status_code == 201
    assert (open_case(world, who, here).status_code, open_case(world, who, there).status_code) == (200, 403)

    assert open_case(world, boss, here | {"box": there["box"]}).status_code == 404
    review = world.http.get(f"/api/inspections/{first}/reviews", headers=boss).json()[0]
    assert open_case(world, boss, there | {"review": review["id"]}).status_code == 404
    for wrong in ({"box": str(uuid4())}, {"box": None}, {"box": None, "tap": review["people"][0]["id"]}):
        assert open_case(world, boss, here | wrong).status_code == 404
