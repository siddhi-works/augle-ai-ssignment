"""The known case has invented workers with known answers, so every number here was worked out by hand first."""

import json
from itertools import count
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from assure import compare, evidence
from assure.compare import Outcome, Side
from assure.contract import Box, CheckedPerson, Evidence, Kind, Observation, PolicyRule, Result, Seen
from assure.registry import detectors

CASE = json.loads((Path(__file__).parents[1] / "fixtures/known_case.json").read_text(encoding="utf-8"))
PAIR = next(m for m in detectors().values() if m.name == "photo-pair")
RULE = PolicyRule.model_validate({"requires": [["hard_hat"], ["safety_vest", "hivis_jacket"]]})
PLACE: dict[str, Any] = {"inspection": 9}
NAMES = {UUID(t["id"]): t["name"] for t in CASE["review"]["taps"]}
TAPS = tuple(
    CheckedPerson.model_validate({k: v for k, v in t.items() if k not in ("name", "why")})
    for t in CASE["review"]["taps"]
)


def side() -> Side:
    found = [Observation.model_validate(o) for o in CASE["observations"]]
    lines = {e.person: e for e in evidence.build(found, PAIR)}
    return Side(tuple(o for o in found if o.id in lines), lines, frozenset(PAIR.judges))


def rows(rule: PolicyRule, taps: tuple[CheckedPerson, ...] = TAPS, complete: bool = True) -> list[compare.Row]:
    return compare.with_person(side(), taps, rule, CASE["width"], CASE["height"], complete=complete)


def by_name(found: list[compare.Row]) -> dict[str, tuple[Outcome, Result | None]]:
    return {NAMES[r.tap]: (r.outcome, r.person_says) for r in found if r.tap}


def test_each_worker_of_the_known_case_gets_the_right_line() -> None:
    assert by_name(rows(RULE)) == {
        "complete": (Outcome.OK, Result.OK),
        "jacket": (Outcome.OK, Result.OK),
        "carried hat": (Outcome.VIOLATION, Result.VIOLATION),
        "bare": (Outcome.VIOLATION, Result.VIOLATION),
        "front": (Outcome.UNCLEAR_LINK, Result.OK),
        "behind": (Outcome.UNCLEAR_LINK, Result.VIOLATION),
        "missed": (Outcome.NOT_FOUND, Result.VIOLATION),
        "far": (Outcome.CHECK, Result.CHECK),  # too small for the model as well
    }


def test_the_numbers_add_up_and_name_their_cases() -> None:
    found = compare.count((PLACE, r) for r in rows(RULE))
    bad, fine = found["violations"], found["fine"]
    assert bad["workers"]["count"] == 4 == sum(bad[k]["count"] for k in compare.VIOLATIONS)
    assert fine["workers"]["count"] == 3 == sum(fine[k]["count"] for k in compare.FINE)
    assert found["person_cannot_tell"]["count"] == 1
    assert bad["worker_not_found"]["cases"] == [PLACE | {"tap": TAPS[6].id, "box": None}]
    assert found["only_the_model_shows_somebody"]["count"] == 1
    assert bad["workers"]["count"] + fine["workers"]["count"] + 1 == len(TAPS)


def test_an_incomplete_check_keeps_the_missed_worker_but_claims_no_extra_one() -> None:
    found = compare.count((PLACE, r) for r in rows(RULE, complete=False))
    assert found["violations"]["worker_not_found"]["count"] == 1
    assert found["violations"]["not_claimed"]["count"] == 0
    assert found["only_the_model_shows_somebody"]["count"] == 0


def test_an_empty_photo_is_a_real_answer() -> None:
    found = rows(RULE, taps=())
    assert found and {r.person_says for r in found} == {None}
    assert compare.count((PLACE, r) for r in found)["violations"]["workers"]["count"] == 0


NUMBERS = count(1)  # growing, so the order of the results is known


def worker(x: float, **seen: Any) -> tuple[Observation, Evidence]:
    number = UUID(int=next(NUMBERS))
    box = Box(x1=x, y1=0, x2=x + 100, y2=200)
    states = {"hard_hat": Seen.WORN, "safety_vest": Seen.WORN, "hivis_jacket": Seen.NOT_SEEN} | seen
    return Observation(id=number, kind=Kind.PERSON, score=0.9, box=box), Evidence(person=number, **states)


def side_of(*workers: tuple[Observation, Evidence], judges: tuple[Kind, ...] = compare.ITEMS) -> Side:
    return Side(tuple(o for o, _ in workers), {e.person: e for _, e in workers}, frozenset(judges))


def test_a_violation_found_for_another_reason_is_marked() -> None:
    seen = side_of(worker(0, safety_vest=Seen.NOT_SEEN))
    tap = CheckedPerson(
        id=uuid4(), x=0.05, y=0.1, hard_hat=Seen.NOT_WORN, safety_vest=Seen.WORN, hivis_jacket=Seen.NOT_WORN
    )
    found = compare.with_person(seen, [tap], RULE, 1000, 1000, complete=True)
    assert (found[0].outcome, found[0].same_reason) == (Outcome.VIOLATION, False)
    assert compare.count([(PLACE, found[0])])["violations"]["caught_for_another_reason"]["count"] == 1


def test_two_models_show_whom_only_one_found_and_what_cannot_be_compared() -> None:
    blind = Seen.UNSUPPORTED
    left = side_of(
        worker(0, hivis_jacket=blind),
        worker(300, safety_vest=Seen.NOT_SEEN, hivis_jacket=blind),
        judges=compare.ITEMS[:2],
    )
    right = side_of(
        worker(10), worker(310, safety_vest=Seen.NOT_SEEN, hivis_jacket=Seen.WORN), worker(700, hard_hat=Seen.NOT_SEEN)
    )
    first, second, third = compare.two_sides(left, right, RULE)
    assert first.differs == second.differs == () and first.not_comparable == ("hivis_jacket",)
    assert (second.left_says, second.right_says) == (Result.CHECK, Result.OK)
    assert (third.left, third.right_says) == (None, Result.VIOLATION)


def test_workers_that_only_touch_are_not_the_same_worker() -> None:
    found = compare.two_sides(side_of(worker(0)), side_of(worker(60)), RULE)
    assert len(found) == 2


@pytest.mark.parametrize("empty", ["left", "right", "both"])
def test_a_side_without_workers(empty: str) -> None:
    left = side_of(*([] if empty != "right" else [worker(0)]))
    right = side_of(*([] if empty != "left" else [worker(0)]))
    assert len(compare.two_sides(left, right, RULE)) == (0 if empty == "both" else 1)


def test_one_run_under_two_worker_rules_is_joined_by_the_box() -> None:
    a, b = worker(0), worker(1)  # nearly the same place, still two workers
    changed = (a[0], a[1].model_copy(update={"hard_hat": Seen.UNCLEAR}))
    found = {p.left: p for p in compare.two_sides(side_of(a, b), side_of(changed, b), RULE)}
    assert {p.left == p.right for p in found.values()} == {True}
    assert found[a[0].id].differs == ("hard_hat",) and found[b[0].id].differs == ()
