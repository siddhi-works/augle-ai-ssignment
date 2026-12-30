"""Tapped people and the boxes of a run: checked against answers worked out by hand and against trying every pairing."""

import json
import random
from itertools import permutations
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest

from assure.contract import Box, Kind, Observation, Tap
from assure.matching import OUTSIDE, Match, State, distance, match, solve


def person(n: int, *corners: float) -> Observation:
    x1, y1, x2, y2 = corners
    return Observation(id=UUID(int=n), kind=Kind.PERSON, score=0.9, box=Box(x1=x1, y1=y1, x2=x2, y2=y2))


def tap(n: int, x: float, y: float, *, unsure: bool = False) -> Tap:
    return Tap(id=UUID(int=100 + n), x=x / 1000, y=y / 1000, unsure=unsure)


def run(
    taps: list[Tap], people: list[Observation], *, complete: bool = True
) -> dict[tuple[int | None, int | None], State]:
    found = match(taps, people, 1000, 1000, complete=complete)
    return {(m.tap.int - 100 if m.tap else None, m.box.int if m.box else None): m.state for m in found}


def test_the_known_case_gives_the_answers_worked_out_by_hand() -> None:
    case = json.loads(Path("fixtures/known_case.json").read_text())
    people = [Observation.model_validate(o) for o in case["observations"] if o["kind"] == "person"]
    taps = [Tap.model_validate({k: t[k] for k in Tap.model_fields}) for t in case["review"]["taps"]]
    found = match(taps, people, case["width"], case["height"], complete=case["review"]["complete"])
    expected = {(m["tap"], m["box"], m["state"]) for m in case["matches"]}
    assert {(m.tap and str(m.tap), m.box and str(m.box), m.state.value) for m in found} == expected


def test_one_tap_in_two_boxes_is_not_counted_as_clear() -> None:
    assert run([tap(1, 150, 100)], [person(1, 0, 0, 200, 200), person(2, 100, 0, 300, 200)]) == {
        (1, 1): State.AMBIGUOUS,
        (None, 2): State.AMBIGUOUS,
    }


def test_two_taps_in_one_box_leave_one_open() -> None:
    assert run([tap(1, 100, 100), tap(2, 160, 100)], [person(1, 0, 0, 200, 200)]) == {
        (1, 1): State.AMBIGUOUS,
        (2, None): State.AMBIGUOUS,
    }


def test_as_many_pairs_as_possible_come_before_the_smallest_distance() -> None:
    # tap 1 is closest to box 1, but tap 2 fits only there: nearest-first would lose a pair
    taps, people = [tap(1, 200, 100), tap(2, 110, 100)], [person(1, 100, 0, 300, 200), person(2, 190, 0, 500, 200)]
    assert set(run(taps, people)) == {(1, 2), (2, 1)}


def test_the_order_of_the_inputs_never_matters_even_in_an_exact_tie() -> None:
    taps, people = [tap(1, 100, 100), tap(2, 100, 100)], [person(1, 0, 0, 200, 200), person(2, 0, 0, 200, 200)]
    results = [run(list(t), list(p)) for t in permutations(taps) for p in permutations(people)]
    assert all(r == results[0] for r in results)
    assert set(results[0].values()) == {State.AMBIGUOUS}


def test_a_photo_in_another_size_gives_the_same_pairs() -> None:
    taps = [tap(1, 100, 100), tap(2, 600, 300)]
    small = match(taps, [person(1, 0, 0, 200, 200), person(2, 500, 200, 700, 400)], 1000, 1000, complete=True)
    large = match(taps, [person(1, 0, 0, 600, 600), person(2, 1500, 600, 2100, 1200)], 3000, 3000, complete=True)
    assert small == large


@pytest.mark.parametrize(
    ("complete", "unsure", "state"),
    [
        (True, False, State.POSSIBLE_MISS),
        (False, False, State.POSSIBLE_MISS),  # somebody saw this worker, whatever is true for the rest of the photo
        (True, True, State.NOT_CLAIMED),
        (False, True, State.NOT_CLAIMED),
    ],
)
def test_a_miss_is_claimed_only_for_a_sure_tap(complete: bool, unsure: bool, state: State) -> None:
    assert run([tap(1, 500, 500, unsure=unsure)], [], complete=complete) == {(1, None): state}


def test_an_extra_box_is_claimed_only_after_a_complete_review() -> None:
    assert run([], [person(1, 0, 0, 9, 9)]) == {(None, 1): State.POSSIBLE_EXTRA}
    assert run([], [person(1, 0, 0, 9, 9)], complete=False) == {(None, 1): State.NOT_CLAIMED}


def test_nothing_at_all() -> None:
    assert match([], [], 10, 10, complete=True) == []


def test_random_cases_agree_with_trying_every_pairing() -> None:
    dice = random.Random(0)
    crowded = 0
    for _ in range(300):
        boxes = [
            Box(x1=x, y1=y, x2=x + dice.randint(30, 80), y2=y + dice.randint(30, 80))
            for x, y in [(dice.randint(0, 40), dice.randint(0, 40)) for _ in range(dice.randint(1, 4))]
        ]
        points = [(dice.uniform(10, 90), dice.uniform(10, 90)) for _ in range(dice.randint(1, 4))]
        cost = np.array([[distance(x, y, b) for b in boxes] for x, y in points])
        found = solve(cost)
        assert all(cost[t, b] < OUTSIDE for t, b in found.items())
        assert len(set(found.values())) == len(found)
        best = (0, 0.0)
        seats = [*range(len(boxes)), *[None] * len(points)]
        for chosen in set(permutations(seats, len(points))):
            pairs = [(t, b) for t, b in enumerate(chosen) if b is not None]
            if all(cost[t, b] < OUTSIDE for t, b in pairs):
                best = min(best, (-len(pairs), sum(float(cost[t, b]) for t, b in pairs)))
        assert -best[0] == len(found)
        assert sum(float(cost[t, b]) for t, b in found.items()) == pytest.approx(best[1])
        crowded += len(found) > 1
    assert crowded > 100


def test_the_result_never_changes_after_the_fact() -> None:
    with pytest.raises(AttributeError):
        Match(State.MATCHED, None, None).state = State.AMBIGUOUS  # type: ignore[misc]
