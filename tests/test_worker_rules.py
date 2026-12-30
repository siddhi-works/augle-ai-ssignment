"""Hand-made cases for the rules that turn boxes into one answer per worker."""
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import drop_duplicate_people, safety_check  # noqa: E402
from worker_rules import CANDIDATE, JACKET, NO, SMALL, TODAY, YES, answers, cheapest, keep_people  # noqa: E402


def box(label, corners, score=0.9):
    return {"label": label, "score": score, "box": corners}


def person(corners, score=0.9):
    return box("person", corners, score)


def said(boxes, setting=CANDIDATE, **more):
    return [(a["hat"], a["vest"]) for a in answers(keep_people(boxes, **setting["people"]), **{**setting["items"], **more})]


def people(boxes, setting=CANDIDATE):
    return sum(b["label"] == "person" for b in keep_people(boxes, **setting["people"]))


NEAR = person([0, 0, 200, 600], 0.95)


def test_a_far_worker_inside_a_near_one_stays_and_a_double_box_goes():
    far = person([120, 100, 190, 300], 0.8)
    assert people([NEAR, far], TODAY) == 1 and people([NEAR, far]) == 2
    assert people([NEAR, person([10, 5, 195, 560], 0.7)]) == 1


def test_a_box_of_the_upper_body_can_stay_but_takes_the_hat_only_once():
    boxes = [NEAR, person([20, 0, 180, 200], 0.6), box("hard hat", [70, 10, 130, 60])]
    assert people(boxes) == 2  # the price of the new rule: 27% overlap is no double box any more
    assert sorted(hat for hat, _ in said(boxes)) == [YES, NO]


def test_an_item_far_from_its_usual_place_is_nobodys_and_gets_a_flag():
    vest = box("safety vest", [65, 155, 95, 195])
    boxes = [person([0, 0, 100, 200]), vest]
    assert said(boxes, TODAY) == [(NO, YES)]
    assert said(boxes) == [(NO, NO)] and answers(boxes)[0]["check"] == ["vest"]


def test_a_vest_on_a_worker_cut_off_at_the_waist_counts():
    assert said([person([0, 0, 200, 220]), box("safety vest", [20, 90, 180, 220])]) == [(NO, YES)]


def test_a_stray_hat_cannot_make_a_bare_worker_safe():
    boxes = [person([0, 0, 100, 200], 0.95), person([60, 0, 160, 200]), box("hard hat", [52, 4, 72, 24]), box("hard hat", [2, 52, 18, 68], 0.7)]
    assert said(boxes) == [(YES, NO), (NO, NO)]


def test_the_owner_gets_the_hat_whatever_the_order_of_the_scores():
    for first, second in ((0.9, 0.8), (0.8, 0.9)):
        boxes = [person([0, 0, 100, 300], first), person([50, 0, 150, 300], second), box("hard hat", [80, 5, 120, 35])]
        found = answers(keep_people(boxes, **CANDIDATE["people"]), "best")
        assert {a["box"][0]: a["hat"] for a in found} == {0: NO, 50: YES}


def test_the_hat_of_a_small_far_worker():
    boxes = [person([0, 0, 200, 600], 0.95), person([120, 100, 150, 170], 0.8), box("hard hat", [128, 98, 142, 110])]
    assert said(boxes, TODAY) == [(YES, NO)]  # the far worker is gone and the near one is called safe
    assert said(boxes, small="out") == [(YES, NO), (SMALL, SMALL)]
    assert said(boxes) == [(NO, NO), (SMALL, SMALL)]


def test_a_jacket_keeps_its_own_answer_and_a_vest_comes_first():
    boxes = [person([0, 0, 100, 300]), box(JACKET, [10, 60, 90, 180])]
    assert said(boxes) == [(NO, JACKET)]
    assert said(boxes + [box("safety vest", [20, 70, 80, 170])]) == [(NO, YES)]


def test_nobody_and_nothing():
    assert answers([]) == [] and answers([box("hard hat", [0, 0, 5, 5])]) == [] and said([NEAR]) == [(NO, NO)]


def test_cheapest_is_the_cheapest():
    rng = np.random.default_rng(0)
    for _ in range(200):
        rows, columns = sorted(rng.integers(1, 6, 2).tolist())
        cost = rng.random((rows, columns)) * 10 ** rng.integers(0, 6, (rows, columns))
        chosen = cheapest(cost)
        assert len(set(chosen)) == rows
        assert np.isclose(cost[range(rows), chosen].sum(), min(cost[range(rows), list(c)].sum() for c in permutations(range(columns), rows)))


def test_today_is_the_app():
    rng = np.random.default_rng(1)
    labels = ["person", "person", "hard hat", "safety vest", JACKET]
    for _ in range(500):
        corner, size = rng.random((14, 2)) * 300, 20 + rng.random((14, 2)) * 300
        boxes = [box(labels[k % 5], [*c, *(c + s)], round(float(rng.random()), 3)) for k, (c, s) in enumerate(zip(corner.tolist(), size))]
        shown = drop_duplicate_people(boxes)
        assert keep_people(boxes, **TODAY["people"]) == shown
        assert said(boxes, TODAY) == [(e["hat"], e["vest"]) for e in safety_check(shown)]
