"""The hi-vis test: a box counts for a jacket only if the detector is surer of the jacket than of a vest there."""
from analysis.clothes_test import compare, cut_off, jacket_score

BOX = [0, 0, 100, 100]


def box(category, score, x=0):
    return {"category_id": category, "score": score, "bbox": [x, 0, 100, 100]}


def test_a_surer_vest_wins():
    assert jacket_score(BOX, [box(4, 0.6), box(3, 0.5)]) == 0.6
    assert jacket_score(BOX, [box(4, 0.6), box(3, 0.7)]) == 0
    assert jacket_score(BOX, [box(4, 0.6), box(3, 0.7, 300)]) == 0.6
    assert jacket_score(BOX, [box(4, 0.6, 300)]) == 0


def test_the_cut_off_lets_no_more_through():
    false = [0.9, 0.5, 0.5, 0.2, 0]
    assert sum(s >= cut_off(false, 1) for s in false) == 1
    assert cut_off(false, 4) == 0.05


def test_gained_and_lost():
    assert compare([True, False, False], [False, True, True]) == {"gained": 2, "lost": 1, "p": 1.0}
    assert compare([False] * 6, [True] * 6)["p"] == 0.031
