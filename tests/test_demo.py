"""Helmet / vest matching logic (no model needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo import drop_duplicate_people, safety_check  # noqa: E402


def item(label, box):
    return {"label": label, "score": 0.9, "box": box}


def test_hat_must_be_on_the_head_and_is_used_once():
    people = [item("person", [0, 0, 100, 300]),
              item("person", [50, 0, 150, 300])]
    hat = item("hard hat", [60, 5, 90, 35])       # fits both, counts once
    low_hat = item("hard hat", [10, 200, 40, 230])  # in a hand, not on a head
    vest = item("safety vest", [110, 90, 140, 180])
    report = safety_check(people + [hat, low_hat, vest])
    assert [r["hat"] for r in report] == ["detected", "not detected"]
    assert [r["vest"] for r in report] == ["not detected", "detected"]


def test_tiny_people_are_not_judged():
    report = safety_check([item("person", [0, 0, 20, 50])])
    assert report[0]["hat"] == "too small to judge"


def test_duplicate_people_are_merged_but_neighbours_are_kept():
    same = [item("person", [0, 0, 100, 300]), item("person", [10, 0, 100, 250])]
    other = item("person", [90, 0, 190, 300])
    assert len(drop_duplicate_people(same + [other])) == 2
