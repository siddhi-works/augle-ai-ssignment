"""The error trace on small made-up photos."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker_trace import changes, summary, trace  # noqa: E402

A, B = [0, 0, 100, 300], [200, 0, 300, 300]
HAT_A, HAT_B = [30, 0, 70, 40], [230, 0, 270, 40]


def found(box, hat, vest="no", score=0.9, **more):
    return {"box": box, "score": score, "hat": hat, "vest": vest, **more}


def one(people, answers, stages=()):
    return trace([{"photo": "a.jpg", "people": people, "found": answers, "stages": list(stages)}])


def test_the_step_that_lost_a_worker_is_named():
    people = [{"box": A, "hat": "no", "vest": "no"}, {"box": B, "hat": "no", "vest": "no"}]
    rows = one(people, [], [("detector", [A]), ("cut-off", [A]), ("double boxes", [])])
    assert [r["lost at"] for r in rows] == ["double boxes", "detector"]
    assert summary(rows)["missed, lacks an item"] == 2


def test_swaps_between_workers_are_seen_though_the_counts_are_equal():
    people = [{"box": A, "hat": "no", "vest": "no"}, {"box": B, "hat": "no", "vest": "no"}]
    before, after = one(people, [found(A, "yes"), found(B, "no")]), one(people, [found(A, "no"), found(B, "yes")])
    assert summary(before) == summary(after)
    first, second = changes(before, after)
    assert "no longer false worn" in first["better"] and "false worn" in second["worse"]


def test_a_right_answer_with_the_item_of_a_neighbour():
    people = [{"box": A, "hat": "yes", "vest": "no", "hat box": HAT_A}]
    assert "another's item" in one(people, [found(A, "yes", **{"hat box": HAT_B})])[0]["facts"]
    assert one(people, [found(A, "yes", **{"hat box": HAT_A})])[0]["facts"] == {"right"}


def test_cannot_tell_is_never_right_and_is_counted_apart():
    people = [{"box": A, "hat": "no", "vest": "no"}]
    before, after = one(people, [found(A, "no")]), one(people, [found(A, None)])
    assert after[0]["facts"] == {"undecided", "undecided, lacks the item"}
    assert changes(before, after)[0]["worse"] == ["no longer right", "undecided"]


def test_unknown_truth_counts_for_nothing_and_extra_people_are_listed():
    rows = one([{"box": A, "hat": None, "vest": None}], [found(A, "yes"), found(B, "yes")])
    assert rows[0]["facts"] == set() and rows[1]["facts"] == {"nobody", "nobody has a hat"}


def test_all_clear_needs_every_item():
    people = [{"box": A, "hat": "no", "vest": "yes"}]
    assert "all clear" in one(people, [found(A, "yes", "yes")])[0]["facts"]
    assert "all clear" not in one(people, [found(A, "yes", "no")])[0]["facts"]


def test_another_pairing_alone_is_marked():
    people, near = [{"box": A, "hat": "no", "vest": "no"}], [0, 0, 100, 260]
    before, after = one(people, [found(A, "no")]), one(people, [found(A, "no", score=0.5), found(near, "yes", score=0.9)])
    assert changes(before, after)[0]["only paired differently"]


def test_another_item_behind_the_same_words_is_listed_and_is_no_pairing():
    people = [{"box": A, "hat": "yes", "vest": "no"}]
    before, after = (one(people, [found(A, "yes", **{"hat box": h})]) for h in (HAT_A, HAT_B))
    change, = changes(before, after)
    assert change["moved"] == {"hat": (HAT_A, HAT_B)} and not change["better"] + change["worse"] and not change["only paired differently"]
    assert changes(before, before) == []
