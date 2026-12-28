"""The worker-level comparison counts found, missed, doubled and wrongly equipped workers as described."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
import worker_check as wc  # noqa: E402


def det(label, box, score=0.9):
    return {"label": label, "score": score, "box": box}


LEFT, RIGHT = [0, 0, 100, 200], [300, 0, 400, 200]
HAT_L, HAT_R, VEST_L = [30, 0, 70, 30], [330, 0, 370, 30], [20, 60, 80, 120]


def test_an_item_in_two_boxes_is_unclear_not_guessed():
    fits = wc.owners([[90, 0, 110, 20]], [[0, 0, 110, 200], [95, 0, 200, 200], RIGHT], "hat")
    assert fits == [[0, 1]] and wc.worn(fits, 3) == ["unclear", "unclear", "no"]


def test_a_hat_at_the_waist_is_not_worn():
    assert wc.owners([[30, 110, 70, 140]], [LEFT], "hat") == [[]]


def test_right_missed_and_wrong_answers():
    truth = {"person": [LEFT, RIGHT], "hard hat": [HAT_L], "safety vest": [VEST_L]}
    found = [det("person", LEFT), det("hard hat", HAT_L)]
    n, _ = wc.photo_result(found, truth)
    assert (n["workers"], n["found"], n["right_count"]) == (2, 1, 0)
    assert (n["hat_right"], n["hat_no_answer"]) == (1, 1)             # the second worker was missed
    assert (n["vest_wrongly_not_seen"], n["vest_no_answer"]) == (1, 1)
    n, _ = wc.photo_result(found + [det("person", RIGHT), det("hard hat", HAT_R)], truth)
    assert n["right_count"] == 1 and n["hat_wrongly_seen"] == 1       # a hat where none is labelled


def test_a_second_box_and_a_partial_box_are_told_apart():
    truth = {"person": [LEFT, RIGHT], "hard hat": [], "safety vest": []}
    n, _ = wc.photo_result([det("person", LEFT), det("person", [10, 50, 90, 130], 0.5), det("person", [310, 50, 390, 130], 0.5),
                            det("person", [600, 0, 700, 200], 0.4)], truth)
    assert (n["found"], n["extra_box"], n["partial_only"], n["elsewhere"]) == (1, 1, 1, 1)


def test_another_workers_hat_is_a_wrong_owner():
    near = [60, 0, 160, 200]                       # overlaps LEFT, so the app can give it LEFT's hat
    truth = {"person": [LEFT, near], "hard hat": [[25, 0, 65, 30]], "safety vest": []}
    found = [det("person", [60, 0, 160, 200], 0.9), det("hard hat", [45, 0, 80, 30], 0.8), det("person", LEFT, 0.7)]
    n, _ = wc.photo_result(found, {**truth, "hard hat": [[40, 0, 75, 30]]})
    assert n["credited"] == 1 and n["wrong_owner"] == 1


def test_like_with_like_ignores_a_gap_that_comes_from_crowding():
    import ppe_reliance as pr
    person = lambda state, crowded, found: {"state": state, "stratum": ("30-60%", crowded, False), "found": found}
    # in the open everyone is found, in a crowd nobody; people without equipment stand in crowds more often
    people = [person("both", False, 1)] * 8 + [person("both", True, 0)] * 2 + [person("neither", False, 1)] * 2 + [person("neither", True, 0)] * 8
    assert pr.like_with_like(people, "found", "neither") == 0
    people += [person("both", True, 1)] * 2
    assert pr.like_with_like(people, "found", "neither") > 0


def test_plant_head_labels_and_the_recolouring():
    import numpy as np
    import ppe_reliance as pr
    person, head = [0, 0, 40, 100], [15, 2, 25, 14]
    assert pr.head_state(person, [head], []) == "bare" and pr.head_state(person, [], [head]) == "helmet"
    assert pr.head_state(person, [head], [head]) is None and pr.head_state(person, [], []) is None
    image = np.full((100, 40, 3), (255, 120, 0), np.uint8)
    dull = pr.recolour(image, [5, 20, 35, 50], "dull")
    assert int(dull[35, 20].max()) - int(dull[35, 20].min()) < 30 and (dull[90, 20] == image[90, 20]).all()
    assert pr.moved([5, 20, 35, 50], person, 0.6)[1] == 60


def test_a_person_that_a_label_covers_is_no_candidate():
    import unlabelled_people as up
    label = lambda box, name="person": {"id": 1, "name": name, "box": box, "ignore": False}
    found = [(0.9, [0, 0, 40, 100]), (0.8, [60, 0, 100, 100]), (0.9, [0, 0, 5, 8]), (0.3, [60, 0, 100, 100])]
    kept = up.candidates(found, [label([2, 0, 40, 98]), label([70, 0, 85, 10], "hard hat")], 100, 100)
    assert [k["box"] for k in kept] == [[60, 0, 100, 100]] and kept[0]["labelled_equipment"] == ["hard hat"]


def test_a_hat_in_the_hand_is_not_worn_and_a_worn_one_is_not_held():
    import plant_people as pp
    person, on_head, in_hand = [0, 0, 40, 100], [12, 0, 28, 14], [30, 52, 44, 64]
    row = pp.describe(person, {"person": [person], "helmet": [in_hand], "head": [on_head], "self_clothes": [[5, 20, 35, 90]], "safety_clothes": []})
    assert (row["head"], row["clothes"], row["held"]) == ("bare", "own", [in_hand])
    row = pp.describe(person, {"person": [person], "helmet": [on_head], "head": [], "self_clothes": [], "safety_clothes": [[5, 20, 35, 90]]})
    assert (row["head"], row["clothes"], row["held"]) == ("helmet", "uniform", [])


def test_scene_groups_follow_chains_and_leave_strangers_alone():
    import numpy as np
    import scene_overlap as so
    close = np.zeros((4, 4), bool)
    close[0, 1] = close[1, 0] = close[1, 2] = close[2, 1] = True
    assert so.groups(close).tolist() == [0, 0, 0, 3]


def test_the_scene_verdicts_cover_every_test_photo_once():
    import json
    r = json.loads((ROOT / "data" / "atharion_test_scenes.json").read_text())
    names = [n for group in r.values() if isinstance(group, list) for n in group]
    assert len(names) == len(set(names)) == 169
