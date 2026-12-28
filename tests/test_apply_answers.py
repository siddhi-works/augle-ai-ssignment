"""Answers of a person replace earlier verdicts, and a photo teaches again only when nothing in it is in doubt."""
import copy

import pytest

from analysis.apply_answers import apply

A, B = [0, 0, 40, 40], [100, 0, 40, 40]
COCO = {"annotations": [{"id": n, "image_id": n, "category_id": 3, "bbox": A} for n in (1, 2, 3)]}


def repairs():
    return {"jackets": [1], "not_garments": [], "doubtful_labels": [2, 3], "add": {"person": [], "hard hat": [], "safety vest": [], "hi-vis jacket": [[4, A]]},
            "unknown": {"garments": [5, 6], "hats": [7], "jackets": [2, 8]}}


def answer(image, verdict, box=A, label=None):
    return {"image": image, "box": box, "label": label, "verdict": verdict}


def run(answers, still_open=()):
    old = repairs()
    before = copy.deepcopy(old)
    new = apply(old, COCO, answers, still_open, {"garments": [[5, A], [6, A], [6, B]], "hats": [[7, A]]})
    assert old == before
    return new


def test_an_answer_replaces_the_earlier_verdict():
    new = run([answer(1, "no garment", label=1), answer(2, "safety vest"), answer(3, "hi-vis jacket", label=3), answer(4, "safety vest")])
    assert (new["jackets"], new["not_garments"], new["doubtful_labels"]) == ([3], [1], [])
    assert new["add"]["hi-vis jacket"] == [] and new["add"]["safety vest"] == [[4, A]]  # photo 2 has the label itself
    assert new["unknown"]["jackets"] == [8]


def test_a_photo_teaches_again_only_without_any_doubt():
    assert run([answer(5, "no garment"), answer(6, "safety vest")])["unknown"]["garments"] == [6]  # B in photo 6 is still open
    assert run([answer(5, "garment unclear")])["unknown"]["garments"] == [5, 6]
    assert run([answer(5, "no garment")], [{"image": 5}, {"image": 9}])["unknown"]["garments"] == [5, 6, 9]
    assert run([answer(7, "hard hat")])["unknown"]["hats"] == [] and run([answer(7, "hat unclear")])["unknown"]["hats"] == [7]


def test_a_label_number_of_a_later_version_means_the_added_box():
    new = run([answer(4, "no garment", label=999)])
    assert new["add"]["hi-vis jacket"] == [] and new["not_garments"] == []


def test_unknown_verdicts_stop():
    with pytest.raises(ValueError):
        run([answer(1, "jacket")])
