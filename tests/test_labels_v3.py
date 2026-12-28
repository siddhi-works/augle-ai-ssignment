"""The third label version: jackets get their own class, doubtful photos do not teach, validation photos stay."""
import copy

import pytest

from prepare_labels_v3 import repair


@pytest.fixture
def coco():
    box = [10, 10, 20, 30]
    return {"categories": [], "images": [{"id": k, "file_name": f"{k}.jpg"} for k in (1, 2, 3)] + [{"id": 4, "file_name": "4.jpg", "labeled": ["safety vest"]}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 3, "bbox": box}, {"id": 2, "image_id": 2, "category_id": 3, "bbox": box},
                            {"id": 3, "image_id": 2, "category_id": 2, "bbox": box}, {"id": 4, "image_id": 3, "category_id": 3, "bbox": box},
                            {"id": 5, "image_id": 4, "category_id": 3, "bbox": box}]}


def fixes(**some):
    return {"jackets": [], "not_garments": [], "doubtful_labels": [], "add": {}, **some, "unknown": {"garments": [], "hats": [], "jackets": [], **some.get("unknown", {})}}


def classes(new, image):
    return sorted(a["category_id"] for a in new["annotations"] if a["image_id"] == image)


def test_repairs(coco):
    before = copy.deepcopy(coco)
    new, changes = repair(coco, fixes(jackets=[1], doubtful_labels=[2], not_garments=[5],
                                      add={"person": [[1, [0, 0, 50, 90]], [1, [1, 1, 50, 90]]]}, unknown={"jackets": [4]}), ["3.jpg"])
    labeled = {i["id"]: i["labeled"] for i in new["images"]}
    assert coco == before
    assert classes(new, 1) == [1, 4]  # the second person box is the same person
    assert classes(new, 2) == [2] and labeled[2] == ["person", "hard hat"]
    assert classes(new, 3) == [3] and labeled[3] == ["person", "hard hat", "safety vest"]
    assert classes(new, 4) == [] and labeled[4] == ["safety vest"]
    assert len(changes) == 6


@pytest.mark.parametrize("change", [{"jackets": [4]}, {"add": {"person": [[3, [0, 0, 9, 9]]]}}, {"unknown": {"hats": [3]}}])
def test_validation_labels_cannot_change(coco, change):
    with pytest.raises(ValueError, match="validation"):
        repair(coco, fixes(**change), ["3.jpg"])


def test_only_vests_become_jackets(coco):
    with pytest.raises(ValueError, match="not a vest"):
        repair(coco, fixes(jackets=[3]))


def test_another_set_is_added_by_class_name():
    from merge_sets import merge
    base = {"categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "hard hat"}], "images": [{"id": 5, "file_name": "a.jpg"}],
            "annotations": [{"id": 9, "image_id": 5, "category_id": 1}]}
    extra = {"categories": [{"id": 7, "name": "person"}, {"id": 8, "name": "hard hat"}], "images": [{"id": 5, "file_name": "b.jpg", "labeled": ["person"]}],
             "annotations": [{"id": 9, "image_id": 5, "category_id": 7}, {"id": 10, "image_id": 5, "category_id": 8}]}
    new = merge(base, {"dresden": extra})
    assert [(i["id"], i.get("dataset")) for i in new["images"]] == [(5, None), (6, "dresden")]
    assert new["annotations"][1:] == [{"id": 10, "image_id": 6, "category_id": 1}]
    with pytest.raises(ValueError, match="already"):
        merge(new, {"again": extra})


def test_the_cut_off_stops_before_one_wrong_hat_too_many():
    from analysis.look_alikes import lowest_cut_off
    rows = [(0.9, True), (0.8, False), (0.7, True), (0.6, False), (0.5, True)]
    assert lowest_cut_off(rows, 1) == 0.7 and lowest_cut_off(rows, 2) == 0.5 and lowest_cut_off(rows, 0) == 0.9
