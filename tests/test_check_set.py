"""The answers of a person become the development set (analysis/check_set.py)."""
import json

import pytest

from analysis import check_set

PERSON, VEST, COPY = [10, 10, 100, 200], [30, 50, 60, 70], [32, 52, 60, 70]


@pytest.fixture
def built(monkeypatch, tmp_path):
    labels = [{"id": 1, "category_id": 1, "bbox": PERSON}, {"id": 2, "category_id": 3, "bbox": VEST}, {"id": 3, "category_id": 3, "bbox": COPY}]
    monkeypatch.setattr(check_set, "sources", lambda: [("43 photos", {"file_name": "a.jpg", "width": 300, "height": 300}, labels)])
    monkeypatch.setattr(check_set, "read", lambda _: {"shoots": {}, "altered": {}})

    def build(first, second, person="normal"):
        check_set.build({"a.jpg|vest|2": first, "a.jpg|vest|3": second, "a.jpg|person|1": person}, tmp_path)
        coco = json.loads((tmp_path / "annotations.json").read_text(encoding="utf-8"))
        return coco, [(a["category_id"], a["ignore"]) for a in coco["annotations"] if a["category_id"] > 1]
    return build


def test_two_duplicates_leave_one_vest(built):
    assert built("duplicate", "duplicate")[1] == [(3, 0)]
    assert built("right", "duplicate")[1] == [(3, 0)]


def test_kinds(built):
    assert built("jacket", "wrong")[1] == [(4, 0)]
    assert built("wrong", "wrong", "vest")[1] == [(3, 1)]
    with pytest.raises(SystemExit):
        built(None, "right")


def test_a_box_on_an_unclear_place_costs_nothing(built):
    coco, _ = built("bad fit", "wrong")
    person = {"file": "a.jpg", "category_id": 1, "bbox": PERSON, "score": 0.9}
    larger = {"file": "a.jpg", "category_id": 3, "bbox": [20, 30, 85, 120], "score": 0.9}  # the real vest, larger than its wrong label
    coco["annotations"].append({"id": 99, "image_id": 1, "category_id": 3, "bbox": [200, 200, 50, 50], "area": 2500, "iscrowd": 0, "ignore": 0})
    coco["annotations"].append({"id": 98, "image_id": 1, "category_id": 2, "bbox": [200, 10, 50, 50], "area": 2500, "iscrowd": 0, "ignore": 0})
    right = {"file": "a.jpg", "category_id": 3, "bbox": [200, 200, 50, 50], "score": 0.5}
    hat = {"file": "a.jpg", "category_id": 2, "bbox": [200, 10, 50, 50], "score": 0.5}
    assert check_set.score(coco, [person, larger, right, hat], coco["images"]) == {"person": 100.0, "hard hat": 100.0, "safety vest": 100.0}
