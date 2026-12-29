"""Judged garments teach only what a person saw (prepare_garments.py)."""
import pytest

from prepare_garments import add_garments, held_out


def coco():
    return {"images": [{"id": 1, "file_name": "a.jpg", "labeled": ["person"]}, {"id": 2, "file_name": "b.jpg", "labeled": ["person", "safety vest"]}],
            "annotations": [{"id": 5, "image_id": 1, "category_id": 1, "bbox": [0, 0, 9, 9]}]}


def test_each_answer_teaches_what_it_says():
    c, box = coco(), [1, 2, 3, 4]
    count = add_garments(c, [("a.jpg", box, "not"), ("n.jpg", box, "vest"), ("m.jpg", box, "jacket"), ("u.jpg", box, "unclear")], {"n.jpg": {"file_name": "n.jpg"}, "m.jpg": {"file_name": "m.jpg"}})
    images = {i["file_name"]: i for i in c["images"]}
    assert images["a.jpg"]["labeled"] == ["person"] and images["a.jpg"]["judged"] == {"box": box, "classes": [3, 4]}  # the class itself stays unknown
    assert images["n.jpg"]["labeled"] == [] and "u.jpg" not in images
    assert [(a["image_id"], a["category_id"]) for a in c["annotations"][1:]] == [(3, 3), (4, 4)] and count["new photos"] == 2


def test_photos_with_garment_labels_are_refused():
    with pytest.raises(ValueError):
        add_garments(coco(), [("b.jpg", [1, 2, 3, 4], "vest")], {})


def test_the_split_depends_on_the_name_only():
    assert 60 < sum(held_out(f"{k}.jpg") for k in range(300)) < 140 and held_out("a.jpg") == held_out("a.jpg")
