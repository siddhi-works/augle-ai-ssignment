"""The detector for uploaded photos: joined boxes, jackets and cut-offs. No trained weights are needed."""
import numpy as np
import pytest

import photo_detector
from photo_detector import PhotoDetector, neon, without_jackets, without_worn_twice


def row(label, score, box=(10, 10, 20, 40)):
    return {"label": label, "score": score, "bbox": list(box)}


def test_a_surer_jacket_takes_the_vest_away():
    assert [r["label"] for r in without_jackets([row("safety vest", 0.6), row("hi-vis jacket", 0.7)])] == ["hi-vis jacket"]
    assert len(without_jackets([row("safety vest", 0.8), row("hi-vis jacket", 0.7)])) == 2
    assert len(without_jackets([row("safety vest", 0.6), row("hi-vis jacket", 0.7, (200, 10, 20, 40))])) == 2


def test_one_garment_is_shown_with_one_name():
    rows = [row("safety vest", 0.8), row("hi-vis jacket", 0.7), row("hi-vis jacket", 0.7, (200, 10, 20, 40))]
    assert [(r["label"], r["bbox"][0]) for r in without_worn_twice(rows)] == [("safety vest", 10), ("hi-vis jacket", 200)]


def test_two_models_are_joined_and_a_class_of_one_model_keeps_its_score(monkeypatch, tmp_path):
    answers = {"a": [{"category_id": 1, "bbox": [0, 0, 50, 100], "score": 0.9}],
               "b": [{"category_id": 1, "bbox": [0, 0, 50, 100], "score": 0.7}, {"category_id": 1, "bbox": [200, 0, 50, 100], "score": 0.7},
                     {"category_id": 4, "bbox": [0, 20, 50, 50], "score": 0.6}]}
    monkeypatch.setattr(photo_detector, "whole_and_halves", lambda model, processor, image: (None, answers[model]))
    (tmp_path / "cut.json").write_text('{"": {"cutoffs": {"person": 0.4, "hi-vis jacket": 0.5}}}')
    detector = PhotoDetector([], tmp_path / "cut.json")
    detector.models = [("a", None, ["person", "hard hat", "safety vest"]), ("b", None, ["person", "hard hat", "safety vest", "hi-vis jacket"])]
    found = detector(np.zeros((100, 300, 3), np.uint8))
    assert [(d["label"], d["score"]) for d in found] == [("person", 0.8), ("hi-vis jacket", 0.6)]  # the lonely person has 0.35
    assert found[0]["box"] == [0, 0, 50, 100]
    assert len(detector(np.zeros((100, 300, 3), np.uint8), -0.1)) == 3  # a lower slider shows it


def test_a_missing_folder_is_never_downloaded(tmp_path):
    with pytest.raises(FileNotFoundError):
        PhotoDetector([str(tmp_path)])


def scene(cloth, wall=(90, 140, 200)):
    image = np.full((200, 200, 3), wall, np.uint8)
    image[50:150, 60:140] = cloth
    return image


@pytest.mark.parametrize("cloth, stays", [((255, 110, 20), True), ((225, 40, 40), True), ((200, 255, 60), True), ((225, 240, 170), True),
                                          ((30, 60, 160), False), ((120, 40, 140), False), ((20, 110, 90), False), ((240, 240, 240), False), ((30, 30, 30), False)])
def test_only_neon_colours_can_be_a_hi_vis_jacket(cloth, stays):
    assert neon(scene(cloth), (60, 50, 80, 100)) is stays


def test_without_colours_in_the_photo_the_jacket_stays():
    assert neon(scene((200, 200, 200), wall=(90, 90, 90)), (60, 50, 80, 100))
    assert not neon(scene((255, 110, 20)), (500, 500, 10, 10))  # outside the photo


@pytest.mark.parametrize("cloth, label", [((255, 110, 20), "hi-vis jacket"), ((30, 60, 160), "safety vest")])
def test_a_blue_jacket_goes_before_it_can_hide_a_vest(monkeypatch, tmp_path, cloth, label):
    boxes = [{"category_id": c, "bbox": [60, 50, 80, 100], "score": s} for c, s in ((3, 0.6), (4, 0.7))]
    monkeypatch.setattr(photo_detector, "whole_and_halves", lambda model, processor, image: (None, boxes))
    (tmp_path / "cut.json").write_text('{"": {"cutoffs": {"safety vest": 0.5, "hi-vis jacket": 0.5}}}')
    detector = PhotoDetector([], tmp_path / "cut.json")
    detector.models = [("a", None, ["person", "hard hat", "safety vest", "hi-vis jacket"])]
    assert [d["label"] for d in detector(scene(cloth))] == [label]


def test_new_cut_offs_do_not_look_at_the_same_photo_again():
    looks = []
    boxes = photo_detector.LastPhoto(lambda image: looks.append(1) or [int(image.sum())])
    first = np.zeros((4, 6, 3), np.uint8)
    second = first.copy()
    second[2, 3, 1] = 1  # one pixel is another photo
    assert boxes(first) == boxes(first.copy()) == [0] and len(looks) == 1
    assert boxes(second) == [1] and boxes(second[:, ::-1]) == [1] and len(looks) == 3
    assert boxes(first.reshape(6, 4, 3)) == [0] and len(looks) == 4  # the same pixels in another shape
