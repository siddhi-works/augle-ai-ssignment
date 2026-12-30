"""Strong picture changes: same photos and places as without them, nothing small or mostly covered, no neon question without colour."""
import json
import random

import cv2
import numpy as np
import pytest
import torch

import strong_changes as s
from finetune_v2 import CarefulPhotos, PPEPhotos

CLASSES = ["person", "hard hat", "safety vest", "hi-vis jacket"]


@pytest.fixture(scope="module")
def photos(tmp_path_factory):
    folder, rng = tmp_path_factory.mktemp("p"), np.random.default_rng(0)
    coco = {"categories": [{"id": k + 1, "name": n} for k, n in enumerate(CLASSES)], "images": [], "annotations": []}
    for k in range(12):
        cv2.imwrite(str(folder / f"{k}.png"), cv2.resize(rng.integers(0, 255, (20, 26, 3), np.uint8), (520, 400), interpolation=cv2.INTER_CUBIC))
        coco["images"].append({"id": k, "file_name": f"{k}.png", "width": 520, "height": 400, "labeled": CLASSES})
        for c, box in ((1, [100, 80, 120, 260]), (2, [130, 80, 50, 40]), (3, [110, 140, 100, 90]), (1, [400, 200, 14, 40])):
            coco["annotations"].append({"id": len(coco["annotations"]), "image_id": k, "category_id": c, "bbox": box})
    return folder, coco


def pictures(photos, kind=CarefulPhotos, **options):
    folder, coco = photos
    data = kind(coco, {i["file_name"] for i in coco["images"]}, folder, 320, **options)
    random.seed(5)
    return [data[k % 12] for k in range(120)], random.getstate()


def test_switched_off_it_is_the_old_program(photos):
    (new, a), (old, b) = pictures(photos), pictures(photos, PPEPhotos, train=True)
    assert a == b and all(torch.equal(x[k], y[k]) for x, y in zip(new, old) for k in range(3))


def test_only_the_picture_changes(photos):
    (plain, a), (strong, b) = pictures(photos), pictures(photos, strong=True)
    assert a == b  # no random number of the old program is used
    changed = grey = 0
    for (p, boxes, labels, _), (q, new_boxes, new_labels, _) in zip(plain, strong):
        changed += not torch.equal(p, q)
        if (new_labels < 0).any():
            grey += 1
            assert sorted(new_labels[new_labels < 0].tolist()) == [-4, -3] and set(new_labels[new_labels >= 0].tolist()) <= {0, 1}
            assert (q == q[..., :1]).all() and torch.equal(new_boxes[new_labels >= 0], boxes[labels < 2])
        else:
            assert torch.equal(boxes, new_boxes) and torch.equal(labels, new_labels)
    assert 0.6 < changed / len(plain) < 0.9 and grey


def test_same_picture_same_change():
    image = np.random.default_rng(1).integers(0, 255, (64, 64, 3), np.uint8)
    boxes = np.float32([[5, 5, 50, 50]])
    assert np.array_equal(s.change(image, boxes)[0], s.change(image.copy(), boxes)[0])


def test_covered_parts_leave_enough():
    boxes, r = np.float32([[20, 20, 120, 300], [40, 20, 90, 60], [200, 100, 209, 140]]), random.Random(2)
    image = np.random.default_rng(1).integers(0, 255, (320, 320, 3), np.uint8)
    seen = 0
    for _ in range(200):
        gone = (s.cover(image, boxes, r) != image).any(2)
        for k, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
            part = gone[y1:y2, x1:x2]
            assert part.mean() <= 0.42  # MOST, and the edges of the pixels
            seen += part.any()
            if k == 2:
                assert not part.any()
    assert seen > 100


def test_no_object_is_copied():
    boxes, places = np.float32([[40, 40, 160, 280]]), np.float32([[200, 0, 320, 320]])
    image = np.zeros((320, 320, 3), np.uint8)
    image[40:280, 40:160] = image[:, 200:] = 255  # the object and a doubtful place are white, all else is black
    for seed in range(60):
        new = s.cover(image, boxes, random.Random(seed), places)
        assert (new[:, :40] == 0).all() or not (new[:, :40] == 255).all(2).any()


def test_an_object_cut_by_the_border_is_not_covered():
    image = np.random.default_rng(1).integers(0, 255, (320, 320, 3), np.uint8)
    for seed in range(40):
        assert np.array_equal(s.cover(image, np.float32([[0, 40, 90, 280]]), random.Random(seed)), image)


def test_other_boxes_change_only_the_covered_parts():
    image, seen = np.random.default_rng(0).integers(60, 200, (320, 320, 3), np.uint8), 0
    for k in range(40):
        image[0, 0] = k
        a, b = (s.change(image, np.float32(boxes))[0] for boxes in ([[20, 20, 60, 60]], [[20, 20, 60, 60], [80, 20, 120, 60]]))
        assert np.array_equal(a[200:], b[200:])
        seen += not np.array_equal(a, b)
    assert seen


def test_noise_reaches_every_colour():
    grey = np.full((200, 200, 3), 128, np.uint8)
    assert all((s.noise(grey, random.Random(k)).std((0, 1)) > 2).all() for k in range(6))


def test_a_full_picture_gets_a_plain_piece():
    piece = s.filling(np.zeros((50, 50, 3), np.uint8), 10, 10, np.float32([[0, 0, 50, 50]]), random.Random(0))
    assert piece.shape == (3,)


@pytest.mark.parametrize("patch, ok", [([0, 0, 10, 10], True), ([20, 20, 60, 60], True), ([20, 20, 100, 60], False), ([20, 20, 95, 95], False)])
def test_no_edge_of_an_object_disappears(patch, ok):
    assert s.allowed(np.float32(patch), np.float32([[20, 20, 100, 100]])) == ok


@pytest.mark.parametrize("step", [s.tone, s.colour, s.blur, s.noise, s.jpeg, s.light])
def test_each_change_keeps_size_and_type(step):
    image = np.random.default_rng(1).integers(0, 255, (120, 160, 3), np.uint8)
    for seed in range(15):
        new = step(image, random.Random(seed))
        assert new.shape == image.shape and new.dtype == np.uint8
