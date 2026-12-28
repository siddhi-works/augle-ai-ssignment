"""Hats that are cut out and put to a hand: the box must fit the pasted hat, and other labels stay visible."""
import random

import cv2
import numpy as np

from carried_hats import carry, cut_out, grid, put, stands_out, turned


def hat_photo():
    image = np.full((200, 300, 3), (60, 120, 60), np.uint8)
    cv2.ellipse(image, (150, 120), (60, 50), 0, 180, 360, (0, 210, 250), -1)
    return image, [90, 70, 121, 51]


def test_the_cut_out_is_the_hat():
    image, box = hat_photo()
    hat = cut_out(image, box)
    solid = hat[:, :, 3] > 200
    assert abs(hat.shape[1] / hat.shape[0] - 121 / 51) < 0.25
    assert np.abs(hat[:, :, :3][solid].astype(int) - (0, 210, 250)).mean() < 8


def test_the_box_fits_the_pasted_hat():
    hat = np.zeros((40, 80, 4), np.uint8)
    hat[..., 2:] = 255  # red, solid
    image, box = put(np.zeros((300, 300, 3), np.uint8), turned(hat, 90, 80, False), (150, 100))
    ys, xs = np.nonzero(image[:, :, 2] > 128)
    assert np.allclose(box, [xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1], atol=2)
    assert abs(box[2] - 40) <= 3 and abs(box[3] - 80) <= 3
    assert put(np.zeros((300, 300, 3), np.uint8), hat, (0, 100)) is None  # half of it is outside


def test_no_label_is_hidden_and_the_seed_decides():
    image, box = hat_photo()
    hats = [cut_out(image, box)]
    photo, hands = np.full((400, 400, 3), 90, np.uint8), [([190, 200, 20, 20], 60.0)]
    first, placed = carry(photo, hats, hands, [], random.Random(3))
    again, _ = carry(photo, hats, hands, [], random.Random(3))
    assert len(placed) == 1 and np.array_equal(first, again) and not np.array_equal(first, photo)
    same, none = carry(photo, hats, hands, [placed[0]], random.Random(3))
    assert none == [] and np.array_equal(same, photo)


def test_boxes_move_with_their_photo():
    photos = []
    for w, h in ((300, 200), (100, 400), (640, 640), (50, 60)):
        image = np.zeros((h, w, 3), np.uint8)
        image[h // 4:h // 2, w // 4:w // 2] = 255
        photos.append((image, [[w // 4, h // 4, w // 2 - w // 4, h // 2 - h // 4]]))
    square, boxes = grid(photos, 2, 640)
    for k, ((x, y, w, h),) in enumerate(boxes):
        part = square[k // 2 * 320:(k // 2 + 1) * 320, k % 2 * 320:(k % 2 + 1) * 320, 0]
        ys, xs = np.nonzero(part > 180)
        assert np.allclose([x - k % 2 * 320, y - k // 2 * 320, w, h], [xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1], atol=3)


def test_halves_drop_cut_boxes_and_keep_one_box_per_object():
    from photo_detector import back, halves, surest
    left, right = halves(1000, 500)
    assert left == (0, 0, 600, 500) and right == (400, 0, 600, 500)
    row = {"category_id": 1, "score": 0.5}
    found = back([{**row, "bbox": [0, 10, 50, 50]}, {**row, "bbox": [100, 10, 50, 50]}, {**row, "bbox": [550, 0, 50, 500]}], right, 1000, 500)
    assert [r["bbox"] for r in found] == [[500, 10, 50, 50], [950, 0, 50, 500]]  # the first touches the cut, the last only the photo's edge
    assert surest([{**row, "bbox": [0, 0, 10, 10]}, {**row, "score": 0.9, "bbox": [1, 0, 10, 10]}, {**row, "category_id": 2, "bbox": [0, 0, 10, 10]}])[0]["score"] == 0.9
    assert len(surest([{**row, "bbox": [0, 0, 10, 10]}, {**row, "bbox": [1, 0, 10, 10]}])) == 1


def test_a_hat_nobody_can_see_is_not_pasted():
    white, hat = np.full((60, 60, 3), 240, np.uint8), np.zeros((60, 60, 3), np.uint8)
    hat[:] = 235
    assert not stands_out(white, hat, [10, 10, 30, 30]) and stands_out(white, hat // 2, [10, 10, 30, 30])
