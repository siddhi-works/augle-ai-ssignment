"""Mixing datasets that label different classes: unlabelled classes must not
become background, through augmentation and in the loss."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import CocoDetectionDataset  # noqa: E402
from train import detection_loss, encode_targets  # noqa: E402

CATS = [{"id": 1, "name": "person"}, {"id": 2, "name": "hard hat"}, {"id": 3, "name": "safety vest"}]


def octagon(x, y, w, h):
    cx, cy = x + w / 2, y + h / 2
    pts = []
    for k in range(8):
        a = k * np.pi / 4
        pts += [cx + w / 2 * np.cos(a), cy + h / 2 * np.sin(a)]
    return [pts]


def make(tmp_path):
    images, anns = [], []
    for i, labeled in enumerate((["hard hat"], None, ["person"]), start=1):
        name = f"img{i}.jpg"
        cv2.imwrite(str(tmp_path / name), np.random.default_rng(i).integers(0, 255, (200, 300, 3), np.uint8))
        info = {"id": i, "file_name": name, "width": 300, "height": 200}
        if labeled is not None:
            info["labeled"] = labeled
        images.append(info)
    def ann(k, image, cid, box, outline=False, ignore=False):
        x, y, w, h = box
        seg = octagon(*box) if outline else [[x, y, x + w, y, x + w, y + h, x, y + h]]
        a = {"id": k, "image_id": image, "category_id": cid, "bbox": box, "area": w * h, "iscrowd": 0, "segmentation": seg}
        if ignore:
            a["ignore"] = 1
        return a
    anns += [ann(1, 1, 2, [100, 20, 30, 20]),                      # hat-only image: a hat
             ann(2, 2, 1, [50, 40, 60, 140], outline=True),         # fully labelled image: person, hat, vest
             ann(3, 2, 2, [65, 40, 30, 20]), ann(4, 2, 3, [55, 80, 50, 50]),
             ann(5, 2, 3, [200, 50, 40, 40], ignore=True),          # an explicit "unsure vest" area
             ann(6, 3, 1, [150, 30, 60, 150], outline=True)]        # person-only image (copy-paste donor)
    path = tmp_path / "mix.json"
    path.write_text(json.dumps({"images": images, "annotations": anns, "categories": CATS}))
    return path


def test_unlabelled_classes_become_whole_photo_ignore_areas(tmp_path):
    data = CocoDetectionDataset(make(tmp_path), tmp_path, size=256)
    _, t = data[0]  # hat-only image
    assert t["labels"].tolist() == [1]  # only the hat is a real object
    assert sorted(t["ignore_labels"].tolist()) == [0, 2]  # person and vest are unknown here
    for x1, y1, x2, y2 in t["ignore_boxes"].tolist():
        assert x2 - x1 > 250 and y2 - y1 > 160  # the whole letterboxed photo (256 x 171)
    _, t = data[1]  # fully labelled image without a "labeled" field: nothing ignored but the explicit area
    assert sorted(t["labels"].tolist()) == [0, 1, 2]
    assert t["ignore_labels"].tolist() == [2]


def test_ignore_areas_stay_in_their_mosaic_tile(tmp_path):
    torch.manual_seed(0)
    data = CocoDetectionDataset(make(tmp_path), tmp_path, size=256, augment=True, mosaic=1.0)
    for k in range(6):
        _, t = data[k % 3]
        for x1, y1, x2, y2 in t["ignore_boxes"].tolist():
            assert x2 - x1 <= 130 and y2 - y1 <= 130  # a tile is 128 px; a whole-canvas box would be a bug


def test_copy_paste_never_carries_ignore_areas(tmp_path):
    data = CocoDetectionDataset(make(tmp_path), tmp_path, size=256)
    canvas = np.zeros((256, 256, 3), np.uint8)
    rng = np.random.default_rng(1)
    for _ in range(10):
        _, _, labels, _ = data._paste_people(canvas, [], [], [], rng)
        assert all(c > 0 for c in labels)  # donor 3 has ignore areas for hat and vest; they must stay behind


def test_loss_gives_no_background_penalty_inside_ignore_areas():
    grid = 16
    target = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}
    ignored = dict(target, ignore_boxes=torch.tensor([[0.0, 0.0, 64.0, 64.0]]), ignore_labels=torch.tensor([2]))
    out = {"heatmap": torch.zeros(1, 3, grid, grid), "size": torch.zeros(1, 2, grid, grid), "offset": torch.zeros(1, 2, grid, grid)}
    out["heatmap"][0, 2] = 3.0  # confident "vest" everywhere
    plain = detection_loss(out, encode_targets([target], 3, grid, "cpu"))[1]["heatmap"]
    masked = detection_loss(out, encode_targets([ignored], 3, grid, "cpu"))[1]["heatmap"]
    # vest p = 0.95 costs about 2.75 per cell, person and hat (p = 0.5) about 0.17 each: masked is about 0.11 of plain
    assert masked < 0.2 * plain
    whole = dict(target, ignore_boxes=torch.tensor([[0.0, 0.0, 64.0, 64.0]] * 1), ignore_labels=torch.tensor([2]))
    enc = encode_targets([whole], 3, grid, "cpu")
    assert enc["ignore"][0, 2].sum() == grid * grid and enc["ignore"][0, :2].sum() == 0
