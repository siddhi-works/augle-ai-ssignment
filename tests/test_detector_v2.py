"""Version 2 of the own detector: targets, loss, starting weights and the photos it learns from."""
import json
import random

import cv2
import numpy as np
import pytest
import torch

from detector_v2 import STRIDE, DetectorV2, decode_v2, encode, loss_v2, start_from
from finetune_v2 import PPEPhotos, predict

SMALL = dict(channels=(8, 8, 16, 16, 16), depths=(1, 1, 1, 1), neck=(8, 16, 16))


def perfect(boxes, labels, size=128, classes=3):
    """The outputs of a detector that learnt its targets exactly."""
    cells = size // STRIDE
    heat, (b, c, y, x), wanted, _ = encode(boxes, labels, torch.zeros(len(boxes), dtype=torch.long), 1, classes, classes, cells, cells)
    sides = torch.ones(1, classes, 4, cells, cells)
    px, py = (x + 0.5) * STRIDE, (y + 0.5) * STRIDE
    sides[b, c, :, y, x] = torch.stack([px - wanted[:, 0], py - wanted[:, 1], wanted[:, 2] - px, wanted[:, 3] - py], 1)
    return {"heatmap": torch.logit(heat.clamp(1e-4, 1 - 1e-4)), "box": sides.flatten(1, 2)}


def test_person_and_vest_with_the_same_centre_keep_their_own_boxes():
    boxes = torch.tensor([[20.0, 10, 80, 120], [28.0, 40, 72, 90], [40.0, 10, 60, 24]])
    found, scores, labels = decode_v2(perfect(boxes, torch.tensor([0, 2, 1])), threshold=0.5)[0]
    assert sorted(labels.tolist()) == [0, 1, 2]
    for box, label in zip(boxes, (0, 2, 1)):
        assert torch.allclose(found[labels == label][0], box, atol=1e-3)


def test_one_output_sees_the_whole_photo():
    model = DetectorV2(3).eval()
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            torch.nn.init.ones_(layer.weight)  # new residual blocks are switched off
    x = torch.randn(1, 3, 512, 512, requires_grad=True)
    model.context(torch.nn.Sequential(model.stem, *model.stages)(x))[0, :, 8, 8].sum().backward()
    rows = x.grad.abs().sum((0, 1, 3)).nonzero()
    assert rows.max() - rows.min() > 500


def test_an_unknown_class_gets_no_penalty():
    torch.manual_seed(0)
    model = DetectorV2(3, **SMALL)
    out = model(torch.randn(2, 3, 64, 64))
    out["heatmap"].retain_grad()
    unknown = torch.zeros(2, 3, 1, 1)
    unknown[1, 1] = 1
    loss_v2(out, torch.tensor([[8.0, 8, 40, 56]]), torch.tensor([0]), torch.tensor([0]), unknown)[0].backward()
    gradient = out["heatmap"].grad.abs().sum((2, 3))
    assert gradient[1, 1] == 0 and (gradient.flatten()[[0, 1, 2, 3, 5]] > 0).all()


def test_only_person_starts_from_the_old_outputs():
    old, new = DetectorV2(80, 1, **SMALL), DetectorV2(3, **SMALL)
    torch.nn.init.normal_(old.heatmap[2].weight)
    before = new.heatmap[2].weight[1].clone()
    copied, total = start_from(new, old.state_dict(), [0, None, None])
    assert copied == total
    assert torch.equal(new.heatmap[2].weight[0], old.heatmap[2].weight[0]) and torch.equal(new.heatmap[2].weight[1], before)
    assert torch.equal(new.box[2].weight[:4], old.box[2].weight) and torch.equal(new.stem[0].weight, old.stem[0].weight)


@pytest.fixture
def one_photo(tmp_path):
    image = np.zeros((1500, 2100, 3), np.uint8)
    image[450:1050, 600:900] = 255
    cv2.imwrite(str(tmp_path / "a.png"), image)
    return tmp_path, {"images": [{"id": 7, "file_name": "a.png", "width": 2100, "height": 1500, "labeled": ["person"]}],
                      "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "hard hat"}],
                      "annotations": [{"image_id": 7, "category_id": 1, "bbox": [600, 450, 300, 600]}]}


def test_boxes_follow_the_photo_when_it_is_moved_mirrored_and_scaled(one_photo):
    folder, coco = one_photo
    data = PPEPhotos(coco, {"a.png"}, folder, 320, True)
    assert data.unknown(torch.tensor([0])).flatten().tolist() == [0, 1]
    random.seed(1)
    seen = 0
    for _ in range(40):
        image, boxes, labels, _ = data[0]
        if len(boxes):
            bright = (image.float().mean(2) > 150).nonzero()  # the grey border is 114
            if len(bright):
                seen += 1
                assert np.allclose(boxes[0], [bright[:, 1].min(), bright[:, 0].min(), bright[:, 1].max() + 1, bright[:, 0].max() + 1], atol=1.1)
    assert seen > 20


def test_predictions_come_back_in_photo_pixels(one_photo):
    folder, coco = one_photo

    class Known(torch.nn.Module):
        def forward(self, x):  # the box of the fixture at size 320
            scale = 320 / 2100
            return perfect(torch.tensor([[600.0, 450, 900, 1050]]) * scale, torch.tensor([0]), 320, 2)
    rows = predict(Known(), coco, folder, 320, torch.device("cpu"), workers=0, threshold=0.5)
    assert [r["category_id"] for r in rows] == [1] and rows[0]["image_id"] == 7
    assert np.allclose(rows[0]["bbox"], [600, 450, 300, 600], atol=0.1)
    json.dumps(rows)
