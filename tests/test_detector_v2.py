"""Version 2 of the own detector: targets, loss, starting weights and the photos it learns from."""
import json
import random

import cv2
import numpy as np
import pytest
import torch

from detector_v2 import STRIDE, DetectorV2, decode_v2, encode, loss_v2, start_from, places
from finetune_v2 import CarefulPhotos, PPEPhotos, draw_more, predict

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


def test_a_place_nobody_can_judge_costs_nothing():
    mask = places(torch.tensor([[8.0, 16, 24, 40]]), torch.tensor([1]), torch.tensor([0]), 2, 3, 16, 16)
    assert mask.sum() == 4 * 6 and mask[0, 1, 4:10, 2:6].all()
    out = {"heatmap": torch.full((2, 3, 16, 16), -4.0), "box": torch.ones(2, 12, 16, 16)}
    out["heatmap"][0, 1, 5, 3] = 5.0  # a sure find there
    nothing = torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
    assert loss_v2(out, *nothing, mask)[0] < 0.2 * loss_v2(out, *nothing)[0]


ALL = ("tiny", "rests", "doubtful")


def careful(one_photo, more=(), size=320, ignore=ALL, **options):
    folder, coco = one_photo
    return CarefulPhotos({**coco, "annotations": [*coco["annotations"], *more]}, {"a.png"}, folder, size, ignore, **options)


def test_unlabelled_classes_and_doubtful_boxes_become_places(one_photo):
    data = careful(one_photo, [{"image_id": 7, "category_id": 1, "bbox": [0, 0, 2100, 1500], "ignore": 1}])
    random.seed(0)
    _, boxes, labels, _ = data[0]  # the photo stays, PPEPhotos would drop it
    assert -2 in labels and boxes[labels == -2].tolist() == [[0, 0, 320, 320]]  # hats are not labelled in this photo
    assert -1 in labels
    assert not len(PPEPhotos({**one_photo[1], "annotations": [{"image_id": 7, "category_id": 1, "bbox": [0, 0, 9, 9], "ignore": 1}]}, {"a.png"}, one_photo[0], 320, True))


def test_tiny_and_cut_people_are_places_not_background(one_photo):
    data = careful(one_photo, [{"image_id": 7, "category_id": 1, "bbox": [1500, 200, 40, 120]}])  # 3 to 11 px wide at 320
    random.seed(3)
    for _ in range(60):
        _, boxes, labels, _ = data[0]
        for b, c in zip(boxes, labels):
            if c == 0:
                assert min(b[2] - b[0], b[3] - b[1]) > 3 and (b[3] - b[1] > 25 or b[2] - b[0] >= 9.9 or b[2] in (0, 320) or b[0] in (0, 320))
    assert (labels == -1).any() or (labels == 0).any()


def test_boxes_fit_in_pictures_of_four_photos(one_photo):
    data, seen = careful(one_photo, mosaic=1.0, weights=[1.0]), 0
    random.seed(5)
    for _ in range(30):
        image, boxes, labels, _ = data[0]
        assert image.shape == (320, 320, 3) and (labels == -2).sum() == 4  # the unlabelled class of each of the four
        for x1, y1, x2, y2 in boxes[labels == 0].round().int().tolist():
            seen += 1
            assert (image[y1 + 2:y2 - 2, x1 + 2:x2 - 2].float().mean(2) > 150).float().mean() > 0.97
    assert seen > 40
    data.progress.fill_(0.9)
    assert (data[0][2] == -2).sum() == 1  # whole photos at the end of the training


def test_without_any_change_the_training_pictures_stay_the_same(one_photo):
    folder, coco = one_photo
    coco["annotations"].append({"image_id": 7, "category_id": 1, "bbox": [1500, 200, 40, 120]})
    plain, new = PPEPhotos(coco, {"a.png"}, folder, 320, True), careful(one_photo, ignore=())
    for seed in range(30):
        random.seed(seed)
        image, boxes, labels, _ = plain[0]
        random.seed(seed)
        same, more, marks, _ = new[0]
        assert torch.equal(image, same) and torch.equal(boxes, more[marks >= 0]) and torch.equal(labels, marks[marks >= 0])
        assert marks[marks < 0].tolist() == [-2]  # the hats, not labelled in this photo


def test_a_judged_garment_is_known_only_inside_its_box(one_photo):
    one_photo[1]["images"][0]["judged"] = {"box": [600, 450, 300, 600], "classes": [2]}
    data, inside = careful(one_photo, ignore=()), 0
    random.seed(2)
    for _ in range(40):
        image, boxes, labels, _ = data[0]
        mask = places(boxes[labels < 0], -labels[labels < 0] - 1, torch.zeros(int((labels < 0).sum()), dtype=torch.long), 1, 2, 80, 80)[0, 1]
        white = image.float().mean(2)[2::4, 2::4] > 150  # the judged box is the white one
        if (labels == 0).any():
            inside += 1
            grow = lambda m: torch.nn.functional.max_pool2d(m.float()[None], 3, 1, 1)[0] > 0  # one cell of tolerance at the edge
            assert not mask[~grow(~white)].any() and mask[~grow(white)].all()
        else:
            assert mask.all()
    assert inside > 20


def test_crowds_are_drawn_more_often_within_their_dataset(tmp_path):
    images = [{"id": k, "file_name": f"{k}.jpg", "width": 640, "height": 640, "dataset": d} for k, d in enumerate(["a", "a", "b", "carried"])]
    crowd = [(k, [x, 0, 100, 300]) for k in (0, 3) for x in (0, 40)] + [(1, [0, 0, 100, 300]), (1, [300, 0, 100, 300]), (2, [0, 0, 9, 30])]
    coco = {"images": images, "categories": [{"id": 1, "name": "person"}], "annotations": [{"image_id": k, "category_id": 1, "bbox": b} for k, b in crowd]}
    data = PPEPhotos(coco, {i["file_name"] for i in images}, tmp_path, 640, True)
    assert np.allclose(draw_more(np.full(4, 0.25), data, crowds=3), [0.375, 0.125, 0.25, 0.25])
    assert np.array_equal(draw_more(np.full(4, 0.25), data), np.full(4, 0.25))
    data.images[1]["judged"] = {}
    assert np.allclose(draw_more(np.full(4, 0.25), data, judged=3), [0.125, 0.375, 0.25, 0.25])
    data.images[0]["judged"] = data.images[1].pop("judged")  # a crowd and a judged garment on one photo
    assert np.allclose(draw_more(np.full(4, 0.25), data, crowds=3, judged=3), [0.375, 0.125, 0.25, 0.25])
