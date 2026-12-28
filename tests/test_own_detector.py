"""The demo shows the boxes of the evaluated model: same preparation of the photo, same decoding, its own cut-offs."""
import json
from pathlib import Path

import cv2
import pytest
import torch

import own_detector
from finetune_v2 import load, predict

WEIGHTS = Path("app/ppe_cnn_v2.pt")
SAMPLE = Path("app/samples/0014.jpg")


@pytest.mark.skipif(not WEIGHTS.exists(), reason="the weights of version 2 are not here")
def test_same_boxes_as_the_evaluated_path():
    detector = own_detector.OwnDetector(WEIGHTS)
    image = cv2.cvtColor(cv2.imread(str(SAMPLE)), cv2.COLOR_BGR2RGB)
    height, width = image.shape[:2]
    photo = {"images": [{"id": 1, "file_name": SAMPLE.name, "width": width, "height": height}], "annotations": [],
             "categories": [{"id": k + 1, "name": n} for k, n in enumerate(detector.classes)]}
    model, _, size = load(WEIGHTS)
    expected = [r for r in predict(model, photo, SAMPLE.parent, size, torch.device("cpu"), workers=0) if r["score"] > own_detector.LOWEST]
    found = detector.everything(image)
    assert len(found) == len(expected) > 3
    for a, b in zip(sorted(found, key=lambda d: -d["score"]), sorted(expected, key=lambda r: -r["score"])):
        x, y, w, h = b["bbox"]
        assert detector.classes[b["category_id"] - 1] == a["label"] and a["score"] == pytest.approx(b["score"], abs=1e-4)
        assert a["box"] == pytest.approx([x, y, x + w, y + h], abs=0.05)
    assert {d["label"] for d in detector(image)} == {"person", "hard hat", "safety vest"}
    assert len(detector(image, 0.3)) <= len(detector(image)) <= len(detector(image, -0.2))


def test_weights_without_cut_offs_stop(tmp_path):
    table = tmp_path / "table.json"
    table.write_text(json.dumps({}))
    with pytest.raises(ValueError, match="no cut-offs"):
        own_detector.OwnDetector(WEIGHTS, table)
