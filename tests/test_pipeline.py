"""Geometry, target, loss and auditor tests (no downloads or API key)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect_and_annotate import mask_to_annotation, validate  # noqa: E402
from dataset import (  # noqa: E402
    build_matrix,
    split_by_author,
    transform_annotations,
    warp_image,
)
from llm_auditor import DatasetTools, ask, build_documents  # noqa: E402
from train import (  # noqa: E402
    decode,
    detection_loss,
    encode_targets,
    frozen_split,
)

SIZE = 100
RECT = [10, 20, 50, 20, 50, 60, 10, 60]  # x 10..50, y 20..60


def transformed(matrix, polygon=RECT, **kwargs):
    ann = {"segmentation": [polygon], "category_id": 1}
    return transform_annotations(
        [ann], matrix, (SIZE, SIZE), SIZE, **kwargs)


@pytest.mark.parametrize("params, expected", [
    ({}, [10, 20, 50, 60]),
    ({"flip": True}, [50, 20, 90, 60]),
    ({"angle": 90}, [40, 10, 80, 50]),  # (x, y) -> (100 - y, x)
    ({"shift": (5, -5)}, [15, 15, 55, 55]),
])
def test_box_follows_transform(params, expected):
    matrix = build_matrix(SIZE, SIZE, SIZE, **params)
    boxes, labels, masks = transformed(matrix)
    assert boxes[0] == expected
    assert labels == [1]
    assert masks[0].sum() == 1600


@pytest.mark.parametrize("params", [{}, {"flip": True}, {"angle": 90}])
def test_image_and_mask_stay_aligned(params):
    """The warped pixels of an object must coincide with its warped mask."""
    image = np.zeros((SIZE, SIZE, 3), np.uint8)
    image[20:60, 10:50] = 255
    matrix = build_matrix(SIZE, SIZE, SIZE, **params)
    warped = warp_image(image, matrix, SIZE)
    _, _, masks = transformed(matrix)
    assert np.array_equal(warped[:, :, 0] > 127, masks[0].astype(bool))


def test_letterbox_scales_and_pads():
    matrix = build_matrix(200, 100, SIZE)
    point = matrix @ np.array([200, 100, 1])
    assert np.allclose(point[:2], [100, 75])


def test_cropped_object_is_clipped_or_dropped():
    half = build_matrix(SIZE, SIZE, SIZE, shift=(-30, 0))  # x -20..20
    boxes, _, _ = transformed(half)
    assert boxes[0] == [0, 20, 20, 60]
    gone = build_matrix(SIZE, SIZE, SIZE, shift=(-45, 0))  # 12.5% visible
    assert transformed(gone)[0] == []


def test_mask_to_annotation_roundtrip_and_validation(tmp_path):
    mask = np.zeros((SIZE, SIZE), bool)
    mask[20:60, 10:50] = True
    ann = mask_to_annotation(mask)
    assert ann["bbox"] == pytest.approx([10, 20, 40, 40], abs=1)
    coco = {
        "images": [{"id": 1, "file_name": "a.jpg",
                    "width": SIZE, "height": SIZE}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, **ann}],
        "categories": [{"id": 1, "name": "person"}],
    }
    path = tmp_path / "a.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    validate(path)
    coco["annotations"][0]["bbox"] = [90, 90, 40, 40]
    path.write_text(json.dumps(coco), encoding="utf-8")
    with pytest.raises(ValueError, match="outside image"):
        validate(path)


def test_split_keeps_authors_apart():
    images = [{"id": i, "author": f"a{i % 7}"} for i in range(70)]
    train, val = split_by_author(images)
    assert val and not set(train) & set(val)
    authors = {i["id"]: i["author"] for i in images}
    assert not {authors[i] for i in train} & {authors[i] for i in val}


def test_encode_then_decode_recovers_boxes():
    target = {"boxes": torch.tensor([[40.0, 80.0, 120.0, 200.0]]),
              "labels": torch.tensor([1])}
    encoded = encode_targets([target], 3, 64, "cpu")
    logits = torch.where(encoded["heatmap"] == 1, 10.0, -10.0)
    outputs = {"heatmap": logits, "size": encoded["size"],
               "offset": encoded["offset"]}
    boxes, _, labels = decode(outputs, threshold=0.5)[0]
    assert labels.tolist() == [1]
    assert torch.allclose(boxes, target["boxes"])
    loss, _ = detection_loss(outputs, encoded)
    assert torch.isfinite(loss) and loss < 0.1


def test_loss_is_finite_without_objects_and_with_huge_logits():
    empty = {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0).long()}
    encoded = encode_targets([empty], 3, 16, "cpu")
    outputs = {"heatmap": torch.full((1, 3, 16, 16), 100.0),
               "size": torch.zeros(1, 2, 16, 16),
               "offset": torch.zeros(1, 2, 16, 16)}
    loss, _ = detection_loss(outputs, encoded)
    assert torch.isfinite(loss)


COCO = {
    "images": [{"id": 1, "width": 100, "height": 100}],
    "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "hard hat"}],
    "annotations": [
        {"id": 1, "image_id": 1, "category_id": 1,
         "bbox": [0, 0, 50, 50], "area": 2500},
        {"id": 2, "image_id": 1, "category_id": 1,
         "bbox": [0, 0, 40, 40], "area": 1600},
        {"id": 3, "image_id": 1, "category_id": 2,
         "bbox": [0, 0, 5, 5], "area": 25},
    ],
}


def test_tools_compute_and_reject_bad_arguments():
    tools = DatasetTools(COCO)
    assert tools.find_small_boxes(0.01)["small_boxes"] == 1
    assert tools.class_distribution()["imbalance_ratio_max_over_min"] == 2
    assert "error" in tools.call("find_small_boxes", {"category": "dog"})
    assert "error" in tools.call("get_image_annotations", {})
    assert "error" in tools.call("__init__", {"coco": {}})
    assert "image-1" in build_documents(COCO, [])


def test_agent_loop_executes_tool_calls():
    """A scripted fake model checks the loop without calling any API."""
    from google.genai import types

    call = types.FunctionCall(name="class_distribution", args={}, id="1")
    replies = iter([
        SimpleNamespace(
            function_calls=[call],
            candidates=[SimpleNamespace(content=types.Content(
                role="model", parts=[types.Part(function_call=call)]))]),
        SimpleNamespace(function_calls=None, text="done",
                        model_version="fake"),
    ])
    client = SimpleNamespace(models=SimpleNamespace(
        generate_content=lambda **_: next(replies)))
    retriever = SimpleNamespace(search=lambda _: {"c": "text"})
    log = []
    assert ask(client, "m", "q", retriever, DatasetTools(COCO), log.append) \
        == "done"
    assert any("class_distribution" in entry for entry in log)


def test_mosaic_places_boxes_on_their_masks(tmp_path):
    import cv2

    from dataset import CocoDetectionDataset

    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((SIZE, SIZE, 3), np.uint8))
    coco = {
        "images": [{"id": 1, "file_name": "a.png",
                    "width": SIZE, "height": SIZE}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                         "segmentation": [RECT], "area": 1600, "iscrowd": 0}],
        "categories": [{"id": 1, "name": "person"}],
    }
    path = tmp_path / "a.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    torch.manual_seed(0)
    data = CocoDetectionDataset(path, tmp_path, size=128, augment=True,
                                mosaic=1.0)
    image, target = data[0]
    assert image.shape == (3, 128, 128)
    assert len(target["boxes"]) > 1
    for box, mask in zip(target["boxes"].tolist(), target["masks"].numpy()):
        ys, xs = np.nonzero(mask)
        assert box == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        # an instance never crosses its tile border
        assert (box[0] < 64) == (box[2] <= 64)
        assert (box[1] < 64) == (box[3] <= 64)


def test_frozen_split_keeps_new_photos_of_val_authors_out(tmp_path):
    path = tmp_path / "val.json"
    path.write_text('["a.jpg"]', encoding="utf-8")
    images = [{"id": 1, "file_name": "a.jpg", "author": "x"},
              {"id": 2, "file_name": "b.jpg", "author": "x"},
              {"id": 3, "file_name": "c.jpg", "author": "y"}]
    assert frozen_split(images, path, 42) == ([3], [1])
