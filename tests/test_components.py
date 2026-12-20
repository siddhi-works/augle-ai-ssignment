"""Scraper helpers, data loading, training pieces, TTA and tools.

Everything runs offline on small synthetic inputs: no downloads, GPU or API key.
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import collect_and_annotate as collect  # noqa: E402
import dataset  # noqa: E402
import label_tool  # noqa: E402
from dataset import (  # noqa: E402
    CocoDetectionDataset,
    build_loader,
    color_jitter,
    denormalize,
    normalize,
)
from eval_tta import fuse  # noqa: E402
from llm_auditor import MAX_TOOL_ROUNDS, DatasetTools, ask, load_dotenv  # noqa: E402
from train import (  # noqa: E402
    CenterDetector,
    EarlyStopping,
    ModelEMA,
    decode,
    map_at_50,
    train_one_epoch,
    warmup_cosine,
)

NAMES = ["person", "hard hat", "safety vest"]


def small_coco(folder, count=2, size=64):
    """A tiny dataset on disk with one square object per image."""
    images, annotations = [], []
    for i in range(1, count + 1):
        cv2.imwrite(str(folder / f"{i}.png"),
                    np.full((size, size, 3), 40 * i, np.uint8))
        images.append({"id": i, "file_name": f"{i}.png",
                       "width": size, "height": size})
        annotations.append({
            "id": i, "image_id": i, "category_id": 2, "iscrowd": 0,
            "bbox": [8, 8, 32, 32], "area": 1024,
            "segmentation": [[8, 8, 40, 8, 40, 40, 8, 40]]})
    coco = {"images": images, "annotations": annotations,
            "categories": [{"id": i + 1, "name": n}
                           for i, n in enumerate(NAMES)]}
    path = folder / "coco.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    return path, coco


# ------------------------------------------------------------------- collection
def test_difference_hash_finds_near_duplicates_only():
    rng = np.random.default_rng(0)
    first = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    second = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    brighter = cv2.convertScaleAbs(first, alpha=1.0, beta=3)
    seen = [collect.difference_hash(first)]
    assert collect.is_duplicate(collect.difference_hash(brighter), seen)
    assert not collect.is_duplicate(collect.difference_hash(second), seen)


@pytest.mark.parametrize("name, allowed", [
    ("CC BY-SA 4.0", True), ("CC0", True), ("Public domain", True),
    ("All rights reserved", False), ("", False),
])
def test_only_open_licences_are_accepted(name, allowed):
    assert collect.is_open_license(name) is allowed


def test_rate_limit_is_retried(monkeypatch):
    waits = []
    monkeypatch.setattr(collect.time, "sleep", waits.append)
    replies = iter([SimpleNamespace(status=429, headers={"retry-after": "7"}),
                    SimpleNamespace(status=200, headers={})])
    response = collect.polite_get(lambda url: next(replies), "u", delay=1)
    assert response.status == 200
    assert 7 in waits


def test_licence_ids_are_reused():
    coco = {"licenses": []}
    assert collect.license_id(coco, "CC0") == 1
    assert collect.license_id(coco, "CC BY 4.0") == 2
    assert collect.license_id(coco, "CC0") == 1


@pytest.mark.parametrize("change, message", [
    (lambda c: c["annotations"][1].update(id=1), "duplicate annotation ids"),
    (lambda c: c["annotations"][0].update(image_id=99), "dangling reference"),
])
def test_validation_rejects_broken_files(tmp_path, change, message):
    path, coco = small_coco(tmp_path)
    change(coco)
    path.write_text(json.dumps(coco), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        collect.validate(path)


# ----------------------------------------------------------------- data loading
def test_loader_returns_images_and_targets(tmp_path):
    path, _ = small_coco(tmp_path)
    data = CocoDetectionDataset(path, tmp_path, size=64)
    images, targets = next(iter(build_loader(data, batch_size=2)))
    assert images.shape == (2, 3, 64, 64)
    assert targets[0]["labels"].tolist() == [1]  # category 2 -> index 1
    assert targets[0]["boxes"].tolist() == [[8, 8, 40, 40]]
    assert targets[0]["masks"].shape == (1, 64, 64)


def test_augmentation_repeats_with_the_same_seed(tmp_path):
    path, _ = small_coco(tmp_path)
    data = CocoDetectionDataset(path, tmp_path, size=64, augment=True)
    torch.manual_seed(5)
    first = data[0][0]
    torch.manual_seed(5)
    assert torch.equal(first, data[0][0])


def test_colour_changes_keep_shape_and_normalising_is_reversible():
    image = np.random.default_rng(1).integers(
        0, 256, (16, 16, 3), dtype=np.uint8)
    jittered = color_jitter(image, np.random.default_rng(2))
    assert jittered.shape == image.shape and jittered.dtype == np.uint8
    assert np.abs(denormalize(normalize(image)).astype(int) - image).max() <= 1


# ------------------------------------------------------------- model, training
def test_model_outputs_are_at_stride_four():
    outputs = CenterDetector(3).eval()(torch.zeros(1, 3, 64, 64))
    assert outputs["heatmap"].shape == (1, 3, 16, 16)
    assert outputs["size"].shape == outputs["offset"].shape == (1, 2, 16, 16)


def test_training_steps_reduce_the_loss():
    torch.manual_seed(0)
    model = CenterDetector(3)
    batch = [(torch.randn(2, 3, 64, 64), [
        {"boxes": torch.tensor([[8.0, 8, 40, 40]]),
         "labels": torch.tensor([1])}] * 2)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler(enabled=False)
    losses = [train_one_epoch(model, batch, optimizer, scheduler, scaler,
                              None, 3, torch.device("cpu"))
              for _ in range(8)]
    assert losses[-1] < losses[0]


def test_learning_rate_warms_up_then_decays():
    factor = warmup_cosine(total_steps=100, warmup_steps=10)
    assert factor(0) == pytest.approx(0.1)
    assert factor(9) == pytest.approx(1.0)
    assert factor(100) == pytest.approx(0.02)
    assert factor(30) > factor(70)


def test_early_stopping_waits_for_patience_and_minimum_epochs():
    stopper = EarlyStopping(patience=2, min_epochs=5)
    assert stopper.step(0.5)
    for _ in range(3):
        assert not stopper.step(0.5)
    assert not stopper.should_stop  # only 4 epochs so far
    stopper.step(0.4)
    assert stopper.should_stop


def test_ema_moves_towards_the_new_weights():
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    ema = ModelEMA(model)
    torch.nn.init.ones_(model.weight)
    ema.update(model)
    assert 0 < ema.model.weight.item() <= 1


def test_map_is_one_for_perfect_and_zero_for_no_detections():
    truth = [{"boxes": torch.tensor([[0.0, 0, 50, 50]]),
              "labels": torch.tensor([0])}]
    perfect = [(truth[0]["boxes"], torch.tensor([0.9]), torch.tensor([0]))]
    nothing = [(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0).long())]
    assert map_at_50(truth, perfect, NAMES)[0] == pytest.approx(1.0)
    assert map_at_50(truth, nothing, NAMES)[0] == 0.0


def test_tta_merges_views_but_keeps_classes_apart():
    box = torch.tensor([[10.0, 10, 50, 50]])
    views = [(box, torch.tensor([0.8]), torch.tensor([0])),
             (box + 2, torch.tensor([0.6]), torch.tensor([0])),
             (box, torch.tensor([0.5]), torch.tensor([1]))]
    boxes, _, labels = fuse(views)
    assert sorted(labels.tolist()) == [0, 1]
    merged = boxes[labels == 0][0]
    assert 10 < merged[0] < 12  # score-weighted average of both views


# -------------------------------------------------------------- label checking
def test_hand_corrections_keep_masks_and_skip_bad_boxes(tmp_path, monkeypatch):
    _, coco = small_coco(tmp_path, count=1)
    monkeypatch.setattr(label_tool, "GOLD", tmp_path / "gold.json")
    gold = {**coco, "reviewed": []}
    original = gold["annotations"][0]["segmentation"]
    label_tool.save_image(
        "1.png", [[2, 8, 8, 40, 40], [1, 0, 0, 200, 20], [9, 1, 1, 9, 9]], gold)
    saved = json.loads((tmp_path / "gold.json").read_text())
    assert saved["reviewed"] == ["1.png"]
    assert len(saved["annotations"]) == 2          # unknown class ignored
    assert saved["annotations"][0]["segmentation"] == original
    assert saved["annotations"][1]["bbox"] == [0, 0, 64, 20]  # clipped


# --------------------------------------------------------------------- auditor
def test_image_tool_and_invalid_threshold(tmp_path):
    _, coco = small_coco(tmp_path)
    tools = DatasetTools(coco)
    assert len(tools.get_image_annotations(1)["annotations"]) == 1
    assert "error" in tools.call("get_image_annotations", {"image_id": 99})
    assert "error" in tools.call("find_small_boxes",
                                 {"max_area_fraction": 5})


def test_agent_stops_after_the_tool_limit(tmp_path):
    from google.genai import types

    _, coco = small_coco(tmp_path)
    call = types.FunctionCall(name="class_distribution", args={}, id="1")
    asked = []

    def generate(**_):
        asked.append(1)
        return SimpleNamespace(
            function_calls=[call],
            candidates=[SimpleNamespace(content=types.Content(
                role="model", parts=[types.Part(function_call=call)]))])

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    retriever = SimpleNamespace(search=lambda _: {})
    answer = ask(client, "m", "q", retriever, DatasetTools(coco),
                 lambda _: None)
    assert answer is None and len(asked) == MAX_TOOL_ROUNDS


def test_env_file_does_not_override_real_variables(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("DEMO_A=file\nDEMO_B='quoted'\n")
    monkeypatch.setenv("DEMO_A", "real")
    monkeypatch.delenv("DEMO_B", raising=False)
    load_dotenv(tmp_path / ".env")
    assert os.environ["DEMO_A"] == "real"
    assert os.environ["DEMO_B"] == "quoted"
    monkeypatch.delenv("DEMO_B")


def test_decode_removes_duplicate_boxes_of_one_object():
    heat = torch.full((1, 3, 16, 16), -10.0)
    heat[0, 0, 8, 6] = 4.0   # two peaks on the same large object
    heat[0, 0, 8, 9] = 3.0
    heat[0, 1, 8, 6] = 2.0   # another class at the same place stays
    outputs = {"heatmap": heat, "size": torch.full((1, 2, 16, 16), 12.0),
               "offset": torch.zeros(1, 2, 16, 16)}
    _, _, labels = decode(outputs, threshold=0.5)[0]
    assert sorted(labels.tolist()) == [0, 1]


def test_copy_paste_brings_equipment_and_keeps_boxes_on_masks(
        tmp_path, monkeypatch):
    # no random shift, so nothing leaves the canvas in this test
    monkeypatch.setattr(dataset, "random_params", lambda rng, size: {})
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((64, 64, 3), np.uint8))
    person = [10, 10, 30, 10, 34, 30, 30, 50, 10, 50, 8, 30]
    coco = {
        "images": [{"id": 1, "file_name": "a.png",
                    "width": 64, "height": 64}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
             "bbox": [8, 10, 26, 40], "area": 960, "segmentation": [person]},
            {"id": 2, "image_id": 1, "category_id": 2, "iscrowd": 0,
             "bbox": [14, 10, 12, 8], "area": 96,
             "segmentation": [[14, 10, 26, 10, 26, 18, 14, 18]]}],
        "categories": [{"id": i + 1, "name": n}
                       for i, n in enumerate(NAMES)]}
    path = tmp_path / "a.json"
    path.write_text(json.dumps(coco), encoding="utf-8")
    data = CocoDetectionDataset(path, tmp_path, size=64, augment=True,
                                copy_paste=1.0)
    assert data.donors == [0]
    empty = np.zeros((64, 64, 3), np.uint8)
    _, boxes, labels, masks = data._paste_people(
        empty, [], [], [], np.random.default_rng(3))
    assert sorted(set(labels)) == [1, 2]  # the hat travels with the person
    for box, mask in zip(boxes, masks):
        ys, xs = np.nonzero(mask)
        assert box == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def test_relative_size_loss_weighs_small_and_big_objects_alike():
    import torch
    from train import detection_loss

    def case(true_size, guess):
        heat = torch.full((1, 3, 8, 8), -10.0)
        enc = {"heatmap": torch.zeros(1, 3, 8, 8), "size": torch.zeros(1, 2, 8, 8),
               "offset": torch.zeros(1, 2, 8, 8), "mask": torch.zeros(1, 2, 8, 8)}
        enc["size"][0, :, 4, 4] = true_size
        enc["mask"][0, :, 4, 4] = 1
        size = torch.zeros(1, 2, 8, 8)
        size[0, :, 4, 4] = guess
        out = {"heatmap": heat, "size": size, "offset": torch.zeros(1, 2, 8, 8)}
        return {k: detection_loss(out, enc, size_loss=k)[1]["size"] for k in ("l1", "relative")}

    small, big = case(2.0, 2.4), case(40.0, 48.0)  # both 20% too big
    assert abs(small["relative"] - big["relative"]) < 1e-6
    assert big["l1"] > 10 * small["l1"]  # the old loss: the big object dominates
    assert case(10.0, 10.0)["relative"] == 0.0
