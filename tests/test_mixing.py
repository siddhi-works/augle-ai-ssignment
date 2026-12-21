"""Mixing datasets that label different classes: unlabelled classes must not
become background, through augmentation and in the loss."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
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


def test_converter_shrinks_big_photos_and_keeps_class_ignore(tmp_path):
    from prepare_public import IGNORE, Writer, yolo_boxes
    big = cv2.imencode(".jpg", np.zeros((3000, 4000, 3), np.uint8))[1].tobytes()
    text = "0 0.5 0.5 0.2 0.6\n15 0.25 0.25 0.1 0.1\n12 0.5 0.1 0.05 0.05\n"
    mapping = {"0": "person", "15": IGNORE + ":safety vest"}
    w = Writer(tmp_path, "t")
    w.add("train", "a.jpg", big, lambda wd, ht: yolo_boxes(text, wd, ht, mapping), ["person", "safety vest"], max_side=1280)
    image, anns = w.splits["train"]["images"][0], w.splits["train"]["annotations"]
    assert (image["width"], image["height"]) == (1280, 960)
    assert cv2.imread(str(tmp_path / "images" / image["file_name"])).shape[:2] == (960, 1280)
    assert len(anns) == 2  # class 12 is not mapped
    assert anns[0]["category_id"] == 1 and np.allclose(anns[0]["bbox"], [512, 192, 256, 576])
    assert anns[1]["category_id"] == 3 and anns[1]["ignore"] == 1  # "don't know" for vests only
    # 5120 px decodes at 1/4 to exactly 1280: no resize needed, but the file must still be the small one
    exact = cv2.imencode(".jpg", np.zeros((3840, 5120, 3), np.uint8))[1].tobytes()
    w.add("train", "b.jpg", exact, [], ["person"], max_side=1280)
    image = w.splits["train"]["images"][1]
    assert (image["width"], image["height"]) == (1280, 960)
    assert cv2.imread(str(tmp_path / "images" / image["file_name"])).shape[:2] == (960, 1280)


def test_mix_shares_hold_for_the_sampler_and_mosaic_tiles():
    from train import mix_weights, parse_mix
    images = [{"dataset": "own"}] * 10 + [{"dataset": "sh17"}] * 990 + [{"dataset": "chv"}] * 100
    shares = parse_mix("own=1, sh17=2, chv=1")
    assert shares == {"own": 0.25, "sh17": 0.5, "chv": 0.25}
    weights = mix_weights(images, shares)
    assert abs(weights.sum() - 1) < 1e-9
    draws = np.random.default_rng(0).choice(len(images), 20000, p=weights)
    share_own = np.mean(draws < 10)
    assert 0.23 < share_own < 0.27  # 10 photos out of 1100 still get a quarter of the draws
    with pytest.raises(ValueError):
        mix_weights(images, parse_mix("own=1,sh17=1"))  # chv has no share: refuse instead of dropping it
    with pytest.raises(ValueError):
        mix_weights(images, parse_mix("own=1,sh17=1,chv=1,sfchd=1"))  # sfchd has no photos here


def test_mosaic_partners_follow_pick_weights(tmp_path):
    data = CocoDetectionDataset(make(tmp_path), tmp_path, size=256, augment=True, mosaic=1.0)
    data.pick_weights = np.array([0.0, 0.0, 1.0])
    used, render = [], data._render
    data._render = lambda source, *a, **k: used.append(source) or render(source, *a, **k)
    for _ in range(5):
        data[0]
    assert used[0::4] == [0] * 5 and set(used) - {0} == {2}  # tile 1 is the drawn photo, the rest follow the weights


def test_detection_files_are_scored_in_the_same_frame_as_truth(tmp_path):
    from analysis.compare_models import average_precision, model_detections, photo_matches
    path = make(tmp_path)
    data = CocoDetectionDataset(path, tmp_path, size=512)
    coco = json.loads(path.read_text())
    real = [a for a in coco["annotations"] if not a.get("ignore")]
    perfect = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9} for a in real]
    shifted = [dict(r, bbox=[r["bbox"][0] + r["bbox"][2], *r["bbox"][1:]]) for r in perfect]  # moved one width right
    (tmp_path / "perfect_x.json").write_text(json.dumps(perfect))
    (tmp_path / "shifted_x.json").write_text(json.dumps(shifted))
    truths = [data[k][1] for k in range(len(data))]
    photos = list(range(len(truths)))
    for name, expected in (("perfect", 1.0), ("shifted", 0.0)):
        dets = model_detections(str(tmp_path / (name + "_{set}.json")), "x", data)
        ap = average_precision([photo_matches(t, d) for t, d in zip(truths, dets)], photos)
        assert abs(ap - expected) < 1e-6, (name, ap)


def test_merged_set_counts_a_photo_labelled_only_for_classes_it_has(tmp_path):
    import zipfile
    from prepare_public import hf_ppe
    jpg = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
    (tmp_path / "hf_ppe").mkdir()
    with zipfile.ZipFile(tmp_path / "hf_ppe" / "hf_ppe.zip", "w") as z:
        for stem, text in (("vest", "1 0.5 0.5 0.2 0.4\n"), ("both", "1 0.5 0.5 0.2 0.4\n3 0.5 0.2 0.1 0.1\n"),
                           ("mask", "4 0.5 0.5 0.2 0.2\n"), ("empty", "")):
            z.writestr(f"train/images/{stem}.jpg", jpg)
            z.writestr(f"train/labels/{stem}.txt", text)
    hf_ppe(tmp_path, tmp_path / "out")
    coco = json.loads((tmp_path / "out" / "hfppe_train.json").read_text())
    labeled = sorted(tuple(i["labeled"]) for i in coco["images"])
    # only vests are used; "mask" and "empty" are skipped; nothing is said about hats or people
    assert labeled == [("safety vest",), ("safety vest",)]
    assert {a["category_id"] for a in coco["annotations"]} == {3}  # the hat box in "both" is not used


def test_relabel_keeps_agreement_adds_sure_teacher_boxes_and_ignores_the_rest():
    from relabel import cutoffs, relabel
    image = {"id": 1, "file_name": "a.jpg", "width": 400, "height": 300}
    dino = {"images": [image], "categories": CATS, "annotations": [
        {"id": 1, "image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20], "area": 210, "segmentation": [[1, 2, 3, 4, 5, 6]]},
        {"id": 2, "image_id": 1, "category_id": 2, "bbox": [200, 10, 20, 20]}]}   # teacher does not see this one
    teacher = [{"image_id": 1, "category_id": 2, "bbox": [11, 10, 20, 20], "score": 0.5},   # agrees with DINO
               {"image_id": 1, "category_id": 2, "bbox": [100, 100, 20, 20], "score": 0.95},  # DINO missed, teacher sure
               {"image_id": 1, "category_id": 2, "bbox": [300, 100, 20, 20], "score": 0.4},   # teacher unsure
               {"image_id": 1, "category_id": 2, "bbox": [300, 200, 20, 20], "score": 0.1}]   # below the floor: dropped
    new, counts = relabel(dino, teacher, dict.fromkeys((1, 2, 3), {"score": 0.9}))
    kept = sorted((a["source"], bool(a.get("ignore"))) for a in new["annotations"])
    assert kept == [("both", False), ("dino", True), ("teacher", False), ("teacher", True)]
    both = next(a for a in new["annotations"] if a["source"] == "both")
    assert both["segmentation"] == [[1, 2, 3, 4, 5, 6]] and both["area"] == 210  # the outline's area, not 400
    assert counts["hard hat"] == {"both": 1, "teacher added": 1, "ignore (teacher unsure)": 1, "ignore (DINO only)": 1}
    # cut-off: lowest score at which the boxes above still reach the wanted precision
    truth = {"images": [image], "annotations": [{"image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10]}]}
    dets = [{"image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10], "score": 0.8},
            {"image_id": 1, "category_id": 2, "bbox": [50, 50, 10, 10], "score": 0.5}]
    assert cutoffs(truth, dets, support=1)[2]["score"] == 0.8   # adding the 0.5 box drops precision to 0.5
    assert cutoffs(truth, dets, support=1)[1] is None           # no person boxes: add nothing
    assert cutoffs(truth, dets)[2] is None                      # one box is no evidence for 90%
    tied = [dict(d, score=0.8) for d in dets]
    assert cutoffs(truth, tied, support=1)[2] is None           # equal scores are judged together: 1 of 2 right
    # nothing sure (None): a teacher-only box is never added; a weak hard-hat agreement is only "don't know"
    weak = [dict(teacher[0], score=0.45), teacher[1]]
    new, _ = relabel(dino, weak, dict.fromkeys((1, 2, 3)))
    assert all(a.get("ignore") for a in new["annotations"])


def test_boxes_of_classes_a_source_does_not_label_are_dropped(tmp_path):
    path = make(tmp_path)
    coco = json.loads(path.read_text())
    coco["annotations"].append({"id": 99, "image_id": 3, "category_id": 2, "bbox": [10, 10, 20, 20], "area": 400,
                                "iscrowd": 0, "segmentation": [[10, 10, 30, 10, 30, 30, 10, 30]]})
    path.write_text(json.dumps(coco))  # image 3 labels people only: its "hat" box means something else
    _, t = CocoDetectionDataset(path, tmp_path, size=256)[2]
    assert t["labels"].tolist() == [0] and sorted(t["ignore_labels"].tolist()) == [1, 2]


def test_relabel_handles_teacher_near_copies():
    from relabel import cutoffs, relabel
    image = {"id": 1, "file_name": "a.jpg", "width": 400, "height": 300}
    truth = {"images": [image], "annotations": [{"image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20]}]}
    dets = [{"image_id": 1, "category_id": 2, "bbox": [12, 10, 20, 20], "score": 0.9},   # right, a bit off
            {"image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20], "score": 0.35}]  # exact near-copy, low score
    assert cutoffs(truth, dets, support=1)[2]["score"] == 0.9  # the 0.9 box is right; the copy must not steal its match
    dino = {"images": [image], "categories": CATS, "annotations": [
        {"id": 1, "image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20]}]}
    new, counts = relabel(dino, dets, dict.fromkeys((1, 2, 3), {"score": 0.5}))
    assert counts["hard hat"]["both"] == 1 and counts["hard hat"]["teacher added"] == 0  # one hat, not two
    assert len(new["annotations"]) == 1


def test_teacher_boxes_stay_inside_and_relabelled_file_can_be_trained_on(tmp_path):
    from collect_and_annotate import validate
    from relabel import relabel, swap_own_labels
    from teacher import predict

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:  # one box over the edge, one completely outside
        def __call__(self, images, return_tensors):
            return Inputs(pixel_values=torch.zeros(len(images), 3, 8, 8))

        def post_process_object_detection(self, outputs, threshold, target_sizes):
            return [{"scores": torch.tensor([0.9, 0.8]), "labels": torch.tensor([1, 1]),
                     "boxes": torch.tensor([[-20.0, 150.0, 60.0, 230.0], [310.0, 10.0, 340.0, 40.0]])} for _ in target_sizes]

    class Model:
        def eval(self):
            return self

        def __call__(self, pixel_values):
            return None

    cv2.imwrite(str(tmp_path / "a.jpg"), np.zeros((200, 300, 3), np.uint8))
    photo = {"id": 7, "file_name": "a.jpg", "width": 300, "height": 200}
    own = {"images": [photo], "annotations": [], "categories": CATS}
    found = predict(Model(), Processor(), own, tmp_path, torch.device("cpu"))
    assert [d["bbox"] for d in found] == [[0.0, 150.0, 60.0, 50.0]]
    new, _ = relabel(own, found, dict.fromkeys((1, 2, 3), {"score": 0.5}))
    mixed = {"images": [dict(photo, id=1, dataset="own")], "annotations": [], "categories": CATS}
    path = tmp_path / "relabelled.json"
    path.write_text(json.dumps(swap_own_labels(mixed, new)))
    validate(path)  # the check train.py runs first
    assert json.loads(path.read_text())["annotations"][0]["image_id"] == 1


def test_round2_uses_both_gpus_and_survives_a_failed_step(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    import round2
    monkeypatch.chdir(tmp_path)
    for name in ("data_ext", "data_mix"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "annotations.json").write_text("{}")
    calls = []

    def fake_run(cmd, log, env=None, tag="", stop_at=None):
        assert (stop_at is None) == (tag == "[compare] ")  # saving and comparing are never cut off
        calls.append((tag.strip("[] "), (env or {}).get("CUDA_VISIBLE_DEVICES"), Path(cmd[1]).name))
        if cmd[1] == "relabel.py":
            raise SystemExit("failed, see nothing.log")
        if cmd[1] == "train.py":
            (Path(cmd[cmd.index("--out") + 1]) / "best.pt").write_text("weights")

    monkeypatch.setattr(round2, "run", fake_run)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(sys, "argv", ["round2.py"])
    with pytest.raises(SystemExit) as end:
        round2.main()
    assert end.value.code == 1  # a failed step shows in the exit code
    gpu = {step: device for step, device, _ in calls}
    assert gpu["T"] == gpu["R"] == "0" and gpu["A"] == gpu["C"] == "1"
    assert "D" not in gpu  # R failed, so there is nothing for D to train on
    # after both lanes: A against C still runs, then the count of false hard hats
    assert calls[-2:] == [("compare", None, "compare_models.py"), ("compare", None, "false_hats.py")]
    import zipfile
    names = {Path(n).as_posix() for n in zipfile.ZipFile("round2_results.zip").namelist()}
    assert {"runs_A/best.pt", "runs_C/best.pt", "outputs/round2_steps.json"} <= names


def test_a_step_is_stopped_at_the_time_limit(tmp_path, monkeypatch):
    import time
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    from round1 import run
    start = time.time()
    with pytest.raises(SystemExit, match="time limit"):
        run([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "x.log", stop_at=start + 1)
    assert time.time() - start < 20
    run([sys.executable, "-c", "print('ok')"], tmp_path / "y.log", stop_at=time.time() + 60)  # ends in time: no error


def test_teacher_loss_survives_confident_scores_in_half_precision():
    """Same model, half-precision scores of 0.99999: the plain loss crashes, ours does not."""
    from transformers import RTDetrConfig, RTDetrForObjectDetection
    from transformers.models.rt_detr import RTDetrResNetConfig
    from teacher import loss_in_full_precision
    torch.manual_seed(0)
    backbone = RTDetrResNetConfig(embedding_size=16, hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1], layer_type="basic",
                                  out_features=["stage2", "stage3", "stage4"])
    config = RTDetrConfig(num_labels=3, backbone_config=backbone, encoder_in_channels=[32, 64, 128], d_model=32,
                          encoder_hidden_dim=32, decoder_in_channels=[32, 32, 32], decoder_layers=1, encoder_ffn_dim=32,
                          decoder_ffn_dim=32, num_queries=20, num_denoising=0, decoder_attention_heads=2, encoder_attention_heads=2)
    model = RTDetrForObjectDetection(config).train()

    def confident_half(module, inputs, output):  # what a well-trained teacher gives on a GPU
        return (output.float() * 0 + 12.0).half()

    heads = [m for n, m in model.named_modules() if "class_embed" in n and isinstance(m, torch.nn.Linear)]
    assert heads
    for head in heads:
        head.register_forward_hook(confident_half)
    labels = [{"class_labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])}]
    pixels = torch.rand(1, 3, 128, 128)
    with pytest.raises(ValueError, match="invalid numeric"):
        model(pixel_values=pixels, labels=labels)
    loss_in_full_precision(model, "cpu")
    loss = model(pixel_values=pixels, labels=labels).loss
    assert torch.isfinite(loss)
    loss.backward()


def test_only_hard_hats_stay_hard_hats():
    from analysis.false_hats import false_alarms
    from prepare_public import apply_helmet_review
    rows = json.loads((Path(__file__).resolve().parents[1] / "helmet_review.json").read_text())
    wrong = next(r for r in rows if r["verdict"] == "not a hard hat")
    unsure = next(r for r in rows if r["verdict"] == "unsure" and r["file_name"] != wrong["file_name"])
    coco = {"categories": CATS, "images": [{"id": 1, "file_name": wrong["file_name"]}, {"id": 2, "file_name": unsure["file_name"]}],
            "annotations": [{"image_id": 1, "category_id": 2, "bbox": wrong["bbox"]}, {"image_id": 1, "category_id": 1, "bbox": wrong["bbox"]},
                            {"image_id": 2, "category_id": 2, "bbox": unsure["bbox"]}, {"image_id": 2, "category_id": 2, "bbox": [900, 900, 50, 50]}]}
    new, counts = apply_helmet_review(coco)
    assert counts == {"removed": 1, "don't know": 1}
    assert [(a["category_id"], a.get("ignore", 0)) for a in new["annotations"]] == [(1, 0), (2, 1), (2, 0)]
    # a cap called a hard hat is a false alarm; a found hard hat is not
    truth = {"boxes": torch.tensor([[0.0, 0, 10, 10]]), "labels": torch.tensor([1]), "ignore_boxes": torch.zeros(0, 4), "ignore_labels": torch.zeros(0)}
    seen = (torch.tensor([[0.0, 0, 10, 10], [50, 50, 60, 60]]), torch.tensor([0.9, 0.8]), torch.tensor([1, 1]))
    assert false_alarms([seen], [truth], 1, 0.5) == (1, 1, 1)


def test_unclear_equipment_stays_protected_in_training(tmp_path):
    from dataset import transform_annotations
    box = [[0, 0, 100, 0, 100, 100, 0, 100]]
    shift = np.array([[1.0, 0, -95], [0, 1, 0], [0, 0, 1]])  # only a 5 px strip stays on the canvas
    kept = lambda cid: transform_annotations([{"category_id": cid, "area": 10000, "segmentation": box}], shift, (100, 100), 100)[1]
    assert kept(-2) == [-2] and kept(2) == []  # the unclear strip is still "don't know"; a real sliver is dropped
    # image 2: a person with an outline. Once an unclear hat overlaps them, they are no longer copied elsewhere
    path = make(tmp_path)
    coco = json.loads(path.read_text())
    before = CocoDetectionDataset(path, tmp_path, size=256)
    person = before._people_to_paste(before.annotations[2])
    assert len(person) == 1
    coco["annotations"].append({"id": 98, "image_id": 2, "category_id": 2, "bbox": [60, 35, 20, 20], "area": 400, "iscrowd": 0,
                                "ignore": 1, "segmentation": [[60, 35, 80, 35, 80, 55, 60, 55]]})
    path.write_text(json.dumps(coco))
    after = CocoDetectionDataset(path, tmp_path, size=256)
    assert after._people_to_paste(after.annotations[2]) == [] and 1 not in after.donors


def test_relabel_weak_boxes_neither_steal_a_match_nor_return_as_hats():
    from relabel import relabel
    dino = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}], "categories": CATS,
            "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [10, 10, 10, 10]}]}
    box = lambda x, score: {"image_id": 1, "category_id": 2, "bbox": [x, 10, 10, 10], "score": score}
    hats = lambda teacher, cut: [a["source"] for a in relabel(dino, teacher, dict.fromkeys((1, 2, 3), cut))[0]["annotations"] if not a.get("ignore")]
    assert hats([box(13, 0.9)], None) == ["both"]
    assert hats([box(8, 0.25), box(13, 0.9)], None) == ["both"]  # the weak box overlaps more, the strong one still confirms
    assert hats([box(10, 0.4)], {"score": 0.35}) == []           # seen by both but too weak for a hard hat: "don't know"
    assert hats([box(60, 0.4)], {"score": 0.35}) == ["teacher"]  # DINO saw nothing there: the calibrated cut-off decides
