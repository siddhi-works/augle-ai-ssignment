"""Pretrained teacher: RT-DETR-R18 (COCO + Objects365, Apache-2.0) fine-tuned
on human-labelled public data. It is compared with our CNN, and it relabels our
own photos together with DINO (relabel.py).

Train (GPU, e.g. Kaggle T4):
  python teacher.py train --annotations data_mix/annotations.json --images <one image folder> --out runs_teacher
Predict, writing COCO detections that analysis/compare_models.py reads as teacher_{set}.json:
  python teacher.py predict --weights runs_teacher/best --out outputs/teacher

Training uses only photos whose three classes were all labelled by people:
images with a "labeled" list missing a class, our own auto-labelled photos
("dataset": "own") and photos with "don't know" boxes are left out. A DETR
treats every unmatched prediction as background, so a partly labelled photo
would teach it that unlabelled hats are background. With --partial such photos
are used after all: the classes that are not in "labeled" get no loss there.
"""
import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

MODEL = "PekingU/rtdetr_r18vd_coco_o365"
NAMES = ["person", "hard hat", "safety vest"]  # our category ids 1, 2, 3 -> model labels 0, 1, 2


# ------------------------------------------------------------- training photos
def fully_labelled(coco):
    """Image ids that are safe for a DETR: every class labelled by people, no ignore boxes."""
    labeled = {i["id"]: i.get("labeled", NAMES) for i in coco["images"]}
    return [k for k in partly_labelled(coco) if set(labeled[k]) == set(NAMES)]


def partly_labelled(coco):
    """Image ids for --partial: labelled by people, and it is known which classes were labelled."""
    uncertain = {a["image_id"] for a in coco["annotations"] if a.get("ignore") or a["category_id"] <= 0}
    return [i["id"] for i in coco["images"] if i.get("dataset") != "own" and not i.get("test_copy") and i["id"] not in uncertain
            and i.get("labeled", NAMES)]


def other_camera(image, boxes, rng=random):
    """The photo as another camera could have taken it: nearer, further, other light, blurred or coarse.
    boxes: N x 4 (x, y, w, h). Returns the photo, the boxes, and which boxes are still there."""
    height, width = image.shape[:2]
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    chance, x0, y0, new_w, new_h = rng.random(), 0, 0, width, height
    if chance < 0.4:  # nearer: a part of the photo, around one of the boxes if there are any
        share = rng.uniform(0.45, 0.95)
        new_w, new_h = max(32, int(width * share)), max(32, int(height * share))
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
        if len(boxes):
            x, y, w, h = boxes[rng.randrange(len(boxes))]
            cx, cy = x + w / 2 + rng.uniform(-0.3, 0.3) * new_w, y + h / 2 + rng.uniform(-0.3, 0.3) * new_h
        x0, y0 = int(np.clip(cx - new_w / 2, 0, max(0, width - new_w))), int(np.clip(cy - new_h / 2, 0, max(0, height - new_h)))
        image = image[y0:y0 + new_h, x0:x0 + new_w]
    elif chance < 0.65:  # further away: the photo on a larger grey area
        share = rng.uniform(1.1, 2.2)
        new_w, new_h = int(width * share), int(height * share)
        x0, y0 = -rng.randint(0, new_w - width), -rng.randint(0, new_h - height)
        area = np.full((new_h, new_w, 3), 114, np.uint8)
        area[-y0:-y0 + height, -x0:-x0 + width] = image
        image = area
    new_h, new_w = image.shape[:2]
    corners = np.stack([boxes[:, 0] - x0, boxes[:, 1] - y0, boxes[:, 0] + boxes[:, 2] - x0, boxes[:, 1] + boxes[:, 3] - y0], 1)
    corners = corners.clip([0, 0, 0, 0], [new_w, new_h, new_w, new_h])
    sizes = corners[:, 2:] - corners[:, :2]
    keep = (sizes.prod(1) >= 0.35 * boxes[:, 2] * boxes[:, 3]) & (sizes.min(1, initial=1e9) > 1)
    if rng.random() < 0.7:
        gain = rng.uniform(0.6, 1.4) * np.array([rng.uniform(0.92, 1.08) for _ in range(3)])
        table = np.clip((np.arange(256)[:, None] - 128) * gain + 128 + rng.uniform(-35, 35), 0, 255).astype(np.uint8)
        image = cv2.LUT(np.ascontiguousarray(image), table[None])
    if rng.random() < 0.2:  # a coarse security camera
        small = rng.uniform(0.3, 0.7)
        image = cv2.resize(image, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
        image = cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 70)])[1], cv2.IMREAD_COLOR)
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return image, np.concatenate([corners[:, :2], sizes], 1)[keep], keep


class Boxes(torch.utils.data.Dataset):
    """Photos with their boxes, ready for the model; flip=True mirrors half of the draws."""

    def __init__(self, coco, image_ids, folder, processor, flip=False, augment=False):
        self.augment = augment
        self.images = {i["id"]: i for i in coco["images"]}
        self.ids, self.folder, self.processor, self.flip = list(image_ids), Path(folder), processor, flip
        self.anns = {i: [] for i in self.ids}
        self.names = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        for a in coco["annotations"]:
            if a["image_id"] in self.anns and 1 <= a["category_id"] <= len(self.names) and not a.get("ignore"):
                self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        flip = self.flip and random.random() < 0.5
        info = self.images[self.ids[index]]
        image = cv2.imread(str(self.folder / info["file_name"]))
        if image is None:
            raise FileNotFoundError(self.folder / info["file_name"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        scale_x, scale_y = width / info["width"], height / info["height"]  # in case a file was resized after labelling
        targets = []
        for a in self.anns[info["id"]]:
            x, y, box_w, box_h = a["bbox"]
            x, y, box_w, box_h = x * scale_x, y * scale_y, box_w * scale_x, box_h * scale_y
            if flip:
                x = width - x - box_w
            if box_w > 1 and box_h > 1:
                targets.append({"bbox": [x, y, box_w, box_h], "category_id": a["category_id"] - 1,
                             "area": box_w * box_h, "iscrowd": 0})
        if flip:
            image = np.ascontiguousarray(image[:, ::-1])
        if self.augment:
            image, boxes, keep = other_camera(image, [t["bbox"] for t in targets])
            targets = [{**t, "bbox": b.tolist(), "area": float(b[2] * b[3])} for t, b in zip((t for t, k in zip(targets, keep) if k), boxes)]
        out = self.processor(images=image, annotations={"image_id": info["id"], "annotations": targets},
                             return_tensors="pt")
        label = dict(out["labels"][0])
        label["known"] = torch.tensor([name in info.get("labeled", self.names) for name in self.names])
        return out["pixel_values"][0], label


def collate(batch):
    """One batch: stacked photos and a list of their boxes."""
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


# -------------------------------------------------------------- model and loss
def load_model(source, from_config=False, names=NAMES):
    """The pretrained detector (RT-DETR or D-FINE) with its class layer replaced by our classes."""
    from transformers import AutoModelForObjectDetection, RTDetrConfig, RTDetrForObjectDetection
    labels = {"id2label": dict(enumerate(names)), "label2id": {n: i for i, n in enumerate(names)}}
    if from_config:  # random weights, no download: only for checking the code runs
        return RTDetrForObjectDetection(RTDetrConfig(num_labels=len(names), **labels))
    return AutoModelForObjectDetection.from_pretrained(source, num_labels=len(names), ignore_mismatched_sizes=True, **labels)


def full_precision(value):
    """Half-precision tensors -> float32, also inside dicts, lists and tuples."""
    if torch.is_tensor(value):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {k: full_precision(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(full_precision(v) for v in value)
    return value


def normal_queries_only(args, meta):
    """The loss arguments with the denoising queries cut from the last layer's
    scores (0) and boxes (3). Training adds these queries next to the true boxes,
    prediction does not have them. transformers 5.5.0 cuts them from the other
    layers only, so here they took the matches and the normal queries learned to
    be background. From 5.18.0 the library does this itself (PR 48528): remove
    this function when upgrading."""
    if meta is None:  # no denoising queries in this batch
        return args
    args, sizes, wanted = list(args), meta["dn_num_split"], args[4].num_queries
    for index in (0, 3):
        if args[index].shape[1] != sum(sizes) or sizes[1] != wanted:
            raise ValueError(f"teacher loss got {args[index].shape[1]} queries, expected {sizes} with {wanted} normal ones")
        args[index] = args[index].split(sizes, dim=1)[1]
    return args


def without_unknown(args, kwargs):
    """Scores of classes that were not labelled in a photo become a constant "surely not": they cost nothing and teach nothing."""
    labels = args[1]
    if not labels or "known" not in labels[0] or all(bool(t["known"].all()) for t in labels):
        return args, kwargs
    unknown = ~torch.stack([t["known"] for t in labels])  # photos x classes

    def hide(scores):  # photos x queries x classes, or photos x layers x queries x classes
        return scores.masked_fill(unknown.view(len(labels), *[1] * (scores.dim() - 2), -1).to(scores.device), -20.0)
    args, kwargs = list(args), dict(kwargs)
    for index in (0, 5):
        if len(args) > index and args[index] is not None:
            args[index] = hide(args[index])
    if kwargs.get("enc_topk_logits") is not None:
        kwargs["enc_topk_logits"] = hide(kwargs["enc_topk_logits"])
    return args, kwargs


def loss_in_full_precision(model, device_type):
    """The network may run in half precision on a GPU, its loss may not: RT-DETR's
    matching computes log(1 - p + 1e-8), and in half precision that is log(0) as
    soon as a score passes 0.9998, which stops the training with "matrix contains
    invalid numeric entries"."""
    original = model.loss_function

    def loss(*args, **kwargs):
        args = normal_queries_only(args, kwargs.get("denoising_meta_values"))
        with torch.autocast(device_type, enabled=False):
            args, kwargs = without_unknown(full_precision(args), full_precision(kwargs))
            return original(*args, **kwargs)
    model.loss_function = loss


# -------------------------------------------------------- prediction and score
@torch.no_grad()
def predict(model, processor, coco, folder, device, batch=8, threshold=0.01):
    """COCO detections in original pixels, category ids 1-3, for every image of coco."""
    model.eval()
    results = []
    images = coco["images"]
    for start in range(0, len(images), batch):
        infos = images[start:start + batch]
        photos = [cv2.cvtColor(cv2.imread(str(Path(folder) / i["file_name"])), cv2.COLOR_BGR2RGB)
                  for i in infos]
        inputs = processor(images=photos, return_tensors="pt").to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            outputs = model(pixel_values=inputs["pixel_values"])
        sizes = [(i["height"], i["width"]) for i in infos]  # boxes in the labels' pixel frame
        found = processor.post_process_object_detection(outputs, threshold=threshold, target_sizes=sizes)
        for info, detected in zip(infos, found):
            strongest = detected["scores"].argsort(descending=True)[:100]
            for score, label, (x1, y1, x2, y2) in zip(detected["scores"][strongest].tolist(), detected["labels"][strongest].tolist(),
                                                  detected["boxes"][strongest].tolist()):
                # RT-DETR lets boxes at the edge run outside the photo; labels never do
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(info["width"]), x2), min(float(info["height"]), y2)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                results.append({"image_id": info["id"], "category_id": int(label) + 1,
                                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    return results


def map50(coco, results):
    """mAP@0.5 with pycocotools, the same scorer as the rest of the project."""
    from train import coco_eval
    if not results:
        return 0.0
    known = [dict(a, iscrowd=a.get("iscrowd", 0)) for a in coco["annotations"]
             if 1 <= a["category_id"] <= 3 and not a.get("ignore")]
    evaluator = coco_eval({"images": coco["images"], "categories": coco["categories"], "annotations": known}, results)
    return max(float(evaluator.stats[1]), 0.0)


def class_state(coco, results):
    """Per class: AP@0.5, the highest score, and how many boxes score 0.3 or more."""
    state = {}
    for class_id, name in enumerate(NAMES, start=1):
        scores = [r["score"] for r in results if r["category_id"] == class_id]
        one = {**coco, "categories": [c for c in coco["categories"] if c["id"] == class_id],
               "annotations": [a for a in coco["annotations"] if a["category_id"] == class_id]}
        state[name] = {"ap50": round(map50(one, [r for r in results if r["category_id"] == class_id]), 4),
                       "highest score": round(max(scores, default=0.0), 4), "boxes >= 0.3": sum(s >= 0.3 for s in scores)}
    return state


CHECK_EPOCH = 3  # by now a working teacher is sure of some hats and vests


def defect(epoch, state, steps, skipped):
    """Why this training is broken, or None. A low score alone is no reason to stop; no hat
    and no vest at 0.3 or more is: then relabel.py could never confirm one. (Round 2's
    broken teacher had 0.17 and 0.17 as its highest scores on these photos.)"""
    if skipped > steps / 2:
        return f"{skipped} of {steps} optimiser steps were skipped"
    if epoch >= CHECK_EPOCH and not state["hard hat"]["boxes >= 0.3"] and not state["safety vest"]["boxes >= 0.3"]:
        return "no hard hat and no safety vest scores 0.3 or more on the validation photos"
    return None


def subset(coco, ids):
    """The same COCO file with only these photos."""
    ids = set(ids)
    return {"images": [i for i in coco["images"] if i["id"] in ids], "categories": coco["categories"],
            "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}


@torch.no_grad()
def smooth(average, model, step, limit=0.9995):
    """One step of the running average of the weights (EMA)."""
    keep = min(limit, (1 + step) / (10 + step))
    for a, m in zip(average.state_dict().values(), model.state_dict().values()):
        a.copy_(a * keep + m * (1 - keep)) if a.dtype.is_floating_point else a.copy_(m)


# -------------------------------------------------------------------- training
def epochs_that_fit(hours, first, wanted):
    """How many epochs fit, the first one (its seconds) included; 3% are kept back for slower ones."""
    return max(1, min(wanted, int(hours * 3600 * 0.97 / first)))


def train(args):
    from transformers import RTDetrImageProcessor
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 1. Photos: labelled by people, and never a validation photo
    coco = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    val_names = set(json.loads(Path(args.annotations).with_name("val_files.json").read_text(encoding="utf-8")))
    usable = partly_labelled(coco) if args.partial else fully_labelled(coco)
    val_ids = [i["id"] for i in coco["images"] if i["file_name"] in val_names]
    validation = set(val_ids)
    train_ids = [i for i in usable if i not in validation]
    if args.limit:
        rng = random.Random(args.seed)  # a sample of every dataset, not the first ones
        train_ids, val_ids = rng.sample(train_ids, args.limit), val_ids[:max(2, args.limit // 4)]
    chosen = set(train_ids)
    counts = dict(Counter(i.get("dataset", "?") for i in coco["images"] if i["id"] in chosen))
    print(f"device={device} train={len(train_ids)} {counts} val={len(val_ids)}", flush=True)

    # 2. How photos are drawn
    processor = RTDetrImageProcessor(size={"height": args.size, "width": args.size})
    data = Boxes(coco, train_ids, args.images, processor, flip=True, augment=args.augment)
    sampler = None
    if args.mix:  # SH17 is three quarters of the photos but has few hats and vests
        from train import mix_sampler, mix_weights, parse_mix
        by_id = {i["id"]: i for i in coco["images"]}
        weights = mix_weights([by_id[i] for i in train_ids], parse_mix(args.mix))
        sampler = mix_sampler(weights, args.epoch_size or len(data), args.seed)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, shuffle=sampler is None,
                                         sampler=sampler, collate_fn=collate, num_workers=args.workers,
                                         drop_last=len(data) > args.batch_size)
    # 3. Model and optimiser: the pretrained backbone learns ten times slower
    model = load_model(args.model, args.from_config, data.names).to(device)
    average = copy.deepcopy(model).eval() if args.ema else None  # smoothed weights: these are scored and saved
    loss_in_full_precision(model, device.type)
    backbone = [p for n, p in model.named_parameters() if "backbone" in n]
    other_layers = [p for n, p in model.named_parameters() if "backbone" not in n]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": args.lr * 0.1}, {"params": other_layers, "lr": args.lr}],
                                  weight_decay=1e-4)
    steps = max(1, len(loader) * args.epochs)
    warmup = min(500, steps // 10 + 1)
    # learning rate: rises during the warm-up, then falls along a cosine to 5%
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / steps))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.jsonl").write_text("", encoding="utf-8")  # a rerun starts a new log
    validation_set = subset(coco, val_ids)
    # 4. Train; keep the weights with the best validation score, and the last ones
    best, updates = -1.0, 0
    final = average if average is not None else model
    epoch, epochs = 0, args.epochs
    while epoch < epochs:
        epoch += 1
        model.train()
        total, start, skipped = 0.0, time.time(), 0
        for pixels, labels in loader:
            labels = [{k: v.to(device) for k, v in t.items()} for t in labels]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = model(pixel_values=pixels.to(device), labels=labels).loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            scaler.step(optimizer)
            scale = scaler.get_scale()
            scaler.update()
            skipped += scaler.get_scale() < scale  # the scaler skips a step with infinite gradients
            scheduler.step()
            if average is not None:
                updates += 1
                smooth(average, model, updates)
            if not torch.isfinite(loss):
                raise SystemExit(f"teacher loss is {loss.item()} in epoch {epoch}")
            total += loss.item()
        found = predict(final, processor, validation_set, args.val_images or args.images, device)
        score, state = map50(validation_set, found), class_state(validation_set, found)
        record = {"epoch": epoch, "train_loss": round(total / max(1, len(loader)), 4),
                  "val_map50": round(score, 4), "minutes": round((time.time() - start) / 60, 1),
                  "steps": len(loader), "skipped_steps": skipped, "per_class": state}
        print(json.dumps(record), flush=True)
        with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if score > best:
            best = score
            final.save_pretrained(out / "best")
            processor.save_pretrained(out / "best")
        if problem := defect(epoch, state, len(loader), skipped):
            raise SystemExit(f"error: teacher stopped in epoch {epoch}: {problem}")
        if epoch == 1 and args.hours:
            epochs = epochs_that_fit(args.hours, time.time() - start, epochs)
            steps = max(1, len(loader) * epochs)  # the learning rate falls to its end by then
            print(f"{epochs} of {args.epochs} epochs fit in {args.hours} hours", flush=True)
    final.save_pretrained(out / "last")
    processor.save_pretrained(out / "last")
    print(f"best val mAP@0.5 {best:.4f}; weights in {out / 'best'}, last epoch in {out / 'last'}")


# --------------------------- predictions for the test sets and for relabelling
def run_predict(args):
    from transformers import AutoModelForObjectDetection, RTDetrImageProcessor
    from analysis.compare_models import SETS
    sets = {**SETS, "atharion_valid": "data_ext/annotations.json",  # for relabel.py's cut-offs
            "own_all": "data/annotations.json"}                     # the photos to relabel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForObjectDetection.from_pretrained(args.weights).to(device)
    processor = RTDetrImageProcessor.from_pretrained(args.weights)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, path in sets.items():
        if not Path(path).exists():
            print(f"skipping {name}: {path} missing")
            continue
        coco = json.loads(Path(path).read_text(encoding="utf-8"))
        if name == "atharion_valid":
            names = set(json.loads(Path(path).with_name("val_files.json").read_text(encoding="utf-8")))
            coco = subset(coco, [i["id"] for i in coco["images"] if i["file_name"] in names])
        if args.limit:
            coco = subset(coco, sorted(i["id"] for i in coco["images"])[:args.limit])
        results = predict(model, processor, coco, "data/images", device)
        (out / f"teacher_{name}.json").write_text(json.dumps(results), encoding="utf-8")
        score = "" if name == "own_all" else f" mAP@0.5 {map50(coco, results):.4f}"
        print(f"{name}: {len(coco['images'])} photos, {len(results)} boxes{score}", flush=True)


# ---------------------------------------------------------------- command line
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    train_args = commands.add_parser("train")
    train_args.add_argument("--annotations", default="data_mix/annotations.json")
    train_args.add_argument("--images", required=True)
    train_args.add_argument("--val-images", help="folder of the validation photos, if not --images")
    train_args.add_argument("--out", default="runs_teacher")
    train_args.add_argument("--model", default=MODEL)
    train_args.add_argument("--augment", action="store_true", help="draw every photo as another camera could have taken it")
    train_args.add_argument("--ema", action="store_true", help="score and save the running average of the weights")
    train_args.add_argument("--partial", action="store_true", help="also use photos where only some classes were labelled")
    train_args.add_argument("--from-config", action="store_true", help="random weights, no download (code check only)")
    train_args.add_argument("--size", type=int, default=640)
    train_args.add_argument("--epochs", type=int, default=20)
    train_args.add_argument("--hours", type=float, default=0, help="fewer epochs if the first one shows that not all fit in this time")
    train_args.add_argument("--batch-size", type=int, default=8)
    train_args.add_argument("--lr", type=float, default=1e-4)
    train_args.add_argument("--workers", type=int, default=2)
    train_args.add_argument("--limit", type=int, default=0, help="use only this many training photos (code check)")
    train_args.add_argument("--seed", type=int, default=42)
    train_args.add_argument("--mix", default="atharion=0.35,chv=0.30,sh17=0.35",
                   help='share of each epoch per dataset; "" for a plain shuffle')
    train_args.add_argument("--epoch-size", type=int, default=4000, help="photos per epoch with --mix")
    predict_args = commands.add_parser("predict")
    predict_args.add_argument("--weights", default="runs_teacher/best")
    predict_args.add_argument("--out", default="outputs/teacher")
    predict_args.add_argument("--limit", type=int, default=0, help="only the first photos of every set (code check)")
    args = parser.parse_args()
    train(args) if args.command == "train" else run_predict(args)


if __name__ == "__main__":
    main()
