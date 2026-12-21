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
would teach it that unlabelled hats are background.
"""
import argparse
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
    uncertain = {a["image_id"] for a in coco["annotations"] if a.get("ignore") or a["category_id"] <= 0}
    keep = []
    for image in coco["images"]:
        labeled = image.get("labeled", NAMES)
        if (image.get("dataset") == "own" or image.get("test_copy") or image["id"] in uncertain
                or set(labeled) != set(NAMES)):
            continue
        keep.append(image["id"])
    return keep


class Boxes(torch.utils.data.Dataset):
    """Photos with their boxes, ready for the model; flip=True mirrors half of the draws."""

    def __init__(self, coco, image_ids, folder, processor, flip=False):
        self.images = {i["id"]: i for i in coco["images"]}
        self.ids, self.folder, self.processor, self.flip = list(image_ids), Path(folder), processor, flip
        self.anns = {i: [] for i in self.ids}
        for a in coco["annotations"]:
            if a["image_id"] in self.anns and 1 <= a["category_id"] <= 3 and not a.get("ignore"):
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
        out = self.processor(images=image, annotations={"image_id": info["id"], "annotations": targets},
                             return_tensors="pt")
        return out["pixel_values"][0], out["labels"][0]


def collate(batch):
    """One batch: stacked photos and a list of their boxes."""
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


# -------------------------------------------------------------- model and loss
def load_model(source, from_config=False):
    """The pretrained detector with its class layer replaced by our three classes."""
    from transformers import RTDetrConfig, RTDetrForObjectDetection
    labels = {"id2label": dict(enumerate(NAMES)), "label2id": {n: i for i, n in enumerate(NAMES)}}
    if from_config:  # random weights, no download: only for checking the code runs
        return RTDetrForObjectDetection(RTDetrConfig(num_labels=3, **labels))
    return RTDetrForObjectDetection.from_pretrained(source, num_labels=3, ignore_mismatched_sizes=True, **labels)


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


def loss_in_full_precision(model, device_type):
    """The network may run in half precision on a GPU, its loss may not: RT-DETR's
    matching computes log(1 - p + 1e-8), and in half precision that is log(0) as
    soon as a score passes 0.9998, which stops the training with "matrix contains
    invalid numeric entries"."""
    original = model.loss_function

    def loss(*args, **kwargs):
        args = normal_queries_only(args, kwargs.get("denoising_meta_values"))
        with torch.autocast(device_type, enabled=False):
            return original(*full_precision(args), **full_precision(kwargs))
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


# -------------------------------------------------------------------- training
def train(args):
    from transformers import RTDetrImageProcessor
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 1. Photos: labelled by people, and never a validation photo
    coco = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    val_names = set(json.loads(Path(args.annotations).with_name("val_files.json").read_text(encoding="utf-8")))
    usable = fully_labelled(coco)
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
    data = Boxes(coco, train_ids, args.images, processor, flip=True)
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
    model = load_model(args.model, args.from_config).to(device)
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
    # 4. Train; keep the weights with the best validation score
    best = -1.0
    for epoch in range(1, args.epochs + 1):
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
            if not torch.isfinite(loss):
                raise SystemExit(f"teacher loss is {loss.item()} in epoch {epoch}")
            total += loss.item()
        found = predict(model, processor, validation_set, args.val_images or args.images, device)
        score, state = map50(validation_set, found), class_state(validation_set, found)
        record = {"epoch": epoch, "train_loss": round(total / max(1, len(loader)), 4),
                  "val_map50": round(score, 4), "minutes": round((time.time() - start) / 60, 1),
                  "steps": len(loader), "skipped_steps": skipped, "per_class": state}
        print(json.dumps(record), flush=True)
        with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if score > best:
            best = score
            model.save_pretrained(out / "best")
            processor.save_pretrained(out / "best")
        if problem := defect(epoch, state, len(loader), skipped):
            raise SystemExit(f"error: teacher stopped in epoch {epoch}: {problem}")
    print(f"best val mAP@0.5 {best:.4f}; weights in {out / 'best'}")


# --------------------------- predictions for the test sets and for relabelling
def run_predict(args):
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    from analysis.compare_models import SETS
    sets = {**SETS, "atharion_valid": "data_ext/annotations.json",  # for relabel.py's cut-offs
            "own_all": "data/annotations.json"}                     # the photos to relabel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RTDetrForObjectDetection.from_pretrained(args.weights).to(device)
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
    train_args.add_argument("--from-config", action="store_true", help="random weights, no download (code check only)")
    train_args.add_argument("--size", type=int, default=640)
    train_args.add_argument("--epochs", type=int, default=20)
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
