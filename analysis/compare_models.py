"""Is model B really better than model A? Paired comparison on the same photos.

Usage: python analysis/compare_models.py A.pt B.pt [more.pt ...] [--out outputs/name.json]
A model can also be a COCO detections file, one per test set:
  teacher={set}.json   ({set} becomes own31_hand / atharion_test), a list of
  {"image_id", "category_id", "bbox": [x, y, w, h] in original pixels, "score"}
  with the test set's own image and category ids. This scores a model that
  does not run here (for example the pretrained teacher) on exactly the same terms.
For each test set it prints mAP@0.5 per model and, for every model after the
first, the difference to the first with a 95% interval from a paired bootstrap
(the same resampled photos for both models). If the interval includes 0, the
difference is not shown by this test set. Writes outputs/compare_models.json, or --out.
It resamples test photos only: each model is one training run, so a win near
the interval's edge should be repeated with another seed before it is trusted.

Speed: COCO matches every box within its own photo, so the matching is done
once per photo; each bootstrap round only re-joins photos and recomputes AP
the COCO way (101 recall points). A check compares it with pycocotools.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import CocoDetectionDataset  # noqa: E402
from train import CenterDetector, decode, map_at_50  # noqa: E402

NAMES = ["person", "hard hat", "safety vest"]
SETS = {"own31_hand": "data/val_gold.json", "atharion_test": "data_ext/test.json",
        # never trained on: real plant cameras (people only) and many kinds of sites
        "sfchd_unseen": "data_tests/sfchd_unseen.json", "sh17_val": "data_tests/sh17_val.json"}
RECALL_POINTS = np.linspace(0, 1, 101)


def photo_matches(truth, detection, iou=0.5):
    """Per item: (scores, is-right flags, number of true boxes) for one photo, COCO style."""
    boxes, scores, labels = detection
    result = []
    for item in range(len(NAMES)):
        true_boxes = truth["boxes"][truth["labels"] == item]
        # like pycocotools: a box with negative area is ignored, not counted as wrong
        keep = (labels == item) & ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) >= 0)
        found, found_scores = boxes[keep], scores[keep]
        order = torch.argsort(found_scores, descending=True, stable=True)[:100]
        found, found_scores = found[order], found_scores[order]
        overlap = box_iou(found, true_boxes) if len(found) and len(true_boxes) else torch.zeros(len(found), len(true_boxes))
        used, right = set(), []
        for i in range(len(found)):
            best, pick = min(iou, 1 - 1e-10), -1
            for j in range(len(true_boxes)):
                if j not in used and float(overlap[i, j]) >= best:
                    best, pick = float(overlap[i, j]), j
            if pick >= 0:
                used.add(pick)
            right.append(pick >= 0)
        result.append((found_scores.numpy(), np.array(right, bool), len(true_boxes)))
    return result


def average_precision(matches, photos):
    """mAP over items for the chosen photos (repeats allowed)."""
    scores_per_item = []
    for item in range(len(NAMES)):
        scores = np.concatenate([matches[p][item][0] for p in photos])
        right = np.concatenate([matches[p][item][1] for p in photos])
        n_true = sum(matches[p][item][2] for p in photos)
        if n_true == 0:
            continue
        order = np.argsort(-scores, kind="mergesort")
        tp = np.cumsum(right[order]); fp = np.cumsum(~right[order])
        recall = tp / n_true
        precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
        precision = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
        positions = np.searchsorted(recall, RECALL_POINTS, side="left")
        scores_per_item.append(float(np.mean([precision[i] if i < len(precision) else 0.0 for i in positions])))
    return float(np.mean(scores_per_item)) if scores_per_item else 0.0


def detections(weights, data):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CenterDetector(3)
    model.load_state_dict(torch.load(weights, map_location="cpu")["model"])
    model.eval().to(device)
    with torch.no_grad():
        return [decode(model(data[k][0][None].to(device)))[0] for k in range(len(data))]


def detections_from_file(path, data):
    """COCO detections in original pixels -> the letterboxed frame the truths use."""
    by_image = defaultdict(list)
    for r in json.loads(Path(path).read_text(encoding="utf-8")):
        by_image[r["image_id"]].append(r)
    if unknown := set(by_image) - {info["id"] for info in data.images}:
        raise SystemExit(f"{path}: {len(unknown)} image ids are not in the test set")
    out = []
    for info in data.images:
        fit = data.size / max(info["width"], info["height"])
        ox, oy = (data.size - info["width"] * fit) / 2, (data.size - info["height"] * fit) / 2
        rows = [r for r in by_image[info["id"]] if r["category_id"] in data.label_map]
        boxes = torch.tensor([[x * fit + ox, y * fit + oy, (x + w) * fit + ox, (y + h) * fit + oy]
                              for x, y, w, h in (r["bbox"] for r in rows)], dtype=torch.float32).reshape(-1, 4)
        scores = torch.tensor([float(r["score"]) for r in rows], dtype=torch.float32)
        labels = torch.tensor([data.label_map[r["category_id"]] for r in rows], dtype=torch.long)
        out.append((boxes, scores, labels))
    return out


def model_detections(model, title, data):
    if model.endswith(".json"):
        return detections_from_file(model.format(set=title), data)
    return detections(model, data)


def load_set(title, limit=None):
    """A test set's photos and true boxes; `limit` keeps only the first ones (code check)."""
    path = SETS[title]
    ids = sorted(i["id"] for i in json.loads(Path(path).read_text(encoding="utf-8"))["images"])
    data = CocoDetectionDataset(path, "data/images", image_ids=ids[:limit], size=512)
    return data, [data[k][1] for k in range(len(data))]


def compare(checkpoints, rounds=1000, seed=0, out="outputs/compare_models.json", limit=None):
    report = {}
    for title, path in SETS.items():
        if not Path(path).exists():
            print(f"skipping {title}: {path} missing")
            continue
        data, truths = load_set(title, limit)
        rows, matches, full = {}, {}, {}
        everything = list(range(len(truths)))
        for c in checkpoints:
            dets = model_detections(c, title, data)
            matches[c] = [photo_matches(t, d) for t, d in zip(truths, dets)]
            full[c] = average_precision(matches[c], everything)
            coco = map_at_50(truths, dets, NAMES)
            if abs(full[c] - coco[0]) > 0.002:  # same method as the official scorer
                raise SystemExit(f"{c}: fast AP {full[c]:.4f} differs from pycocotools {coco[0]:.4f}")
            rows[str(c)] = {"mAP@0.5": round(coco[0], 3), "per item": {k: round(v, 3) for k, v in coco[1].items()}}
        rng = random.Random(seed)
        diffs = {c: [] for c in checkpoints[1:]}
        for _ in range(rounds):
            pick = [rng.randrange(len(truths)) for _ in truths]
            base = average_precision(matches[checkpoints[0]], pick)
            for c in checkpoints[1:]:
                diffs[c].append(average_precision(matches[c], pick) - base)
        for c in checkpoints:
            row = rows[str(c)]
            if c in diffs:
                d = sorted(diffs[c])
                low, high = d[int(0.025 * rounds)], d[int(0.975 * rounds) - 1]
                row["difference to first"] = round(full[c] - full[checkpoints[0]], 3)
                row["95% interval"] = [round(low, 3), round(high, 3)]
                row["verdict"] = "better" if low > 0 else "worse" if high < 0 else "not shown"
            print(f"{title:14s} {str(c):28s} {json.dumps(row)}", flush=True)
        report[title] = rows
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--out", default="outputs/compare_models.json")
    parser.add_argument("--limit", type=int, help="only the first photos of every set (code check)")
    args = parser.parse_intermixed_args()
    if len(args.models) < 2:
        parser.error("give at least two models")
    compare(args.models, out=args.out, limit=args.limit)
