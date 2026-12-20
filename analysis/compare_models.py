"""Is model B really better than model A? Paired comparison on the same photos.

Usage: python analysis/compare_models.py A.pt B.pt [more.pt ...] [--out outputs/name.json]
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
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import CocoDetectionDataset  # noqa: E402
from train import CenterDetector, decode, map_at_50  # noqa: E402

NAMES = ["person", "hard hat", "safety vest"]
SETS = {"own31_hand": "data/val_gold.json", "atharion_test": "data_ext/test.json"}
RECALL_POINTS = np.linspace(0, 1, 101)


def photo_matches(truth, detection, iou=0.5):
    """Per item: (scores, is-right flags, number of true boxes) for one photo, COCO style."""
    boxes, scores, labels = detection
    out = []
    for c in range(len(NAMES)):
        gt = truth["boxes"][truth["labels"] == c]
        # like pycocotools: a box with negative area is ignored, not counted as wrong
        keep = (labels == c) & ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) >= 0)
        b, s = boxes[keep], scores[keep]
        order = torch.argsort(s, descending=True, stable=True)[:100]
        b, s = b[order], s[order]
        ious = box_iou(b, gt) if len(b) and len(gt) else torch.zeros(len(b), len(gt))
        used, right = set(), []
        for i in range(len(b)):
            best, pick = min(iou, 1 - 1e-10), -1
            for j in range(len(gt)):
                if j not in used and float(ious[i, j]) >= best:
                    best, pick = float(ious[i, j]), j
            if pick >= 0:
                used.add(pick)
            right.append(pick >= 0)
        out.append((s.numpy(), np.array(right, bool), len(gt)))
    return out


def average_precision(matches, photos):
    """mAP over items for the chosen photos (repeats allowed)."""
    aps = []
    for c in range(len(NAMES)):
        scores = np.concatenate([matches[p][c][0] for p in photos])
        right = np.concatenate([matches[p][c][1] for p in photos])
        n_true = sum(matches[p][c][2] for p in photos)
        if n_true == 0:
            continue
        order = np.argsort(-scores, kind="mergesort")
        tp = np.cumsum(right[order]); fp = np.cumsum(~right[order])
        recall = tp / n_true
        precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
        precision = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
        idx = np.searchsorted(recall, RECALL_POINTS, side="left")
        aps.append(float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx])))
    return float(np.mean(aps)) if aps else 0.0


def detections(weights, data):
    model = CenterDetector(3)
    model.load_state_dict(torch.load(weights, map_location="cpu")["model"])
    model.eval()
    with torch.no_grad():
        return [decode(model(data[k][0][None]))[0] for k in range(len(data))]


def compare(checkpoints, rounds=1000, seed=0, out="outputs/compare_models.json"):
    report = {}
    for title, path in SETS.items():
        if not Path(path).exists():
            print(f"skipping {title}: {path} missing")
            continue
        data = CocoDetectionDataset(path, "data/images", size=512)
        truths = [data[k][1] for k in range(len(data))]
        rows, matches, full = {}, {}, {}
        everything = list(range(len(truths)))
        for c in checkpoints:
            dets = detections(c, data)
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
    args, out = sys.argv[1:], "outputs/compare_models.json"
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    if len(args) < 2:
        raise SystemExit(__doc__)
    compare(args, out=out)
