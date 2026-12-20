"""Where does the final model lose its score?

Run from the repo root after prepare_atharion.py:  python analysis/error_breakdown.py
Writes outputs/error_breakdown.json and prints a summary. CPU only, a few minutes.

For each test set (own 31 hand-checked, Atharion test 169):
  * mAP at IoU 0.5 and 0.3, and a bootstrap 95% interval for mAP@0.5
  * recall ceiling: share of true boxes that get any same-class box (IoU >= 0.5 / >= 0.3)
  * false boxes above the app cut-offs, by type: duplicate, misplaced, wrong item, background
  * all of it by item and by size (side of the box in the 512 px model input)
Plus: automatic labels against hand-checked labels on the same 31 photos, and
whether training was still improving at its last epoch.
"""
import contextlib
import io
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import CocoDetectionDataset  # noqa: E402
from analysis.compare_models import average_precision, photo_matches  # noqa: E402
from train import CenterDetector, decode, map_at_50  # noqa: E402

NAMES = ["person", "hard hat", "safety vest"]
CUTOFF = {0: 0.30, 1: 0.40, 2: 0.40}  # the app's default per-item cut-offs
SETS = {"own31_hand": "data/val_gold.json", "atharion_test": "data_ext/test.json"}


def size_bucket(box):
    side = float(((box[2] - box[0]) * (box[3] - box[1])).clamp(min=0).sqrt())
    return "small (<16 px)" if side < 16 else "medium (16-48 px)" if side < 48 else "large (>48 px)"


def map_at(truths, dets, iou):
    """mAP at another IoU threshold (pycocotools with a single IoU value)."""
    gt, dt = [], []
    for i, t in enumerate(truths, 1):
        for b, l in zip(t["boxes"].tolist(), t["labels"].tolist()):
            gt.append({"id": len(gt) + 1, "image_id": i, "category_id": l + 1, "iscrowd": 0,
                       "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": (b[2] - b[0]) * (b[3] - b[1])})
    for i, (boxes, scores, labels) in enumerate(dets, 1):
        for b, s, l in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
            dt.append({"image_id": i, "category_id": l + 1, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": s})
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = {"images": [{"id": i} for i in range(1, len(truths) + 1)], "annotations": gt,
                        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(NAMES)]}
        coco.createIndex()
        ev = COCOeval(coco, coco.loadRes(dt), "bbox")
        ev.params.iouThrs = np.array([iou])
        ev.evaluate(); ev.accumulate(); ev.summarize()
    p = ev.eval["precision"][0, :, :, 0, -1]
    per = [float(p[:, c][p[:, c] > -1].mean()) if (p[:, c] > -1).any() else 0.0 for c in range(3)]
    return float(np.mean(per)), dict(zip(NAMES, per))


def analyse(truths, dets):
    recall = defaultdict(lambda: [0, 0, 0])  # key -> [n, found@0.5, found@0.3]
    false = defaultdict(lambda: defaultdict(int))
    kept = defaultdict(int)
    for t, (boxes, scores, labels) in zip(truths, dets):
        gtb, gtl = t["boxes"], t["labels"]
        for c in range(3):
            g = gtb[gtl == c]
            p = boxes[labels == c]
            best = box_iou(g, p).max(1).values if len(g) and len(p) else torch.zeros(len(g))
            for box, iou in zip(g, best):
                for key in (NAMES[c], f"{NAMES[c]} | {size_bucket(box)}"):
                    recall[key][0] += 1; recall[key][1] += int(iou >= 0.5); recall[key][2] += int(iou >= 0.3)
            # false boxes above the app cut-off, greedy matching by score
            keep = (labels == c) & (scores >= CUTOFF[c])
            pb, ps = boxes[keep], scores[keep]
            pb = pb[ps.argsort(descending=True)]
            used = set()
            for box in pb:
                kept[NAMES[c]] += 1
                same = box_iou(box[None], g)[0] if len(g) else torch.zeros(0)
                free = [(float(v), j) for j, v in enumerate(same) if j not in used and v >= 0.5]
                if free:
                    used.add(max(free)[1]); continue
                if len(same) and float(same.max()) >= 0.5:
                    kind = "duplicate"
                elif len(same) and float(same.max()) >= 0.1:
                    kind = "misplaced (IoU 0.1-0.5)"
                else:
                    other = gtb[gtl != c]
                    kind = "wrong item" if len(other) and float(box_iou(box[None], other).max()) >= 0.5 else "background"
                false[NAMES[c]][kind] += 1
    rec = {k: {"true boxes": n, "found@0.5": round(a / n, 3), "found@0.3": round(b / n, 3)} for k, (n, a, b) in sorted(recall.items())}
    fps = {c: {"boxes drawn": kept[c], **{k: v for k, v in sorted(false[c].items())}} for c in NAMES}
    return rec, fps


def bootstrap(truths, dets, rounds=1000, seed=0):
    """95% interval for mAP@0.5 when the test photos are resampled."""
    matches = [photo_matches(t, d) for t, d in zip(truths, dets)]
    rng = random.Random(seed)
    values = sorted(average_precision(matches, [rng.randrange(len(truths)) for _ in truths]) for _ in range(rounds))
    return round(values[int(0.025 * rounds)], 3), round(values[int(0.975 * rounds) - 1], 3)


def xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def label_quality():
    """Automatic labels vs hand-checked labels on the same 31 photos (original pixels)."""
    auto = json.loads(Path("data/annotations.json").read_text(encoding="utf-8"))
    gold = json.loads(Path("data/val_gold.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in gold["categories"]}
    a_ids = {i["file_name"]: i["id"] for i in auto["images"]}
    g_ids = {i["file_name"]: i["id"] for i in gold["images"]}
    out = {}
    for c, name in names.items():
        tp = fp = fn = 0
        size_miss = defaultdict(lambda: [0, 0])
        for f, gid in g_ids.items():
            g = torch.tensor([xyxy(x["bbox"]) for x in gold["annotations"] if x["image_id"] == gid and x["category_id"] == c]).reshape(-1, 4)
            a = torch.tensor([xyxy(x["bbox"]) for x in auto["annotations"] if x["image_id"] == a_ids.get(f) and x["category_id"] == c]).reshape(-1, 4)
            used = set()
            for box in a:
                ious = box_iou(box[None], g)[0] if len(g) else torch.zeros(0)
                free = [(float(v), j) for j, v in enumerate(ious) if j not in used and v >= 0.5]
                if free:
                    used.add(max(free)[1]); tp += 1
                else:
                    fp += 1
            for j, box in enumerate(g):
                side = float(((box[2] - box[0]) * (box[3] - box[1])).sqrt())
                bucket = "small (<32 px)" if side < 32 else "medium (32-96 px)" if side < 96 else "large (>96 px)"
                size_miss[bucket][0] += 1; size_miss[bucket][1] += int(j not in used)
            fn += len(g) - len(used)
        out[name] = {"hand boxes": tp + fn, "auto boxes": tp + fp, "auto right": round(tp / max(tp + fp, 1), 3),
                     "hand boxes the auto labels found": round(tp / max(tp + fn, 1), 3),
                     "missed by size (original pixels)": {k: f"{m} of {n}" for k, (n, m) in sorted(size_miss.items())}}
    return out


def schedule():
    rows = [json.loads(l) for l in Path("outputs/final_metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    best = max(rows, key=lambda r: r["val_map50"])
    tail = [r["val_map50"] for r in rows[-10:]]
    return {"epochs": len(rows), "best epoch": best["epoch"], "best val mAP": best["val_map50"],
            "last 10 epochs": tail, "rise over last 10": round(tail[-1] - tail[0], 4)}


def main(weights="runs/best.pt"):
    model = CenterDetector(3)
    model.load_state_dict(torch.load(weights, map_location="cpu")["model"])
    model.eval()
    report = {}
    for title, path in SETS.items():
        if not Path(path).exists():
            print(f"skipping {title}: {path} missing"); continue
        data = CocoDetectionDataset(path, "data/images", size=512)
        truths, dets = [], []
        with torch.no_grad():
            for k in range(len(data)):
                image, target = data[k]
                truths.append(target); dets.append(decode(model(image[None]))[0])
        m50, per50 = map_at_50(truths, dets, NAMES)
        m30, per30 = map_at(truths, dets, 0.3)
        rec, fps = analyse(truths, dets)
        report[title] = {"images": len(data), "mAP@0.5": round(m50, 3), "per item @0.5": {k: round(v, 3) for k, v in per50.items()},
                         "mAP@0.3": round(m30, 3), "per item @0.3": {k: round(v, 3) for k, v in per30.items()},
                         "95% interval for mAP@0.5": bootstrap(truths, dets), "recall ceiling": rec, "false boxes at app cut-offs": fps}
        print(json.dumps({title: report[title]}, indent=1), flush=True)
    report["automatic labels vs hand-checked (31 photos)"] = label_quality()
    report["training schedule (final run)"] = schedule()
    print(json.dumps({k: report[k] for k in list(report)[-2:]}, indent=1))
    Path("outputs/error_breakdown.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:])
