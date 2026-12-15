"""Measure inference-time tricks with the saved model (no retraining).

As run on 8 Dec on the 239-photo checkpoint (runs/best.pt then), on the 31
validation photos with automatic labels, before NMS existed in train.decode.
Kept as run; the weights path and decode behaviour have since changed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou

sys.path.insert(0, ".")
from dataset import CocoDetectionDataset  # noqa: E402
from train import CenterDetector, decode, map_at_50  # noqa: E402

BASE = 512
coco = json.loads(Path("data/annotations.json").read_text(encoding="utf-8"))
val = set(json.loads(Path("data/val_files.json").read_text()))
ids = [i["id"] for i in coco["images"] if i["file_name"] in val]
state = torch.load("runs/best.pt", map_location="cpu")
model = CenterDetector(3)
model.load_state_dict(state["model"])
model.eval()


def predictions(size, flip):
    """Per-image detections mapped back to the 512 canvas."""
    data = CocoDetectionDataset("data/annotations.json", "data/images",
                                image_ids=ids, size=size)
    out, truths = [], []
    for k in range(len(data)):
        image, target = data[k]
        if flip:
            image = image.flip(-1)
        with torch.no_grad():
            boxes, scores, labels = decode(model(image[None]))[0]
        if flip:
            boxes = boxes[:, [2, 1, 0, 3]] * torch.tensor([-1.0, 1, -1, 1]) + torch.tensor([size, 0.0, size, 0])
        out.append((boxes * (BASE / size), scores, labels))
        truths.append(target)
    return out, truths


def fuse(runs, limit, weighted):
    """Merge several prediction sets: NMS, or weighted box fusion."""
    merged = []
    for parts in zip(*runs):
        boxes = torch.cat([p[0] for p in parts])
        scores = torch.cat([p[1] for p in parts])
        labels = torch.cat([p[2] for p in parts])
        keep = batched_nms(boxes, scores, labels, limit)
        if not weighted:
            merged.append((boxes[keep], scores[keep], labels[keep]))
            continue
        new_boxes, new_scores = [], []
        for i in keep.tolist():
            same = (labels == labels[i]) & (box_iou(boxes[i:i + 1], boxes)[0] > limit)
            weight = scores[same]
            new_boxes.append((boxes[same] * weight[:, None]).sum(0) / weight.sum())
            # reward boxes that several views agree on
            top = weight.topk(min(len(parts), len(weight))).values
            new_scores.append(top.sum() / len(parts))
        merged.append((torch.stack(new_boxes), torch.stack(new_scores), labels[keep]))
    return merged


views = {}
for size in (384, 512, 640, 768):
    for flip in (False, True):
        views[(size, flip)], truth_at = predictions(size, flip)
        if size == BASE and not flip:
            truths = truth_at
names = ["person", "hard hat", "safety vest"]
plans = [
    ("baseline (submitted)", [(512, False)], None, False),
    ("NMS only", [(512, False)], 0.6, False),
    ("640 input + NMS", [(640, False)], 0.6, False),
    ("768 input + NMS", [(768, False)], 0.6, False),
    ("flip TTA, fused", [(512, False), (512, True)], 0.55, True),
    ("flip + 512,640 fused", [(s, f) for s in (512, 640) for f in (False, True)], 0.55, True),
    ("flip + 384,512,640 fused", [(s, f) for s in (384, 512, 640) for f in (False, True)], 0.55, True),
    ("flip + 512,640,768 fused", [(s, f) for s in (512, 640, 768) for f in (False, True)], 0.55, True),
]
rows = []
for title, keys, limit, weighted in plans:
    runs = [views[k] for k in keys]
    dets = runs[0] if limit is None else fuse(runs, limit, weighted)
    score, per_class = map_at_50(truths, dets, names)
    rows.append({"method": title, "map50": round(score, 4), **per_class})
    print(json.dumps(rows[-1]), flush=True)
Path(sys.argv[1]).write_text(json.dumps(rows))
