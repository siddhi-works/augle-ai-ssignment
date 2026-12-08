"""Test-time augmentation: mirrored and rescaled views, merged per class.

Usage: python eval_tta.py runs/best.pt [more checkpoints]
Reports validation mAP@0.5 with a single pass and with TTA.
"""
import json
import sys
from pathlib import Path

import torch
from torchvision.ops import batched_nms, box_iou

from dataset import CocoDetectionDataset
from train import CenterDetector, decode, map_at_50

BASE = 512
SIZES = (384, 512, 640)
IOU = 0.55


def fuse(parts):
    """Weighted box fusion of several (boxes, scores, labels) sets."""
    boxes = torch.cat([p[0] for p in parts])
    scores = torch.cat([p[1] for p in parts])
    labels = torch.cat([p[2] for p in parts])
    keep = batched_nms(boxes, scores, labels, IOU)
    new_boxes, new_scores = [], []
    for i in keep.tolist():
        same = (labels == labels[i]) & (box_iou(boxes[i:i + 1], boxes)[0] > IOU)
        weight = scores[same]
        new_boxes.append((boxes[same] * weight[:, None]).sum(0) / weight.sum())
        # boxes that several views agree on keep a high score
        top = weight.topk(min(len(parts), len(weight))).values
        new_scores.append(top.sum() / len(parts))
    return torch.stack(new_boxes), torch.stack(new_scores), labels[keep]


@torch.no_grad()
def evaluate_checkpoint(path, annotations="data/annotations.json"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    coco = json.loads(Path(annotations).read_text(encoding="utf-8"))
    val = set(json.loads(Path("data/val_files.json").read_text()))
    ids = [i["id"] for i in coco["images"] if i["file_name"] in val]
    state = torch.load(path, map_location=device)
    model = CenterDetector(len(coco["categories"])).to(device).eval()
    model.load_state_dict(state["model"])
    data = {s: CocoDetectionDataset(annotations, "data/images",
                                    image_ids=ids, size=s) for s in SIZES}
    single, merged, truths = [], [], []
    for k in range(len(ids)):
        parts = []
        for size in SIZES:
            image, target = data[size][k]
            if size == BASE:
                truths.append(target)
            for flip in (False, True):
                view = image.flip(-1) if flip else image
                output = model(view[None].to(device))
                boxes, scores, labels = decode(output)[0]
                if flip:
                    boxes = torch.stack([size - boxes[:, 2], boxes[:, 1],
                                         size - boxes[:, 0], boxes[:, 3]], 1)
                parts.append((boxes * (BASE / size), scores, labels))
                if size == BASE and not flip:
                    single.append(parts[-1])
        merged.append(fuse(parts))
    names = data[BASE].class_names
    result = {"checkpoint": str(path), "val_images": len(ids)}
    for title, dets in (("single_pass", single), ("tta", merged)):
        score, per_class = map_at_50(truths, dets, names)
        result[title] = {"map50": round(score, 4), "per_class": per_class}
    return result


if __name__ == "__main__":
    for checkpoint in sys.argv[1:]:
        print(json.dumps(evaluate_checkpoint(checkpoint)), flush=True)
