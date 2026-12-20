"""Precision and recall of the final model at several score cut-offs.

Run as it was run: python analysis/cutoff_study.py  (from the repo root, with
runs/best.pt, data_ext/ from prepare_atharion.py and data/val_gold.json).
Writes outputs/final_cutoff_study.json. "atharion_valid" are the 170 images the
epoch was picked on; cut-offs were read from there, not from the test set.
A box is right when IoU >= 0.5 with an unused box of the same class.
"""
import json
from pathlib import Path

import torch

if not Path("data_ext/atharion_valid.json").exists():
    coco = json.loads(Path("data_ext/annotations.json").read_text(encoding="utf-8"))
    names = set(json.loads(Path("data_ext/val_files.json").read_text()))
    imgs = [i for i in coco["images"] if i["file_name"] in names]
    ids = {i["id"] for i in imgs}
    Path("data_ext/atharion_valid.json").write_text(json.dumps({
        **coco, "images": imgs,
        "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}))
from torchvision.ops import box_iou
from dataset import CocoDetectionDataset
from train import CenterDetector, decode
state = torch.load("runs/best.pt", map_location="cpu"); model = CenterDetector(3); model.load_state_dict(state["model"]); model.eval()
names = ["person", "hard hat", "safety vest"]; GRID = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]
out = {}
for title, path in (("atharion_valid", "data_ext/atharion_valid.json"), ("atharion_test", "data_ext/test.json"), ("own31_hand", "data_ext/val_gold.json")):
    data = CocoDetectionDataset(path, "data/images", size=512)
    dets, truths = [], []
    for k in range(len(data)):
        image, target = data[k]
        with torch.no_grad(): dets.append(decode(model(image[None]))[0]); truths.append(target)
    res = {}
    for c, name in enumerate(names):
        for th in GRID:
            tp = fp = fn = 0
            for t, (boxes, scores, labels) in zip(truths, dets):
                gt = t["boxes"][t["labels"] == c]; keep = (labels == c) & (scores >= th)
                pb, ps = boxes[keep], scores[keep]; order = ps.argsort(descending=True); pb = pb[order]
                used = set()
                if len(gt) and len(pb):
                    iou = box_iou(pb, gt)
                    for i in range(len(pb)):
                        j = int(iou[i].argmax()) if iou[i].numel() else -1
                        cand = [(float(iou[i, g]), g) for g in range(len(gt)) if g not in used and iou[i, g] >= 0.5]
                        if cand: used.add(max(cand)[1]); tp += 1
                        else: fp += 1
                else: fp += len(pb)
                fn += len(gt) - len(used)
            p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-9)
            res[f"{name}@{th}"] = [round(p, 3), round(r, 3), round(f, 3), tp + fp]
    out[title] = res; print(title, "done", len(data), flush=True)
json.dump(out, open("outputs/final_cutoff_study.json", "w"))
