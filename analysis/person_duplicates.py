"""Why was person AP low? Duplicates, poor fit and NMS sweep on the Atharion test set.

As run on 9 Dec: python analysis/person_duplicates.py <checkpoint>, from a folder
with data_ext/test.json (made by prepare_atharion.py). Written before NMS was
added to train.decode, so decode() was called raw and NMS applied here.
Not cleaned up; kept as run.
"""
import sys, torch
from torchvision.ops import box_iou, nms
from dataset import CocoDetectionDataset
from train import CenterDetector, decode, map_at_50
data = CocoDetectionDataset("data_ext/test.json", "data/images", size=512)
state = torch.load(sys.argv[1], map_location="cpu")
model = CenterDetector(3); model.load_state_dict(state["model"]); model.eval()
truths, dets = [], []
for k in range(len(data)):
    image, target = data[k]
    with torch.no_grad():
        dets.append(decode(model(image[None]))[0])
    truths.append(target)
total = 0; found = {0.3: 0, 0.5: 0, 0.7: 0}; drawn = 0; dup = 0; bad = 0; loose = 0
for t, (boxes, scores, labels) in zip(truths, dets):
    gt = t["boxes"][t["labels"] == 0]
    pred = boxes[(labels == 0) & (scores >= 0.3)]
    total += len(gt); drawn += len(pred)
    if len(gt) and len(pred):
        iou = box_iou(gt, pred)
        for th in found:
            found[th] += int((iou.max(1).values >= th).sum())
        best_gt = iou.max(0).values
        good = int((iou.max(1).values >= 0.5).sum())
        dup += max(0, int((best_gt >= 0.5).sum()) - good)
        loose += int(((best_gt >= 0.2) & (best_gt < 0.5)).sum())
        bad += int((best_gt < 0.2).sum())
    else:
        bad += len(pred)
print(f"people {total}, boxes drawn {drawn}")
print("people found at IoU:", {k: f"{v/total:.0%}" for k, v in found.items()})
print(f"drawn boxes: duplicates {dup}, roughly right place but poor fit {loose}, background {bad}")
for limit in (None, 0.6, 0.5, 0.4):
    out = []
    for boxes, scores, labels in dets:
        keep = torch.arange(len(boxes))
        if limit:
            keep = torch.cat([torch.where(labels == c)[0][nms(boxes[labels == c], scores[labels == c], limit)] for c in range(3)])
        out.append((boxes[keep], scores[keep], labels[keep]))
    score, per = map_at_50(truths, out, ["person", "hard hat", "safety vest"])
    print(f"NMS {limit}: mAP {score:.4f} person {per['person']} hat {per['hard hat']} vest {per['safety vest']}")
