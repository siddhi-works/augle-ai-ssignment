"""How often does a model call something a hard hat that is not one?

Usage: python -P analysis/false_hats.py MODEL [MODEL ...] [--out outputs/false_hats.json]
MODEL is a checkpoint or a detections file, as in compare_models.py. mAP hides
this error, so it is counted on the 300 SH17 validation photos (never trained
on; many caps, sun hats and turbans): photos with a hard-hat box that covers no
labelled hard hat, at two score levels. The same is counted for vests.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.compare_models import load_set, model_detections  # noqa: E402

ITEMS = {1: "hard hat", 2: "safety vest"}


def false_alarms(detections, truths, item, score):
    """(photos with a false alarm, false boxes, true boxes found) for one item,
    counting the model's boxes with at least this score."""
    photos = false_boxes = found = 0
    for (boxes, scores, labels), truth in zip(detections, truths):
        predicted = boxes[(labels == item) & (scores >= score)]
        known = truth["boxes"][truth["labels"] == item]
        unsure = truth["ignore_boxes"][truth["ignore_labels"] == item]
        # a box is false if it covers neither a labelled object nor a "don't know" area
        allowed = torch.cat([known, unsure])
        wrong = (int((box_iou(predicted, allowed).max(1).values < 0.3).sum())
                 if len(predicted) and len(allowed) else len(predicted))
        photos += wrong > 0
        false_boxes += wrong
        if len(predicted) and len(known):
            found += int((box_iou(known, predicted).max(1).values >= 0.3).sum())
    return photos, false_boxes, found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--out", default="outputs/false_hats.json")
    parser.add_argument("--limit", type=int, help="only the first photos (code check)")
    args = parser.parse_intermixed_args()
    data, truths = load_set("sh17_val", args.limit)
    report = {}
    for model in args.models:
        detections = model_detections(model, "sh17_val", data)
        for item, name in ITEMS.items():
            total = sum(int((t["labels"] == item).sum()) for t in truths)
            for score in (0.3, 0.5):
                photos, boxes, found = false_alarms(detections, truths, item, score)
                row = {"photos": len(truths), "photos with a false alarm": photos, "false boxes": boxes,
                       "labelled boxes found": f"{found} of {total}"}
                report.setdefault(model, {})[f"{name}, score >= {score}"] = row
                print(model, name, score, json.dumps(row), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
