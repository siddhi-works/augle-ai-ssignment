"""The one look at the closed holdout: 122 CHV photos without a match in the training data (decisions.md, D92 and D97).

Usage: python analysis/final_holdout.py --choice "<which model was chosen, and why>" --models name=<weights> [...] [--halves name ...] [--join name=a+b] --compare new:old [...]
Weights: a folder of a pretrained detector, a .pt of version 2 or a .pt of the first own CNN.
--halves: these models also look at two enlarged halves of every photo (D98).
It runs once: with a result file in place it stops. The choice is written down first and saved with the scores.
The boxes of every model are saved next to the result, so that later questions need no second look.
Whole scenes are resampled for the intervals, the same ones for every model.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.compare_models import NAMES, average_precision  # noqa: E402
from analysis.paired_photos import interval, matches  # noqa: E402
from analysis.pass_marks import read, shown  # noqa: E402
from analysis.together import joined  # noqa: E402
from paths import STORE  # noqa: E402
from photo_detector import surest, whole_and_halves  # noqa: E402

HOLDOUT, FOLDER = "data_scene/eval_holdout.json", f"{STORE}/ppe_datasets/images"


def back_to_photo(boxes, info, size):
    """Corner boxes of the square network frame -> (x, y, w, h) in the photo's pixels."""
    fit = size / max(info["width"], info["height"])
    shift = torch.tensor([(size - info["width"] * fit) / 2, (size - info["height"] * fit) / 2] * 2)
    limit = torch.tensor([info["width"], info["height"]] * 2, dtype=torch.float32)
    corners = ((boxes - shift) / fit).clamp(min=0).minimum(limit)
    return torch.cat([corners[:, :2], corners[:, 2:] - corners[:, :2]], 1).tolist()


def first_cnn(weights, truth, folder, size=512):
    """Boxes of the first own CNN."""
    from dataset import CocoDetectionDataset
    from train import CenterDetector, decode
    model = CenterDetector(3)
    model.load_state_dict(torch.load(weights, map_location="cpu")["model"])
    model.eval()
    data = CocoDetectionDataset(truth, folder, size=size)
    rows = []
    with torch.no_grad():
        for k, info in enumerate(data.images):
            boxes, scores, labels = decode(model(data[k][0][None]))[0]
            rows += [{"image_id": info["id"], "category_id": int(c) + 1, "bbox": b, "score": float(s)}
                     for b, s, c in zip(back_to_photo(boxes, info, size), scores, labels)]
    return rows


def with_halves(weights, coco, folder):
    from transformers import AutoModelForObjectDetection, RTDetrImageProcessor
    model, processor = AutoModelForObjectDetection.from_pretrained(weights).eval(), RTDetrImageProcessor.from_pretrained(weights)
    return [{**r, "image_id": i["id"]} for i in coco["images"]
            for r in whole_and_halves(model, processor, cv2.cvtColor(cv2.imread(str(Path(folder) / i["file_name"])), cv2.COLOR_BGR2RGB))[1]]


def boxes_of(weights, coco, truth, folder, halves=False):
    if halves:
        return with_halves(weights, coco, folder)
    device = torch.device("cpu")
    if not str(weights).endswith(".pt"):
        from transformers import AutoModelForObjectDetection, RTDetrImageProcessor
        from teacher import predict
        return predict(AutoModelForObjectDetection.from_pretrained(weights), RTDetrImageProcessor.from_pretrained(weights), coco, folder, device)
    if not any(k.startswith("context.") for k in torch.load(weights, map_location="cpu", weights_only=True)["model"]):
        return first_cnn(weights, truth, folder)
    from finetune_v2 import load, predict
    model, _, size = load(weights, device)
    return predict(model, coco, folder, size, device, workers=0)


def only(rows, item):
    """The matches of one item."""
    nothing = (np.zeros(0), np.zeros(0, bool), 0)
    return [[photo[k] if k == item else nothing for k in range(len(NAMES))] for photo in rows]


def score(coco, found, pairs):
    """found: name -> boxes as the detectors give them. They are scored as the app shows them (jacket rule). pairs: (new, old), the comparisons that were fixed before."""
    scenes = defaultdict(list)
    for k, i in enumerate(coco["images"]):
        scenes[i["scene"]].append(k)
    groups, everything = list(scenes.values()), list(range(len(coco["images"])))
    ids = [i["id"] for i in coco["images"]]
    ready = {name: matches(coco, shown(rows), ids) for name, rows in found.items()}
    report = {}
    for name, m in ready.items():
        report[name] = {"mAP50": round(average_precision(m, everything), 3),
                        "the same before the jacket rule": round(average_precision(matches(coco, found[name], ids), everything), 3),
                        "per item": {item: round(average_precision(only(m, k), everything), 3) for k, item in enumerate(NAMES)}}
    differences = {f"{new} minus {old}, 95% interval": [round(v, 3) for v in interval(ready[old], ready[new], groups)] for new, old in pairs}
    return {"photos": len(everything), "scenes": len(groups), "models": report, "differences": differences}


def names_checked(models, halves, joins, compare):
    """Every name must exist: a misspelt one would silently score another setup. Returns name=weights, name=parts and new:old as pairs."""
    weights = dict(m.split("=", 1) for m in models)
    parts = {name: p.split("+") for name, p in (j.split("=", 1) for j in joins)}
    pairs = [tuple(c.split(":")) for c in compare]
    if unknown := {*halves, *(p for ps in parts.values() for p in ps)} - set(weights):
        raise ValueError(f"no such model: {sorted(unknown)}")
    if unknown := {n for pair in pairs for n in pair} - {*weights, *parts}:
        raise ValueError(f"cannot compare {sorted(unknown)}")
    if whole := {p for ps in parts.values() for p in ps} - set(halves):
        raise ValueError(f"joined, but without halves: {sorted(whole)}")
    if len(weights) != len(models) or any(len(pair) != 2 for pair in pairs):
        raise ValueError("a name is used twice, or a comparison is not new:old")
    if missing := [w for w in weights.values() if not Path(w).exists()]:
        raise ValueError(f"not found: {missing}")
    return weights, parts, pairs


def one_box_each(rows):
    """One box per object, without halves: how much of a gain is only the removal of double boxes?"""
    photos = defaultdict(list)
    for r in rows:
        photos[r["image_id"]].append(r)
    return [r for boxes in photos.values() for r in surest(boxes)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--halves", nargs="*", default=[])
    parser.add_argument("--join", nargs="*", default=[])
    parser.add_argument("--choice", required=True)
    parser.add_argument("--compare", nargs="+", required=True)
    parser.add_argument("--images", default=FOLDER)
    parser.add_argument("--truth", default=HOLDOUT, help="another file only for a rehearsal, with another --out")
    parser.add_argument("--out", type=Path, default=Path("outputs/final_holdout.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists: the holdout has been opened already")
    weights, parts, pairs = names_checked(args.models, args.halves, args.join, args.compare)
    coco = read(args.truth)
    if missing := [i["file_name"] for i in coco["images"] if not (Path(args.images) / i["file_name"]).exists()]:
        parser.error(f"{len(missing)} photos missing, such as {missing[0]}")
    torch.set_num_threads(4)
    found = {name: boxes_of(w, coco, args.truth, args.images, name in args.halves) for name, w in weights.items()}
    for name, of in parts.items():
        found[name] = joined([found[p] for p in of])
    for old in {old for new, old in pairs if new in parts}:  # reported beside it, decides nothing
        found[f"{old}, one box per object"] = one_box_each(found[old])
    args.out.with_name(args.out.stem + "_boxes.json").write_text(json.dumps(found), encoding="utf-8")  # first: they cannot be made again
    report = {"choice, written before": args.choice, **score(coco, found, pairs)}
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
