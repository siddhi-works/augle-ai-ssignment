"""Precision and recall of one checkpoint at several score cut-offs.

    python analysis/cutoff_study.py --weights models/ppe_cnn_round2_D.pt \
        --sha256 413c53fdbf3ae40497c8fe5495a6a1443bb43348c41f2b534d7e4d0b48c630f3

The checkpoint is never chosen for you: --weights is required, and with --sha256
a different file stops the run instead of being scored. The result goes to
outputs/cutoff_study_<first 12 hash characters>.json unless --out says otherwise,
so the study of the round-1 model (outputs/final_cutoff_study.json, made with
--weights runs/best.pt --out outputs/final_cutoff_study.json) stays as it is.

Needs data_ext/ from prepare_atharion.py and data_ext/val_gold.json.
"atharion_valid" are the 170 images the epoch was picked on; cut-offs are read
from there, not from the test set. A box is right when IoU >= 0.5 with an unused
box of the same class, taken in score order: a second box on the same object
counts as wrong.
"""
import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path

import torch
from torchvision.ops import box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import CocoDetectionDataset  # noqa: E402
from train import CenterDetector, decode, map_at_50  # noqa: E402

NAMES = ["person", "hard hat", "safety vest"]
GRID = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]
SIZE = 512
SETS = {"atharion_valid": "data_ext/atharion_valid.json", "atharion_test": "data_ext/test.json",
        "own31_hand": "data_ext/val_gold.json"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(path, expected=None):
    """The model in `path` and its hash. A missing file or a different hash stops the run."""
    if not Path(path).is_file():
        raise SystemExit(f"{path} does not exist")
    found = sha256(path)
    if expected and found != expected.lower():
        raise SystemExit(f"{path} has sha256 {found}, expected {expected}")
    state = torch.load(path, map_location="cpu")
    model = CenterDetector(len(NAMES))
    model.load_state_dict(state["model"])
    return model.eval(), found


def write_atharion_valid():
    """The 170 validation photos as their own file, from the frozen list of names."""
    if Path(SETS["atharion_valid"]).exists():
        return
    coco = json.loads(Path("data_ext/annotations.json").read_text(encoding="utf-8"))
    names = set(json.loads(Path("data_ext/val_files.json").read_text()))
    images = [i for i in coco["images"] if i["file_name"] in names]
    ids = {i["id"] for i in images}
    Path(SETS["atharion_valid"]).write_text(json.dumps({
        **coco, "images": images, "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]}))


def count_at(truths, detections, class_index, cutoff):
    """Right boxes, wrong boxes and missed objects of one class at one cut-off."""
    tp = fp = fn = 0
    for target, (boxes, scores, labels) in zip(truths, detections):
        truth = target["boxes"][target["labels"] == class_index]
        keep = (labels == class_index) & (scores >= cutoff)
        found = boxes[keep][scores[keep].argsort(descending=True)]
        used = set()
        if len(truth) and len(found):
            iou = box_iou(found, truth)
            for i in range(len(found)):
                free = [(float(iou[i, g]), g) for g in range(len(truth)) if g not in used and iou[i, g] >= 0.5]
                if free:
                    used.add(max(free)[1])
                    tp += 1
                else:
                    fp += 1
        else:
            fp += len(found)
        fn += len(truth) - len(used)
    return tp, fp, fn


def manifest(path, data):
    """What exactly was scored: photo names (and their hash) and labels per class."""
    files = sorted(info["file_name"] for info in data.images)
    labels = {name: 0 for name in NAMES}
    for anns in data.annotations.values():
        for a in anns:
            if a["category_id"] > 0:
                labels[NAMES[data.label_map[a["category_id"]]]] += 1
    return {"file": path, "photos": len(files), "labels": labels,
            "names_sha256": hashlib.sha256("\n".join(files).encode()).hexdigest()}


def study(model, path):
    data = CocoDetectionDataset(path, "data/images", size=SIZE)
    detections, truths = [], []
    with torch.no_grad():
        for k in range(len(data)):
            image, target = data[k]
            detections.append(decode(model(image[None]))[0])
            truths.append(target)
    table = {}
    for c, name in enumerate(NAMES):
        for cutoff in GRID:
            tp, fp, fn = count_at(truths, detections, c, cutoff)
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            f = 2 * p * r / max(p + r, 1e-9)
            table[f"{name}@{cutoff}"] = [round(p, 3), round(r, 3), round(f, 3), tp + fp]
    score, per_class = map_at_50(truths, detections, NAMES)
    return table, {"mAP50": round(score, 4), "per_class": per_class}, manifest(path, data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="checkpoint to score; nothing is assumed")
    parser.add_argument("--sha256", help="stop unless the checkpoint has exactly this hash")
    parser.add_argument("--out", help="default: outputs/cutoff_study_<hash>.json")
    args = parser.parse_args(argv)
    model, digest = load_checkpoint(args.weights, args.sha256)
    print(f"{args.weights} sha256 {digest}", flush=True)
    write_atharion_valid()
    defaults = {k: v.default for k, v in inspect.signature(decode).parameters.items() if v.default is not v.empty}
    out = {"about": {"weights": Path(args.weights).as_posix(), "sha256": digest, "input_size": SIZE,
                     "decode": defaults, "match": "IoU >= 0.5, one box per object, in score order",
                     "sets": {}, "ap50": {}}}
    for title, path in SETS.items():
        table, ap, listed = study(model, path)
        out[title] = table
        out["about"]["sets"][title], out["about"]["ap50"][title] = listed, ap
        print(title, "done", listed["photos"], ap, flush=True)
    target = Path(args.out or f"outputs/cutoff_study_{digest[:12]}.json")
    target.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
