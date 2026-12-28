"""Study: which cut-offs have the best F1 on validation, at 384 px (camera) and 512 px (photos)?

A study only. It never changes what the app uses: the active cut-offs are in
config/app_cutoffs.json, which is edited by hand, with the reason for the choice.

    python analysis/app_cutoffs.py [weights]            best cut-offs on validation
    python analysis/app_cutoffs.py [weights] --report   and their scores on the test sets

Chosen on the 170 Atharion validation photos only, through the app's own path
(demo.detect, single pass, then drop_duplicate_people), with the engine the app
uses (ONNX when its files match the weights). Rule, fixed before looking: per
class and size, the cut-off from 0.10 to 0.80 (steps of 0.05) with the highest
F1; among cut-offs within 0.005 of that F1, the highest (fewer false alarms).

A box is right when IoU >= 0.5 with an unused labelled box of its class, taken
in score order. A box on a "don't know" area of its class counts neither way.
Writes every table to outputs/app_cutoffs_<hash>_study.json, or to --out. An
existing file is not overwritten without --overwrite. --report adds the test sets (Atharion test, 31 hand-checked photos, SH17 validation) at the
chosen and at the old cut-offs; they are not used for choosing.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo  # noqa: E402
from train import CenterDetector  # noqa: E402

GRID = [round(0.10 + 0.05 * k, 2) for k in range(15)]  # 0.10 ... 0.80
FLOOR = 0.05
OLD = {"person": 0.30, "hard hat": 0.40, "safety vest": 0.40}  # the original cut-offs, for comparison
STATUS = "experimental: not used by the app, whose cut-offs are in config/app_cutoffs.json"
VALID = ("atharion_valid", "data_ext/atharion_valid.json")
TESTS = {"atharion_test": "data_ext/test.json", "own31_hand": "data_ext/val_gold.json",
         "sh17_val": "data_tests/sh17_val.json"}
ZERO = {name: 0.0 for name in demo.NAMES}


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def labels_of(coco):
    """Per photo file: labelled boxes and "don't know" areas per class, as [x1, y1, x2, y2]."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    out = {i["id"]: (i["file_name"], {n: [] for n in demo.NAMES}, {n: [] for n in demo.NAMES}) for i in coco["images"]}
    for a in coco["annotations"]:
        name = names.get(a["category_id"])
        if name not in demo.NAMES or a.get("iscrowd"):
            continue
        x, y, w, h = a["bbox"]
        out[a["image_id"]][2 if a.get("ignore") else 1][name].append([x, y, x + w, y + h])
    return list(out.values())


def judge(found, truth, unknown, name, cutoff):
    """Right boxes, wrong boxes and missed objects of one class in one photo."""
    boxes = sorted((d for d in found if d["label"] == name and d["score"] >= cutoff), key=lambda d: -d["score"])
    used, tp, fp = set(), 0, 0
    for d in boxes:
        free = [(iou(d["box"], t), k) for k, t in enumerate(truth) if k not in used]
        best = max((f for f in free if f[0] >= 0.5), default=None)
        if best:
            used.add(best[1])
            tp += 1
        elif not any(iou(d["box"], u) >= 0.5 for u in unknown):
            fp += 1
    return tp, fp, len(truth) - len(used)


def table(rows, cutoffs_by_name=None):
    """Per class and cut-off: counts, precision, recall, F1 and false boxes per photo."""
    out = {}
    for name in demo.NAMES:
        for cut in ([cutoffs_by_name[name]] if cutoffs_by_name else GRID):
            tp = fp = fn = 0
            for found, truth, unknown in rows:
                a, b, c = judge(found, truth[name], unknown[name], name, cut)
                tp, fp, fn = tp + a, fp + b, fn + c
            p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            out.setdefault(name, {})[str(cut)] = {
                "tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4),
                "f1": round(2 * p * r / max(p + r, 1e-9), 4), "false_per_photo": round(fp / max(len(rows), 1), 3)}
    return out


def choose(per_cut):
    """Highest F1; among cut-offs within 0.005 of it, the highest cut-off."""
    best = max(row["f1"] for row in per_cut.values())
    return max(float(cut) for cut, row in per_cut.items() if row["f1"] >= best - 0.005)


def run(engine, path, size):
    rows = []
    for file_name, truth, unknown in labels_of(json.loads(Path(path).read_text(encoding="utf-8"))):
        image = cv2.cvtColor(cv2.imread(str(Path("data/images") / file_name)), cv2.COLOR_BGR2RGB)
        found = demo.drop_duplicate_people(demo.detect(engine, image, FLOOR, tta=False, size=size, shift=ZERO))
        rows.append((found, truth, unknown))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", nargs="?", default=str(demo.DEFAULT_WEIGHTS))
    parser.add_argument("--report", action="store_true", help="also score the chosen cut-offs on the test sets")
    parser.add_argument("--out", help="default: outputs/app_cutoffs_<hash>_study.json")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing study")
    args = parser.parse_args(argv)
    weights = Path(args.weights)
    digest = demo.check_weights(weights, demo.DEFAULT_SHA256 if weights == demo.DEFAULT_WEIGHTS else None)
    out = Path(args.out or f"outputs/app_cutoffs_{digest[:12]}_study.json")
    if out.resolve() == demo.CUTOFFS.resolve():
        raise SystemExit("--out is the app's own configuration; a study may not write there")
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; use --overwrite or another --out")
    state = torch.load(weights, map_location="cpu")
    model = CenterDetector(len(demo.NAMES))
    model.load_state_dict(state["model"])
    model.eval()
    onnx = demo.load_onnx(weights, demo.model_version(weights, state), model)
    engine = onnx or model
    study = {"status": STATUS, "weights": weights.as_posix(), "sha256": digest, "engine": "onnx" if onnx else "pytorch",
             "rule": "per class and size: highest F1 on validation; within 0.005 of it, the highest cut-off",
             "grid": GRID, "old_cutoffs": OLD, "sizes": {}}
    chosen = {}
    for size in demo.SINGLE_SIZES:
        rows = run(engine, VALID[1], size)
        tables = table(rows)
        chosen[str(size)] = {name: choose(tables[name]) for name in demo.NAMES}
        study["sizes"][str(size)] = {"validation": tables, "chosen": chosen[str(size)],
                                     "at_chosen": table(rows, chosen[str(size)]), "at_old": table(rows, OLD)}
        print(size, "chosen", chosen[str(size)], flush=True)
    if args.report:  # after choosing: the test sets cannot change the study's choice
        for size in demo.SINGLE_SIZES:
            study["sizes"][str(size)]["tests"] = {}
            for title, path in TESTS.items():
                rows = run(engine, path, size)
                study["sizes"][str(size)]["tests"][title] = {"photos": len(rows), "at_chosen": table(rows, chosen[str(size)]),
                                                             "at_old": table(rows, OLD)}
            print(size, "tests done", flush=True)
    out.write_text(json.dumps(study, indent=1), encoding="utf-8")
    print(f"wrote {out}; the app's cut-offs in {demo.CUTOFFS} are unchanged")


if __name__ == "__main__":
    main()
