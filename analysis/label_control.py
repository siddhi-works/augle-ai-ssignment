"""How good are the automatic labels of analysis/new_sites.py? The same steps on photos that people labelled and no model was trained on. CPU.

    python analysis/label_control.py detect     boxes of the photo pair, saved per photo
    python analysis/label_control.py report     writes outputs/label_control.json

Photos: the hand-checked development set without its altered pictures (77) and the used-up CHV test (122).
Right: a labelled object of the same kind overlaps by at least 0.5. Missed: a labelled object without a sure box and without a
"don't know" area, because only that teaches a detector something wrong.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import scene_manifest as sm  # noqa: E402
from analysis.new_sites import PAIR, WORK, joined  # noqa: E402
from photo_detector import iou  # noqa: E402

ROWS, KINDS = WORK / "control_boxes.jsonl", {1: "person", 2: "hard hat", 3: "safety vest"}


def truth():
    """{set: {photo: its labels}}"""
    altered, sets = set(sm.read("data/check_set_photos.json")["altered"]), {}
    for name, path in (("development set", "data_check/annotations.json"), ("CHV test", "data_scene/eval_holdout.json")):
        coco = sm.read(path)
        files = {i["id"]: i["file_name"] for i in coco["images"] if i["file_name"] not in altered}
        sets[name] = {f: [] for f in files.values()}
        for a in coco["annotations"]:
            if a["image_id"] in files:
                sets[name][files[a["image_id"]]].append(a)
    return sets


def detect():
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    from photo_detector import look
    torch.set_num_threads(6)
    done = {json.loads(line)["file"] for line in ROWS.read_text(encoding="utf-8").splitlines()} if ROWS.exists() else set()
    pair = [(AutoModelForObjectDetection.from_pretrained(f).eval(), AutoImageProcessor.from_pretrained(f)) for f in PAIR]
    with ROWS.open("a", encoding="utf-8") as out:
        for name in (n for photos in truth().values() for n in photos if n not in done):
            image = cv2.cvtColor(sm.photo(name), cv2.COLOR_BGR2RGB)
            out.write(json.dumps({"file": name, "found": [look(m, p, [image], 0.1)[0] for m, p in pair]}) + "\n")
            out.flush()


def count(labels, sure, doubt, kind):
    """(sure boxes, right ones, labelled objects, missed ones) in one photo. Unclear labels count neither for nor against."""
    real = [a["bbox"] for a in labels if a["category_id"] == kind and not a.get("ignore")]
    unclear = [a["bbox"] for a in labels if a["category_id"] == kind and a.get("ignore")]
    boxes, free, right, judged = sorted((s for s in sure if s["category_id"] == kind), key=lambda s: -s["score"]), set(range(len(real))), 0, 0
    for s in boxes:
        over = iou(s["bbox"], real) if real else []
        best = max(free, key=lambda k: over[k], default=None)
        if best is not None and over[best] >= 0.5:
            free.discard(best)
            right, judged = right + 1, judged + 1
        elif not (unclear and max(iou(s["bbox"], unclear)) >= 0.5):
            judged += 1
    areas = [d["bbox"] for d in doubt if d["category_id"] == kind or (kind == 3 and d["category_id"] == 4)]
    missed = sum(not (areas and max(iou(real[k], areas)) >= 0.5) for k in free)
    return judged, right, len(real), missed


def report():
    found, result, draw = {}, {}, np.random.default_rng(0)
    for line in ROWS.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        found[r["file"]] = joined(r["found"])
    for name, photos in truth().items():
        photos = {f: a for f, a in photos.items() if f in found}
        for kind, label in KINDS.items():
            rows = np.array([count(a, *found[f], kind) for f, a in photos.items()])
            some = rows[draw.integers(0, len(rows), (2000, len(rows)))].sum(1)
            share = lambda top, below: [round(100 * float(v), 1) for v in (top(rows.sum(0)) / below(rows.sum(0)), *np.percentile(top(some.T) / below(some.T), [2.5, 97.5]))]
            result.setdefault(f"{name} ({len(photos)} photos)", {})[label] = {
                "sure boxes": int(rows[:, 0].sum()), "right %": share(lambda r: r[1], lambda r: r[0]),
                "labelled": int(rows[:, 2].sum()), "missed without a don't know area %": share(lambda r: r[3], lambda r: r[2])}
    Path("outputs/label_control.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    {"detect": detect, "report": report}[sys.argv[1]]()
