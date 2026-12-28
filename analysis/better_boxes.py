"""What would version 2 score if only its boxes were better? CPU, saved boxes only.

    python analysis/better_boxes.py

Every box of version 2 keeps its class and score. Its position is replaced
- "borrowed": by the box of RT-DETR of the same class that overlaps it most, if that is at least 0.3 (no labels used);
- "from the label": by the label of the same class that overlaps it most, if at least 0.3 (the upper limit).
Also: who is right about the objects that version 2 finds only at IoU 0.3 to 0.5, and the same swap the other way round.
Writes outputs/better_boxes.json.
"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pass_marks import read, shown  # noqa: E402
from paths import STORE  # noqa: E402
from photo_detector import iou, surest  # noqa: E402
from teacher import class_state, subset  # noqa: E402

V2, RTDETR = f"{STORE}/PPE_v2_finetune/result/runs_v2/boxes", f"{STORE}/PPE_round3/halves_rtdetr/whole"


def per_photo(rows):
    found = defaultdict(list)
    for r in rows:
        found[r["image_id"], r["category_id"]].append(r)
    return found


def moved(rows, sources, least=0.3):
    """The same boxes at the place of the source box they overlap most."""
    result = []
    for r in rows:
        boxes = [s["bbox"] for s in sources[r["image_id"], r["category_id"]]]
        overlap = iou(r["bbox"], boxes) if boxes else np.zeros(1)
        result.append({**r, "bbox": boxes[int(overlap.argmax())]} if overlap.max() >= least else r)
    return [r for photo in per_photo(result).values() for r in surest(photo, 0.9)]  # two boxes moved to one place are one box


def scores(coco, rows):
    state = {k: round(100 * v["ap50"], 1) for k, v in class_state(coco, rows).items() if any(a["category_id"] == ["person", "hard hat", "safety vest"].index(k) + 1 for a in coco["annotations"])}
    return {**state, "mean": round(float(np.mean(list(state.values()))), 1)}


def one_set(job):
    coco, own, other = job
    ids = {i["id"] for i in coco["images"]}
    own, other = ([r for r in shown([r for r in rows if r["image_id"] in ids]) if r["category_id"] < 4] for rows in (own, other))
    labels = per_photo([a for a in coco["annotations"] if not a.get("ignore")])
    result = {"version 2": scores(coco, own), "boxes borrowed from RT-DETR": scores(coco, moved(own, per_photo(other))),
                    "boxes from the label": scores(coco, moved(own, labels)), "RT-DETR": scores(coco, other),
                    "RT-DETR, boxes from the label": scores(coco, moved(other, labels))}
    mine, theirs, near = per_photo(own), per_photo(other), defaultdict(lambda: [0, 0, 0])
    for (photo, item), truths in labels.items():
        for t in truths:
            best, rival = (max(iou(t["bbox"], [r["bbox"] for r in b[photo, item]]), default=0) for b in (mine, theirs))
            if 0.3 <= best < 0.5:
                near[item][0] += 1
                near[item][1] += int(rival >= 0.5)
                near[item][2] += int(0.3 <= rival < 0.5)
    result["only near (0.3 to 0.5) in version 2: objects, right in RT-DETR, near there too"] = {str(k): v for k, v in sorted(near.items())}
    return result


def main():
    test = read("data_ext/test.json")
    clean = set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    test = subset(test, [i["id"] for i in test["images"] if i["file_name"] in clean])
    holdout = read("outputs/final_holdout_boxes.json")
    sets = {"43 photos": (test, read(f"{V2}/teacher_atharion_test.json"), read(f"{RTDETR}/teacher_atharion_test.json")),
            "plant": (coco := read("data_tests/sfchd_unseen.json"), read(f"{V2}/teacher_sfchd_unseen.json"), read(f"{RTDETR}/teacher_sfchd_unseen.json")),
            "final test (used up)": (read("data_scene/eval_holdout.json"), holdout["version 2"], holdout["RT-DETR"])}
    with ProcessPoolExecutor(3) as pool:
        report = dict(zip(sets, pool.map(one_set, sets.values())))
    print(json.dumps(report, indent=1))
    Path("outputs/better_boxes.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
