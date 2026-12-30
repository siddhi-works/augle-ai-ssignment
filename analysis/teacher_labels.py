"""Labels in three states for the new photos (decisions.md, D140), from the boxes of a teacher and of a second detector.

    python analysis/teacher_labels.py --teacher boxes_1.jsonl boxes_2.jsonl --second pool_boxes.json --people 0.6 0.7 0.8 --hats 0.8 --out data_v9

- sure: the teacher's score lies in a band that passed the check by a person, and the second detector has the same box. It teaches object and box.
- doubtful: every other find of the teacher from 0.2, a find of the second detector from 0.5 that the teacher does not share, and a helmet that people
  marked but that has no sure hat. The place costs nothing.
- nothing seen: background.

A kind without a passed band keeps the labels of today. Vests and hi-vis jackets stay unknown in these photos.
The old photos with a "don't know" place are taken out, because the runs before did not use them either.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from photo_detector import iou, surest

BANDS = (0.6, 0.7, 0.8)
KINDS = {1: "person", 2: "hard hat"}


def band(score):
    """The band of a score: the largest of BANDS that it reaches, or None."""
    return max((b for b in BANDS if score >= b), default=None)


def same(box, others, least=0.5):
    return len(others) > 0 and iou(np.array(box), np.array(others)).max() >= least


def middle_inside(box, mark):
    x, y = box[0] + box[2] / 2, box[1] + box[3] / 2
    return mark[0] <= x <= mark[0] + mark[2] and mark[1] <= y <= mark[1] + mark[3]


def three_states(teacher, second, passed, marks=()):
    """(sure boxes, doubtful boxes) of one kind in one photo. teacher and second: rows with bbox and score; passed: the bands that may teach."""
    finds = [r for r in surest(teacher) if r["score"] >= 0.2]
    confirming = [r["bbox"] for r in second if r["score"] >= 0.3]
    sure = [r["bbox"] for r in finds if band(r["score"]) in passed and same(r["bbox"], confirming)]
    doubtful = [r["bbox"] for r in finds if r["bbox"] not in sure]
    doubtful += [r["bbox"] for r in second if r["score"] >= 0.5 and not same(r["bbox"], [f["bbox"] for f in finds])]
    return sure, doubtful + [list(m) for m in marks if not any(middle_inside(b, m) for b in sure)]


def build(coco, photos, passed):
    """The new COCO file. photos: {file: {"teacher", "second", "marks", "info"}}, info: width, height and author; passed: {kind: bands}."""
    vague = {a["image_id"] for a in coco["annotations"] if a.get("ignore") or a["category_id"] <= 0}
    images = [dict(i) for i in coco["images"] if i["id"] not in vague]
    of = {i["file_name"]: i for i in images}
    free = max(i["id"] for i in coco["images"]) + 1
    for name in sorted(set(photos) - set(of)):
        images.append({"id": free, "file_name": name, **photos[name]["info"], "source": "hh", "labeled": [], "dataset": "hardhats", "verified": "machine"})
        of[name], free = images[-1], free + 1
    taught = {k for k, bands in passed.items() if bands}
    kept = {i["id"] for i in images}
    new = {of[n]["id"] for n in photos}
    rows = [a for a in coco["annotations"] if a["image_id"] in kept and not (a["image_id"] in new and a["category_id"] in taught)]
    number, count = max(a["id"] for a in coco["annotations"]) + 1, Counter()
    for name, p in photos.items():
        image = of[name]
        image["labeled"] = [k for k in KINDS.values() if k in {KINDS[t] for t in taught} or k in image["labeled"]]
        for kind in sorted(taught):
            finds = [[r for r in p[w] if r["category_id"] == kind] for w in ("teacher", "second")]
            for state, boxes in zip(("sure", "doubtful"), three_states(*finds, passed[kind], p["marks"] if kind == 2 else ())):
                for x, y, w, h in boxes:
                    rows.append({"id": number, "image_id": image["id"], "category_id": kind, "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0, **({"ignore": 1} if state == "doubtful" else {})})
                    number += 1
                count[KINDS[kind], state] += len(boxes)
    return {**coco, "images": images, "annotations": rows, "doubtful": "costs nothing"}, count


def main():
    from analysis.new_sites import helmets
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path("data_v7"))
    parser.add_argument("--teacher", type=Path, nargs="+", required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--people", type=float, nargs="*", default=[], choices=BANDS)
    parser.add_argument("--hats", type=float, nargs="*", default=[], choices=BANDS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    known, second = helmets(), json.loads(args.second.read_text(encoding="utf-8"))
    teacher = {e["file"]: e["whole"] for f in args.teacher for e in map(json.loads, f.read_text(encoding="utf-8").splitlines())}
    if set(teacher) != set(second):
        raise SystemExit(f"the teacher saw {len(teacher)} photos, the second detector {len(second)}")
    coco = json.loads((args.labels / "annotations.json").read_text(encoding="utf-8"))
    info = {i["file_name"]: i for split in ("train", "valid", "test") for i in json.loads(Path(f"data_pub/hh_{split}.json").read_text(encoding="utf-8"))["images"]}
    photos = {n: {"teacher": teacher[n], "second": second[n]["found"][0], "marks": known[n][1], "info": {k: info[n][k] for k in ("width", "height", "author")}} for n in teacher}
    new, count = build(coco, photos, {1: set(args.people), 2: set(args.hats)})
    args.out.mkdir(exist_ok=False)
    (args.out / "annotations.json").write_text(json.dumps(new), encoding="utf-8")
    for name in ("val_files.json", "mix.json"):
        (args.out / name).write_bytes((args.labels / name).read_bytes())
    print(len(new["images"]), "photos,", dict(count))


if __name__ == "__main__":
    main()
