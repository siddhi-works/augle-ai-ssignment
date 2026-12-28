"""Do the small pretrained detectors pass the marks fixed in decisions.md, D94?

Usage: python analysis/pass_marks.py --reference <folder of RT-DETR's boxes> name=<folder> [name=<folder>]
Each folder holds teacher_atharion_test.json, teacher_sfchd_unseen.json and teacher_sh17_val.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photo_detector import LABELS, iou, without_jackets  # noqa: E402
from teacher import class_state, map50, subset  # noqa: E402

HAT = 2


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def shown(rows):
    """The boxes as the app shows them: no vest where a surer hi-vis jacket box is. Nothing changes for a detector without that class."""
    photos = {}
    for r in rows:
        photos.setdefault(r["image_id"], []).append({**r, "label": LABELS[r["category_id"] - 1]})
    return [r for boxes in photos.values() for r in without_jackets(boxes)]


def hats(coco, found):
    """Every hat box from the surest down: (score, right or not), and the number of labelled hats."""
    truth = {i["id"]: [a["bbox"] for a in coco["annotations"] if a["image_id"] == i["id"] and a["category_id"] == HAT
                       and not a.get("ignore")] for i in coco["images"]}
    used, rows = set(), []
    for r in sorted((r for r in found if r["category_id"] == HAT and r["image_id"] in truth), key=lambda r: -r["score"]):
        overlaps = iou(r["bbox"], truth[r["image_id"]]) if truth[r["image_id"]] else []
        free = [(o, k) for k, o in enumerate(overlaps) if o >= 0.5 and (r["image_id"], k) not in used]
        if free:
            used.add((r["image_id"], max(free)[1]))
        rows.append((r["score"], bool(free)))
    return rows, sum(map(len, truth.values()))


def unmatched_at(rows, right_wanted):
    """Wrong hat boxes at the highest cut-off that finds this many hats."""
    right = wrong = 0
    for score, ok in rows:
        right, wrong = right + ok, wrong + (not ok)
        if right >= right_wanted:
            return wrong, round(score, 3)
    return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", default="outputs/pass_marks.json")
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    test, plants, sh17 = read("data_ext/test.json"), read("data_tests/sfchd_unseen.json"), read("data_tests/sh17_val.json")
    names = set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    clean = subset(test, [i["id"] for i in test["images"] if i["file_name"] in names])
    ids = {i["id"] for i in clean["images"]}
    rows, count = hats(sh17, read(Path(args.reference) / "teacher_sh17_val.json"))
    wanted = sum(ok for score, ok in rows if score >= 0.5)  # RT-DETR at its cut-off for hats
    report = {}
    for name, folder in [("RT-DETR", args.reference), *(m.split("=", 1) for m in args.models)]:
        raw = {s: read(Path(folder) / f"teacher_{s}.json") for s in ("atharion_test", "sfchd_unseen", "sh17_val")}
        boxes = {s: shown(rows) for s, rows in raw.items()}
        mine, before = ([r for r in b["atharion_test"] if r["image_id"] in ids] for b in (boxes, raw))
        wrong, cut = unmatched_at(hats(sh17, boxes["sh17_val"])[0], wanted)
        report[name] = {"mAP50, no overlap found": round(map50(clean, mine), 3),
                        "the same before the jacket rule": round(map50(clean, before), 3),
                        "per item": {k: v["ap50"] for k, v in class_state(clean, mine).items()},
                        "person AP50, plant cameras": class_state(plants, boxes["sfchd_unseen"])["person"]["ap50"],
                        f"unmatched hats when {wanted} of {count} are found": wrong, "hat score there": cut}
    limit = report["RT-DETR"][f"unmatched hats when {wanted} of {count} are found"]
    for name, r in report.items():
        wrong = r[f"unmatched hats when {wanted} of {count} are found"]
        r["passes"] = {"photos >= 0.75": r["mAP50, no overlap found"] >= 0.75, "plants >= 0.85": r["person AP50, plant cameras"] >= 0.85,
                       "hats": wrong is not None and wrong <= limit}
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
