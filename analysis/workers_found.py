"""How many of the 398 workers on 300 plant-camera photos are found at the same number of false boxes?

Usage: python analysis/workers_found.py name=<folder> [name=<folder> ...] [--out outputs/workers_found.json]
Each folder holds teacher_sfchd_unseen.json. Some "false" boxes are people without a label, so all numbers are a little too strict.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pass_marks import iou, read  # noqa: E402

TRUTH, SMALL = "data_tests/sfchd_unseen.json", 0.15  # small: under 15% of the photo's height


def outcomes(coco, found):
    """Person boxes from the surest down: (score, matched worker's share of the photo height, or None if it is false)."""
    height = {i["id"]: i["height"] for i in coco["images"]}
    truth, used, rows = {}, set(), []
    for a in coco["annotations"]:
        if a["category_id"] == 1 and not a.get("ignore"):
            truth.setdefault(a["image_id"], []).append(a["bbox"])
    for r in sorted((r for r in found if r["category_id"] == 1), key=lambda r: -r["score"]):
        people = truth.get(r["image_id"], [])
        free = [(o, k) for k, o in enumerate(iou(r["bbox"], people) if people else []) if o >= 0.5 and (r["image_id"], k) not in used]
        if free:
            used.add((r["image_id"], max(free)[1]))
        rows.append((r["score"], people[max(free)[1]][3] / height[r["image_id"]] if free else None))
    return rows, [b[3] / height[i] for i, boxes in truth.items() for b in boxes]


def at_false(rows, limit):
    """Workers found, small ones among them, and the score, just before one false box more than `limit`."""
    seen, false, last = [], 0, 1.0
    for score, share in rows:
        false += share is None
        if false > limit:
            break
        last = score
        if share is not None:
            seen.append(share)
    return {"found": len(seen), "small": sum(s < SMALL for s in seen), "score": round(last, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--out", type=Path, default=Path("outputs/workers_found.json"))
    args = parser.parse_args()
    coco, report = read(TRUTH), {}
    for name, folder in (m.split("=", 1) for m in args.models):
        rows, people = outcomes(coco, read(Path(folder) / "teacher_sfchd_unseen.json"))
        report[name] = {"workers": len(people), "small workers": sum(p < SMALL for p in people), **{f"{n} false boxes": at_false(rows, n) for n in (50, 100, 150)}}
        print(name, json.dumps(report[name]))
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
