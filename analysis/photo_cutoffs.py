"""Study: which cut-offs should the photo detector of the app use? (decisions.md, D99)

Usage: python analysis/photo_cutoffs.py <folder of the chosen detector's boxes> [--out outputs/photo_cutoffs_study.json]
The folder holds teacher_atharion_test.json, teacher_sfchd_unseen.json and teacher_sh17_val.json, made the way the app
works (whole photo and halves, joined if it is a pair). A study only: config/photo_cutoffs.json is edited by hand.

Rule: all photos are counted together. A person's cut-off has the highest F2 (finding counts twice as much, because a person
who is not found hides a violation), a hat's and a vest's the highest F1. Of cut-offs within 0.005 of the best, the lowest is
taken for a person and the highest for a hat or vest, because a hat that is not there hides a violation too.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pass_marks import read, shown  # noqa: E402
from photo_detector import LABELS, iou  # noqa: E402

SETS = {"43 photos": ("atharion_test", "data_ext/test.json"), "plant cameras": ("sfchd_unseen", "data_tests/sfchd_unseen.json"),
        "SH17": ("sh17_val", "data_tests/sh17_val.json")}
GRID = [round(0.10 + 0.05 * k, 2) for k in range(15)]
BETA = {"person": 2.0, "hard hat": 1.0, "safety vest": 1.0}


def outcomes(coco, found, item, photos):
    """Boxes of one item from the surest down as (score, right or not), and the number of labelled ones.
    A box on a "don't know" area counts neither way."""
    truth, unknown = {}, {}
    for a in coco["annotations"]:
        if a["category_id"] == item and a["image_id"] in photos:
            (unknown if a.get("ignore") or a.get("iscrowd") else truth).setdefault(a["image_id"], []).append(a["bbox"])
    used, rows = set(), []
    for r in sorted((r for r in found if r["category_id"] == item and r["image_id"] in photos), key=lambda r: -r["score"]):
        image = r["image_id"]
        free = [(o, k) for k, o in enumerate(iou(r["bbox"], truth.get(image, []))) if o >= 0.5 and (image, k) not in used]
        if free:
            used.add((image, max(free)[1]))
        elif (iou(r["bbox"], unknown.get(image, [])) >= 0.5).any():
            continue
        rows.append((r["score"], bool(free)))
    return rows, sum(map(len, truth.values()))


def at(rows, count, cut, beta):
    """Precision, recall and F-beta at one cut-off."""
    kept = [ok for score, ok in rows if score >= cut]
    right = sum(kept)
    p, r = right / max(len(kept), 1), right / max(count, 1)
    return {"precision": round(p, 3), "recall": round(r, 3), "F": round((1 + beta ** 2) * p * r / max(beta ** 2 * p + r, 1e-9), 4)}


def choose(scores, item):
    """scores: {cut-off: F}. Near ties go to the side that hides fewer violations."""
    near = [cut for cut, f in scores.items() if f >= max(scores.values()) - 0.005]
    return min(near) if item == "person" else max(near)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/photo_cutoffs_study.json"))
    args = parser.parse_args()
    clean = set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    found = {}
    for title, (name, path) in SETS.items():
        coco = read(path)
        keep = {i["id"] for i in coco["images"] if title != "43 photos" or i["file_name"] in clean}
        found[title] = coco, shown(read(args.folder / f"teacher_{name}.json")), keep
    study = {"boxes": args.folder.name, "rule": __doc__.split("Rule: ")[1].strip(), "chosen": {}, "at chosen": {}, "F": {}}
    for item, beta in BETA.items():
        number = LABELS.index(item) + 1
        sets = {title: outcomes(coco, rows, number, keep) for title, (coco, rows, keep) in found.items()}
        sets = {title: rows for title, rows in sets.items() if rows[1]}
        sets["all"] = [r for rows, _ in sets.values() for r in rows], sum(count for _, count in sets.values())
        scores = {cut: at(*sets["all"], cut, beta)["F"] for cut in GRID}
        cut = choose(scores, item)
        study["chosen"][item], study["F"][item] = cut, scores
        study["at chosen"][item] = {title: {"labelled": rows[1], **at(*rows, cut, beta)} for title, rows in sets.items()}
        print(item, cut, json.dumps(study["at chosen"][item]))
    args.out.write_text(json.dumps(study, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
