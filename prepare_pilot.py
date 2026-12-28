"""The training list of the pilot run with new varied photos (decisions.md, D107, D108 and D110): data_v5 plus photos of "Hard Hats".

    python prepare_pilot.py      reads the boxes and the photo list of analysis/new_sites.py, writes data_v7/

The new labels are automatic and no person checked them, so a photo teaches a kind only where the rule of D107 trusts it:
- people, if every labelled helmet is on a found person, no person is in doubt and no two people share their only hat
- hats, if the same helmets were found as in the collection and none is in doubt
- vests and hi-vis jackets never: the photo teaches nothing about them
"""
import json
from collections import Counter
from pathlib import Path

from analysis import new_sites, scene_manifest as sm

BASE, OUT = Path("data_v5"), Path("data_v7")
NAME, SHARE = "hardhats", 0.20  # share of the draws, about the share of the photos; fixed before any run
OLD_MIX = {"atharion": 0.21, "chv": 0.26, "sh17": 0.28, "hfppe": 0.10, "carried": 0.10, "dresden": 0.05}


def shares_a_hat(people, hats):
    """True if two person boxes have the same hat and one of them has no other: often one worker with two boxes."""
    worn = [{k for k, (x, y, w, h) in enumerate(hats) if px <= x + w / 2 <= px + pw and py <= y + h / 2 <= py + 0.35 * ph} for px, py, pw, ph in people]
    return any(a & b and min(len(a), len(b)) == 1 for k, a in enumerate(worn) for b in worn[:k])


def taught(sure, doubt, helmets):
    """(kinds this photo may teach, their boxes)"""
    fine = new_sites.trusted(sure, doubt, helmets)
    boxes = {c: [r["bbox"] for r in sure if r["category_id"] == c] for c in (1, 2)}
    fine["person"] = fine["person"] and not shares_a_hat(boxes[1], boxes[2])
    kinds = [k for k in ("person", "hard hat") if fine[k]]
    return kinds, [(c, b) for c, k in ((1, "person"), (2, "hard hat")) if k in kinds for b in boxes[c]]


def main():
    coco, known = sm.read(BASE / "annotations.json"), new_sites.helmets()
    chosen = set(sm.read(new_sites.WORK / "all_new_photos.json"))
    if chosen & {i["file_name"] for i in coco["images"]} or chosen & set(sm.read(new_sites.WORK / "must_catch.json")["new"]):
        raise SystemExit("a new photo is already in the list or is a copy of a test photo")
    info = {i["file_name"]: i for split in ("train", "valid", "test") for i in sm.read(f"data_pub/hh_{split}.json")["images"]}
    photo, box, count = max(i["id"] for i in coco["images"]), max(a["id"] for a in coco["annotations"]), Counter()
    with (new_sites.WORK / "gpu/result/boxes.jsonl").open(encoding="utf-8") as lines:
        for r in map(json.loads, lines):
            if r["file"] not in chosen:
                continue
            kinds, boxes = taught(*new_sites.joined(r["found"]), known[r["file"]][1])
            if not kinds:
                count["photos that teach nothing"] += 1
                continue
            photo += 1
            count.update(["photos", *kinds])
            coco["images"].append({**info[r["file"]], "id": photo, "dataset": NAME, "labeled": kinds, "verified": "machine"})
            for c, (x, y, w, h) in boxes:
                box += 1
                count[f"boxes: {'person' if c == 1 else 'hard hat'}"] += 1
                coco["annotations"].append({"id": box, "image_id": photo, "category_id": c, "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0,
                                            "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]})
    OUT.mkdir(exist_ok=True)
    (OUT / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    (OUT / "val_files.json").write_bytes((BASE / "val_files.json").read_bytes())
    mix = ",".join(f"{k}={v * (1 - SHARE):.3f}" for k, v in OLD_MIX.items()) + f",{NAME}={SHARE:.3f}"
    (OUT / "mix.json").write_text(json.dumps(mix), encoding="utf-8")
    print(dict(count), "| all photos:", len(coco["images"]), "| mix:", mix)


if __name__ == "__main__":
    main()
