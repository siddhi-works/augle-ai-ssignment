"""Makes the third version of the training labels (data_v3/) from data_scene/. The old files are not changed.

Why (decisions.md, D95): many hi-vis jackets were labelled "safety vest", and many real vests, hats and people had no label.
Crops were chosen by a detector and an image-text model, and then judged one by one by eye; the verdicts are in the repairs file.
1. Hi-vis garments with sleeves get a class of their own, "hi-vis jacket".
2. Labels on something else are removed.
3. Clearly missing people, hard hats, vests and jackets get a label.
4. Where the eye could not tell, the photo does not teach that class ("labeled" leaves it out).
Validation photos keep their old labels.
"""
import argparse
import copy
import json
from collections import Counter
from pathlib import Path

CLASSES = ["person", "hard hat", "safety vest", "hi-vis jacket"]
GARMENTS = CLASSES[2:]


def overlap(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h) if w > 0 and h > 0 else 0.0


def repair(coco, repairs, untouched=()):
    """coco: the old labels. repairs: see main(). untouched: file names whose labels must stay. Returns new labels and a list of changes."""
    new, changes = copy.deepcopy(coco), []
    new["categories"] = [{"id": k + 1, "name": name} for k, name in enumerate(CLASSES)]
    photos = {i["id"]: i for i in new["images"]}
    frozen = {i["id"] for i in new["images"] if i["file_name"] in set(untouched)}
    for photo in photos.values():
        labeled = list(photo.get("labeled", CLASSES[:3]))
        photo["labeled"] = labeled + (["hi-vis jacket"] if "safety vest" in labeled and photo["id"] not in frozen else [])

    def note(what, image, **more):
        if image in frozen:
            raise ValueError(f"{photos[image]['file_name']} is a validation photo: its labels stay")
        changes.append({"what": what, "photo": photos[image]["file_name"], **more})

    def not_known(image, names, why):
        note(f"{' and '.join(names)} not taught: {why}", image)
        photos[image]["labeled"] = [n for n in photos[image]["labeled"] if n not in names]

    by_id = {a["id"]: a for a in new["annotations"]}
    drop = set()
    for what in ("jackets", "not_garments", "doubtful_labels"):
        for number in repairs[what]:
            a = by_id[number]
            if a["category_id"] != 3:
                raise ValueError(f"label {number} is not a vest")
            if what == "jackets":
                a["category_id"] = 4
                note("vest is a hi-vis jacket", a["image_id"], label=number, box=a["bbox"])
            else:
                drop.add(number)
                note("vest label removed", a["image_id"], label=number, box=a["bbox"])
                if what == "doubtful_labels":
                    not_known(a["image_id"], GARMENTS, "a label is in doubt")
    number, added = max(by_id), {}
    for name, rows in repairs["add"].items():
        for image, box in rows:
            others = added.setdefault((image, name), [])
            if any(overlap(box, b) > 0.5 for b in others):
                continue
            others.append(box)
            number += 1
            new["annotations"].append({"id": number, "image_id": image, "category_id": CLASSES.index(name) + 1, "bbox": box,
                                       "area": box[2] * box[3], "iscrowd": 0, "segmentation": []})
            note(f"new {name}", image, label=number, box=box)
    for key, names in (("garments", GARMENTS), ("hats", ["hard hat"]), ("jackets", ["hi-vis jacket"])):
        for image in repairs["unknown"][key]:
            not_known(image, names, "something without a label is in doubt")
    # a box of a class that is not taught in its photo is no label
    new["annotations"] = [a for a in new["annotations"] if a["id"] not in drop
                          and (a["category_id"] <= 0 or CLASSES[a["category_id"] - 1] in photos[a["image_id"]]["labeled"])]
    return new, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=Path("data_scene"))
    parser.add_argument("--repairs", type=Path, default=Path("config/label_repairs_v3.json"),
                        help="label ids: jackets, not_garments, doubtful_labels; add: class -> [image, box]; unknown: garments/hats/jackets -> images")
    parser.add_argument("--out", type=Path, default=Path("data_v3"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists already: choose another name")
    coco, repairs, val = (json.loads(p.read_text(encoding="utf-8")) for p in
                          (args.base / "annotations.json", args.repairs, args.base / "val_files.json"))
    new, changes = repair(coco, repairs, val)
    args.out.mkdir(parents=True)
    (args.out / "annotations.json").write_text(json.dumps(new), encoding="utf-8")
    (args.out / "val_files.json").write_bytes((args.base / "val_files.json").read_bytes())
    (args.out / "changes.json").write_text(json.dumps(changes, indent=1), encoding="utf-8")
    print(Counter(c["what"] for c in changes))
    print("photos", Counter(i["dataset"] for i in new["images"]))
    print("labels", Counter(CLASSES[a["category_id"] - 1] for a in new["annotations"] if a["category_id"] > 0))
    print("photos that teach", Counter(n for i in new["images"] for n in i["labeled"]))


if __name__ == "__main__":
    main()
