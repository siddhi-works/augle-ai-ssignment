"""Adds further labelled sets to a training list; writes a new folder and copies no photos.

Usage: python merge_sets.py --base data_v3 --add carried=<folder> dresden=<folder> --out data_v4
Each folder holds annotations.json, with "labeled" for every photo (the classes that were labelled there). The name is
the "dataset" for --mix. Validation photos stay those of the base. A photo whose file name is known already stops the merge.
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def merge(base, sets):
    """base: COCO dict. sets: name -> COCO dict. Returns one COCO dict with the classes of the base."""
    classes = {c["name"]: c["id"] for c in base["categories"]}
    images, annotations = list(base["images"]), list(base["annotations"])
    names = {i["file_name"] for i in images}
    photo, label = max(i["id"] for i in images), max(a["id"] for a in annotations)
    for name, extra in sets.items():
        old, ids = {c["id"]: c["name"] for c in extra["categories"]}, {}
        for i in extra["images"]:
            if i["file_name"] in names:
                raise ValueError(f"{i['file_name']} ({name}) is there already")
            if unknown := set(i["labeled"]) - set(classes):
                raise ValueError(f"{name}: unknown classes {sorted(unknown)}")
            names.add(i["file_name"])
            photo += 1
            ids[i["id"]] = photo
            images.append({**i, "id": photo, "dataset": name})
        labeled = {i["id"]: i["labeled"] for i in extra["images"]}
        for a in extra["annotations"]:
            if old[a["category_id"]] in labeled[a["image_id"]]:  # labels of a class that is not taught are left out
                label += 1
                annotations.append({**a, "id": label, "image_id": ids[a["image_id"]], "category_id": classes[old[a["category_id"]]]})
    return {**base, "images": images, "annotations": annotations}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=Path("data_v3"))
    parser.add_argument("--add", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists already: choose another name")

    def read(folder):
        return json.loads((Path(folder) / "annotations.json").read_text(encoding="utf-8"))
    new = merge(read(args.base), {name: read(folder) for name, folder in (a.split("=", 1) for a in args.add)})
    args.out.mkdir(parents=True)
    (args.out / "annotations.json").write_text(json.dumps(new), encoding="utf-8")
    (args.out / "val_files.json").write_bytes((args.base / "val_files.json").read_bytes())
    print(Counter(i["dataset"] for i in new["images"]))


if __name__ == "__main__":
    main()
