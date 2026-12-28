"""Join our data and the public sets into one training file.

Usage: python -P build_mix.py [public images folder] [--sets chv_train chv_valid sh17_train]

Writes data_mix/annotations.json and data_mix/val_files.json (the same 170
Atharion validation photos as round 1, so scores stay comparable) and
data_mix/dropped.json (training photos removed as copies of test photos).

Every image gets a "dataset" field (own, atharion, chv, sh17 ...), which
train.py --mix uses to set each dataset's share of an epoch.

Never trained on, kept for testing only:
  Atharion test, my 31 hand-checked photos, chv_test, sh17_val, and all of
  SFCHD (real plant cameras the model has never seen; person only).
A public training photo that is a near-copy (dHash) of any of these, or of
an Atharion validation photo, is dropped. Own and Atharion training photos
stay as in round 1 (so round 1 A remains the control), except helmets that are
not hard hats (helmet_review.json). Those that copy a test photo are marked
"test_copy" (5 Atharion photos) and the teacher skips them.
"""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analysis.check_public import duplicates  # noqa: E402
from paths import STORE  # noqa: E402
from prepare_public import apply_helmet_review, load  # noqa: E402

TESTS = ["chv_test", "sh17_val", "sfchd_train", "sfchd_val"]


# --------------------------------------------------------------------- helpers
def dataset_of(name, file_name):
    """"chv_train" -> "chv"; "ext" (round 1's data) holds own and Atharion photos."""
    if name == "ext":
        return "atharion" if file_name.startswith("ath_") else "own"
    return name.split("_")[0]


# ------------------------------------------------------------------------- run
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", nargs="?", default=f"{STORE}/ppe_datasets")
    parser.add_argument("--sets", nargs="+", default=["chv_train", "chv_valid", "sh17_train",
                                                              "hfppe_train", "hfppe_valid", "hfppe_test"])
    parser.add_argument("--out", default="data_mix")
    args = parser.parse_args()
    public = Path(args.public) / "images"
    if overlap := set(args.sets) & set(TESTS):
        raise SystemExit(f"{sorted(overlap)} are test sets; they are never trained on")

    # 1. What we train on and what we test on: (name, labels, photo folder)
    train = [("ext", load(ROOT / "data_ext/annotations.json"), ROOT / "data/images")]
    train += [(name, load(ROOT / f"data_pub/{name}.json"), public) for name in args.sets]
    tests = [("ath_test", load(ROOT / "data_ext/test.json"), ROOT / "data/images"),
             ("test_own_hand31", load(ROOT / "data/val_gold.json"), ROOT / "data/images")]
    tests += [(name, load(ROOT / f"data_pub/{name}.json"), public)
              for name in TESTS if (ROOT / f"data_pub/{name}.json").exists()]

    # 2. Near-copies between a training photo and a test photo (or the validation photos).
    val_names = set(load(ROOT / "data_ext/val_files.json"))
    test_names = {name for name, _, _ in tests}
    pairs, _, hashed = duplicates(train + tests)
    print(f"hashed {hashed} photos, {len(pairs)} near-copy pairs")
    copies_of_tests, ext_copies = set(), set()
    for pair in pairs:
        first, second = (p.split("/", 1) for p in (pair["a"], pair["b"]))
        for (name, file), (other, other_file) in ((first, second), (second, first)):
            if file in val_names or (other not in test_names and other_file not in val_names):
                continue
            if name in args.sets:
                copies_of_tests.add(file)
            elif name == "ext" and other_file not in val_names:
                ext_copies.add(file)

    # 3. Join everything, with new image and box numbers
    mix = {"images": [], "annotations": [], "categories": train[0][1]["categories"]}
    used_names = set()
    for name, coco, _ in train:
        new_id = {}
        for image in coco["images"]:
            file_name = image["file_name"]
            if file_name in used_names:
                raise SystemExit(f"file name {file_name} appears twice; images share one folder")
            used_names.add(file_name)
            if file_name in copies_of_tests:
                continue
            new_id[image["id"]] = len(mix["images"]) + 1
            entry = {**image, "id": new_id[image["id"]], "dataset": dataset_of(name, file_name)}
            if file_name in ext_copies:
                entry["test_copy"] = True
            mix["images"].append(entry)
        for ann in coco["annotations"]:
            if ann["image_id"] in new_id and ann["category_id"] > 0:  # category 0: ignore with no class
                mix["annotations"].append({**ann, "id": len(mix["annotations"]) + 1,
                                           "image_id": new_id[ann["image_id"]]})

    # 4. train.py reads one image folder: put our own and Atharion photos next to the public ones
    copied = 0
    for image in train[0][1]["images"]:
        target = public / image["file_name"]
        if not target.exists():
            shutil.copy2(ROOT / "data/images" / image["file_name"], target)
            copied += 1
    missing = [i["file_name"] for i in mix["images"] if not (public / i["file_name"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} photos missing in {public}, e.g. {missing[:3]}")
    print(f"copied {copied} own/Atharion photos into {public}; train with --images \"{public}\"")

    # 5. Hard hats only. Atharion too labels cycle, rafting and baseball helmets and caps
    # as helmets; data_ext itself stays as it was, because the final model learned from it.
    mix, counts = apply_helmet_review(mix)
    print(f"helmet review: {counts}")

    # 6. Save
    out = ROOT / args.out
    out.mkdir(exist_ok=True)
    (out / "annotations.json").write_text(json.dumps(mix), encoding="utf-8")
    (out / "val_files.json").write_text(json.dumps(sorted(val_names)), encoding="utf-8")
    (out / "dropped.json").write_text(json.dumps(sorted(copies_of_tests), indent=1), encoding="utf-8")
    counts = dict(Counter(i["dataset"] for i in mix["images"]))
    print(f"{out / 'annotations.json'}: {len(mix['images'])} images, {len(mix['annotations'])} boxes, "
          f"dropped {len(copies_of_tests)} copies of test photos, marked {len(ext_copies)} own/Atharion copies | {counts}")


if __name__ == "__main__":
    main()
