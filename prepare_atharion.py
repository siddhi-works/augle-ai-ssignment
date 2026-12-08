"""Mix the human-labelled Atharion PPE set into our training data.

Run from the project folder: python prepare_atharion.py <folder>
<folder>/ath holds the train, valid and test splits of Atharion PPE v1.0.
Writes:
  data_ext/annotations.json  training = our photos (minus our validation) + Atharion train
                             plus Atharion valid, used to pick the best epoch
  data_ext/val_files.json    the Atharion valid file names
  data_ext/test.json         Atharion test, never used in training
  data_ext/val_auto.json     our 31 validation photos with automatic labels
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

from collect_and_annotate import validate

source = Path(sys.argv[1]) / "ath"
Path("data_ext").mkdir(exist_ok=True)
ours = json.loads(Path("data/annotations.json").read_text(encoding="utf-8"))
held = set(json.loads(Path("data/val_files.json").read_text()))
categories = ours["categories"]
names = {c["id"]: c["name"] for c in categories}
next_image = max(i["id"] for i in ours["images"])
next_ann = max(a["id"] for a in ours["annotations"])


def convert(split):
    """YOLO labels (0 Person, 1 Hardhat, 2 Safety Vest) -> COCO ids 1, 2, 3."""
    global next_image, next_ann
    images, annotations = [], []
    for picture in sorted((source / split / "images").iterdir()):
        label = source / split / "labels" / (picture.stem + ".txt")
        data = cv2.imread(str(picture))
        if data is None or not label.exists():
            continue
        height, width = data.shape[:2]
        name = f"ath_{split}_{picture.name}"
        shutil.copy(picture, Path("data/images") / name)
        next_image += 1
        images.append({"id": next_image, "file_name": name, "width": width,
                       "height": height, "author": name})
        for line in label.read_text().split("\n"):
            values = line.split()
            if len(values) != 5:
                continue
            c = int(values[0]) + 1
            cx, cy, w, h = (float(v) for v in values[1:])
            x1, x2 = max(0.0, (cx - w / 2) * width), min(width, (cx + w / 2) * width)
            y1, y2 = max(0.0, (cy - h / 2) * height), min(height, (cy + h / 2) * height)
            if c not in names or x2 - x1 < 2 or y2 - y1 < 2:
                continue
            next_ann += 1
            annotations.append({
                "id": next_ann, "image_id": next_image, "category_id": c,
                "iscrowd": 0, "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]]})
    print(split, len(images), "images",
          dict(Counter(names[a["category_id"]] for a in annotations)))
    return images, annotations


def write(path, images, annotations):
    Path(path).write_text(json.dumps(
        {"images": images, "annotations": annotations,
         "categories": categories}), encoding="utf-8")
    validate(path)


held_authors = {i.get("author") for i in ours["images"]
                if i["file_name"] in held} - {None, "", "unknown"}
train_images = [i for i in ours["images"] if i["file_name"] not in held
                and i.get("author") not in held_authors]
keep = {i["id"] for i in train_images}
train_anns = [a for a in ours["annotations"] if a["image_id"] in keep]
auto_images = [i for i in ours["images"] if i["file_name"] in held]
auto_ids = {i["id"] for i in auto_images}
write("data_ext/val_auto.json", auto_images,
      [a for a in ours["annotations"] if a["image_id"] in auto_ids])

a_train, a_train_ann = convert("train")
a_valid, a_valid_ann = convert("valid")
a_test, a_test_ann = convert("test")
write("data_ext/annotations.json", train_images + a_train + a_valid,
      train_anns + a_train_ann + a_valid_ann)
write("data_ext/test.json", a_test, a_test_ann)
if Path("data/val_gold.json").exists():
    shutil.copy("data/val_gold.json", "data_ext/val_gold.json")
Path("data_ext/val_files.json").write_text(
    json.dumps(sorted(i["file_name"] for i in a_valid)), encoding="utf-8")
print(f"training photos: {len(train_images)} ours + {len(a_train)} Atharion")
