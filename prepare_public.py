"""Convert public PPE datasets to our COCO format, with per-image class masks.

Usage: python prepare_public.py <downloads folder>   (default: D:/Downloads new/ppe_datasets)
Reads the zips without running anything inside them. Writes:
  <folder>/images/<set>_<split>_<n>.jpg     short names (Windows path limit)
  data_pub/<set>_<split>.json               COCO, one file per set and split
  data_pub/original_names.csv               short name -> original name

Each image records "labeled": the classes its dataset actually labels. A
class that is not labelled (for example vests in Hard Hats) must not be
trained as background. Boxes the dataset marks as blurred become "ignore".

Class mapping (checked later against box statistics before training):
  CHV       person->person, vest->safety vest, 4 helmet colours->hard hat
  SFCHD     person->person, helmet->hard hat, safety_clothes->safety vest (to check),
            blur_head / blur_clothes -> ignore; head, self_clothes -> nothing
  Hard Hats hardhat->hard hat; no-hardhat (a bare head) -> nothing
"""
import csv
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

CATEGORIES = [{"id": 1, "name": "person"}, {"id": 2, "name": "hard hat"}, {"id": 3, "name": "safety vest"}]
IDS = {c["name"]: c["id"] for c in CATEGORIES}
IGNORE = "ignore"


def yolo_boxes(text, width, height, mapping):
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5 or parts[0] not in mapping:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:])
        x1, y1 = max(0.0, (cx - w / 2) * width), max(0.0, (cy - h / 2) * height)
        x2, y2 = min(width, (cx + w / 2) * width), min(height, (cy + h / 2) * height)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            out.append((mapping[parts[0]], [x1, y1, x2 - x1, y2 - y1]))
    return out


class Writer:
    def __init__(self, root, name):
        self.root, self.name = Path(root), name
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        self.splits, self.names = {}, []

    def add(self, split, original, data, boxes, labeled):
        coco = self.splits.setdefault(split, {"images": [], "annotations": [], "categories": CATEGORIES})
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return
        height, width = image.shape[:2]
        if callable(boxes):
            boxes = boxes(width, height)
        short = f"{self.name}_{split}_{len(coco['images']):05d}.jpg"
        (self.root / "images" / short).write_bytes(data)
        image_id = len(coco["images"]) + 1
        coco["images"].append({"id": image_id, "file_name": short, "width": width, "height": height,
                               "source": self.name, "labeled": labeled, "author": f"{self.name}:{original}"})
        for label, (x, y, w, h) in boxes:
            entry = {"id": len(coco["annotations"]) + 1, "image_id": image_id, "bbox": [x, y, w, h],
                     "area": w * h, "iscrowd": 0, "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]}
            if label == IGNORE:
                entry.update(category_id=0, ignore=1)
            else:
                entry["category_id"] = IDS[label]
            coco["annotations"].append(entry)
        self.names.append((short, original))

    def save(self, out):
        if not self.splits:
            raise SystemExit(f"{self.name}: no images found; the zip layout is not what the code expects")
        out = Path(out)
        out.mkdir(exist_ok=True)
        for split, coco in self.splits.items():
            path = out / f"{self.name}_{split}.json"
            path.write_text(json.dumps(coco), encoding="utf-8")
            counts = Counter(a["category_id"] for a in coco["annotations"])
            print(f"{path}: {len(coco['images'])} images | person {counts[1]} | hard hat {counts[2]} | "
                  f"vest {counts[3]} | ignore {counts[0]} | labeled {coco['images'][0]['labeled'] if coco['images'] else []}")
        with open(out / "original_names.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(self.names)


def chv(folder, out):
    z = zipfile.ZipFile(folder / "chv" / "chv.zip")
    mapping = {"0": "person", "1": "safety vest", "2": "hard hat", "3": "hard hat", "4": "hard hat", "5": "hard hat"}
    w = Writer(folder, "chv")
    for split in ("train", "valid", "test"):
        for line in z.read(f"CHV_dataset/data split/{split}.txt").decode("utf-8", "replace").split():
            name = line.strip().split("/")[-1]
            label = f"CHV_dataset/annotations/{Path(name).stem}.txt"
            if not name or label not in z.namelist():
                continue
            text = z.read(label).decode("utf-8", "replace")
            w.add(split, name, z.read(f"CHV_dataset/images/{name}"),
                  lambda wd, ht, t=text: yolo_boxes(t, wd, ht, mapping), ["person", "hard hat", "safety vest"])
    w.save(out)


def sfchd(folder, out):
    z = zipfile.ZipFile(folder / "sfchd" / "sfchd.zip")
    mapping = {"0": "person", "1": "hard hat", "3": "safety vest", "5": IGNORE, "6": IGNORE}
    names = set(z.namelist())
    w = Writer(folder, "sfchd")
    for split in ("train", "val"):
        # the split is defined by the label files; the photos all sit in images/
        prefix = f"QY_final_dataset/yolo/{split}/"
        for label in sorted(n for n in names if n.startswith(prefix) and n.endswith(".txt")):
            stem = label[len(prefix):-4]
            image = f"QY_final_dataset/images/{stem}.jpg"
            if image not in names:
                continue
            text = z.read(label).decode("utf-8", "replace")
            w.add(split, stem + ".jpg", z.read(image),
                  lambda wd, ht, t=text: yolo_boxes(t, wd, ht, mapping), ["person", "hard hat", "safety vest"])
    w.save(out)


def hardhats(folder, out):
    w = Writer(folder, "hh")
    for split in ("train", "valid", "test"):
        z = zipfile.ZipFile(folder / "hardhat" / f"{split}.zip")
        coco = json.loads(z.read("_annotations.coco.json"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        by_image = {}
        for a in coco["annotations"]:
            if names[a["category_id"]] == "hardhat":
                by_image.setdefault(a["image_id"], []).append(("hard hat", a["bbox"]))
        for image in coco["images"]:
            w.add(split, image["file_name"], z.read(image["file_name"]), by_image.get(image["id"], []), ["hard hat"])
    w.save(out)


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/Downloads new/ppe_datasets")
    which = sys.argv[2:] or ["chv", "sfchd", "hardhats"]
    for name in which:
        {"chv": chv, "sfchd": sfchd, "hardhats": hardhats}[name](folder, Path("data_pub"))
