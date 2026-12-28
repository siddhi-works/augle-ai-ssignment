"""Convert public PPE datasets to our COCO format, with per-image class masks.

Usage: python prepare_public.py <downloads folder>   (default: STORE/ppe_datasets)
Reads the zips without running anything inside them. Writes:
  <folder>/images/<set>_<split>_<n>.jpg     short names (Windows path limit)
  data_pub/<set>_<split>.json               COCO, one file per set and split
  data_pub/original_names.csv               short name -> original name

Each image records "labeled": the classes its dataset actually labels. A
class that is not labelled (for example vests in Hard Hats) must not be
trained as background. Boxes the dataset marks as blurred become "ignore".

Class mapping (checked later against box statistics before training):
  CHV       person->person, vest->safety vest, 4 helmet colours->hard hat
  SFCHD     person->person; its helmets and clothes are kept in the file but not used
            ("labeled" lists people only); blur_head / blur_clothes -> ignore
  Hard Hats hardhat->hard hat; no-hardhat (a bare head) -> nothing
  HF PPE    Vest->safety vest only (see hf_ppe)
  SH17      person->person, helmet->hard hat, safety-vest->safety vest,
            safety-suit -> "don't know" for vest (hi-vis overalls look like vests);
            the other 13 classes (ear, hands, shoes ...) -> nothing.
            Photos are up to 8192 px, so they are stored at 1280 px on the long side.

An ignore box with a class ("ignore:safety vest") is a "don't know" area for
that class only; a plain "ignore" box has no class and is dropped in training.
"""
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from paths import STORE

CATEGORIES = [{"id": 1, "name": "person"}, {"id": 2, "name": "hard hat"}, {"id": 3, "name": "safety vest"}]
IDS = {c["name"]: c["id"] for c in CATEGORIES}
IGNORE = "ignore"


# --------------------------------------------------------------------- helpers
def load(path):
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def yolo_boxes(text, width, height, mapping):
    """YOLO lines ("class cx cy w h", as fractions) -> [(our class, [x, y, w, h] in pixels)]."""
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


def reduced_flag(data, max_side):
    """Decode a big JPEG at 1/2, 1/4 or 1/8 size straight away (much faster),
    as long as the result is still at least max_side. Boxes are fractions of
    the photo, so they do not care."""
    if not max_side:
        return cv2.IMREAD_COLOR
    try:
        with Image.open(io.BytesIO(data)) as im:
            longest = max(im.size)
            if im.format != "JPEG" or im.getexif().get(274, 1) != 1:
                return cv2.IMREAD_COLOR  # rotated photos: keep OpenCV's normal handling
    except OSError:
        return cv2.IMREAD_COLOR
    for k, flag in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if longest / k >= max_side:
            return flag
    return cv2.IMREAD_COLOR


class Writer:
    def __init__(self, root, name):
        self.root, self.name = Path(root), name
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        self.splits, self.names = {}, []

    def add(self, split, original, data, boxes, labeled, max_side=None, **extra):
        coco = self.splits.setdefault(split, {"images": [], "annotations": [], "categories": CATEGORIES})
        decode_flag = reduced_flag(data, max_side)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), decode_flag)
        if image is None:
            return
        height, width = image.shape[:2]
        changed = decode_flag != cv2.IMREAD_COLOR  # decoded smaller than the file, even if exactly max_side
        if max_side and max(height, width) > max_side:
            scale = max_side / max(height, width)
            width, height = round(width * scale), round(height * scale)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            changed = True
        if changed and boxes and not callable(boxes):
            raise ValueError("the photo was shrunk: pass boxes as a callable(width, height) in the new size")
        if changed:  # the saved file must have the size recorded
            data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        if callable(boxes):
            boxes = boxes(width, height)
        short = f"{self.name}_{split}_{len(coco['images']):05d}.jpg"
        (self.root / "images" / short).write_bytes(data)
        image_id = len(coco["images"]) + 1
        coco["images"].append({"id": image_id, "file_name": short, "width": width, "height": height,
                               "source": self.name, "labeled": labeled, "author": f"{self.name}:{original}", **extra})
        for label, (x, y, w, h) in boxes:
            entry = {"id": len(coco["annotations"]) + 1, "image_id": image_id, "bbox": [x, y, w, h],
                     "area": w * h, "iscrowd": 0, "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]}
            if label == IGNORE:
                entry.update(category_id=0, ignore=1)
            elif label.startswith(IGNORE + ":"):
                entry.update(category_id=IDS[label[len(IGNORE) + 1:]], ignore=1)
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
            counts = Counter(0 if a.get("ignore") else a["category_id"] for a in coco["annotations"])
            print(f"{path}: {len(coco['images'])} images | person {counts[1]} | hard hat {counts[2]} | "
                  f"vest {counts[3]} | ignore {counts[0]} | labeled {coco['images'][0]['labeled'] if coco['images'] else []}")
        with open(out / "original_names.csv", "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(self.names)


# ---------------------------------------------------- one function per dataset
def chv(folder, out):
    """Colour Helmet and Vest: all three classes; the four helmet colours become one."""
    archive = zipfile.ZipFile(folder / "chv" / "chv.zip")
    mapping = {"0": "person", "1": "safety vest", "2": "hard hat", "3": "hard hat", "4": "hard hat", "5": "hard hat"}
    writer = Writer(folder, "chv")
    for split in ("train", "valid", "test"):
        for line in archive.read(f"CHV_dataset/data split/{split}.txt").decode("utf-8", "replace").split():
            name = line.strip().split("/")[-1]
            label = f"CHV_dataset/annotations/{Path(name).stem}.txt"
            if not name or label not in archive.namelist():
                continue
            text = archive.read(label).decode("utf-8", "replace")
            writer.add(split, name, archive.read(f"CHV_dataset/images/{name}"),
                  lambda wd, ht, t=text: yolo_boxes(t, wd, ht, mapping), ["person", "hard hat", "safety vest"])
    writer.save(out)


def sfchd(folder, out):
    """Chemical-plant cameras: people only, used only for testing."""
    archive = zipfile.ZipFile(folder / "sfchd" / "sfchd.zip")
    mapping = {"0": "person", "1": "hard hat", "3": "safety vest", "5": IGNORE, "6": IGNORE}
    names = set(archive.namelist())
    writer = Writer(folder, "sfchd")
    for split in ("train", "val"):
        # the split is defined by the label files; the photos all sit in images/
        prefix = f"QY_final_dataset/yolo/{split}/"
        for label in sorted(n for n in names if n.startswith(prefix) and n.endswith(".txt")):
            stem = label[len(prefix):-4]
            image = f"QY_final_dataset/images/{stem}.jpg"
            if image not in names:
                continue
            text = archive.read(label).decode("utf-8", "replace")
            # only people mean the same as ours: its helmet boxes include part of the head,
            # its "safety clothes" are whole uniforms (data_sources.md)
            writer.add(split, stem + ".jpg", archive.read(image),
                  lambda wd, ht, t=text: yolo_boxes(t, wd, ht, mapping), ["person"], camera=stem.split("_")[0])
    writer.save(out)


def hardhats(folder, out):
    """Roboflow Hard Hats: converted for the checks, never trained on."""
    writer = Writer(folder, "hh")
    for split in ("train", "valid", "test"):
        archive = zipfile.ZipFile(folder / "hardhat" / f"{split}.zip")
        coco = json.loads(archive.read("_annotations.coco.json"))
        names = {c["id"]: c["name"] for c in coco["categories"]}
        by_image = {}
        for a in coco["annotations"]:
            if names[a["category_id"]] == "hardhat":
                by_image.setdefault(a["image_id"], []).append(("hard hat", a["bbox"]))
        for image in coco["images"]:
            writer.add(split, image["file_name"], archive.read(image["file_name"]), by_image.get(image["id"], []), ["hard hat"])
    writer.save(out)


def sh17(folder, out):
    """SH17: many kinds of workplaces; labels all three classes."""
    archive = zipfile.ZipFile(folder / "sh17" / "sh17.zip")
    mapping = {"0": "person", "10": "hard hat", "16": "safety vest", "15": IGNORE + ":safety vest"}
    writer = Writer(folder, "sh17")
    for split in ("train", "val"):
        for name in archive.read(f"{split}_files.txt").decode("utf-8", "replace").split():
            text = archive.read(f"labels/{Path(name).stem}.txt").decode("utf-8", "replace")
            writer.add(split, name, archive.read(f"images/{name}"),
                  lambda wd, ht, t=text: yolo_boxes(t, wd, ht, mapping), ["person", "hard hat", "safety vest"],
                  max_side=1280)
    writer.save(out)
    review_sh17(out=out)


def hf_ppe(folder, out):
    """Roboflow export merged from several single-purpose sets (helmets, masks,
    goggles ...): a photo from the mask set has its vests unlabelled. So only
    photos with vest boxes are used, labelled for vests only. Its helmet boxes
    cover the whole head and are not used (data_sources.md)."""
    archive = zipfile.ZipFile(folder / "hf_ppe" / "hf_ppe.zip")
    mapping = {"1": "safety vest"}
    names = set(archive.namelist())
    writer = Writer(folder, "hfppe")
    for split in ("train", "valid", "test"):
        for image in sorted(n for n in names if n.startswith(f"{split}/images/") and n.endswith(".jpg")):
            label = f"{split}/labels/{Path(image).stem}.txt"
            text = archive.read(label).decode("utf-8", "replace") if label in names else ""
            present = {mapping[p[0]] for p in (line.split() for line in text.splitlines())
                       if len(p) == 5 and p[0] in mapping}
            if present:
                writer.add(split, Path(image).name, archive.read(image),
                      lambda wd, ht, t=text: yolo_boxes(t, wd, ht, mapping), sorted(present))
    writer.save(out)


# -------------------------------------------------------------- hard hats only
def apply_helmet_review(coco):
    """We want hard hats only: no caps, hats, cycle, motorcycle, sports or firefighter
    helmets. helmet_review.json lists the boxes labelled as helmets that are something
    else, found by looking at every SH17 and Atharion helmet big enough to judge.
    They lose their box, so they are taught as "not a hard hat"; unclear ones become
    "don't know", as do helmets too small to judge in a photo with a wrong one."""
    review = {}
    for r in load(Path(__file__).parent / "helmet_review.json"):
        review.setdefault(r["file_name"], []).append(r)
    names = {i["id"]: i["file_name"] for i in coco["images"]}
    keep, counts = [], Counter()
    for a in coco["annotations"]:
        rows = review.get(names[a["image_id"]], []) if a["category_id"] == IDS["hard hat"] else []
        same = [r["verdict"] for r in rows if max(abs(p - q) for p, q in zip(r["bbox"], a["bbox"])) < 0.2]
        if "not a hard hat" in same:
            counts["removed"] += 1
            continue
        tiny = max(a["bbox"][2:]) < 18 and any(r["verdict"] == "not a hard hat" for r in rows)
        if "unsure" in same or tiny:
            a = {**a, "ignore": 1}
            counts["don't know"] += 1
        keep.append(a)
    return {**coco, "annotations": keep}, dict(counts)


def review_sh17(folder=None, out=Path("data_pub")):
    """Apply the helmet review to the converted SH17 files. Safe to run again."""
    for split in ("train", "val"):
        path = Path(out) / f"sh17_{split}.json"
        coco, counts = apply_helmet_review(load(path))
        path.write_text(json.dumps(coco), encoding="utf-8")
        print(f"{path}: helmets reviewed, {counts}")


# ------------------------------------------------------------------------- run
SETS = {"review_sh17": review_sh17, "chv": chv, "sfchd": sfchd, "hardhats": hardhats, "sh17": sh17, "hf_ppe": hf_ppe}

if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else f"{STORE}/ppe_datasets")
    which = sys.argv[2:] or ["chv", "sfchd", "hardhats"]
    for name in which:
        SETS[name](folder, Path("data_pub"))
