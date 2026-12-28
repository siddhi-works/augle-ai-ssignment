"""The accurate detector for uploaded photos: a pretrained detector fine-tuned on the PPE photos (decisions.md, D97 and D98).

It looks at the whole photo and at two enlarged halves, so that small people are found. With several weights folders the
boxes of the models are joined. Slower than the own CNN, which stays the choice for the live camera.

    detector = PhotoDetector(["<weights folder>"])      cut-offs from config/photo_cutoffs.json
    detector(image)      RGB image -> [{"label", "score", "box": [x1, y1, x2, y2]}], the form that demo.py uses
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

CUTOFFS = Path(__file__).with_name("config") / "photo_cutoffs.json"
LABELS = ("person", "hard hat", "safety vest", "hi-vis jacket")


def iou(box, others):
    """Overlap (intersection over union) of one box (x, y, w, h) with each of the others."""
    x, y, w, h = box
    ox, oy, ow, oh = np.array(others, float).reshape(-1, 4).T
    inter = (np.minimum(x + w, ox + ow) - np.maximum(x, ox)).clip(0) * (np.minimum(y + h, oy + oh) - np.maximum(y, oy)).clip(0)
    return inter / (w * h + ow * oh - inter)


def halves(width, height, overlap=0.2):
    """Two overlapping parts along the longer side: (x, y, w, h)."""
    if width >= height:
        part = round(width * (1 + overlap) / 2)
        return [(0, 0, part, height), (width - part, 0, part, height)]
    part = round(height * (1 + overlap) / 2)
    return [(0, 0, width, part), (0, height - part, width, part)]


def back(rows, part, width, height, edge=3):
    """Boxes of one part in the pixels of the whole photo, without those the cut goes through:
    the whole photo or the other half shows these objects complete."""
    x0, y0, w, h = part
    result = []
    for r in rows:
        x, y, bw, bh = r["bbox"]
        cut = ((x0 > 0 and x < edge) or (x0 + w < width and x + bw > w - edge) or (y0 > 0 and y < edge) or (y0 + h < height and y + bh > h - edge))
        if not cut:
            result.append({**r, "bbox": [x + x0, y + y0, bw, bh]})
    return result


def surest(rows, overlap=0.6):
    """One box per object: of boxes of the same class on the same place the surest stays."""
    kept = {}
    for r in sorted(rows, key=lambda r: -r["score"]):
        same = kept.setdefault(r["category_id"], [])
        if not same or iou(r["bbox"], [k["bbox"] for k in same]).max() < overlap:
            same.append(r)
    return [r for same in kept.values() for r in same]


@torch.no_grad()
def look(model, processor, images, threshold=0.02):
    """Boxes (x, y, w, h) for each image (RGB arrays); category_id counts the model's classes from 1."""
    pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(next(model.parameters()).device)
    found = processor.post_process_object_detection(model(pixel_values=pixels), threshold=threshold, target_sizes=[i.shape[:2] for i in images])
    result = []
    for f, image in zip(found, images):
        height, width = image.shape[:2]
        boxes = f["boxes"].cpu().clamp(min=0).minimum(torch.tensor([width, height, width, height], dtype=torch.float32))
        result.append([{"category_id": int(c) + 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s} for s, c, (x1, y1, x2, y2) in
                       zip(f["scores"].tolist(), f["labels"].tolist(), boxes.tolist()) if x2 - x1 >= 1 and y2 - y1 >= 1])
    return result


def whole_and_halves(model, processor, image):
    """(boxes from the whole photo, boxes from the whole photo and its halves together)."""
    height, width = image.shape[:2]
    parts = halves(width, height)
    first, *rest = look(model, processor, [image, *(image[y:y + h, x:x + w] for x, y, w, h in parts)])
    return first, surest([*first, *(r for rows, p in zip(rest, parts) for r in back(rows, p, width, height))])


def fuse(rows, count, overlap=0.6):
    """Joins the boxes of several detectors for one photo and class (weighted boxes fusion, arXiv 1910.13302).
    rows: boxes with "source", the number of the detector. A box that only some of them found gets a lower score."""
    boxes, weight, seen = np.zeros((len(rows), 4)), np.zeros(len(rows)), np.zeros((len(rows), 1 + max(r["source"] for r in rows)), bool)
    n = 0
    for r in sorted(rows, key=lambda r: -r["score"]):
        shared = np.where(seen[:n, r["source"]], 0.0, iou(r["bbox"], boxes[:n]))
        k = n - 1 - int(shared[::-1].argmax()) if n else 0
        if n and shared[k] >= overlap:
            boxes[k] = (weight[k] * boxes[k] + r["score"] * np.array(r["bbox"])) / (weight[k] + r["score"])
        else:
            k, n = n, n + 1
            boxes[k] = r["bbox"]
        weight[k] += r["score"]
        seen[k, r["source"]] = True
    return [(b, w / count) for b, w in zip(boxes[:n].tolist(), weight[:n].tolist())]


def colourless(image):
    return np.percentile(np.ptp(cv2.resize(image, (160, 160), interpolation=cv2.INTER_AREA).astype(int), axis=2), 99) < 25


def neon(image, box, share=0.1, grey=None):
    """False if the clothes in this box (x, y, w, h; RGB image) are clearly not hi-vis: less than a tenth is orange, red, yellow or lime.
    In a photo without colours nobody can tell, so the box stays (decisions.md, D109). grey: colourless(image), if already known."""
    x, y, w, h = box
    middle = image[max(0, int(y + 0.1 * h)):int(y + 0.9 * h) + 1, max(0, int(x + 0.15 * w)):int(x + 0.85 * w) + 1]
    if not middle.size:
        return False
    if colourless(image) if grey is None else grey:
        return True
    hue, strong, bright = cv2.split(cv2.cvtColor(cv2.resize(middle, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2HSV))
    lime = (hue >= 25) & (hue <= 55)  # neon yellow often looks pale in photos
    return bool((((hue <= 55) | (hue >= 170)) & (strong >= np.where(lime, 50, 90)) & (bright >= 90)).mean() >= share)


def without_jackets(rows, overlap=0.5):
    """Vest boxes go if a surer hi-vis jacket is on the same place: a jacket is not a vest."""
    jackets = [r for r in rows if r["label"] == "hi-vis jacket"]

    def is_jacket(vest):
        surer = [j["bbox"] for j in jackets if j["score"] > vest["score"]]
        return bool(surer) and iou(vest["bbox"], surer).max() >= overlap
    return [r for r in rows if r["label"] != "safety vest" or not is_jacket(r)]


def without_worn_twice(rows, overlap=0.5):
    """Of the boxes that are shown, a jacket goes if a vest is on the same place: one garment, one name (without_jackets kept the vest)."""
    vests = [r["bbox"] for r in rows if r["label"] == "safety vest"]
    return [r for r in rows if r["label"] != "hi-vis jacket" or not vests or iou(r["bbox"], vests).max() < overlap]


def visible(rows, cutoffs, shift=0.0):
    """What the apps show, the surest first. The order matters: a surer jacket takes the vest away before any cut-off.
    A class without a cut-off is not shown."""
    kept = [r for r in without_jackets(rows) if r["score"] >= cutoffs.get(r["label"], 9) + shift]
    return sorted(without_worn_twice(kept), key=lambda r: -r["score"])


class LastPhoto:
    """The boxes of the last photo, so that new cut-offs do not run the network again. The photo itself is not kept, only its fingerprint."""

    def __init__(self, find):
        self.find, self.last = find, (None, None)

    def __call__(self, image):
        key = image.shape, hashlib.sha256(np.ascontiguousarray(image)).digest()
        last = self.last  # read once: another thread may replace it
        if last[0] != key:
            self.last = last = key, self.find(image)
        return last[1]


def version(folder):
    """First 12 hex digits of the weights' sha256."""
    return hashlib.sha256((Path(folder) / "model.safetensors").read_bytes()).hexdigest()[:12]


class PhotoDetector:
    def __init__(self, folders, table=CUTOFFS):
        from transformers import AutoModelForObjectDetection, RTDetrImageProcessor
        self.models = []
        for folder in folders:
            if not (Path(folder) / "config.json").is_file():  # never a download by accident
                raise FileNotFoundError(f"{folder} holds no detector")
            model = AutoModelForObjectDetection.from_pretrained(folder, local_files_only=True).eval()
            names = [model.config.id2label[k] for k in sorted(model.config.id2label)]
            if unknown := set(names) - set(LABELS):
                raise ValueError(f"{folder}: unknown classes {sorted(unknown)}")
            self.models.append((model, RTDetrImageProcessor.from_pretrained(folder, local_files_only=True), names))
        self.name = "+".join(version(f) for f in folders)
        entry = json.loads(Path(table).read_text(encoding="utf-8")).get(self.name)
        if entry is None:
            raise ValueError(f"no cut-offs for {self.name} in {table}")
        self.cutoffs = entry["cutoffs"]
        if missing := {n for _, _, names in self.models for n in names} - set(self.cutoffs):
            raise ValueError(f"no cut-off for {sorted(missing)} in {table}")
        self.boxes = LastPhoto(self.everything)

    def everything(self, image):
        """The joined boxes of all models, before any cut-off."""
        groups = {}
        for source, (model, processor, names) in enumerate(self.models):
            for r in whole_and_halves(model, processor, image)[1]:
                groups.setdefault(names[r["category_id"] - 1], []).append({**r, "source": source})
        found = []
        for label, rows in groups.items():
            count = sum(label in names for _, _, names in self.models)  # a class only one model knows keeps its score
            found += [{"label": label, "bbox": b, "score": s} for b, s in fuse(rows, count)]
        grey = colourless(image)
        return [r for r in found if r["label"] != "hi-vis jacket" or neon(image, r["bbox"], grey=grey)]  # before a jacket can take a vest away

    def __call__(self, image, shift=0.0):
        """shift: added to every cut-off (the slider of the app)."""
        return [{"label": r["label"], "score": round(r["score"], 3), "box": [round(v, 1) for v in (x, y, x + w, y + h)]}
                for r in visible(self.boxes(image), self.cutoffs, shift) for x, y, w, h in [r["bbox"]]]
