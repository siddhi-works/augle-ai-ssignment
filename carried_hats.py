"""Photos with carried hard hats, made from real photos: a cut-out hat is put to a hand (copy-paste, arXiv 2012.07177).

Why (decisions.md, D96): detectors miss hats that are carried, even enlarged ones, because nearly every labelled hat in
training is on a head; about 30 are not. Nobody can label what is not there, so real hats are moved.

    python carried_hats.py cut   --hats <list.json> --out <folder>      cut-outs (PNG with transparency) of labelled hats
    python carried_hats.py make  --hats <folder> --hands <hands.json> --count 1000 --out <folder>
    python carried_hats.py grid  --hats <folder of make> --labels data_v3/annotations.json --count 1000 --out <folder>

Hats come only from training photos and go only into training photos. The size follows the head of the same person.
"""
import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

HAT = 2


def cut_out(image, box, margin=0.12):
    """The hat inside its label as BGRA, or None if its outline is not clear (GrabCut, started from the label)."""
    x, y, w, h = box
    height, width = image.shape[:2]
    x1, y1 = max(0, int(x - margin * w)), max(0, int(y - margin * h))
    x2, y2 = min(width, math.ceil(x + (1 + margin) * w)), min(height, math.ceil(y + (1 + margin) * h))
    part = image[y1:y2, x1:x2].copy()
    scale = 160 / max(part.shape[:2])
    part = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    mask = np.full(part.shape[:2], cv2.GC_BGD, np.uint8)
    a, b, c, d = (round(v * scale) for v in (x - x1, y - y1, w, h))
    mask[max(0, b):b + d, max(0, a):a + c] = cv2.GC_PR_BGD
    cv2.ellipse(mask, (a + c // 2, b + d // 2), (int(c * 0.47), int(d * 0.47)), 0, 0, 360, cv2.GC_PR_FGD, -1)
    cv2.ellipse(mask, (a + c // 2, b + int(d * 0.45)), (int(c * 0.25), int(d * 0.25)), 0, 0, 360, cv2.GC_FGD, -1)
    try:
        cv2.grabCut(part, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    hat = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    count, parts, stats, _ = cv2.connectedComponentsWithStats(hat)
    if count < 2:
        return None
    biggest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    hat = (parts == biggest).astype(np.uint8)
    outline, _ = cv2.findContours(hat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hat = cv2.drawContours(np.zeros_like(hat), outline, -1, 1, -1)
    share = hat.sum() / max(1, c * d)
    hull = cv2.contourArea(cv2.convexHull(max(outline, key=cv2.contourArea)))
    if not 0.5 <= share <= 0.95 or hat.sum() < 0.88 * hull:  # a hat fills its box like a half-ellipse and has no dents
        return None
    soft = cv2.GaussianBlur(cv2.erode(hat, np.ones((3, 3), np.uint8)) * 255, (0, 0), 1.2)
    ys, xs = np.nonzero(soft > 20)
    return np.dstack([part, soft])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def turned(hat, angle, width, mirror):
    """The hat at this angle; `width` px is its width before turning."""
    if mirror:
        hat = hat[:, ::-1]
    scale = width / hat.shape[1]
    hat = cv2.resize(hat, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    h, w = hat.shape[:2]
    side = math.ceil(math.hypot(h, w)) + 2
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    matrix[:, 2] += (side - w) / 2, (side - h) / 2
    colour = cv2.warpAffine(hat[:, :, :3], matrix, (side, side), borderMode=cv2.BORDER_REPLICATE)
    alpha = cv2.warpAffine(hat[:, :, 3], matrix, (side, side))
    ys, xs = np.nonzero(alpha > 60)
    return np.dstack([colour, alpha])[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def put(image, hat, centre, grip=None, light=1.0):
    """Blend the hat into the photo. grip: an ellipse (x, y, half width, half height) that stays in front, the hand.
    Returns the photo and the box of the visible hat (x, y, w, h), or None if too little of it is inside."""
    height, width = image.shape[:2]
    h, w = hat.shape[:2]
    x1, y1 = round(centre[0] - w / 2), round(centre[1] - h / 2)
    a, b, c, d = max(0, x1), max(0, y1), min(width, x1 + w), min(height, y1 + h)
    if (c - a) * (d - b) < 0.7 * w * h:
        return None
    piece = hat[b - y1:d - y1, a - x1:c - x1]
    alpha = piece[:, :, 3].astype(np.float32) / 255
    if grip:
        front = np.zeros(alpha.shape, np.float32)
        cv2.ellipse(front, (round(grip[0] - a), round(grip[1] - b)), (max(1, round(grip[2])), max(1, round(grip[3]))), 0, 0, 360, 1.0, -1)
        alpha *= 1 - cv2.GaussianBlur(front, (0, 0), max(0.6, w / 60))
    ys, xs = np.nonzero(alpha > 0.4)
    if len(ys) < 0.5 * (hat[:, :, 3] > 100).sum():
        return None
    colour = (piece[:, :, :3].astype(np.float32) * light).clip(0, 255)
    result = image.copy()
    result[b:d, a:c] = (colour * alpha[..., None] + image[b:d, a:c] * (1 - alpha[..., None])).astype(np.uint8)
    return result, [int(a + xs.min()), int(b + ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def covered(box, other):
    """Share of `other` that lies under `box`."""
    w = min(box[0] + box[2], other[0] + other[2]) - max(box[0], other[0])
    h = min(box[1] + box[3], other[1] + other[3]) - max(box[1], other[1])
    return max(0, w) * max(0, h) / max(1e-6, other[2] * other[3])


def stands_out(before, after, box, least=22):
    """Can the hat be seen? A white hat on a white coat cannot."""
    x, y, w, h = box
    a, b = (cv2.GaussianBlur(i[y:y + h, x:x + w], (0, 0), max(0.6, w / 40)).astype(np.float32) for i in (before, after))
    return float(np.abs(a - b).max(axis=2).mean()) >= least


def carry(image, hats, hands, labels, rng, insides=()):
    """One hat to one or two of the hands. hands: [(hand box, head width)]. labels: boxes that must stay visible.
    insides: hats photographed from below, for a quarter of the draws. (Drawn insides were tried and looked like buckets.)"""
    placed = []
    for (x, y, w, h), head in rng.sample(hands, min(len(hands), rng.choice((1, 1, 2)))):
        hat = turned(rng.choice(insides if insides and rng.random() < 0.25 else hats), rng.uniform(0, 360), head * rng.uniform(1.15, 1.5), rng.random() < 0.5)
        size = max(hat.shape[:2])
        angle = rng.uniform(0.15, 0.85) * math.pi  # the hat hangs below or beside the hand
        away = rng.uniform(0.25, 0.5) * size
        centre = x + w / 2 + away * math.cos(angle), y + h / 2 + away * math.sin(angle)
        local = image[max(0, int(y - h)):int(y + 2 * h) + 1, max(0, int(x - w)):int(x + 2 * w) + 1]
        light = min(1.15, max(0.45, 0.55 + float(local.mean()) / 255 * 0.9)) * rng.uniform(0.9, 1.1)
        grip = (x + w / 2, y + h / 2, w * 0.38, h * 0.38) if rng.random() < 0.7 else None
        done = put(image, hat, centre, grip, light)
        if done and all(covered(done[1], other) < 0.35 for other in [*labels, *placed]) and stands_out(image, *done):
            image, box = done
            placed.append(box)
    return image, placed


def grid(photos, side, size=1280):
    """side x side photos on one square, each whole in its cell. photos: [(image, boxes)]. Returns the square and all boxes per photo."""
    cell = size // side
    square, moved = np.full((size, size, 3), 114, np.uint8), []
    for k, (image, boxes) in enumerate(photos):
        scale = cell / max(image.shape[:2])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)[:cell, :cell]
        h, w = small.shape[:2]
        x0, y0 = k % side * cell + (cell - w) // 2, k // side * cell + (cell - h) // 2
        square[y0:y0 + h, x0:x0 + w] = small
        moved.append([[x * scale + x0, y * scale + y0, w_ * scale, h_ * scale] for x, y, w_, h_ in boxes])
    return square, moved


def make_grids(args):
    """Carried hats on plant cameras are small: 20 px of 640 (median), the pasted ones 65 px. Side by side they get that size."""
    made = json.loads((args.hats / "annotations.json").read_text(encoding="utf-8"))
    coco = json.loads(args.labels.read_text(encoding="utf-8"))
    source = {i["file_name"]: i for i in coco["images"]}
    photos = [i for i in made["images"] if len(i["labeled"]) == len(made["categories"])]  # the same photos whatever --labels is
    known, carried = {}, {}
    for a in coco["annotations"]:
        known.setdefault(a["image_id"], []).append(a)
    for a in made["annotations"]:
        if a.get("carried"):
            carried.setdefault(a["image_id"], []).append(a)
    smallest = {i["id"]: min(max(a["bbox"][2:]) for a in carried[i["id"]]) / max(i["width"], i["height"]) for i in photos}
    large_enough = {side: [i for i in photos if smallest[i["id"]] * 640 / side >= 16] for side in (1, 2, 3)}  # below that most could not be told from other things
    rng = random.Random(args.seed)
    (args.out / "images").mkdir(parents=True)
    images, annotations = [], []
    for number in range(args.count):
        side = rng.choices((1, 2, 3), (0.2, 0.4, 0.4))[0]
        chosen = rng.sample(large_enough[side], side * side)
        labels = [known.get(source[i["made_from"]]["id"], []) + carried[i["id"]] for i in chosen]
        square, moved = grid([(cv2.imread(str(args.hats / "images" / i["file_name"])), [a["bbox"] for a in rows]) for i, rows in zip(chosen, labels)], side)
        name = f"carried_grid_{number:04d}.jpg"
        cv2.imwrite(str(args.out / "images" / name), square, [cv2.IMWRITE_JPEG_QUALITY, 90])
        images.append({"id": number + 1, "file_name": name, "width": square.shape[1], "height": square.shape[0], "dataset": "carried",
                       "labeled": [c["name"] for c in coco["categories"]], "made_from": [i["made_from"] for i in chosen]})
        for rows, boxes in zip(labels, moved):
            for a, box in zip(rows, boxes):
                annotations.append({**a, "id": len(annotations) + 1, "image_id": number + 1, "bbox": [round(v, 2) for v in box], "area": round(box[2] * box[3], 2)})
    (args.out / "annotations.json").write_text(json.dumps({"images": images, "annotations": annotations, "categories": coco["categories"]}), encoding="utf-8")
    print(f"{len(images)} squares with {sum(bool(a.get('carried')) for a in annotations)} carried hats")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("cut", "make", "grid"))
    parser.add_argument("--hats", type=Path, required=True, help="cut: [[photo, box], ...]; make: the folder of cut-outs")
    parser.add_argument("--hands", type=Path, help="photo -> [[hand box, width of the person's head], ...]")
    parser.add_argument("--labels", type=Path, default=Path("data_v3/annotations.json"))
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--count", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists already: choose another name")
    if args.step == "cut":
        args.out.mkdir(parents=True)
        kept = 0
        for number, (photo, box) in enumerate(json.loads(args.hats.read_text(encoding="utf-8"))):
            hat = cut_out(cv2.imread(str(args.images / photo)), box)
            if hat is not None:
                cv2.imwrite(str(args.out / f"{number:04d}.png"), hat)
                kept += 1
        print(f"{kept} of {number + 1} hats have a clear outline")
        return
    if args.step == "grid":
        make_grids(args)
        return
    coco = json.loads(args.labels.read_text(encoding="utf-8"))
    val = set(json.loads(args.labels.with_name("val_files.json").read_text(encoding="utf-8")))
    hands = json.loads(args.hands.read_text(encoding="utf-8"))
    hats, insides = ([cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in sorted(args.hats.glob(name))] for name in ("[0-9]*.png", "inside_*.png"))
    boxes = {}
    for a in coco["annotations"]:
        boxes.setdefault(a["image_id"], []).append(a)
    photos = [i for i in coco["images"] if i["file_name"] in hands and i["file_name"] not in val and "hard hat" in i.get("labeled", ["hard hat"])]
    rng = random.Random(args.seed)
    rng.shuffle(photos)
    (args.out / "images").mkdir(parents=True)
    images, annotations = [], []
    for info in photos:
        if len(images) == args.count:
            break
        old = boxes.get(info["id"], [])
        image, placed = carry(cv2.imread(str(args.images / info["file_name"])), hats, hands[info["file_name"]],
                              [a["bbox"] for a in old if a["category_id"] > 1], rng, insides)
        if not placed:
            continue
        name = f"carried_{len(images):04d}.jpg"
        cv2.imwrite(str(args.out / "images" / name), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        images.append({**info, "id": len(images) + 1, "file_name": name, "dataset": "carried", "made_from": info["file_name"]})
        for a in [*old, *({"category_id": HAT, "bbox": b, "area": b[2] * b[3], "iscrowd": 0, "segmentation": [], "carried": True} for b in placed)]:
            annotations.append({**a, "id": len(annotations) + 1, "image_id": len(images)})
    (args.out / "annotations.json").write_text(json.dumps({"images": images, "annotations": annotations, "categories": coco["categories"]}), encoding="utf-8")
    print(f"{len(images)} photos with {sum(bool(a.get('carried')) for a in annotations)} carried hats, from {len(hats)} cut-outs and {len(insides)} seen from below")


if __name__ == "__main__":
    main()
