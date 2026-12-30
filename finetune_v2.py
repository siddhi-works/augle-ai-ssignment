"""Fine-tunes the own detector (detector_v2.py) for people, hard hats and vests, from the COCO weights of pretrain_v2.py.

    torchrun --nproc_per_node 2 finetune_v2.py train --weights runs_v2_coco/last.pt --annotations data_v3/annotations.json --out runs_v2
    python finetune_v2.py predict --weights runs_v2/last.pt --out runs_v2/boxes

- Photos where only some classes were labelled are used: the other classes get no penalty there.
- The person outputs start from COCO's person, all other class outputs from nothing.
- The pretrained layers learn slower than the new class outputs.
- Saved are the smoothed weights of the last step. No photo of a test set is used to choose anything.
"""
import json
import math
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import distributed as dist

from detector_v2 import DetectorV2, decode_v2, load, place, ready, start_from
from pretrain_v2 import CocoPhotos, arguments, fit, loader_for, relight, set_up, together
from strong_changes import change

BIASED = {"own"}  # labelled by a model, not by people
NEON = {"safety vest", "hi-vis jacket"}  # their colour is part of what they are


class PPEPhotos(CocoPhotos):
    """Photos of a COCO file with "labeled" per photo; keeps only classes of known boxes."""

    def __init__(self, coco, names, folder, size, train):
        self.classes = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        self.folder, self.size, self.train = Path(folder), size, train
        found = {}
        for a in coco["annotations"]:
            if a.get("ignore") or a["category_id"] <= 0:
                found[a["image_id"]] = None  # a photo with a doubtful box is not used
            elif found.setdefault(a["image_id"], []) is not None:
                found[a["image_id"]].append([*a["bbox"], a["category_id"] - 1])
        self.images = [i for i in coco["images"] if i["file_name"] in names and found.get(i["id"], []) is not None]
        self.photos = [(i["file_name"], i["id"], np.array(found.get(i["id"], []), np.float32).reshape(-1, 5)) for i in self.images]
        self.known = torch.tensor([[name in i.get("labeled", self.classes) for name in self.classes] for i in self.images])

    def unknown(self, index):
        """Photos x classes x 1 x 1: 1 where the class was not labelled in that photo."""
        return (~self.known[index]).float()[:, :, None, None]


class CarefulPhotos(PPEPhotos):
    """The same photos, with changes that can be switched on one by one. With none of them it gives exactly what PPEPhotos gives.

    ignore: places that cost nothing, instead of counting as background or removing the whole photo. They leave as boxes with the label -class - 1 (see fit):
      "tiny"      people under 10 px and items under 5 px after the scaling
      "rests"     the visible rest of objects that are mostly cut off by the edge
      "doubtful"  "don't know" boxes; without it a photo that has one is left out
    mosaic: share of the pictures made of four photos; none in the last 15% of the training.
    strong: strong picture changes (strong_changes.py). In a picture without colour, nobody can tell a safety vest or a hi-vis jacket from other clothes, so those classes cost nothing there.
    A photo with "judged" ({"box": x, y, w, h, "classes": ids}): one garment that a person looked at. Inside that box those classes are known,
    in the rest of the photo they stay unknown."""

    SMALLEST = {"person": 10.0}  # px, the shorter side
    ITEM = 5.0

    def __init__(self, coco, names, folder, size, ignore=(), mosaic=0.0, weights=None, strong=False):
        doubtful = [a for a in coco["annotations"] if a.get("ignore") or a["category_id"] <= 0] if "doubtful" in ignore else []
        out = {id(a) for a in doubtful}
        super().__init__({**coco, "annotations": [a for a in coco["annotations"] if id(a) not in out]}, names, folder, size, True)
        self.vague = {}
        for a in doubtful:
            for c in range(len(self.classes)) if a["category_id"] <= 0 else [a["category_id"] - 1]:
                self.vague.setdefault(a["image_id"], []).append([*a["bbox"], c])
        self.smallest = np.array([self.SMALLEST.get(c, self.ITEM) for c in self.classes]) * ("tiny" in ignore)
        self.rests, self.mosaic, self.chances, self.strong = "rests" in ignore, mosaic, weights, strong
        self.progress = torch.zeros(1).share_memory_()  # filled by fit, read by the loading processes

    def part(self, index, window, low, high):
        """One photo at a random size and place, seen through a window (x1, y1, x2, y2) of the picture; its boxes and labels."""
        name, number, objects = self.photos[index]
        image = cv2.imread(str(self.folder / name))
        if image is None:
            raise FileNotFoundError(self.folder / name)
        height, width = image.shape[:2]
        x1, y1, x2, y2 = window
        scale, flip = self.size / max(height, width) * math.exp(random.uniform(math.log(low), math.log(high))), random.random() < 0.5
        dx, dy = (a + random.uniform(min(0, b - a - s * scale), max(0, b - a - s * scale)) for a, b, s in ((x1, x2, width), (y1, y2, height)))
        image = place(image, self.size, scale, dx, dy, flip)[y1:y2, x1:x2]

        def seen(x, y, w, h):
            """The boxes in the window, and which of them are not mostly cut off."""
            left = (width - x - w if flip else x) * scale + dx
            full = np.stack([left, y * scale + dy, left + w * scale, (y + h) * scale + dy], 1)
            boxes = full.clip([x1, y1, x1, y1], [x2, y2, x2, y2])
            sides = boxes[:, 2:] - boxes[:, :2]
            return boxes, (sides.prod(1) > 0.3 * w * h * scale ** 2) & (sides.min(1) > 3), sides.min(1) > 0

        x, y, w, h, c = np.concatenate([objects, np.array(self.vague.get(number, []), np.float32).reshape(-1, 5)]).T
        boxes, visible, there = seen(x, y, w, h)
        c, doubtful = c.astype(np.int64), np.arange(len(c)) >= len(objects)
        tiny = np.minimum(w, h) * scale < self.smallest[c]
        sure = visible & ~tiny & ~doubtful
        blank = there & ~sure & (doubtful | tiny | self.rests)
        missing = (~self.known[index]).nonzero()[:, 0].tolist()
        around, judged = {}, self.images[index].get("judged")
        if judged:
            (hole,), (clear,), _ = seen(*np.float32(judged["box"])[:, None])
            if clear:  # four strips around the judged garment stay unknown
                a, b, d, e = hole
                strips = np.float32([[x1, y1, x2, b], [x1, e, x2, y2], [x1, b, a, e], [d, b, x2, e]])
                around = {k - 1: strips[(strips[:, 2:] > strips[:, :2]).all(1)] for k in judged["classes"]}
        spots = [around.get(k, np.float32([window])) for k in missing]
        return (image, np.concatenate([boxes[sure | blank], *spots]),
                np.concatenate([np.where(sure, c, -c - 1)[sure | blank], *(np.full(len(s), -k - 1) for k, s in zip(missing, spots))]))

    def __getitem__(self, index):
        size = self.size
        if self.mosaic and random.random() < self.mosaic and float(self.progress) < 0.85:
            x, y = (int(size * random.uniform(0.35, 0.65)) for _ in range(2))
            windows = (0, 0, x, y), (x, 0, size, y), (0, y, x, size), (x, y, size, size)
            others = random.choices(range(len(self)), self.chances, k=3)
            parts = [self.part(i, w, 0.4, 1.2) for i, w in zip((index, *others), windows)]
            picture = np.concatenate([np.concatenate([parts[k][0], parts[k + 1][0]], 1) for k in (0, 2)])
        else:
            parts = [self.part(index, (0, 0, size, size), 0.5, 1.8)]
            picture = parts[0][0]
        boxes, labels = (np.concatenate([p[k] for p in parts]) for k in (1, 2))
        picture = relight(picture)
        if self.strong:
            whole = (boxes[:, 2:] - boxes[:, :2] >= size).all(1)  # a class without labels in this photo: a copy of it costs nothing
            picture, grey = change(picture, boxes[labels >= 0], boxes[(labels < 0) & ~whole])
            if grey:
                neon = [k for k, name in enumerate(self.classes) if name in NEON]
                keep = ~np.isin(np.where(labels < 0, -labels - 1, labels), neon)
                boxes = np.concatenate([boxes[keep], np.float32([[0, 0, size, size]] * len(neon)).reshape(-1, 4)])
                labels = np.concatenate([labels[keep], -np.int64(neon).reshape(-1) - 1])
        return (torch.from_numpy(np.ascontiguousarray(picture[:, :, ::-1])), torch.from_numpy(boxes.astype(np.float32)),
                torch.from_numpy(labels.astype(np.int64)), index)


def draw_more(weights, data, crowds=1.0, judged=1.0, covered=0.3, smallest=25):
    """Draws photos with crowds, and photos with a garment that a person judged, this many times as often, with both only as often as the larger number says. A crowd: someone of at least 25 px (at the size of the network) is covered to more than 30% by one other person box.

    Every dataset keeps its share. The carried set stays as it is: its photos are laid out side by side by a program."""
    crowd, names = np.zeros(len(data), bool), np.array([i.get("dataset", "") for i in data.images])
    for k, (_, _, objects) in enumerate(data.photos):
        x, y, w, h = objects[objects[:, 4] == 0, :4].T
        if len(x) < 2 or names[k] == "carried":
            continue
        inner = (np.minimum((x + w)[:, None], x + w) - np.maximum(x[:, None], x)).clip(0) * (np.minimum((y + h)[:, None], y + h) - np.maximum(y[:, None], y)).clip(0)
        np.fill_diagonal(inner, 0)
        big = np.minimum(w, h) * data.size / max(data.images[k]["width"], data.images[k]["height"]) >= smallest
        crowd[k] = (big & (inner.max(1) > covered * w * h)).any()
    new = weights * np.maximum(np.where(crowd, crowds, 1.0), np.where(["judged" in i for i in data.images], judged, 1.0))
    for name in set(names):
        own = names == name
        new[own] *= weights[own].sum() / max(new[own].sum(), 1e-12)
    return new


def slower(model, lr, new=5.0):
    """The outputs for the new classes learn faster than the pretrained layers. No weight decay on norms and biases."""
    groups = []
    for is_new in (False, True):
        for is_weight in (False, True):
            chosen = [p for n, p in model.named_parameters() if n.startswith(("heatmap", "box")) == is_new and (p.ndim > 1) == is_weight]
            groups.append({"params": chosen, "lr": lr * (new if is_new else 1), "weight_decay": 0.03 if is_weight else 0.0})
    return groups


def train(args):
    from train import mix_sampler, mix_weights, parse_mix
    rank, world, device = set_up(args.seed)
    coco = json.loads(args.annotations.read_text(encoding="utf-8"))
    val = set(json.loads(args.annotations.with_name("val_files.json").read_text(encoding="utf-8")))
    names = sorted(i["file_name"] for i in coco["images"] if i["file_name"] not in val and i.get("dataset") not in BIASED and (i.get("labeled", [1]) or "judged" in i))
    names = set(names[:args.limit] if args.limit else names)
    if "doubtful" in coco and "doubtful" not in args.ignore:
        raise SystemExit("these labels need --ignore doubtful: without it every photo with a doubtful place would be left out")
    careful = args.ignore or args.mosaic or args.strong or any("judged" in i for i in coco["images"])
    data = CarefulPhotos(coco, names, args.images, args.size, args.ignore, args.mosaic, strong=args.strong) if careful else PPEPhotos(coco, names, args.images, args.size, True)
    weights = mix_weights(data.images, parse_mix(args.mix)) if args.mix else np.ones(len(data)) / len(data)
    weights = draw_more(weights, data, args.crowds, args.judged)
    if careful:
        data.chances = weights.tolist()
    if rank == 0:
        print("photos:", dict(Counter(i.get("dataset", "") for i in data.images)), "| OpenCV", cv2.__version__, flush=True)
    sampler = mix_sampler(weights, max(args.batch, len(data) // world), args.seed + rank)
    torch.manual_seed(args.seed)
    plain, ema = (DetectorV2(len(data.classes)).to(device) for _ in range(2))
    old = torch.load(args.weights, map_location="cpu", weights_only=True)
    person = old["classes"].index(1)
    copied = start_from(plain, old["model"], [person if name == "person" else None for name in data.classes])
    ema.load_state_dict(plain.state_dict())
    if rank == 0:
        print("weights copied:", copied, "| photos of known classes:", dict(zip(data.classes, data.known.sum(0).tolist())), flush=True)
    fit(plain.to(memory_format=torch.channels_last), ema, loader_for(data, args, sampler, rank, device), None, args, rank, world, device,
        {"classes": data.classes}, groups=slower(plain, args.lr), unknown=None if careful else data.unknown, warmup=500)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


@torch.no_grad()
def predict(model, coco, folder, size, device, workers=2, threshold=0.01):
    """COCO detections in the pixels of the photos; category ids are the class numbers of the model from 1."""
    data = PPEPhotos({**coco, "annotations": []}, {i["file_name"] for i in coco["images"]}, folder, size, False)
    rows = []
    for images, _, _, _, index in torch.utils.data.DataLoader(data, 8, num_workers=workers, collate_fn=together):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(ready(images, device))
        for i, (boxes, scores, labels) in zip(index.tolist(), decode_v2(out, threshold=threshold)):
            info = data.images[i]
            back = max(info["height"], info["width"]) / size
            for (x1, y1, x2, y2), s, c in zip((boxes * back).tolist(), scores.tolist(), labels.tolist()):
                x2, y2 = min(x2, info["width"]), min(y2, info["height"])
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    rows.append({"image_id": info["id"], "category_id": c + 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    return rows


def run_predict(args):
    from analysis.compare_models import SETS
    from teacher import map50, subset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, size = load(args.weights, device)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in SETS.items():
        coco = json.loads(Path(path).read_text(encoding="utf-8"))
        if args.limit:
            coco = subset(coco, [i["id"] for i in coco["images"][:args.limit]])
        rows = predict(model, coco, args.images, size, device, args.workers)
        (args.out / f"teacher_{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        print(f"{name}: {len(coco['images'])} photos, {len(rows)} boxes, mAP@0.5 {map50(coco, rows):.4f}", flush=True)


def main():
    parser = arguments(__doc__)
    parser.add_argument("step", choices=("train", "predict"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=Path("data_v3/annotations.json"))
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="photos per GPU")
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--mix", default="", help="share of each dataset, such as sh17=0.4,chv=0.3,atharion=0.2,hfppe=0.1")
    parser.add_argument("--ignore", nargs="*", default=[], choices=["tiny", "rests", "doubtful"], help="places that cost nothing (CarefulPhotos)")
    parser.add_argument("--mosaic", type=float, default=0.0, help="share of the pictures made of four photos")
    parser.add_argument("--strong", action="store_true", help="strong picture changes (strong_changes.py)")
    parser.add_argument("--crowds", type=float, default=1.0, help="photos with people who cover each other are drawn this many times as often within their dataset")
    parser.add_argument("--judged", type=float, default=1.0, help="the same for photos with a garment that a person judged")
    args = parser.parse_args()
    train(args) if args.step == "train" else run_predict(args)


if __name__ == "__main__":
    main()
