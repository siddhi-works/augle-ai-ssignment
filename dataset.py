"""COCO dataset with OpenCV preprocessing and geometry-consistent augmentation.

Coordinate convention: COCO polygons are continuous coordinates, where pixel
(0, 0) covers [0, 1) x [0, 1). cv2.warpAffine instead places pixel *centres*
at integer indices. All matrices here are continuous; `warp_image` converts.
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch.utils.data import DataLoader, Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_VALUE = (114, 114, 114)


def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)


def scaling(sx, sy):
    return np.diag([sx, sy, 1.0])


def build_matrix(width, height, size, flip=False, angle=0.0, scale=1.0,
                 shift=(0.0, 0.0)):
    """3x3 matrix mapping source coordinates to a size x size canvas.

    Order: letterbox fit -> centre on origin -> flip -> rotate and scale ->
    move to canvas centre plus shift (in output pixels).
    """
    fit = size / max(width, height)
    radians = np.deg2rad(angle)
    cos, sin = np.cos(radians) * scale, np.sin(radians) * scale
    rotate = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
    return (
        translation(size / 2 + shift[0], size / 2 + shift[1])
        @ rotate
        @ scaling(-1.0 if flip else 1.0, 1.0)
        @ translation(-width * fit / 2, -height * fit / 2)
        @ scaling(fit, fit)
    )


def warp_image(image, matrix, size):
    """Warp an image with a continuous-coordinate matrix.

    Large images are first shrunk with INTER_AREA, because warpAffine's
    bilinear sampling aliases badly when downscaling by more than 2x.
    """
    height, width = image.shape[:2]
    ratio = np.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    if ratio < 1:
        new_w = max(1, round(width * ratio))
        new_h = max(1, round(height * ratio))
        image = cv2.resize(image, (new_w, new_h),
                           interpolation=cv2.INTER_AREA)
        matrix = matrix @ scaling(width / new_w, height / new_h)
    pixel_matrix = translation(-0.5, -0.5) @ matrix @ translation(0.5, 0.5)
    return cv2.warpAffine(image, pixel_matrix[:2], (size, size),
                          flags=cv2.INTER_LINEAR, borderValue=PAD_VALUE)


def transform_polygons(polygons, matrix):
    """Apply a 3x3 affine matrix to flat COCO polygons."""
    output = []
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
        points = points @ matrix[:2, :2].T + matrix[:2, 2]
        output.append(points.reshape(-1).tolist())
    return output


def rasterize(polygons, height, width):
    """Rasterise polygons (clipped to the canvas) the way COCO does."""
    rles = mask_utils.frPyObjects(polygons, height, width)
    return mask_utils.decode(mask_utils.merge(rles))


def mask_to_box(mask):
    """Tight [x1, y1, x2, y2] box around a non-empty binary mask."""
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()),
            float(xs.max() + 1), float(ys.max() + 1)]


def transform_annotations(annotations, matrix, src_size, out_size,
                          min_visible=0.25, min_side=2):
    """Transform instances and drop those mostly pushed off the canvas.

    Boxes are recomputed from the transformed masks. Rotating box corners
    instead would inflate them.
    """
    height, width = src_size
    area_scale = abs(np.linalg.det(matrix[:2, :2]))
    boxes, labels, masks = [], [], []
    for ann in annotations:
        # COCO "area" is the mask area; rasterise only if it is missing.
        full_area = (ann.get("area")
                     or rasterize(ann["segmentation"], height, width).sum())
        polygons = transform_polygons(ann["segmentation"], matrix)
        mask = rasterize(polygons, out_size, out_size)
        visible = mask.sum()
        # a "don't know" area (negative id) counts as long as any of it is visible
        if visible == 0 or (ann["category_id"] > 0
                            and visible < min_visible * full_area * area_scale):
            continue
        box = mask_to_box(mask)
        if ann["category_id"] > 0 and (box[2] - box[0] < min_side
                                       or box[3] - box[1] < min_side):
            continue
        boxes.append(box)
        labels.append(ann["category_id"])
        masks.append(mask)
    return boxes, labels, masks


def random_params(rng, size):
    """Sample augmentation parameters."""
    return {
        "flip": bool(rng.random() < 0.5),
        "angle": float(rng.uniform(-10, 10)),
        "scale": float(rng.uniform(0.6, 1.5)),  # >1 zooms in on small hats
        "shift": tuple(rng.uniform(-0.2, 0.2, 2) * size),
    }


def color_jitter(image, rng):
    """Random hue, saturation and brightness/contrast (geometry unchanged)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] = (hsv[..., 1] * rng.uniform(0.6, 1.4)).clip(0, 255)
    image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return cv2.convertScaleAbs(
        image, alpha=rng.uniform(0.7, 1.3), beta=rng.uniform(-25, 25))


def normalize(image):
    """RGB uint8 HWC -> normalised float CHW tensor."""
    array = (image.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def denormalize(tensor):
    """Normalised CHW tensor -> RGB uint8 HWC (for visual logging)."""
    array = tensor.cpu().numpy().transpose(1, 2, 0) * STD + MEAN
    return (array.clip(0, 1) * 255).round().astype(np.uint8)


def split_by_author(images, val_fraction=0.2, seed=42):
    """Split image ids so that one author never appears in both splits.

    Photos from one shoot look nearly identical; a random split would leak.
    """
    groups = {}
    for image in images:
        key = image.get("author") or str(image["id"])
        if key.lower() == "unknown":
            key = f"unknown-{image['id']}"
        groups.setdefault(key, []).append(image["id"])
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = round(len(images) * val_fraction)
    train, val = [], []
    for key in keys:
        fits = len(val) + len(groups[key]) <= target
        (val if fits else train).extend(groups[key])
    return sorted(train), sorted(val)


class CocoDetectionDataset(Dataset):
    """Reads COCO JSON directly (no torchvision CocoDetection)."""

    def __init__(self, annotation_file, image_dir, image_ids=None,
                 size=512, augment=False, mosaic=0.0, copy_paste=0.0):
        coco = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.image_dir = Path(image_dir)
        self.size = size
        self.augment = augment
        self.mosaic = mosaic  # probability of a 4-image mosaic
        self.copy_paste = copy_paste  # probability of pasting extra people
        # Chance of each photo filling a mosaic tile (None: all equal). Set with
        # dataset shares, so the other 3 tiles follow the same mix as the sampler.
        self.pick_weights = None
        self.class_names = [
            c["name"]
            for c in sorted(coco["categories"], key=lambda c: c["id"])
        ]
        # Category ids may be sparse; the model needs 0..C-1.
        self.label_map = {
            cid: index for index, cid in enumerate(
                sorted(c["id"] for c in coco["categories"]))
        }
        by_id = {image["id"]: image for image in coco["images"]}
        ids = sorted(by_id) if image_ids is None else list(image_ids)
        self.images = [by_id[i] for i in ids]
        self.annotations = {i: [] for i in ids}
        id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
        for ann in coco["annotations"]:
            if (ann["image_id"] in self.annotations and not ann["iscrowd"]
                    and ann["category_id"] in self.label_map):
                labeled = by_id[ann["image_id"]].get("labeled")
                if labeled is not None and id_to_name[ann["category_id"]] not in labeled:
                    continue  # a class the source does not label for us: its boxes mean something else
                if ann.get("ignore"):  # "don't know" area for this class
                    ann = {**ann, "category_id": -ann["category_id"]}
                self.annotations[ann["image_id"]].append(ann)
        # A class the source dataset never labels (e.g. vests in a hat-only
        # set) must not be learnt as background: cover the whole photo with an
        # ignore box for it. It follows the photo through every augmentation.
        by_name = {c["name"]: c["id"] for c in coco["categories"]}
        for info in self.images:
            if "labeled" not in info:
                continue
            w, h = info["width"], info["height"]
            for name, cid in by_name.items():
                if name not in info["labeled"]:
                    self.annotations[info["id"]].append({
                        "category_id": -cid, "bbox": [0, 0, w, h], "area": w * h,
                        "segmentation": [[0, 0, w, 0, w, h, 0, h]], "iscrowd": 0})
        # Copy-paste donors: people with a real outline (more than a box).
        self.person_id = next(
            (c["id"] for c in coco["categories"] if c["name"] == "person"),
            None)
        self.donors = [
            index for index, info in enumerate(self.images)
            if self._people_to_paste(self.annotations[info["id"]])
        ]

    def _has_outline(self, ann):
        return (ann["category_id"] == self.person_id
                and max(len(p) for p in ann["segmentation"]) > 8)

    def _people_to_paste(self, anns):
        """People with an outline and no "don't know" equipment on them: pasted,
        their unclear hat or vest would be taught as background."""
        unclear = [a["bbox"] for a in anns if a["category_id"] < 0]
        people = []
        for person in anns:
            if not self._has_outline(person):
                continue
            x, y, w, h = person["bbox"]
            if not any(bx < x + w and bx + bw > x and by < y + h and by + bh > y
                       for bx, by, bw, bh in unclear):
                people.append(person)
        return people

    def _paste_people(self, canvas, boxes, labels, masks, rng):
        """Copy up to two people, with their hat and vest, onto the canvas.

        Their equipment comes along, otherwise pasted pixels would show an
        unlabelled hat. Covered objects lose that part of their mask, and are
        dropped when less than a quarter of them stays visible.
        """
        source = self.donors[int(rng.integers(len(self.donors)))]
        anns = self.annotations[self.images[source]["id"]]
        people = self._people_to_paste(anns)
        order = rng.permutation(len(people))[:2]
        chosen = []
        for person in (people[i] for i in order):
            x, y, w, h = person["bbox"]
            chosen.append(person)
            chosen += [
                a for a in anns if a["category_id"] > 0  # never paste ignore areas
                and a["category_id"] != self.person_id
                and x <= a["bbox"][0] + a["bbox"][2] / 2 <= x + w
                and y <= a["bbox"][1] + a["bbox"][3] / 2 <= y + h
                and a not in chosen]
        image = self._load(source)
        height, width = image.shape[:2]
        matrix = build_matrix(width, height, self.size,
                              **random_params(rng, self.size))
        new_boxes, new_labels, new_masks = transform_annotations(
            chosen, matrix, (height, width), self.size)
        if not new_masks:
            return canvas, boxes, labels, masks
        pasted = np.any(np.stack(new_masks), axis=0)
        canvas = canvas.copy()
        canvas[pasted] = warp_image(image, matrix, self.size)[pasted]
        kept = ([], [], [])
        for label, mask in zip(labels, masks):
            visible = mask * ~pasted
            if visible.sum() < (1 if label < 0 else max(4, 0.25 * mask.sum())):
                continue
            box = mask_to_box(visible)
            if label > 0 and (box[2] - box[0] < 2 or box[3] - box[1] < 2):
                continue
            kept[0].append(box)
            kept[1].append(label)
            kept[2].append(visible.astype(np.uint8))
        return (canvas, kept[0] + new_boxes, kept[1] + new_labels,
                kept[2] + new_masks)

    def __len__(self):
        return len(self.images)

    def _load(self, index):
        info = self.images[index]
        path = self.image_dir / info["file_name"]
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"cannot read image: {path}")
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        if (width, height) != (info["width"], info["height"]):
            raise ValueError(f"{path}: size differs from annotation file")
        return image

    def _render(self, index, size, params):
        """One image and its instances warped onto a size x size canvas."""
        image = self._load(index)
        height, width = image.shape[:2]
        matrix = build_matrix(width, height, size, **params)
        boxes, labels, masks = transform_annotations(
            self.annotations[self.images[index]["id"]], matrix,
            (height, width), size)
        return warp_image(image, matrix, size), boxes, labels, masks

    def _mosaic(self, index, rng):
        """2x2 grid of augmented images: more objects and context per step."""
        size, half = self.size, self.size // 2
        canvas = np.zeros((size, size, 3), np.uint8)
        boxes, labels, masks = [], [], []
        if self.pick_weights is None:
            others = rng.integers(0, len(self), 3)
        else:
            others = rng.choice(len(self), 3, p=self.pick_weights)
        indices = [index, *others.tolist()]
        for tile, source in enumerate(indices):
            oy, ox = (half * v for v in divmod(tile, 2))
            params = random_params(rng, half)
            params["scale"] = float(rng.uniform(1.0, 1.8))  # keep hats visible
            warped, tile_boxes, tile_labels, tile_masks = self._render(
                source, half, params)
            canvas[oy:oy + half, ox:ox + half] = warped
            for (x1, y1, x2, y2), mask in zip(tile_boxes, tile_masks):
                full = np.zeros((size, size), np.uint8)
                full[oy:oy + half, ox:ox + half] = mask
                masks.append(full)
                boxes.append([x1 + ox, y1 + oy, x2 + ox, y2 + oy])
            labels += tile_labels
        return canvas, boxes, labels, masks

    def __getitem__(self, index):
        info = self.images[index]
        if self.augment:
            # Seeded from torch, so torch.manual_seed controls augmentation.
            seed = int(torch.randint(0, 2**31 - 1, (1,)))
            rng = np.random.default_rng(seed)
            if rng.random() < self.mosaic:
                warped, boxes, labels, masks = self._mosaic(index, rng)
            else:
                warped, boxes, labels, masks = self._render(
                    index, self.size, random_params(rng, self.size))
            if self.donors and rng.random() < self.copy_paste:
                warped, boxes, labels, masks = self._paste_people(
                    warped, boxes, labels, masks, rng)
            warped = color_jitter(warped, rng)
        else:
            warped, boxes, labels, masks = self._render(index, self.size, {})
        real = [k for k, c in enumerate(labels) if c > 0]
        ignored = [k for k, c in enumerate(labels) if c < 0]
        empty = np.zeros((0, self.size, self.size), dtype=np.uint8)
        target = {
            "image_id": info["id"],
            "boxes": torch.tensor([boxes[k] for k in real], dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(
                [self.label_map[labels[k]] for k in real], dtype=torch.long),
            "masks": torch.from_numpy(np.stack([masks[k] for k in real]) if real else empty),
            "ignore_boxes": torch.tensor([boxes[k] for k in ignored], dtype=torch.float32).reshape(-1, 4),
            "ignore_labels": torch.tensor(
                [self.label_map[-labels[k]] for k in ignored], dtype=torch.long),
        }
        return normalize(warped), target


def collate(batch):
    """Stack images; keep targets as a list (object counts vary)."""
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def build_loader(dataset, batch_size=8, shuffle=False, seed=42,
                 num_workers=0, sampler=None):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=shuffle and sampler is None, sampler=sampler,
                      collate_fn=collate, generator=generator,
                      num_workers=num_workers,
                      pin_memory=torch.cuda.is_available())
