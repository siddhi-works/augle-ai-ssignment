"""Half of the training pictures are put together from four photos, until 85% of the training is over. After that all are plain again.

Three of the four come from a small store of the last photos of the same loading process, so only one new photo is read each time (as in RTMDet, arXiv 2212.07784).
"""
import math
import random

import cv2
import numpy as np
import torch

from detector_v2 import place
from pretrain_v2 import CocoPhotos, relight

SHARE, UNTIL, STORE = 0.5, 0.85, 40


class MixedPhotos(CocoPhotos):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.progress = torch.zeros(1).share_memory_()  # filled by the training loop, read by the loading processes
        self.store = []

    def __getitem__(self, index):
        if float(self.progress) >= UNTIL:
            return super().__getitem__(index)
        name, _, objects = self.photos[index]
        image = cv2.imread(str(self.folder / name))
        if image is None:
            raise FileNotFoundError(self.folder / name)
        self.store.append((image, objects))
        if len(self.store) > STORE:
            self.store.pop(random.randrange(len(self.store) - 1))
        if len(self.store) < 4 or random.random() >= SHARE:
            return super().__getitem__(index)
        parts = [self.store[-1], *random.sample(self.store[:-1], 3)]
        random.shuffle(parts)
        image, boxes, labels = four(parts, self.size)
        return torch.from_numpy(np.ascontiguousarray(relight(image)[:, :, ::-1])), torch.from_numpy(boxes), torch.from_numpy(labels), index


def four(parts, size):
    """One picture from four photos that meet in one point. BGR picture, boxes in px, classes."""
    mx, my = (round(size * random.uniform(0.3, 0.7)) for _ in range(2))
    out, boxes, labels = np.full((size, size, 3), 114, np.uint8), [], []
    for k, (photo, objects) in enumerate(parts):
        right, low = k % 2, k // 2
        x0, x1 = (mx, size) if right else (0, mx)
        y0, y1 = (my, size) if low else (0, my)
        height, width = photo.shape[:2]
        scale = size / max(height, width) * math.exp(random.uniform(math.log(0.4), math.log(1.2)))
        w, h, flip = width * scale, height * scale, random.random() < 0.5
        dx, dy = (mx if right else mx - w), (my if low else my - h)
        whole = place(photo, size, scale, dx, dy, flip)
        out[y0:y1, x0:x1] = whole[y0:y1, x0:x1]
        if not len(objects):
            continue
        x, y, bw, bh, c = objects.T
        left = (width - x - bw if flip else x) * scale + dx
        full = np.stack([left, y * scale + dy, left + bw * scale, (y + bh) * scale + dy], 1)
        cut = np.stack([full[:, 0].clip(x0, x1), full[:, 1].clip(y0, y1), full[:, 2].clip(x0, x1), full[:, 3].clip(y0, y1)], 1)
        side = cut[:, 2:] - cut[:, :2]
        keep = (side.prod(1) > 0.3 * bw * bh * scale ** 2) & (side.min(1) > 3)
        boxes.append(cut[keep])
        labels.append(c[keep])
    if not boxes:
        return out, np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    return out, np.concatenate(boxes).astype(np.float32), np.concatenate(labels).astype(np.int64)
