"""Strong picture changes for the training of the own detector: contrast, strength of colour, grey, blur, noise, JPEG damage, uneven light, covered parts.

The random numbers come from the picture itself. So the choice, the size and the place of the photos stay the same with and without the changes,
and the same picture is always changed in the same way.
"""
import random
import zlib

import cv2
import numpy as np

CLEAN = 0.25  # this share of the pictures stays as it is
GREY = 0.05
SMALLEST = 12  # px, the shorter side: nothing smaller is covered
MOST = 0.4  # of an object may be covered
SHEET = np.random.default_rng(0).standard_normal((1500, 1500), np.float32)


def tone(image, r):
    """Contrast and brightness of the middle tones."""
    x = np.arange(256, dtype=np.float32) / 255
    x = np.clip((x ** np.exp(r.uniform(-0.45, 0.45)) - 0.5) * r.uniform(0.6, 1.4) + 0.5, 0, 1)
    return cv2.LUT(image, (x * 255).astype(np.uint8))


def colour(image, r):
    """Weaker or stronger colours. The colour itself moves only a little, so that neon stays neon."""
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    strength, turn = r.uniform(0.6, 1.4), r.randint(-3, 3)
    s = cv2.LUT(s, np.clip(np.arange(256) * strength, 0, 255).astype(np.uint8))
    h = cv2.LUT(h, ((np.arange(256) + turn) % 180).astype(np.uint8))
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)


def blur(image, r):
    """Out of focus, moved, or a small photo made larger."""
    kind = r.random()
    if kind < 0.4:
        return cv2.GaussianBlur(image, (0, 0), r.uniform(0.5, 1.6))
    if kind < 0.7:
        size = r.choice((3, 5, 7))
        line = np.zeros((size, size), np.float32)
        angle = r.uniform(0, np.pi)
        half = size // 2
        ends = [(round(half + d * half * np.cos(angle)), round(half + d * half * np.sin(angle))) for d in (-1, 1)]
        cv2.line(line, *ends, 1.0)
        return cv2.filter2D(image, -1, line / line.sum())
    height, width = image.shape[:2]
    share = r.uniform(0.5, 0.9)
    return cv2.resize(cv2.resize(image, None, fx=share, fy=share, interpolation=cv2.INTER_AREA), (width, height), interpolation=cv2.INTER_LINEAR)


def noise(image, r):
    """Grain of the sensor: a random piece of one large sheet, because new random numbers for each picture are slow."""
    height, width = image.shape[:2]
    pieces = [SHEET[y:y + height, x:x + width] for y, x in ((r.randint(0, len(SHEET) - height), r.randint(0, len(SHEET) - width)) for _ in range(r.choice((1, 3))))]
    return cv2.add(image, cv2.merge(pieces * (3 // len(pieces))) * np.float32(r.uniform(3, 14)), dtype=cv2.CV_8U)


def jpeg(image, r):
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, r.randint(25, 75)])[1], cv2.IMREAD_COLOR)


def light(image, r):
    """Brighter and darker areas, as from the sun, lamps and shadows."""
    gain = np.float32([[np.exp(r.uniform(-0.5, 0.5)) for _ in range(4)] for _ in range(4)])
    gain = cv2.resize(gain, image.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    return cv2.multiply(image, cv2.merge([gain] * 3), dtype=cv2.CV_8U)


def hidden(patch, boxes):
    """Width and height of the part of each object that lies behind the patch (x1, y1, x2, y2)."""
    return (np.minimum(boxes[:, 2:], patch[2:]) - np.maximum(boxes[:, :2], patch[:2])).clip(0)


def allowed(patch, boxes, before=0.0):
    """A patch may hide at most MOST of each object, together with what is hidden before (px), must leave all four edges visible, and may not touch a small object."""
    sides = boxes[:, 2:] - boxes[:, :2]
    inner = hidden(patch, boxes)
    touched = inner.prod(1) > 0
    return not (touched & ((sides.min(1) < SMALLEST) | (before + inner.prod(1) > MOST * sides.prod(1)) | (inner >= sides - 1).any(1))).any()


def filling(source, w, h, taken, r):
    """A piece of the picture without any object, else one plain colour: a copied face or vest would be an object without a label."""
    height, width = source.shape[:2]
    for _ in range(8):
        x, y = r.randint(0, width - w), r.randint(0, height - h)
        if not hidden(np.float32([x, y, x + w, y + h]), taken).prod(1).any():
            return source[y:y + h, x:x + w]
    return np.uint8([r.randint(0, 255) for _ in range(3)])


def cover(image, boxes, r, places=np.zeros((0, 4), np.float32)):
    """Up to four objects lose a part behind a piece of the same picture. places: where more objects may be, without a label."""
    taken = np.concatenate([boxes, places])
    height, width = image.shape[:2]
    source, image = image, image.copy()
    cut = (boxes[:, :2] <= 0).any(1) | (boxes[:, 2:] >= (width, height)).any(1)  # the border hides a part of these already: they are not covered
    done, before = [], np.where(cut, np.inf, 0.0)
    for x1, y1, x2, y2 in r.sample(boxes.tolist(), min(len(boxes), r.randint(1, 4))):
        for _ in range(8):
            w, h = max(4, int((x2 - x1) * r.uniform(0.2, 0.7))), max(4, int((y2 - y1) * r.uniform(0.2, 0.7)))
            x, y = int(r.uniform(x1 - w / 2, x2 - w / 2)), int(r.uniform(y1 - h / 2, y2 - h / 2))
            x, y = max(0, min(x, width - w)), max(0, min(y, height - h))
            patch = np.float32([x, y, x + w, y + h])
            if allowed(patch, boxes, before) and not any((np.minimum(patch[2:], p[2:]) > np.maximum(patch[:2], p[:2])).all() for p in done):
                image[y:y + h, x:x + w] = filling(source, w, h, taken, r)
                done.append(patch)
                before += hidden(patch, boxes).prod(1)
                break
    return image


def change(image, boxes, places=np.zeros((0, 4), np.float32)):
    """The changed picture (BGR, uint8), and whether it lost its colour. boxes: N x 4 px of the labelled objects; places: see cover."""
    r = random.Random(zlib.crc32(np.ascontiguousarray(image)))
    if r.random() < CLEAN:
        return image, False
    chosen = set(r.sample(("cover", "light", "tone", "colour", "blur", "noise", "jpeg"), r.randint(2, 4)))
    grey = r.random() < GREY
    own = random.Random(r.getrandbits(32))  # so that other boxes do not change the light
    if "cover" in chosen and len(boxes):
        image = cover(image, boxes, own, places)
    for name, step in (("light", light), ("tone", tone), ("colour", colour), ("blur", blur), ("noise", noise), ("jpeg", jpeg)):
        if name in chosen:
            image = step(image, r)
    if grey:
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return image, grey
