"""The own CNN without PyTorch, for a small computer at the site. Needs only numpy, OpenCV and onnxruntime.

`place` and `decode` do the same as in detector_v2.py. They are written again, because that file needs PyTorch.
tests/test_edge.py and worker/export_edge.py compare both.
"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime

SIZE = 640
STRIDE = 4
LOWEST = 0.05
MOST = 100
CLASSES = ("person", "hard hat", "safety vest", "hi-vis jacket")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def place(image: np.ndarray, size: int = SIZE) -> tuple[np.ndarray, float]:
    """The photo in the top left corner of a grey square, and its scale."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    if scale < 0.7:  # warpAffine only samples: much smaller photos are averaged first
        smaller = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, smaller, interpolation=cv2.INTER_AREA)
    sx, sy = width * scale / image.shape[1], height * scale / image.shape[0]
    matrix = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2]], np.float32)
    square = cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    return square, scale


def ready(square: np.ndarray) -> np.ndarray:
    return ((square.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]


def _alone(boxes: np.ndarray, overlap: float = 0.6) -> list[int]:
    """The surest box of each heap. `boxes` are sorted by score."""
    kept: list[int] = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for k, box in enumerate(boxes):
        others = boxes[kept]
        inner = np.clip(np.minimum(others[:, 2:], box[2:]) - np.maximum(others[:, :2], box[:2]), 0, None).prod(1)
        if not (inner > overlap * (area[kept] + area[k] - inner)).any():
            kept.append(k)
    return kept


def decode(heatmap: np.ndarray, sides: np.ndarray) -> list[tuple[int, float, np.ndarray]]:
    """[(class, score, box in the pixels of the square)], the surest first."""
    heat = 1 / (1 + np.exp(-heatmap[0]))
    peaks = np.stack([cv2.dilate(h, np.ones((3, 3), np.uint8)) for h in heat]) == heat
    heat = np.where(peaks, heat, 0).ravel()
    best = np.argsort(-heat, kind="stable")[:MOST]
    best = best[heat[best] > LOWEST]
    classes, rows, columns = np.unravel_index(best, heatmap.shape[1:])
    distance = sides[0].reshape(len(heatmap[0]), 4, *heatmap.shape[2:])[classes, :, rows, columns]
    x, y = (columns + 0.5) * STRIDE, (rows + 0.5) * STRIDE
    boxes = np.stack([x - distance[:, 0], y - distance[:, 1], x + distance[:, 2], y + distance[:, 3]], 1)
    boxes = np.clip(boxes, 0, np.array([heatmap.shape[3], heatmap.shape[2]] * 2) * STRIDE)
    kept = sorted(int(k) for c in set(classes) for k in np.flatnonzero(classes == c)[_alone(boxes[classes == c])])
    return [(int(classes[k]), float(heat[best[k]]), boxes[k]) for k in kept]


class EdgeDetector:
    def __init__(self, weights: Path, threads: int = 4) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])

    def everything(self, image: np.ndarray) -> list[dict[str, object]]:
        """All boxes of an RGB photo from a score of 0.05, before any cut-off."""
        square, scale = place(image)
        found = decode(*self.session.run(["heatmap", "box"], {"photo": ready(square)}))
        limit = np.array([image.shape[1], image.shape[0]] * 2)
        rows = [(c, s, np.minimum(box / scale, limit).tolist()) for c, s, box in found]
        return [{"label": CLASSES[c], "score": s, "box": b} for c, s, b in rows if min(b[2] - b[0], b[3] - b[1]) >= 1]
