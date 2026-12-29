"""Version 2 of the own detector for the apps: one RGB photo in, boxes in the pixels of the photo out.

Whole photo, one pass at the size it was trained for. The cut-offs are read from config/app_cutoffs.json by the
SHA-256 of the weights, so other weights never get cut-offs that were chosen for these.
"""
import hashlib
import json
from pathlib import Path

import torch

from detector_v2 import decode_v2, load, place, ready
from photo_detector import LastPhoto, visible

CUTOFFS = Path(__file__).with_name("config") / "app_cutoffs.json"
LOWEST = 0.05


def fit(image, size):
    """The photo in the top left corner of a grey square, as in training without the random changes. Returns it and its scale."""
    scale = size / max(image.shape[:2])
    return place(image, size, scale), scale


class OwnDetector:
    def __init__(self, weights, table=CUTOFFS):
        digest = hashlib.sha256(Path(weights).read_bytes()).hexdigest()
        entry = json.loads(Path(table).read_text(encoding="utf-8")).get(digest)
        if entry is None:
            raise ValueError(f"{weights} has no cut-offs in {table}")
        self.model, self.classes, self.size = load(weights)
        self.cutoffs = entry["cutoffs"][str(self.size)]  # a class without a cut-off is not shown
        self.boxes = LastPhoto(self.everything)

    @torch.inference_mode()
    def everything(self, image):
        """All boxes from a score of 0.05, before any cut-off."""
        height, width = image.shape[:2]
        square, scale = fit(image, self.size)
        boxes, scores, labels = decode_v2(self.model(ready(torch.from_numpy(square)[None], torch.device("cpu"))), threshold=LOWEST)[0]
        limit = torch.tensor([width, height, width, height])
        return [{"label": self.classes[c], "score": s, "box": b}
                for b, s, c in zip(torch.minimum(boxes / scale, limit).tolist(), scores.tolist(), labels.tolist())
                if min(b[2] - b[0], b[3] - b[1]) >= 1]

    def __call__(self, image, stricter=0.0):
        """stricter: added to every cut-off; below 0 more is shown, and more of it is wrong."""
        rows = [{**d, "bbox": [d["box"][0], d["box"][1], d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]]} for d in self.boxes(image)]
        return [{"label": r["label"], "score": round(r["score"], 3), "box": [round(v, 1) for v in r["box"]]} for r in visible(rows, self.cutoffs, stricter)]
