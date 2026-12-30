"""Loads the two detectors that need PyTorch and gives their raw boxes in the shape of the contract.

The three detector files are used exactly as they were tested. Before a detector may work, its weights, code and settings
are compared with models.json: a changed file means another model, and that needs another entry.
"""

from pathlib import Path

from common import check, found, upright
from loop import Detector
from own_detector import OwnDetector
from photo_detector import PhotoDetector, colourless, fuse, neon, whole_and_halves

from assure.contract import Found, ModelManifest


def own_cnn(model: ModelManifest, weights: Path) -> Detector:
    check(model, [weights], {})
    detector = OwnDetector(weights)

    def look(content: bytes, width: int, height: int) -> list[Found]:
        image = upright(content, width, height)
        rows = (found(r["label"], r["score"], r["box"], image.shape) for r in detector.everything(image))
        return [r for r in rows if r and r.score >= model.lowest_score]

    return look


def photo_pair(model: ModelManifest, folder: Path) -> Detector:
    parts = [folder / "rtdetr", folder / "dfine"]
    check(
        model,
        [p / "model.safetensors" for p in parts],
        {f"{p.name}/{n}": p / n for p in parts for n in ("config.json", "preprocessor_config.json")},
    )
    detector = PhotoDetector(parts)

    def look(content: bytes, width: int, height: int) -> list[Found]:
        """The same steps as PhotoDetector.everything, but a jacket without a hi-vis colour is marked, not dropped."""
        image, groups = upright(content, width, height), {}
        for source, (net, processor, names) in enumerate(detector.models):
            for r in whole_and_halves(net, processor, image)[1]:
                groups.setdefault(names[r["category_id"] - 1], []).append({**r, "source": source})
        grey, result = colourless(image), []
        for label, rows in groups.items():
            count = sum(label in names for _, _, names in detector.models)
            for (x, y, w, h), score in fuse(rows, count):
                colour = neon(image, (x, y, w, h), grey=grey) if label == "hi-vis jacket" else None
                row = found(label, score, [x, y, x + w, y + h], image.shape, colour)
                if row and row.score >= model.lowest_score:
                    result.append(row)
        return result

    return look
