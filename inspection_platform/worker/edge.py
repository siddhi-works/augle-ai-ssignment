"""Loads the own CNN in its edge version: the same network and cut-offs, without PyTorch."""

from pathlib import Path

from common import check, found, upright
from edge_detector import EdgeDetector
from loop import Detector

from assure.contract import Found, ModelManifest


def edge_cnn(model: ModelManifest, weights: Path) -> Detector:
    check(model, [weights], {})
    detector = EdgeDetector(weights)

    def look(content: bytes, width: int, height: int) -> list[Found]:
        image = upright(content, width, height)
        rows = (found(r["label"], r["score"], r["box"], image.shape) for r in detector.everything(image))
        return [r for r in rows if r and r.score >= model.lowest_score]

    return look
