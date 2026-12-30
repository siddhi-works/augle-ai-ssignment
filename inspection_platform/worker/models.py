"""Loads the detectors and gives their raw boxes in the shape of the contract. Needs PyTorch.

The three detector files are used exactly as they were tested. Before a detector may work, its weights, code and settings
are compared with models.json: a changed file means another model, and that needs another entry.
"""

import hashlib
import io
from pathlib import Path

import numpy as np
from loop import Detector, PhotoProblemError
from own_detector import OwnDetector
from photo_detector import PhotoDetector, colourless, fuse, neon, whole_and_halves
from PIL import Image, ImageOps

from assure.contract import Box, Found, Kind, ModelManifest

HERE = Path(__file__).parent
KINDS = {
    "person": Kind.PERSON,
    "hard hat": Kind.HARD_HAT,
    "safety vest": Kind.SAFETY_VEST,
    "hi-vis jacket": Kind.HIVIS_JACKET,
}


def digest(path: Path, *, words: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if words else data).hexdigest()


def check(model: ModelManifest, weights: list[Path], settings: dict[str, Path]) -> None:
    code = {name: digest(HERE / name, words=True) for name in model.code}
    if (
        tuple(digest(w) for w in weights) != tuple(model.weights)
        or code != model.code
        or {name: digest(path, words=True) for name, path in settings.items()} != model.settings
    ):
        raise SystemExit(f"{model.name}: the files on this computer are not the ones in models.json")


def upright(content: bytes, width: int, height: int) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(content), formats=("JPEG", "PNG")) as file:
            image = np.array(ImageOps.exif_transpose(file).convert("RGB"))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise PhotoProblemError("The photo cannot be opened.") from None
    if image.shape[:2] != (height, width):
        raise PhotoProblemError("The photo has another size than its file says.")
    return image


def found(
    kind: str, score: float, corners: list[float], shape: tuple[int, ...], colour: bool | None = None
) -> Found | None:
    """None for a box without an area inside the photo."""
    height, width = shape[:2]
    x1, x2 = (min(max(corners[k], 0.0), width) for k in (0, 2))
    y1, y2 = (min(max(corners[k], 0.0), height) for k in (1, 3))
    if x2 <= x1 or y2 <= y1:
        return None
    return Found(kind=KINDS[kind], score=min(score, 1.0), box=Box(x1=x1, y1=y1, x2=x2, y2=y2), colour_ok=colour)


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
