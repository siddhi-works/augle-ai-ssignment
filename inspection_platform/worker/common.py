"""What all detectors of the worker share. Needs no PyTorch, so that it also runs on a small computer at the site."""

import hashlib
import io
from pathlib import Path

import numpy as np
from loop import PhotoProblemError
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
