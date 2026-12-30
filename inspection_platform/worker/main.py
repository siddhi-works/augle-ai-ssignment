"""The program for the computer that has the models.

python worker/main.py            works until it is stopped with Ctrl+C
python worker/main.py --once     ends when there is no work left
"""

import argparse
import logging
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import httpx  # noqa: E402
from loop import Detector, Website, work  # noqa: E402
from shelf import Shelf  # noqa: E402

from assure.config import setting  # noqa: E402
from assure.contract import ModelManifest  # noqa: E402
from assure.registry import detectors  # noqa: E402

WEIGHTS = {  # a detector works on this computer if the place of its weights is set
    "own-cnn-v2": "ASSURE_CNN_WEIGHTS",
    "own-cnn-v2-edge": "ASSURE_EDGE_WEIGHTS",
    "photo-pair": "ASSURE_PAIR_WEIGHTS",
}


def load(name: str, model: ModelManifest, where: Path) -> tuple[Detector, str]:
    """(detector, what it runs on). PyTorch is only loaded if a detector needs it."""
    if name == "own-cnn-v2-edge":
        import onnxruntime
        from edge import edge_cnn

        return edge_cnn(model, where), f"CPU, ONNX Runtime {onnxruntime.__version__}"
    import torch
    from models import own_cnn, photo_pair

    return {"own-cnn-v2": own_cnn, "photo-pair": photo_pair}[name](model, where), f"CPU, PyTorch {torch.__version__}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument(
        "--ahead",
        type=int,
        default=1,
        choices=range(1, 101),
        metavar="1..100",
        help="photos kept here in case the connection breaks: not more than this computer judges in five minutes",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    address = setting("ASSURE_API", "http://127.0.0.1:8000")
    parts = urlsplit(address)
    if parts.scheme != "https" and parts.hostname not in ("127.0.0.1", "localhost"):
        raise SystemExit("ASSURE_API has to start with https, or the password could be read on the way.")
    ready: dict[str, Detector] = {}
    devices: dict[str, str] = {}
    for sha, model in detectors(ROOT / "models.json").items():
        name = model.name
        if where := setting(WEIGHTS[name], ""):
            ready[sha], devices[sha] = load(name, model, Path(where))
            logging.info("%s is ready (%s)", name, sha[:12])
    if not ready:
        raise SystemExit(f"No weights. Set one of {', '.join(WEIGHTS.values())} in .env.")
    with httpx.Client(base_url=address, timeout=60) as http:
        website = Website(
            http, setting("ASSURE_DEMO_WORKER_EMAIL", "worker@demo.example"), setting("ASSURE_DEMO_WORKER_PASSWORD")
        )
        shelf = Shelf(Path(setting("ASSURE_SITE_FOLDER", "") or ROOT / ".site"))
        work(website, ready, devices, shelf, args.ahead, args.once)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. What is not finished lies on this computer and goes on with the next start.")
