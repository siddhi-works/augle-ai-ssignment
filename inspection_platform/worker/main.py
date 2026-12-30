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
import torch  # noqa: E402
from loop import Detector, Website, work  # noqa: E402
from models import own_cnn, photo_pair  # noqa: E402

from assure.config import setting  # noqa: E402
from assure.registry import detectors  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    address = setting("ASSURE_API", "http://127.0.0.1:8000")
    parts = urlsplit(address)
    if parts.scheme != "https" and parts.hostname not in ("127.0.0.1", "localhost"):
        raise SystemExit("ASSURE_API has to start with https, or the password could be read on the way.")
    ready: dict[str, Detector] = {}
    for name, loader, where in (
        ("own-cnn-v2", own_cnn, setting("ASSURE_CNN_WEIGHTS", "") or None),
        ("photo-pair", photo_pair, setting("ASSURE_PAIR_WEIGHTS", "") or None),
    ):
        if where:
            sha, model = next((s, m) for s, m in detectors(ROOT / "models.json").items() if m.name == name)
            ready[sha] = loader(model, Path(where))
            logging.info("%s is ready (%s)", name, sha[:12])
    if not ready:
        raise SystemExit("No weights. Set ASSURE_CNN_WEIGHTS or ASSURE_PAIR_WEIGHTS in .env.")
    with httpx.Client(base_url=address, timeout=60) as http:
        website = Website(
            http, setting("ASSURE_DEMO_WORKER_EMAIL", "worker@demo.example"), setting("ASSURE_DEMO_WORKER_PASSWORD")
        )
        website.log_in()
        work(website, ready, f"CPU, PyTorch {torch.__version__}", once=args.once)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. A job that was not finished is given out again after five minutes.")
