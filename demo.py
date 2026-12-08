"""Local live demo: webcam, upload or sample photos, with a helmet / vest check.

Usage: python demo.py            then open http://localhost:8770
Needs runs/best.pt. Listens on this computer only; nothing is stored.
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import torch

from dataset import build_matrix, normalize, warp_image
from eval_tta import BASE, SIZES, fuse
from train import CenterDetector, decode

NAMES = ["person", "hard hat", "safety vest"]
MAX_BYTES = 15 * 1024 * 1024
IMAGES = Path("data/images")
VAL_LIST = Path("data/val_files.json")
PAGE_FILE = Path(__file__).with_name("demo.html")


@torch.no_grad()
def detect(model, image, threshold=0.3, tta=True):
    """RGB image -> [{label, score, box}] in original pixels.

    tta=True merges mirrored and rescaled views (more accurate, about six
    times slower). tta=False is a single pass, used for the live camera.
    """
    height, width = image.shape[:2]
    parts = []
    for size in (SIZES if tta else (BASE,)):
        matrix = build_matrix(width, height, size)
        tensor = normalize(warp_image(image, matrix, size))
        for flip in ((False, True) if tta else (False,)):
            view = tensor.flip(-1) if flip else tensor
            boxes, scores, labels = decode(model(view[None]))[0]
            if flip:
                boxes = torch.stack([size - boxes[:, 2], boxes[:, 1],
                                     size - boxes[:, 0], boxes[:, 3]], 1)
            parts.append((boxes * (BASE / size), scores, labels))
    boxes, scores, labels = fuse(parts) if tta else parts[0]
    back = np.linalg.inv(build_matrix(width, height, BASE))
    found = []
    for box, score, label in zip(boxes.tolist(), scores.tolist(),
                                 labels.tolist()):
        if score < threshold:
            continue
        x1, y1 = (back @ [box[0], box[1], 1])[:2]
        x2, y2 = (back @ [box[2], box[3], 1])[:2]
        clipped = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
        if clipped[2] - clipped[0] > 1 and clipped[3] - clipped[1] > 1:
            found.append({"label": NAMES[label], "score": round(score, 3),
                          "box": [round(float(v), 1) for v in clipped]})
    return sorted(found, key=lambda d: -d["score"])


def drop_duplicate_people(detections, limit=0.7):
    """Remove a person box mostly covered by a higher-scoring one.

    One worker often gets several boxes, which would raise false alerts. Two
    people standing very close can be merged by this, which is the trade-off.
    """
    kept = []
    for item in sorted(detections, key=lambda d: -d["score"]):
        if item["label"] == "person":
            x1, y1, x2, y2 = item["box"]
            duplicate = False
            for other in (k for k in kept if k["label"] == "person"):
                a1, b1, a2, b2 = other["box"]
                shared = (max(0, min(x2, a2) - max(x1, a1))
                          * max(0, min(y2, b2) - max(y1, b1)))
                smaller = min((x2 - x1) * (y2 - y1), (a2 - a1) * (b2 - b1))
                if shared > limit * smaller:
                    duplicate = True
                    break
            if duplicate:
                continue
        kept.append(item)
    return kept


def safety_check(detections, min_height=80):
    """For each person, was a hard hat and a vest detected on them?

    A hat counts if its centre is in the top 35% of the person box; a vest if
    its centre is inside the box. Each hat or vest is used only once.
    "not detected" does not prove the item is missing.
    """
    people = [d for d in detections if d["label"] == "person"]
    used, report = set(), []
    for number, person in enumerate(people, start=1):
        x1, y1, x2, y2 = person["box"]
        entry = {"person": number, "box": person["box"]}
        if y2 - y1 < min_height:
            entry.update(hat="too small to judge", vest="too small to judge")
            report.append(entry)
            continue
        for key, label, bottom in (("hat", "hard hat", y1 + 0.35 * (y2 - y1)),
                                   ("vest", "safety vest", y2)):
            entry[key] = "not detected"
            for index, item in enumerate(detections):
                if item["label"] != label or index in used:
                    continue
                cx = (item["box"][0] + item["box"][2]) / 2
                cy = (item["box"][1] + item["box"][3]) / 2
                if x1 <= cx <= x2 and y1 - 0.05 * (y2 - y1) <= cy <= bottom:
                    entry[key] = "detected"
                    used.add(index)
                    break
        report.append(entry)
    return report


def sample_names(limit=12):
    """Validation photos available on this computer (not part of the repo)."""
    if not VAL_LIST.exists():
        return []
    names = json.loads(VAL_LIST.read_text(encoding="utf-8"))
    return [n for n in names if (IMAGES / n).exists()][:limit]


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, data, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def error(self, message, status=400):
            self.reply(status, json.dumps({"error": message}).encode())

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/samples":
                self.reply(200, json.dumps(sample_names()).encode())
            elif path.startswith("/sample/"):
                name = path[len("/sample/"):]
                if name not in sample_names():  # only these files are served
                    self.error("Unknown sample.", 404)
                    return
                self.reply(200, (IMAGES / name).read_bytes(), "image/jpeg")
            else:
                self.reply(200, PAGE_FILE.read_bytes(),
                           "text/html; charset=utf-8")

        def do_POST(self):
            url = urlsplit(self.path)
            length = int(self.headers.get("Content-Length", 0))
            if url.path != "/detect" or not 0 < length <= MAX_BYTES:
                self.error("Send one image up to 15 MB.")
                return
            raw = np.frombuffer(self.rfile.read(length), np.uint8)
            # OpenCV and the browser both apply EXIF rotation
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None:
                self.error("That file is not a JPEG or PNG image.")
                return
            query = parse_qs(url.query)
            try:
                threshold = float(query.get("threshold", ["0.3"])[0])
            except ValueError:
                threshold = 0.3
            tta = query.get("tta", ["1"])[0] == "1"
            start = time.perf_counter()
            found = detect(model, cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                           min(max(threshold, 0.05), 0.95), tta)
            found = drop_duplicate_people(found)
            self.reply(200, json.dumps({
                "detections": found, "report": safety_check(found),
                "ms": round(1000 * (time.perf_counter() - start)),
            }).encode())

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="runs/best.pt")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    model = CenterDetector(len(NAMES))
    state = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()
    print(f"Open http://localhost:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), make_handler(model)).serve_forever()


if __name__ == "__main__":
    main()
