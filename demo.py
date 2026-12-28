"""Local app: live detection with a helmet / vest check, a data auditor chat
and the results.

Usage: python demo.py            then open http://localhost:8770
Needs models/ppe_cnn_round2_D.pt (model D, hash-checked); --weights runs/best.pt runs the
round-1 model instead. Listens on this computer only; nothing is stored.
"""
import argparse
import faulthandler
import hashlib
import io
import json
import logging
import math
import os
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
import torch
from PIL import Image

from dataset import build_matrix, normalize, warp_image
from eval_tta import BASE, SIZES, fuse
from train import CenterDetector, decode

NAMES = ["person", "hard hat", "safety vest"]
TOO_SMALL = "too small to judge"
JACKET = "hi-vis jacket"  # only the photo detector knows it; a kind of hi-vis clothing of its own, never a vest
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 64_000_000  # a small file can unpack to gigabytes; phone photos are 12 to 50 million
LOCAL_NAMES = {"localhost", "127.0.0.1", "[::1]"}
IMAGES = Path("data/images")
VAL_LIST = Path("data/val_files.json")
PAGE_FILE = Path(__file__).with_name("demo.html")
SCORES = Path("outputs/final_scores.json")
METRICS = Path("outputs/final_metrics.jsonl")
ANNOTATIONS = Path("data/annotations.json")
MAX_QUESTION = 400
REPORT_DIR = Path(__file__).with_name("report")
LOG_DIR = Path("logs")
log = logging.getLogger("safety_app")
_crash_log = None  # stays open for faulthandler while the app runs
# The slider sets one base cut-off; each class moves a little from it. Measured
# on the round-1 model (analysis/cutoff_study.py, outputs/final_cutoff_study.json):
# the best precision/recall balance sat near 0.3 for person and 0.4 for hat and
# vest on all three test sets, so at the default 0.35 these give 0.30 / 0.40 / 0.40.
# Weights listed in CUTOFFS bring their own cut-offs, one set per input size.
CLASS_SHIFT = {"person": -0.05, "hard hat": 0.05, "safety vest": 0.05}
SLIDER_DEFAULT = 0.35
# The app's model: round 2, model D. Never runs/best.pt, which later training starts from.
DEFAULT_WEIGHTS = Path("models/ppe_cnn_round2_D.pt")
DEFAULT_SHA256 = "413c53fdbf3ae40497c8fe5495a6a1443bb43348c41f2b534d7e4d0b48c630f3"
# The active cut-offs per weights (full sha256), and why. Edited by hand only: no study writes here.
CUTOFFS = Path(__file__).with_name("config") / "app_cutoffs.json"


def read_photo(data):
    """Bytes of an uploaded photo -> RGB image. ValueError says what is wrong.
    The size is read from the file header, before anything is unpacked."""
    try:
        with Image.open(io.BytesIO(data)) as header:
            width, height = header.size
    except Exception:  # damaged files fail in many ways
        raise ValueError("That file is not a JPEG or PNG image.") from None
    if width * height > MAX_PIXELS:
        raise ValueError(f"That photo is too large ({width} x {height}). The limit is "
                         f"{MAX_PIXELS // 1_000_000} million pixels.")
    # OpenCV and the browser both apply EXIF rotation
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("That file is not a JPEG or PNG image.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def detect(model, image, threshold=0.3, tta=True, size=BASE, shift=None):
    """RGB image -> [{label, score, box}] in original pixels.

    tta=True merges mirrored and rescaled views (more accurate, about six
    times slower). tta=False is a single pass at `size`: the live camera uses
    384 (about 1.6 times faster than 512, same score on the 31 hand-checked
    photos). Boxes are first mapped to BASE coordinates, so the inverse
    BASE matrix below is right for every size. A box is kept when its score
    reaches threshold + shift[its class] (default shift: CLASS_SHIFT).
    """
    shift = CLASS_SHIFT if shift is None else shift
    height, width = image.shape[:2]
    parts = []
    for size in (SIZES if tta else (size,)):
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
        if score < threshold + shift[NAMES[label]]:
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
    Without a vest, a hi-vis jacket on the person gives vest = "hi-vis jacket": some sites
    accept it and others do not, so a person has to decide.
    """
    people = [d for d in detections if d["label"] == "person"]
    used, report = set(), []
    for number, person in enumerate(people, start=1):
        x1, y1, x2, y2 = person["box"]
        entry = {"person": number, "box": person["box"]}
        if y2 - y1 < min_height:
            entry.update(hat=TOO_SMALL, vest=TOO_SMALL)
            report.append(entry)
            continue
        for key, label, bottom in (("hat", "hard hat", y1 + 0.35 * (y2 - y1)),
                                   ("vest", "safety vest", y2), ("vest", JACKET, y2)):
            if entry.get(key) == "detected":
                continue
            entry[key] = "not detected"
            for index, item in enumerate(detections):
                if item["label"] != label or index in used:
                    continue
                cx = (item["box"][0] + item["box"][2]) / 2
                cy = (item["box"][1] + item["box"][3]) / 2
                if x1 <= cx <= x2 and y1 - 0.05 * (y2 - y1) <= cy <= bottom:
                    entry[key] = JACKET if label == JACKET else "detected"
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


def stats():
    """Scores, final training curve and class counts for the results tab."""
    from llm_auditor import DatasetTools

    curve = []
    if METRICS.exists():
        curve = [[r["epoch"], r["val_map50"]] for r in map(
            json.loads, METRICS.read_text(encoding="utf-8").splitlines()) if r]
    scores = (json.loads(SCORES.read_text(encoding="utf-8"))
              if SCORES.exists() else {})
    coco = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    return {"scores": scores, "curve": curve,
            "classes": DatasetTools(coco).class_distribution()}


def final_model_note():
    """What the helper must know about the final model: its label tools cover only
    the 500 own photos, but the model also learned from other photos."""
    if not SCORES.exists():
        return ""
    scores = json.loads(SCORES.read_text(encoding="utf-8"))
    tests = "; ".join(f"{scores['sets'][name]}: mAP@0.5 {score['map50']}"
                      for name, score in scores["final"].items() if "map50" in score)
    return (f" This is the log of the final model. It was trained on {scores.get('trained_on', 'own and other photos')}; "
            "the validation photos of this log are Atharion photos. The dataset "
            "overview, the class and image chunks and all tools cover only the 500 own photos."
            + (f" Final test scores: {tests}." if tests else ""))


class Auditor:
    """The Phase 3 agent, loaded on the first question (it is slow to load)."""

    def __init__(self, per_hour=0):
        self.lock = threading.Lock()
        self.parts = None
        self.per_hour = per_hour  # 0 = no limit; protects a shared API key
        self.asked = []

    def _load(self):
        from google import genai
        from google.genai import types

        from llm_auditor import (DatasetTools, Retriever, build_documents,
                                 load_dotenv)

        load_dotenv()
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("Set GEMINI_API_KEY (in .env or as a hosting "
                               "secret) to ask questions.")
        coco = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
        metrics = [json.loads(x) for x in METRICS
                   .read_text(encoding="utf-8").splitlines() if x]
        documents = build_documents(coco, metrics)
        documents["training-summary"] += final_model_note()  # sent with every question
        client = genai.Client(http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=4, initial_delay=2, max_delay=20,
                http_status_codes=[429, 500, 502, 503, 504])))
        return client, Retriever(documents), DatasetTools(coco)

    def ask(self, question):
        from llm_auditor import ask

        with self.lock:  # one question at a time
            now = time.time()
            self.asked = [t for t in self.asked if now - t < 3600]
            if self.per_hour and len(self.asked) >= self.per_hour:
                raise RuntimeError("the hourly question limit is reached; "
                                   "try again later")
            self.asked.append(now)
            if self.parts is None:
                self.parts = self._load()
            client, retriever, tools = self.parts
            calls = []
            original = tools.call

            def recording(name, arguments):
                result = original(name, arguments)
                calls.append({"tool": name, "arguments": arguments,
                              "result": result})
                return result

            tools.call = recording
            try:
                model = os.environ.get("GEMINI_MODEL",
                                       "gemini-flash-lite-latest")
                answer = ask(client, model, question, retriever, tools,
                             lambda _: None)
            finally:
                tools.call = original
            return {"answer": answer or "No answer within the tool-call "
                    "limit. Try a narrower question.", "tools": calls}


def setup_logging(folder=LOG_DIR):
    """Request log in logs/app.log, Python crashes there too, native crashes
    (the kind that end with an odd exit code and no traceback) in crash.log.
    Where the folder cannot be written (some hosts), everything goes to the screen."""
    global _crash_log
    try:
        folder.mkdir(exist_ok=True)
        handler = RotatingFileHandler(folder / "app.log", maxBytes=2_000_000,
                                      backupCount=3, encoding="utf-8")
        _crash_log = open(folder / "crash.log", "a", encoding="utf-8")
    except OSError as problem:
        print(f"No log files ({problem}); logging to the screen.", file=sys.stderr)
        handler, _crash_log = logging.StreamHandler(), sys.__stderr__
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    faulthandler.enable(_crash_log)

    def on_crash(kind, value, trace):
        log.critical("the app crashed", exc_info=(kind, value, trace))
        sys.__excepthook__(kind, value, trace)  # still show it on screen
    sys.excepthook = on_crash
    threading.excepthook = lambda args: on_crash(args.exc_type, args.exc_value, args.exc_traceback)


def model_version(path, state):
    """Short, stable id of the weights: first 12 hex digits of the file hash."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    epoch = state.get("epoch") if isinstance(state, dict) else None
    return f"{digest}" + (f"-epoch{epoch}" if epoch else "")


def load_cnn(weights):
    """(model, version) of the first own CNN."""
    state = torch.load(weights, map_location="cpu")
    model = CenterDetector(len(NAMES))
    model.load_state_dict(state["model"])
    return model.eval(), model_version(weights, state)


def check_weights(path, expected=None):
    """Full sha256 of the weights. A missing file or a different hash stops the app:
    it never falls back to other weights on its own."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"{path} not found. Put the weights there, or name others with --weights (for example runs/best.pt)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and digest != expected.lower():
        raise SystemExit(f"{path} has sha256 {digest[:12]}..., expected {expected[:12]}...: not the app's model")
    return digest


def class_shifts(digest, table=CUTOFFS):
    """Per input size, how far each class's cut-off sits from the slider, and where
    the cut-offs come from. Weights without an entry keep CLASS_SHIFT (source None)."""
    entry = json.loads(Path(table).read_text(encoding="utf-8")).get(digest) if Path(table).exists() else None
    if entry is None:
        return {size: dict(CLASS_SHIFT) for size in SINGLE_SIZES}, None
    slider = entry["slider"]
    return ({int(size): {name: round(cut - slider, 4) for name, cut in cuts.items()}
             for size, cuts in entry["cutoffs"].items()}, entry["source"])


def read_threshold(values, default=0.3):
    """Cut-off from the query string; anything odd (text, nan, inf) gives the default."""
    try:
        value = float(values[0]) if values else default
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, 0.05), 0.95)


SINGLE_SIZES = (384, 512)


def onnx_path(weights, size):
    """runs/best.pt -> runs/best_384.onnx"""
    weights = Path(weights)
    return weights.with_name(f"{weights.stem}_{size}.onnx")


class OnnxModel:
    """Runs the exported ONNX files (about 20 to 25% faster on a laptop CPU).
    Sizes without a file, such as the 640 px view of the careful check, use
    PyTorch."""

    def __init__(self, sessions, fallback):
        self.sessions, self.fallback = sessions, fallback

    def __call__(self, x):
        session = self.sessions.get(x.shape[-1])
        if session is None:
            return self.fallback(x)
        heatmap, size, offset = session.run(None, {"x": x.contiguous().numpy()})
        return {"heatmap": torch.from_numpy(heatmap), "size": torch.from_numpy(size),
                "offset": torch.from_numpy(offset)}


def load_onnx(weights, version, fallback, sizes=None):
    """The ONNX engine, or None if a file is missing, onnxruntime is missing,
    or a file was exported from other weights (it would run an old model)."""
    try:
        import onnxruntime as ort
    except ImportError:
        log.info("onnxruntime is not installed; using PyTorch")
        return None
    sessions = {}
    for size in sizes or SINGLE_SIZES:
        path = onnx_path(weights, size)
        if not path.exists():
            log.info("%s not found (run export_onnx.py); using PyTorch", path)
            return None
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        found = session.get_modelmeta().custom_metadata_map.get("model_version")
        if found != version:
            log.warning("%s comes from other weights (%s, not %s); using PyTorch. Run export_onnx.py again.",
                        path, found, version)
            return None
        sessions[size] = session
    return OnnxModel(sessions, fallback)


def read_size(query):
    """Input size for the single pass. Only sizes that were measured are allowed."""
    try:
        value = int(query.get("size", [BASE])[0])
    except (TypeError, ValueError):
        return BASE
    return value if value in SINGLE_SIZES else BASE


def read_tta(query):
    """The careful check (TTA) is slow, so it runs only when asked for."""
    return query.get("tta", ["0"])[0] == "1"


_stats_cache = {}


def cached_stats():
    """stats() reads and counts the whole label file; redo it only when a file changes."""
    key = tuple(f.stat().st_mtime if f.exists() else 0 for f in (SCORES, METRICS, ANNOTATIONS))
    if _stats_cache.get("key") != key:
        _stats_cache.update(key=key, value=stats())
    return _stats_cache["value"]


def make_handler(model, auditor=None, info=None):
    detector_lock = threading.Lock()
    info = {"model_version": "unknown", "engine": "pytorch",
            "shifts": {size: dict(CLASS_SHIFT) for size in SINGLE_SIZES}, "cutoff_source": None, **(info or {})}
    started = time.time()
    counters = {"requests": 0, "errors": 0, "last_detect": None}
    counter_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        timeout = 30  # seconds without any data: a stalled upload must not hold a thread

        def log_message(self, *_):
            pass  # every request is logged once, with its timing, in serve()

        def reply(self, status, data, kind="application/json", extra=()):
            self.status = status
            try:
                self.send_response(status)
                self.send_header("Content-Type", kind)
                for key, value in extra:
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except ConnectionError:  # also ConnectionAbortedError, common on Windows
                pass  # the browser moved on to another photo

        def error(self, message, status=400):
            self.reply(status, json.dumps({"error": message}).encode())

        def serve(self, work):
            self.status, self.note = None, ""
            start = time.perf_counter()
            path = urlsplit(self.path).path
            try:
                work()
            except TimeoutError:
                self.close_connection = True
                self.error("The upload stopped before it was complete.", 408)
            except Exception:
                log.exception("error while serving %s %s", self.command, path)
                with counter_lock:
                    counters["errors"] += 1
                if self.status is None:
                    self.error("Something went wrong on the server. The details are in logs/app.log.", 500)
            finally:
                with counter_lock:
                    counters["requests"] += 1
                log.info("%s %s %s %d ms%s", self.command, path, self.status,
                         round(1000 * (time.perf_counter() - start)), self.note)

        def do_GET(self):
            self.serve(self.get)

        def do_POST(self):
            self.serve(self.post)

        def health(self):
            with counter_lock:
                last = counters["last_detect"]
                body = {
                    "status": "ok" if model is not None else "no model loaded",
                    "model": {"loaded": model is not None, "version": info["model_version"],
                              "sizes": {"photos": BASE, "camera": 384, "allowed": list(SINGLE_SIZES)},
                              "engine": info["engine"], "photos_by": info["photo"].name if info.get("photo") else info["model_version"],
                              "cut_offs": {str(size): {name: round(SLIDER_DEFAULT + s, 3) for name, s in shift.items()}
                                           for size, shift in info["shifts"].items()},
                              "cut_off_source": info["cutoff_source"] or "round-1 defaults: no entry for these weights"},
                    "helper": {"loaded": bool(auditor is not None and getattr(auditor, "parts", None) is not None)},
                    "uptime_s": round(time.time() - started),
                    "requests": counters["requests"], "errors": counters["errors"],
                    "last_photo_s_ago": None if last is None else round(time.time() - last, 1),
                }
            self.reply(200 if model is not None else 503, json.dumps(body).encode())

        def get(self):
            path = urlsplit(self.path).path
            if path == "/healthz":
                self.health()
            elif path == "/stats":
                self.reply(200, json.dumps(cached_stats()).encode())
            elif path in ("/report/body", "/report/data", "/report.pdf", "/report/quick.pdf"):
                files = {"/report/body": ("report_body.html", "text/html; charset=utf-8", None),
                         "/report/data": ("report_data.json", "application/json", None),
                         "/report.pdf": ("Project_Report.pdf", "application/pdf", "PPE_Project_Report_Full.pdf"),
                         "/report/quick.pdf": ("Quick_Report.pdf", "application/pdf", "PPE_Project_Quick_Sheet.pdf")}
                name, kind, download = files[path]
                file = REPORT_DIR / name
                if not file.exists():
                    self.error("Report not built. Run: python report/build_report.py", 404)
                    return
                self.reply(200, file.read_bytes(), kind,
                           (("Content-Disposition", f'attachment; filename="{download}"'),) if download else ())
            elif path == "/samples":
                self.reply(200, json.dumps(sample_names()).encode())
            elif path.startswith("/sample/"):
                name = path[len("/sample/"):]
                if name not in sample_names():  # only these files are served
                    self.error("Unknown sample.", 404)
                    return
                self.reply(200, (IMAGES / name).read_bytes(), "image/jpeg")
            elif path in ("/", "/index.html"):
                self.reply(200, PAGE_FILE.read_bytes(),
                           "text/html; charset=utf-8")
            else:
                self.error("Page not found.", 404)

        def from_this_app(self):
            """Browsers name the page a POST comes from. Another website must not be
            able to use this app, or the Gemini key behind it, through a visitor."""
            host = self.headers.get("Host", "")
            if info.get("local") and host.rsplit(":", 1)[0] not in LOCAL_NAMES:
                return False  # a foreign name that was pointed at this computer
            origin = self.headers.get("Origin")
            return origin is None or urlsplit(origin).netloc == host

        def post(self):
            url = urlsplit(self.path)
            if not self.from_this_app():
                # Closing with unread data makes Windows drop the connection before the answer arrives
                sent = self.headers.get("Content-Length", "")
                self.rfile.read(min(int(sent), 65536) if sent.isdigit() else 0)
                self.error("Requests from other websites are not allowed.", 403)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                self.error("Content-Length must be a number.")
                return
            if url.path == "/ask":
                self.answer(length)
                return
            if url.path != "/detect" or not 0 < length <= MAX_BYTES:
                self.error("Send one image up to 15 MB.")
                return
            try:
                image = read_photo(self.rfile.read(length))
            except ValueError as problem:
                self.error(str(problem))
                return
            query = parse_qs(url.query)
            threshold, tta, size = read_threshold(query.get("threshold")), read_tta(query), read_size(query)
            start = time.perf_counter()
            careful = info.get("photo") if tta else None  # the larger detector is only for photos, never for the camera
            with detector_lock:
                if careful:
                    found = careful(image, threshold - SLIDER_DEFAULT)
                else:
                    found = detect(model, image, threshold, tta, size, shift=info["shifts"][BASE if tta else size])
            found = drop_duplicate_people(found)
            with counter_lock:
                counters["last_detect"] = time.time()
            self.note = (f" photo={image.shape[1]}x{image.shape[0]} size={'tta' if tta else size}"
                         f" cutoff={threshold:.2f} careful={int(tta)} boxes={len(found)}")
            self.reply(200, json.dumps({
                "detections": found, "report": safety_check(found),
                "ms": round(1000 * (time.perf_counter() - start)),
                "model": careful.name if careful else info["model_version"], "size": "tta" if tta else size,
            }).encode())

        def answer(self, length):
            if not 0 < length <= 4096:
                self.error("Type a question.")
                return
            try:
                question = json.loads(self.rfile.read(length))["question"]
            except (ValueError, KeyError, TypeError):
                self.error("Send {\"question\": \"...\"}.")
                return
            question = str(question).strip()
            if not question or len(question) > MAX_QUESTION:
                self.error(f"Ask a question of 1 to {MAX_QUESTION} "
                           "characters.")
                return
            self.note = f" question_chars={len(question)}"  # the text itself is not logged
            try:
                self.reply(200, json.dumps(auditor.ask(question)).encode())
            except Exception as problem:  # show the reason, keep serving
                log.warning("the helper failed: %s", problem)
                self.error(f"The auditor failed: {problem}", 503)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS),
                        help="default: model D; its hash is checked before it is used")
    parser.add_argument("--sha256", help="stop unless --weights has exactly this hash")
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("PORT", 8770)))
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0 to serve other machines (hosting)")
    parser.add_argument("--ask-limit", type=int,
                        default=int(os.environ.get("ASK_LIMIT_PER_HOUR", 0)),
                        help="questions per hour, 0 for no limit")
    parser.add_argument("--engine", choices=("auto", "onnx", "pytorch"), default="auto",
                        help="auto: ONNX files if they match the weights, else PyTorch")
    parser.add_argument("--photo-model", nargs="+", metavar="FOLDER",
                        help="pretrained detector(s) for uploaded photos; the camera keeps --weights")
    args = parser.parse_args()
    setup_logging()
    expected = args.sha256 or (DEFAULT_SHA256 if Path(args.weights) == DEFAULT_WEIGHTS else None)
    digest = check_weights(args.weights, expected)
    shifts, cutoff_source = class_shifts(digest)
    if cutoff_source is None:
        log.warning("no cut-offs for %s in %s; using the round-1 class shifts", digest[:12], CUTOFFS)
    model, version = load_cnn(args.weights)
    engine = None if args.engine == "pytorch" else load_onnx(args.weights, version, model)
    if args.engine == "onnx" and engine is None:
        raise SystemExit(f"--engine onnx: no matching ONNX files. Run: python export_onnx.py {args.weights}")
    photo = None
    if args.photo_model:
        from photo_detector import PhotoDetector
        photo = PhotoDetector(args.photo_model)
    log.info("app started: weights=%s version=%s engine=%s port=%s photos=%s", args.weights, version,
             "onnx" if engine else "pytorch", args.port, photo.name if photo else version)
    print(f"Open http://localhost:{args.port}  (logs in {LOG_DIR / 'app.log'})", flush=True)
    ThreadingHTTPServer((args.host, args.port), make_handler(
        engine or model, Auditor(args.ask_limit),
        {"model_version": version, "engine": "onnx" if engine else "pytorch",
         "shifts": shifts, "cutoff_source": cutoff_source, "photo": photo,
         "local": args.host in ("127.0.0.1", "localhost", "::1")})).serve_forever()


if __name__ == "__main__":
    main()
