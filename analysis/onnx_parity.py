"""Do the ONNX files give the app the same boxes as PyTorch, and how much faster are they?

    python analysis/onnx_parity.py [weights]      (default: the app's model)

Runs the app's own single-pass path (demo.detect, then drop_duplicate_people) on
the 170 Atharion validation photos and the 31 hand-checked photos, at 384 and
512, once with PyTorch and once with ONNX. Boxes are kept from score 0.05 so
that small score differences near any cut-off show up. Writes
outputs/onnx_parity_<first 12 hash characters>.json.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import demo  # noqa: E402
from train import CenterDetector  # noqa: E402

FLOOR = 0.05
GRID = [round(0.10 + 0.05 * k, 2) for k in range(15)]  # 0.10 ... 0.80
SETS = {"atharion_valid": "data_ext/atharion_valid.json", "own31_hand": "data_ext/val_gold.json"}
ZERO = {name: 0.0 for name in demo.NAMES}


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def compare(first, second):
    """Pair boxes of the same class one to one; report what does not agree."""
    unused = list(second)
    pairs, lonely = [], []
    for d in first:
        best = max(((iou(d["box"], e["box"]), k) for k, e in enumerate(unused) if e["label"] == d["label"]), default=(0, None))
        if best[0] >= 0.9:
            pairs.append((d, unused.pop(best[1])))
        else:
            lonely.append(d)
    lonely += unused
    box_diff = max((max(abs(p - q) for p, q in zip(a["box"], b["box"])) for a, b in pairs), default=0.0)
    score_diff = max((abs(a["score"] - b["score"]) for a, b in pairs), default=0.0)
    flips = sum(1 for a, b in pairs for cut in GRID if (a["score"] >= cut) != (b["score"] >= cut))
    flips += sum(1 for d in lonely for cut in GRID if d["score"] >= cut)  # an unpaired box is kept at these cut-offs
    return {"paired": len(pairs), "unpaired": len(lonely), "box_px": box_diff, "score": score_diff, "flips": flips}


def main(weights=demo.DEFAULT_WEIGHTS):
    digest = demo.check_weights(weights, demo.DEFAULT_SHA256 if Path(weights) == demo.DEFAULT_WEIGHTS else None)
    state = torch.load(weights, map_location="cpu")
    model = CenterDetector(len(demo.NAMES))
    model.load_state_dict(state["model"])
    model.eval()
    engine = demo.load_onnx(weights, demo.model_version(weights, state), model)
    if engine is None:
        raise SystemExit(f"no matching ONNX files next to {weights}: run python export_onnx.py {weights}")
    torch.set_num_threads(4)
    result = {"weights": Path(weights).as_posix(), "sha256": digest, "floor": FLOOR, "grid": GRID, "sizes": {}}
    photos = []
    for title, path in SETS.items():
        coco = json.loads(Path(path).read_text(encoding="utf-8"))
        photos += [(title, Path("data/images") / i["file_name"]) for i in coco["images"]]
    for size in demo.SINGLE_SIZES:
        totals = {"photos": 0, "paired": 0, "unpaired": 0, "box_px": 0.0, "score": 0.0, "flips": 0}
        times = {"pytorch": [], "onnx": []}
        for k, (_, path) in enumerate(photos):
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            found = {}
            for name, net in (("pytorch", model), ("onnx", engine)):
                start = time.perf_counter()
                found[name] = demo.drop_duplicate_people(demo.detect(net, image, FLOOR, tta=False, size=size, shift=ZERO))
                if k >= 3:  # the first photos warm up both engines
                    times[name].append(1000 * (time.perf_counter() - start))
            row = compare(found["pytorch"], found["onnx"])
            totals["photos"] += 1
            for key in ("paired", "unpaired", "flips"):
                totals[key] += row[key]
            totals["box_px"] = max(totals["box_px"], row["box_px"])
            totals["score"] = max(totals["score"], row["score"])
        totals.update({f"median_ms_{name}": round(statistics.median(v), 1) for name, v in times.items()})
        totals["box_px"], totals["score"] = round(totals["box_px"], 4), round(totals["score"], 6)
        result["sizes"][str(size)] = totals
        print(size, json.dumps(totals), flush=True)
    out = Path(f"outputs/onnx_parity_{digest[:12]}.json")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else demo.DEFAULT_WEIGHTS)
