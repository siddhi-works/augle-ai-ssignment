"""Why does the app miss a worker? Each miss is traced back through the detector's own steps.

    python analysis/missed_workers.py [--size 512] [--corrected]

For every labelled worker of at least 80 px that has no box in the app (single
pass, active cut-offs, drop_duplicate_people), look at the person candidates
before any cut-off or overlap removal, and give the first reason that fits:

  matched to another worker  a good box is shown, but it is counted for a neighbour (crowds, doubled labels)
  suppressed                 a good box above the cut-off was removed as an overlap
  wrong box                  a box above the cut-off sits on the worker but overlaps less than 0.5
  low confidence             a good box exists with a score from 0.10 up to the cut-off
  almost no response         no candidate, good or bad, above 0.10 for this worker

  weak and wrong box         candidates from 0.10 up to the cut-off, none of them good

"Good" means IoU >= 0.5 with the label. How much other labelled people cover the
worker, and whether the photo cuts the worker off, is recorded next to the
reason: it is a circumstance, not proof of the cause.
--corrected uses the labels of data/eval_corrections_v1.json.
Writes outputs/missed_workers_<hash>_<size>[_v1].json.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import corrected_eval  # noqa: E402
import demo  # noqa: E402
from app_cutoffs import iou, labels_of  # noqa: E402
from dataset import build_matrix  # noqa: E402
from train import CenterDetector, decode  # noqa: E402
from worker_check import MIN_HEIGHT, SETS, centre, covered  # noqa: E402

WEAK = 0.10
REASONS = ("matched to another worker", "suppressed", "wrong box", "low confidence", "weak and wrong box", "almost no response")


def person_candidates(outputs, image, size, **steps):
    """Person boxes from decode() with the given steps, in photo pixels, as (score, box)."""
    boxes, scores, labels = decode(outputs, threshold=0.01, **steps)[0]
    keep = labels == demo.NAMES.index("person")
    height, width = image.shape[:2]
    back = np.linalg.inv(build_matrix(width, height, size))
    found = []
    for box, score in zip(boxes[keep].tolist(), scores[keep].tolist()):
        x1, y1 = (back @ [box[0], box[1], 1])[:2]
        x2, y2 = (back @ [box[2], box[3], 1])[:2]
        found.append((score, [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]))
    return found


class Keep:
    """The detector, remembering its last raw output, so that it runs once per photo."""
    def __init__(self, engine):
        self.engine = engine

    def __call__(self, x):
        self.last = self.engine(x)
        return self.last


def match(shown, people):
    """The app's boxes to workers, one to one, in score order: worker -> box index."""
    taken = {}
    for r in sorted(range(len(shown)), key=lambda r: -shown[r][0]):
        best = max(((iou(shown[r][1], p), k) for k, p in enumerate(people) if k not in taken), default=(0, None))
        if best[0] >= 0.5:
            taken[best[1]] = r
    return taken


def reason(k, people, shown, raw, cutoff):
    """Why worker k has no box. `raw` holds all candidates before cut-off and overlap removal."""
    def mine(box):  # a poor box belongs to the worker it covers best
        inside = people[k][0] <= centre(box)[0] <= people[k][2] and people[k][1] <= centre(box)[1] <= people[k][3]
        return inside and iou(box, people[k]) >= 0.1 and iou(box, people[k]) >= max(iou(box, p) for p in people)
    good = [c for c in raw if iou(c[1], people[k]) >= 0.5]
    poor = [c for c in raw if iou(c[1], people[k]) < 0.5 and mine(c[1])]
    best_good, best_poor = (max((s for s, _ in group), default=0.0) for group in (good, poor))
    if any(iou(b, people[k]) >= 0.5 for _, b in shown):
        name = REASONS[0]
    elif any(s >= cutoff and iou(b, people[k]) < 0.5 and mine(b) for s, b in shown):
        name = REASONS[2]
    elif best_good >= cutoff:
        name = REASONS[1]
    elif best_good >= WEAK:
        name = REASONS[3]
    elif best_poor >= WEAK:
        name = REASONS[4]
    else:
        name = REASONS[5]
    return name, round(best_good, 3), round(best_poor, 3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, choices=demo.SINGLE_SIZES, default=512)
    parser.add_argument("--corrected", action="store_true", help="use the corrected labels, version 1")
    args = parser.parse_args(argv)
    sets = {k: v[1] for k, v in corrected_eval.build(only=SETS).items()} if args.corrected else SETS
    digest = demo.check_weights(demo.DEFAULT_WEIGHTS, demo.DEFAULT_SHA256)
    state = torch.load(demo.DEFAULT_WEIGHTS, map_location="cpu")
    model = CenterDetector(len(demo.NAMES))
    model.load_state_dict(state["model"])
    model.eval()
    engine = Keep(demo.load_onnx(demo.DEFAULT_WEIGHTS, demo.model_version(demo.DEFAULT_WEIGHTS, state), model) or model)
    shift = demo.class_shifts(digest)[0][args.size]
    cutoff = demo.SLIDER_DEFAULT + shift["person"]
    result = {"sha256": digest, "size": args.size, "person_cut_off": round(cutoff, 2), "sets": {}}
    for title, path in sets.items():
        missed, large = [], 0
        for file_name, truth, _ in labels_of(json.loads(Path(path).read_text(encoding="utf-8"))):
            people = truth["person"]
            image = cv2.cvtColor(cv2.imread(str(Path("data/images") / file_name)), cv2.COLOR_BGR2RGB)
            found = demo.drop_duplicate_people(demo.detect(engine, image, demo.SLIDER_DEFAULT, tta=False, size=args.size, shift=shift))
            shown = [(d["score"], d["box"]) for d in found if d["label"] == "person"]
            height, width = image.shape[:2]
            raw = person_candidates(engine.last, image, args.size, top_k=1000, nms_iou=1.0)
            matched = match(shown, people)
            for k, box in enumerate(people):
                if box[3] - box[1] < MIN_HEIGHT:
                    continue
                large += 1
                if k in matched:
                    continue
                why, good, poor = reason(k, people, shown, raw, cutoff)
                others = [p for j, p in enumerate(people) if j != k]
                missed.append({"photo": file_name, "worker": k, "box": [round(v) for v in box], "reason": why,
                               "best_good_score": good, "best_poor_score": poor,
                               "covered_by_others": round(max((covered(box, p) for p in others), default=0.0), 2),
                               "cut_off_by_photo": box[0] <= 2 or box[1] <= 2 or box[2] >= width - 2 or box[3] >= height - 2,
                               "height_share": round((box[3] - box[1]) / max(height, width), 3)})
        counts = Counter(m["reason"] for m in missed)
        result["sets"][title] = {"large_workers": large, "missed": len(missed),
                                 "reasons": {r: counts.get(r, 0) for r in REASONS}, "workers": missed}
        print(title, large, len(missed), result["sets"][title]["reasons"], flush=True)
    out = Path(f"outputs/missed_workers_{digest[:12]}_{args.size}{'_v1' if args.corrected else ''}.json")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
