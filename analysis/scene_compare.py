"""Paired comparison on photos that share no found scene with training (data_scene/).

    python analysis/scene_compare.py CONTROL.pt CAPPED.pt [CONTROL2.pt CAPPED2.pt] [--name scenes] [--set valid holdout]

Give the models in pairs, one pair per seed. Main number: people found at score
0.30 (IoU 0.5), capped minus control, averaged over the pairs. The range comes
from resampling whole scenes, the same ones for every model, so it holds the
variation between photos, not the one between training runs: two seeds show
only roughly how large that is. Also: precision for people, AP50 for hats and
vests, people by height, and the gain without any single scene. With both sets
it also compares on all their photos together: the validation set alone is too
small to show a gain of 5 points.
Writes outputs/scene_compare_<name>.json.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.compare_models import NAMES, average_precision, detections, photo_matches  # noqa: E402
from dataset import CocoDetectionDataset  # noqa: E402
from paths import STORE  # noqa: E402

SETS = {"valid": "data_scene/eval_valid.json", "holdout": "data_scene/eval_holdout.json"}
PHOTOS, CUT, DRAWS, SEED = STORE / "ppe_datasets/images", 0.30, 1000, 42
HEIGHTS = {"small (under 30% of the photo)": (0, 0.3), "middle": (0.3, 0.6), "large (60% or more)": (0.6, 9)}


def found_people(truth, detection, size):
    """[(found at the cut-off, height as a share of the photo)] for one photo, one box per person."""
    from torchvision.ops import box_iou
    people = truth["boxes"][truth["labels"] == 0]
    boxes, scores, labels = detection
    keep = (labels == 0) & (scores >= CUT)
    boxes, taken = boxes[keep][scores[keep].argsort(descending=True, stable=True)], set()
    table = box_iou(boxes, people) if len(boxes) and len(people) else []
    for row in table:
        best = max(((float(v), k) for k, v in enumerate(row) if k not in taken), default=(0, None))
        if best[0] >= 0.5:
            taken.add(best[1])
    return [(k in taken, float(p[3] - p[1]) / size) for k, p in enumerate(people)]


def measure(matches, photos):
    """Recall and precision for people at the cut-off, AP50 for each item, over these photos (repeats allowed)."""
    right = sum(int(matches[p][0][1][matches[p][0][0] >= CUT].sum()) for p in photos)
    drawn = sum(int((matches[p][0][0] >= CUT).sum()) for p in photos)
    people = sum(matches[p][0][2] for p in photos)
    only = lambda item: average_precision([[m[item] if i == item else (np.zeros(0), np.zeros(0, bool), 0) for i in range(3)] for m in (matches[p] for p in photos)], range(len(photos)))
    return {"people found": right / max(people, 1), "people precision": right / max(drawn, 1), **{f"{NAMES[i]} AP50": only(i) for i in range(3)}}


def compare(matches, scenes, draws=DRAWS):
    """Mean over the pairs of (second - first), its range over resampled scenes, and without each single scene."""
    groups = defaultdict(list)
    for photo, scene in enumerate(scenes):
        groups[scene].append(photo)
    names, rng = sorted(groups), np.random.default_rng(SEED)

    def gain(photos):
        parts = [{k: v - a[k] for k, v in measure(second, photos).items()} for first, second in zip(matches[0::2], matches[1::2]) for a in [measure(first, photos)]]
        return {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}
    samples = [gain([p for g in rng.integers(0, len(names), len(names)) for p in groups[names[g]]]) for _ in range(draws)]
    everything = gain(range(len(scenes)))
    result = {k: {"gain": round(v, 4), "95%": [round(float(np.quantile([s[k] for s in samples], q)), 4) for q in (0.025, 0.975)]} for k, v in everything.items()}
    largest = sorted(names, key=lambda n: -len(groups[n]))[:10]
    result["people found"]["least gain without one of the 10 largest scenes"] = round(min(
        gain([p for n in names if n != left for p in groups[n]])["people found"] for left in largest), 4)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--name", default="scenes")
    parser.add_argument("--set", nargs="+", choices=list(SETS), default=["valid"], help="holdout: only for the final decision")
    args = parser.parse_intermixed_args()
    if len(args.models) % 2:
        parser.error("give the models in pairs: control, capped, control, capped ...")
    report, together, places = {}, [[] for _ in args.models], []
    for title in args.set:
        data = CocoDetectionDataset(SETS[title], PHOTOS, size=512)
        truths, scenes = [data[k][1] for k in range(len(data))], [i["scene"] for i in data.images]
        matches, rows = [], {}
        for number, model in enumerate(args.models):
            found = detections(model, data)
            matches.append([photo_matches(t, d) for t, d in zip(truths, found)])
            people = [p for t, d in zip(truths, found) for p in found_people(t, d, 512)]
            rows[f"{number}: {model}"] = {**{k: round(v, 4) for k, v in measure(matches[-1], range(len(truths))).items()},
                                          "people found by height": {n: f"{sum(f for f, h in people if a <= h < b)} of {sum(a <= h < b for _, h in people)}" for n, (a, b) in HEIGHTS.items()}}
        report[title] = {"photos": len(truths), "scenes": len(set(scenes)), "people": sum(m[0][2] for m in matches[0]), "models": rows, "second minus first": compare(matches, scenes)}
        print(title, json.dumps(report[title], indent=1), flush=True)
        together, places = [a + b for a, b in zip(together, matches)], places + [(title, s) for s in scenes]
    if len(args.set) > 1:
        report["together"] = {"photos": len(places), "scenes": len(set(places)), "people": sum(m[0][2] for m in together[0]),
                              "models": {f"{k}: {m}": {n: round(v, 4) for n, v in measure(together[k], range(len(places))).items()} for k, m in enumerate(args.models)},
                              "second minus first": compare(together, places)}
        print("together", json.dumps(report["together"], indent=1), flush=True)
    Path(f"outputs/scene_compare_{args.name}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
