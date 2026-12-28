"""Is one detector better than another on photos of places it never saw? Paired bootstrap over saved boxes.

Usage: python analysis/paired_photos.py first=<folder> name=<folder> [...] [--out outputs/paired_photos.json]
Each folder holds the teacher_<set>.json files that teacher.py and finetune_v2.py write. Three sets: the 43 Atharion test
photos without a known shared scene, 300 photos of plant cameras (people only) and 300 SH17 photos. The same resampled
photos for all models. The interval is too narrow for the plant cameras, where many photos show the same place, and it
says nothing about chance in training: every model is one training run.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.compare_models import average_precision, photo_matches  # noqa: E402
from analysis.pass_marks import read, shown  # noqa: E402

SETS = {"atharion_test": "data_ext/test.json", "sfchd_unseen": "data_tests/sfchd_unseen.json", "sh17_val": "data_tests/sh17_val.json"}


def as_tensors(rows):
    """(corner boxes, scores, items from 0) of one photo."""
    boxes = torch.tensor([r["bbox"] for r in rows], dtype=torch.float32).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    return boxes, torch.tensor([r.get("score", 1.0) for r in rows]), torch.tensor([r["category_id"] - 1 for r in rows], dtype=torch.long)


def matches(coco, found, keep):
    """Right and wrong boxes per photo for the photos in `keep` (ids)."""
    truth, mine = defaultdict(list), defaultdict(list)
    for a in coco["annotations"]:
        if not a.get("ignore") and a["category_id"] <= 3:
            truth[a["image_id"]].append(a)
    for r in found:
        if r["category_id"] <= 3:
            mine[r["image_id"]].append(r)
    rows = []
    for i in keep:
        boxes, _, labels = as_tensors(truth[i])
        rows.append(photo_matches({"boxes": boxes, "labels": labels}, as_tensors(mine[i])))
    return rows


def interval(first, other, groups, rounds=1000, seed=0):
    """Difference of the mean AP50 and its 95% interval; whole groups of photos (scenes, or single photos) are drawn."""
    rng, differences = random.Random(seed), []
    for _ in range(rounds):
        pick = [p for _ in groups for p in groups[rng.randrange(len(groups))]]
        differences.append(average_precision(other, pick) - average_precision(first, pick))
    differences.sort()
    everything = [p for g in groups for p in g]
    return (average_precision(other, everything) - average_precision(first, everything),
            differences[int(0.025 * rounds)], differences[int(0.975 * rounds) - 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    parser.add_argument("--out", type=Path, default=Path("outputs/paired_photos.json"))
    args = parser.parse_args()
    models = dict(m.split("=", 1) for m in args.models)
    clean = set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    report = {}
    for title in args.sets:
        coco = read(SETS[title])
        photos = [i for i in coco["images"] if title != "atharion_test" or i["file_name"] in clean]
        found = {name: matches(coco, shown(read(Path(folder) / f"teacher_{title}.json")), [i["id"] for i in photos]) for name, folder in models.items()}
        first, *others = models
        everything, groups = list(range(len(photos))), [[k] for k in range(len(photos))]
        rows = {name: {"AP50": round(average_precision(m, everything), 3)} for name, m in found.items()}
        for name in others:
            difference, low, high = interval(found[first], found[name], groups)
            rows[name].update({f"minus {first}": round(difference, 3), "95% interval": [round(low, 3), round(high, 3)],
                               "verdict": "better" if low > 0 else "worse" if high < 0 else "not shown"})
        report[title] = {"photos": len(photos), **rows}
        print(title, json.dumps(report[title]), flush=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
