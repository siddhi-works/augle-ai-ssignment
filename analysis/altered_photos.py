"""How much of the score on the 43 development photos comes from pictures that their makers had already altered?

    python analysis/altered_photos.py

Judged by eye on 2026-12-25, after the scores were known, so this describes the test and is no new result: one collage of
several photos and five photos mirrored at their edges. Writes outputs/altered_photos.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pass_marks import read, shown  # noqa: E402
from paths import STORE  # noqa: E402
from photo_detector import iou  # noqa: E402

MODELS = {"version 2": f"{STORE}/PPE_v2_finetune/result/runs_v2/boxes", "RT-DETR": f"{STORE}/PPE_round3/halves_rtdetr/whole",
          "chosen pair": f"{STORE}/PPE_round3/halves_joined_s95"}


def match(truth, rows):
    """(scores, right or not, number of labels) of one photo and class, COCO style."""
    rows, free, right = sorted(rows, key=lambda r: -r["score"])[:100], set(range(len(truth))), []
    for r in rows:
        overlap = iou(r["bbox"], truth) if truth else np.zeros(0)
        best = max((k for k in free if overlap[k] >= 0.5), key=lambda k: overlap[k], default=None)
        right.append(best is not None)
        free.discard(best)
    return np.array([r["score"] for r in rows]), np.array(right, bool), len(truth)


def ap(parts):
    scores, right, count = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), sum(p[2] for p in parts)
    if not count:
        return np.nan
    tp = np.cumsum(right[np.argsort(-scores, kind="stable")])
    precision = np.maximum.accumulate((tp / np.arange(1, len(tp) + 1))[::-1])[::-1]
    return 100 * np.r_[precision, 0][np.searchsorted(tp / count, np.linspace(0, 1, 101))].mean()


def main():
    test, clean = read("data_ext/test.json"), set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    photos = [i for i in test["images"] if i["file_name"] in clean]
    altered = {k: photos[k]["file_name"] for k in (0, 1, 2, 7, 25, 27)}
    groups = {"all 43": range(43), "without the two crowded altered ones": [k for k in range(43) if k not in (2, 7)],
              "without all six altered ones": [k for k in range(43) if k not in altered]}
    labels = [[[a["bbox"] for a in test["annotations"] if a["image_id"] == i["id"] and a["category_id"] == c and not a.get("ignore")] for c in (1, 2, 3)] for i in photos]
    share = [sum(map(len, labels[k])) for k in range(43)]
    report = {"altered": altered, "labels": {"all": sum(share), "two crowded altered": share[2] + share[7], "six altered": sum(share[k] for k in altered)}}
    draw = np.random.default_rng(0).integers
    for name, folder in MODELS.items():
        rows = shown(read(f"{folder}/teacher_atharion_test.json"))
        found = [[match(labels[k][c - 1], [r for r in rows if r["image_id"] == i["id"] and r["category_id"] == c]) for c in (1, 2, 3)] for k, i in enumerate(photos)]
        report[name] = {}
        for group, chosen in groups.items():
            chosen = list(chosen)
            each = [ap([found[k][c] for k in chosen]) for c in range(3)]
            spread = [np.nanmean([ap([found[k][c] for k in np.array(chosen)[draw(0, len(chosen), len(chosen))]]) for c in range(3)]) for _ in range(500)]
            report[name][group] = {"mAP50": round(float(np.mean(each)), 1), "person, hat, vest": [round(float(v), 1) for v in each],
                                   "95% interval over photos": np.percentile(spread, [2.5, 97.5]).round(1).tolist()}
            print(name, "|", group, report[name][group], flush=True)
    print(report["altered"], report["labels"])
    Path("outputs/altered_photos.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
