"""Do new photos or a longer pretraining make version 2 better? Judges saved boxes by the marks of decisions.md, D106 and D111. CPU.

    python analysis/pilot_compare.py <folder of the trial run> <folder of the pretraining run>      writes outputs/pilot_compare.json

AP at IoU 0.5 as in analysis/check_set.py. Whole scenes (plant photos: cameras) are drawn again 1,000 times, the same ones for all runs.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pass_marks import read  # noqa: E402

KINDS, ROUNDS = {1: "person", 2: "hard hat", 3: "safety vest"}, 1000


def matched(coco, images, rows, kinds):
    """For each kind and photo: scores of the counted boxes, which are right, and the number of labelled objects."""
    ids, truth = {i["id"] for i in images}, COCO()
    with contextlib.redirect_stdout(io.StringIO()):
        truth.dataset = {**coco, "images": images, "annotations": [{**a, "iscrowd": int(a.get("ignore") or a.get("iscrowd") or 0), "area": a["bbox"][2] * a["bbox"][3]}
                                                                   for a in coco["annotations"] if a["image_id"] in ids]}
        truth.createIndex()
        judge = COCOeval(truth, truth.loadRes([{k: r[k] for k in ("image_id", "category_id", "bbox", "score")} for r in rows if r["image_id"] in ids and r["category_id"] in kinds]), "bbox")
        judge.params.iouThrs, judge.params.catIds, judge.params.imgIds = np.array([0.5]), list(kinds), [i["id"] for i in images]
        judge.params.areaRng, judge.params.areaRngLbl = [[0, 1e10]], ["all"]
        judge.evaluate()
    result = []
    for k in range(len(kinds)):
        each = []
        for e in judge.evalImgs[k * len(images):(k + 1) * len(images)]:
            if e is None:
                each.append((np.zeros(0), np.zeros(0, bool), 0))
            else:
                used = ~e["dtIgnore"][0].astype(bool)
                each.append((np.array(e["dtScores"])[used], e["dtMatches"][0][used] > 0, int((~e["gtIgnore"].astype(bool)).sum())))
        result.append(each)
    return result


def ap(each, pick):
    count = sum(each[j][2] for j in pick)
    if not count:
        return np.nan
    scores = np.concatenate([each[j][0] for j in pick])
    right = np.cumsum(np.concatenate([each[j][1] for j in pick])[np.argsort(-scores, kind="mergesort")])
    precision = np.maximum.accumulate((right / np.arange(1, len(right) + 1))[::-1])[::-1]
    at = np.searchsorted(right / count, np.linspace(0, 1, 101), side="left")
    return 100 * float(np.where(at < len(precision), precision[np.minimum(at, len(precision) - 1)], 0).mean())


def main():
    trial, longer = map(Path, sys.argv[1:3])
    first = "version 2 of 24 December"
    folders = {first: trial / first, **{n: trial / n for n in ("old_43", "new_43", "new_44")}, **{n: longer / n for n in ("longer_old_43", "longer_new_43")}}
    pairs = {"new photos (2 runs against 2)": ((first, "old_43"), ("new_43", "new_44")), "longer pretraining": (("old_43",), ("longer_old_43",)),
             "both": (("old_43",), ("longer_new_43",)), "new photos after longer pretraining": (("longer_old_43",), ("longer_new_43",))}
    check, report = read("data_check/annotations.json"), {}
    sets = {"77 photos": (check, [i for i in check["images"] if not i["altered"]], "check_set.json", KINDS, lambda i: i["scene"])}
    plants, sh17 = read("data_tests/sfchd_unseen.json"), read("data_tests/sh17_val.json")
    sets["plant photos"] = (plants, plants["images"], "teacher_sfchd_unseen.json", (1,), lambda i: i["camera"])
    sets["SH17"] = (sh17, sh17["images"], "teacher_sh17_val.json", KINDS, lambda i: i.get("scene", i["file_name"]))
    for title, (coco, images, file, kinds, scene) in sets.items():
        runs = {n: matched(coco, images, read(f / file), kinds) for n, f in folders.items() if (f / file).exists()}
        groups = {}
        for j, i in enumerate(images):
            groups.setdefault(scene(i), []).append(j)
        groups, rng = list(groups.values()), np.random.default_rng(0)
        picks = [range(len(images))] + [[p for g in rng.integers(len(groups), size=len(groups)) for p in groups[g]] for _ in range(ROUNDS)]
        table = {n: np.array([[ap(each, p) for each in data] for p in picks]) for n, data in runs.items()}
        names = [KINDS[k] for k in kinds]
        out = report[title] = {"photos": len(images), "scenes": len(groups), "labelled": {n: sum(e[2] for e in next(iter(runs.values()))[k]) for k, n in enumerate(names)},
                               "scores": {n: {**dict(zip(names, t[0].round(1).tolist())), "mean": round(float(t[0].mean()), 2)} for n, t in table.items()}, "differences": {}}
        for name, (old, new) in pairs.items():
            old = [n for n in old if n in table]
            if not old:
                continue
            change = np.mean([table[n] for n in new], 0) - np.mean([table[n] for n in old], 0)
            change = np.column_stack([change, change.mean(1)])
            out["differences"][name] = {k: [round(float(v), 1) for v in (change[0, c], *np.nanpercentile(change[1:, c], (2.5, 97.5)))] for c, k in enumerate([*names, "mean"])}
    Path("outputs/pilot_compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for title, r in report.items():
        print(f"\n{title}: {r['photos']} photos, {r['scenes']} scenes, labelled {r['labelled']}")
        for n, s in r["scores"].items():
            print("  ", n.ljust(26), s)
        for n, d in r["differences"].items():
            print("   change,", n.ljust(38), d)


if __name__ == "__main__":
    main()
