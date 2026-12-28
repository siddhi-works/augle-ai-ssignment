"""Does a detector tell hi-vis jackets from uniforms and vests? (decisions.md, D103)

Usage: python analysis/clothes_test.py control=<folder> [name=<folder> ...]      the first one is the control
Clothes: data/test_clothes.json, judged by a person with the strict rule (neon cloth and reflective strips), and the vests of
outputs/held_hats_and_jackets.json. Plant photos: 300, workers in plain uniforms. No photo was used for training.
Photos are seen as the app sees them (whole and two enlarged halves). Each detector uses its lowest jacket cut-off with no more
false jackets than the control at 0.40. The boxes are kept in --cache.
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.look_alikes import FOLDERS, JACKET, VEST, find_like_the_app, photo_list, vest_score  # noqa: E402
from analysis.pass_marks import iou, read  # noqa: E402

NOT_HI_VIS = ("uniform", "normal")


def jacket_score(box, boxes, overlap=0.5):
    """The surest jacket box on this garment, unless a surer vest box is on the same place."""
    best = 0.0
    for j in (b for b in boxes if b["category_id"] == JACKET):
        surer = [v["bbox"] for v in boxes if v["category_id"] == VEST and v["score"] > j["score"]]
        if iou(box, [j["bbox"]])[0] >= overlap and not (surer and iou(j["bbox"], surer).max() >= 0.5):
            best = max(best, j["score"])
    return best


def cut_off(false_scores, allowed):
    """The lowest cut-off that at most `allowed` false scores reach."""
    rest = sorted((s for s in false_scores if s > 0), reverse=True)[allowed:]
    return float(np.nextafter(rest[0], 1)) if rest else 0.05


def compare(control, other):
    """Two lists of found / not found for the same garments: gained, lost, and the exact two-sided p value."""
    gained, lost = sum(o and not c for c, o in zip(control, other)), sum(c and not o for c, o in zip(control, other))
    n, k = gained + lost, max(gained, lost)
    return {"gained": gained, "lost": lost, "p": round(min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n), 3) if n else 1.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--cache", type=Path, default=Path("outputs/clothes_test_boxes"))
    parser.add_argument("--out", type=Path, default=Path("outputs/clothes_test.json"))
    args = parser.parse_args()
    torch.set_num_threads(5)
    clothes = read("data/test_clothes.json")
    vests = [r for r in read("outputs/held_hats_and_jackets.json")["garment rows"] if r["kind"] == "vest"]
    plants = [i["file_name"] for i in read("data_tests/sfchd_unseen.json")["images"]]
    photos = photo_list({r["photo"] for r in [*clothes, *vests]} | set(plants), FOLDERS)
    jackets, others = [r for r in clothes if r["kind"] == "hi-vis jacket"], [r for r in clothes if r["kind"] in NOT_HI_VIS]
    report, allowed, first = {}, None, None
    for name, folder in (m.split("=", 1) for m in args.models):
        found = find_like_the_app([folder], photos, args.cache)
        scores = {"jackets": [jacket_score(r["box"], found[r["photo"]]) for r in jackets],
                  "others": [jacket_score(r["box"], found[r["photo"]], 0.3) for r in others],
                  "plants": [b["score"] for p in plants for b in found[p] if b["category_id"] == JACKET]}
        false = scores["others"] + scores["plants"]
        allowed = sum(s >= 0.40 for s in false) if allowed is None else allowed
        cut = 0.40 if first is None else cut_off(false, allowed)
        named = [s >= cut for s in scores["jackets"]]
        first = first or named
        as_vest = {"vests": [vest_score(r["box"], found[r["photo"]]) for r in vests], "jackets": [vest_score(r["box"], found[r["photo"]]) for r in jackets],
                   "others": [vest_score(r["box"], found[r["photo"]]) for r in others]}
        vest_cut = float(np.sort(as_vest["vests"])[::-1][47])
        report[name] = {
            "jacket cut-off": round(cut, 3), "jackets named": f"{sum(named)} of {len(jackets)}", "against the control": compare(first, named),
            "uniforms and other clothes called jacket": f"{sum(s >= cut for s in scores['others'])} of {len(others)}",
            "jacket boxes on 300 plant photos": sum(s >= cut for s in scores["plants"]),
            "vest cut-off for 48 of 71": round(vest_cut, 3), "jackets called vest": sum(s >= vest_cut for s in as_vest["jackets"]),
            "other clothes called vest": sum(s >= vest_cut for s in as_vest["others"]),
            "vest boxes on 300 plant photos": sum(b["score"] >= vest_cut for p in plants for b in found[p] if b["category_id"] == VEST),
            "jacket scores": [round(float(s), 3) for s in scores["jackets"]], "vest scores of jackets": [round(float(s), 3) for s in as_vest["jackets"]]}
        print(name, json.dumps(report[name], indent=1), flush=True)
        args.out.write_text(json.dumps(report), encoding="utf-8")


if __name__ == "__main__":
    main()
