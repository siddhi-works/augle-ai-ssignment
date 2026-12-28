"""People found by version 2 and by RT-DETR, by how much another person covers them (see covered_people.py). CPU, saved boxes.

    python analysis/covered_compare.py       writes outputs/covered_compare.json

Version 2 at its cut-off of 0.25; RT-DETR gets as many false person boxes per set as version 2 has.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.check_set import FACTS  # noqa: E402
from analysis.covered_people import GROUPS, cover  # noqa: E402
from analysis.scene_manifest import read  # noqa: E402
from paths import STORE  # noqa: E402
from photo_detector import iou  # noqa: E402

SETS = {"atharion_test": "data_ext/test.json", "sfchd_unseen": "data_tests/sfchd_unseen.json", "sh17_val": "data_tests/sh17_val.json"}
MODELS = {"version 2": f"{STORE}/PPE_v2_finetune/result/runs_v2/boxes", "RT-DETR": f"{STORE}/PPE_round3/halves_rtdetr/whole"}


def right_boxes(rows, truth, lowest, budget):
    """Per photo the people who were found, going down from the surest box to the cut-off or to the last allowed false box."""
    found, wrong = defaultdict(set), 0
    for r in sorted(rows, key=lambda r: -r["score"]):
        if r["score"] < lowest or wrong >= budget:
            break
        people = truth.get(r["image_id"], [])
        free = [(v, k) for k, v in enumerate(iou(r["bbox"], people) if people else []) if v >= 0.5 and k not in found[r["image_id"]]]
        if free:
            found[r["image_id"]].add(max(free)[1])
        else:
            wrong += 1
    return found, wrong


def main():
    facts, clean = read(FACTS), set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    clean -= set(facts["altered"]) | set(facts["copies"])
    count = {m: {g: [0, 0] for g in GROUPS} for m in MODELS}
    for name, path in SETS.items():
        coco, truth, budget = read(path), {}, float("inf")
        images = {i["id"] for i in coco["images"] if name != "atharion_test" or i["file_name"] in clean}
        for a in coco["annotations"]:
            if a["category_id"] == 1 and not a.get("ignore") and a["image_id"] in images:
                truth.setdefault(a["image_id"], []).append(a["bbox"])
        for model, folder in MODELS.items():
            rows = [r for r in read(f"{folder}/teacher_{name}.json") if r["category_id"] == 1 and r["image_id"] in images]
            found, wrong = right_boxes(rows, truth, 0.25 if model == "version 2" else 0, budget)
            budget = min(budget, wrong)
            for image, people in truth.items():
                for k, box in enumerate(people):
                    part = cover(box, people[:k] + people[k + 1:])
                    group = next(g for g, (low, high) in GROUPS.items() if low <= part < high)
                    count[model][group][0] += k in found[image]
                    count[model][group][1] += 1
    report = {m: {g: {"found": f, "people": n, "share": f"{100 * f / n:.0f}%"} for g, (f, n) in groups.items()} for m, groups in count.items()}
    Path("outputs/covered_compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
