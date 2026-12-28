"""How well do two teams of labellers agree on the same photo? Copies across sources carry two independent sets of boxes.

    python analysis/double_labels.py

The copies are those left out of training (data/scene_split_v2.json). Only copies that show the same picture in the same
position are used (grey thumbnails, not turned, not cropped). One team is scored against the other like a detector at one
cut-off: recall, precision and F1 at IoU 0.5, and how well the matched boxes agree. Writes outputs/double_labels.json.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.scene_manifest import photo, read  # noqa: E402
from paths import STORE  # noqa: E402

NAMES = {1: "person", 2: "hard hat", 3: "safety vest"}


def overlaps(a, b):
    """IoU of all box pairs, boxes as x1, y1, x2, y2."""
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (high - low).clip(0).prod(2)
    return inter / ((a[:, 2:] - a[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - inter)


def pairs_of(a, b, least):
    """One-to-one matches from the best overlap down: (index in a, index in b, IoU)."""
    if not len(a) or not len(b):
        return []
    grid, result = overlaps(a, b), []
    while grid.max() >= least:
        i, j = np.unravel_index(grid.argmax(), grid.shape)
        result.append((i, j, float(grid[i, j])))
        grid[i], grid[:, j] = -1, -1
    return result


def same_view(a, b):
    small = [cv2.resize(cv2.cvtColor(photo(n), cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA).astype(float).ravel() for n in (a, b)]
    return np.corrcoef(*small)[0, 1]


def main():
    coco = read("data_mix/annotations.json")
    info = {i["file_name"]: i for i in coco["images"]}
    boxes, doubtful = defaultdict(list), set()
    for a in coco["annotations"]:
        if a.get("ignore") or a["category_id"] <= 0:
            doubtful.add(a["image_id"])
        else:
            x, y, w, h = a["bbox"]
            boxes[a["image_id"], a["category_id"]].append([x, y, x + w, y + h])
    links = [(c, k) for c, k in read("data/scene_split_v2.json")["copies left out (copy: kept photo)"].items() if c in info and k in info]
    print("copies", len(links), Counter(tuple(sorted((info[a]["dataset"], info[b]["dataset"]))) for a, b in links))
    rows, used = [], Counter()
    for a, b in links:
        first, second = info[a], info[b]
        if first["dataset"] == second["dataset"] or first["id"] in doubtful or second["id"] in doubtful:
            continue
        if abs(first["width"] / first["height"] - second["width"] / second["height"]) > 0.03 or same_view(a, b) < 0.97:
            continue
        kind = tuple(sorted((first["dataset"], second["dataset"])))
        if first["dataset"] != kind[0]:
            first, second = second, first
        used[" + ".join(kind)] += 1
        for item, name in NAMES.items():
            if any(name not in i.get("labeled", NAMES.values()) for i in (first, second)):
                continue
            one, two = (np.array(boxes[i["id"], item], float).reshape(-1, 4) / [i["width"], i["height"], i["width"], i["height"]] for i in (first, second))
            rows.append({"kind": " + ".join(kind), "item": name, "photos": [first["file_name"], second["file_name"]], "first": one.tolist(), "second": two.tolist()})
    print("same view, two sources", used)
    report = {"photos": dict(used)}
    for kind in [*used, "all"]:
        for name in NAMES.values():
            mine = [r for r in rows if kind in (r["kind"], "all") and r["item"] == name]
            a, b = sum(len(r["first"]) for r in mine), sum(len(r["second"]) for r in mine)
            if not a or not b:
                continue
            ious = [m[2] for r in mine for m in pairs_of(np.array(r["first"]).reshape(-1, 4), np.array(r["second"]).reshape(-1, 4), 0.1)]
            identical = np.mean([i > 0.995 for i in ious])
            agree = {str(t): sum(i >= t for i in ious) for t in (0.3, 0.5, 0.75)}
            report.setdefault(kind, {})[name] = {
                "boxes": [a, b], "F1 at IoU 0.3 / 0.5 / 0.75": [round(2 * n / (a + b), 3) for n in agree.values()],
                "matched at 0.5: median IoU": round(float(np.median([i for i in ious if i >= 0.5])), 3), "identical boxes": round(float(identical), 3)}
            print(kind, name, report[kind][name], flush=True)
    Path("outputs/double_labels.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (STORE / "PPE_v2_diagnosis/double_labels_rows.json").write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
