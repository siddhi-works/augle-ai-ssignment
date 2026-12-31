"""How many people of COCO val2017 are found, above all those who overlap others? The same rules for every arm and for the probe.

The photos are split once by their number: "fit" 30% (the probe learns here), "set" 20% (cut-offs are chosen here), "judge" 50% (only counted).
The cut-off of each arm is the one that gives FALSE false people per photo on "set". It is then used unchanged on "judge".
People under 24 px in the 384 px picture and groups are not counted, neither as missed nor as false.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SIZE, SMALL, OVERLAP, FALSE = 384, 24, 0.2, 0.75


def part(image_id):
    v = int(hashlib.sha256(f"split-1:{image_id}".encode()).hexdigest()[:8], 16) / 2 ** 32
    return "fit" if v < 0.3 else "set" if v < 0.5 else "judge"


def overlaps(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    inter = (np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).clip(0).prod(2)
    one, two = ((v[:, 2:] - v[:, :2]).clip(0).prod(1) for v in (a, b))
    return inter / np.maximum(one[:, None] + two[None] - inter, 1e-9), inter / np.maximum(one[:, None], 1e-9)


def truth(annotations, size=SIZE):
    """{photo: {"people": N x 4, "crowded": N bools, "ignore": M x 4}} in px of the small picture."""
    coco = json.loads(Path(annotations).read_text(encoding="utf-8"))
    scale = {i["id"]: size / max(i["width"], i["height"]) for i in coco["images"]}
    each = {i: {"all": [], "ignore": []} for i in scale}
    for a in coco["annotations"]:
        if a["category_id"] == 1:
            x, y, w, h = (v * scale[a["image_id"]] for v in a["bbox"])
            each[a["image_id"]]["ignore" if a.get("iscrowd") else "all"].append([x, y, x + w, y + h])
    result = {}
    for i, e in each.items():
        people = np.array(e["all"], float).reshape(-1, 4)
        both = overlaps(people, people)[0]
        np.fill_diagonal(both, 0)
        large = people[:, 3] - people[:, 1] >= SMALL
        result[i] = {"people": people[large], "crowded": both.max(1)[large] >= OVERLAP if len(people) else np.zeros(0, bool),
                     "ignore": np.concatenate([people[~large], np.array(e["ignore"], float).reshape(-1, 4)])}
    return result


def matched(real, boxes, scores):
    """Scores of the found people (nan: never found) and of the false boxes in one photo."""
    boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    hit, false = np.full(len(real["people"]), np.nan), []
    grid = overlaps(boxes, real["people"])[0]
    hidden = overlaps(boxes, real["ignore"])
    skip = np.maximum(hidden[0], hidden[1]).max(1) >= 0.5 if len(real["ignore"]) else np.zeros(len(boxes), bool)
    for k in range(len(boxes)):
        free = np.where(np.isnan(hit), grid[k], 0) if len(hit) else np.zeros(0)
        if len(free) and free.max() >= 0.5:
            hit[free.argmax()] = scores[k]
        elif not skip[k]:
            false.append(scores[k])
    return hit, np.array(false)


def table(real, found):
    """found: {photo: (boxes, scores)} of people. Returns one row per photo, for all photos of `real`."""
    return {i: matched(r, *found.get(i, ([], []))) for i, r in real.items()}


def cutoff(rows):
    """The lowest score that gives at most FALSE false people per photo on the "set" photos."""
    ids = [i for i in rows if part(i) == "set"]
    false = np.sort(np.concatenate([rows[i][1] for i in ids]))[::-1]
    allowed = int(FALSE * len(ids))
    return float(false[allowed]) if len(false) > allowed else 0.0


def counts(real, rows, cut, where="judge"):
    """Per photo: people, found, crowded people, crowded found, false."""
    result = {}
    for i, (hit, false) in rows.items():
        if part(i) == where:
            ok = np.nan_to_num(hit, nan=-1) > cut
            c = real[i]["crowded"]
            result[i] = [len(hit), ok.sum(), c.sum(), (ok & c).sum(), (false > cut).sum()]
    return result


def compare(real, base, other, draws=2000):
    """Difference in the share found (all, crowded) and in false people per photo, with 95% intervals over whole photos."""
    a, b = (np.array([c[i] for i in sorted(c)], float) for c in (counts(real, rows, cutoff(rows)) for rows in (base, other)))
    r = np.random.default_rng(0)

    def gain(rows):
        x, y = a[rows].sum(0), b[rows].sum(0)
        return 100 * (y[1] / x[0] - x[1] / x[0]), 100 * (y[3] / x[2] - x[3] / x[2]), (y[4] - x[4]) / len(rows)
    every = np.arange(len(a))
    luck = np.array([gain(r.choice(every, len(every))) for _ in range(draws)])
    names = ("found, points", "crowded found, points", "false people per photo")
    return {n: {"change": round(float(v), 2), "95%": [round(float(q), 2) for q in np.percentile(luck[:, k], (2.5, 97.5))]} for k, (n, v) in enumerate(zip(names, gain(every)))}


def summary(real, rows):
    n, f, c, cf, false = np.array(list(counts(real, rows, cutoff(rows)).values()), float).sum(0)
    return {"cut-off": round(cutoff(rows), 4), "people": int(n), "found %": round(100 * f / n, 2), "crowded": int(c), "crowded found %": round(100 * cf / max(c, 1), 2), "false per photo": round(false / len(counts(real, rows, 0)), 3)}
