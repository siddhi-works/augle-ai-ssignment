"""Uploaded photos at 384 or 512 px: which gives better answers per worker?

    python analysis/worker_check.py [--cache FOLDER] [--corrected]

Runs what the app does for a photo (single pass, the active cut-offs,
drop_duplicate_people, safety_check) at both sizes on the 31 hand-checked photos
and the 170 Atharion validation photos, and compares the answer for every
labelled worker with the labels.

The labels hold boxes only, not who wears what. An item belongs to a worker when
its centre lies in that worker's box (hats: in the upper half) and in no other
worker's. When it fits several workers, all of them are "unclear" for that item
and are left out of the right/wrong counts; they are listed for a yes/no look.
"No hat" means no hat is labelled there, which can also be a missing label.
--corrected uses the labels of data/eval_corrections_v1.json. Writes
outputs/worker_check_<hash>[_v1].json and, on the original labels, the list
outputs/worker_check_to_review.csv.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import corrected_eval  # noqa: E402
import demo  # noqa: E402
from app_cutoffs import iou, labels_of  # noqa: E402
from train import CenterDetector  # noqa: E402

SETS = {"own31_hand": "data_ext/val_gold.json", "atharion_valid": "data_ext/atharion_valid.json"}
ITEMS = {"hat": "hard hat", "vest": "safety vest"}
MIN_HEIGHT = 80  # demo.safety_check gives no answer for smaller people
DRAWS = 2000


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def covered(inner, outer):
    """Share of `inner` that lies inside `outer`."""
    w = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    h = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    return w * h / max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)


def owners(items, people, key):
    """Per item, the workers it could belong to by position alone."""
    result = []
    for item in items:
        cx, cy = centre(item)
        result.append([k for k, (x1, y1, x2, y2) in enumerate(people) if x1 <= cx <= x2
                       and y1 - 0.05 * (y2 - y1) <= cy <= (y1 + 0.5 * (y2 - y1) if key == "hat" else y2)])
    return result


def worn(fits, count):
    """Per worker: "yes", "no" (nothing labelled) or "unclear" (the item fits several workers)."""
    state = ["no"] * count
    for who in fits:
        if len(who) > 1:
            state = ["unclear" if k in who and s == "no" else s for k, s in enumerate(state)]
    for who in fits:
        if len(who) == 1:
            state[who[0]] = "yes"
    return state


def used_items(detections):
    """demo.safety_check's answers together with the box each "detected" came from."""
    people, used, rows = [d for d in detections if d["label"] == "person"], set(), []
    for person in people:
        x1, y1, x2, y2 = person["box"]
        row = {"box": person["box"]}
        for key, bottom in (("hat", y1 + 0.35 * (y2 - y1)), ("vest", y2)):
            row[key] = None
            if y2 - y1 < MIN_HEIGHT:
                row[key] = "too small"
                continue
            for index, item in enumerate(detections):
                cx, cy = centre(item["box"])
                if (item["label"] == ITEMS[key] and index not in used and x1 <= cx <= x2
                        and y1 - 0.05 * (y2 - y1) <= cy <= bottom):
                    row[key] = item["box"]
                    used.add(index)
                    break
        rows.append(row)
    said = [tuple("too small to judge" if r[k] == "too small" else "detected" if r[k] else "not detected" for k in ITEMS) for r in rows]
    assert said == [(e["hat"], e["vest"]) for e in demo.safety_check(detections)], "safety_check changed: update this copy"
    return rows


def photo_result(detections, truth):
    """Counts for one photo at one size, and the answer for each labelled worker."""
    people, rows = truth["person"], used_items(detections)
    scores = [d["score"] for d in detections if d["label"] == "person"]
    match, taken = {}, {}
    for r in sorted(range(len(rows)), key=lambda r: -scores[r]):
        best = max(((iou(rows[r]["box"], p), k) for k, p in enumerate(people) if k not in taken), default=(0, None))
        if best[0] >= 0.5:
            match[best[1]], taken[best[1]] = r, True
    n = {"photos": 1, "workers": len(people), "found": len(match), "extra_box": 0, "partial_only": 0, "elsewhere": 0,
         "right_count": int(len(rows) == len(people)), "wrong_owner": 0, "credited": 0}
    for r in set(range(len(rows))) - set(match.values()):
        best = max(((max(iou(rows[r]["box"], p), covered(rows[r]["box"], p)), k) for k, p in enumerate(people)), default=(0, None))
        n["elsewhere" if best[0] < 0.5 else "extra_box" if best[1] in match else "partial_only"] += 1
    answers = []
    for key, label in ITEMS.items():
        fits = owners(truth[label], people, key)
        state = worn(fits, len(people))
        for k, box in enumerate(people):
            large = box[3] - box[1] >= MIN_HEIGHT
            row = rows[match[k]][key] if k in match else None
            said = "missed" if k not in match else "too small" if row == "too small" else "yes" if row else "no"
            answers.append({"item": key, "worker": k, "box": box, "large": large, "state": state[k], "said": said})
            if said == "yes":
                n["credited"] += 1
                best = max(((iou(row, item), j) for j, item in enumerate(truth[label])), default=(0, None))
                n["wrong_owner"] += best[0] >= 0.5 and len(fits[best[1]]) == 1 and fits[best[1]][0] != k
            if not large or state[k] == "unclear":
                name = "small" if not large else "unclear"
            elif said in ("missed", "too small"):
                name = "no_answer"
            else:
                name = "right" if said == state[k] else "wrongly_not_seen" if state[k] == "yes" else "wrongly_seen"
            for total in ("small", "unclear", "no_answer", "right", "wrongly_not_seen", "wrongly_seen"):
                n[f"{key}_{total}"] = n.get(f"{key}_{total}", 0) + (total == name)
    n["large_workers"] = sum(p[3] - p[1] >= MIN_HEIGHT for p in people)
    n["large_found"] = sum(people[k][3] - people[k][1] >= MIN_HEIGHT for k in match)
    return n, answers


def add(counts):
    return {k: sum(c[k] for c in counts) for k in counts[0]}


def rates(n):
    out = {"workers found": n["found"] / max(n["workers"], 1), "large workers found": n["large_found"] / max(n["large_workers"], 1),
           "extra boxes per photo": n["extra_box"] / n["photos"], "photos with the right worker count": n["right_count"] / n["photos"]}
    for key in ITEMS:
        known = sum(n[f"{key}_{t}"] for t in ("no_answer", "right", "wrongly_not_seen", "wrongly_seen"))
        out[f"{key} answer right"] = n[f"{key}_right"] / max(known, 1)
    return out


def detections(engine, title, path, size, shift, cache):
    file = Path(cache) / f"worker_{title}_{size}.json" if cache else None
    if file and file.exists():
        return json.loads(file.read_text())
    found = {}
    for info in json.loads(Path(path).read_text(encoding="utf-8"))["images"]:
        image = cv2.cvtColor(cv2.imread(str(Path("data/images") / info["file_name"])), cv2.COLOR_BGR2RGB)
        found[info["file_name"]] = demo.drop_duplicate_people(
            demo.detect(engine, image, demo.SLIDER_DEFAULT, tta=False, size=size, shift=shift))
    if file:
        file.write_text(json.dumps(found))
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", help="folder that keeps the detections, to repeat the counting without the model")
    parser.add_argument("--corrected", action="store_true", help="use the corrected labels, version 1")
    args = parser.parse_args(argv)
    sets = {k: v[1] for k, v in corrected_eval.build(only=SETS).items()} if args.corrected else SETS
    digest = demo.check_weights(demo.DEFAULT_WEIGHTS, demo.DEFAULT_SHA256)
    state = torch.load(demo.DEFAULT_WEIGHTS, map_location="cpu")
    model = CenterDetector(len(demo.NAMES))
    model.load_state_dict(state["model"])
    model.eval()
    engine = demo.load_onnx(demo.DEFAULT_WEIGHTS, demo.model_version(demo.DEFAULT_WEIGHTS, state), model) or model
    shift = demo.class_shifts(digest)[0][512]  # uploaded photos: the photo cut-offs at both sizes, so only the size differs
    result, review = {"sha256": digest, "cut_offs": {k: round(demo.SLIDER_DEFAULT + v, 2) for k, v in shift.items()}, "sets": {}}, []
    for title, path in sets.items():
        photos = labels_of(json.loads(Path(path).read_text(encoding="utf-8")))
        counts, answers = {}, {}
        for size in demo.SINGLE_SIZES:
            found = detections(engine, title, path, size, shift, args.cache)
            pairs = [photo_result(found[name], truth) for name, truth, _ in photos]
            counts[size], answers[size] = [p[0] for p in pairs], [p[1] for p in pairs]
        total = {size: add(c) for size, c in counts.items()}
        rng, n = random.Random(42), len(photos)
        diffs = []
        for _ in range(DRAWS):
            pick = [rng.randrange(n) for _ in range(n)]
            a, b = (rates(add([counts[s][i] for i in pick])) for s in (384, 512))
            diffs.append({k: a[k] - b[k] for k in a})
        a, b = rates(total[384]), rates(total[512])
        table = {}
        for k in a:
            d = sorted(x[k] for x in diffs)
            table[k] = {"384": round(a[k], 3), "512": round(b[k], 3), "difference": round(a[k] - b[k], 3),
                        "95%": [round(d[int(0.025 * DRAWS)], 3), round(d[int(0.975 * DRAWS)], 3)]}
        result["sets"][title] = {"counts": {str(s): t for s, t in total.items()}, "rates": table}
        for (name, _, _), rows384, rows512 in zip(photos, answers[384], answers[512]):
            for p, q in zip(rows384, rows512):
                if not p["large"]:
                    continue
                why = ("item fits several workers" if p["state"] == "unclear" else
                       "a size saw an item that is not labelled" if p["state"] == "no" and "yes" in (p["said"], q["said"]) else None)
                if why:
                    review.append([title, name, p["worker"], p["item"], [round(v) for v in p["box"]], why, p["said"], q["said"]])
        print(title, json.dumps(table, indent=1), json.dumps(total), flush=True)
    result["to_review"] = len(review)
    Path(f"outputs/worker_check_{digest[:12]}{'_v1' if args.corrected else ''}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    if args.corrected:
        return
    with open("outputs/worker_check_to_review.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["set", "photo", "worker", "item", "worker box x1 y1 x2 y2", "why", "answer at 384", "answer at 512", "worn? (yes / no / cannot tell)"])
        writer.writerows([*row, ""] for row in review)


if __name__ == "__main__":
    main()
