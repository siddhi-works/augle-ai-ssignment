"""The 77 development photos per worker: what do six runs of version 2 and the photo pair say about each of the 251 people, and where do errors come from?

    python analysis/worker_scores.py <folder of the trial run> <folder of the pretraining run> <control_boxes.jsonl>

Truth: data/worker_answers.json. Saved boxes, the cut-offs and rules of the app. Exploratory: these photos were used for many choices.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pilot_compare import KINDS, ap, matched  # noqa: E402
from analysis.scene_manifest import photo, read  # noqa: E402
from demo import drop_duplicate_people, safety_check  # noqa: E402
from photo_detector import fuse, neon, without_jackets, without_worn_twice  # noqa: E402
from worker_eval import count, match, overlaps, rates  # noqa: E402

TRIAL, LONGER, CONTROL = map(Path, sys.argv[1:4])
OWN = {"person": 0.25, "hard hat": 0.35, "safety vest": 0.25}
CHECK, ANSWERS = read("data_check/annotations.json"), read("data/worker_answers.json")["people"]
IMAGES = {i["id"]: i for i in CHECK["images"] if not i["altered"]}
NAMES = {c["id"]: c["name"] for c in CHECK["categories"]}
corners = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]
PEOPLE = defaultdict(list)
for a in ANSWERS:
    PEOPLE[a["photo"]].append({"box": corners(a["box"]), "hat": a["hat"], "vest": "no" if a["vest"] == "jacket" else a["vest"]})


def own(rows):
    shown = [r for r in without_jackets(rows) if r["score"] >= OWN.get(r["label"], 9)]
    return without_worn_twice(shown)


def pair(rows, image, cutoffs):
    found = [r for r in rows if r["label"] != "hi-vis jacket" or neon(image, r["bbox"])]
    return without_worn_twice([r for r in without_jackets(found) if r["score"] >= cutoffs[r["label"]]])


def app(items):
    """The boxes of the app and its answer per person."""
    items = drop_duplicate_people(sorted(({"label": r["label"], "score": r["score"], "box": corners(r["bbox"])} for r in items), key=lambda r: -r["score"]))
    words = {"detected": "yes", "not detected": "no", "hi-vis jacket": "no", "too small to judge": None}
    people = [d for d in items if d["label"] == "person"]
    return items, [{"box": p["box"], "score": p["score"], "hat": words[e["hat"]], "vest": words[e["vest"]]} for p, e in zip(people, safety_check(items))]


def best_links(items, answers, people):
    """A bound, no real system: "yes" if the item is worn and any box fits, else "no". Nobody without the item is called safe."""
    pairs, out = match(people, answers), [dict(a) for a in answers]
    for j, k in pairs.items():
        x1, y1, x2, y2 = answers[k]["box"]
        for key, label, bottom in (("hat", "hard hat", y1 + 0.35 * (y2 - y1)), ("vest", "safety vest", y2)):
            if answers[k][key] is None or people[j][key] is None:
                continue
            fits = any(d["label"] == label and x1 <= (d["box"][0] + d["box"][2]) / 2 <= x2 and y1 - 0.05 * (y2 - y1) <= (d["box"][1] + d["box"][3]) / 2 <= bottom for d in items)
            out[k][key] = "yes" if fits and people[j][key] == "yes" else "no"
    return out


def main():
    runs = {"version 2 of 24 December": TRIAL, "old_43": TRIAL, "new_43": TRIAL, "new_44": TRIAL, "longer_old_43": LONGER, "longer_new_43": LONGER}
    boxes, shown = {}, {}
    for name, folder in runs.items():
        by = {i: [] for i in IMAGES}
        for r in read(folder / name / "check_set.json"):
            if r["image_id"] in by:
                by[r["image_id"]].append({**r, "label": NAMES[r["category_id"]]})
        boxes[name] = by
        shown[name] = {i: own(rows) for i, rows in by.items()}
    cutoffs = {"person": 0.45, "hard hat": 0.6, "safety vest": 0.65, "hi-vis jacket": 0.4}  # config/photo_cutoffs.json, the pair of the app
    ids = {i["file_name"]: k for k, i in IMAGES.items()}
    boxes["photo pair"], shown["photo pair"] = {i: [] for i in IMAGES}, {}
    for line in CONTROL.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry["file"] in ids:
            groups = defaultdict(list)
            for source, rows in enumerate(entry["found"]):
                for r in rows:
                    groups[r["category_id"]].append({**r, "source": source})
            counts = {c: 1 if c == 4 else 2 for c in groups}
            boxes["photo pair"][ids[entry["file"]]] = [{"image_id": ids[entry["file"]], "category_id": c, "label": NAMES[c], "bbox": b, "score": s} for c, rows in groups.items() for b, s in fuse(rows, counts[c])]
    for i, rows in boxes["photo pair"].items():
        shown["photo pair"][i] = pair(rows, photo(IMAGES[i]["file_name"])[..., ::-1].copy(), cutoffs)
    for title, (a, b) in {"new_43 + new_44": ("new_43", "new_44"), "all six own runs": (None, None)}.items():
        names = list(runs) if a is None else [a, b]
        boxes[title] = {i: [{"image_id": i, "category_id": c, "label": NAMES[c], "bbox": b, "score": s} for c in NAMES if (rows := [{**r, "source": k} for k, n in enumerate(names) for r in boxes[n][i] if r["category_id"] == c and r["score"] >= 0.03])
                            for b, s in fuse(rows, len(names))] for i in IMAGES}
        shown[title] = {i: own(rows) for i, rows in boxes[title].items()}
    truth = {i: [{"label": NAMES[a["category_id"]], "score": 1.0, "bbox": a["bbox"]} for a in CHECK["annotations"] if a["image_id"] == i and not a["ignore"]] for i in IMAGES}
    images, report, wrong = list(IMAGES.values()), {}, {}
    for name in boxes:
        data = matched(CHECK, images, [r for rows in boxes[name].values() for r in rows], KINDS)
        entry = {"mAP50": round(float(np.mean([ap(e, range(len(images))) for e in data])), 1)}
        photos = lambda change: [{"people": PEOPLE[IMAGES[i]["file_name"]], "found": app(change(i))[1]} for i in IMAGES]
        now = shown[name]
        swaps = {"now": photos(lambda i: now[i]),
                 "no linking or false-item mistake": [{"people": PEOPLE[IMAGES[i]["file_name"]], "found": best_links(*app(now[i]), PEOPLE[IMAGES[i]["file_name"]])} for i in IMAGES],
                 "perfect person boxes": photos(lambda i: [r for r in now[i] if r["label"] != "person"] + [r for r in truth[i] if r["label"] == "person"]),
                 "perfect hats": photos(lambda i: [r for r in now[i] if r["label"] != "hard hat"] + [r for r in truth[i] if r["label"] == "hard hat"]),
                 "perfect vests": photos(lambda i: [r for r in now[i] if r["label"] != "safety vest"] + [r for r in truth[i] if r["label"] == "safety vest"])}
        entry["swaps"] = {k: rates(count(v)) for k, v in swaps.items()}
        report[name] = entry
    report["labels through the app's rules"] = {"swaps": {"now": rates(count([{"people": PEOPLE[IMAGES[i]["file_name"]], "found": app(truth[i])[1]} for i in IMAGES]))}}
    never = {}
    for c, kind in KINDS.items():
        real = [a for a in CHECK["annotations"] if a["image_id"] in IMAGES and a["category_id"] == c and not a["ignore"]]
        seen = lambda a, names: any(overlaps(corners(a["bbox"]), [corners(r["bbox"]) for r in boxes[n][a["image_id"]] if r["category_id"] == c] or [[0, 0, 0, 0]]).max() >= 0.5 for n in names)
        lost = [a for a in real if not seen(a, [*runs, "photo pair"])]
        never[kind] = {"labelled": len(real), "in no run and not in the pair": len(lost), "not in the pair": sum(not seen(a, ["photo pair"]) for a in real), "not in new_43": sum(not seen(a, ["new_43"]) for a in real),
                       "ids": [a["id"] for a in lost]}
    report["never found, at any score"] = never
    Path("outputs/worker_scores.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, e in report.items():
        if "swaps" not in e:
            print(json.dumps(e))
            continue
        print(f"\n{name}  mAP50 {e.get('mAP50')}")
        for k, r in e["swaps"].items():
            print("  ", k.ljust(33), "found", r["people found"], "false", r["false people"], "all right", r["all answers right"], "| hat", *r["hat"].values(), "| vest", *r["vest"].values())


if __name__ == "__main__":
    main()
