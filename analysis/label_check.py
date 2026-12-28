"""How many training labels are wrong? A random sample to judge by eye, and checks that need no eye.

    python analysis/label_check.py auto      list suspicious labels (duplicates, hats on nobody ...)
    python analysis/label_check.py sample    draw the questions, copy their photos, draw the rule examples
    python review_tool.py --training         answer them, then
    python analysis/label_check.py report    error rates with their uncertainty, read after round 4 and round 10

The labels are those model D learned people, hats and vests from: Atharion, CHV
and SH17, without the validation photos. The questions come in rounds. Every
round holds the same number per dataset and class, drawn at random, so the
answers are a fair sample wherever you stop. Photos are read from the Kaggle
package (--package) and copied to data_label_check/, which stays on this computer.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from app_cutoffs import iou  # noqa: E402
from paths import STORE  # noqa: E402
from worker_check import centre, covered  # noqa: E402

LABELS, VALID = Path("data_mix/annotations.json"), Path("data_mix/val_files.json")
PACKAGE = STORE / "kaggle_round2.zip"
FOLDER = Path("data_label_check")
SAMPLE, ANSWERS = Path("data/training_label_sample.json"), Path("data/training_label_answers.json")
SOURCES, NAMES = ("atharion", "chv", "sh17"), {1: "person", 2: "hard hat", 3: "safety vest"}
ROUNDS, PER_ROUND, PHOTOS_PER_ROUND, SEED = 10, 5, 4, 42  # a round: 5 boxes per dataset and class, 4 photos per dataset
# (photo, label id or box, caption) from the 31 hand-checked photos
EXAMPLES = (("0016.jpg", 140, "hard hat: yes"), ("0102.jpg", 1043, "work helmet with strap: yes"), ("0125.jpg", 1540, "hard hat, held: yes"),
            ("0102.jpg", 1473, "army helmet: no"), ("0130.jpg", 1276, "cap: no"), ("0149.jpg", 1421, "scarf: no"),
            ("0121.jpg", 1189, "vest: yes"), ("0077.jpg", 800, "hi-vis jacket: not a vest"), ("0102.jpg", [510, 380, 645, 510], "sash only: not a vest"),
            ("0141.jpg", 1357, "vest: yes"), ("0014.jpg", 120, "person: fits"), ("0102.jpg", 1489, "person: does not fit"))


def training_labels():
    """[(photo record, [labels])] of the datasets under test; each label has a box as [x1, y1, x2, y2]."""
    coco, valid = json.loads(LABELS.read_text(encoding="utf-8")), set(json.loads(VALID.read_text(encoding="utf-8")))
    photos = {i["id"]: (i, []) for i in coco["images"] if i["dataset"] in SOURCES and i["file_name"] not in valid}
    for a in coco["annotations"]:
        if a["image_id"] in photos and a["category_id"] in NAMES:
            x, y, w, h = a["bbox"]
            photos[a["image_id"]][1].append({"id": a["id"], "name": NAMES[a["category_id"]], "box": [x, y, x + w, y + h], "ignore": bool(a.get("ignore"))})
    return list(photos.values())


def suspicious(photo, labels):
    """(reason, label) pairs that code can see. Each is a hint to look, not a proven mistake."""
    out, scale = [], 512 / max(photo["width"], photo["height"])
    sure = [a for a in labels if not a["ignore"]]
    people = [a["box"] for a in sure if a["name"] == "person"]
    for k, a in enumerate(sure):
        x1, y1, x2, y2 = a["box"]
        for b in sure[:k]:
            if a["name"] == b["name"] and (iou(a["box"], b["box"]) >= 0.7 or (iou(a["box"], b["box"]) >= 0.5 and max(covered(a["box"], b["box"]), covered(b["box"], a["box"])) >= 0.95)):
                out.append(("two boxes, nearly the same place", a))
                break
        if min(x2 - x1, y2 - y1) * scale < 3:
            out.append(("under 3 px at the model's size", a))
        if a["name"] != "person":
            cx, cy = centre(a["box"])
            on = [p for p in people if p[0] <= cx <= p[2] and p[1] - 0.1 * (p[3] - p[1]) <= cy <= p[3]]
            if not on:
                out.append((f"{a['name']} on no labelled person", a))
            elif a["name"] == "hard hat" and all(y2 - y1 > 0.5 * (p[3] - p[1]) and p[3] - p[1] > 1.5 * (p[2] - p[0]) for p in on):
                out.append(("hard hat over half the person's height", a))
    if photo["dataset"] == "atharion" and photo["width"] != photo["height"]:
        out += [("photo not square: boxes may be shifted", a) for a in sure]
    return out


def auto():
    photos, rows, count, hit = training_labels(), [], Counter(), defaultdict(set)
    totals = Counter((p["dataset"], a["name"]) for p, labels in photos for a in labels if not a["ignore"])
    for photo, labels in photos:
        for why, a in suspicious(photo, labels):
            rows.append([photo["dataset"], photo["file_name"], a["id"], a["name"], [round(v, 1) for v in a["box"]], why])
            count[photo["dataset"], why] += 1
            hit[photo["dataset"]].add(a["id"])
    result = {"labels": {s: {n: totals[s, n] for n in NAMES.values()} for s in SOURCES},
              "suspicious": {s: {w: c for (d, w), c in sorted(count.items()) if d == s} for s in SOURCES},
              "labels_with_any_hint": {s: len(hit[s]) for s in SOURCES}}
    Path("outputs/training_label_hints.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    with open("outputs/training_label_hints.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "photo", "label id", "class", "box x1 y1 x2 y2", "why"])
        writer.writerows(rows)
    print(json.dumps(result, indent=1))


def draw_sample(photos, rng):
    """Rounds of questions; inside a round the order is shuffled, so no dataset or class comes in a block."""
    cells, by_source = defaultdict(list), defaultdict(list)
    for photo, labels in photos:
        by_source[photo["dataset"]].append(photo["file_name"])
        for a in labels:
            if not a["ignore"]:
                cells[photo["dataset"], a["name"]].append((photo["file_name"], a))
    boxes = {cell: rng.sample(members, min(len(members), ROUNDS * PER_ROUND)) for cell, members in sorted(cells.items())}
    whole = {s: rng.sample(names, min(len(names), ROUNDS * PHOTOS_PER_ROUND)) for s, names in sorted(by_source.items())}
    questions = []
    for r in range(ROUNDS):
        part = [{"id": f"label {a['id']}", "round": r + 1, "kind": "box", "dataset": s, "class": n, "photo": f, "label": a["id"], "box": a["box"]}
                for (s, n), members in boxes.items() for f, a in members[r * PER_ROUND:(r + 1) * PER_ROUND]]
        part += [{"id": f"photo {f}", "round": r + 1, "kind": "missing", "dataset": s, "photo": f}
                 for s, names in whole.items() for f in names[r * PHOTOS_PER_ROUND:(r + 1) * PHOTOS_PER_ROUND]]
        rng.shuffle(part)
        questions += part
    return questions, {f"{s}/{n}": len(m) for (s, n), m in cells.items()}


def draw_examples(out):
    coco = json.loads(Path("data/val_gold.json").read_text(encoding="utf-8"))
    boxes = {a["id"]: a["bbox"] for a in coco["annotations"]}
    tiles = []
    for name, which, caption in EXAMPLES:
        image = cv2.imread(str(Path("data/images") / name))
        height, width = image.shape[:2]
        x1, y1, x2, y2 = which if isinstance(which, list) else [boxes[which][0], boxes[which][1], boxes[which][0] + boxes[which][2], boxes[which][1] + boxes[which][3]]
        m = 0.4 * max(x2 - x1, y2 - y1)
        X, Y = int(max(0, x1 - m)), int(max(0, y1 - m))
        crop = image[Y:int(min(height, y2 + m)), X:int(min(width, x2 + m))]
        k = 250 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        cv2.rectangle(crop, (int((x1 - X) * k), int((y1 - Y) * k)), (int((x2 - X) * k), int((y2 - Y) * k)), (0, 212, 255), 2)
        tile = np.full((286, 262, 3), 255, np.uint8)
        tile[30:30 + crop.shape[0], 6:6 + crop.shape[1]] = crop
        cv2.putText(tile, caption, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[r:r + 6]) for r in range(0, len(tiles), 6)]))


def sample(package):
    if SAMPLE.exists():
        drawn = json.loads(SAMPLE.read_text(encoding="utf-8"))
        print(f"{SAMPLE} exists and is kept, so earlier answers stay valid")
    else:
        questions, sizes = draw_sample(training_labels(), random.Random(SEED))
        drawn = {"labels": LABELS.as_posix(), "labels_sha256": hashlib.sha256(LABELS.read_bytes()).hexdigest(), "seed": SEED,
                 "rounds": ROUNDS, "population": sizes, "questions": questions}
        SAMPLE.write_text(json.dumps(drawn), encoding="utf-8")
    if hashlib.sha256(LABELS.read_bytes()).hexdigest() != drawn["labels_sha256"]:
        raise SystemExit(f"{LABELS} changed after the sample was drawn")
    (FOLDER / "images").mkdir(parents=True, exist_ok=True)
    names = {q["photo"] for q in drawn["questions"]}
    with zipfile.ZipFile(package) as z:
        for name in names:
            target = FOLDER / "images" / name
            if not target.exists():
                target.write_bytes(z.read(f"project/data/images/{name}"))
    draw_examples(FOLDER / "examples.jpg")
    per_round = len(drawn["questions"]) // drawn["rounds"]
    print(f"{len(drawn['questions'])} questions in {drawn['rounds']} rounds of {per_round}, {len(names)} photos in {FOLDER}")


def wilson(wrong, n):
    """95% interval of a share; stays sensible for few answers and for 0 mistakes."""
    if not n:
        return 0.0, 1.0
    z, p = 1.96, wrong / n
    middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (middle - half) / (1 + z * z / n)), min(1.0, (middle + half) / (1 + z * z / n))


def summary(drawn, answers):
    """Per dataset and class: answers and share of wrong labels, then a screen per dataset.

    Rules settled before any answer was read (labelling_rules.md): a hi-vis jacket
    labelled as a vest is wrong; "cannot tell" counts neither way and is reported.
    The screen says what to look at first. It does not certify a dataset.
    """
    out = {"answered": len([q for q in drawn["questions"] if q["id"] in answers]), "questions": len(drawn["questions"]),
           "full_rounds": sum(all(q["id"] in answers for q in drawn["questions"] if q.get("round") == r) for r in {q.get("round") for q in drawn["questions"]}),
           "boxes": {}, "missing": {}, "screen": {}}
    kinds = defaultdict(Counter)
    for q in drawn["questions"]:
        if q["id"] in answers:
            kinds[("missing", q["dataset"]) if q["kind"] == "missing" else (q["dataset"], q["class"])][answers[q["id"]]] += 1
    for (a, b), c in sorted(kinds.items()):
        wrong = sum(c[k] for k in (("person", "hard hat", "vest", "several") if a == "missing" else ("wrong", "bad fit", "duplicate", "jacket")))
        n = wrong + (c["complete"] if a == "missing" else c["right"])
        low, high = wilson(wrong, n)
        row = {"answers": dict(c), "judged": n, "wrong": wrong, "share": round(wrong / n, 3) if n else None, "95%": [round(low, 3), round(high, 3)]}
        if a == "missing":
            out["missing"][b] = row
        else:
            out["boxes"][f"{a}/{b}"] = {**row, "labels_in_training": drawn["population"][f"{a}/{b}"]}
    for s in sorted({k.split("/")[0] for k in out["boxes"]}):
        rows = [r for k, r in out["boxes"].items() if k.startswith(s + "/")]
        out["screen"][s] = screen(sum(r["wrong"] for r in rows), sum(r["judged"] for r in rows), sum(r["answers"].get("cannot tell", 0) for r in rows))
    return out


def screen(wrong, judged, unsure):
    """Lower end of the range at 5% or more: look into it. Upper end at 10% or less: lower priority."""
    def verdict(w, n):
        low, high = wilson(w, n)
        return "investigate" if low >= 0.05 else "lower priority" if high <= 0.10 else "unresolved"
    now = verdict(wrong, judged)
    return {"wrong": wrong, "judged": judged, "cannot tell": unsure, "verdict": now,
            "could change with the unsure ones": len({now, verdict(wrong, judged + unsure), verdict(wrong + unsure, judged + unsure)}) > 1}


def report():
    drawn = json.loads(SAMPLE.read_text(encoding="utf-8"))
    if not ANSWERS.exists():
        raise SystemExit(f"no answers yet: {ANSWERS} does not exist")
    result = summary(drawn, json.loads(ANSWERS.read_text(encoding="utf-8")))
    if result["full_rounds"] not in (4, 10):
        raise SystemExit(f"{result['full_rounds']} full rounds answered; results are read after round 4 and round 10 only")
    snapshot = ANSWERS.with_name(f"{ANSWERS.stem}_round{result['full_rounds']}.json")
    if not snapshot.exists():  # what this look was based on, whatever is answered or changed later
        snapshot.write_bytes(ANSWERS.read_bytes())
    Path("outputs/training_label_check.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{result['answered']} of {result['questions']} answered; screen: {json.dumps(result['screen'])}")
    for title in ("boxes", "missing"):
        for name, r in result[title].items():
            print(f"{title:8} {name:24} wrong {r['wrong']:3} of {r['judged']:3}  95% range {r['95%'][0]:.0%} to {r['95%'][1]:.0%}  {r['answers']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("auto", "sample", "report"))
    parser.add_argument("--package", type=Path, default=PACKAGE)
    args = parser.parse_args()
    {"auto": auto, "sample": lambda: sample(args.package), "report": report}[args.step]()


if __name__ == "__main__":
    main()
