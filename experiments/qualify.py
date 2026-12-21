"""Which of the teacher's labels may be used for training? Decided before step D2 of round 2.

Round 2's first teacher had collapsed, and its almost empty labels went into
training unnoticed. This writes down what the teacher and the new labels are
like and decides per class; a class is judged alone.

A class is used only if (otherwise its boxes on my own photos stay "don't know", as in model D):
  - at least 100 boxes on my training photos were confirmed. Fewer add under about 5%
    to the hats or vests the CNN sees in an epoch, too little to train for
  - on the 31 hand-checked photos at least 10 confirmed boxes can be judged; hats and vests
    contain at most half of DINO's share of mistakes, and are better than as many DINO boxes
    picked at random (chance 5% or less); people are at least 90% right (DINO is at 98%)
  - every confirmed box has an area
Boxes only the teacher found are used unless the 31 photos show them to be less
precise than DINO's own (people: than 90%): right on Atharion does not mean right on my photos.
D2 starts only if hard hats or vests are used.

Warnings do not decide. The teacher's own precision is one of them: a box needs DINO too,
so a teacher that is often wrong alone can still confirm the right boxes.
These numbers were fixed before the corrected teacher was trained.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relabel import CONFIRM, NAMES, judged  # noqa: E402

MIN_LABELS, MIN_GOLD, MAX_CHANCE, MIN_PERSON = 100, 10, 0.05, 0.90
# below these a class only gets a warning
FEW_BOXES, LOW_PRECISION, LOW_KEPT = 30, 0.5, 0.20


def sha(path):
    """The file's fingerprint: any change to the file changes it."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def teacher_quality(truth, detections):
    """Per class on photos labelled by people: precision and recall at three scores, and the spread of the scores."""
    result = {}
    for class_id, name in NAMES.items():
        hits = judged(truth, detections, class_id)
        labelled = sum(a["category_id"] == class_id and not a.get("ignore") for a in truth["annotations"])
        scores = np.array([s for s, _ in hits]) if hits else np.zeros(1)
        row = {"labelled boxes": labelled, "confirming score": CONFIRM[class_id],
               "scores": {k: round(float(np.quantile(scores, q)), 4) for k, q in
                          (("median", 0.5), ("90%", 0.9), ("99%", 0.99), ("highest", 1.0))}}
        for level in (0.2, 0.3, 0.5):
            right = [r for s, r in hits if s >= level]
            row[f"score >= {level}"] = {"boxes": len(right), "right": int(sum(right)),
                                        "precision": round(sum(right) / len(right), 3) if right else None,
                                        "recall": round(sum(right) / labelled, 3) if labelled else None}
        result[name] = row
    return result


def label_counts(labels):
    """Per class: which boxes became training labels and which became "don't know" areas."""
    result = {}
    for class_id, name in NAMES.items():
        rows = [a for a in labels["annotations"] if a["category_id"] == class_id]
        accepted = [a for a in rows if not a.get("ignore")]
        count = lambda source, ignore: sum(a["source"] == source and bool(a.get("ignore")) == ignore for a in rows)
        result[name] = {"confirmed": count("both", False), "teacher added": count("teacher", False),
                        "ignored (DINO only)": count("dino", True), "ignored (teacher unsure)": count("teacher", True),
                        "accepted": len(accepted), "accepted without an area": sum(a["area"] <= 0 for a in accepted),
                        "photos with an accepted box": len({a["image_id"] for a in accepted})}
    return result


def chance(total, total_right, picked, picked_right):
    """How likely at least `picked_right` right boxes are among `picked` random ones of `total`."""
    wrong = total - total_right
    ways = sum(comb(total_right, k) * comb(wrong, picked - k) for k in range(picked_right, min(picked, total_right) + 1))
    return ways / comb(total, picked)


def decide(quality, counts, dino, confirmed, added):
    """Per class: use it or not, use the teacher-only boxes or not, and why.
    The last three are relabel.agreement() results on the 31 hand-checked photos."""
    result = {}
    for class_id, name in NAMES.items():
        blockers, warnings, row = [], [], counts[name]
        new, old, extra = confirmed[name], dino[name], added[name]
        # 1. blockers: about the labels that would be trained on
        if row["confirmed"] < MIN_LABELS:
            blockers.append(f"{row['confirmed']} confirmed training labels, {MIN_LABELS} needed")
        if row["accepted without an area"]:
            blockers.append(f"{row['accepted without an area']} accepted boxes have no area")
        if new["labels"] < MIN_GOLD:
            blockers.append(f"{new['labels']} confirmed boxes on the 31 checked photos, {MIN_GOLD} needed to judge")
        else:
            precision = new["right"] / new["labels"]
            floor = MIN_PERSON if name == "person" else 1 - (1 - old["right"] / old["labels"]) / 2
            if precision < floor:
                blockers.append(f"confirmed boxes are {precision:.1%} right on the 31 checked photos, {floor:.1%} needed")
            luck = chance(old["labels"], old["right"], new["labels"], new["right"])
            if name != "person" and luck > MAX_CHANCE:
                blockers.append(f"confirmed boxes are not clearly better than random DINO boxes (chance {luck:.0%})")
        # 2. boxes only the teacher found
        bar = min(old["right"] / old["labels"], MIN_PERSON)  # relabel.py aims at 90% for these boxes
        use_added = not extra["labels"] or extra["right"] / extra["labels"] >= bar
        if not use_added:
            warnings.append(f"teacher-only boxes left out: {extra['right']} of {extra['labels']} right on the 31 checked photos")
        elif row["teacher added"] and extra["labels"] < MIN_GOLD:
            warnings.append(f"teacher-only boxes rest on Atharion alone: {extra['labels']} on the 31 checked photos")
        # 3. warnings: worth reading, no reason to stop
        level = CONFIRM[class_id]
        at_level = quality[name][f"score >= {level}"]
        if at_level["boxes"] < FEW_BOXES:
            warnings.append(f"only {at_level['boxes']} Atharion validation boxes score {level} or more")
        elif at_level["precision"] <= LOW_PRECISION:
            warnings.append(f"alone, the teacher is right in {at_level['precision']:.0%} of its Atharion boxes from {level} up")
        drawn = row["confirmed"] + row["ignored (DINO only)"]  # every DINO box became one of the two
        if row["confirmed"] < LOW_KEPT * drawn:
            warnings.append(f"only {row['confirmed']} of DINO's {drawn} boxes were confirmed")
        result[name] = {"use": not blockers, "use teacher-only boxes": not blockers and use_added,
                        "blockers": blockers, "warnings": warnings}
    return result


def ready(decision):
    """D2 is about equipment: without own hard hats or vests it would only repeat D."""
    return decision["hard hat"]["use"] or decision["safety vest"]["use"]


def keep_qualified(mixed, decision):
    """The training file in which every own box that may not be used is a "don't know" area."""
    own = {i["id"] for i in mixed["images"] if i.get("dataset") == "own"}
    annotations = []
    for a in mixed["annotations"]:
        if a["image_id"] in own:
            verdict = decision[NAMES[a["category_id"]]]
            if not verdict["use" if a["source"] == "both" else "use teacher-only boxes"]:
                a = {**a, "ignore": 1}
        annotations.append(a)
    return {**mixed, "annotations": annotations}


def check(teacher_folder, labels_folder, relabel_report, mixed_folder, out_folder, report_file):
    """Decide per class, write the report and D2's training file, and return the decision."""
    from relabel import reviewed_validation
    load = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    relabelled, own = load(relabel_report), load(Path(labels_folder) / "own.json")
    quality = teacher_quality(reviewed_validation(), load(Path(teacher_folder) / "teacher_atharion_valid.json"))
    counts = label_counts(own)
    gold = {who: relabelled[f"31 hand-checked photos, {who}"]
            for who in ("DINO alone", "confirmed only", "teacher added only", "DINO + teacher")}
    decision = decide(quality, counts, gold["DINO alone"], gold["confirmed only"], gold["teacher added only"])
    mixed = keep_qualified(load(Path(mixed_folder) / "annotations.json"), decision)
    mixed_ids = {i["id"] for i in mixed["images"] if i.get("dataset") == "own"}
    final = label_counts({"annotations": [a for a in mixed["annotations"] if a["image_id"] in mixed_ids]})
    out = Path(out_folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / "annotations.json").write_text(json.dumps(mixed), encoding="utf-8")
    (out / "val_files.json").write_bytes((Path(mixed_folder) / "val_files.json").read_bytes())
    report = {"D2 may start": ready(decision), "per class": decision,
              "teacher on the Atharion validation photos": quality,
              "labels on my training photos, before this check": counts,
              "labels on my training photos, used for D2": final,
              "labels on all 500 photos, before this check": relabelled["what happened to the boxes (all 500 photos)"],
              "teacher-only cut-offs": relabelled["teacher cut-offs (precision 0.90 on Atharion validation)"],
              "31 hand-checked photos": gold,
              "photos that could give copy-paste people (off for D2)": donor_photos(out / "annotations.json", mixed_ids)}
    Path(report_file).parent.mkdir(parents=True, exist_ok=True)
    Path(report_file).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return decision


def donor_photos(annotation_file, ids):
    from dataset import CocoDetectionDataset
    data = CocoDetectionDataset(str(annotation_file), "data/images", image_ids=sorted(ids))
    return len(data.donors)
