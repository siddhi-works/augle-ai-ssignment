"""Relabel our own photos with two independent labellers: DINO + SAM
(data/annotations.json) and the teacher (teacher.py predict).

Per photo and class, boxes are paired by IoU >= 0.5:
  both found it, and the teacher scores 0.3 or more (0.5 for a hard hat, because
  both models can mistake a cap for one) -> kept, with DINO's box and SAM outline
  teacher only, score >= its cut-off     -> added (the hats and vests DINO missed)
  anything else either of them saw       -> "don't know" area; the teacher's boxes
                                            count from a score of 0.2
The cut-off per class is the lowest teacher score that still gives the wanted
precision on the Atharion validation photos, labelled by people; with fewer than
30 boxes to judge by, nothing is added. The 31 hand-checked photos never set it.
They only show how close the new labels are, compared with DINO alone.

Usage: python -P relabel.py [--precision 0.9]
Writes data_relabel/own.json and outputs/relabel.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from prepare_public import CATEGORIES, apply_helmet_review, load  # noqa: E402
from teacher import subset  # noqa: E402

NAMES = {c["id"]: c["name"] for c in CATEGORIES}
LOW = 0.2  # teacher boxes below this score are not looked at


# ------------------------------------------------------------- comparing boxes
def iou_matrix(a, b):
    """IoU of every [x, y, w, h] box in a with every box in b."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    # right and bottom edges, then the width and height of every overlap
    ax2, ay2, bx2, by2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    w = np.clip(np.minimum(ax2[:, None], bx2) - np.maximum(a[:, None, 0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(ay2[:, None], by2) - np.maximum(a[:, None, 1], b[:, 1]), 0, None)
    inter = w * h
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1) - inter + 1e-9)


def pair(a, b, iou=0.5):
    """Greedy one-to-one pairs (i, j), highest IoU first."""
    overlap = iou_matrix(a, b)
    pairs, used_a, used_b = [], set(), set()
    for flat in np.argsort(-overlap, axis=None):
        i, j = divmod(int(flat), overlap.shape[1])
        if overlap[i, j] < iou:
            break
        if i not in used_a and j not in used_b:
            pairs.append((i, j))
            used_a.add(i)
            used_b.add(j)
    return pairs


def nms(boxes, iou=0.5):
    """Detections of one class and photo, highest score first, without the
    lower-scoring near-copies (RT-DETR has no duplicate removal of its own)."""
    boxes = sorted(boxes, key=lambda d: -d["score"])
    if not boxes:
        return boxes
    overlap = iou_matrix([d["bbox"] for d in boxes], [d["bbox"] for d in boxes])
    keep = []
    for k in range(len(boxes)):
        if all(overlap[k, j] < iou for j in keep):
            keep.append(k)
    return [boxes[k] for k in keep]


def right_or_wrong(true_boxes, found, iou=0.5):
    """COCO matching: in score order, each detection takes the free true box it overlaps most."""
    overlap = iou_matrix([d["bbox"] for d in found], true_boxes)
    used, verdicts = set(), []
    for k in range(len(found)):
        best, pick = iou, -1
        for j in range(len(true_boxes)):
            if j not in used and overlap[k, j] >= best:
                best, pick = overlap[k, j], j
        if pick >= 0:
            used.add(pick)
        verdicts.append(pick >= 0)
    return verdicts


# ----------------------------------------------- how sure must the teacher be?
# Teacher score that confirms a DINO box: person, hard hat, safety vest
CONFIRM = {1: 0.3, 2: 0.5, 3: 0.3}


def judged(truth, detections, class_id):
    """(score, is right) of every detection of one class that people's labels can judge,
    highest score first. Confirmed boxes are matched first; what is left over on a
    "don't know" area is neither right nor wrong and is dropped."""
    hits = []
    for image in truth["images"]:
        labels = [a for a in truth["annotations"] if a["image_id"] == image["id"] and a["category_id"] == class_id]
        unsure = [a["bbox"] for a in labels if a.get("ignore")]
        found = nms([d for d in detections if d["image_id"] == image["id"] and d["category_id"] == class_id])
        verdicts = right_or_wrong([a["bbox"] for a in labels if not a.get("ignore")], found)
        on_unsure = iou_matrix([d["bbox"] for d in found], unsure)
        hits += [(d["score"], right) for k, (d, right) in enumerate(zip(found, verdicts))
                 if right or not unsure or on_unsure[k].max() < 0.5]
    return sorted(hits, key=lambda h: -h[0])


def cutoffs(truth, detections, precision=0.9, floor=0.3, support=30):
    """Per class: the lowest teacher score at which all boxes from there up reach
    `precision`, judged on at least `support` boxes. None: no such score, add nothing."""
    result = {}
    for class_id in NAMES:
        hits = judged(truth, detections, class_id)
        # walk down from the surest box; remember the lowest score that is still precise enough
        right_so_far, best = 0, None
        for count, (score, right) in enumerate(hits, start=1):
            right_so_far += right
            tie = count < len(hits) and hits[count][0] == score  # judge equal scores together
            if not tie and count >= support and right_so_far / count >= precision and score >= floor:
                best = {"score": float(score), "boxes": count, "right": int(right_so_far)}
        result[class_id] = best
    return result


# -------------------------------------------------------------- the new labels
def relabel(dino, teacher, cut):
    """New COCO for the photos in `dino`, plus counts of what happened."""
    out = {"images": dino["images"], "categories": dino["categories"], "annotations": []}
    counts = {name: {"both": 0, "teacher added": 0, "ignore (teacher unsure)": 0, "ignore (DINO only)": 0}
              for name in NAMES.values()}

    def add(image_id, class_id, bbox, source, ignore=False, segmentation=None, area=None):
        x, y, w, h = bbox
        entry = {"id": len(out["annotations"]) + 1, "image_id": image_id, "category_id": class_id, "bbox": bbox,
                 # the outline's own area: the loader uses it to decide how much is visible
                 "area": area if segmentation and area else w * h, "iscrowd": 0, "source": source,
                 "segmentation": segmentation or [[x, y, x + w, y, x + w, y + h, x, y + h]]}
        if ignore:
            entry["ignore"] = 1
        out["annotations"].append(entry)

    for image in dino["images"]:
        for class_id, name in NAMES.items():
            dino_boxes = [a for a in dino["annotations"]
                          if a["image_id"] == image["id"] and a["category_id"] == class_id]
            teacher_boxes = nms([r for r in teacher if r["image_id"] == image["id"]
                                 and r["category_id"] == class_id and r["score"] >= LOW])
            # 1. Which boxes did both labellers find?
            # Only boxes sure enough to confirm are paired, so a weak one cannot take a strong one's match
            strong = [j for j, r in enumerate(teacher_boxes) if r["score"] >= CONFIRM[class_id]]
            agreed = [(i, strong[j]) for i, j in pair([a["bbox"] for a in dino_boxes],
                                                      [teacher_boxes[j]["bbox"] for j in strong])]
            # a teacher box too weak to confirm the DINO box under it may not come back as "teacher only"
            overlap = iou_matrix([r["bbox"] for r in teacher_boxes], [a["bbox"] for a in dino_boxes])
            rejected = {j for j, r in enumerate(teacher_boxes)
                        if r["score"] < CONFIRM[class_id] and len(dino_boxes) and overlap[j].max() >= 0.5}
            for i, _ in agreed:
                add(image["id"], class_id, dino_boxes[i]["bbox"], "both",
                    segmentation=dino_boxes[i].get("segmentation"), area=dino_boxes[i].get("area"))
                counts[name]["both"] += 1
            # 2. DINO boxes without a partner: "don't know"
            agreed_dino, agreed_teacher = {i for i, _ in agreed}, {j for _, j in agreed}
            for i, a in enumerate(dino_boxes):
                if i not in agreed_dino:
                    add(image["id"], class_id, a["bbox"], "dino", ignore=True)
                    counts[name]["ignore (DINO only)"] += 1
            # 3. Teacher boxes without a partner: added if sure, otherwise "don't know"
            for j, r in enumerate(teacher_boxes):
                if j in agreed_teacher:
                    continue
                sure = j not in rejected and cut[class_id] is not None and r["score"] >= cut[class_id]["score"]
                add(image["id"], class_id, r["bbox"], "teacher", ignore=not sure)
                counts[name]["teacher added" if sure else "ignore (teacher unsure)"] += 1
    return out, counts


def from_source(labels, source):
    """Only the boxes with this source ("both", "teacher" or "dino")."""
    return {**labels, "annotations": [a for a in labels["annotations"] if a["source"] == source]}


def agreement(labels, gold):
    """Label precision and recall per class against hand-checked boxes (ignore areas left out)."""
    result = {}
    for class_id, name in NAMES.items():
        found = right = total = 0
        for image in gold["images"]:
            gold_boxes = [a["bbox"] for a in gold["annotations"]
                          if a["image_id"] == image["id"] and a["category_id"] == class_id]
            our_boxes = [a["bbox"] for a in labels["annotations"]
                         if a["image_id"] == image["id"] and a["category_id"] == class_id and not a.get("ignore")]
            right += len(pair(gold_boxes, our_boxes))
            found += len(our_boxes)
            total += len(gold_boxes)
        result[name] = {"labels": found, "right": right, "label precision": round(right / max(found, 1), 3),
                        "label recall": round(right / max(total, 1), 3)}
    return result


# ------------------------------------------------------------------------- run
def reviewed_validation():
    """The Atharion validation photos, judged by the same meaning of "hard hat" as the training data."""
    round1 = load(ROOT / "data_ext/annotations.json")
    val_names = set(load(ROOT / "data_ext/val_files.json"))
    return apply_helmet_review(subset(round1, [i["id"] for i in round1["images"] if i["file_name"] in val_names]))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dino", default=ROOT / "data/annotations.json")
    parser.add_argument("--teacher", default=ROOT / "outputs/teacher")
    parser.add_argument("--precision", type=float, default=0.9)
    parser.add_argument("--apply", help="mixed training file whose own photos get the new labels (data_mix/annotations.json)")
    parser.add_argument("--apply-out", default=ROOT / "data_mix_relabel", help="folder for that new training file")
    parser.add_argument("--out", default=ROOT / "data_relabel", help="folder for own.json")
    parser.add_argument("--report", default=ROOT / "outputs/relabel.json")
    args = parser.parse_args()
    teacher = Path(args.teacher)

    # 1. Cut-offs from people's labels: the Atharion validation photos
    cut_offs = cutoffs(reviewed_validation(), load(teacher / "teacher_atharion_valid.json"), args.precision)

    # 2. New labels for all own photos
    dino = load(args.dino)
    new, counts = relabel(dino, load(teacher / "teacher_own_all.json"), cut_offs)
    # 3. How good are they? Measured on the 31 hand-checked photos
    gold = load(ROOT / "data/val_gold.json")
    id_by_name = {i["file_name"]: i["id"] for i in dino["images"]}
    gold_to_dino_id = {i["id"]: id_by_name[i["file_name"]] for i in gold["images"]}  # gold ids -> ids in the label files
    gold = {"images": [dict(i, id=gold_to_dino_id[i["id"]]) for i in gold["images"]],
            "annotations": [dict(a, image_id=gold_to_dino_id[a["image_id"]]) for a in gold["annotations"]]}
    report = {"teacher cut-offs (precision %.2f on Atharion validation)" % args.precision:
              {NAMES[c]: v or "no supported score: nothing added" for c, v in cut_offs.items()},
              "what happened to the boxes (all 500 photos)": counts,
              "31 hand-checked photos, DINO alone": agreement(dino, gold),
              "31 hand-checked photos, DINO + teacher": agreement(new, gold),
              # the two ways to become a label, judged apart: a box both found, and one only the teacher found
              "31 hand-checked photos, confirmed only": agreement(from_source(new, "both"), gold),
              "31 hand-checked photos, teacher added only": agreement(from_source(new, "teacher"), gold)}
    # 4. Save only the photos round 1 trains on. The 31 test photos (and their
    # photographers' other photos) were relabelled above only to be measured.
    train_names = {i["file_name"] for i in load(ROOT / "data_ext/annotations.json")["images"]}
    new = subset(new, [i["id"] for i in new["images"] if i["file_name"] in train_names])
    report["photos saved (training photos only)"] = len(new["images"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "own.json").write_text(json.dumps(new), encoding="utf-8")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    # 5. Put the new labels into the mixed training file
    if args.apply:
        mixed = swap_own_labels(load(args.apply), new)
        target = Path(args.apply_out)
        target.mkdir(parents=True, exist_ok=True)
        (target / "annotations.json").write_text(json.dumps(mixed), encoding="utf-8")
        validation = Path(args.apply).with_name("val_files.json")
        (target / "val_files.json").write_text(validation.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"{target / 'annotations.json'}: own photos relabelled, everything else unchanged")


def swap_own_labels(mixed, new):
    """The mixed training file with the boxes of its own photos replaced by the new labels."""
    new_id_by_name = {i["file_name"]: i["id"] for i in new["images"]}
    new_id = {i["id"]: new_id_by_name.get(i["file_name"]) for i in mixed["images"] if i.get("dataset") == "own"}
    if missing := [i for i, j in new_id.items() if j is None]:
        raise SystemExit(f"{len(missing)} own photos have no new labels")
    mixed_id = {j: i for i, j in new_id.items()}
    annotations = [a for a in mixed["annotations"] if a["image_id"] not in new_id]
    for a in new["annotations"]:
        if a["image_id"] in mixed_id:
            annotations.append(dict(a, image_id=mixed_id[a["image_id"]]))
    for k, a in enumerate(annotations, start=1):
        a["id"] = k
    return {**mixed, "annotations": annotations}


if __name__ == "__main__":
    main()
