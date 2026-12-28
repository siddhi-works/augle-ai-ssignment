"""Turns answers given by a person into the next version of the label repairs (decisions.md, D103).

Usage: python analysis/apply_answers.py      reads config/label_repairs_v3.json and data/label_answers.json, writes config/label_repairs_v4.json
Then:  python prepare_labels_v3.py --repairs config/label_repairs_v4.json --out data_v6

data/label_answers.json: "answers": [{photo, image, box [x, y, w, h], label (the id of the judged label, or null), verdict}]
and "open": boxes without a label that a detector took for a hi-vis garment and nobody has judged.
An answer replaces every earlier verdict on the same garment. A photo teaches a class again only when nothing in it is in doubt.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_labels_v3 import GARMENTS, overlap  # noqa: E402

LISTS = ("jackets", "not_garments", "doubtful_labels")
VERDICTS = ("safety vest", "hi-vis jacket", "no garment", "garment unclear", "hard hat", "no hard hat", "hat unclear", "person", "no person", "person unclear")


def same(box, boxes):
    return any(overlap(box, b) > 0.5 for b in boxes)


def apply(repairs, coco, answers, still_open, doubts):
    """doubts: {"garments": [[image, box]], "hats": [...]}, the boxes behind the photos under "unknown"."""
    new = copy.deepcopy(repairs)
    vests = {}
    for a in coco["annotations"]:
        if a["category_id"] == 3:
            vests.setdefault(a["image_id"], []).append(a)
    judged = {}  # image -> [(box, verdict)]
    for x in answers:
        image, box, verdict = x["image"], x["box"], x["verdict"]
        if verdict not in VERDICTS:
            raise ValueError(verdict)
        judged.setdefault(image, []).append((box, verdict))
        if verdict in ("hard hat", "person"):
            new["add"][verdict].append([image, box])
        if verdict not in (*GARMENTS, "no garment", "garment unclear"):
            continue
        # the label is looked up in the original labels: a number from a later version means a label that was added there
        label = next((a["id"] for a in vests.get(image, []) if a["id"] == x["label"]),
                     next((a["id"] for a in vests.get(image, []) if overlap(a["bbox"], box) > 0.5), None))
        for name in GARMENTS:
            new["add"][name] = [[i, b] for i, b in new["add"][name] if i != image or overlap(b, box) <= 0.5]
        if label is None:
            if verdict in GARMENTS:
                new["add"][verdict].append([image, box])
            continue
        for name in LISTS:
            new[name] = [n for n in new[name] if n != label]
        where = {"hi-vis jacket": "jackets", "no garment": "not_garments", "garment unclear": "doubtful_labels"}.get(verdict)
        if where:
            new[where].append(label)

    clear = {image: [b for b, v in rows if not v.endswith("unclear")] for image, rows in judged.items()}
    unclear = {kind: {i for i, rows in judged.items() if any(v == kind for _, v in rows)} for kind in ("garment unclear", "hat unclear")}
    waiting = {c["image"] for c in still_open}
    left = {key: {i for i, b in doubts[key] if not same(b, clear.get(i, []))} for key in ("garments", "hats")}
    unknown = new["unknown"]
    unknown["garments"] = sorted((set(unknown["garments"]) & left["garments"]) | unclear["garment unclear"] | waiting)
    unknown["hats"] = sorted((set(unknown["hats"]) & left["hats"]) | unclear["hat unclear"])
    answered = {i for i, rows in judged.items() if any(v in (*GARMENTS, "no garment") for _, v in rows)}
    unknown["jackets"] = sorted(i for i in unknown["jackets"] if i not in answered or i in waiting | unclear["garment unclear"])
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path("data_scene/annotations.json"))
    parser.add_argument("--repairs", type=Path, default=Path("config/label_repairs_v3.json"))
    parser.add_argument("--answers", type=Path, default=Path("data/label_answers.json"))
    parser.add_argument("--out", type=Path, default=Path("config/label_repairs_v4.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists already: choose another name")
    coco, repairs, given = (json.loads(p.read_text(encoding="utf-8")) for p in (args.labels, args.repairs, args.answers))
    new = apply(repairs, coco, given["answers"], given["open"], given["doubts"])
    args.out.write_text(json.dumps(new), encoding="utf-8")
    for old, now in ((repairs, new),):
        print({k: (len(old[k]), len(now[k])) for k in LISTS}, *({k: (len(old[g][k]), len(now[g][k])) for k in old[g]} for g in ("add", "unknown")))


if __name__ == "__main__":
    main()
