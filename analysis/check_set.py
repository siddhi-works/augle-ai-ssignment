"""One development set from the 43 and the 45 clean Atharion photos, with garments judged by a person (decisions.md, D106).

    python analysis/check_set.py questions     photos and questions for review_tool.py (no model's answer is in them)
    python analysis/check_set.py build         after the answers: data_check/annotations.json
    python analysis/check_set.py score name=boxes.json [...]     boxes with "file" (photo name), "category_id", "bbox", "score"

Every labelled vest is judged by labelling_rules.md. People without a vest label were looked through by eye, and those who
may wear something hi-vis are asked about. Boxes are never redrawn: where the box is wrong, unclear or missing, the place
is "don't know" and counts neither for nor against a model. Pictures altered by their makers are marked, copies are left out.
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.scene_manifest import photo, read  # noqa: E402
from paths import STORE  # noqa: E402

WORK, OUT, ANSWERS = STORE / "PPE_round3/check_set", Path("data_check"), Path("data/check_set_answers.json")
SETS = {"43 photos": ("data_ext/test.json", "ath_test"), "45 photos": ("data_scene/eval_valid.json", "ath_valid")}
FACTS = Path("data/check_set_photos.json")  # copies, altered pictures and shoots, judged by eye
NAMES = ["person", "hard hat", "safety vest", "hi-vis jacket"]
HELP = ("A vest has no sleeves of its own and is hi-vis. Hi-vis jacket, shirt or overall: neon cloth AND strips AND sleeves. "
        "A plain uniform, a harness, a belt or a sash is \"No, something else\".")


def sources():
    """(set, photo, its labels) without the copies."""
    facts, clean = read(FACTS), set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    for name, (path, _) in SETS.items():
        coco = read(path)
        for i in coco["images"]:
            if (name != "43 photos" or i["file_name"] in clean) and i["file_name"] not in facts["copies"]:
                yield name, i, [a for a in coco["annotations"] if a["image_id"] == i["id"] and not a.get("ignore")]


def share(a, b):
    """The part of the smaller box that lies in the other one."""
    w, h = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]), min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, w) * max(0, h) / min(a[2] * a[3], b[2] * b[3])


def place(vest, people):
    """Where the real box may lie when the labelled one is wrong or unclear: the label together with its wearer."""
    wearer = max(people, key=lambda p: (round(share(vest, p), 1), -p[2] * p[3]), default=None)
    if wearer is None or share(vest, wearer) < 0.5:
        return vest
    x, y = min(vest[0], wearer[0]), min(vest[1], wearer[1])
    return [x, y, max(vest[0] + vest[2], wearer[0] + wearer[2]) - x, max(vest[1] + vest[3], wearer[1] + wearer[3]) - y]


def corners(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]


def questions():
    (WORK / "photos").mkdir(parents=True, exist_ok=True)
    asked, people = [], read(FACTS)["people to ask about"]
    for _, i, labels in sources():
        name = i["file_name"]
        cv2.imwrite(str(WORK / "photos" / name), photo(name), [cv2.IMWRITE_JPEG_QUALITY, 97])
        vests = [a for a in labels if a["category_id"] == 3]
        for a in vests:
            asked.append({"id": f"{name}|vest|{a['id']}", "kind": "vest box", "photo": name, "boxes": [corners(a["bbox"])],
                          "others": [corners(b["bbox"]) for b in vests if b is not a], "text": "Is this a safety vest?", "help": HELP})
        for a in labels:
            if a["category_id"] == 1 and a["id"] in people.get(name, []):
                asked.append({"id": f"{name}|person|{a['id']}", "kind": "uniform", "without": ["bad fit"], "photo": name, "boxes": [corners(a["bbox"])], "others": [],
                              "text": "What does the marked person wear on the upper body?",
                              "help": "Hi-vis jacket needs all three: neon cloth, strips and sleeves. Look only at the person in the yellow box."})
    (WORK / "questions.json").write_text(json.dumps(asked), encoding="utf-8")
    print(len(asked), "questions,", sum("|vest|" in q["id"] for q in asked), "about labelled vests")


def build(answers, target=OUT):
    facts, images, annotations, count = read(FACTS), [], [], {}
    shoots = {name: shoot for shoot, names in facts["shoots"].items() for name in names}

    def add(image, category, box, ignore=False):
        annotations.append({"id": len(annotations) + 1, "image_id": image, "category_id": category, "bbox": box, "area": box[2] * box[3], "iscrowd": 0, "ignore": int(ignore)})

    for name, i, labels in sources():
        number, file = len(images) + 1, i["file_name"]
        images.append({"id": number, "file_name": file, "width": i["width"], "height": i["height"], "from": name,
                       "altered": file in facts["altered"], "scene": shoots.get(file, file)})
        people, vests = [a["bbox"] for a in labels if a["category_id"] == 1], []
        for a in labels:
            verdict = answers.get(f"{file}|{'vest' if a['category_id'] == 3 else 'person'}|{a['id']}")
            count[verdict] = count.get(verdict, 0) + (verdict is not None)
            if a["category_id"] < 3:
                add(number, a["category_id"], a["bbox"])
                if verdict in ("vest", "hi-vis jacket", "cannot tell"):  # there is no box of this garment: the person's whole place is left out for it
                    for category in (3, 4) if verdict == "cannot tell" else (3 if verdict == "vest" else 4,):
                        add(number, category, a["bbox"], True)
            elif verdict is None:
                raise SystemExit(f"no answer yet for a vest in {file}")
            elif verdict in ("right", "jacket"):
                add(number, 3 if verdict == "right" else 4, a["bbox"])
                vests.append(a["bbox"])
            elif verdict in ("bad fit", "cannot tell"):
                for category in (3, 4):
                    add(number, category, place(a["bbox"], people), True)
        for a in labels:  # of two boxes on one vest, one stays, also when both were called a duplicate
            if a["category_id"] == 3 and answers.get(f"{file}|vest|{a['id']}") == "duplicate" and all(share(a["bbox"], b) < 0.5 for b in vests):
                add(number, 3, a["bbox"])
                vests.append(a["bbox"])
    target.mkdir(exist_ok=True)
    (target / "annotations.json").write_text(json.dumps({"images": images, "annotations": annotations, "categories": [{"id": k + 1, "name": n} for k, n in enumerate(NAMES)]}), encoding="utf-8")
    print(len(images), "photos,", len({i["scene"] for i in images}), "scenes,", sum(i["altered"] for i in images), "altered | answers", {k: v for k, v in count.items() if k})
    print({n: sum(a["category_id"] == k + 1 and not a["ignore"] for a in annotations) for k, n in enumerate(NAMES)}, "don't know:", sum(a["ignore"] for a in annotations))


def score(coco, rows, chosen):
    """AP at IoU 0.5 per class, for the chosen photos. A box on a "don't know" place is not counted."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = {i["file_name"]: i["id"] for i in chosen}
    truth, found = COCO(), [{**{k: r[k] for k in ("category_id", "bbox", "score")}, "image_id": ids[r["file"]]} for r in rows if r["file"] in ids]
    with contextlib.redirect_stdout(io.StringIO()):
        truth.dataset = {**coco, "images": chosen, "annotations": [{**a, "iscrowd": a["ignore"]} for a in coco["annotations"] if a["image_id"] in set(ids.values())]}
        truth.createIndex()
        judge = COCOeval(truth, truth.loadRes(found), "bbox")
        judge.params.iouThrs = np.array([0.5])
        judge.evaluate(), judge.accumulate()
    return {NAMES[c - 1]: round(100 * float(judge.eval["precision"][0, :, judge.params.catIds.index(c), 0, 2].mean()), 1) for c in (1, 2, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("questions", "build", "score"))
    parser.add_argument("models", nargs="*")
    parser.add_argument("--answers", type=Path, default=ANSWERS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.step == "questions":
        questions()
    elif args.step == "build":
        build(read(args.answers), args.out)
    else:
        coco = read(args.out / "annotations.json")
        for model in args.models:
            name, path = model.split("=", 1)
            for group, chosen in (("all", coco["images"]), ("not altered", [i for i in coco["images"] if not i["altered"]])):
                each = score(coco, read(path), chosen)
                print(name, "|", group, len(chosen), each, "mean", round(sum(each.values()) / 3, 1))


if __name__ == "__main__":
    main()
