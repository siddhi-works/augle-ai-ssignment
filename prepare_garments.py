"""Adds garments that a person judged one by one to the training list of prepare_pilot.py (decisions.md, D133).

    python prepare_garments.py <questions.json> <answers.json>      writes data_v8/

One garment per photo was judged, so only the inside of its box is known: a vest, a hi-vis jacket, or neither of them. Everywhere else in the
photo vests and jackets stay unknown ("judged", see CarefulPhotos in finetune_v2.py). A third of the answers never teach: garment_test.json.
"""
import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

BASE, OUT = Path("data_v7"), Path("data_v8")
CLASSES = {"vest": 3, "jacket": 4}


def held_out(name):
    """Every third photo, chosen by its name only."""
    return int(sha256(name.encode()).hexdigest(), 16) % 3 == 0


def add_garments(coco, garments, info):
    """garments: [(photo, box, answer)]. Returns what was added; answers other than vest, jacket or not teach nothing."""
    images, count = {i["file_name"]: i for i in coco["images"]}, Counter()
    photo, number = max(i["id"] for i in coco["images"]), max(a["id"] for a in coco["annotations"])
    for name, box, answer in garments:
        if answer not in ("vest", "jacket", "not"):
            continue
        if name not in images:
            photo += 1
            images[name] = {**info[name], "id": photo, "dataset": "hardhats", "labeled": [], "verified": "machine"}
            coco["images"].append(images[name])
            count["new photos"] += 1
        image = images[name]
        if "judged" in image or set(image["labeled"]) & {"safety vest", "hi-vis jacket"}:
            raise ValueError(f"{name} already says something about garments")
        image["judged"] = {"box": box, "classes": [3, 4]}
        count[answer] += 1
        if answer in CLASSES:
            x, y, w, h = box
            number += 1
            coco["annotations"].append({"id": number, "image_id": image["id"], "category_id": CLASSES[answer], "bbox": box, "area": w * h, "iscrowd": 0,
                                        "segmentation": [[x, y, x + w, y, x + w, y + h, x, y + h]]})
    return count


def main():
    read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    coco, questions, answers = read(BASE / "annotations.json"), read(sys.argv[1]), read(sys.argv[2])
    info = {i["file_name"]: i for split in ("train", "valid", "test") for i in read(f"data_pub/hh_{split}.json")["images"]}
    garments = [(q["photo"], q["box"], answers[q["id"]]) for q in questions if q["group"] == "garment" and q["id"] in answers]
    test = [g for g in garments if held_out(g[0])]
    count = add_garments(coco, [g for g in garments if not held_out(g[0])], info)
    OUT.mkdir(exist_ok=True)
    (OUT / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    for name in ("val_files.json", "mix.json"):
        (OUT / name).write_bytes((BASE / name).read_bytes())
    (OUT / "garment_test.json").write_text(json.dumps([dict(zip(("photo", "box", "answer"), g)) for g in test]), encoding="utf-8")
    print("teach:", dict(count), "| held out:", dict(Counter(g[2] for g in test)))


if __name__ == "__main__":
    main()
