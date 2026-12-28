"""Saves what version 2 answers before any filtering, for diagnosis on the CPU.

    python analysis/raw_outputs.py <part> <parts> [first] [step]      one of several programs side by side; every step-th photo from the first

Per photo: the class maps and the box maps (half precision), in STORE/PPE_v2_diagnosis/raw. The list of photos
with their labels is written once to photos.json: the development photos, the used-up final test, and a sample of the
photos the model was trained on, at most one per scene (seed 7).
"""
import json
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.scene_manifest import read  # noqa: E402
from own_detector import fit, load, ready  # noqa: E402
from paths import STORE  # noqa: E402

OUT, PHOTOS = STORE / "PPE_v2_diagnosis", STORE / "ppe_datasets/images"
PACKAGE = f"{STORE}/PPE_v2_finetune/input/v2_finetune.zip"
SAMPLE = {"chv": 130, "atharion": 100, "sh17": 130, "carried": 60}


def photo_list():
    kept = OUT / "photos.json"
    if kept.exists():
        return read(kept)
    rows = []

    def add(name, coco, images):
        found = {}
        for a in coco["annotations"]:
            if not a.get("ignore") and a["category_id"] > 0:
                found.setdefault(a["image_id"], []).append([*a["bbox"], a["category_id"]])
        for i in images:
            rows.append({"set": name, "file": i["file_name"], "id": i["id"], "width": i["width"], "height": i["height"], "scene": i.get("scene"),
                         "camera": i.get("camera"), "labeled": i.get("labeled", ["person", "hard hat", "safety vest"]), "boxes": found.get(i["id"], [])})
    test = read("data_ext/test.json")
    clean = set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    add("43 photos", test, [i for i in test["images"] if i["file_name"] in clean])
    for name, path in (("final test", "data_scene/eval_holdout.json"), ("plant", "data_tests/sfchd_unseen.json"), ("sh17", "data_tests/sh17_val.json")):
        add(name, coco := read(path), coco["images"])
    pack = zipfile.ZipFile(PACKAGE)
    coco, val = (json.loads(pack.read(f"data_v4/{n}.json")) for n in ("annotations", "val_files"))
    doubtful = {a["image_id"] for a in coco["annotations"] if a.get("ignore") or a["category_id"] <= 0}
    ppe = {a["image_id"] for a in coco["annotations"] if a["category_id"] in (2, 3)}
    draw = random.Random(7)
    for source, count in SAMPLE.items():
        scenes = {}
        for i in coco["images"]:
            if i["dataset"] == source and i["file_name"] not in val and i["id"] not in doubtful and i["id"] in ppe:
                scenes.setdefault(i.get("scene") or i["file_name"], []).append(i)
        add(f"trained on: {source}", coco, [draw.choice(scenes[s]) for s in draw.sample(sorted(scenes), min(count, len(scenes)))])
    kept.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def main():
    part, parts, first, step = [int(v) for v in sys.argv[1:]] + [0, 1][len(sys.argv) - 3:]
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    rows = photo_list()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model, _, size = load("models/ppe_cnn_v2.pt")
    chosen = range(first, len(rows), step)
    for n, k in enumerate(chosen):
        r = rows[k]
        target = OUT / "raw" / f"{k:05d}.npz"
        if n % parts != part or target.exists():
            continue
        path = next(p for p in (Path("data/images") / r["file"], PHOTOS / r["file"], OUT / "carried" / r["file"]) if p.exists())
        square, _ = fit(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), size)
        with torch.inference_mode():
            out = model(ready(torch.from_numpy(square)[None], torch.device("cpu")))
        np.savez(target, heat=out["heatmap"][0].sigmoid().numpy().astype(np.float16), box=out["box"][0].numpy().astype(np.float16))
    print("part", part, "done", flush=True)


if __name__ == "__main__":
    main()
