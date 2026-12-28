"""Missed people, hats in the hand and false hats, on plant cameras D never trained on (SFCHD).

    python analysis/plant_people.py prepare   sample photos per camera and group, copy them
    python analysis/plant_people.py detect    D's boxes at 512 and 384, through the app's own steps
    python analysis/plant_people.py report

The dataset labels helmets, bare heads, work uniforms and own clothes. At most a
few photos per camera and group are taken, because frames of one camera look
alike; ranges come from resampling whole cameras. All 40 cameras also occur in
the 300 test frames, so this is a diagnosis on known cameras, not a new-site test.
Helmet boxes in this set include part of the head, so hats are matched loosely
(IoU 0.3) and never scored against the other sets.
"""
import argparse
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import demo  # noqa: E402
from app_cutoffs import OLD, iou  # noqa: E402
from ppe_reliance import SFCHD_ZIP, detector, read  # noqa: E402
from worker_check import centre  # noqa: E402

FOLDER = Path("data_ppe_check/plant")
SEED, PER_CAMERA, DRAWS, MIN_HEIGHT = 42, 5, 2000, 80
CLASSES = {"person": 0, "helmet": 1, "self_clothes": 2, "safety_clothes": 3, "head": 4}
ZERO = {name: 0.0 for name in demo.NAMES}


def on_body(boxes, person, low, high):
    """Boxes whose centre lies in this part of the person box (0 = top, 1 = bottom)."""
    x1, y1, x2, y2 = person
    return [b for b in boxes if x1 <= centre(b)[0] <= x2 and y1 + low * (y2 - y1) <= centre(b)[1] <= y1 + high * (y2 - y1)]


def describe(person, by_class):
    """Head, clothes and a hat held low, from the dataset's own boxes."""
    bare, hat = on_body(by_class["head"], person, -0.05, 0.4), on_body(by_class["helmet"], person, -0.05, 0.35)
    own, uniform = on_body(by_class["self_clothes"], person, 0, 1), on_body(by_class["safety_clothes"], person, 0, 1)
    return {"box": person, "head": "bare" if bare and not hat else "helmet" if hat and not bare else "unclear",
            "clothes": "own" if own and not uniform else "uniform" if uniform and not own else "unclear",
            "head_box": bare[0] if len(bare) == 1 else None, "hat_box": hat[0] if len(hat) == 1 else None,
            "held": on_body(by_class["helmet"], person, 0.4, 1.05) if bare and not hat else []}


def prepare():
    archive = zipfile.ZipFile(SFCHD_ZIP)
    coco = json.loads(archive.read("QY_final_dataset/annotations/all_data.json"))
    if {c["name"]: c["id"] for c in coco["categories"] if c["name"] in CLASSES} != CLASSES:
        raise SystemExit("unexpected class numbers")
    tested = {i["author"].split(":", 1)[1] for i in json.loads(Path("data_tests/sfchd_unseen.json").read_text())["images"]}
    labels, names = defaultdict(lambda: defaultdict(list)), {v: k for k, v in CLASSES.items()}
    for a in coco["annotations"]:
        if a["category_id"] in names:
            x, y, w, h = a["bbox"]
            labels[a["image_id"]][names[a["category_id"]]].append([x, y, x + w, y + h])
    groups, rows = defaultdict(list), {}
    for i in coco["images"]:
        if i["file_name"] in tested:
            continue
        people = [describe(p, labels[i["id"]]) for p in labels[i["id"]]["person"] if p[3] - p[1] >= MIN_HEIGHT]
        camera = i["file_name"].split("_")[0]
        rows[i["file_name"]] = {"camera": camera, "people": people, "helmets": labels[i["id"]]["helmet"], "all_people": labels[i["id"]]["person"]}
        for p in people:
            if p["held"]:
                groups["held", camera].append(i["file_name"])
            if "unclear" not in (p["head"], p["clothes"]):
                groups[f"{p['head']}, {p['clothes']} clothes", camera].append(i["file_name"])
    rng, chosen = random.Random(SEED), set()
    for key, files in sorted(groups.items()):
        files = sorted(set(files))
        chosen |= set(rng.sample(files, min(len(files), PER_CAMERA)))
    (FOLDER / "images").mkdir(parents=True, exist_ok=True)
    order = sorted(chosen, key=lambda f: archive.getinfo(f"QY_final_dataset/images/{f}").header_offset)  # in file order: far faster on a hard disk
    for f in order:
        (FOLDER / "images" / f).write_bytes(archive.read(f"QY_final_dataset/images/{f}"))
    (FOLDER / "photos.json").write_text(json.dumps({f: rows[f] for f in sorted(chosen)}))
    print(len(chosen), "photos,", len({rows[f]["camera"] for f in chosen}), "cameras")


def detect():
    photos, engine = json.loads((FOLDER / "photos.json").read_text()), detector()
    for size in (512, 384):
        out = {}
        for f in photos:
            out[f] = demo.detect(engine, read(FOLDER / "images" / f), 0.05, tta=False, size=size, shift=ZERO)
        (FOLDER / f"d_{size}.json").write_text(json.dumps(out))
        print(size, "done", flush=True)


def shown(found):
    """What the app draws at its cut-offs."""
    return demo.drop_duplicate_people([d for d in found if d["score"] >= OLD[d["label"]]])


def by_camera(rows, value):
    """Share and its 95% range, resampling cameras."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["camera"]].append(r[value])
    names, rng = list(groups), random.Random(SEED)
    draws = [np.mean([v for g in rng.choices(names, k=len(names)) for v in groups[g]]) for _ in range(DRAWS)] if names else [0]
    flat = [r[value] for r in rows]
    return {"n": len(flat), "cameras": len(names), "share": round(float(np.mean(flat)), 3) if flat else None,
            "95%": [round(float(np.quantile(draws, q)), 3) for q in (0.025, 0.975)]}


def matched(boxes, truth, limit):
    """Index of truth -> True when a box fits it, one box each, best score first."""
    taken = set()
    for d in sorted(boxes, key=lambda d: -d["score"]):
        best = max(((iou(d["box"], t), k) for k, t in enumerate(truth) if k not in taken), default=(0, None))
        if best[0] >= limit:
            taken.add(best[1])
    return taken


def report():
    photos, result = json.loads((FOLDER / "photos.json").read_text()), {}
    for size in (512, 384):
        found, people, hats = json.loads((FOLDER / f"d_{size}.json").read_text()), [], []
        for f, row in photos.items():
            boxes = shown(found[f])
            persons, hat_boxes = ([d for d in boxes if d["label"] == n] for n in ("person", "hard hat"))
            hit, hat_hit = matched(persons, row["all_people"], 0.5), matched(hat_boxes, row["helmets"], 0.3)
            check = demo.safety_check(boxes)
            for p in row["people"]:
                k = row["all_people"].index(p["box"])
                called = None  # what the app says about this worker's head, if it found the worker
                if k in hit:
                    entry = max(check, key=lambda e: iou(e["box"], p["box"]))
                    called = {"detected": 1, "not detected": 0}.get(entry["hat"]) if iou(entry["box"], p["box"]) >= 0.5 else None
                people.append({"camera": row["camera"], "group": f"{p['head']}, {p['clothes']} clothes", "head": p["head"], "found": int(k in hit), "height": p["box"][3] - p["box"][1], "says_hat": called,
                               "false_hat": None if not p["head_box"] else int(any(iou(d["box"], p["head_box"]) >= 0.3 for d in hat_boxes)), "held": bool(p["held"])})
                for h, kind in [(h, "held") for h in p["held"]] + ([(p["hat_box"], "worn")] if p["hat_box"] else []):
                    weak = max((d["score"] for d in found[f] if d["label"] == "hard hat" and iou(d["box"], h) >= 0.3), default=0.0)
                    hats.append({"camera": row["camera"], "kind": kind, "side": max(h[2] - h[0], h[3] - h[1]), "found": int(row["helmets"].index(h) in hat_hit), "weak": int(weak >= 0.1)})
        out = {"people found": {g: by_camera([p for p in people if p["group"] == g], "found") for g in sorted({p["group"] for p in people if "unclear" not in p["group"]})},
               "median height": {g: round(float(np.median([p["height"] for p in people if p["group"] == g]))) for g in sorted({p["group"] for p in people if "unclear" not in p["group"]})}}
        same = {p["camera"] for p in people if p["head"] == "bare"} & {p["camera"] for p in people if p["head"] == "helmet"}
        out["bare minus helmet, average within camera and height band"] = within(people, same)
        held = [h for h in hats if h["kind"] == "held"]
        low, high = (np.quantile([h["side"] for h in held], q) for q in (0.05, 0.95)) if held else (0, 0)
        cams = {h["camera"] for h in held}
        worn = [h for h in hats if h["kind"] == "worn" and low <= h["side"] <= high and h["camera"] in cams]
        out["hats"] = {"held": by_camera(held, "found"), "worn, same cameras and sizes": by_camera(worn, "found"),
                       "held, any score from 0.10": by_camera(held, "weak"), "worn, any score from 0.10": by_camera(worn, "weak"),
                       "median side": [round(float(np.median([h["side"] for h in g]))) if g else None for g in (held, worn)]}
        out["hat drawn on a bare head"] = by_camera([p for p in people if p["false_hat"] is not None and p["head"] == "bare"], "false_hat")
        says = [p for p in people if p["says_hat"] is not None]
        out["app says hat detected"] = {"bare head": by_camera([p for p in says if p["head"] == "bare"], "says_hat"),
                                        "bare head, hat in hand": by_camera([p for p in says if p["head"] == "bare" and p["held"]], "says_hat"),
                                        "helmet": by_camera([p for p in says if p["head"] == "helmet"], "says_hat")}
        result[str(size)] = out
        print(size, json.dumps(out, indent=1), flush=True)
    Path("outputs/plant_people.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def within(people, cameras):
    """Mean over camera and height band of (bare found - helmet found), bands holding both; cameras resampled."""
    cells = defaultdict(lambda: ([], []))
    for p in people:
        if p["camera"] in cameras and p["head"] in ("bare", "helmet"):
            cells[p["camera"], min(int(np.log2(p["height"] / MIN_HEIGHT) * 2), 4)][p["head"] == "bare"].append(p["found"])
    parts = defaultdict(list)
    for (camera, _), (hat, bare) in cells.items():
        if hat and bare:
            parts[camera].append((len(hat) * len(bare) / (len(hat) + len(bare)), np.mean(bare) - np.mean(hat)))
    names, rng = list(parts), random.Random(SEED)
    mean = lambda group: float(np.average([g for c in group for _, g in parts[c]], weights=[w for c in group for w, _ in parts[c]]))
    draws = [mean(rng.choices(names, k=len(names))) for _ in range(DRAWS)]
    return {"cameras": len(names), "gap": round(mean(names), 3), "95%": [round(float(np.quantile(draws, q)), 3) for q in (0.025, 0.975)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "detect", "report"))
    {"prepare": prepare, "detect": detect, "report": report}[parser.parse_args().step]()


if __name__ == "__main__":
    main()
