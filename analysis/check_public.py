"""Before mixing datasets: do the class names mean the same thing, and are
there copies of the same photo in several sets?

Usage: python -P analysis/check_public.py [public images folder]
Writes outputs/class_check.json, outputs/class_check/<set>_<class>.jpg (24 crops
each, to look at) and data_pub/duplicates.json.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import STORE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = Path(sys.argv[1] if len(sys.argv) > 1 else f"{STORE}/ppe_datasets") / "images"
NAMES = {1: "person", 2: "hard hat", 3: "safety vest"}


def sources():
    """(set name, coco dict, image folder) for every set we may train on."""
    own = json.loads((ROOT / "data/annotations.json").read_text(encoding="utf-8"))
    ext = json.loads((ROOT / "data_ext/annotations.json").read_text(encoding="utf-8"))
    ath_ids = {i["id"] for i in ext["images"] if i["file_name"].startswith("ath_")}
    ath = {"images": [i for i in ext["images"] if i["id"] in ath_ids],
           "annotations": [a for a in ext["annotations"] if a["image_id"] in ath_ids]}
    out = [("own_auto", own, ROOT / "data/images"),
           ("own_hand31", json.loads((ROOT / "data/val_gold.json").read_text(encoding="utf-8")), ROOT / "data/images"),
           ("atharion", ath, ROOT / "data/images")]
    for path in sorted((ROOT / "data_pub").glob("*.json")):
        coco = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(coco, dict) and "images" in coco:  # skip duplicates.json and other notes
            out.append((path.stem, coco, PUBLIC))
    return out


def box_stats(coco):
    sizes = {i["id"]: (i["width"], i["height"]) for i in coco["images"]}
    per = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("ignore") or a["category_id"] not in NAMES:
            continue
        w, h = a["bbox"][2], a["bbox"][3]
        W, H = sizes[a["image_id"]]
        per[NAMES[a["category_id"]]].append((np.sqrt(w * h / (W * H)), h / max(w, 1e-6)))
    out = {}
    for name, values in per.items():
        v = np.array(values)
        out[name] = {"boxes": len(v), "per image": round(len(v) / max(len(coco["images"]), 1), 2),
                     "size (share of photo side), median": round(float(np.median(v[:, 0])), 3),
                     "height / width, median": round(float(np.median(v[:, 1])), 2),
                     "height / width, middle half": [round(float(x), 2) for x in np.percentile(v[:, 1], [25, 75])]}
    return out


def crop_sheet(name, coco, folder, out, per_class=24, seed=0):
    rng = random.Random(seed)
    files = {i["id"]: i["file_name"] for i in coco["images"]}
    for cid, cname in NAMES.items():
        anns = [a for a in coco["annotations"] if a["category_id"] == cid and not a.get("ignore")]
        if not anns:
            continue
        tiles = []
        for a in rng.sample(anns, min(per_class, len(anns))):
            image = cv2.imread(str(folder / files[a["image_id"]]))
            if image is None:
                continue
            x, y, w, h = (int(round(v)) for v in a["bbox"])
            pad = int(0.15 * max(w, h))
            crop = image[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
            if crop.size:
                tiles.append(cv2.resize(crop, (96, 128)))
        while len(tiles) % 8:
            tiles.append(np.zeros((128, 96, 3), np.uint8))
        rows = [np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]
        cv2.imwrite(str(out / f"{name}_{cname.replace(' ', '_')}.jpg"), np.vstack(rows))


def dhash(path):
    gray = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if gray is None:
        return None
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def duplicates(all_sets, max_bits=5, chunks=6):
    """Near-copies across sets: with <= 5 differing bits in 6 chunks, one chunk is identical."""
    entries = []
    for name, coco, folder in all_sets:
        if name == "own_hand31":
            continue  # same photos as own_auto
        for image in coco["images"]:
            value = dhash(folder / image["file_name"])
            if value is not None:
                entries.append((name, image["file_name"], value))
    buckets = defaultdict(list)
    width = 64 // chunks + 1
    for k, (_, _, value) in enumerate(entries):
        for c in range(chunks):
            buckets[(c, (value >> (c * width)) & ((1 << width) - 1))].append(k)
    pairs = set()
    for members in buckets.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                a, b = members[i], members[j]
                if bin(entries[a][2] ^ entries[b][2]).count("1") <= max_bits:
                    pairs.add((min(a, b), max(a, b)))
    found = [{"a": f"{entries[a][0]}/{entries[a][1]}", "b": f"{entries[b][0]}/{entries[b][1]}"} for a, b in sorted(pairs)]
    summary = defaultdict(int)
    for a, b in pairs:
        summary[" & ".join(sorted({entries[a][0], entries[b][0]}))] += 1
    return found, dict(sorted(summary.items(), key=lambda x: -x[1])), len(entries)


def main():
    all_sets = sources()
    out = ROOT / "outputs" / "class_check"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, coco, folder in all_sets:
        report[name] = {"images": len(coco["images"]), **box_stats(coco)}
        if not name.endswith(("_test", "_val", "_valid")):
            crop_sheet(name, coco, folder, out)
        print(name, json.dumps(report[name]), flush=True)
    pairs, summary, n = duplicates(all_sets)
    report["near-duplicate pairs"] = {"images hashed": n, "pairs": len(pairs), "by sets": summary}
    print(json.dumps(report["near-duplicate pairs"], indent=1))
    (ROOT / "outputs" / "class_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (ROOT / "data_pub" / "duplicates.json").write_text(json.dumps(pairs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
