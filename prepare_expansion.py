"""New labelled photos for measured mistakes, kept apart from all data in use.

    python prepare_expansion.py plan LISTS    choose photos, read labels and sizes, download no photo
    python prepare_expansion.py fetch         download the photos of the plan (each one checked)
    python prepare_expansion.py screen        find copies and look-alikes of photos already in use
    python prepare_expansion.py build         data_expansion/: accepted photos only

LISTS is the folder with the candidate lists (dresden_frame_pairs.csv,
synthetic_review.csv, open_images_candidates.csv). The plan, with source, licence
and credit per photo, is data/expansion_plan.csv. A photo is used only when
data/expansion_review.json accepts it, so nothing gets in by default:

    {"dresden": {"accept": [files], "reject": {file: reason}, "check places": [place]},
     "simuletic": {"accept": [...], "reject": {...}, "hats": {file: ["carried", "worn", "loose" or "unclear", ...]}},
     "open images": {"accept": [...], "reject": {...}, "different place": [files]}}

A copy of a photo in use is never taken. A training photo that looks like a test
photo, or a check photo that looks like a training photo, stops the build until
"different place" says that somebody looked at the pair.

What each source may teach:
  dresden      people only. Hats and vests on them are not labelled, so they are
               "don't know", never background. CC BY-SA 4.0.
  simuletic    hard hats only, also carried ones. Made by a computer. Its "vest" may
               be a hi-vis jacket with strips, which is not a vest here, so vests
               are "don't know". So are people: only those with head and torso in
               view are labelled. "no_hardhat" marks a head, never an object.
               CC BY-NC 4.0.
  open images  only a check, never training: accepted photos hold no hard hat and
               no safety vest, so every such box on them is a mistake. CC BY 2.0
               per photo, rights not yet checked one by one.
A carried hat is a hard hat (the object); who wears it is decided by the app.
"""
import argparse
import csv
import json
import re
import struct
import sys
import urllib.request
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from paths import STORE as DOWNLOADS
from prepare_public import Writer, yolo_boxes

STORE = DOWNLOADS / "ppe_datasets/expansion"
PLAN, REVIEW, OUT = Path("data/expansion_plan.csv"), Path("data/expansion_review.json"), Path("data_expansion")
SCREEN = Path("data_ppe_check/expansion_screen.json")
COLUMNS = ["source", "file", "place", "split", "why", "people", "bytes", "offset", "crc32", "url", "page", "licence", "credit", "labels"]
DRESDEN = "https://zenodo.org/records/14884208/files/person_detection_construction_sites_dataset.zip?download=1"
DRESDEN_CREDIT = "V. Waurich, J. Taesch, G. Siedel, F. Wolny: Person Detection on Construction Sites, v2, 2025, doi:10.5281/zenodo.14884208"
SIMULETIC = "https://huggingface.co/datasets/Simuletic/cctv-ppe-compliance-detection-dataset/resolve/4113dc3b0636f49879fcba53841bbcff5d51d6bc/"
OPEN_IMAGES = "https://open-images-dataset.s3.amazonaws.com/validation/"
CROWD, PER_VIDEO = 3, 5  # Dresden: also up to 5 frames per video with 3 or more people
LOOK = 0.5  # all 114 test photos found by eye to share a scene with training reach this similarity; 0.6 would miss 8 of them
TESTS = ("data_ext/test.json", "data/val_gold.json", "data_pub/chv_test.json", "data_tests/sh17_val.json", "data_pub/hfppe_test.json", "data_scene/eval_valid.json")
LABELED = {"dresden": ["person"], "simuletic": ["hard hat"], "open images": ["hard hat", "safety vest"]}


# ------------------------------------------------------------------- network
def get(url, first=None, last=None):
    """Bytes of a file, or only bytes first..last of it."""
    headers = {"User-Agent": "dataset-check"} | ({"Range": f"bytes={first}-{last}"} if first is not None else {})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as answer:
                if first is not None and answer.status != 206:
                    raise SystemExit("the server sent the whole file instead of a part")
                return answer.read()
        except OSError:
            if attempt == 2:
                raise


def size_of(url):
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "dataset-check"}), timeout=60) as answer:
        return int(answer.headers["Content-Length"])


# ------------------------------------------------- one member of a remote ZIP
def zip_directory(read, size):
    """{name: (offset, packed bytes, method, CRC32)} from the end of a ZIP; read(first, last) gives bytes."""
    tail = read(max(0, size - 4_000_000), size - 1)
    end = tail.rfind(b"PK\5\6")
    if end < 0:
        raise SystemExit("not a ZIP")
    length, start = struct.unpack("<II", tail[end + 12:end + 20])
    if start == 0xFFFFFFFF:  # ZIP64: the real numbers are in a record before the end
        record = tail.rfind(b"PK\6\6")
        length, start = struct.unpack("<QQ", tail[record + 40:record + 56])
    here = start - (size - len(tail))
    block = tail[here:here + length] if here >= 0 else read(start, start + length - 1)
    members, at = {}, 0
    while block[at:at + 4] == b"PK\1\2":
        method, crc, packed, unpacked, n, extra, comment = struct.unpack("<H4xIIIHHH", block[at + 10:at + 34])
        offset = struct.unpack("<I", block[at + 42:at + 46])[0]
        more, k = block[at + 46 + n:at + 46 + n + extra], 0
        while k + 4 <= len(more):
            kind, long = struct.unpack("<HH", more[k:k + 4])
            if kind == 1:
                values = iter(struct.unpack(f"<{long // 8}Q", more[k + 4:k + 4 + long // 8 * 8]))
                unpacked = next(values) if unpacked == 0xFFFFFFFF else unpacked
                packed = next(values) if packed == 0xFFFFFFFF else packed
                offset = next(values) if offset == 0xFFFFFFFF else offset
            k += 4 + long
        members[block[at + 46:at + 46 + n].decode()] = (offset, packed, method, crc)
        at += 46 + n + extra + comment
    return members


def unpack(raw, packed, crc):
    """The file whose local ZIP header starts raw, checked against its CRC32."""
    if raw[:4] != b"PK\3\4":
        raise ValueError("no ZIP member here")
    method, (n, extra) = struct.unpack("<H", raw[8:10])[0], struct.unpack("<HH", raw[26:30])
    data = raw[30 + n + extra:30 + n + extra + packed]
    data = zlib.decompress(data, -15) if method == 8 else data
    if zlib.crc32(data) != crc:
        raise ValueError("damaged file: wrong CRC32")
    return data


# ---------------------------------------------------------------------- plan
def spaced(items, count):
    """Up to count items, evenly spread."""
    return items if len(items) <= count else [items[round(k)] for k in np.linspace(0, len(items) - 1, count)]


def choose_dresden(listed, people):
    """{frame: reason}: the listed priority 1 frames, and spaced frames with a group of people."""
    chosen = {Path(r["image_path"]).stem: r["review_focus"] for r in listed if r["priority"] == "1"}
    videos = defaultdict(list)
    for frame, count in people.items():
        if count >= CROWD:
            videos[frame.rsplit("_", 1)[0]].append(frame)
    for frames in videos.values():
        for frame in spaced(sorted(frames, key=lambda f: int(f.rsplit("_", 1)[1])), PER_VIDEO):
            chosen.setdefault(frame, "3 or more people")
    return {f: why for f, why in chosen.items() if people[f]}  # frames without any box are left out


def video_place(frame):
    """Left and right camera of one recording are one place. Two recordings may still show the same site."""
    return re.sub(r"_[LR]$", "", frame.rsplit("_", 1)[0])


def plan(lists):
    read_csv = lambda name: list(csv.DictReader(open(Path(lists) / name, encoding="utf-8-sig")))
    rows = []
    members = zip_directory(lambda a, b: get(DRESDEN, a, b), size_of(DRESDEN))
    texts = {n: m for n, m in members.items() if n.startswith("labels/") and n.endswith(".txt")}
    first = min(m[0] for m in texts.values())
    block = get(DRESDEN, first, max(m[0] + m[1] for m in texts.values()) + 1000)
    labels = {Path(n).stem: unpack(block[m[0] - first:], m[1], m[3]).decode().split("\n") for n, m in texts.items()}
    labels = {f: [line.strip() for line in lines if line.strip()] for f, lines in labels.items()}
    images = {Path(n).stem: (n, m) for n, m in members.items() if n.startswith("images/") and not n.endswith("/")}
    for frame, why in choose_dresden(read_csv("dresden_frame_pairs.csv"), {f: len(lines) for f, lines in labels.items()}).items():
        name, m = images[frame]
        rows.append({"source": "dresden", "file": Path(name).name, "place": video_place(frame), "split": "train", "why": why, "people": len(labels[frame]),
                     "bytes": m[1], "offset": m[0], "crc32": m[3], "url": DRESDEN, "page": "https://zenodo.org/records/14884208", "licence": "CC BY-SA 4.0", "credit": DRESDEN_CREDIT,
                     "labels": ";".join(labels[frame])})
    names, boxes = {}, defaultdict(list)
    for split in ("train", "val"):
        coco = json.loads(get(SIMULETIC + f"annotations/instances_{split}.json"))
        kinds, files = {c["id"]: c["name"] for c in coco["categories"]}, {i["id"]: i["file_name"] for i in coco["images"]}
        sizes = {i["file_name"]: (i["width"], i["height"]) for i in coco["images"]}
        names |= {f: (split, sizes[f]) for f in files.values()}
        for a in coco["annotations"]:  # by name: the class numbers of its two label formats differ
            boxes[files[a["image_id"]]].append([kinds[a["category_id"]], *a["bbox"]])
    wanted = [f for f in names if any(b[0] == "hardhat_wrong" for b in boxes[f])]
    found = [(r["id_remove_oi_prefix"].removeprefix("oi_"), r) for r in read_csv("open_images_candidates.csv")]
    with ThreadPoolExecutor(8) as pool:
        simuletic_bytes = list(pool.map(lambda f: size_of(SIMULETIC + f"images/{names[f][0]}/{f}"), wanted))
        open_bytes = list(pool.map(lambda x: size_of(OPEN_IMAGES + x[0] + ".jpg"), found))
    for f, size in zip(wanted, simuletic_bytes):
        rows.append({"source": "simuletic", "file": f, "place": f, "split": "train" if names[f][0] == "train" else "check", "why": "hard hat not worn right",
                     "people": sum(b[0] == "person" for b in boxes[f]), "bytes": size, "url": SIMULETIC + f"images/{names[f][0]}/{f}", "page": SIMULETIC.split("/resolve")[0],
                     "licence": "CC BY-NC 4.0", "credit": "Simuletic, 2026", "labels": json.dumps(boxes[f])})
    for (key, r), size in zip(found, open_bytes):
        rows.append({"source": "open images", "file": key + ".jpg", "place": key, "split": "check", "why": r["review_focus"], "bytes": size, "url": OPEN_IMAGES + key + ".jpg",
                     "page": r["photo_source"], "licence": "CC BY 2.0 (listed, not checked)", "credit": "see page"})
    with open(PLAN, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for source in LABELED:
        mine = [r for r in rows if r["source"] == source]
        print(f"{source}: {len(mine)} photos, {sum(r['bytes'] for r in mine) / 1e6:.0f} MB, {len({r['place'] for r in mine})} places, people per photo {dict(sorted(Counter(r.get('people') for r in mine).items(), key=str))}")


# --------------------------------------------------------------------- fetch
def planned():
    return list(csv.DictReader(open(PLAN, encoding="utf-8")))


def stored(row):
    return STORE / row["source"].replace(" ", "_") / row["file"]


def fetch():
    """Every planned photo that is not there yet. A photo is saved only when complete."""
    def one(row):
        target = stored(row)
        if target.exists():
            return 0
        if row["offset"]:
            data = unpack(get(row["url"], int(row["offset"]), int(row["offset"]) + int(row["bytes"]) + 1000), int(row["bytes"]), int(row["crc32"]))
        else:
            data = get(row["url"])
            if len(data) != int(row["bytes"]):
                raise SystemExit(f"{row['file']}: size changed at the source")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.with_suffix(".part").write_bytes(data)
        target.with_suffix(".part").replace(target)
        return len(data)
    with ThreadPoolExecutor(4) as pool:
        print(f"{sum(pool.map(one, planned())) / 1e6:.0f} MB fetched to {STORE}")


# -------------------------------------------------------------------- screen
def screen():
    """For each new photo: copies of photos in use, the closest training photo, the closest test photo and the closest other new place."""
    import cv2
    sys.path.insert(0, "analysis")
    import scene_manifest as sm
    rows, net = planned(), sm.network()
    photo = lambda r: cv2.imdecode(np.fromfile(stored(r), np.uint8), cv2.IMREAD_COLOR)
    parts = [sm.describe(net, [photo(r) for r in rows[k:k + 8]]) for k in range(0, len(rows), 8)]
    small = np.concatenate([p[1] for p in parts])
    names, old, old_small, new = sm.load(np.concatenate([p[0] for p in parts]))
    tests = {i["file_name"] for f in TESTS for i in json.loads(Path(f).read_text(encoding="utf-8"))["images"]}
    is_test = np.array([n in tests for n in names])
    both, grey, result = np.concatenate([new, old]), np.concatenate([small, old_small]), {}
    in_use, places = list(range(len(rows), len(both))), np.array([r["source"] + r["place"] for r in rows])
    for source in LABELED:
        chosen = [k for k, r in enumerate(rows) if r["source"] == source]
        if not chosen:
            continue
        close, same = sm.alike(both, chosen, in_use), sm.same_picture(grey, chosen, in_use)
        among = sm.alike(both, chosen, list(range(len(rows))))
        best = lambda values, labels: [labels[int(np.argmax(values))], round(float(np.max(values)), 3)]
        for i, k in enumerate(chosen):
            result[f"{source}/{rows[k]['file']}"] = {
                "copy of": [names[j] for j in np.flatnonzero((same[i] >= sm.COPY) & (close[i] >= sm.LOOSE))],
                "closest training photo": best(np.where(is_test, -1, close[i]), names), "closest test photo": best(np.where(is_test, close[i], -1), names),
                "closest other new place": best(np.where(places == places[k], -1, among[i]), [r["file"] for r in rows])}
        mine = [result[f"{source}/{rows[k]['file']}"] for k in chosen]
        print(source, len(chosen), "photos, copies:", sum(bool(r["copy of"]) for r in mine), "| like a test photo:", sum(r["closest test photo"][1] >= LOOK for r in mine))
    SCREEN.write_text(json.dumps(result, indent=1), encoding="utf-8")


# --------------------------------------------------------------------- build
def boxes_for(row, status, width, height):
    """Our boxes of one accepted photo. status: what was seen for each hat that is not worn right."""
    if row["source"] == "dresden":  # one recording uses class 1; its only class name is person
        return yolo_boxes(row["labels"].replace(";", "\n"), width, height, {"0": "person", "1": "person"})
    if row["source"] == "open images":
        return []
    out, status = [], iter(status)
    for kind, x, y, w, h in json.loads(row["labels"]):
        if kind in ("hardhat", "hardhat_wrong"):
            unclear = kind == "hardhat_wrong" and next(status) == "unclear"
            out.append(("ignore:hard hat" if unclear else "hard hat", [x, y, w, h]))
    return out


def build():
    review, screened = json.loads(REVIEW.read_text(encoding="utf-8")), json.loads(SCREEN.read_text(encoding="utf-8"))
    writers, count, used = {s: Writer(STORE / "out", "exp_" + s.replace(" ", "")) for s in LABELED}, Counter(), {}
    for row in planned():
        source, name = row["source"], row["file"]
        mine = review.get(source, {})
        if name in mine.get("reject", {}):
            count[source, "rejected"] += 1
            continue
        if name not in mine.get("accept", []):
            count[source, "not reviewed"] += 1
            continue
        if screened[f"{source}/{name}"]["copy of"]:
            count[source, "copy of a photo in use"] += 1
            continue
        status = mine.get("hats", {}).get(name, [])
        if source == "simuletic" and len(status) != sum(b[0] == "hardhat_wrong" for b in json.loads(row["labels"])):
            raise SystemExit(f"{name}: say for each hat whether it is carried, worn, loose or unclear")
        split = "check" if row["place"] in mine.get("check places", []) else row["split"]
        other, likeness = screened[f"{source}/{name}"]["closest training photo" if split == "check" else "closest test photo"]
        if likeness >= LOOK and name not in mine.get("different place", []):
            raise SystemExit(f"{name} looks like {other} ({likeness}): look at both, then add it to \"different place\" or \"reject\"")
        writers[source].add(split, name, stored(row).read_bytes(), lambda w, h, r=row, s=status: boxes_for(r, s, w, h), LABELED[source],
                            scene=row["place"], licence=row["licence"], credit=row["credit"], page=row["page"], hats=status)
        used.setdefault(source, set()).add((split, row["place"]))
        count[source, split] += 1
    for source, places in used.items():
        if both := {p for s, p in places if s == "train"} & {p for s, p in places if s == "check"}:
            raise SystemExit(f"{source}: places in training and in the check: {sorted(both)[:3]}")
        writers[source].save(OUT)
    for (source, what), n in sorted(count.items()):
        print(f"{source}: {what} {n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("plan", "fetch", "screen", "build"))
    parser.add_argument("lists", nargs="?", help="folder with the candidate lists (plan)")
    args = parser.parse_args()
    if args.step == "plan":
        if not args.lists:
            parser.error("plan needs the folder with the candidate lists")
        plan(args.lists)
    else:
        {"fetch": fetch, "screen": screen, "build": build}[args.step]()


if __name__ == "__main__":
    main()
