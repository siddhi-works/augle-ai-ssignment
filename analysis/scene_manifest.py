"""Scenes and copies over every training source, for a split without shared scenes.

    python analysis/scene_manifest.py features   vectors and thumbnails (kept in data_ppe_check/)
    python analysis/scene_manifest.py links      copies, scene groups and the closest pairs
    python analysis/scene_manifest.py build      data_scene/: labels and split of the experiment, and data/scene_split_v2.json
    python analysis/scene_manifest.py simulate   what the two sampling rules would draw

Two photos are compared by the features of a pretrained image network (the
ResNet-18 inside T2), also mirrored, and copies by a small grey thumbnail in all 8
flips and quarter turns. That is only a hint: plain backgrounds look alike too.
Judged by eye (data/scene_review.json): every evaluation photo, where a shared or
doubtful one is left out, and every group larger than the cap, the only groups
whose weight the cap changes.
"""
import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import STORE  # noqa: E402
from ppe_reliance import TEACHER_FOLDER  # noqa: E402

PHOTOS = STORE / "ppe_datasets/images"
ATHARION = STORE / "atharion-v1.0-public.zip"
STORE, LINKS = Path("data_ppe_check/scenes"), Path("data_ppe_check/scene_links.json")
REVIEW, MANIFEST, FOLDER = Path("data/scene_review.json"), Path("data/scene_split_v2.json"), Path("data_scene")
SCENE, COPY, LOOSE = 0.5, 0.95, 0.5  # SCENE: least average similarity inside a group (single links chained plain backgrounds together)
CAP = 10
VIEWS = 2  # features: the photo and its mirror image (SH17, stock photos, only as it is)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def names_of():
    """Every photo that could be trained on or tested with, by source."""
    files = ("data_mix/annotations.json", "data_ext/test.json", "data/val_gold.json", "data_pub/chv_test.json", "data_tests/sh17_val.json",
             "data_pub/hfppe_test.json")
    return sorted({i["file_name"] for f in files for i in read(f)["images"]})


def photo(name):
    for folder in (Path("data/images"), PHOTOS):
        if (folder / name).exists():
            return cv2.imdecode(np.fromfile(folder / name, np.uint8), cv2.IMREAD_COLOR)
    raise FileNotFoundError(name)


def network():
    from transformers import RTDetrForObjectDetection
    torch.set_num_threads(6)  # more is not faster here
    return RTDetrForObjectDetection.from_pretrained(TEACHER_FOLDER.parents[1] / "runs_teacher2" / "best").eval().model.backbone


def describe(net, photos, views=VIEWS):
    """(vectors per view, 32 px grey thumbnails) of a few photos."""
    images = [cv2.resize(i, (256, 256), interpolation=cv2.INTER_AREA) for i in photos]
    small = [cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA) for i in images]
    batch = np.stack([cv2.cvtColor(i, cv2.COLOR_BGR2RGB) for i in images])
    rows = np.zeros((len(images), VIEWS, 2048), np.float16)
    for v in range(views):
        x = torch.from_numpy(batch[:, :, ::-1].copy() if v else batch).permute(0, 3, 1, 2).float() / 255
        with torch.inference_mode():
            last = net(x, torch.ones(len(x), 256, 256, dtype=torch.long))[-1]
        last = last[0] if isinstance(last, tuple) else last
        rows[:, v] = torch.nn.functional.adaptive_avg_pool2d(last, 2).flatten(1).numpy()
    return rows, np.stack(small)


def features():
    """Vectors and thumbnails, saved in parts so that a stop loses little."""
    net = network()
    STORE.mkdir(parents=True, exist_ok=True)
    names = names_of()
    for part in range(0, len(names), 400):
        target = STORE / f"part_{part:05d}.npz"
        if target.exists():
            continue
        chosen, vectors, small = names[part:part + 400], [], []
        views = 1 if chosen[0].startswith("sh17") else VIEWS
        for first in range(0, len(chosen), 8):
            rows, grey = describe(net, [photo(n) for n in chosen[first:first + 8]], views)
            vectors.append(rows)
            small.append(grey)
        np.savez(target.with_suffix(".tmp.npz"), names=chosen, vectors=np.concatenate(vectors), small=np.concatenate(small))
        target.with_suffix(".tmp.npz").replace(target)
        print(part + len(chosen), "of", len(names), flush=True)


def load(new=None):
    """(names, vectors per view, grey thumbnails) of all parts; with vectors of new photos also those, on the same scale."""
    parts = [np.load(f) for f in sorted(STORE.glob("part_*.npz"))]
    names = [n for p in parts for n in p["names"].tolist()]
    if names != names_of():
        raise SystemExit("features are missing or old: run the features step")
    vectors = np.concatenate([p["vectors"] for p in parts]).astype(np.float32)
    middle, small = vectors[:, 0].mean(0), np.concatenate([p["small"] for p in parts])

    def scaled(vectors):
        for v in range(VIEWS):
            there = np.abs(vectors[:, v]).sum(1) > 0
            vectors[there, v] -= middle
            vectors[there, v] /= np.linalg.norm(vectors[there, v], axis=1, keepdims=True)
        return vectors
    return (names, scaled(vectors), small) if new is None else (names, scaled(vectors), small, scaled(new.astype(np.float32)))


def alike(vectors, rows, columns):
    """Feature similarity of photos `rows` with photos `columns`; a mirror image counts as the same view."""
    return np.max([vectors[rows, v] @ vectors[columns, 0].T for v in range(VIEWS)], axis=0)


def same_picture(small, rows, columns):
    """Correlation of two grey thumbnails, best of the 8 flips and quarter turns."""
    flat = lambda x: (lambda y: (y - y.mean(1, keepdims=True)) / (y.std(1, keepdims=True) + 1e-6) / np.sqrt(y.shape[1]))(x.reshape(len(x), -1).astype(np.float32))
    fixed, best = flat(small[columns]).T, None
    for k in range(8):
        views = small[rows][:, :, ::-1] if k >= 4 else small[rows]
        value = flat(np.ascontiguousarray(np.rot90(views, k % 4, axes=(1, 2)))) @ fixed
        best = value if best is None else np.maximum(best, value)
    return best


def original_of(name, sources):
    """The original file name when the source says two files come from one photo (Roboflow's "name.rf.hash")."""
    source = sources.get(name, "")
    return source.split(".rf.")[0] if ".rf." in source else name


def joined(count, pairs):
    """Group number per item, for items connected by pairs."""
    parent = list(range(count))

    def top(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in pairs:
        parent[max(top(a), top(b))] = min(top(a), top(b))
    return [top(i) for i in range(count)]


def grouped(table):
    """Group number per photo: groups grow while the average similarity between them is SCENE or more."""
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(table) < 2:
        return [0] * len(table)
    apart = np.clip(1 - np.maximum(table, table.T), 0, 2)
    return fcluster(linkage(apart[np.triu_indices(len(table), 1)].astype(np.float64), "average"), 1 - SCENE, "distance").tolist()


def with_copies(left_out, original):
    """Also leave out the other copies of a photo that is left out, so that none takes its place."""
    why = {original[n]: reason for n, reason in left_out.items() if n in original}
    return {n: why[key] for n, key in original.items() if key in why} | left_out


def atharion_originals():
    """Our file name -> the name inside the Atharion package, matched by content."""
    ours = {hashlib.md5(p.read_bytes()).hexdigest(): p.name for p in Path("data/images").glob("ath_*")}
    with zipfile.ZipFile(ATHARION) as z:
        return {ours[key]: n.rsplit("/", 1)[1] for n in z.namelist() if "/images/" in n and not n.endswith("/")
                and (key := hashlib.md5(z.read(n)).hexdigest()) in ours}


def links():
    """Copies, scene groups and, for every evaluation photo, the closest photos that could be trained on."""
    names, vectors, small = load()
    images = {i["file_name"]: i for i in read("data_mix/annotations.json")["images"]}
    valid = set(read("data_mix/val_files.json"))
    originals = {n: v["author"].split(":", 1)[1] for n, v in images.items() if v["dataset"] == "hfppe"} | atharion_originals()
    trained = [k for k, n in enumerate(names) if n in images and n not in valid]
    evaluated = [k for k, n in enumerate(names) if k not in set(trained)]
    same_name, copies = {}, []
    for k in trained:
        same_name.setdefault(original_of(names[k], originals), []).append(k)
    copies += [(g[0], k) for g in same_name.values() for k in g[1:]]
    by_name = len(copies)
    for first in range(0, len(trained), 500):  # in blocks: the whole table would need 4 GB
        rows = trained[first:first + 500]
        picture = same_picture(small, rows, trained)
        for i, j in zip(*np.nonzero(picture >= COPY)):
            a, b = rows[i], trained[j]
            if a < b and alike(vectors, [a], [b])[0, 0] >= LOOSE:
                copies.append((a, b))
    copy = joined(len(names), copies)
    scene, over = {}, {}  # scenes are searched inside one source: the shares of the sources are fixed
    for source in ("own", "atharion", "chv", "sh17", "hfppe"):
        mine = [k for k in trained if images[names[k]]["dataset"] == source]
        first = list({copy[k]: k for k in reversed(mine)}.values())
        groups = {}
        for k, g in zip(first, grouped(alike(vectors, first, first))):
            groups.setdefault(g, []).append(k)
        head = {copy[k]: names[min(g)] for g in groups.values() for k in g}
        scene |= {k: head[copy[k]] for k in mine}
        over |= {names[min(g)]: [names[k] for k in sorted(g)] for g in groups.values() if len(g) > CAP}
        print(source, "photos", len(mine), "originals", len(first), "groups", len(groups), "largest", sorted(map(len, groups.values()), reverse=True)[:8], flush=True)
    table = alike(vectors, evaluated, trained)
    pictures = same_picture(small, evaluated, trained)
    nearest = {}
    for i, k in enumerate(evaluated):
        order, seen = np.argsort(-np.maximum(table[i], pictures[i] * (pictures[i] >= COPY))), set()
        rows = nearest.setdefault(names[k], [])
        for j in order[:200]:
            if copy[trained[j]] not in seen:  # three different originals, not three copies of one
                seen.add(copy[trained[j]])
                rows.append([names[trained[j]], round(float(table[i, j]), 3), round(float(pictures[i, j]), 3)])
            if len(rows) == 3:
                break
    result = {"limits": {"same scene, feature similarity": SCENE, "copy, thumbnail correlation": COPY, "copy, least feature similarity": LOOSE},
              "copies by file name": by_name, "originals": {n: originals[n] for n in sorted(originals)},
              "copy": {names[k]: names[copy[k]] for k in trained}, "scene": {names[k]: scene[k] for k in trained}, "groups over the cap": over, "nearest": nearest}
    LINKS.write_text(json.dumps(result), encoding="utf-8")


def places(link, review):
    """Scene per training photo. A group over the cap counts as one place only if it was judged so."""
    place = {n: title for title, seeds in review["places"].items() for n in seeds}
    scene = dict(link["scene"])
    for head, members in link["groups over the cap"].items():
        named = {place[n] for n in members if n in place}
        if head in review["not one place"] and not named:
            named = {None}
        if len(named) != 1:
            raise SystemExit(f"{REVIEW}: say whether the group of {head} ({len(members)} photos) is one place")
        title = named.pop()
        scene |= {n: title or link["copy"][n] for n, s in link["scene"].items() if s == head}
    return scene


def three_classes(image):
    return len(image.get("labeled", ("person", "hard hat", "safety vest"))) == 3


def build():
    """Labels and split of the experiment. Nothing that exists is changed; everything goes to data_scene/."""
    coco, link, review = read("data_mix/annotations.json"), read(LINKS), read(REVIEW)
    valid = set(read("data_mix/val_files.json"))
    held = {"valid": read("data_eval_v1/atharion_valid.json"), "holdout": read("data_pub/chv_test.json")}
    kept, left_out = {}, {}
    for title, labels in held.items():
        doubt = {n: why for why in ("shared", "unsure") for n in review[title][why]}
        if unknown := set(doubt) - {i["file_name"] for i in labels["images"]}:
            raise SystemExit(f"{REVIEW} names photos that are not in {title}: {sorted(unknown)[:3]}")
        kept[title] = [i["file_name"] for i in labels["images"] if i["file_name"] not in doubt]
        left_out[title] = doubt
    names, vectors, small = load()
    at = {n: k for k, n in enumerate(names)}
    trained = [i for i in coco["images"] if i["file_name"] not in valid]
    columns, rows = [at[i["file_name"]] for i in trained], [at[n] for n in kept["valid"] + kept["holdout"]]
    close = ((alike(vectors, rows, columns) >= LOOSE) & (same_picture(small, rows, columns) >= COPY)).any(0)
    quarantined = {i["file_name"]: "copy of an evaluation photo" for i, c in zip(trained, close) if c}
    quarantined |= {i["file_name"]: "copies an Atharion test photo" for i in trained if i.get("test_copy")}
    quarantined |= review.get("training photos of test pictures", {})  # found by keypoints: padding or a crop hides them from the two tests above
    quarantined = with_copies(quarantined, link["copy"])
    boxes = Counter(a["image_id"] for a in coco["annotations"] if not a.get("ignore"))
    best = {}  # one photo per original: all three classes labelled, then the most boxes, then the most pixels
    for i in trained:
        if i["file_name"] not in quarantined:
            rank = (three_classes(i), boxes[i["id"]], i["width"] * i["height"])
            key = link["copy"][i["file_name"]]
            if key not in best or rank > best[key][0]:
                best[key] = (rank, i)
    chosen = {i["file_name"] for _, i in best.values()}
    copies = {i["file_name"]: best[link["copy"][i["file_name"]]][1]["file_name"] for i in trained if i["file_name"] not in chosen and i["file_name"] not in quarantined}
    where = places(link, review)
    images = [{**i, "scene": where[i["file_name"]]} if i["file_name"] in chosen else i for i in coco["images"] if i["file_name"] in chosen or i["file_name"] in set(kept["valid"])]
    ids = {i["id"] for i in images}
    FOLDER.mkdir(exist_ok=True)
    write = lambda path, data, **kw: Path(path).write_text(json.dumps(data, **kw), encoding="utf-8")
    write(FOLDER / "annotations.json", {**coco, "images": images, "annotations": [a for a in coco["annotations"] if a["image_id"] in ids]})
    write(FOLDER / "val_files.json", sorted(kept["valid"]))
    for title, labels in held.items():
        rows = [at[n] for n in kept[title]]
        scene = {n: str(s) for n, s in zip(kept[title], grouped(alike(vectors, rows, rows)))}
        some = [{**i, "scene": scene[i["file_name"]]} for i in labels["images"] if i["file_name"] in scene]
        inside = {i["id"] for i in some}
        write(FOLDER / f"eval_{title}.json", {**labels, "images": some, "annotations": [a for a in labels["annotations"] if a["image_id"] in inside]})
        print(title, len(some), "photos,", len(set(scene.values())), "scenes,", sum(a["category_id"] == 1 and a["image_id"] in inside for a in labels["annotations"]), "people; left out", dict(Counter(left_out[title].values())))
    groups = {}
    for i in images:
        if "scene" in i:
            groups.setdefault(i["scene"], []).append(i["file_name"])
    source = {i["file_name"]: i["dataset"] for i in coco["images"]}
    write(MANIFEST, {"version": 2, "limits": link["limits"], "made from": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ("data_mix/annotations.json", "data_mix/val_files.json", REVIEW.as_posix())},
                     "valid": kept["valid"], "holdout": kept["holdout"], "evaluation photos left out": left_out, "training photos left out": quarantined,
                     "copies left out (copy: kept photo)": copies, "scenes with more than one photo": {k: v for k, v in groups.items() if len(v) > 1}}, indent=1)
    for title, group in (("before", trained), ("kept", [i for i in trained if i["file_name"] in chosen])):
        print(title, dict(Counter(i["dataset"] for i in group)))
    print("left out as copies of test photos", Counter(source[n] for n in quarantined), "copies", Counter(source[n] for n in copies))


def simulate():
    """What each arm would draw. Expected values over 100 epochs of 1,253 photos; the three
    other photos of a mosaic follow the same chances, pasted people come from my own photos in both."""
    sys.path.insert(0, "experiments")
    from round2 import MIX
    from train import mix_weights, parse_mix
    from worker_check import centre
    coco, valid, result = read(FOLDER / "annotations.json"), set(read(FOLDER / "val_files.json")), {}
    images = [i for i in coco["images"] if i["file_name"] not in valid]
    labels = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        if not a.get("ignore"):
            labels.setdefault(a["image_id"], []).append((a["category_id"], [x, y, x + w, y + h]))
    rows = []
    for i in images:
        mine, longest = labels.get(i["id"], []), max(i["width"], i["height"])
        people = [b for c, b in mine if c == 1]
        low = any(c == 2 and any(p[0] <= centre(b)[0] <= p[2] and p[1] + 0.4 * (p[3] - p[1]) <= centre(b)[1] <= p[3] for p in people)
                  and not any(p[0] <= centre(b)[0] <= p[2] and p[1] - 0.05 * (p[3] - p[1]) <= centre(b)[1] < p[1] + 0.4 * (p[3] - p[1]) for p in people) for c, b in mine)
        tall = [(b[3] - b[1]) / longest for b in people]
        wide = [(b[2] - b[0]) > (b[3] - b[1]) for b in people]  # lying, bending or cut off: an unusual shape
        rows.append([sum(c == k for c, _ in mine) for k in (1, 2, 3)] + [sum(h < 0.3 for h in tall), sum(0.3 <= h < 0.6 for h in tall), sum(h >= 0.6 for h in tall), sum(wide), low])
    table = np.array(rows, float)
    titles = ("people", "hard hats", "vests", "people under 30% of the photo", "people 30 to 60%", "people over 60%", "people wider than tall", "photos with a hat low on a person")
    draws = 100 * 1253
    for arm, cap in (("control", 0), ("capped", 10)):
        chance = mix_weights(images, parse_mix(MIX), cap)
        scenes, source = Counter(), Counter()
        for i, c in zip(images, chance):
            scenes[i["dataset"], i["scene"]] += c
            source[i["dataset"]] += c
        rng = np.random.default_rng(42)
        drawn = np.bincount(rng.choice(len(images), draws, p=chance), minlength=len(images))
        result[arm] = {"share per dataset": {k: round(v, 4) for k, v in source.items()},
                       "largest scenes, share of all draws": [[d, s, round(v, 4)] for (d, s), v in scenes.most_common(5)],
                       "scenes that count (1 / sum of squared shares)": round(1 / sum(v * v for v in scenes.values())),
                       "per 1000 draws": {t: round(float(v), 1) for t, v in zip(titles, 1000 * chance @ table)},
                       "photos never drawn in 100 epochs": int((drawn == 0).sum()), "most draws of one photo": int(drawn.max()),
                       "most draws, by dataset": {d: int(max(n for n, i in zip(drawn, images) if i["dataset"] == d)) for d in source}}
        print(arm, json.dumps(result[arm], indent=1))
    Path("outputs/scene_sampler.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("features", "links", "build", "simulate"))
    {"features": features, "links": links, "build": build, "simulate": simulate}[parser.parse_args().step]()


if __name__ == "__main__":
    main()
