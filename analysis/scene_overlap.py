"""Do the Atharion test and validation photos show scenes that are also in training?

    python analysis/scene_overlap.py features    one vector per photo (kept in data_ppe_check/)
    python analysis/scene_overlap.py pairs [--sheet FOLDER]

A near-copy check compares pixels and misses another photo of the same person in
the same place. Here photos are compared by the features of a pretrained image
network (the ResNet-18 inside T2). High similarity is a hint, not a verdict: it
misses turned photos and pairs up plain backgrounds. The test photos were
therefore judged by eye (data/atharion_test_scenes.json).
"""
import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from label_check import PACKAGE  # noqa: E402
from ppe_reliance import TEACHER_FOLDER  # noqa: E402

OUT = Path("data_ppe_check/atharion_features.npz")
SAME_SCENE = 0.75  # by eye, 60 of 60 photos in the largest group at this value were one man on one roof


def photos():
    """Atharion file name -> train, valid or test; CHV and SH17 are training too."""
    mix, valid = json.loads(Path("data_mix/annotations.json").read_text(encoding="utf-8")), set(json.loads(Path("data_mix/val_files.json").read_text()))
    out = {i["file_name"]: "valid" if i["file_name"] in valid else "train" for i in mix["images"] if i["dataset"] in ("atharion", "chv")}
    out.update({i["file_name"]: "test" for i in json.loads(Path("data_ext/test.json").read_text(encoding="utf-8"))["images"]})
    return out


def features():
    from transformers import RTDetrForObjectDetection
    net = RTDetrForObjectDetection.from_pretrained(TEACHER_FOLDER.parents[1] / "runs_teacher2" / "best").eval().model.backbone
    names, vectors, batch = sorted(photos()), [], []
    with zipfile.ZipFile(PACKAGE) as z, torch.no_grad():
        for k, name in enumerate(names):
            local = Path("data/images") / name
            data = local.read_bytes() if local.exists() else z.read(f"project/data/images/{name}")
            image = cv2.cvtColor(cv2.resize(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            batch.append(torch.from_numpy(image).permute(2, 0, 1).float() / 255)
            if len(batch) == 16 or k == len(names) - 1:
                x = torch.stack(batch)
                last = net(x, torch.ones(len(x), 256, 256, dtype=torch.long))[-1]
                last = last[0] if isinstance(last, tuple) else last
                # a 2 x 2 grid keeps a little of the layout; the plain mean alone mixes up similar places
                vectors.append(torch.nn.functional.adaptive_avg_pool2d(last, 2).flatten(1).numpy())
                batch = []
    OUT.parent.mkdir(exist_ok=True)
    np.savez(OUT, names=names, vectors=np.concatenate(vectors))
    print(len(names), "photos")


def similarity():
    data = np.load(OUT)
    names, v = data["names"].tolist(), data["vectors"].astype(np.float32)
    v = v - v.mean(0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return names, v @ v.T


def groups(close):
    """Connected photos -> group number."""
    group = -np.ones(len(close), int)
    for start in range(len(close)):
        if group[start] < 0:
            stack, group[start] = [start], start
            while stack:
                for j in np.flatnonzero(close[stack.pop()] & (group < 0)):
                    group[j] = start
                    stack.append(j)
    return group


def pairs(sheet, bands=((0.9, 1.01), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7))):
    names, s = similarity()
    where = photos()
    split = np.array([where[n] for n in names])
    ath = np.array([n.startswith("ath") for n in names])
    np.fill_diagonal(s, -1)
    train, result = np.flatnonzero((split == "train")), {}
    for part in ("valid", "test"):
        rows = np.flatnonzero(split == part)
        best = s[np.ix_(rows, train)].max(1)
        result[part] = {"photos": len(rows), "closest training photo at least": {str(t): int((best >= t).sum()) for t in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7)}}
        g = Counter(groups(s[np.ix_(rows, rows)] >= SAME_SCENE).tolist())
        result[part]["scene groups inside"] = {"groups": len(g), "largest": sorted(g.values(), reverse=True)[:6]}
    result["test photos close to validation"] = int((s[np.ix_(split == "test", (split == "valid") & ath)].max(1) >= SAME_SCENE).sum())
    print(json.dumps(result, indent=1))
    if sheet:
        rng, tiles = np.random.default_rng(3), []
        rows = np.flatnonzero(split != "train")
        near = train[s[np.ix_(rows, train)].argmax(1)]
        value = s[rows, near]
        z = zipfile.ZipFile(PACKAGE)
        for low, high in bands:
            pick = np.flatnonzero((value >= low) & (value < high))
            for k in rng.choice(pick, min(9, len(pick)), replace=False):
                two = []
                for n in (names[rows[k]], names[near[k]]):
                    local = Path("data/images") / n
                    raw = local.read_bytes() if local.exists() else z.read(f"project/data/images/{n}")
                    two.append(cv2.resize(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), (118, 118), interpolation=cv2.INTER_AREA))
                tile = np.full((140, 244, 3), 255, np.uint8)
                tile[20:138, 2:238] = np.hstack(two)
                cv2.putText(tile, f"{names[rows[k]][4:].split('.')[0]} {value[k]:.2f}", (3, 14), 0, 0.42, (0, 0, 200), 1)
                tiles.append(tile)
            tiles += [np.full((140, 244, 3), 255, np.uint8)] * (-len(tiles) % 9)
        cv2.imwrite(str(sheet / "scenes.jpg"), np.vstack([np.hstack(tiles[r:r + 9]) for r in range(0, len(tiles), 9)]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("features", "pairs"))
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    if args.step == "features":
        features()
    else:
        Path("outputs/scene_overlap.json").write_text(json.dumps(pairs(args.sheet), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
