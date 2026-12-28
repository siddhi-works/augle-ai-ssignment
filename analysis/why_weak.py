"""Why does version 2 score some objects too low? Changes one thing in the photo and looks at the score again. CPU, development photos only.

    python analysis/why_weak.py objects      people and hats of the clean, unaltered Atharion photos
    python analysis/why_weak.py photos       photos it was trained on and new ones, disturbed
    python analysis/why_weak.py pasted       people it finds, cut out and pasted into another photo
    python analysis/why_weak.py report                      writes outputs/why_weak.json

objects: missed ones, as many found ones, and false boxes. Each is shown again as a mirror image (the zero test: chosen low
scores rise by themselves), at the usual size of its class in training, and with everything around it greyed out.
photos: mAP50 as they are, blurred and compressed, without colour, and with changed contrast.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.check_set import FACTS  # noqa: E402
from analysis.raw_outputs import OUT, PHOTOS, photo_list  # noqa: E402
from analysis.scene_manifest import read  # noqa: E402
from detector_v2 import decode_v2  # noqa: E402
from own_detector import fit, load, ready  # noqa: E402
from photo_detector import iou  # noqa: E402

CUT, USUAL, SIZE = {1: 0.25, 2: 0.35}, {1: 246, 2: 52}, 640  # usual: median longer side, px, of the objects found on trained photos
VIEWS = ("mirror", "usual size", "rest grey")
CHANGES = ("as it is", "blurred", "no colour", "contrast")


def picture(name):
    path = next(p for p in (Path("data/images") / name, PHOTOS / name, OUT / "fresh" / name) if p.exists())
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def new_photos():
    """The 43 and the 45 without copies and altered pictures, boxes as [x, y, w, h, class]."""
    facts = read(FACTS)
    out, coco = set(facts["altered"]) | set(facts["copies"]), read("data_scene/eval_valid.json")
    rows = [r for r in photo_list() if r["set"] == "43 photos"]
    rows += [{"set": "45 photos", "file": i["file_name"], "boxes": [[*a["bbox"], a["category_id"]] for a in coco["annotations"] if a["image_id"] == i["id"]]} for i in coco["images"]]
    return [r for r in rows if r["file"] not in out]


def mixed(rows):
    """Random order, so that the first part already says something about all sets."""
    return [rows[k] for k in np.random.default_rng(1).permutation(len(rows))]


def look(model, squares):
    """Per picture the boxes of version 2: [x, y, w, h], score, class."""
    with torch.inference_mode():
        found, answers = [], decode_v2(model(ready(torch.from_numpy(np.stack(squares)), torch.device("cpu"))), threshold=0.002)
        for boxes, scores, labels in answers:
            wide = torch.cat([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1).numpy()
            found.append((wide, scores.numpy(), labels.numpy() + 1))
    return found


def best(found, box, kind):
    """The surest box of this class on the place (IoU 0.5 or more)."""
    boxes, scores, labels = found
    mine = labels == kind
    return float(max(scores[mine][iou(box, boxes[mine]) >= 0.5], default=0)) if mine.any() else 0.0


def views(square, box, kind):
    x, y, w, h = box
    k = USUAL[kind] / max(w, h)
    move = np.float32([[k, 0, SIZE / 2 - k * (x + w / 2)], [0, k, SIZE / 2 - k * (y + h / 2)]])
    small = cv2.GaussianBlur(square, (0, 0), 0.4 / k) if k < 0.7 else square
    yield cv2.warpAffine(small, move, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114)), [SIZE / 2 - k * w / 2, SIZE / 2 - k * h / 2, k * w, k * h]
    alone, m = np.full_like(square, 114), 0.1 * max(w, h)
    a, b, c, d = (int(np.clip(v, 0, SIZE)) for v in (x - m, y - m, x + w + m, y + h + m))
    alone[b:d, a:c] = square[b:d, a:c]
    yield alone, box


def saved(name):
    """What an interrupted run already has, and the file it adds one line per photo to."""
    path = OUT / f"weak_{name}.jsonl"
    done = {json.loads(line)["file"] for line in path.read_text(encoding="utf-8").splitlines()} if path.exists() else set()
    return done, path.open("a", encoding="utf-8")


def objects():
    done, target = saved("objects")
    model, draw = load("models/ppe_cnn_v2.pt")[0], np.random.default_rng(0)
    for r in mixed(new_photos()):
        if r["file"] in done:
            continue
        square, scale = fit(picture(r["file"]), SIZE)
        (found, mirrored), chosen, rows = look(model, [square, square[:, ::-1].copy()]), [], []
        for kind in CUT:
            real = [[v * scale for v in b[:4]] for b in r["boxes"] if b[4] == kind]
            scored = [(b, best(found, b, kind)) for b in real]
            missed, right = [s for s in scored if s[1] < CUT[kind]], [s for s in scored if s[1] >= CUT[kind]]
            keep = draw.permutation(len(right))[:max(1, len(missed))]
            wrong = [(b.tolist(), float(s)) for b, s, c in zip(*found) if c == kind and s >= 0.02 and (not real or iou(b, real).max() < 0.3)][:3]
            chosen += [(kind, group, b, s) for group, some in (("missed", missed), ("found", [right[k] for k in keep]), ("false", wrong)) for b, s in some]
        for kind, group, box, score in chosen:
            row = {"file": r["file"], "class": kind, "group": group, "box": [round(v, 1) for v in box], "as it is": round(score, 3)}
            row["mirror"] = round(best(mirrored, [SIZE - box[0] - box[2], *box[1:]], kind), 3)
            for name, (view, moved) in zip(VIEWS[1:], views(square, box, kind)):
                row[name] = round(best(look(model, [view])[0], moved, kind), 3)
            rows.append(row)
        target.write(json.dumps({"file": r["file"], "rows": rows}) + "\n")
        target.flush()


def changed(square, how):
    if how == "blurred":
        return cv2.imdecode(cv2.imencode(".jpg", cv2.GaussianBlur(square, (0, 0), 1.2), [cv2.IMWRITE_JPEG_QUALITY, 30])[1], 1)
    if how == "no colour":
        return cv2.cvtColor(cv2.cvtColor(square, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    return np.clip(255 * (square / 255.0) ** 1.8 * 0.9, 0, 255).astype(np.uint8) if how == "contrast" else square


def photos():
    done, target = saved("photos")
    model = load("models/ppe_cnn_v2.pt")[0]
    for r in mixed(known_photos() + new_photos()):
        if r["file"] in done:
            continue
        square, scale = fit(picture(r["file"]), SIZE)
        rows = []
        for how in CHANGES:
            boxes, scores, labels = look(model, [changed(square, how)])[0]
            rows.append({"set": r["set"], "file": r["file"], "change": how, "truth": [[*(v * scale for v in b[:4]), b[4]] for b in r["boxes"]],
                         "found": [[*map(float, b), round(float(s), 4), int(c)] for b, s, c in zip(boxes, scores, labels)]})
        target.write(json.dumps({"file": r["file"], "rows": rows}) + "\n")
        target.flush()


def known_photos():
    return [r for r in photo_list() if r["set"] in ("trained on: chv", "trained on: atharion") and (OUT / "raw" / f"{photo_list_index[r['set'], r['file']]:05d}.npz").exists()]


def pasted():
    """Up to three people per photo who are found and touch no other person, one after the other in the same new surroundings."""
    done, target = saved("pasted")
    model = load("models/ppe_cnn_v2.pt")[0]
    grounds = [r for r in photo_list() if r["set"] in ("sh17", "plant") and not any(b[4] == 1 for b in r["boxes"])]
    grounds = [grounds[k] for k in (3, 4, 5, 6, 7, 10, 13, 15, 16)]  # looked through by eye: no more than a hand in them
    empty = [fit(picture(r["file"]), SIZE)[0] for r in grounds]
    for n, r in enumerate(mixed(known_photos() + new_photos())):
        if r["file"] in done:
            continue
        square, scale = fit(picture(r["file"]), SIZE)
        people = [[v * scale for v in b[:4]] for b in r["boxes"] if b[4] == 1]
        alone = [b for k, b in enumerate(people) if max(b[2:]) > 60 and (len(people) < 2 or iou(b, people[:k] + people[k + 1:]).max() < 0.02)][:3]
        rows = []
        if alone:
            found = look(model, [square])[0]
            for box in alone:
                before = best(found, box, 1)
                if before < CUT[1]:
                    continue
                x, y, w, h = box
                m, view = 0.1 * max(w, h), empty[n % len(empty)].copy()
                a, b, c, d = (int(np.clip(v, 0, SIZE)) for v in (x - m, y - m, x + w + m, y + h + m))
                view[b:d, a:c] = square[b:d, a:c]
                rows.append({"set": r["set"], "file": r["file"], "before": round(before, 3), "pasted": round(best(look(model, [view])[0], box, 1), 3)})
        target.write(json.dumps({"file": r["file"], "rows": rows}) + "\n")
        target.flush()


def report():
    from analysis.altered_photos import ap, match
    result = {"objects": {}, "photos": {}}
    rows = [r for line in (OUT / "weak_objects.jsonl").read_text(encoding="utf-8").splitlines() for r in json.loads(line)["rows"]]
    for kind, name in ((1, "person"), (2, "hard hat")):
        for group in ("missed", "found", "false"):
            some = [r for r in rows if r["class"] == kind and r["group"] == group and (group != "false" or r["as it is"] < CUT[kind])]
            result["objects"][f"{name}, {group}" + (" under the cut-off" if group == "false" else "")] = {
                "count": len(some), **{f"over the cut-off, {v}": f"{100 * np.mean([r[v] >= CUT[kind] for r in some]):.0f}%" for v in VIEWS},
                "mean score": {v: round(float(np.mean([r[v] for r in some])), 3) for v in ("as it is", *VIEWS)}}
        real, wrong = ([r for r in rows if r["class"] == kind and r["group"] == g] for g in ("missed", "false"))
        result["objects"][f"{name}: a missed one scores higher than a false box"] = {
            v: f"{100 * np.mean([(a[v] > b[v]) + 0.5 * (a[v] == b[v]) for a in real for b in wrong]):.0f}%" for v in ("as it is", *VIEWS)}
    rows = [r for line in (OUT / "weak_photos.jsonl").read_text(encoding="utf-8").splitlines() for r in json.loads(line)["rows"]]
    for name in dict.fromkeys(r["set"] for r in rows):
        for how in CHANGES:
            some = [r for r in rows if r["set"] == name and r["change"] == how]
            each = [ap([match([b[:4] for b in r["truth"] if b[4] == c], [{"bbox": f[:4], "score": f[4], "category_id": c} for f in r["found"] if f[5] == c]) for r in some]) for c in (1, 2, 3)]
            result["photos"].setdefault(f"{name} ({len(some)})", {})[how] = [round(float(np.mean(each)), 1), [round(float(v), 1) for v in each]]
    if (OUT / "weak_pasted.jsonl").exists():
        rows = [r for line in (OUT / "weak_pasted.jsonl").read_text(encoding="utf-8").splitlines() for r in json.loads(line)["rows"]]
        for name, some in (("known", [r for r in rows if r["set"].startswith("trained")]), ("new", [r for r in rows if not r["set"].startswith("trained")])):
            result.setdefault("people pasted into another photo", {})[name] = {
                "count": len(some), "still found": f"{100 * np.mean([r['pasted'] >= CUT[1] for r in some]):.0f}%",
                "mean score": [round(float(np.mean([r[k] for r in some])), 3) for k in ("before", "pasted")]}
    Path("outputs/why_weak.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
        cv2.setNumThreads(1)
        photo_list_index = {(r["set"], r["file"]): k for k, r in enumerate(photo_list())}
        {"objects": objects, "photos": photos, "pasted": pasted}[sys.argv[1]]()
