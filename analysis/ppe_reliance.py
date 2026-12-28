"""Does model D need a hard hat or vest to see a person?

    python analysis/ppe_reliance.py prepare   pick plant-camera photos showing both a helmet and a bare head
    python analysis/ppe_reliance.py detect    person candidates of D for every photo (kept in data_ppe_check/)
    python analysis/ppe_reliance.py compare   people with and without equipment, compared like with like
    python analysis/ppe_reliance.py edit      hide or add bright colour on a worker and watch D's score

compare: a plain difference between the two groups can come from anything else
that differs (crowds, small or cut-off people). So people are compared inside
groups of the same height, crowding and photo edge, inside the same photo, and
with the pretrained teacher T2 as a yardstick: where T2 shows the same gap, those
people are simply harder.
edit: the same colour change on the legs is the control for the change itself, and
dulling the upper body of people without equipment shows whether a vest matters
more than any clothing. --model t2 repeats it with the teacher.

The plant frames (SFCHD) were never trained on, but share cameras with the 300
test frames. They serve this diagnosis only and are listed in
data_ppe_check/sfchd_pairs.json, so a later final test can leave them out.
"""
import argparse
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import corrected_eval  # noqa: E402
import demo  # noqa: E402
from app_cutoffs import iou, labels_of  # noqa: E402
from dataset import build_matrix, normalize, warp_image  # noqa: E402
from missed_workers import person_candidates  # noqa: E402
from paths import STORE  # noqa: E402
from train import CenterDetector  # noqa: E402
from worker_check import MIN_HEIGHT, centre, covered, owners, worn  # noqa: E402

FOLDER, SIZE, CUT, SEED, DRAWS = Path("data_ppe_check"), 512, 0.30, 42, 2000
SFCHD_ZIP = STORE / "ppe_datasets/sfchd/sfchd.zip"
TEACHER = {"own31_hand": "teacher_own31_hand.json", "atharion_valid": "teacher_atharion_valid.json", "sh17_val": "teacher_sh17_val.json"}
TEACHER_FOLDER = STORE / "round2_d2_unpacked/outputs/teacher2"
PER_CAMERA, PAIR_PHOTOS = 8, 150
HELMET, HEAD = "1", "4"  # the plant set's own class numbers


def head_state(person, heads, helmets):
    """"helmet", "bare" or None (unclear) from the plant set's own helmet and head boxes."""
    x1, y1, x2, y2 = person
    inside = lambda b: x1 <= centre(b)[0] <= x2 and y1 - 0.05 * (y2 - y1) <= centre(b)[1] <= y1 + 0.4 * (y2 - y1)
    found = [any(inside(b) for b in group) for group in (helmets, heads)]
    return {(True, False): "helmet", (False, True): "bare"}.get(tuple(found))


def prepare():
    used = {i["author"].split(":", 1)[1] for i in json.loads(Path("data_tests/sfchd_unseen.json").read_text())["images"]}
    archive, by_camera = zipfile.ZipFile(SFCHD_ZIP), defaultdict(list)
    names = set(archive.namelist())
    classes = archive.read("QY_final_dataset/classes.txt").decode().split()
    if (classes[int(HELMET)], classes[int(HEAD)]) != ("helmet", "head"):
        raise SystemExit(f"unexpected class order: {classes}")
    for name in sorted(n for n in names if n.startswith("QY_final_dataset/yolo/") and n.endswith(".txt") and "/classes" not in n):
        rows = [r.split() for r in archive.read(name).decode("utf-8", "replace").splitlines() if len(r.split()) == 5]
        stem = name.rsplit("/", 1)[1][:-4]
        if {HELMET, HEAD} <= {r[0] for r in rows} and f"{stem}.jpg" not in used and f"QY_final_dataset/images/{stem}.jpg" in names:
            by_camera[stem.split("_")[0]].append((stem, rows))
    rng, chosen = random.Random(SEED), []
    (FOLDER / "images").mkdir(parents=True, exist_ok=True)
    for camera, members in sorted(by_camera.items()):
        kept = 0
        for stem, rows in rng.sample(members, len(members)):
            data = archive.read(f"QY_final_dataset/images/{stem}.jpg")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            h, w = image.shape[:2]
            boxes = defaultdict(list)
            for c, cx, cy, bw, bh in rows:
                cx, cy, bw, bh = (float(v) for v in (cx, cy, bw, bh))
                boxes[c].append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            states = [head_state(p, boxes[HEAD], boxes[HELMET]) if p[3] - p[1] >= MIN_HEIGHT else None for p in boxes["0"]]
            if "helmet" in states and "bare" in states:
                (FOLDER / "images" / f"{stem}.jpg").write_bytes(data)
                chosen.append({"photo": f"{stem}.jpg", "camera": camera, "people": boxes["0"], "states": states})
                kept += 1
            if kept == PER_CAMERA:
                break
    chosen = rng.sample(chosen, min(PAIR_PHOTOS, len(chosen)))
    (FOLDER / "sfchd_pairs.json").write_text(json.dumps(chosen))
    count = lambda s: sum(p["states"].count(s) for p in chosen)
    print(len(chosen), "photos,", len({p["camera"] for p in chosen}), "cameras;", count("helmet"), "helmets,", count("bare"), "bare heads")


def load_people():
    """Per set: (photo path, group for resampling, people boxes, state of each)."""
    sets = {}
    paths = {k: v[1] for k, v in corrected_eval.build(only=("own31_hand", "atharion_valid")).items()}
    for title, path in {**paths, "sh17_val": "data_tests/sh17_val.json"}.items():
        rows = []
        for name, truth, unknown in labels_of(json.loads(Path(path).read_text(encoding="utf-8"))):
            people = truth["person"]
            state = []
            hat, vest = (worn(owners(truth[c], people, k), len(people)) for k, c in (("hat", "hard hat"), ("vest", "safety vest")))
            for box, h, v in zip(people, hat, vest):
                vague = any(covered(u, box) > 0.5 for c in ("hard hat", "safety vest") for u in unknown[c])
                state.append("unclear" if "unclear" in (h, v) or vague else {("yes", "yes"): "both", ("yes", "no"): "hat only", ("no", "yes"): "vest only", ("no", "no"): "neither"}[h, v])
            rows.append((Path("data/images") / name, name, people, state, truth))
        sets[title] = rows
    if (FOLDER / "sfchd_pairs.json").exists():
        sets["sfchd_pairs"] = [(FOLDER / "images" / p["photo"], p["camera"], p["people"], [s or "unclear" for s in p["states"]], None)
                               for p in json.loads((FOLDER / "sfchd_pairs.json").read_text())]
    return sets


def detector():
    demo.check_weights(demo.DEFAULT_WEIGHTS, demo.DEFAULT_SHA256)
    state = torch.load(demo.DEFAULT_WEIGHTS, map_location="cpu")
    model = CenterDetector(len(demo.NAMES))
    model.load_state_dict(state["model"])
    model.eval()
    return demo.load_onnx(demo.DEFAULT_WEIGHTS, demo.model_version(demo.DEFAULT_WEIGHTS, state), model) or model


def candidates(engine, image):
    height, width = image.shape[:2]
    with torch.no_grad():
        out = engine(normalize(warp_image(image, build_matrix(width, height, SIZE), SIZE))[None])
    return person_candidates(out, image, SIZE, top_k=1000, nms_iou=1.0)


def read(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def best(found, box):
    """Highest score of a candidate that fits the worker (IoU >= 0.5)."""
    return max((s for s, b in found if iou(b, box) >= 0.5), default=0.0)


def detect(only):
    engine = detector()
    for title, rows in load_people().items():
        if only and title not in only:
            continue
        out = {path.name: [[round(s, 4), [round(v, 1) for v in b]] for s, b in candidates(engine, read(path)) if s >= 0.02] for path, *_ in rows}
        (FOLDER / f"d_{title}.json").write_text(json.dumps(out))
        print(title, len(out), "photos", flush=True)


def teacher_boxes(title, rows):
    """T2's people per photo, or None when T2 was not run on this set."""
    own = FOLDER / f"t2_{title}.json"
    if own.exists():
        return json.loads(own.read_text())
    if title not in TEACHER or not (TEACHER_FOLDER / TEACHER[title]).exists():
        return None
    ids = {"own31_hand": "data/val_gold.json", "atharion_valid": "data_ext/atharion_valid.json", "sh17_val": "data_tests/sh17_val.json"}[title]
    files = {i["id"]: i["file_name"] for i in json.loads(Path(ids).read_text(encoding="utf-8"))["images"]}
    out = defaultdict(list)
    for d in json.loads((TEACHER_FOLDER / TEACHER[title]).read_text()):
        if d["category_id"] == 1 and d["score"] >= 0.02:
            x, y, w, h = d["bbox"]
            out[files.get(d["image_id"], "?")].append([d["score"], [x, y, x + w, y + h]])
    return out if any(path.name in out for path, *_ in rows) else None


def matched(found, people):
    """Workers with an own box at the cut-off, one box per worker, best score first."""
    taken = set()
    for score, box in sorted((f for f in found if f[0] >= CUT), key=lambda f: -f[0]):
        fit = max(((iou(box, p), k) for k, p in enumerate(people) if k not in taken), default=(0, None))
        if fit[0] >= 0.5:
            taken.add(fit[1])
    return taken


def table(title, rows):
    found = json.loads((FOLDER / f"d_{title}.json").read_text())
    teacher = teacher_boxes(title, rows)
    out = []
    for path, group, people, state, _ in rows:
        height, width = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[:2]
        height, width = height * 2, width * 2
        hit = matched(found[path.name], people)
        hit2 = matched(teacher.get(path.name, []), people) if teacher is not None else set()
        for k, box in enumerate(people):
            if box[3] - box[1] < MIN_HEIGHT:
                continue
            share = (box[3] - box[1]) / max(height, width)
            crowd = max((covered(box, p) for j, p in enumerate(people) if j != k), default=0.0) >= 0.3
            edge = box[0] <= 3 or box[1] <= 3 or box[2] >= width - 4 or box[3] >= height - 4
            score = best(found[path.name], box)
            out.append({"photo": path.name, "group": group, "state": state[k], "box": box, "found": k in hit, "found_t2": k in hit2 if teacher is not None else None,
                        "score": score, "stratum": ("<15%" if share < .15 else "15-30%" if share < .3 else "30-60%" if share < .6 else ">60%", crowd, edge)})
    return out


def like_with_like(people, key, without):
    """Recall with minus without equipment, averaged over strata that hold both (weights n1*n2/(n1+n2))."""
    cells = defaultdict(lambda: ([], []))
    for p in people:
        if p["state"] != "unclear":
            cells[p["stratum"]][p["state"] == without].append(p[key])
    total = weight = 0.0
    for a, b in cells.values():
        if a and b:
            w = len(a) * len(b) / (len(a) + len(b))
            total, weight = total + w * (np.mean(a) - np.mean(b)), weight + w
    return total / weight if weight else float("nan")


def interval(people, statistic):
    """Resamples whole photos (cameras for the plant set)."""
    groups, rng = defaultdict(list), random.Random(SEED)
    for p in people:
        groups[p["group"]].append(p)
    names, values = list(groups), []
    for _ in range(DRAWS):
        values.append(statistic([p for g in rng.choices(names, k=len(names)) for p in groups[g]]))
    values = [v for v in values if v == v]
    return [round(float(np.quantile(values, q)), 3) for q in (0.025, 0.975)] if len(values) > 100 else None


def compare():
    result = {}
    for title, rows in load_people().items():
        people = table(title, rows)
        without = "bare" if title == "sfchd_pairs" else "neither"
        row = {"groups": {}}
        for state in sorted({p["state"] for p in people}):
            g = [p for p in people if p["state"] == state]
            row["groups"][state] = {"people": len(g), "found": sum(p["found"] for p in g), "good_box_0.10_to_0.30": sum(not p["found"] and .1 <= p["score"] < CUT for p in g),
                                    "found_by_T2": sum(p["found_t2"] for p in g) if g[0]["found_t2"] is not None else None,
                                    "crowded": sum(p["stratum"][1] for p in g), "median_score": round(float(np.median([p["score"] for p in g])), 3)}
        known = [p for p in people if p["state"] != "unclear"]
        plain = lambda key: lambda g: (np.mean([p[key] for p in g if p["state"] != without] or [np.nan]) - np.mean([p[key] for p in g if p["state"] == without] or [np.nan]))
        both = defaultdict(set)
        for p in known:
            both[p["photo"]].add(p["state"] == without)
        same = [p for p in known if len(both[p["photo"]]) == 2]
        for name, group, stat in (("plain", known, plain), ("same height, crowding, edge", known, lambda key: lambda g: like_with_like(g, key, without)), ("photos holding both", same, plain)):
            cell = {"people": [sum(p["state"] != without for p in group), sum(p["state"] == without for p in group)]}
            if min(cell["people"]):
                for key, label in (("found", "D"), ("found_t2", "T2")):
                    if group[0][key] is not None:
                        cell[label] = {"gap": round(float(stat(key)(group)), 3), "95%": interval(group, stat(key))}
                if group[0]["found_t2"] is not None:
                    cell["D gap minus T2 gap"] = {"gap": round(float(stat("found")(group) - stat("found_t2")(group)), 3), "95%": interval(group, lambda g, s=stat: s("found")(g) - s("found_t2")(g))}
            row[name] = cell
        result[title] = row
        print(title, json.dumps(row, indent=1), flush=True)
    Path("outputs/ppe_reliance_compare.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def recolour(image, box, mode):
    """"dull": take away bright colour. "blue": ordinary work-shirt blue. "bright": hi-vis yellow.
    Shape and shading stay; edges are blended."""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(image.shape[1], x2), min(image.shape[0], y2)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    if mode == "dull":
        hsv[..., 1] *= 0.1
        hsv[..., 2] = 40 + 0.35 * hsv[..., 2]
    elif mode == "blue":
        hsv[..., 0], hsv[..., 1] = 108, 150
        hsv[..., 2] = 40 + 0.55 * hsv[..., 2]
    else:
        hsv[..., 0], hsv[..., 1] = 32, 220
        hsv[..., 2] = 110 + 0.57 * hsv[..., 2]
    changed = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    mask = np.zeros(image.shape[:2], np.float32)
    mask[y1:y2, x1:x2] = 1
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.04 * (x2 - x1)))[..., None]
    return (changed * mask + image * (1 - mask)).astype(np.uint8)


def moved(box, person, top):
    """The same size of area, elsewhere on the same person."""
    w, h = box[2] - box[0], box[3] - box[1]
    cx, y = (person[0] + person[2]) / 2, person[1] + top * (person[3] - person[1])
    y = min(y, person[3] - h)
    return [cx - w / 2, y, cx + w / 2, y + h]


def teacher_model():
    """T2 behind the same call as D: photo -> [(score, person box)]."""
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    folder = TEACHER_FOLDER.parents[1] / "runs_teacher2" / "best"
    model, processor = RTDetrForObjectDetection.from_pretrained(folder).eval(), RTDetrImageProcessor.from_pretrained(folder)
    person = next(int(k) for k, v in model.config.id2label.items() if v == "person")

    def run(image):
        with torch.no_grad():
            out = processor.post_process_object_detection(model(**processor(images=image, return_tensors="pt")), threshold=0.02, target_sizes=[image.shape[:2]])[0]
        return [(float(s), b.tolist()) for s, c, b in zip(out["scores"], out["labels"], out["boxes"]) if int(c) == person]
    return run


def edit(limit, model, only):
    rng, jobs = random.Random(SEED), defaultdict(list)
    engine = None if model == "t2" else detector()
    look = teacher_model() if model == "t2" else lambda image: candidates(engine, image)
    for title, rows in load_people().items():
        for path, group, people, state, truth in rows:
            height, width = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[:2]
            for k, box in enumerate(people):
                tall, wide = box[3] - box[1], box[2] - box[0]
                crowd = max((covered(box, p) for j, p in enumerate(people) if j != k), default=0.0)
                # whole standing people in clear view, so that legs exist for the control
                if tall < 0.15 * 2 * max(height, width) or crowd >= 0.3 or tall < 1.8 * wide or box[3] >= 2 * height - 4 or box[1] <= 3:
                    continue
                if state[k] in ("vest only", "both") and truth:
                    vests = [v for v in truth["safety vest"] if covered(v, box) > 0.7 and (v[3] - v[1]) < 0.55 * tall]
                    if len(vests) == 1 and vests[0][3] < box[1] + 0.65 * tall:
                        for name, mode in (("vest made dull", "dull"), ("vest made ordinary blue", "blue")):
                            jobs[name].append((title, path, group, box, mode, vests[0], moved(vests[0], box, 0.60)))
                if state[k] in ("hat only", "both") and truth:
                    hats = [v for v in truth["hard hat"] if box[0] <= centre(v)[0] <= box[2] and centre(v)[1] < box[1] + 0.25 * tall and (v[3] - v[1]) < 0.3 * tall]
                    if len(hats) == 1:
                        jobs["hard hat made dull"].append((title, path, group, box, "dull", hats[0], moved(hats[0], box, 0.60)))
                if state[k] in ("neither", "bare"):
                    body = [box[0] + 0.15 * wide, box[1] + 0.20 * tall, box[2] - 0.15 * wide, box[1] + 0.52 * tall]
                    jobs["no equipment: upper body made bright"].append((title, path, group, box, "bright", body, moved(body, box, 0.60)))
                    jobs["no equipment: upper body made dull"].append((title, path, group, box, "dull", body, moved(body, box, 0.60)))
    result = {}
    for name, members in jobs.items():
        if only and not any(o in name for o in only):
            continue
        members = rng.sample(members, min(limit, len(members)))
        rows = []
        for title, path, group, box, mode, on, off in members:
            image = read(path)
            scores = [best(look(picture), box) for picture in (image, recolour(image, on, mode), recolour(image, off, mode))]
            rows.append({"set": title, "photo": path.name, "group": group, "box": [round(v) for v in box], "before": scores[0], "upper body": scores[1], "legs": scores[2]})
        change = lambda key: lambda g: float(np.mean([r[key] - r["before"] for r in g]))
        both = lambda g: change("upper body")(g) - change("legs")(g)
        seen = lambda key: sum(r[key] >= CUT for r in rows)
        result[name] = {"people": len(rows), "sets": {t: sum(r["set"] == t for r in rows) for t in {r["set"] for r in rows}},
                        "mean score": {k: round(float(np.mean([r[k] for r in rows])), 3) for k in ("before", "upper body", "legs")},
                        "above 0.30": {k: seen(k) for k in ("before", "upper body", "legs")},
                        "change on upper body minus change on legs": {"mean": round(both(rows), 3), "95%": interval(rows, both)}, "rows": rows}
        print(name, json.dumps({k: v for k, v in result[name].items() if k != "rows"}, indent=1), flush=True)
    Path(f"outputs/ppe_reliance_edit_{model}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("prepare", "detect", "compare", "edit"))
    parser.add_argument("--only", nargs="*", help="detect: these sets only; edit: tests whose name holds one of these")
    parser.add_argument("--limit", type=int, default=80, help="edit: people per test")
    parser.add_argument("--model", choices=("d", "t2"), default="d", help="edit: whose score to watch")
    args = parser.parse_args()
    {"prepare": prepare, "detect": lambda: detect(args.only), "compare": compare, "edit": lambda: edit(args.limit, args.model, args.only)}[args.step]()


if __name__ == "__main__":
    main()
