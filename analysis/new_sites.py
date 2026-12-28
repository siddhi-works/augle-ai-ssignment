"""Finds varied photos in a collection we own but do not use (Roboflow "Hard Hats", 19,745 photos), decisions.md D107. CPU.

    python analysis/new_sites.py list        one photo per original, with a helmet, drawn at random; altered pictures left out
    python analysis/new_sites.py all         the same list without a limit: all.json, for the GPU run
    python analysis/new_sites.py compare     leaves out photos like any test photo, and like each other or a training photo
    python analysis/new_sites.py compare_all   the same for all photos, with the features of the GPU run
    python analysis/new_sites.py detect      boxes of the photo pair (RT-DETR and D-FINE) for the photos that are left
    python analysis/new_sites.py questions   a random part of them for review_tool.py: are all boxes right?
    python analysis/new_sites.py garments    adds single vests and jackets, also doubtful ones
    python analysis/new_sites.py result      after the answers: how often the automatic labels are right

The helmet boxes of the collection hold the whole head, so they are not used as boxes, only to check that the pair found the
same helmets. A person judges a random part of the photos. That tells for which kinds and by which rule such labels can be
used without looking at each photo.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import scene_manifest as sm  # noqa: E402
from paths import STORE  # noqa: E402
from photo_detector import LABELS, fuse, iou, without_jackets, without_worn_twice  # noqa: E402

WORK = STORE / "PPE_round4"
PAIR = (f"{STORE}/round2_d2_unpacked/runs_teacher2/best", f"{STORE}/PPE_labels_run/result/runs_labels_new/last")
TESTS = ("data_ext/test.json", "data/val_gold.json", "data_pub/chv_test.json", "data_tests/sh17_val.json", "data_scene/eval_valid.json", "data_scene/eval_holdout.json")
DRAWN, LIKE_TEST, LIKE_OTHER = 700, 0.5, 0.6  # 0.5: every test photo known to share a scene with training reaches it
SURE, UNSURE = {1: 0.45, 2: 0.6, 3: 0.65, 4: 0.4}, 0.2  # the cut-offs of the app; a box between the two is a doubt


def altered(image):
    """True for a picture that is mirrored along a line at least 40 of 640 pixels from its edge. Collages are left to the eye."""
    size, strip = 160, 10
    grey = cv2.cvtColor(cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    fine = grey - cv2.GaussianBlur(grey, (0, 0), 2)
    for m in (fine, fine.T):
        power, live = np.r_[0, np.cumsum((m * m).sum(0))], (np.abs(m) > 4).mean(0) > 0.06
        for x in range(strip, size - strip):
            for gap in (0, 1):
                w = min(x, size - x - gap, 2 * strip)
                if w < strip or (live[x - w:x][::-1] & live[x + gap:x + gap + w]).mean() < 0.8:  # detail on both sides, not only the edge of a black border
                    continue
                both = float((m[:, x - w:x][:, ::-1] * m[:, x + gap:x + gap + w]).sum())
                if both > 0.7 * np.sqrt((power[x] - power[x - w]) * (power[x + gap + w] - power[x + gap])):
                    return True
    return False


def helmets():
    """{photo: (original, its helmet boxes)}"""
    found = {}
    for split in ("train", "valid", "test"):
        coco = sm.read(f"data_pub/hh_{split}.json")
        names = {i["id"]: i["file_name"] for i in coco["images"]}
        for i in coco["images"]:
            found[i["file_name"]] = (i["author"].split(".rf.")[0], [])
        for a in coco["annotations"]:
            if a["category_id"] == 2:
                found[names[a["image_id"]]][1].append(a["bbox"])
    return found


def list_photos(count=DRAWN, target="drawn.json"):
    by = {}
    for name, (original, boxes) in sorted(helmets().items()):
        if boxes and len(boxes) <= 12:
            by.setdefault(original, []).append(name)
    originals = sorted(by)
    order = [by[originals[k]][0] for k in np.random.default_rng(11).permutation(len(originals))]
    print(len(originals), "different photos with 1 to 12 helmets")
    chosen, left_out = [], 0
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:
        for first in range(0, len(order), 60):
            part = order[first:first + 60]
            for name, bad in zip(part, pool.map(lambda n: altered(sm.photo(n)), part)):
                left_out += bad
                if not bad:
                    chosen.append(name)
            if len(chosen) >= count:
                break
    (WORK / target).write_text(json.dumps(chosen[:count]), encoding="utf-8")
    print(len(chosen[:count]), "drawn,", left_out, "mirrored ones left out")


def compare():
    names, net = sm.read(WORK / "drawn.json"), sm.network()
    parts = [sm.describe(net, [sm.photo(n) for n in names[k:k + 8]]) for k in range(0, len(names), 8)]
    vectors, small = (np.concatenate([p[j] for p in parts]) for j in (0, 1))
    np.savez(WORK / "vectors.npz", names=names, vectors=vectors, small=small)
    old_names, old, old_small, new = sm.load(vectors)
    tests = {i["file_name"] for f in TESTS for i in sm.read(f)["images"]}
    missing = tests - set(old_names)
    if missing:
        raise SystemExit(f"{len(missing)} test photos were never compared: {sorted(missing)[:3]}")
    both, rows = np.concatenate([new, old]), list(range(len(names)))
    others = list(range(len(names), len(both)))
    close, copy = sm.alike(both, rows, others), sm.same_picture(np.concatenate([small, old_small]), rows, others)
    is_test, among = np.array([n in tests for n in old_names]), sm.alike(both, rows, rows)
    kept, why = [], {"like a test photo": 0, "copy or same scene as a training photo": 0, "like another new one": 0}
    for k in rows:
        if close[k][is_test].max() >= LIKE_TEST or copy[k][is_test].max() >= 0.9:
            why["like a test photo"] += 1
        elif close[k][~is_test].max() >= LIKE_OTHER or copy[k][~is_test].max() >= 0.9:
            why["copy or same scene as a training photo"] += 1
        elif kept and among[k][kept].max() >= LIKE_OTHER:
            why["like another new one"] += 1
        else:
            kept.append(k)
    (WORK / "new_photos.json").write_text(json.dumps([names[k] for k in kept]), encoding="utf-8")
    print(len(kept), "new photos;", why)


def compare_all(folder=WORK / "gpu/result", target="all_new_photos.json", first=None, step=400):
    """compare() for the features of the GPU run, in parts because of the memory. Stops if a known copy of a test photo is left."""
    saved = np.load(folder / "vectors.npz")
    names, small = saved["names"].tolist()[:first], saved["small"][:first]
    old_names, old, old_small, new = sm.load(saved["vectors"][:first])
    tests = {i["file_name"] for f in TESTS for i in sm.read(f)["images"]}
    if tests - set(old_names):
        raise SystemExit("test photos were never compared")
    is_test, kept, why = np.array([n in tests for n in old_names]), [], {"like a test photo": 0, "copy or same scene as a training photo": 0, "like another new one": 0}
    for start in range(0, len(names), step):
        rows = list(range(start, min(start + step, len(names))))
        close = np.max([new[rows, v] @ old[:, 0].T for v in range(sm.VIEWS)], axis=0)
        among = np.max([new[rows, v] @ new[:rows[-1] + 1, 0].T for v in range(sm.VIEWS)], axis=0)
        part = list(range(len(rows)))
        copy = sm.same_picture(np.concatenate([small[rows], old_small]), part, list(range(len(rows), len(rows) + len(old_names))))
        for j, k in enumerate(rows):
            if close[j][is_test].max() >= LIKE_TEST or copy[j][is_test].max() >= 0.9:
                why["like a test photo"] += 1
            elif close[j][~is_test].max() >= LIKE_OTHER or copy[j][~is_test].max() >= 0.9:
                why["copy or same scene as a training photo"] += 1
            elif kept and among[j][kept].max() >= LIKE_OTHER:
                why["like another new one"] += 1
            else:
                kept.append(k)
    left = sorted({names[k] for k in kept} & set(sm.read(WORK / "must_catch.json")["new"]))
    if left:
        raise SystemExit(f"{len(left)} known copies of test photos were not found: {left[:5]}")
    (WORK / target).write_text(json.dumps([names[k] for k in kept]), encoding="utf-8")
    print(len(kept), "new photos of", len(names), why)


def detect():
    import torch
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
    from photo_detector import look
    torch.set_num_threads(6)
    target = WORK / "boxes.jsonl"
    done = {json.loads(line)["file"] for line in target.read_text(encoding="utf-8").splitlines()} if target.exists() else set()
    pair = [(AutoModelForObjectDetection.from_pretrained(f).eval(), AutoImageProcessor.from_pretrained(f)) for f in PAIR]
    with target.open("a", encoding="utf-8") as out:
        for name in sm.read(WORK / "new_photos.json"):
            if name in done:
                continue
            image = cv2.cvtColor(sm.photo(name), cv2.COLOR_BGR2RGB)
            out.write(json.dumps({"file": name, "found": [look(m, p, [image], 0.1)[0] for m, p in pair]}) + "\n")
            out.flush()


def joined(found):
    """(boxes over the cut-offs, doubtful boxes) of the pair, joined as in the app."""
    rows = []
    for c, label in enumerate(LABELS, 1):
        some = [{**r, "source": k} for k, one in enumerate(found) for r in one if r["category_id"] == c]
        rows += [{"category_id": c, "label": label, "bbox": b, "score": s} for b, s in (fuse(some, 1 if c == 4 else len(found)) if some else [])]
    rows = without_jackets(rows)
    sure = without_worn_twice([r for r in rows if r["score"] >= SURE[r["category_id"]]])
    doubt = [r for r in rows if UNSURE <= r["score"] < SURE[r["category_id"]] and not any(r["label"] == s["label"] and iou(r["bbox"], [s["bbox"]])[0] > 0.5 for s in sure)]
    return sure, doubt


def trusted(sure, doubt, helmets):
    """The kinds whose automatic labels in this photo pass the rule. Fixed before any answer was read (decisions.md, D107)."""
    unsure = {r["label"] for r in doubt}
    hats, people = ([r["bbox"] for r in sure if r["category_id"] == c] for c in (2, 1))
    inside = lambda small, big: big[0] <= small[0] + small[2] / 2 <= big[0] + big[2] and big[1] <= small[1] + small[3] / 2 <= big[1] + big[3]
    same = len(hats) == len(helmets) and all(sum(inside(h, big) for h in hats) == 1 for big in helmets)
    return {"person": "person" not in unsure and all(any(inside(big, q) for q in people) for big in helmets),
            "hard hat": "hard hat" not in unsure and same, "vest": not unsure & {"safety vest", "hi-vis jacket"}}


def questions(count=150):
    """The photos were drawn at random, so the first ones are a random part, whether the rule trusts them or not."""
    known, asked, passed = helmets(), [], {}
    (WORK / "photos").mkdir(exist_ok=True)
    for line in (WORK / "boxes.jsonl").read_text(encoding="utf-8").splitlines()[:count]:
        r = json.loads(line)
        sure, doubt = joined(r["found"])
        for kind, fine in trusted(sure, doubt, known[r["file"]][1]).items():
            passed[kind] = passed.get(kind, 0) + fine
        (WORK / "photos" / r["file"]).write_bytes((sm.PHOTOS / r["file"]).read_bytes())
        layers = [{"name": label, "boxes": [[x, y, x + w, y + h] for s in sure if s["label"] == label for x, y, w, h in [s["bbox"]]]} for label in LABELS]
        asked.append({"id": r["file"], "kind": "photo", "photo": r["file"], "boxes": [], "others": [], "layers": layers, "text": "Are all boxes right?",
                      "help": "A slightly loose box is fine. Two boxes on the same person or thing are wrong. Tiny people far away do not count. Firefighter helmets, caps and hoods are no hard hats. "
                              "Vest: no sleeves of its own. Hi-vis jacket: neon cloth, strips and sleeves; a dark uniform with strips gets no box."})
    (WORK / "questions.json").write_text(json.dumps(asked), encoding="utf-8")
    print(len(asked), "questions; trusted by the rule:", passed)


def garments(doubtful=35):
    """Adds single vests and jackets to the questions, at most one of a group per photo. The page does not show what the pair thinks."""
    import random
    groups, order = {"sure vest": [], "sure jacket": [], "doubtful": []}, random.Random(7)
    for line in (WORK / "boxes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        sure, doubt = joined(r["found"])
        for group, rows in (("sure vest", [s for s in sure if s["label"] == "safety vest"]), ("sure jacket", [s for s in sure if s["label"] == "hi-vis jacket"]),
                            ("doubtful", [d for d in doubt if d["label"] in ("safety vest", "hi-vis jacket")])):
            if rows:
                groups[group].append((r["file"], order.choice(rows)))
    groups["doubtful"] = order.sample(groups["doubtful"], doubtful)
    asked, key = [], {}
    for group, rows in groups.items():
        for name, s in rows:
            x, y, w, h = s["bbox"]
            q = f"{name}|{x:.0f},{y:.0f},{w:.0f},{h:.0f}"
            if q in key:
                continue
            key[q] = {"group": group, "label": s["label"], "score": round(s["score"], 3)}
            (WORK / "photos" / name).write_bytes((sm.PHOTOS / name).read_bytes())
            asked.append({"id": q, "kind": "uniform", "photo": name, "boxes": [[x, y, x + w, y + h]], "others": [], "text": "What is in the yellow box?",
                          "help": "Vest: neon or bright, no sleeves of its own. Hi-vis jacket: neon cloth AND strips AND sleeves. Dark clothes with strips are a uniform. Plain red or orange clothes are normal."})
    order.shuffle(asked)
    before = [q for q in json.loads((WORK / "questions.json").read_text(encoding="utf-8")) if q["id"] not in key]
    (WORK / "questions.json").write_text(json.dumps(before + asked), encoding="utf-8")
    (WORK / "garments_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print({g: len(v) for g, v in groups.items()}, "|", len(before), "+", len(asked), "questions")


def result():
    """How often the automatic labels are right, per kind, where the rule trusts them and where not. Writes outputs/new_sites.json."""
    known, answers, count = helmets(), sm.read("data/new_sites_answers.json"), {}
    whole = {name: a for name, a in answers.items() if name in known}
    strange = sum(a == "bad photo" for a in whole.values())
    for line in (WORK / "boxes.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        answer = answers.get(r["file"])
        if answer in (None, "bad photo", "cannot tell"):
            continue
        for kind, fine in trusted(*joined(r["found"]), known[r["file"]][1]).items():
            one = count.setdefault(kind, {"trusted": [0, 0], "not trusted": [0, 0]})["trusted" if fine else "not trusted"]
            one[0] += answer not in (kind, "several")
            one[1] += 1
    key = sm.read(WORK / "garments_key.json")
    boxes = {}
    for q, k in key.items():
        if answers.get(q, "cannot tell") != "cannot tell":
            tally = boxes.setdefault(k["group"], {})
            tally[answers[q]] = tally.get(answers[q], 0) + 1
    report = {"answers": len(whole), "single vests and jackets": boxes, "strange photos": strange, "all right": sum(a == "right" for a in whole.values()), "right photos of all, per kind": count}
    Path("outputs/new_sites.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    {"list": list_photos, "compare": compare, "compare_all": compare_all, "all": lambda: list_photos(10 ** 6, "all.json"), "detect": detect, "questions": questions, "garments": garments, "result": result}[sys.argv[1]]()
