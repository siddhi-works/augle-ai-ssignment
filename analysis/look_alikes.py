"""Does a detector call a hi-vis jacket a vest, and does it find hard hats that are carried?

Usage: python analysis/look_alikes.py name=<weights> [name=<weights>]      (a folder of a pretrained detector, or a .pt of version 2)
With --halves the photos are seen as the app sees them (whole and two enlarged halves, decisions.md, D98); then name=<weights>+<weights>
joins two detectors. The boxes of each are kept in --cache, so another pair needs no second look.
Garments (SH17 validation) and carried hats (plant cameras) were judged by eye before any box was seen.
A garment's score is the best "safety vest" box on it (overlap 0.5 or more). Detectors are compared at the cut-offs
that find the same number of real vests, so that a careful detector does not look better than it is.
With --boxes, carried hats are also counted at the lowest cut-off that gives no more than 17 unmatched hats on the
SH17 photos (decisions.md, D96). If the detector knows "hi-vis jacket", a vest box counts only if no surer jacket box is on the same place.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pass_marks import hats, iou, read  # noqa: E402
from analysis.together import joined  # noqa: E402
from paths import STORE  # noqa: E402
from photo_detector import version, whole_and_halves  # noqa: E402

JUDGED = "outputs/held_hats_and_jackets.json"
HAT, VEST, JACKET = 2, 3, 4
VESTS, JACKETS = "vest", "hi-vis jacket, shirt or overall"
FOLDERS = [f"{STORE}/ppe_datasets/images", "data/images", "data_ppe_check/images", "data_ppe_check/plant/images"]


def photo_list(names, folders):
    images = []
    for number, name in enumerate(sorted(names), 1):
        path = next((Path(f) / name for f in folders if (Path(f) / name).exists()), None)
        if path is None:
            raise FileNotFoundError(name)
        height, width = cv2.imread(str(path)).shape[:2]
        images.append({"id": number, "file_name": str(path), "width": width, "height": height})
    return {"images": images, "annotations": [], "categories": [{"id": k + 1, "name": n} for k, n in enumerate(("person", "hard hat", "safety vest"))]}


def find(weights, photos):
    """Photo name -> boxes of the detector."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(weights).endswith(".pt"):
        from finetune_v2 import load, predict
        model, _, size = load(weights, device)
        rows = predict(model, photos, ".", size, device, workers=0)
    else:
        from transformers import AutoModelForObjectDetection, RTDetrImageProcessor
        from teacher import predict
        rows = predict(AutoModelForObjectDetection.from_pretrained(weights).to(device), RTDetrImageProcessor.from_pretrained(weights), photos, ".", device)
    return by_name(rows, photos)


def by_name(rows, photos):
    names = {i["id"]: Path(i["file_name"]).name for i in photos["images"]}
    found = {name: [] for name in names.values()}
    for r in rows:
        found[names[r["image_id"]]].append(r)
    return found


def find_like_the_app(folders, photos, cache):
    """The same with enlarged halves, joined if there are several detectors."""
    from transformers import AutoModelForObjectDetection, RTDetrImageProcessor
    each = []
    for folder in folders:
        kept = cache / f"{version(folder)}.json"
        if not kept.exists():
            model, processor = AutoModelForObjectDetection.from_pretrained(folder).eval(), RTDetrImageProcessor.from_pretrained(folder)
            rows = [{**r, "image_id": i["id"]} for i in photos["images"]
                    for r in whole_and_halves(model, processor, cv2.cvtColor(cv2.imread(i["file_name"]), cv2.COLOR_BGR2RGB))[1]]
            cache.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps(rows), encoding="utf-8")
        each.append(read(kept))
    return by_name(joined(each) if len(each) > 1 else each[0], photos)


def vest_score(box, boxes):
    """The surest vest box on this garment, unless a surer jacket box says it is a jacket."""
    best = 0.0
    for v in (b for b in boxes if b["category_id"] == VEST and b["score"] > 0):
        surer = [j["bbox"] for j in boxes if j["category_id"] == JACKET and j["score"] > v["score"]]
        if iou(box, [v["bbox"]])[0] >= 0.5 and not (surer and iou(v["bbox"], surer).max() >= 0.5):
            best = max(best, v["score"])
    return best


def hat_score(box, boxes):
    return max((b["score"] for b in boxes if b["category_id"] == HAT and iou(box, [b["bbox"]])[0] >= 0.5), default=0.0)


def summary(kinds):
    """How well vests are kept apart from jackets, and how many other garments pass at equal vest counts."""
    vests, jackets = np.array(kinds[VESTS]), np.array(kinds[JACKETS])
    higher = (vests[:, None] > jackets).mean() + 0.5 * (vests[:, None] == jackets).mean()
    result = {"a real vest scores higher than a jacket": round(float(higher), 3)}
    for share in (0.5, 0.6, 0.7, 0.8):
        need = int(np.ceil(share * len(vests)))
        cut = float(np.sort(vests)[::-1][need - 1])
        result[f"{need} of {len(vests)} vests"] = {"cut-off": round(cut, 3), **{k: f"{int((np.array(v) >= cut).sum())} of {len(v)}" for k, v in kinds.items()
                                                   if k not in (VESTS, "unclear")}} if cut > 0 else "never"
    return result


def lowest_cut_off(rows, limit=17):
    """The lowest hat score at which at most `limit` hat boxes match no label. rows: pass_marks.hats, surest first."""
    wrong, cut = 0, 1.0
    for score, right in rows:
        wrong += not right
        if wrong > limit:
            break
        cut = score
    return cut


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--folders", nargs="*", default=FOLDERS)
    parser.add_argument("--boxes", nargs="*", default=[], help="name=<folder with teacher_sh17_val.json>")
    parser.add_argument("--out", type=Path, default=Path("outputs/look_alikes.json"))
    parser.add_argument("--halves", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path("outputs/look_alikes_boxes"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    scored = dict(b.split("=", 1) for b in args.boxes)
    judged = read(JUDGED)
    garments, held = judged["garment rows"], judged["hats held in the hand (SFCHD plant cameras)"]["rows"]
    photos = photo_list({r["photo"] for r in [*garments, *held]}, args.folders)
    report = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    for name, weights in (m.split("=", 1) for m in args.models):
        found, kinds = find_like_the_app(weights.split("+"), photos, args.cache) if args.halves else find(weights, photos), {}
        for row in garments:
            kinds.setdefault(row["kind"], []).append(vest_score(row["box"], found[row["photo"]]))
        carried = np.array([hat_score([x1, y1, x2 - x1, y2 - y1], found[r["photo"]]) for r in held for x1, y1, x2, y2 in [r["box"]]])
        report[name] = {**summary(kinds), "carried hats found": {str(c): f"{int((carried >= c).sum())} of {len(carried)}" for c in (0.3, 0.4, 0.5)}}
        if name in scored:
            cut = lowest_cut_off(hats(read("data_tests/sh17_val.json"), read(Path(scored[name]) / "teacher_sh17_val.json"))[0])
            report[name]["carried hats at 17 unmatched"] = {"cut-off": round(cut, 3), "found": int((carried >= cut).sum())}
        report[name]["carried hat scores"] = carried.round(3).tolist()
        report[name]["garment scores"] = {k: [round(float(s), 3) for s in v] for k, v in kinds.items()}
        print(name, json.dumps({k: v for k, v in report[name].items() if not k.endswith("scores")}), flush=True)
        args.out.write_text(json.dumps(report), encoding="utf-8")  # after each model: what is finished stays


if __name__ == "__main__":
    main()
