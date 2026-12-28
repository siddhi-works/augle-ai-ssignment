"""Evaluation labels with the clear mistakes removed, next to the untouched originals.

    python analysis/corrected_eval.py             write data_eval_v1/<set>.json
    python analysis/corrected_eval.py --score     and score model D on both versions

The original files are only read, and their hash is checked. What is removed, and
why, is listed in data/eval_corrections_v1.json. Scores on corrected labels are a
second benchmark: never compare one with a score on the original labels.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

CORRECTIONS = Path("data/eval_corrections_v1.json")
FOLDER = Path("data_eval_v1")


def corrected(coco, changes):
    """The same labels without the listed boxes. A box that is not exactly as listed stops the run."""
    files = {i["id"]: i["file_name"] for i in coco["images"]}
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_id = {a["id"]: a for a in coco["annotations"]}
    for c in changes:
        a = by_id.get(c["remove"])
        if a is None or (files[a["image_id"]], names[a["category_id"]], a["bbox"]) != (c["photo"], c["label"], c["bbox"]):
            raise SystemExit(f"label {c['remove']} in {c['photo']} is not the one in {CORRECTIONS}")
    gone = {c["remove"] for c in changes}
    return {**coco, "annotations": [a for a in coco["annotations"] if a["id"] not in gone]}


def build(folder=FOLDER, only=None):
    """Write the corrected sets; returns {set: (original file, corrected file)}."""
    record = json.loads(CORRECTIONS.read_text(encoding="utf-8"))
    Path(folder).mkdir(parents=True, exist_ok=True)
    paths = {}
    for title, original in record["originals"].items():
        changes = [c for c in record["changes"] if c["set"] == title]
        if not changes or (only and title not in only):
            continue
        data = Path(original["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != original["sha256"]:
            raise SystemExit(f"{original['file']} is not the file the corrections were made for")
        target = Path(folder) / f"{title}.json"
        target.write_text(json.dumps(corrected(json.loads(data), changes)), encoding="utf-8")
        paths[title] = (original["file"], target.as_posix())
    return paths


def score(paths):
    """AP50 and precision/recall at the app's cut-offs, 512 px, on both versions from the same detections."""
    import torch
    import app_cutoffs as ac
    import demo
    from train import CenterDetector, map_at_50
    digest = demo.check_weights(demo.DEFAULT_WEIGHTS, demo.DEFAULT_SHA256)
    state = torch.load(demo.DEFAULT_WEIGHTS, map_location="cpu")
    model = CenterDetector(len(demo.NAMES))
    model.load_state_dict(state["model"])
    model.eval()
    engine = demo.load_onnx(demo.DEFAULT_WEIGHTS, demo.model_version(demo.DEFAULT_WEIGHTS, state), model) or model
    result = {"sha256": digest, "size": 512, "path": "app, single pass; AP from score 0.05", "sets": {}}
    for title in ("own31_hand", "atharion_valid", "atharion_test"):
        rows = ac.run(engine, paths[title][0], 512)
        result["sets"][title] = {}
        for version, path in zip(("original", "corrected_v1"), paths[title]):
            labels = ac.labels_of(json.loads(Path(path).read_text(encoding="utf-8")))
            judged = [(found, truth, unknown) for (found, _, _), (_, truth, unknown) in zip(rows, labels)]
            truths = [{"boxes": torch.tensor([b for n in demo.NAMES for b in t[n]], dtype=torch.float32).reshape(-1, 4),
                       "labels": torch.tensor([k for k, n in enumerate(demo.NAMES) for _ in t[n]], dtype=torch.long)} for _, t, _ in judged]
            boxes = [(torch.tensor([d["box"] for d in f], dtype=torch.float32).reshape(-1, 4), torch.tensor([d["score"] for d in f]),
                      torch.tensor([demo.NAMES.index(d["label"]) for d in f], dtype=torch.long)) for f, _, _ in judged]
            mean, per_class = map_at_50(truths, boxes, demo.NAMES)
            at = {n: next(iter(v.values())) for n, v in ac.table(judged, ac.OLD).items()}
            result["sets"][title][version] = {"labels": {n: sum(len(t[n]) for _, t, _ in judged) for n in demo.NAMES},
                                              "ap50": {"mean": round(mean, 4), **per_class}, "at_cut_offs": at}
            print(title, version, result["sets"][title][version]["labels"], result["sets"][title][version]["ap50"],
                  {n: (v["precision"], v["recall"]) for n, v in at.items()}, flush=True)
    Path(f"outputs/corrected_eval_{digest[:12]}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    paths = build()
    print("wrote", *(p for _, p in paths.values()))
    if args.score:
        score(paths)


if __name__ == "__main__":
    main()
