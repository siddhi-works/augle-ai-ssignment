"""Do labels checked by a person teach hi-vis jackets apart from uniforms? D-FINE-S twice (decisions.md, D103).

The recipe of experiments/label_repair.py; its model with the new labels is the control. "checked": only the labels are corrected.
"often": the same labels, and the photos with jackets or judged uniforms (config/clothes_photos.json) are drawn more often.
One GPU each, side by side, after a short trial of both. Needs data_v6/, the test labels and data/images.

Usage: python experiments/clothes.py [--quick] [--epochs 26]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.small_pretrained import MODELS, ROOT, TRIAL, side_by_side  # noqa: E402

LABELS = "data_v6/annotations.json"
MIX = {"checked": "atharion=0.25,chv=0.30,sh17=0.35,hfppe=0.10",  # as in experiments/label_repair.py
       "often": "atharion=0.2125,chv=0.255,sh17=0.2975,hfppe=0.085,clothes=0.15"}  # the old shares, 15% smaller


def as_own_set(coco, names):
    """The photos in `names` become a set of their own, so that --mix can draw them more often."""
    missing = set(names) - {i["file_name"] for i in coco["images"]}
    if missing:
        raise ValueError(f"not among the photos: {sorted(missing)[:3]}")
    return {**coco, "images": [{**i, "dataset": "clothes"} if i["file_name"] in names else i for i in coco["images"]]}


def commands(name, weights, epochs, trial):
    out = f"runs_clothes_{name}" + ("_trial" if trial else "")
    labels = LABELS if name == "checked" else "data_v6_often/annotations.json"
    return [[sys.executable, "-u", "teacher.py", "train", "--annotations", labels, "--images", "data/images", "--model", weights, "--out", out,
             "--epochs", str(epochs), "--partial", "--augment", "--ema", "--mix", MIX[name], *(TRIAL if trial else [])],
            [sys.executable, "-u", "teacher.py", "predict", "--weights", f"{out}/last", "--out", f"{out}/boxes", *(["--limit", "8"] if trial else [])]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="only the short trial")
    parser.add_argument("--epochs", type=int, default=26)
    args = parser.parse_args()
    import torch
    if torch.cuda.device_count() < 2:
        raise SystemExit("this needs two GPUs (T4 x2)")
    coco = json.loads((ROOT / LABELS).read_text(encoding="utf-8"))
    names = set(json.loads((ROOT / "config/clothes_photos.json").read_text(encoding="utf-8")))
    often = ROOT / "data_v6_often"
    often.mkdir(exist_ok=True)
    (often / "annotations.json").write_text(json.dumps(as_own_set(coco, names)), encoding="utf-8")
    (often / "val_files.json").write_bytes((ROOT / LABELS).with_name("val_files.json").read_bytes())
    from huggingface_hub import snapshot_download
    repo, version = MODELS["s"]
    weights = snapshot_download(repo, revision=version)
    for trial in (True, False)[:1 if args.quick else 2]:
        if failed := side_by_side({name: commands(name, weights, args.epochs, trial) for name in MIX}):
            raise SystemExit(f"failed: {sorted(failed)}" + (" in the trial: nothing was trained" if trial else ""))


if __name__ == "__main__":
    main()
