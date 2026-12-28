"""What do the repaired labels change? D-FINE-S twice, same recipe, old and new labels (decisions.md, D95).

One GPU each, side by side, after a short trial of both. Needs data_scene/, data_v3/, the test labels and data/images.
The recipe: photos with only some classes labelled are used too, every photo is drawn as another camera could have
taken it, and the running average of the weights is saved. Validation scores choose nothing: the last epoch counts.

Usage: python experiments/label_repair.py [--quick] [--epochs 26]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.small_pretrained import MODELS, TRIAL, side_by_side  # noqa: E402

LABELS = {"old": "data_scene/annotations.json", "new": "data_v3/annotations.json"}
RECIPE = ["--partial", "--augment", "--ema", "--mix", "atharion=0.25,chv=0.30,sh17=0.35,hfppe=0.10"]


def commands(name, weights, epochs, trial):
    out = f"runs_labels_{name}" + ("_trial" if trial else "")
    return [[sys.executable, "-u", "teacher.py", "train", "--annotations", LABELS[name], "--images", "data/images", "--model", weights,
             "--out", out, "--epochs", str(epochs), *RECIPE, *(TRIAL if trial else [])],
            [sys.executable, "-u", "teacher.py", "predict", "--weights", f"{out}/last", "--out", f"{out}/boxes", *(["--limit", "8"] if trial else [])]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="only the short trial")
    parser.add_argument("--epochs", type=int, default=26)
    args = parser.parse_args()
    import torch
    if torch.cuda.device_count() < 2:
        raise SystemExit("this needs two GPUs (T4 x2)")
    from huggingface_hub import snapshot_download
    repo, version = MODELS["s"]
    weights = snapshot_download(repo, revision=version)
    for trial in (True, False)[:1 if args.quick else 2]:
        if failed := side_by_side({name: commands(name, weights, args.epochs, trial) for name in LABELS}):
            raise SystemExit(f"failed: {sorted(failed)}" + (" in the trial: nothing was trained" if trial else ""))


if __name__ == "__main__":
    main()
