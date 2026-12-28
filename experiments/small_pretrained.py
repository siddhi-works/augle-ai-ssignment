"""Fine-tunes two small pretrained detectors, D-FINE-N and D-FINE-S (decisions.md, D94).

One GPU each, side by side. A short trial of both runs first and stops everything if it fails.
Needs the project folder with data_scene/, the test labels and data/images. Writes per model:
weights of the last epoch, scores per epoch, and the boxes found on every test set.

Usage: python experiments/small_pretrained.py [--quick]
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = {  # name: (repository, the exact version)
    "n": ("ustc-community/dfine-nano-coco", "066438d3d8f0da137a37b38fdf3368fd4afceced"),
    "s": ("ustc-community/dfine-small-obj2coco", "2b548d12a7623d674bb2aa2bf24022ce090b7736")}
TRIAL = ["--epochs", "1", "--epoch-size", "160", "--limit", "160"]


def commands(name, weights, trial):
    out = f"runs_dfine_{name}" + ("_trial" if trial else "")
    return [[sys.executable, "-u", "teacher.py", "train", "--annotations", "data_scene/annotations.json", "--images", "data/images",
             "--model", weights, "--out", out, "--epochs", "20", *(TRIAL if trial else [])],
            [sys.executable, "-u", "teacher.py", "predict", "--weights", f"{out}/last", "--out", f"{out}/boxes",
             *(["--limit", "8"] if trial else [])]]


def side_by_side(steps):
    """Both models at once, each on its own GPU. A failure in one does not stop the other."""
    failed = set()
    for step in zip(*steps.values()):
        running = {}
        for gpu, (name, command) in enumerate(zip(steps, step)):
            if name not in failed:
                log = open(ROOT / f"dfine_{name}.log", "a", encoding="utf-8")
                running[name] = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                 env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
        failed |= {name for name, process in running.items() if process.wait()}
    for name in steps:
        print(f"--- {name}\n" + (ROOT / f"dfine_{name}.log").read_text(encoding="utf-8")[-2500:], flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="only the short trial")
    args = parser.parse_args()
    import torch
    if torch.cuda.device_count() < 2:
        raise SystemExit("this needs two GPUs (T4 x2)")
    from huggingface_hub import snapshot_download
    weights = {name: snapshot_download(repo, revision=version) for name, (repo, version) in MODELS.items()}
    if failed := side_by_side({name: commands(name, path, True) for name, path in weights.items()}):
        raise SystemExit(f"the trial failed for {sorted(failed)}: nothing was trained")
    if not args.quick and (failed := side_by_side({name: commands(name, path, False) for name, path in weights.items()})):
        raise SystemExit(f"failed: {sorted(failed)}")


if __name__ == "__main__":
    main()
