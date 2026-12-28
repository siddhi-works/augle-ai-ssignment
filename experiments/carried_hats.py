"""Do photos with carried hats teach a detector to find carried hats? (decisions.md, D96)

D-FINE-S with the recipe and labels of experiments/label_repair.py plus the photos of carried_hats.py: compared with the
better run there, only those photos differ. On the second GPU the next larger model, D-FINE-M, learns the same data.
One GPU each, side by side, after a short trial of both. Needs data_v4/, the test labels and data/images.

Usage: python experiments/carried_hats.py [--quick] [--labels data_v4/annotations.json]
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.small_pretrained import MODELS, ROOT, TRIAL  # noqa: E402

MODELS = {"s": MODELS["s"], "m": ("ustc-community/dfine-medium-obj2coco", "e82849660b18b6eab3fbcc88c9560d844d919ab4")}
EPOCHS = {"s": 26, "m": 26}  # M stops earlier if the time is over: it must not hold up S
MIX = "atharion=0.22,chv=0.27,sh17=0.31,hfppe=0.10,carried=0.10"  # the old shares, each a tenth smaller


def commands(name, weights, args, trial):
    out = f"{args.out}/runs_carried_{name}" + ("_trial" if trial else "")
    return [[sys.executable, "-u", "teacher.py", "train", "--annotations", args.labels, "--images", "data/images", "--model", weights, "--out", out,
             "--epochs", str(EPOCHS[name]), "--partial", "--augment", "--ema", "--mix", args.mix,
             *(TRIAL if trial else ["--hours", str(args.hours)] if name == "m" else [])],
            [sys.executable, "-u", "teacher.py", "predict", "--weights", f"{out}/last", "--out", f"{out}/boxes", *(["--limit", "8"] if trial else [])]]


def run(name, gpu, steps, out):
    """All steps of one model on one GPU; False if one fails."""
    with open(f"{out}/dfine_{name}.log", "a", encoding="utf-8") as log:
        return all(subprocess.run(step, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}).returncode == 0
                   for step in steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="only the short trial")
    parser.add_argument("--labels", default="data_v4/annotations.json")
    parser.add_argument("--mix", default=MIX)
    parser.add_argument("--hours", type=float, default=1.45, help="training time of D-FINE-M")
    parser.add_argument("--out", default=".", help="folder for weights, boxes and logs: what is finished stays if the session is cut off")
    args = parser.parse_args()
    import torch
    if torch.cuda.device_count() < 2:
        raise SystemExit("this needs two GPUs (T4 x2)")
    from huggingface_hub import snapshot_download
    weights = {name: snapshot_download(repo, revision=version) for name, (repo, version) in MODELS.items()}
    for trial in (True, False)[:1 if args.quick else 2]:
        with ThreadPoolExecutor(2) as pool:  # each model goes on by itself
            fine = list(pool.map(lambda job: run(job[1], job[0], commands(job[1], weights[job[1]], args, trial), args.out), enumerate(weights)))
        for name in weights:
            print(f"--- {name}\n" + Path(f"{args.out}/dfine_{name}.log").read_text(encoding="utf-8")[-2500:], flush=True)
        if not all(fine):
            raise SystemExit(f"failed: {[n for n, ok in zip(weights, fine) if not ok]}" + (" in the trial: nothing was trained" if trial else ""))


if __name__ == "__main__":
    main()
