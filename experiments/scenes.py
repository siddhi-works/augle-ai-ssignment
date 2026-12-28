"""Does limiting repeated scenes help? Two paired runs per seed that differ in the sampling only.

  control  every distinct photo of a dataset has the same chance
  capped   a scene counts as at most 10 photos of its dataset

Everything else is the same in both: start weights (runs/best_500own.pt, trained
on my own photos only, before any public data), data_scene/ (copies removed, no
scene shared with the validation photos), dataset shares, 1,253 photos and the
same number of steps per epoch, loss, augmentation, learning rate and seed. The
last epoch is compared, not the best one, so no result picks the epoch.

Rule, written before the first run (analysis/scene_compare.py --set valid holdout,
once, after both seeds). The capped sampling helps only if, on the 167 photos of
both sets together, the mean gain in people found at 0.30 is at least 5 points,
its range stays above 0, it stays positive without any one of the 10 largest
scenes, both seeds are positive and the two sets agree in sign. Anything else is
"not shown". Precision for people and AP50 for hats and vests are reported with
their ranges: these photos are too few to prove that they fell by less than 1 or
2 points. Exploratory: after this the holdout is used up.

Usage (from the unzipped project folder, on a GPU):
  python experiments/scenes.py            # seed 42: both runs, then seed 43
  python experiments/scenes.py --quick    # one tiny epoch each, to check that everything runs
Results: scenes_results.zip, written again after every run. With two GPUs a pair
runs side by side. Scoring is done later on the CPU with analysis/scene_compare.py.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round1 import run  # noqa: E402
from round2 import EPOCH, MIX  # noqa: E402

START, DATA = "runs/best_500own.pt", "data_scene/annotations.json"
FILES = (START, DATA, "data_scene/val_files.json", "train.py", "dataset.py")
ARMS, SEEDS, CAP, EPOCHS, LIMIT_HOURS = {"control": "0", "capped": "10"}, (42, 43), "10", "100", 10.0
KAGGLE_OUTPUT, PACKING = Path("/kaggle/working"), threading.Lock()


def options(arm, seed, out, quick=False):
    """train.py options of one run; only --scene-cap, --seed and --out differ between runs."""
    return ["--annotations", DATA, "--images", "data/images", "--init", START, "--epochs", "1" if quick else EPOCHS, "--patience", EPOCHS,
            "--lr", "5e-4", "--copy-paste", "0.5", "--mosaic", "0.5", "--batch-size", "8", "--workers", "2", "--size-loss", "l1",
            "--mix", MIX, "--epoch-size", "16" if quick else EPOCH, *(["--size", "256"] if quick else []),
            "--scene-cap", ARMS[arm], "--seed", str(seed), "--out", str(out)]


def check_files():
    """Every file both arms share is the one the package was made with."""
    known = json.loads(Path("PACKAGE.json").read_text(encoding="utf-8"))
    for name in FILES:
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != known.get(name):
            raise SystemExit(f"{name} is not the file of this package")
    return {name: known[name] for name in FILES}


def pack(root, record):
    with PACKING:
        (root / "scenes_runs.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        files = [root / "scenes_runs.json", *(f for f in sorted(root.glob("runs_*/*")) if f.name in ("last.pt", "metrics.jsonl", "train.log"))]
        target = root / "scenes_results.zip"
        with zipfile.ZipFile(target.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.relative_to(root))
        target.with_suffix(".tmp").replace(target)
        if KAGGLE_OUTPUT.is_dir():
            shutil.copy2(target, KAGGLE_OUTPUT / ("scenes_quick.zip" if root.name == "quick" else target.name))


def one(arm, seed, gpu, root, quick, record, stop_at):
    name, out, begin = f"{arm}_{seed}", root / f"runs_{arm}_{seed}", time.time()
    try:
        if (out / "last.pt").exists() and not quick:
            raise SystemExit(f"{out} exists and is not overwritten")
        out.mkdir(parents=True, exist_ok=True)
        env = None if gpu is None else {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        run([sys.executable, "train.py", *options(arm, seed, out, quick)], out / "train.log", tag=f"[{name}] ", env=env, stop_at=stop_at)
        result = "ok"
    except (SystemExit, Exception) as problem:  # the other runs go on
        result = f"FAILED: {problem}"
    record["runs"][name] = {"result": result, "minutes": round((time.time() - begin) / 60), "scene_cap": ARMS[arm], "seed": seed}
    print(name, result, flush=True)
    pack(root, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    import torch
    gpus, root, begin = torch.cuda.device_count(), Path("quick" if args.quick else "."), time.time()
    root.mkdir(exist_ok=True)
    record = {"files": check_files(), "epochs": EPOCHS, "cap": CAP, "gpus": gpus, "runs": {}}
    longest = 0.0
    for seed in args.seeds:  # a whole pair before the next seed: half a pair cannot be compared
        started = time.time()
        if started - begin + longest > LIMIT_HOURS * 3600:
            print(f"seed {seed} is not started: it might not end before the time limit", flush=True)
            continue
        jobs = [(arm, seed, k if gpus > 1 else None, root, args.quick, record, begin + LIMIT_HOURS * 3600) for k, arm in enumerate(ARMS)]
        if gpus > 1:
            threads = [threading.Thread(target=one, args=job) for job in jobs]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        else:
            for job in jobs:
                one(*job)
        longest = max(longest, time.time() - started)
    print(json.dumps(record["runs"], indent=1), flush=True)
    if any(r["result"] != "ok" for r in record["runs"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
