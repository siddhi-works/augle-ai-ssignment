"""Runs one session on Kaggle without anybody watching: python run_plan.py SESSION. Needs only the public COCO 2017 photos.

1. checks GPU, photos and disk, 2. tries every arm for a few steps, 3. trains one run after the other.
A run that stops by an error is started again from its last saved state, at most twice. A failed run never stops the others.
STATUS.txt says in plain words what happened. Runs that are not finished go on in the next session, if its output is attached as input.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

START, LIMIT = time.time(), float(os.environ.get("PLAN_HOURS", 11.4))  # Kaggle ends a session after 12 hours and may then lose the output
ROUNDS12 = int(os.environ.get("PLAN_SHORT", 14600))
SCORING = float(os.environ.get("PLAN_SCORING", 0.2))  # hours for scoring one run
FOUR = {"old": [], "fit": ["--value", "fit"], "chosen": ["--cells", "chosen"], "both": ["--cells", "chosen", "--value", "fit"]}
SESSIONS = {f"four_{seed}": [(f"{name}_{seed}", [*extra, "--steps", str(ROUNDS12), "--seed", str(seed)]) for name, extra in FOUR.items()] for seed in (1, 2, 3)}
REASONS = {3: "not finished, goes on in the next session", 4: "stopped: this way does not learn (a result, not a fault)", 5: "stopped: the numbers exploded", 6: "stopped: too many photos could not be read"}
OUT = Path(os.environ.get("PLAN_OUT", "/kaggle/working"))
left = lambda: LIMIT - (time.time() - START) / 3600
status = {}


def say(*words):
    line = f"[{(time.time() - START) / 60:.0f} min] " + " ".join(map(str, words))
    print(line, flush=True)
    with open(OUT / "STATUS.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def stop(text):
    say("STOPPED EARLY.", text, "Please send STATUS.txt back.")
    sys.exit(1)


def find_coco():
    for folder, inside, _ in os.walk(os.environ.get("PLAN_INPUT", "/kaggle/input")):
        if {"train2017", "val2017", "annotations"} <= set(inside):
            return Path(folder)
        inside[:] = [n for n in inside if n not in ("train2017", "val2017", "test2017", "unlabeled2017")]
    stop("COCO 2017 is not attached: Add Input, search for coco-2017-dataset by awsaf49.")


def check_photos(coco):
    for part in ("train2017", "val2017"):
        names = {i["file_name"] for i in json.loads((coco / "annotations" / f"instances_{part}.json").read_text())["images"]}
        missing = names - set(os.listdir(coco / part))
        if missing:
            stop(f"{len(missing)} photos of {part} are missing.")


def warm_up(coco):
    """The input drive is slow the first time a photo is read."""
    def read(path):
        with open(path, "rb") as f:
            while f.read(1 << 20):
                pass
    with ThreadPoolExecutor(24) as pool:
        list(pool.map(read, sorted((coco / "train2017").iterdir())))


def earlier(name):
    """Takes over a finished or half finished run from an attached output of an earlier session."""
    for folder, inside, files in os.walk(os.environ.get("PLAN_INPUT", "/kaggle/input")):
        inside[:] = [n for n in inside if n not in ("train2017", "val2017", "test2017", "unlabeled2017", "trial")]
        if Path(folder).name == name and {"score.json", "state.pt", "last.pt"} & set(files) and not (OUT / name).exists():
            shutil.copytree(folder, OUT / name)
            say(name, "taken over from an earlier session")
            return


def run(command, name):
    """0 finished, or the code of the reason. Errors are tried again from the saved state."""
    for attempt in range(3):
        code = subprocess.call(command(left()))
        exact = OUT / name / "exit.txt"  # torchrun hides the code of its children
        code = int(exact.read_text()) if code and exact.exists() else code
        exact.unlink(missing_ok=True)
        if code in (0, *REASONS):
            return code
        say(f"{name}: error {code} in attempt {attempt + 1}", "trying again from the last saved state" if attempt < 2 else "giving up this run")
        if left() < 0.3:
            return code
    return code


def main(session):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    runs, any_gpu = SESSIONS[session], "PLAN_ANY_GPU" in os.environ
    gpus = torch.cuda.device_count()
    say("session", session, "|", gpus, "GPU", [torch.cuda.get_device_name(k) for k in range(gpus)])
    if gpus != 2 and not any_gpu:
        stop("Please choose the accelerator GPU T4 x2.")
    if shutil.disk_usage(OUT).free < 4e9:
        stop("Less than 4 GB of disk are free.")
    coco = find_coco()
    check_photos(coco)
    for name, _ in runs:
        earlier(name)
    get = os.environ.get
    start = [sys.executable, *(["-m", "torch.distributed.run", "--nproc_per_node", str(gpus)] if gpus > 1 else []), "train_arm.py", "--coco", str(coco),
             "--batch", get("PLAN_BATCH", "48"), "--workers", get("PLAN_WORKERS", "2"), "--size", get("PLAN_SIZE", "384")]
    val = ["--val-limit", get("PLAN_VAL", "0"), "--least", get("PLAN_LEAST", "0.01")]

    def with_steps(options, steps):
        k = options.index("--steps") + 1
        return [*options[:k], str(steps), *options[k + 1:]]
    good = []
    for name, options in runs:  # a short trial with scoring
        shutil.rmtree(OUT / "trial" / name, ignore_errors=True)
        trial = [*start, *with_steps(options, get("PLAN_TRIAL_STEPS", "40")), "--limit", get("PLAN_TRIAL", "4000"), "--val-limit", "64", "--least", "0", "--hours", "0.5", "--out", str(OUT / "trial" / name)]
        ok = subprocess.call(trial) == 0 and (OUT / "trial" / name / "score.json").exists()
        say("trial of", name, "works" if ok else "FAILS, this run is left out")
        status[name] = "waiting" if ok else "left out, its trial failed"
        good += [(name, options)] * ok
    shutil.rmtree(OUT / "trial", ignore_errors=True)
    if not good:
        stop("No run works.")
    warm_up(coco)
    say("all training photos read once")
    for number, (name, options) in enumerate(good):
        if (OUT / name / "score.json").exists():
            status[name] = "finished"
            continue
        if left() < 0.5 + SCORING and not any_gpu:
            status[name] = "not started, no time left"
            continue
        code = run(lambda hours: [*start, *options, *val, "--hours", f"{max(0.001, hours - SCORING):.3f}", "--out", str(OUT / name)], name)
        done = (OUT / name / "score.json").exists()
        status[name] = "finished" if done else REASONS.get(code, f"failed with error {code}")
        say(name, status[name], (OUT / name / "score.json").read_text().replace("\n", "") if done else "")
        (OUT / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    say("END.", " | ".join(f"{n}: {s}" for n, s in status.items()))
    say("Please share this notebook with its output.")


if __name__ == "__main__":
    main(sys.argv[1])
