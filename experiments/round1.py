"""Round 1 on a GPU (Kaggle): two paired runs that differ in one thing only.

  A  the final recipe for 50 more epochs from runs/best.pt   (does more training help?)
  B  the same, with the relative size loss                    (does the size loss help?)

Both start from the same checkpoint, with the same data, epochs, seed and
learning rate. Two paired comparisons on the same photos:
  runs/best.pt vs A  ->  does more training help?     outputs/round1_more_epochs.json
  A vs B             ->  does the size loss help?     outputs/round1_size_loss.json
(B is never judged against runs/best.pt: that would mix two changes.)

Usage (from the unzipped project folder):
  python experiments/round1.py          # A, then B, then compare, then zip
  python experiments/round1.py A        # only A (if a session might time out)
  python experiments/round1.py B
  python experiments/round1.py compare
Results: round1_results.zip (two best.pt files, logs, comparison).
"""
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

RECIPE = ["--annotations", "data_ext/annotations.json", "--init", "runs/best.pt", "--epochs", "50",
          "--lr", "3e-4", "--copy-paste", "0.5", "--mosaic", "0.5", "--batch-size", "8", "--workers", "2",
          "--seed", "42"]
RUNS = {"A": ["--size-loss", "l1", "--out", "runs_A"], "B": ["--size-loss", "relative", "--out", "runs_B"]}


def run(cmd, log, env=None, tag="", stop_at=None):
    """Run a command, keep its whole output in `log`, show the useful lines (after `tag`).
    At the clock time `stop_at` it is stopped, so that there is time left to save results."""
    print(f"{tag}>>", " ".join(cmd), flush=True)
    start = time.time()
    with open(log, "w", encoding="utf-8") as out:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        timer = threading.Timer(max(0, stop_at - start), process.kill) if stop_at else None
        if timer:
            timer.daemon = True
            timer.start()
        for line in process.stdout:
            out.write(line)
            if '"epoch"' in line or "error" in line.lower() or "VALID" in line or "device=" in line:
                print(tag + line.rstrip()[:160], flush=True)
        code = process.wait()
        if timer:
            timer.cancel()
    print(f"{tag}<< exit {code} after {(time.time() - start) / 60:.0f} min", flush=True)
    if code and stop_at and time.time() >= stop_at:
        raise SystemExit("stopped at the time limit; its best checkpoint so far is kept")
    if code:
        raise SystemExit(f"failed, see {log}")


def train(name):
    Path(f"runs_{name}").mkdir(exist_ok=True)
    run([sys.executable, "train.py", *RECIPE, *RUNS[name]], f"runs_{name}/train.log")


PAIRS = {"more_epochs": ("runs/best.pt", "runs_A/best.pt"), "size_loss": ("runs_A/best.pt", "runs_B/best.pt")}


def compare():
    for name, (first, second) in PAIRS.items():
        if Path(first).exists() and Path(second).exists():
            run([sys.executable, "analysis/compare_models.py", first, second, "--out", f"outputs/round1_{name}.json"],
                f"compare_{name}.log")
        else:
            print(f"skipping {name}: {first} or {second} missing", flush=True)


def pack():
    with zipfile.ZipFile("round1_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in RUNS:
            for f in ("best.pt", "metrics.jsonl", "train.log"):
                if Path(f"runs_{name}/{f}").exists():
                    z.write(f"runs_{name}/{f}")
        for f in ("outputs/round1_more_epochs.json", "outputs/round1_size_loss.json",
                  "compare_more_epochs.log", "compare_size_loss.log"):
            if Path(f).exists():
                z.write(f)
    print("wrote round1_results.zip", flush=True)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["A", "B", "compare"]
    for step in steps:
        train(step) if step in RUNS else compare()
    pack()
