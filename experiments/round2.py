"""Round 2 in one Kaggle GPU session: teacher, relabelling, and our CNN on more data.

Steps, most valuable first (each one is zipped as soon as it ends, so a
session that stops early still leaves results):
  T  teacher: RT-DETR-R18 (COCO + Objects365) fine-tuned on photos whose three
     classes were labelled by people; then it predicts the test photos, the
     Atharion validation photos and all my own photos
  R  relabel my own photos: teacher and DINO agree -> box; teacher sure -> box;
     otherwise "don't know" (relabel.py); writes data_mix_relabel
  D  my CNN on the mixed data with the relabelled own photos: the candidate
  A  my CNN, round 1 A's recipe on the old data: the control
  C  my CNN on the mixed data with the old own labels: splits D's gain into
     "more data" and "better labels"
  compare  paired comparisons on the same test photos (compare_models.py)

My CNN runs (A, C, D) share round 1's recipe: from runs/best.pt, 50 epochs,
same seed, and 1,253 photos per epoch, so the step count and the learning-rate
schedule are the same. Only the data changes.

Usage (from the unzipped project folder, internet on for the teacher's weights):
  python experiments/round2.py              # T R D A C compare
  python experiments/round2.py A compare    # some steps only
  python experiments/round2.py --quick      # every step in a few minutes, on a handful of photos
Results: round2_results.zip (--quick writes only inside quick/, so it never mixes with a real run;
its scores mean nothing, it only shows that every step runs).

With two GPUs (Kaggle's "T4 x2") the steps run in two lanes at the same time:
T R D on the first, A C on the second; the comparisons wait for both.
A failed step does not stop the others. No new training starts when it might not
end within 10 hours; one still running then is stopped and its best checkpoint kept.
On Kaggle the result zip is also copied to /kaggle/working, the only folder that is
kept; the project itself runs elsewhere.
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round1 import RECIPE, run  # noqa: E402  (same recipe and logging as round 1)

# -------------------------------------------------------------------- settings
# SH17 gets a large share for its caps, sun hats and turbans: the final model calls
# many of them hard hats (analysis/false_hats.py)
MIX = "own=0.20,atharion=0.37,chv=0.13,sh17=0.22,hfppe=0.08"
EPOCH = "1253"  # round 1 A's training photos (1,423 minus 170 validation)
LIMIT_HOURS = 10.0  # Kaggle allows 12, but runs were cancelled at about 11 and then may lose their output
KAGGLE_OUTPUT = Path("/kaggle/working")
NEEDS = {"R": "T", "D": "R"}  # never build on what a failed step left behind
# teacher, relabel, CNN on new data and labels, control CNN, CNN on new data with old labels
STEPS = ["T", "R", "D", "A", "C", "compare"]
LANES = (("T", "R", "D"), ("A", "C"))  # D needs R, R needs T; A and C need nothing


class Paths:
    """Where everything goes; --quick puts all of it in its own folder."""

    def __init__(self, quick):
        self.root = Path("quick" if quick else ".")
        self.data = {"A": "data_ext/annotations.json", "C": "data_mix/annotations.json",
                     "D": self.at("data_mix_relabel/annotations.json")}
        self.teacher = self.at("outputs/teacher")
        self.pairs = {"mix": (self.best("A"), self.best("C")),            # more data
                      "relabel": (self.best("C"), self.best("D")),        # better own labels
                      "candidate": (self.best("A"), self.best("D")),      # both together
                      "teacher": (self.best("A"), self.teacher + "/teacher_{set}.json")}

    def at(self, name):
        return (self.root / name).as_posix()

    def best(self, name):
        return self.at(f"runs_{name}/best.pt")


# ------------------------------------------------------------------- the steps
def recipe_with(**changes):
    """Round 1's training options with some of them changed or added."""
    args = list(RECIPE)
    for key, value in changes.items():
        flag = "--" + key.replace("_", "-")
        if flag in args:
            args[args.index(flag) + 1] = value
        else:
            args += [flag, value]
    return args


def student(name, where, quick, **run_options):
    """Train our CNN on data A, C or D."""
    if not Path(where.data[name]).exists():
        raise SystemExit(f"{where.data[name]} is missing (did step R run?)")
    out = Path(where.at(f"runs_{name}"))
    out.mkdir(parents=True, exist_ok=True)
    extra = {} if name == "A" else {"mix": MIX, "epoch_size": EPOCH}
    if quick:
        extra.update(epochs="1", size="256", limit="16" if name == "A" else "300")
        if name != "A":
            extra["epoch_size"] = "16"
    args = recipe_with(annotations=where.data[name], images="data/images", size_loss="l1", out=str(out), **extra)
    run([sys.executable, "train.py", *args], out / "train.log", **run_options)


def teacher(where, quick, model, **run_options):
    """Fine-tune the pretrained detector, then let it predict."""
    out = Path(where.at("runs_teacher"))
    out.mkdir(parents=True, exist_ok=True)
    size = ["--epochs", "1", "--epoch-size", "16", "--limit", "60", "--size", "320"] if quick else ["--epochs", "20"]
    run([sys.executable, "teacher.py", "train", "--annotations", "data_mix/annotations.json", "--images", "data/images",
         "--out", str(out), "--batch-size", "8", *size, *(["--model", model] if model else [])], out / "train.log", **run_options)
    run([sys.executable, "teacher.py", "predict", "--weights", str(out / "best"), "--out", where.teacher,
         *(["--limit", "12"] if quick else [])], out / "predict.log", **run_options)


def relabel(where, **run_options):
    """New labels for the own photos, and the mixed training file that uses them."""
    run([sys.executable, "relabel.py", "--teacher", where.teacher, "--apply", "data_mix/annotations.json",
         "--apply-out", where.at("data_mix_relabel"), "--out", where.at("data_relabel"),
         "--report", where.at("outputs/relabel.json")], where.at("relabel.log"), **run_options)


def compare(where, quick, **run_options):
    """Score every pair of models on the same test photos, then count false hard hats."""
    for name, (first, second) in where.pairs.items():
        if Path(first).exists() and Path(second.format(set="own31_hand")).exists():
            run([sys.executable, "analysis/compare_models.py", first, second, "--out",
                 where.at(f"outputs/round2_{name}.json"), *(["--limit", "12"] if quick else [])],
                where.at(f"compare_{name}.log"), **run_options)
        else:
            print(f"skipping {name}: {first} or {second} missing", flush=True)
    models = [where.best(name) for name in "ACD" if Path(where.best(name)).exists()]
    if Path(where.teacher + "/teacher_sh17_val.json").exists():
        models.append(where.teacher + "/teacher_{set}.json")
    if models:  # caps and other hats called hard hats: mAP does not show this
        run([sys.executable, "analysis/false_hats.py", "runs/best.pt", *models, "--out",
             where.at("outputs/round2_false_hats.json"), *(["--limit", "12"] if quick else [])],
            where.at("compare_false_hats.log"), **run_options)


# --------------------------------------------------- results and running order
PACKING = threading.Lock()


def pack(where):
    """Put models, logs and reports of all steps so far into one zip."""
    keep = ["runs_A", "runs_C", "runs_D", "runs_teacher", "outputs/teacher", "data_relabel"]
    target = where.root / "round2_results.zip"
    partial = target.with_suffix(".tmp")
    with PACKING:  # the two lanes share one zip
        files = [f for folder in keep for f in sorted((where.root / folder).rglob("*"))
                 if f.is_file() and "tb" not in f.parts]
        files += [f for f in (where.root / "outputs/relabel.json", where.root / "relabel.log") if f.exists()]
        files += sorted(where.root.glob("compare_*.log")) + sorted((where.root / "outputs").glob("round2_*.json"))
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.relative_to(where.root))
        partial.replace(target)  # stopping in the middle keeps the previous zip
        if KAGGLE_OUTPUT.is_dir():
            shutil.copy2(target, KAGGLE_OUTPUT / ("quick_check.zip" if where.root.name == "quick" else target.name))
        print(f"wrote {target} ({len(files)} files)", flush=True)


def show_end(log, lines=15):
    """The last lines of a log, to see why a step failed."""
    if Path(log).exists():
        print("\n".join(Path(log).read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]), flush=True)


class Session:
    """Runs the steps, remembers their results and watches the time."""

    def __init__(self, args, where):
        self.args, self.where = args, where
        self.start, self.longest, self.results = time.time(), 0.0, {}

    def step(self, step, gpu=None):
        """One step on one GPU. A failure is written down, not raised."""
        begin, quick, where = time.time(), self.args.quick, self.where
        run_options = {"tag": f"[{step}] ", "env": None if gpu is None else {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}}
        if step != "compare":
            run_options["stop_at"] = self.start + LIMIT_HOURS * 3600
        if step in "DAC" and begin - self.start + self.longest > LIMIT_HOURS * 3600:
            self.results[step] = "skipped: it might not end before the time limit"
            return
        try:
            before = self.results.get(NEEDS.get(step, ""), "ok")
            if not before.startswith("ok"):
                raise SystemExit(f"step {NEEDS[step]} did not finish")
            if step == "T":
                teacher(where, quick, self.args.teacher_model, **run_options)
            elif step == "R":
                relabel(where, **run_options)
            elif step == "compare":
                compare(where, quick, **run_options)
            else:
                student(step, where, quick, **run_options)
                self.longest = max(self.longest, time.time() - begin)
            result = "ok"
        except (SystemExit, Exception) as problem:  # say why, then go on with the other steps
            result = f"FAILED: {problem}"
            print(f"step {step} failed: {problem}", flush=True)
            if "see " in str(problem):
                show_end(str(problem).split("see ", 1)[1])
        self.results[step] = f"{result} ({(time.time() - begin) / 60:.0f} min)"
        (where.root / "outputs").mkdir(exist_ok=True)
        (where.root / "outputs/round2_steps.json").write_text(json.dumps(self.results, indent=1), encoding="utf-8")
        pack(where)  # after every step: an early stop still leaves results

    def lane(self, steps, gpu):
        """Several steps one after another on the same GPU."""
        for step in steps:
            self.step(step, gpu)


# ------------------------------------------------------------------------- run
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", help="from T R D A C compare (default: all, in this order)")
    parser.add_argument("--quick", action="store_true", help="a few photos per step, to check that everything runs")
    parser.add_argument("--teacher-model", default="", help="other start weights for the teacher (a folder works offline)")
    parser.add_argument("--lanes", type=int, choices=(1, 2), help="default: 2 with two GPUs, else 1")
    args = parser.parse_args()
    order = args.steps or STEPS
    if unknown := set(order) - set(STEPS):
        raise SystemExit(f"unknown steps {sorted(unknown)}")
    import torch
    gpus = torch.cuda.device_count()
    where = Paths(args.quick)
    where.root.mkdir(exist_ok=True)
    session = Session(args, where)
    if (args.lanes or (2 if gpus > 1 else 1)) == 2:
        print(f"two lanes at once, {gpus} GPUs", flush=True)
        threads = [threading.Thread(target=session.lane, args=([s for s in order if s in lane], gpu if gpus > 1 else None))
                   for gpu, lane in enumerate(LANES)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        order = [s for s in order if s == "compare"]
    session.lane(order, None)
    print("\n".join(f"{step}: {result}" for step, result in session.results.items()), flush=True)
    if any("FAILED" in r for r in session.results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
