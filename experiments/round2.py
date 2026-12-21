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

Second session, after the first teacher collapsed (transformers 5.5.0 loss bug, fixed in teacher.py):
  T2  the same teacher settings with the corrected loss; a broken one stops after epoch 3
  R2  relabel my own photos with it
  Q2  which labels may be used? qualify.py decides per class; what fails stays "don't know".
      Without usable hard hats or vests D2 does not start
  D2  D again with these labels: same start weights, data mix, seed and settings, and copy-paste
      switched off, because in D no photo was left that could give people to paste
  compare2  D2 and the new teacher against D and A, then the count of false hard hats
All of it goes to new folders ending in 2. The models A, C and D are only read: their fingerprints
are checked before and after. Every step writes down the fingerprints of its files, and the next one
refuses files that are missing, older or changed.

Usage (from the unzipped project folder, internet on for the teacher's weights):
  python experiments/round2.py              # T R D A C compare
  python experiments/round2.py A compare    # some steps only
  python experiments/round2.py --quick      # every step in a few minutes, on a handful of photos
Results: round2_results.zip (--quick writes only inside quick/, so it never mixes with a real run;
its scores mean nothing, it only shows that every step runs).
Second session: python experiments/round2.py T2 R2 Q2 D2 compare2   -> round2_d2_results.zip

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
import qualify  # noqa: E402
from round1 import RECIPE, run  # noqa: E402  (same recipe and logging as round 1)

# -------------------------------------------------------------------- settings
# SH17 gets a large share for its caps, sun hats and turbans: the final model calls
# many of them hard hats (analysis/false_hats.py)
MIX = "own=0.20,atharion=0.37,chv=0.13,sh17=0.22,hfppe=0.08"
EPOCH = "1253"  # round 1 A's training photos (1,423 minus 170 validation)
LIMIT_HOURS = 10.0  # Kaggle allows 12, but runs were cancelled at about 11 and then may lose their output
KAGGLE_OUTPUT = Path("/kaggle/working")
NEEDS = {"R": "T", "D": "R", "R2": "T2", "Q2": "R2", "D2": "Q2"}  # never build on what a failed step left behind
# teacher, relabel, CNN on new data and labels, control CNN, CNN on new data with old labels
STEPS = ["T", "R", "D", "A", "C", "compare"]
SECOND = ["T2", "R2", "Q2", "D2", "compare2"]
LANES = (("T", "R", "D", "T2", "R2", "Q2", "D2"), ("A", "C"))  # D needs R, R needs T; A and C need nothing
STUDENTS = ("A", "C", "D", "D2")
TEACHER_SETS = ("own31_hand", "atharion_test", "sfchd_unseen", "sh17_val", "atharion_valid", "own_all")
# Fingerprints of the models the second session builds on: the start weights of A, C and D, then those three
FIXED = {"runs/best.pt": "2d5b06e75848d5c206a6b7ae65629220e84f92e9752fa41fa57f14e60083dde8",
         "runs_A/best.pt": "c46a7a82017ef3aca148bbd96cd3ea4fd7033bd8b6fa80baff74e148040f9c50",
         "runs_C/best.pt": "d4c592dc3b147e01dba796948b4150b1a77e3be98d2d236d0094bab692c9b6bd",
         "runs_D/best.pt": "413c53fdbf3ae40497c8fe5495a6a1443bb43348c41f2b534d7e4d0b48c630f3"}


class Paths:
    """Where everything goes; --quick puts all of it in its own folder."""

    def __init__(self, quick):
        self.root = Path("quick" if quick else ".")
        self.data = {"A": "data_ext/annotations.json", "C": "data_mix/annotations.json",
                     "D": self.at("data_mix_relabel/annotations.json"),
                     "D2": self.at("data_mix_qualified2/annotations.json")}
        self.teacher = self.at("outputs/teacher")
        self.pairs = {"mix": (self.best("A"), self.best("C")),            # more data
                      "relabel": (self.best("C"), self.best("D")),        # better own labels
                      "candidate": (self.best("A"), self.best("D")),      # both together
                      "teacher": (self.best("A"), self.teacher + "/teacher_{set}.json")}
        self.teacher2 = self.at("outputs/teacher2")
        new_teacher = self.teacher2 + "/teacher_{set}.json"  # A and D come from the first session, also in --quick
        self.pairs2 = {"d2_against_d": ("runs_D/best.pt", self.best("D2")),
                       "d2_against_a": ("runs_A/best.pt", self.best("D2")),
                       "teacher2_against_d": ("runs_D/best.pt", new_teacher)}
        self.record = Path(self.at("outputs/round2_d2_files.json"))  # fingerprints of the second session's files
        self.report2 = self.at("outputs/round2_d2_qualification.json")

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
    if not quick and (out / "best.pt").exists():
        raise SystemExit(f"{out}/best.pt exists and is not overwritten")
    out.mkdir(parents=True, exist_ok=True)
    extra = {} if name == "A" else {"mix": MIX, "epoch_size": EPOCH}
    if name == "D2":
        extra["copy_paste"] = "0.0"
    if quick:
        extra.update(epochs="1", size="256", limit="16" if name == "A" else "300")
        if name != "A":
            extra["epoch_size"] = "16"
    args = recipe_with(annotations=where.data[name], images="data/images", size_loss="l1", out=str(out), **extra)
    run([sys.executable, "train.py", *args], out / "train.log", **run_options)


def teacher(where, quick, model, folder="runs_teacher", predictions=None, **run_options):
    """Fine-tune the pretrained detector, then let it predict."""
    out = Path(where.at(folder))
    out.mkdir(parents=True, exist_ok=True)
    size = ["--epochs", "1", "--epoch-size", "16", "--limit", "60", "--size", "320"] if quick else ["--epochs", "20"]
    run([sys.executable, "teacher.py", "train", "--annotations", "data_mix/annotations.json", "--images", "data/images",
         "--out", str(out), "--batch-size", "8", *size, *(["--model", model] if model else [])], out / "train.log", **run_options)
    run([sys.executable, "teacher.py", "predict", "--weights", str(out / "best"), "--out", predictions or where.teacher,
         *(["--limit", "12"] if quick else [])], out / "predict.log", **run_options)


def relabel(where, number="", **run_options):
    """New labels for the own photos, and the mixed training file that uses them."""
    run([sys.executable, "relabel.py", "--teacher", where.at(f"outputs/teacher{number}"), "--apply", "data_mix/annotations.json",
         "--apply-out", where.at(f"data_mix_relabel{number}"), "--out", where.at(f"data_relabel{number}"),
         "--report", where.at(f"outputs/relabel{number}.json")], where.at(f"relabel{number}.log"), **run_options)


# The second session: every step works in fresh folders and accepts only the files the step before it wrote down
def check_fixed():
    """The start weights and the models A, C and D are exactly the known ones."""
    for path, known in FIXED.items():
        if not Path(path).exists():
            raise SystemExit(f"{path} is missing; use the package made for the second session")
        if qualify.sha(path) != known:
            raise SystemExit(f"{path} is not the model of the first session")


def set_aside(*paths):
    """Rename what an earlier try left, so its files cannot mix with new ones. Nothing is deleted."""
    for path in map(Path, paths):
        if path.exists():
            number = next(n for n in range(1, 1000) if not path.with_name(f"{path.name}.old{n}").exists())
            path.rename(path.with_name(f"{path.name}.old{number}"))


def read_record(where):
    return json.loads(where.record.read_text(encoding="utf-8")) if where.record.exists() else {}


def begin(where, step):
    """Forget this step and all later ones: until they end again, their files do not count."""
    record = read_record(where)
    for later in SECOND[SECOND.index(step):]:
        record.pop(later, None)
    where.record.parent.mkdir(parents=True, exist_ok=True)
    where.record.write_text(json.dumps(record, indent=1), encoding="utf-8")


def write_down(where, step, files, **facts):
    missing = [str(f) for f in files if not Path(f).exists()]
    if missing:
        raise SystemExit(f"step {step} ended without {missing}")
    record = read_record(where)
    record[step] = {"files": {Path(f).as_posix(): qualify.sha(f) for f in files}, **facts}
    where.record.write_text(json.dumps(record, indent=1), encoding="utf-8")


def accept(where, step):
    """The record of an earlier step, if all its files are still exactly what it wrote."""
    record = read_record(where).get(step)
    if record is None:
        raise SystemExit(f"step {step} has not finished here; older files are not used")
    for path, known in record["files"].items():
        if not Path(path).exists() or qualify.sha(path) != known:
            raise SystemExit(f"{path} is not the file step {step} wrote")
    return record


def second_session(step, where, quick, model, **run_options):
    """One step of T2 R2 Q2 D2. Returns None, or why D2 may not start."""
    begin(where, step)
    mixed = [where.at("data_mix_relabel2/annotations.json"), where.at("data_mix_relabel2/val_files.json")]
    if step == "T2":
        set_aside(where.at("runs_teacher2"), where.teacher2)
        teacher(where, quick, model, folder="runs_teacher2", predictions=where.teacher2, **run_options)
        write_down(where, step, ["teacher.py", "data_mix/annotations.json", "data_mix/val_files.json",
                                 where.at("runs_teacher2/best/model.safetensors"),
                                 *(f"{where.teacher2}/teacher_{name}.json" for name in TEACHER_SETS)])
    elif step == "R2":
        accept(where, "T2")
        set_aside(where.at("data_relabel2"), where.at("data_mix_relabel2"), where.at("outputs/relabel2.json"))
        relabel(where, "2", **run_options)
        write_down(where, step, [*mixed, where.at("data_relabel2/own.json"), where.at("outputs/relabel2.json")])
    elif step == "Q2":
        accept(where, "T2"), accept(where, "R2")
        qualified = where.at("data_mix_qualified2")
        set_aside(qualified, where.report2)
        decision = qualify.check(where.teacher2, where.at("data_relabel2"), where.at("outputs/relabel2.json"),
                                 where.at("data_mix_relabel2"), qualified, where.report2)
        for name, verdict in decision.items():
            print(f"[Q2] {name}: {'used' if verdict['use'] else 'NOT USED'}", flush=True)
            for kind in ("blockers", "warnings"):
                for text in verdict[kind]:
                    print(f"[Q2]   {kind[:-1]}: {text}", flush=True)
        write_down(where, step, [where.report2, where.data["D2"], qualified + "/val_files.json"], qualified=qualify.ready(decision))
        return None if qualify.ready(decision) else "neither hard hats nor vests: " + "; ".join(
            f"{name}: {text}" for name in ("hard hat", "safety vest") for text in decision[name]["blockers"])
    elif step == "D2":
        accept(where, "T2"), accept(where, "R2")
        if not accept(where, "Q2")["qualified"] and not quick:
            raise SystemExit("the new labels did not qualify")
        check_fixed()  # D2 starts from the same weights as D
        set_aside(where.at("runs_D2"))
        student("D2", where, quick, **run_options)
        write_down(where, step, [where.best("D2")], start_weights=FIXED["runs/best.pt"])


def compare(where, quick, second=False, **run_options):
    """Score every pair of models on the same test photos, then count false hard hats."""
    if second:  # only what this session finished; never an older file
        done = [s for s in ("T2", "D2") if s in read_record(where)]
        for step in done:
            accept(where, step)
        pairs = {k: v for k, v in where.pairs2.items() if ("T2" if k.startswith("teacher") else "D2") in done}
    else:
        pairs = where.pairs
    for name, (first, second_model) in pairs.items():
        if Path(first).exists() and Path(second_model.format(set="own31_hand")).exists():
            run([sys.executable, "analysis/compare_models.py", first, second_model, "--out",
                 where.at(f"outputs/round2_{name}.json"), *(["--limit", "12"] if quick else [])],
                where.at(f"compare_{name}.log"), **run_options)
        else:
            print(f"skipping {name}: {first} or {second_model} missing", flush=True)
    if second:
        models = ["runs_A/best.pt", "runs_C/best.pt", "runs_D/best.pt", *(model for _, model in pairs.values())]
        models = list(dict.fromkeys(models))
    else:
        models = [where.best(name) for name in "ACD" if Path(where.best(name)).exists()]
        if Path(where.teacher + "/teacher_sh17_val.json").exists():
            models.append(where.teacher + "/teacher_{set}.json")
    if models:  # caps and other hats called hard hats: mAP does not show this
        run([sys.executable, "analysis/false_hats.py", "runs/best.pt", *models, "--out",
             where.at(f"outputs/round2_{'d2_' if second else ''}false_hats.json"), *(["--limit", "12"] if quick else [])],
            where.at(f"compare_{'d2_' if second else ''}false_hats.log"), **run_options)
    if second:
        check_fixed()  # A, C and D are still untouched


# --------------------------------------------------- results and running order
PACKING = threading.Lock()


def pack(where, second=False):
    """Put models, logs and reports of all steps so far into one zip."""
    keep = (["runs_teacher2", "runs_D2", "outputs/teacher2", "data_relabel2"] if second else
            ["runs_A", "runs_C", "runs_D", "runs_teacher", "outputs/teacher", "data_relabel"])
    number = "2" if second else ""
    target = where.root / ("round2_d2_results.zip" if second else "round2_results.zip")
    partial = target.with_suffix(".tmp")
    with PACKING:  # the two lanes share one zip
        files = [f for folder in keep for f in sorted((where.root / folder).rglob("*"))
                 if f.is_file() and "tb" not in f.parts]
        files += [f for f in (where.root / f"outputs/relabel{number}.json", where.root / f"relabel{number}.log") if f.exists()]
        files += sorted(where.root.glob("compare_*.log")) + sorted((where.root / "outputs").glob("round2_*.json"))
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files:
                z.write(f, f.relative_to(where.root))
        partial.replace(target)  # stopping in the middle keeps the previous zip
        if KAGGLE_OUTPUT.is_dir():
            shutil.copy2(target, KAGGLE_OUTPUT / (f"quick_check{number}.zip" if where.root.name == "quick" else target.name))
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
        second = step in SECOND
        if step not in ("compare", "compare2"):
            run_options["stop_at"] = self.start + LIMIT_HOURS * 3600
        if step in STUDENTS and begin - self.start + self.longest > LIMIT_HOURS * 3600:
            self.results[step] = "skipped: it might not end before the time limit"
            return
        blocked = None
        try:
            before = self.results.get(NEEDS.get(step, ""), "ok")
            if before.startswith("NOT QUALIFIED"):
                self.results[step] = "not started: the new labels did not qualify"
                return
            if not before.startswith("ok"):
                raise SystemExit(f"step {NEEDS[step]} did not finish")
            if step == "T":
                teacher(where, quick, self.args.teacher_model, **run_options)
            elif step == "R":
                relabel(where, **run_options)
            elif step in ("compare", "compare2"):
                compare(where, quick, second, **run_options)
            elif second:
                blocked = second_session(step, where, quick, self.args.teacher_model, **run_options)
            else:
                student(step, where, quick, **run_options)
                self.longest = max(self.longest, time.time() - begin)
            result = "ok" if not blocked else f"ok (--quick goes on although: {blocked})" if quick else f"NOT QUALIFIED: {blocked}"
        except (SystemExit, Exception) as problem:  # say why, then go on with the other steps
            result = f"FAILED: {problem}"
            print(f"step {step} failed: {problem}", flush=True)
            if "see " in str(problem):
                show_end(str(problem).split("see ", 1)[1])
        self.results[step] = f"{result} ({(time.time() - begin) / 60:.0f} min)"
        (where.root / "outputs").mkdir(exist_ok=True)
        (where.root / f"outputs/round2_{'d2_' if second else ''}steps.json").write_text(json.dumps(self.results, indent=1), encoding="utf-8")
        pack(where, second)  # after every step: an early stop still leaves results

    def lane(self, steps, gpu):
        """Several steps one after another on the same GPU."""
        for step in steps:
            self.step(step, gpu)


# ------------------------------------------------------------------------- run
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", help="from T R D A C compare (default: all, in this order), or from T2 R2 Q2 D2 compare2")
    parser.add_argument("--quick", action="store_true", help="a few photos per step, to check that everything runs")
    parser.add_argument("--teacher-model", default="", help="other start weights for the teacher (a folder works offline)")
    parser.add_argument("--lanes", type=int, choices=(1, 2), help="default: 2 with two GPUs, else 1")
    args = parser.parse_args()
    order = args.steps or STEPS
    if unknown := set(order) - set(STEPS + SECOND):
        raise SystemExit(f"unknown steps {sorted(unknown)}")
    if set(order) & set(SECOND):
        if set(order) & set(STEPS):
            raise SystemExit("run the first and the second session separately")
        order = [s for s in SECOND if s in order]
        check_fixed()  # before any GPU time is spent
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
        order = [s for s in order if s.startswith("compare")]
    session.lane(order, None)
    print("\n".join(f"{step}: {result}" for step, result in session.results.items()), flush=True)
    if any("FAILED" in r for r in session.results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
