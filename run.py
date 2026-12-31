"""Runs the training on your own Kaggle account, from your own terminal.

    python run.py check      is everything ready? starts nothing
    python run.py start 2    starts training number 2 (about 10 GPU hours)
    python run.py status 2   is it running, finished or stopped?
    python run.py get 2      downloads the result and packs it into one zip file

It uses the official Kaggle program and the login you made with it. It never reads, shows or sends a password or token.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["detector_v2.py", "pretrain_v2.py", "targets.py", "mixed.py", "loop.py", "train_arm.py", "people.py", "judge.py", "run_plan.py"]
PHOTOS = "awsaf49/coco-2017-dataset"
NUMBERS, WAYS = ("2",), ("old", "fit", "chosen", "both")
NEEDED, LIMIT = 10.5, 11.9  # GPU hours: what must be left before the start, and when Kaggle ends the run at the latest
CHECK = """
for name, known_sum in known.items():
    body = pathlib.Path(name).read_text(encoding='utf-8').strip()
    assert hashlib.sha256(body.encode()).hexdigest()[:16] == known_sum, f'{name} was changed'
try:
    import pycocotools
except ImportError:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pycocotools'])
print('all files are as agreed')"""


def end(*lines):
    print("\n" + "\n".join(lines))
    sys.exit(1)


def kaggle(*words):
    """Runs the Kaggle program: did it work, and what did it say?"""
    r = subprocess.run([sys.executable, "-m", "kaggle", "-W", *words], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    lines = [line for line in (r.stdout + "\n" + r.stderr).splitlines() if line.strip() and "outdated `kaggle` version" not in line]
    return r.returncode == 0, "\n".join(lines)


def user():
    if sys.version_info < (3, 11):
        end(f"Python 3.11 or newer is needed. This is Python {sys.version.split()[0]}.")
    ok, text = kaggle("--version")
    if not ok:
        end("The Kaggle program is missing. Install it with:", "    python -m pip install --upgrade kaggle")
    ok, text = kaggle("config", "view")
    found = re.search(r"username: (\S+)", text)
    if not ok or not found or found.group(1) == "None":
        end("You are not logged in to Kaggle on this computer. Log in with:", "    python -m kaggle auth login")
    return found.group(1)


def hours():
    """GPU hours that are left this week, None if Kaggle does not say."""
    found = re.search(r"^GPU\s+\S+\s+([\d.]+)h", kaggle("quota")[1], re.M)
    return float(found.group(1)) if found else None


def state(run):
    """RUNNING, QUEUED, COMPLETE, ERROR, CANCEL..., NONE (never started) or UNKNOWN (Kaggle could not be reached)."""
    ok, text = kaggle("kernels", "status", run)
    found = re.search(r"KernelWorkerStatus\.([A-Z_]+)", text)
    if found:
        return found.group(1)
    return "NONE" if re.search(r"denied|not found|40[34]", text, re.I) else "UNKNOWN"


def results(run):
    """How many of the four trainings are finished on Kaggle?"""
    return len(re.findall(r"^score\.json\s", kaggle("kernels", "files", run, "--page-size", "200")[1], re.M))


def folder_for_kaggle(place, run, number):
    """Puts all program files into one notebook. That is the form in which Kaggle takes them."""
    text = {n: (HERE / "code" / n).read_text(encoding="utf-8") for n in FILES}
    sums = {n: hashlib.sha256(t.strip().encode()).hexdigest()[:16] for n, t in text.items()}
    code = [*(f"%%writefile {n}\n{t}" for n, t in text.items()),
            "import hashlib, pathlib, subprocess, sys\nknown = " + json.dumps(sums, indent=1) + CHECK, f"!python run_plan.py four_{number}"]
    cells = [{"cell_type": "code", "id": f"c{k}", "metadata": {}, "source": c.splitlines(keepends=True), "execution_count": None, "outputs": []} for k, c in enumerate(code)]
    book = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (place / "training.ipynb").write_text(json.dumps(book, indent=1), encoding="utf-8")
    about = dict(id=run, title=run.split("/")[1], code_file="training.ipynb", language="python", kernel_type="notebook", is_private=True, enable_gpu=True,
                 enable_internet=True, dataset_sources=[PHOTOS], competition_sources=[], kernel_sources=[])
    (place / "kernel-metadata.json").write_text(json.dumps(about, indent=1), encoding="utf-8")


def check():
    name, free = user(), hours()
    print("Logged in to Kaggle as:", name)
    print("GPU hours left this week:", "unknown, please look at kaggle.com/settings" if free is None else free)
    missing = [n for n in FILES if not (HERE / "code" / n).exists()]
    if missing:
        end("These files are missing, please download the folder again: " + ", ".join(missing))
    ok, text = kaggle("datasets", "files", PHOTOS, "--page-size", "1")
    if not ok:
        end("Kaggle does not open the photos (" + PHOTOS + "). It says:", text[-400:])
    print("The photos can be opened: yes")
    if free is not None and free < NEEDED:
        end(f"Not ready: the training needs {NEEDED} free GPU hours. They come back every Saturday at 05:30 Indian time.")
    print("\nREADY. This cannot check your phone number: it must be verified at kaggle.com/settings, or the run gets no GPU.")
    return name


def start(run, number):
    now = state(run)
    if now in ("RUNNING", "QUEUED"):
        end("It is already running. A second start would use your hours twice. Look at it with:", f"    python run.py status {number}")
    if now == "UNKNOWN":
        end("Kaggle does not answer, so nothing was started. Please try again in a few minutes.")
    if now != "NONE" and results(run):
        end("This training already has results. Nothing was started. Download them with:", f"    python run.py get {number}")
    check()
    with tempfile.TemporaryDirectory() as place:
        folder_for_kaggle(Path(place), run, number)
        ok, text = kaggle("kernels", "push", "-p", place, "--accelerator", "NvidiaTeslaT4", "-t", str(int(LIMIT * 3600)))
    if not ok or "successfully pushed" not in text:
        end("Kaggle did not take it. It says:", text[-800:])
    if "not valid" in text:
        end("Kaggle took it, but not with everything it needs. Please stop it on kaggle.com and send me this:", text[-800:])
    print("\nSTARTED. It runs at Kaggle now, you can close the terminal and switch off the computer.")
    print("Please look once after 15 minutes:", f"    python run.py status {number}", sep="\n")


def status(run, number):
    now = state(run)
    if now == "NONE":
        end("This training was never started on your account.")
    if now == "UNKNOWN":
        end("Kaggle does not answer. Please try again in a few minutes. A running training is not affected.")
    if now in ("RUNNING", "QUEUED"):
        print("It is", {"RUNNING": "RUNNING. All is well, there is nothing to do.", "QUEUED": "WAITING for a free GPU. There is nothing to do."}[now])
        print("On the website:", f"https://www.kaggle.com/code/{run}")
        return
    done = results(run)
    print(f"It has ended ({now}). Finished trainings: {done} of {len(WAYS)}.")
    if done:
        print("Get the result with:", f"    python run.py get {number}", sep="\n")
    else:
        print("The last lines of its report, please send them to me:\n", kaggle("kernels", "logs", run)[1][-2500:], sep="\n")


def get(run, number):
    now = state(run)
    if now in ("RUNNING", "QUEUED"):
        end("It is still running. Please wait until it has ended.")
    if now in ("NONE", "UNKNOWN"):
        end("There is nothing to download, or Kaggle does not answer.")
    place = HERE / "results" / f"seed_{number}"
    place.mkdir(parents=True, exist_ok=True)
    print("Downloading, this can take some minutes ...", flush=True)
    wanted = r"(score\.json|last\.pt|boxes\.json\.gz|log\.jsonl|arm\.json|state\.pt|STATUS\.txt|status\.json)$"
    for attempt in range(3):
        ok, text = kaggle("kernels", "output", run, "-p", str(place), "--page-size", "200", "--file-pattern", wanted)
        if ok:
            break
        time.sleep(20)
    else:
        end("The download did not work. Please run the same command again. Kaggle says:", text[-400:])
    done = [w for w in WAYS if all((place / f"{w}_{number}" / f).exists() for f in ("score.json", "last.pt", "boxes.json.gz"))]
    target = HERE / f"result_seed_{number}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(place.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(place))
    print(f"\nFinished trainings: {len(done)} of {len(WAYS)}" + ("" if len(done) == len(WAYS) else " (please send it anyway, the rest can go on from here)"))
    print(f"Please send me this file, {target.stat().st_size / 1e6:.0f} MB:\n    {target}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    what, number = (sys.argv[1:] + ["", ""])[:2]
    if what == "check":
        check()
    elif what in ("start", "status", "get") and number in NUMBERS:
        {"start": start, "status": status, "get": get}[what](f"{user()}/teach-a-detector-seed-{number}", number)
    elif what in ("start", "status", "get"):
        end(f"Please add the number of the training: python run.py {what} 2")
    else:
        end(__doc__.strip())
