"""Compares finished trainings: python judge.py --annotations instances_val2017.json --base old_1 --other fit_1 chosen_1 both_1 --folder results"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import people


def load(folder, size=people.SIZE):
    found = defaultdict(lambda: ([], []))
    with gzip.open(Path(folder) / "boxes.json.gz", "rt", encoding="utf-8") as f:
        for photo, kind, score, *box in json.load(f):
            if kind == 1:
                found[photo][0].append(box)
                found[photo][1].append(score)
    return found


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--folder", type=Path, default=Path("."))
    parser.add_argument("--base", required=True)
    parser.add_argument("--other", nargs="*", default=[])
    args = parser.parse_args()
    real = people.truth(args.annotations)
    rows = {n: people.table(real, load(args.folder / n)) for n in (args.base, *args.other)}
    for n in rows:
        ap = json.loads((args.folder / n / "score.json").read_text(encoding="utf-8"))
        print(n, "| AP", ap["all"]["AP"], "AP50", ap["all"]["AP50"], "person AP50", ap["person"]["AP50"], "|", people.summary(real, rows[n]))
    for n in args.other:
        print(n, "against", args.base, people.compare(real, rows[args.base], rows[n]))
