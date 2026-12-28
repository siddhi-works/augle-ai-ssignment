"""Do two detectors together find more than each alone? Joins their saved boxes (weighted boxes fusion, arXiv 1910.13302).

Usage: python analysis/together.py --out <folder> <folder> <folder> [...]
Writes the joined boxes in the same form, so analysis/pass_marks.py can score them.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.pass_marks import read  # noqa: E402
from photo_detector import fuse  # noqa: E402

SETS = ("atharion_test", "sfchd_unseen", "sh17_val")


def joined(rows_of_each, least=0.02):
    """The boxes of several detectors as one list. A class that only some of them know is divided by their number, not by all."""
    groups, knows = {}, {}
    for source, rows in enumerate(rows_of_each):
        for r in rows:
            if r["score"] >= least:
                groups.setdefault((r["image_id"], r["category_id"]), []).append({**r, "source": source})
                knows.setdefault(r["category_id"], set()).add(source)
    return [{"image_id": i, "category_id": c, "bbox": b, "score": s} for (i, c), g in groups.items() for b, s in fuse(g, len(knows[c]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        rows = joined([read(folder / f"teacher_{name}.json") for folder in args.folders])
        (args.out / f"teacher_{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        print(name, len(rows))


if __name__ == "__main__":
    main()
