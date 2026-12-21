"""Pack the project for a Kaggle GPU run of round 2.

Usage: python -P experiments/pack_kaggle.py [public images folder] [--out zip]
Writes one zip with project/ (code, labels, runs/best.pt) and every photo the
runs need in project/data/images: my photos, the Atharion photos and the
public training photos of data_mix. Photos are stored, not compressed again.
Run build_mix.py first.
--update writes everything except the photos and runs/best.pt (a few MB): code
and all label files, to copy over an already uploaded package after a change.
"""
import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["*.py", "analysis/*.py", "experiments/*.py", "requirements.txt", "helmet_review.json"]
LABELS = ["data/annotations.json", "data/val_files.json", "data/val_gold.json",
          "data_ext/annotations.json", "data_ext/val_files.json", "data_ext/test.json",
          "data_mix/annotations.json", "data_mix/val_files.json", "runs/best.pt",
          "data_tests/sfchd_unseen.json", "data_tests/sh17_val.json"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", nargs="?", default="D:/Downloads new/ppe_datasets")
    parser.add_argument("--out", default="D:/Downloads new/kaggle_round2.zip")
    parser.add_argument("--update", action="store_true")
    args = parser.parse_args()
    code = sorted({p for pattern in CODE for p in ROOT.glob(pattern) if p.is_file()})
    labels, sources = LABELS, {}
    if args.update:
        labels = [name for name in LABELS if name != "runs/best.pt"]
    else:
        public = Path(args.public) / "images"
        mix = json.loads((ROOT / "data_mix/annotations.json").read_text(encoding="utf-8"))
        sources = {i["file_name"]: public / i["file_name"] for i in mix["images"]}
        sources.update({p.name: p for p in (ROOT / "data/images").iterdir() if p.is_file()})
        missing = [str(p) for p in sources.values() if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} photos missing, e.g. {missing[:3]}")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in code:
            z.write(path, "project/" + path.relative_to(ROOT).as_posix())
        for name in labels:
            z.write(ROOT / name, "project/" + name)
        for name, path in sorted(sources.items()):
            z.write(path, "project/data/images/" + name, compress_type=zipfile.ZIP_STORED)
    print(f"wrote {args.out}: {len(code)} code files, {len(sources)} photos, {Path(args.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
