"""Pack the project for a Kaggle GPU run of round 2.

Usage: python -P experiments/pack_kaggle.py [public images folder] --out zip
Writes one zip with project/ (code, labels, runs/best.pt) and every photo the
runs need in project/data/images: my photos, the Atharion photos and the
public training photos of data_mix. Photos are stored, not compressed again.
Run build_mix.py first.
--update writes everything except the photos and runs/best.pt (a few MB): code
and all label files, to copy over an already uploaded package after a change.
--update --models FOLDER adds what round 2's second session needs on top: runs/best.pt
and the first session's models from FOLDER/runs_A, runs_C and runs_D.
--scenes writes the package of experiments/scenes.py: code, data_scene/ and the start
weights. It is attached next to the uploaded round 2 package, which holds the photos.
Every package holds PACKAGE.json, the fingerprint of each file except the photos.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from qualify import sha  # noqa: E402
from round2 import FIXED  # noqa: E402
from paths import STORE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CODE = ["*.py", "analysis/*.py", "experiments/*.py", "requirements.txt", "helmet_review.json"]
LABELS = ["data/annotations.json", "data/val_files.json", "data/val_gold.json",
          "data_ext/annotations.json", "data_ext/val_files.json", "data_ext/test.json",
          "data_mix/annotations.json", "data_mix/val_files.json", "runs/best.pt",
          "data_tests/sfchd_unseen.json", "data_tests/sh17_val.json"]
SCENES = ["data_scene/annotations.json", "data_scene/val_files.json", "data/scene_split_v2.json", "runs/best_500own.pt"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", nargs="?", default=f"{STORE}/ppe_datasets")
    parser.add_argument("--out", required=True, help="the zip to write; it must not exist yet")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--models", help="folder with runs_A, runs_C and runs_D of the first session")
    parser.add_argument("--scenes", action="store_true")
    args = parser.parse_args()
    if Path(args.out).exists():
        parser.error(f"{args.out} exists already: choose another name")
    code = sorted({p for pattern in CODE for p in ROOT.glob(pattern) if p.is_file()})
    labels, sources = LABELS, {}
    if args.scenes:
        labels = SCENES
    elif args.update:
        labels = [name for name in LABELS if name != "runs/best.pt"]
    else:
        public = Path(args.public) / "images"
        mix = json.loads((ROOT / "data_mix/annotations.json").read_text(encoding="utf-8"))
        sources = {i["file_name"]: public / i["file_name"] for i in mix["images"]}
        sources.update({p.name: p for p in (ROOT / "data/images").iterdir() if p.is_file()})
        missing = [str(p) for p in sources.values() if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} photos missing, e.g. {missing[:3]}")
    files = {path.relative_to(ROOT).as_posix(): path for path in code} | {name: ROOT / name for name in labels}
    if args.models:
        files.update({name: ROOT / name if name == "runs/best.pt" else Path(args.models) / name for name in FIXED})
        for name, known in FIXED.items():
            if sha(files[name]) != known:
                raise SystemExit(f"{files[name]} is not the model of the first session")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, path in files.items():
            z.write(path, "project/" + name)
        z.writestr("project/PACKAGE.json", json.dumps({name: sha(path) for name, path in files.items()}, indent=1))
        for name, path in sorted(sources.items()):
            z.write(path, "project/data/images/" + name, compress_type=zipfile.ZIP_STORED)
    print(f"wrote {args.out}: {len(code)} code files, {len(sources)} photos, {Path(args.out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
