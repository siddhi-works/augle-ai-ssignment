"""Writes models.json: every detector named by the fingerprints of its weights and code.

python scripts/make_manifest.py --cnn WEIGHTS.pt --edge WEIGHTS.onnx --pair RTDETR/model.safetensors DFINE/model.safetensors
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assure.contract import Kind, ModelManifest, fingerprint  # noqa: E402

NAMES = {
    "person": Kind.PERSON,
    "hard hat": Kind.HARD_HAT,
    "safety vest": Kind.SAFETY_VEST,
    "hi-vis jacket": Kind.HIVIS_JACKET,
}
LICENCE = "Non-commercial use only: part of the training photos is CC BY-NC-SA 4.0"


def digest(path: Path, *, code: bool = False) -> str:
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if code else data).hexdigest()  # Git may change line ends


def cutoffs(table: str, key: str, size: str | None = None) -> dict[Kind, float]:
    entry = json.loads((ROOT / "worker" / "config" / table).read_text(encoding="utf-8"))[key]["cutoffs"]
    return {NAMES[name]: value for name, value in (entry[size] if size else entry).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--edge", type=Path, required=True)
    parser.add_argument("--pair", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    code = {
        name: digest(ROOT / "worker" / name, code=True)
        for name in ("detector_v2.py", "own_detector.py", "photo_detector.py")
    }
    cnn, pair = digest(args.cnn), [digest(p) for p in args.pair]
    settings = {
        f"{p.parent.name}/{name}": digest(p.with_name(name), code=True)
        for p in args.pair
        for name in ("config.json", "preprocessor_config.json")
    }
    own, both = cutoffs("app_cutoffs.json", cnn, "640"), cutoffs("photo_cutoffs.json", "+".join(p[:12] for p in pair))
    models = [
        ModelManifest(
            name="own-cnn-v2",
            weights=(cnn,),
            code=code,
            settings={},
            input={"size": 640, "passes": "whole photo"},
            lowest_score=0.05,
            finds=tuple(Kind),
            judges=tuple(own),
            cutoffs=own,
            licence=LICENCE,
        ),  # it also finds jackets, but that was never tested: no cut-off, so it does not judge them
        ModelManifest(
            name="own-cnn-v2-edge",
            weights=(digest(args.edge),),
            code={"edge_detector.py": digest(ROOT / "worker" / "edge_detector.py", code=True)},
            settings={},
            input={"size": 640, "passes": "whole photo", "runs on": "ONNX Runtime", "made from": cnn},
            lowest_score=0.05,
            finds=tuple(Kind),
            judges=tuple(own),
            cutoffs=own,
            licence=LICENCE,
        ),
        ModelManifest(
            name="photo-pair",
            weights=tuple(pair),
            code={"photo_detector.py": code["photo_detector.py"]},
            settings=settings,
            input={"passes": "whole photo and two enlarged halves", "joined": "weighted box fusion, overlap 0.6"},
            lowest_score=0.02,
            finds=tuple(Kind),
            judges=tuple(both),
            cutoffs=both,
            licence=LICENCE,
        ),
    ]
    rows = [{"sha256": fingerprint(m), "manifest": m.model_dump(mode="json")} for m in models]
    (ROOT / "models.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n")
    for model in models:
        print(fingerprint(model)[:12], model.name, "judges", ", ".join(model.judges))


if __name__ == "__main__":
    main()
