"""Version 2 on the 45 clean validation photos of Atharion: kept out of its training and never scored before. CPU.

    python analysis/unused_photos.py

Boxes are kept in STORE/PPE_v2_diagnosis/fresh45_boxes.json. Writes outputs/unused_photos.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.altered_photos import ap, match  # noqa: E402
from analysis.pass_marks import read, shown  # noqa: E402
from analysis.raw_outputs import OUT  # noqa: E402
from analysis.scene_manifest import photo  # noqa: E402


def boxes_of(coco):
    kept, folder = OUT / "fresh45_boxes.json", OUT / "fresh"
    if not kept.exists():
        from finetune_v2 import load, predict
        folder.mkdir(parents=True, exist_ok=True)
        for i in coco["images"]:
            cv2.imwrite(str(folder / i["file_name"]), photo(i["file_name"]), [cv2.IMWRITE_JPEG_QUALITY, 97])
        torch.set_num_threads(6)
        model, _, size = load("models/ppe_cnn_v2.pt")
        kept.write_text(json.dumps(shown(predict(model, coco, folder, size, torch.device("cpu"), workers=0))), encoding="utf-8")
    return read(kept)


def main():
    coco = read("data_scene/eval_valid.json")
    rows, photos = boxes_of(coco), coco["images"]
    found = [[match([a["bbox"] for a in coco["annotations"] if a["image_id"] == i["id"] and a["category_id"] == c and not a.get("ignore")],
                    [r for r in rows if r["image_id"] == i["id"] and r["category_id"] == c]) for c in (1, 2, 3)] for i in photos]
    each = [ap([f[c] for f in found]) for c in range(3)]
    draw = np.random.default_rng(0)
    spread = [np.nanmean([ap([found[k][c] for k in chosen]) for c in range(3)]) for chosen in (draw.integers(0, len(found), len(found)) for _ in range(500))]
    report = {"photos": len(photos), "labels": [sum(f[c][2] for f in found) for c in range(3)], "person, hat, vest": [round(float(v), 1) for v in each],
              "mAP50": round(float(np.mean(each)), 1), "95% interval over photos": np.percentile(spread, [2.5, 97.5]).round(1).tolist()}
    Path("outputs/unused_photos.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
