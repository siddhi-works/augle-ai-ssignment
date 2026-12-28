"""Do the training photos show people without a box, and do those people lack a hard hat or vest?

    python analysis/unlabelled_people.py [--photos 40] [--sheet FOLDER]

A detector that never saw these datasets (Grounding DINO, asked for "person")
looks at random training photos. A confident person (0.45 or more, at
least a tenth of the photo tall) that no label covers is a candidate; the crops
are then judged by eye. The photos of the reviewer's random sample are left out.
"""
import argparse
import json
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from app_cutoffs import iou  # noqa: E402
from label_check import PACKAGE, SAMPLE, SOURCES, training_labels  # noqa: E402
from worker_check import centre, covered  # noqa: E402

MODEL, SCORE, SEED = "IDEA-Research/grounding-dino-tiny", 0.45, 7


def candidates(found, labels, height, width):
    """Confident people that no labelled (or "don't know") person box accounts for."""
    people = [a["box"] for a in labels if a["name"] == "person"]
    kept = []
    for score, box in sorted(found, key=lambda f: -f[0]):
        if score < SCORE or box[3] - box[1] < 0.1 * max(height, width):
            continue
        known = any(iou(box, p) >= 0.3 or covered(box, p) >= 0.6 or covered(p, box) >= 0.6 for p in people)
        if not known and all(iou(box, k["box"]) < 0.5 for k in kept):
            on = [a["name"] for a in labels if a["name"] != "person" and box[0] <= centre(a["box"])[0] <= box[2] and box[1] - 0.1 * (box[3] - box[1]) <= centre(a["box"])[1] <= box[3]]
            kept.append({"score": round(score, 3), "box": [round(v) for v in box], "labelled_equipment": sorted(set(on))})
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--photos", type=int, default=40, help="random photos per dataset")
    parser.add_argument("--sheet", type=Path, required=True, help="folder for the crops")
    args = parser.parse_args()
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    model, processor = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, local_files_only=True).eval(), AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 384, "longest_edge": 640}
    asked = {q["photo"] for q in json.loads(SAMPLE.read_text())["questions"]}
    rng, photos, result = random.Random(SEED), training_labels(), {}
    with zipfile.ZipFile(PACKAGE) as z:
        for source in SOURCES:
            pool = [p for p in photos if p[0]["dataset"] == source and p[0]["file_name"] not in asked and any(a["name"] == "person" for a in p[1])]
            rows, tiles = [], []
            for photo, labels in rng.sample(pool, args.photos):
                raw = cv2.imdecode(np.frombuffer(z.read("project/data/images/" + photo["file_name"]), np.uint8), cv2.IMREAD_COLOR)
                h, w = raw.shape[:2]
                image = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
                with torch.no_grad():
                    inputs = processor(images=image, text="person.", return_tensors="pt")
                    out = processor.post_process_grounded_object_detection(model(**inputs), inputs.input_ids, threshold=SCORE, text_threshold=0.25, target_sizes=[(h, w)])[0]
                found = [(float(s), b.tolist()) for s, b in zip(out["scores"], out["boxes"])]
                for c in candidates(found, labels, h, w):
                    rows.append({"photo": photo["file_name"], **c})
                    x1, y1, x2, y2 = c["box"]
                    m = int(0.35 * max(x2 - x1, y2 - y1))
                    X, Y = max(0, x1 - m), max(0, y1 - m)
                    crop = raw[Y:y2 + m, X:x2 + m].copy()
                    k = min(196 / crop.shape[1], 200 / crop.shape[0])
                    crop = cv2.resize(crop, None, fx=k, fy=k)
                    for a in labels:
                        if a["name"] == "person":
                            cv2.rectangle(crop, tuple(int((v - o) * k) for v, o in zip(a["box"][:2], (X, Y))), tuple(int((v - o) * k) for v, o in zip(a["box"][2:], (X, Y))), (0, 220, 0), 1)
                    cv2.rectangle(crop, (int((x1 - X) * k), int((y1 - Y) * k)), (int((x2 - X) * k), int((y2 - Y) * k)), (0, 0, 255), 2)
                    tile = np.full((220, 200, 3), 255, np.uint8)
                    tile[18:18 + crop.shape[0], :crop.shape[1]] = crop
                    cv2.putText(tile, f"{source} {len(rows)} {c['score']:.2f} {'+'.join(e.split()[-1] for e in c['labelled_equipment'])}", (2, 13), 0, 0.42, (0, 0, 200), 1)
                    tiles.append(tile)
            result[source] = {"photos": args.photos, "photos_with_candidate": len({r["photo"] for r in rows}), "candidates": rows}
            print(source, args.photos, "photos,", result[source]["photos_with_candidate"], "with a candidate,", len(rows), "candidates", flush=True)
            tiles = tiles[:40] + [np.full((220, 200, 3), 255, np.uint8)] * (-len(tiles[:40]) % 8)
            if tiles:
                cv2.imwrite(str(args.sheet / f"people_{source}.jpg"), np.vstack([np.hstack(tiles[r:r + 8]) for r in range(0, len(tiles), 8)]))
    Path("outputs/unlabelled_people.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
