"""Does looking at two enlarged halves of a photo as well find more (small people, small hats)?

Usage: python analysis/halves.py --weights <folder> --out <folder> [--sets sfchd_unseen atharion_test] [--threads 4]
Writes the whole-photo boxes to <out>/whole and the joined ones to <out>/halves, in the form analysis/paired_photos.py reads.
A box that touches the cut between the halves is dropped there: the whole photo or the other half shows that object complete.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.paired_photos import SETS  # noqa: E402
from analysis.pass_marks import read  # noqa: E402
from paths import STORE  # noqa: E402
from photo_detector import whole_and_halves  # noqa: E402

FOLDERS = [f"{STORE}/ppe_datasets/images", "data/images", "data_ext/images", "data_ppe_check/plant/images"]


def main():
    from transformers import AutoModelForObjectDetection, RTDetrImageProcessor
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sets", nargs="+", default=["sfchd_unseen", "atharion_test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = AutoModelForObjectDetection.from_pretrained(args.weights).eval()
    processor = RTDetrImageProcessor.from_pretrained(args.weights)
    clean = set(read("data/atharion_test_scenes.json")["no shared scene seen"])
    for name in args.sets:
        photos = [i for i in read(SETS[name])["images"] if name != "atharion_test" or i["file_name"] in clean]
        whole, joined = [], []
        for i in photos[:args.limit or None]:
            path = next(Path(f) / i["file_name"] for f in FOLDERS if (Path(f) / i["file_name"]).exists())
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            height, width = image.shape[:2]
            if (width, height) != (i["width"], i["height"]):
                raise ValueError(f"{path}: the labels are for another size")
            for rows, target in zip(whole_and_halves(model, processor, image), (whole, joined)):
                target += [{**r, "image_id": i["id"]} for r in rows]
        for kind, rows in (("whole", whole), ("halves", joined)):
            (args.out / kind).mkdir(parents=True, exist_ok=True)
            (args.out / kind / f"teacher_{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        print(name, len(photos), len(whole), len(joined), flush=True)


if __name__ == "__main__":
    main()
