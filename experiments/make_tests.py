"""Two extra test sets of places the models never trained on.

Usage: python -P experiments/make_tests.py [public images folder]
  data_tests/sfchd_unseen.json  300 frames of real chemical-plant CCTV, spread
                                evenly over its 40 cameras and over time
                                (neighbouring frames are near copies). People only.
  data_tests/sh17_val.json      300 SH17 validation photos (many kinds of sites).
The photos are copied into data/images, where compare_models.py and
teacher.py look. Neither set is ever trained on (build_mix.py keeps them out).
"""
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import STORE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PER_SET = 300


def take(coco, images):
    """The chosen photos with only the boxes of classes their source labels for us."""
    names = {c["id"]: c["name"] for c in coco["categories"]}
    labeled = {i["id"]: set(i.get("labeled", names.values())) for i in images}
    boxes = [a for a in coco["annotations"] if a["image_id"] in labeled and a["category_id"] > 0
            and names[a["category_id"]] in labeled[a["image_id"]]]
    return {"images": images, "annotations": boxes, "categories": coco["categories"]}


def spread(items, n):
    """n items evenly spaced through the list."""
    if len(items) <= n:
        return items
    return [items[round(k * (len(items) - 1) / (n - 1))] for k in range(n)] if n > 1 else items[:1]


def main():
    public = Path(sys.argv[1] if len(sys.argv) > 1 else f"{STORE}/ppe_datasets") / "images"
    out = ROOT / "data_tests"
    out.mkdir(exist_ok=True)

    sfchd = json.loads((ROOT / "data_pub/sfchd_val.json").read_text(encoding="utf-8"))
    cameras = defaultdict(list)
    for image in sorted(sfchd["images"], key=lambda i: i["author"]):
        cameras[image["camera"]].append(image)
    share, extra = divmod(PER_SET, len(cameras))
    chosen = []
    for position, (_, frames) in enumerate(sorted(cameras.items())):
        chosen += spread(frames, share + (position < extra))
    tests = {"sfchd_unseen": take(sfchd, chosen)}

    sh17 = json.loads((ROOT / "data_pub/sh17_val.json").read_text(encoding="utf-8"))
    tests["sh17_val"] = take(sh17, sorted(random.Random(0).sample(sh17["images"], PER_SET), key=lambda i: i["id"]))

    for name, coco in tests.items():
        for image in coco["images"]:
            target = ROOT / "data/images" / image["file_name"]
            if not target.exists():
                shutil.copy2(public / image["file_name"], target)
        (out / f"{name}.json").write_text(json.dumps(coco), encoding="utf-8")
        counts = {c["name"]: sum(a["category_id"] == c["id"] and not a.get("ignore") for a in coco["annotations"])
                  for c in coco["categories"]}
        print(f"{out / name}.json: {len(coco['images'])} photos, boxes {counts}, labelled {coco['images'][0]['labeled']}")


if __name__ == "__main__":
    main()
