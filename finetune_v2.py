"""Fine-tunes the own detector (detector_v2.py) for people, hard hats and vests, from the COCO weights of pretrain_v2.py.

    torchrun --nproc_per_node 2 finetune_v2.py train --weights runs_v2_coco/last.pt --annotations data_v3/annotations.json --out runs_v2
    python finetune_v2.py predict --weights runs_v2/last.pt --out runs_v2/boxes

- Photos where only some classes were labelled are used: the other classes get no penalty there.
- The person outputs start from COCO's person, all other class outputs from nothing.
- The pretrained layers learn slower than the new class outputs.
- Saved are the smoothed weights of the last step. No photo of a test set is used to choose anything.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

from detector_v2 import DetectorV2, decode_v2, load, ready, start_from
from pretrain_v2 import CocoPhotos, arguments, fit, loader_for, set_up, together

BIASED = {"own"}  # labelled by a model, not by people


class PPEPhotos(CocoPhotos):
    """Photos of a COCO file with "labeled" per photo; keeps only classes of known boxes."""

    def __init__(self, coco, names, folder, size, train):
        self.classes = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
        self.folder, self.size, self.train = Path(folder), size, train
        found = {}
        for a in coco["annotations"]:
            if a.get("ignore") or a["category_id"] <= 0:
                found[a["image_id"]] = None  # a photo with a doubtful box is not used
            elif found.setdefault(a["image_id"], []) is not None:
                found[a["image_id"]].append([*a["bbox"], a["category_id"] - 1])
        self.images = [i for i in coco["images"] if i["file_name"] in names and found.get(i["id"], []) is not None]
        self.photos = [(i["file_name"], i["id"], np.array(found.get(i["id"], []), np.float32).reshape(-1, 5)) for i in self.images]
        self.known = torch.tensor([[name in i.get("labeled", self.classes) for name in self.classes] for i in self.images])

    def unknown(self, index):
        """Photos x classes x 1 x 1: 1 where the class was not labelled in that photo."""
        return (~self.known[index]).float()[:, :, None, None]


def slower(model, lr, new=5.0):
    """The outputs for the new classes learn faster than the pretrained layers. No weight decay on norms and biases."""
    groups = []
    for is_new in (False, True):
        for is_weight in (False, True):
            chosen = [p for n, p in model.named_parameters() if n.startswith(("heatmap", "box")) == is_new and (p.ndim > 1) == is_weight]
            groups.append({"params": chosen, "lr": lr * (new if is_new else 1), "weight_decay": 0.03 if is_weight else 0.0})
    return groups


def train(args):
    from train import mix_sampler, mix_weights, parse_mix
    rank, world, device = set_up(args.seed)
    coco = json.loads(args.annotations.read_text(encoding="utf-8"))
    val = set(json.loads(args.annotations.with_name("val_files.json").read_text(encoding="utf-8")))
    names = sorted(i["file_name"] for i in coco["images"] if i["file_name"] not in val and i.get("dataset") not in BIASED and i.get("labeled", [1]))
    data = PPEPhotos(coco, set(names[:args.limit] if args.limit else names), args.images, args.size, True)
    weights = mix_weights(data.images, parse_mix(args.mix)) if args.mix else np.ones(len(data)) / len(data)
    sampler = mix_sampler(weights, max(args.batch, len(data) // world), args.seed + rank)
    torch.manual_seed(args.seed)
    plain, ema = (DetectorV2(len(data.classes)).to(device) for _ in range(2))
    old = torch.load(args.weights, map_location="cpu", weights_only=True)
    person = old["classes"].index(1)
    copied = start_from(plain, old["model"], [person if name == "person" else None for name in data.classes])
    ema.load_state_dict(plain.state_dict())
    if rank == 0:
        print("weights copied:", copied, "| photos of known classes:", dict(zip(data.classes, data.known.sum(0).tolist())), flush=True)
    fit(plain.to(memory_format=torch.channels_last), ema, loader_for(data, args, sampler, rank, device), None, args, rank, world, device,
        {"classes": data.classes}, groups=slower(plain, args.lr), unknown=data.unknown, warmup=500)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


@torch.no_grad()
def predict(model, coco, folder, size, device, workers=2, threshold=0.01):
    """COCO detections in the pixels of the photos; category ids are the class numbers of the model from 1."""
    data = PPEPhotos({**coco, "annotations": []}, {i["file_name"] for i in coco["images"]}, folder, size, False)
    rows = []
    for images, _, _, _, index in torch.utils.data.DataLoader(data, 8, num_workers=workers, collate_fn=together):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(ready(images, device))
        for i, (boxes, scores, labels) in zip(index.tolist(), decode_v2(out, threshold=threshold)):
            info = data.images[i]
            back = max(info["height"], info["width"]) / size
            for (x1, y1, x2, y2), s, c in zip((boxes * back).tolist(), scores.tolist(), labels.tolist()):
                x2, y2 = min(x2, info["width"]), min(y2, info["height"])
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    rows.append({"image_id": info["id"], "category_id": c + 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    return rows


def run_predict(args):
    from analysis.compare_models import SETS
    from teacher import map50, subset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, size = load(args.weights, device)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in SETS.items():
        coco = json.loads(Path(path).read_text(encoding="utf-8"))
        if args.limit:
            coco = subset(coco, [i["id"] for i in coco["images"][:args.limit]])
        rows = predict(model, coco, args.images, size, device, args.workers)
        (args.out / f"teacher_{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        print(f"{name}: {len(coco['images'])} photos, {len(rows)} boxes, mAP@0.5 {map50(coco, rows):.4f}", flush=True)


def main():
    parser = arguments(__doc__)
    parser.add_argument("step", choices=("train", "predict"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=Path("data_v3/annotations.json"))
    parser.add_argument("--images", type=Path, default=Path("data/images"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16, help="photos per GPU")
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--mix", default="", help="share of each dataset, such as sh17=0.4,chv=0.3,atharion=0.2,hfppe=0.1")
    args = parser.parse_args()
    train(args) if args.step == "train" else run_predict(args)


if __name__ == "__main__":
    main()
