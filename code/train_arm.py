"""One training on COCO 2017 from random weights with one arm of the comparison.

    torchrun --nproc_per_node 2 train_arm.py --coco <folder> --cells chosen --value fit --steps 14600 --hours 3 --seed 1 --out runs/both_1

Writes last.pt, log.jsonl, arm.json, boxes.json.gz (all boxes on val2017) and at the very end score.json: a run with score.json is complete.
"""
import contextlib
import gzip
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

import loop
import pretrain_v2 as base
from detector_v2 import DetectorV2, decode_v2, ready
from mixed import MixedPhotos
from targets import loss_with


@torch.no_grad()
def boxes_of(model, data, device, workers):
    """All boxes in px of the small picture: photo, kind, score, x1, y1, x2, y2."""
    model.eval()
    rows = []
    for images, _, _, _, index in torch.utils.data.DataLoader(data, 16, num_workers=workers, collate_fn=base.together):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(ready(images, device))
        for i, (boxes, scores, labels) in zip(index.tolist(), decode_v2(out)):
            for (x1, y1, x2, y2), s, c in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
                rows.append([data.photos[i][1], data.classes[c], round(s, 5), *(round(v, 2) for v in (x1, y1, x2, y2))])
    return rows


def judge(rows, data, truth):
    """The official COCO score of these boxes. No boxes at all are a score of 0, not an error."""
    from pycocotools.cocoeval import COCOeval
    zero = {"AP": 0.0, "AP50": 0.0, "large AP": 0.0}
    if not rows:
        return {"all": zero, "person": zero}
    back = {i: max(truth.imgs[i]["height"], truth.imgs[i]["width"]) / data.size for i in {r[0] for r in rows}}
    found, result = truth.loadRes([{"image_id": i, "category_id": c, "score": s, "bbox": [x1 * back[i], y1 * back[i], (x2 - x1) * back[i], (y2 - y1) * back[i]]} for i, c, s, x1, y1, x2, y2 in rows]), {}
    for name, cats in (("all", None), ("person", [1])):
        e = COCOeval(truth, found, "bbox")
        e.params.imgIds = [p[1] for p in data.photos]
        if cats:
            e.params.catIds = cats
        e.evaluate(), e.accumulate(), e.summarize()
        result[name] = {"AP": round(float(e.stats[0]), 4), "AP50": round(float(e.stats[1]), 4), "large AP": round(float(e.stats[5]), 4)}
    return result


def options():
    parser = base.arguments(__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--cells", choices=("centre", "chosen"), default="centre")
    parser.add_argument("--value", choices=("one", "fit"), default="one")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--batch", type=int, default=48, help="photos per GPU")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--least", type=float, default=0.01, help="a quick AP50 below this after a quarter of the steps stops the run")
    return parser


def start(seed):
    """As pretrain_v2.set_up, but without a GPU it also works with two processes (for tests)."""
    if torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", 1)) == 1:
        return base.set_up(seed)
    dist.init_process_group("gloo", init_method=os.environ.get("MEETING", "env://"), rank=int(os.environ["RANK"]), world_size=int(os.environ["WORLD_SIZE"]))
    torch.manual_seed(seed + dist.get_rank())
    return dist.get_rank(), dist.get_world_size(), torch.device("cpu")


def main():
    args = options().parse_args()
    assert args.steps > 0
    if (args.out / "score.json").exists():
        print("already complete", flush=True)
        return 0
    rank, world, device = start(args.seed)
    base.loss_v2 = loss_with(args.cells, args.value)  # the only change inside a step
    from pycocotools.coco import COCO
    names = args.coco / "annotations" / "instances_val2017.json"
    val = base.CocoPhotos(args.coco / "val2017", names, args.size, False, args.val_limit)
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(names)) if rank == 0 else None
    done = (args.out / "last.pt").exists()
    ema = DetectorV2(len(val.classes), box_classes=1).to(device)
    if not done:
        kind = MixedPhotos if args.mixed else base.CocoPhotos
        data = kind(args.coco / "train2017", args.coco / "annotations" / "instances_train2017.json", args.size, True, args.limit)
        assert data.classes == val.classes
        torch.manual_seed(args.seed)  # the same first weights on every GPU and in every arm
        plain = DetectorV2(len(data.classes), box_classes=1).to(device, memory_format=torch.channels_last)
        ema.load_state_dict(plain.state_dict())
        few = base.CocoPhotos(args.coco / "val2017", names, args.size, False, min(500, args.val_limit or 500))

        def quick(model):
            with contextlib.redirect_stdout(io.StringIO()):
                value = judge(boxes_of(model, few, device, 0), few, truth)["all"]["AP50"]
            model.train()
            return value
        begun = time.time()
        finished = loop.fit(plain, ema, data, args, rank, world, device, {"classes": data.classes}, quick, warmup=min(1000, max(1, args.steps // 10)))
        if rank == 0:
            about = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            gpu = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
            memory = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device.type == "cuda" else 0
            with open(args.out / "arm.json", "a", encoding="utf-8") as f:
                f.write(json.dumps(about | {"gpu": gpu, "gpus": world, "memory GB": memory, "torch": torch.__version__, "hours used": round((time.time() - begun) / 3600, 3), "finished": finished}) + "\n")
        if not finished:
            return loop.UNFINISHED
    if rank == 0:
        saved = torch.load(args.out / "last.pt", map_location="cpu", weights_only=True)
        ema.load_state_dict(saved["model"])  # the file itself is scored
        rows = boxes_of(ema.float(), val, device, args.workers)
        with gzip.open(args.out / "boxes.tmp", "wt", encoding="utf-8") as f:
            json.dump(rows, f)
        os.replace(args.out / "boxes.tmp", args.out / "boxes.json.gz")
        result = judge(rows, val, truth)
        (args.out / "score.tmp").write_text(json.dumps(result, indent=1), encoding="utf-8")
        os.replace(args.out / "score.tmp", args.out / "score.json")
        for name in ("state.pt", "state.old", "state.new"):  # no longer needed, and the output stays small
            (args.out / name).unlink(missing_ok=True)
        print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    out = options().parse_args().out
    try:
        code = main()
    except SystemExit as reason:
        code = reason.code if isinstance(reason.code, int) else 1
        print(reason.code, flush=True)
    if code in (loop.UNFINISHED, loop.NOT_LEARNING, loop.EXPLODED, loop.BROKEN):
        # every GPU stops for the same reason. Only the first one reports it, after all its files are written:
        # an exit code from another one would make torchrun end the first one in the middle of saving
        if os.environ.get("LOCAL_RANK", "0") != "0":
            code = 0
        else:
            out.mkdir(parents=True, exist_ok=True)
            (out / "exit.txt").write_text(str(code))  # torchrun reports 1 for every reason
    if dist.is_initialized() and code == 0:
        with contextlib.suppress(Exception):  # the other GPU may be gone already
            dist.destroy_process_group()
    sys.exit(code)
