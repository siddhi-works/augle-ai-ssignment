"""Pretrains the own detector (detector_v2.py) on COCO 2017, from random weights, in a fixed time.

    torchrun --nproc_per_node 2 pretrain_v2.py --coco <folder with train2017, val2017 and annotations> --hours 4 --out runs_v2_coco

The learning rate falls to its end exactly when the time is over: the speed is measured first.
Writes last.pt (smoothed weights), log.jsonl and the score on photos of val2017.
"""
import argparse
import json
import math
import os
import random
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import distributed as dist

from detector_v2 import STRIDE, DetectorV2, decode_v2, loss_v2, place, places, ready, start_from


def relight(image):
    """Light, contrast and a little colour shift, for 8 of 10 photos."""
    if random.random() >= 0.8:
        return image
    gain = random.uniform(0.6, 1.4) * np.array([random.uniform(0.9, 1.1) for _ in range(3)])
    table = np.clip((np.arange(256)[:, None] - 128) * gain + 128 + random.uniform(-30, 30), 0, 255).astype(np.uint8)
    return cv2.LUT(image, table[None])


class CocoPhotos(torch.utils.data.Dataset):
    """uint8 photo of size x size, its boxes in px and its classes 0..C-1."""

    def __init__(self, folder, annotations, size, train, limit=0):
        coco = json.loads(Path(annotations).read_text(encoding="utf-8"))
        self.classes = sorted(c["id"] for c in coco["categories"])
        number = {c: k for k, c in enumerate(self.classes)}
        self.folder, self.size, self.train = Path(folder), size, train
        found = {}
        for a in coco["annotations"]:
            if not a.get("iscrowd") and min(a["bbox"][2:]) > 1:
                found.setdefault(a["image_id"], []).append([*a["bbox"], number[a["category_id"]]])
        self.photos = [(i["file_name"], i["id"], np.array(found.get(i["id"], []), np.float32).reshape(-1, 5))
                       for i in coco["images"] if i["id"] in found or not train]
        if limit:
            self.photos = self.photos[:limit]

    def __len__(self):
        return len(self.photos)

    def __getitem__(self, index):
        name, _, objects = self.photos[index]
        image = cv2.imread(str(self.folder / name))
        if image is None:
            raise FileNotFoundError(self.folder / name)
        height, width = image.shape[:2]
        scale, flip = self.size / max(height, width), False
        dx = dy = 0.0
        if self.train:
            scale *= math.exp(random.uniform(math.log(0.5), math.log(1.8)))
            flip = random.random() < 0.5
            dx, dy = (random.uniform(min(0, self.size - s * scale), max(0, self.size - s * scale)) for s in (width, height))
        image = place(image, self.size, scale, dx, dy, flip)
        if self.train:
            image = relight(image)
        x, y, w, h, c = objects.T
        x1 = (width - x - w if flip else x) * scale + dx
        full = np.stack([x1, y * scale + dy, x1 + w * scale, (y + h) * scale + dy], 1)
        boxes = full.clip(0, self.size)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        keep = (area > 0.3 * w * h * scale ** 2) & (boxes[:, 2] - boxes[:, 0] > 3) & (boxes[:, 3] - boxes[:, 1] > 3)
        return (torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1])), torch.from_numpy(boxes[keep].astype(np.float32)),
                torch.from_numpy(c[keep].astype(np.int64)), index)


def together(batch):
    images, boxes, labels, index = zip(*batch)
    photo = torch.cat([torch.full((len(b),), k) for k, b in enumerate(boxes)])
    return torch.stack(images), torch.cat(boxes), torch.cat(labels), photo, torch.tensor(index)


def endless(loader, sampler):
    epoch = 0
    while True:
        if sampler:
            sampler.set_epoch(epoch)
        for batch in loader:
            yield epoch, batch
        epoch += 1


def weight_groups(model, decay):
    """No weight decay on norms and biases."""
    return [{"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": decay},
            {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}]


@torch.no_grad()
def smooth(ema, model, step, limit=0.9998):
    keep = min(limit, (1 + step) / (10 + step))
    for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
        if e.dtype.is_floating_point:
            e.mul_(keep).add_(m.detach(), alpha=1 - keep)
        else:
            e.copy_(m)


def score(model, data, annotations, device, workers):
    """AP on val2017 photos with the official scorer."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    model.eval()
    truth, rows = COCO(str(annotations)), []
    for images, _, _, _, index in torch.utils.data.DataLoader(data, 32, num_workers=workers, collate_fn=together):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(ready(images, device))
        for i, (boxes, scores, labels) in zip(index.tolist(), decode_v2(out)):
            image_id = data.photos[i][1]
            back = max(truth.imgs[image_id]["height"], truth.imgs[image_id]["width"]) / data.size
            for (x1, y1, x2, y2), s, c in zip((boxes * back).tolist(), scores.tolist(), labels.tolist()):
                rows.append({"image_id": image_id, "category_id": data.classes[c], "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    result = {}
    for name, cats in (("all", None), ("person", [1])):
        judge = COCOeval(truth, truth.loadRes(rows), "bbox")
        judge.params.imgIds = [p[1] for p in data.photos]
        if cats:
            judge.params.catIds = cats
        judge.evaluate(), judge.accumulate(), judge.summarize()
        result[name] = {"AP": round(float(judge.stats[0]), 4), "AP50": round(float(judge.stats[1]), 4), "large AP": round(float(judge.stats[5]), 4)}
    return result


def set_up(seed=42):
    """This process's GPU number, the number of GPUs, and the device (torchrun starts one process per GPU)."""
    rank, world = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(rank)
    torch.manual_seed(seed + rank)
    random.seed(seed + rank)
    torch.backends.cudnn.benchmark = True
    cv2.setNumThreads(0)
    return rank, world, device


def start_worker(seed, number):
    """Each loading process changes its photos in its own, repeatable way."""
    random.seed(seed + number)
    cv2.setNumThreads(0)


def loader_for(data, args, sampler, rank, device):
    return torch.utils.data.DataLoader(
        data, args.batch, sampler=sampler, num_workers=args.workers, collate_fn=together, pin_memory=device.type == "cuda", drop_last=True,
        persistent_workers=args.workers > 0, worker_init_fn=partial(start_worker, args.seed + 1000 * rank))


def fit(plain, ema, loader, sampler, args, rank, world, device, extra, groups=None, unknown=None, warmup=1000):
    """Trains for args.steps updates, or without them until the time is over, and writes last.pt (smoothed weights) and log.jsonl.

    groups: parameter groups, each with "lr". unknown: photo numbers -> mask of places without known labels."""
    model = torch.nn.parallel.DistributedDataParallel(plain, [rank]) if world > 1 else plain
    optimizer = torch.optim.AdamW(groups or weight_groups(plain, 0.03), lr=args.lr)
    top = [g["lr"] for g in optimizer.param_groups]
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    start, share, sums, step = time.time(), 0.0, np.zeros(2), 0
    if rank == 0:
        print(f"{sum(p.numel() for p in plain.parameters()) / 1e6:.2f}M weights, {len(loader.dataset)} photos, {world} GPUs", flush=True)

    def save(name):
        torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()},
                    "step": step, "size": args.size, **extra}, args.out / name)
    for epoch, (images, boxes, labels, photo, index) in endless(loader, sampler):
        if step % 10 == 0:  # the share of the time that is used up, the same on every GPU; it sets the learning rate and the end
            used = torch.tensor((time.time() - start) / (args.hours * 3600), device=device)
            if world > 1:
                dist.broadcast(used, 0)
            share = min(1.0, float(used))
            if args.steps and share >= 1:
                raise SystemExit(f"the time is over after {step} of {args.steps} steps: not comparable with the other runs")
        if args.steps:
            share = step / args.steps
        if share >= 1:
            break
        for group, lr in zip(optimizer.param_groups, top):
            group["lr"] = lr * min(1, (step + 1) / warmup) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * share)))
        if hasattr(loader.dataset, "progress"):
            loader.dataset.progress.fill_(share)
        blank = unknown(index) if unknown else None
        sure = labels >= 0  # below 0: a place where class -label - 1 may be present, but nobody can tell
        if not sure.all():
            blank = places(boxes[~sure], -labels[~sure] - 1, photo[~sure], len(images), plain.num_classes, *(s // STRIDE for s in images.shape[1:3]))
            boxes, labels, photo = boxes[sure], labels[sure], photo[sure]
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(ready(images, device))
        loss, parts = loss_v2(out, boxes.to(device), labels.to(device), photo.to(device), None if blank is None else blank.to(device))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(plain.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        smooth(ema, plain, step)
        sums += (parts["heat"], parts["box"])
        if step % 200 == 0 and rank == 0:
            if not np.isfinite(sums).all():
                raise SystemExit(f"the loss is not a number at step {step}")
            row = {"step": step, "epoch": epoch, "minutes": round((time.time() - start) / 60, 1), "heat": round(sums[0] / 200, 4), "box": round(sums[1] / 200, 4)}
            print(json.dumps(row), flush=True)
            with open(args.out / "log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            sums[:] = 0
        if step % 5000 == 0 and rank == 0:
            save("last.pt")
    if rank == 0:
        save("last.pt")
        print(f"{step} steps, {step * args.batch * world / len(loader.dataset):.1f} epochs", flush=True)


def arguments(description):
    """The options that both training scripts share."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hours", type=float, default=4.0, help="training time, without the final scoring")
    parser.add_argument("--steps", type=int, default=0, help="number of updates; the time is then only an upper limit. 0: until the time is over")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    return parser


def main():
    parser = arguments(__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="go on from these weights (last.pt of an earlier run)")
    parser.add_argument("--out", type=Path, default=Path("runs_v2_coco"))
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--batch", type=int, default=48, help="photos per GPU")
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args()
    rank, world, device = set_up(args.seed)
    notes = args.coco / "annotations"
    data = CocoPhotos(args.coco / "train2017", notes / "instances_train2017.json", args.size, True, args.limit)
    sampler = torch.utils.data.distributed.DistributedSampler(data, world, rank, shuffle=True, seed=args.seed)
    torch.manual_seed(args.seed)  # the same first weights on every GPU
    plain = DetectorV2(len(data.classes), box_classes=1).to(device, memory_format=torch.channels_last)
    if args.weights:
        old = torch.load(args.weights, map_location="cpu", weights_only=True)["model"]
        copied = start_from(plain, old)
        print(f"weights copied: {copied}", flush=True)
    ema = DetectorV2(len(data.classes), box_classes=1).to(device)
    ema.load_state_dict(plain.state_dict())
    fit(plain, ema, loader_for(data, args, sampler, rank, device), sampler, args, rank, world, device, {"classes": data.classes})
    if rank == 0:
        names = notes / "instances_val2017.json"
        val = CocoPhotos(args.coco / "val2017", names, args.size, False, args.limit or 2000)
        result = score(ema, val, names, device, args.workers)
        (args.out / "score.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
