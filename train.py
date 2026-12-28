"""Phase 2: custom CNN detector, loss, manual training loop and tracking.

Usage:
    python train.py                 # full training
    python train.py --overfit 4     # sanity check: memorise 4 images
"""

import argparse
import contextlib
import copy
import io
import json
import math
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from collect_and_annotate import validate
from dataset import (
    CocoDetectionDataset,
    build_loader,
    denormalize,
    split_by_author,
)

STRIDE = 4


# ----------------------------------------------------------------------- model
def conv_norm(in_channels, out_channels, kernel=3, stride=1):
    """Conv + GroupNorm. GroupNorm is stable with small batches."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride,
                  kernel // 2, bias=False),
        nn.GroupNorm(8, out_channels),
    )


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a (projected, if needed) skip connection."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = conv_norm(in_channels, out_channels, 3, stride)
        self.conv2 = conv_norm(out_channels, out_channels)
        if stride == 1 and in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = conv_norm(in_channels, out_channels, 1, stride)

    def forward(self, x):
        out = self.conv2(F.silu(self.conv1(x)))
        return F.silu(out + self.skip(x))


class CenterDetector(nn.Module):
    """Anchor-free detector: encoder, top-down fusion, three dense heads.

    Outputs at stride 4: class heatmap logits (C), box size (2) and centre
    offset (2). Size and offset are shared by all classes, so every object
    trains them (more samples per weight on a small dataset). The rare
    shared centre cell is given to the smaller object.
    """

    def __init__(self, num_classes, width=32):
        super().__init__()
        channels = [width, width * 2, width * 4, width * 6, width * 8]
        self.stem = nn.Sequential(
            conv_norm(3, channels[0], 3, 2), nn.SiLU())
        self.stages = nn.ModuleList(
            ResidualBlock(channels[i], channels[i + 1], stride=2)
            for i in range(4))
        self.lateral = nn.ModuleList(
            nn.Conv2d(c, channels[2], 1) for c in channels[1:])
        self.fuse = ResidualBlock(channels[2], channels[2])
        self.heatmap = self._head(channels[2], num_classes)
        self.size = self._head(channels[2], 2)
        self.offset = self._head(channels[2], 2)
        # Start with ~0.1 foreground probability so focal loss does not blow up.
        nn.init.constant_(self.heatmap[-1].bias, -2.19)

    @staticmethod
    def _head(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(in_channels // 2, out_channels, 1),
        )

    def forward(self, x):
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        fused = self.lateral[-1](features[-1])
        for level in range(len(features) - 2, -1, -1):
            fused = F.interpolate(fused, size=features[level].shape[-2:],
                                  mode="nearest")
            fused = fused + self.lateral[level](features[level])
        fused = self.fuse(fused)
        return {
            "heatmap": self.heatmap(fused),
            "size": self.size(fused),
            "offset": self.offset(fused),
        }


# ------------------------------------------------------------- targets and loss
def encode_targets(targets, num_classes, grid, device):
    """Build Gaussian centre heatmaps and sparse regression targets."""
    batch = len(targets)
    heatmap = torch.zeros(batch, num_classes, grid, grid)
    size = torch.zeros(batch, 2, grid, grid)
    offset = torch.zeros_like(size)
    mask = torch.zeros(batch, 1, grid, grid)
    ignore = torch.zeros(batch, num_classes, grid, grid)
    ys = torch.arange(grid).view(-1, 1)
    xs = torch.arange(grid).view(1, -1)
    for b, target in enumerate(targets):
        # "don't know" areas: no background penalty there for that class
        for box, c in zip(target.get("ignore_boxes", torch.zeros(0, 4)).tolist(),
                          target.get("ignore_labels", torch.zeros(0, dtype=torch.long)).tolist()):
            x1, y1, x2, y2 = (v / STRIDE for v in box)
            ignore[b, c, max(0, int(y1)):min(grid, math.ceil(y2)), max(0, int(x1)):min(grid, math.ceil(x2))] = 1
        boxes = target["boxes"] / STRIDE
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        # Largest first, so the smaller object wins a shared centre cell.
        for i in torch.argsort(areas, descending=True).tolist():
            x1, y1, x2, y2 = boxes[i].tolist()
            c = int(target["labels"][i])
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            ix = min(int(cx), grid - 1)
            iy = min(int(cy), grid - 1)
            sigma_x = max((x2 - x1) / 8, 0.7)
            sigma_y = max((y2 - y1) / 8, 0.7)
            gaussian = torch.exp(
                -((xs - ix) ** 2 / (2 * sigma_x ** 2)
                  + (ys - iy) ** 2 / (2 * sigma_y ** 2)))
            heatmap[b, c] = torch.maximum(heatmap[b, c], gaussian)
            size[b, :, iy, ix] = torch.tensor([x2 - x1, y2 - y1])
            offset[b, :, iy, ix] = torch.tensor([cx - ix, cy - iy])
            mask[b, 0, iy, ix] = 1
    return {
        "heatmap": heatmap.to(device),
        "size": size.to(device),
        "offset": offset.to(device),
        "mask": mask.repeat(1, 2, 1, 1).to(device),
        "ignore": ignore.to(device),
    }


def detection_loss(outputs, encoded, size_weight=None, size_loss="l1"):
    """Penalty-reduced focal loss (heatmap) + masked L1 (size, offset).

    size_loss="l1": error in grid cells (weight 0.1), so big objects dominate.
    size_loss="relative": error divided by the true size (weight 2.7, which
    matched the l1 term's size on the final model), so a 20% error counts the
    same for a hat and for a person. Diagnosis: matched person boxes were
    off by about 28% in size (log spread), with no overall bias.
    """
    if size_weight is None:
        size_weight = 2.7 if size_loss == "relative" else 0.1
    logits, truth = outputs["heatmap"], encoded["heatmap"]
    # logsigmoid keeps the logarithms finite for large logits.
    log_p = F.logsigmoid(logits)
    log_not_p = F.logsigmoid(-logits)
    p = torch.sigmoid(logits)
    positive = truth.eq(1).float()
    positive_loss = -((1 - p) ** 2) * log_p * positive
    negative_loss = -((1 - truth) ** 4) * (p ** 2) * log_not_p * (1 - positive)
    if "ignore" in encoded:  # unlabelled class or unsure area: no background penalty
        negative_loss = negative_loss * (1 - encoded["ignore"])
    count = positive.sum().clamp(min=1)
    heat = (positive_loss.sum() + negative_loss.sum()) / count

    mask = encoded["mask"]
    objects = (mask.sum() / 2).clamp(min=1)
    if size_loss == "relative":
        size = (torch.abs(outputs["size"] - encoded["size"])
                / encoded["size"].clamp(min=1.0) * mask).sum() / objects
    else:
        size = F.l1_loss(outputs["size"] * mask, encoded["size"],
                         reduction="sum") / objects
    offset = F.l1_loss(outputs["offset"] * mask, encoded["offset"],
                       reduction="sum") / objects
    total = heat + size_weight * size + offset
    return total, {"heatmap": heat.item(), "size": size.item(),
                   "offset": offset.item()}


def decode(outputs, top_k=100, threshold=0.01, nms_iou=0.5):
    """Turn network outputs into per-image (boxes, scores, labels).

    Large objects can give several heatmap peaks, so overlapping boxes of the
    same class are also removed with non-maximum suppression.
    """
    heat = torch.sigmoid(outputs["heatmap"])
    # 3x3 max-pooling keeps local peaks only (a cheap form of NMS).
    heat = heat * (heat == F.max_pool2d(heat, 3, 1, 1))
    batch, num_classes, height, width = heat.shape
    scores, indices = heat.flatten(1).topk(min(top_k, heat[0].numel()))
    labels = indices // (height * width)
    cells = indices % (height * width)
    size = outputs["size"].flatten(2)
    offset = outputs["offset"].flatten(2)
    results = []
    for b in range(batch):
        keep = scores[b] > threshold
        c, cell = labels[b][keep], cells[b][keep]
        wh = size[b][:, cell].T.clamp(min=0)
        shift = offset[b][:, cell].T
        centre = torch.stack([cell % width, cell // width], 1) + shift
        boxes = torch.cat([centre - wh / 2, centre + wh / 2], 1) * STRIDE
        kept_scores = scores[b][keep]
        unique = batched_nms(boxes, kept_scores, c, nms_iou)
        results.append((boxes[unique].cpu(), kept_scores[unique].cpu(),
                        c[unique].cpu()))
    return results


# ------------------------------------------------------------------ evaluation
def coco_eval(dataset, results):
    """Run pycocotools quietly on a COCO dict and a list of detections."""
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = dataset
        truth.createIndex()
        evaluator = COCOeval(truth, truth.loadRes(results), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return evaluator


def map_at_50(ground_truth, detections, class_names):
    """mAP@0.5 and per-class AP@0.5. Boxes are [x1, y1, x2, y2]."""
    gt_anns, det_anns = [], []
    for image_id, target in enumerate(ground_truth, start=1):
        for box, label in zip(target["boxes"].tolist(),
                              target["labels"].tolist()):
            x1, y1, x2, y2 = box
            gt_anns.append({
                "id": len(gt_anns) + 1, "image_id": image_id,
                "category_id": label + 1, "iscrowd": 0,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1)})
    for image_id, (boxes, scores, labels) in enumerate(detections, start=1):
        for box, score, label in zip(boxes.tolist(), scores.tolist(),
                                     labels.tolist()):
            x1, y1, x2, y2 = box
            det_anns.append({
                "image_id": image_id, "category_id": label + 1,
                "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
    if not det_anns or not gt_anns:
        return 0.0, {name: 0.0 for name in class_names}
    evaluator = coco_eval({
        "images": [{"id": i} for i in range(1, len(ground_truth) + 1)],
        "annotations": gt_anns,
        "categories": [{"id": i + 1, "name": n}
                       for i, n in enumerate(class_names)],
    }, det_anns)
    # precision: [iou, recall, class, area, max detections]
    precision = evaluator.eval["precision"][0, :, :, 0, -1]
    per_class = {}
    for index, name in enumerate(class_names):
        values = precision[:, index]
        values = values[values > -1]  # -1 marks "no ground truth"
        per_class[name] = round(float(values.mean()), 4) if values.size else 0.0
    return max(float(evaluator.stats[1]), 0.0), per_class


@torch.no_grad()
def evaluate(model, loader, class_names, device, size_loss="l1"):
    model.eval()
    total, count, truths, detections = 0.0, 0, [], []
    for images, targets in loader:
        outputs = model(images.to(device, non_blocking=True))
        outputs = {k: v.float() for k, v in outputs.items()}
        grid = images.shape[-1] // STRIDE
        encoded = encode_targets(targets, len(class_names), grid, device)
        loss, _ = detection_loss(outputs, encoded, size_loss=size_loss)
        total += loss.item() * len(images)
        count += len(images)
        truths += targets
        detections += decode(outputs)
    val_map, per_class = map_at_50(truths, detections, class_names)
    return total / count, val_map, per_class


def train_one_epoch(model, loader, optimizer, scheduler, scaler, ema,
                    num_classes, device, size_loss="l1"):
    """One pass: forward, loss, backward, clip, step, scheduler, EMA."""
    model.train()
    total, count = 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        encoded = encode_targets(
            targets, num_classes, images.shape[-1] // STRIDE, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            outputs = model(images)
        # The loss is computed in float32 for numerical safety.
        outputs = {k: v.float() for k, v in outputs.items()}
        loss, _ = detection_loss(outputs, encoded, size_loss=size_loss)
        if not torch.isfinite(loss):
            raise RuntimeError("loss is not finite; lower the learning rate")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if ema is not None:
            ema.update(model)
        total += loss.item() * len(images)
        count += len(images)
    return total / count


def warmup_cosine(total_steps, warmup_steps, floor=0.02):
    """LR multiplier: linear warm-up, then cosine decay to `floor`."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(
            math.pi * min(progress, 1.0)))
    return factor


class ModelEMA:
    """Exponential moving average of the weights, used for evaluation."""

    def __init__(self, model, decay=0.995):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        self.steps = 0
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(self.decay, self.steps / (self.steps + 10))
        for average, current in zip(self.model.parameters(),
                                    model.parameters()):
            average.lerp_(current, 1 - decay)


class EarlyStopping:
    """Stop after `patience` epochs without a higher validation mAP."""

    def __init__(self, patience=40, min_delta=1e-3, min_epochs=60):
        self.patience = patience
        self.min_delta = min_delta
        self.min_epochs = min_epochs
        self.best = float("-inf")
        self.stale = 0
        self.epoch = 0

    def step(self, value):
        """Record a value; return True if it is a new best."""
        self.epoch += 1
        if value > self.best + self.min_delta:
            self.best, self.stale = value, 0
            return True
        self.stale += 1
        return False

    @property
    def should_stop(self):
        return self.epoch >= self.min_epochs and self.stale >= self.patience


def frozen_split(images, path, seed):
    """Author-grouped split whose validation files are saved and reused.

    Keeps experiments comparable when more images are added later.
    """
    path = Path(path)
    if path.exists():
        names = set(json.loads(path.read_text(encoding="utf-8")))
        val = [i["id"] for i in images if i["file_name"] in names]
        if val:
            # Newly added photos by a validation author must not be trained on.
            authors = {i.get("author") for i in images
                       if i["file_name"] in names}
            authors -= {None, "", "unknown"}
            train = [i["id"] for i in images
                     if i["file_name"] not in names
                     and i.get("author") not in authors]
            return train, val
    train, val = split_by_author(images, seed=seed)
    held = set(val)
    path.write_text(json.dumps(sorted(
        i["file_name"] for i in images if i["id"] in held)), encoding="utf-8")
    return train, val


def draw_boxes(images, targets, limit=4):
    """Render augmented training samples with their boxes (N, H, W, 3)."""
    colors = [(255, 0, 0), (0, 255, 0), (0, 128, 255)]
    canvases = []
    for image, target in list(zip(images, targets))[:limit]:
        canvas = np.ascontiguousarray(denormalize(image))
        for mask, box, label in zip(target["masks"].numpy(),
                                    target["boxes"].tolist(),
                                    target["labels"].tolist()):
            color = colors[label % len(colors)]
            inside = mask.astype(bool)
            canvas[inside] = (0.65 * canvas[inside]
                              + 0.35 * np.array(color)).astype(np.uint8)
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        canvases.append(canvas)
    return np.stack(canvases)


def parse_mix(text):
    """"own=0.2,atharion=0.4,sh17=0.4" -> {"own": 0.2, ...}, shares summing to 1."""
    shares = {}
    for part in text.split(","):
        name, _, value = part.partition("=")
        shares[name.strip()] = float(value)
    total = sum(shares.values())
    if total <= 0 or any(v < 0 for v in shares.values()):
        raise ValueError(f"bad --mix {text!r}")
    return {k: v / total for k, v in shares.items()}


def mix_weights(images, shares, scene_cap=0):
    """Chance of each photo, so that dataset d gets about shares[d] of all draws,
    spread evenly over its own photos. Sums to 1.

    scene_cap: a scene with more photos than this counts as only `scene_cap`
    photos of its dataset, spread evenly over all of them (0: no cap).
    """
    names = [image.get("dataset") for image in images]
    counts = {n: names.count(n) for n in set(names)}
    if missing := set(counts) - set(shares):
        raise ValueError(f"--mix gives no share for {sorted(missing, key=str)}; give 0 to leave a dataset out")
    if empty := [n for n, v in shares.items() if v > 0 and n not in counts]:
        raise ValueError(f"--mix names {empty}, which have no training photos")
    used = sum(v for n, v in shares.items() if n in counts)
    if not scene_cap:
        return np.array([shares[n] / counts[n] / used for n in names])
    if any("scene" not in image for image in images):
        raise ValueError("--scene-cap needs a scene for every photo (analysis/scene_manifest.py)")
    scenes = [(image["dataset"], image["scene"]) for image in images]
    size = Counter(scenes)
    worth = {s: min(n, scene_cap) for s, n in size.items()}  # photos this scene counts as
    total = {n: sum(w for (d, _), w in worth.items() if d == n) for n in counts}
    return np.array([shares[s[0]] * worth[s] / size[s] / total[s[0]] / used for s in scenes])


def mix_sampler(weights, count, seed):
    """Draws `count` photos per epoch by these chances, with repeats."""
    return torch.utils.data.WeightedRandomSampler(
        weights.tolist(), count, replacement=True,
        generator=torch.Generator().manual_seed(seed))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validate(args.annotations)  # schema compliance before training
    coco = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    split_file = (out / "val_files.json" if args.overfit
                  else Path(args.annotations).with_name("val_files.json"))
    train_ids, val_ids = frozen_split(coco["images"], split_file, args.seed)
    if args.limit:  # code check: a random sample, so every dataset of a mix is in it
        train_ids = random.Random(args.seed).sample(train_ids, min(args.limit, len(train_ids)))
        val_ids = val_ids[:8]
    augment = True
    if args.overfit:
        train_ids = val_ids = train_ids[:args.overfit]
        augment = False
    common = {"annotation_file": args.annotations,
              "image_dir": args.images, "size": args.size}
    train_set = CocoDetectionDataset(
        image_ids=train_ids, augment=augment,
        mosaic=args.mosaic if augment else 0.0,
        copy_paste=args.copy_paste if augment else 0.0, **common)
    val_set = CocoDetectionDataset(image_ids=val_ids, **common)
    sampler = None
    if args.scene_cap and not args.mix:
        raise SystemExit("--scene-cap works only together with --mix")
    if args.mix:  # dataset shares per epoch (and per mosaic tile) instead of a plain shuffle
        weights = mix_weights(train_set.images, parse_mix(args.mix), args.scene_cap)
        train_set.pick_weights = weights
        sampler = mix_sampler(weights, args.epoch_size or len(train_set), args.seed)
    train_loader = build_loader(
        train_set, args.batch_size, shuffle=True, seed=args.seed,
        num_workers=args.workers, sampler=sampler)
    val_loader = build_loader(val_set, args.batch_size)
    names = train_set.class_names

    model = CenterDetector(len(names)).to(device)
    if args.init:  # continue from one of our own checkpoints
        model.load_state_dict(
            torch.load(args.init, map_location=device)["model"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = len(train_loader) * args.epochs
    warmup = min(len(train_loader) * 5, max(1, steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(steps, warmup))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ema = None if args.overfit else ModelEMA(model)
    patience = args.epochs if args.overfit else args.patience
    stopper = EarlyStopping(patience)

    log_path = out / "metrics.jsonl"
    log_path.write_text("", encoding="utf-8")
    # Imported here: TensorBoard pulls in TensorFlow (about 35 s), which the app never needs.
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(out / "tb"))
    parameters = sum(p.numel() for p in model.parameters())
    print(f"device={device} train={len(train_set)} val={len(val_set)} "
          f"parameters={parameters / 1e6:.2f}M")

    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        if epoch > 0.85 * args.epochs:
            train_set.mosaic = 0.0  # finish on realistic, whole images
            train_set.copy_paste = 0.0
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, ema,
            len(names), device, args.size_loss)
        scored = model if ema is None else ema.model
        val_loss, val_map, per_class = evaluate(
            scored, val_loader, names, device, args.size_loss)
        improved = stopper.step(val_map)

        record = {"epoch": epoch, "train_loss": round(train_loss, 4),
                  "val_loss": round(val_loss, 4),
                  "val_map50": round(val_map, 4), "lr": lr,
                  "ap50_per_class": per_class,
                  "train_images": len(train_set), "size_loss": args.size_loss,
                  "mix": args.mix, "scene_cap": args.scene_cap, "epoch_samples": len(train_loader.sampler),
                  "val_images": len(val_set)}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        for key in ("train_loss", "val_loss", "val_map50", "lr"):
            writer.add_scalar(key, record[key], epoch)
        # A separate loader-free sample keeps the training RNG stream intact.
        with torch.random.fork_rng():
            torch.manual_seed(args.seed + epoch)
            samples = [train_set[i] for i in range(min(4, len(train_set)))]
        canvases = draw_boxes(*zip(*samples))
        small = np.stack([cv2.resize(c, (256, 256)) for c in canvases])
        writer.add_images("augmented", small, epoch, dataformats="NHWC")
        grid = cv2.cvtColor(np.hstack(canvases), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out / "augmented_latest.jpg"), grid)
        writer.flush()

        state = {"model": scored.state_dict(), "classes": names,
                 "size": args.size, "epoch": epoch}
        torch.save(state, out / "last.pt")
        if improved:
            torch.save(state, out / "best.tmp")  # being stopped while writing keeps the previous one
            (out / "best.tmp").replace(out / "best.pt")
        print(json.dumps(record), flush=True)
        if stopper.should_stop:
            print(f"early stopping at epoch {epoch}")
            break
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", default="data/annotations.json")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--copy-paste", type=float, default=0.0)
    parser.add_argument("--size-loss", choices=("l1", "relative"), default="l1",
                        help="relative: size error divided by the true size")
    parser.add_argument("--mix", default="",
                        help='share of each epoch per dataset, e.g. "own=0.2,atharion=0.4,chv=0.1,sh17=0.3"')
    parser.add_argument("--epoch-size", type=int, default=0,
                        help="photos per epoch with --mix (default: all training photos)")
    parser.add_argument("--scene-cap", type=int, default=0,
                        help="with --mix: a scene counts as at most this many photos of its dataset (0: no cap)")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overfit", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0,
                        help="use only this many training photos and 8 validation photos (code check)")
    parser.add_argument("--init", help="checkpoint to fine-tune from")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
