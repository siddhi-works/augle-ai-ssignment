"""Phase 2: custom CNN detector, loss, manual training loop and tracking.

Usage:
    python train.py                 # full training
    python train.py --overfit 4     # sanity check: memorise 4 images
"""

import argparse
import contextlib
import io
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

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

    Outputs at stride 4: class heatmap logits (C), box size (2C) and centre
    offset (2C). Size and offset are per class so that a person and a vest
    sharing a centre cell do not overwrite each other's regression target.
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
        self.size = self._head(channels[2], 2 * num_classes)
        self.offset = self._head(channels[2], 2 * num_classes)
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
    size = torch.zeros(batch, num_classes, 2, grid, grid)
    offset = torch.zeros_like(size)
    mask = torch.zeros(batch, num_classes, 1, grid, grid)
    ys = torch.arange(grid).view(-1, 1)
    xs = torch.arange(grid).view(1, -1)
    for b, target in enumerate(targets):
        boxes = target["boxes"] / STRIDE
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        # Largest first, so the smaller object wins a same-class collision.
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
            size[b, c, :, iy, ix] = torch.tensor([x2 - x1, y2 - y1])
            offset[b, c, :, iy, ix] = torch.tensor([cx - ix, cy - iy])
            mask[b, c, 0, iy, ix] = 1
    return {
        "heatmap": heatmap.to(device),
        "size": size.flatten(1, 2).to(device),
        "offset": offset.flatten(1, 2).to(device),
        "mask": mask.repeat(1, 1, 2, 1, 1).flatten(1, 2).to(device),
    }


def detection_loss(outputs, encoded, size_weight=0.1):
    """Penalty-reduced focal loss (heatmap) + masked L1 (size, offset)."""
    logits, truth = outputs["heatmap"], encoded["heatmap"]
    # logsigmoid keeps the logarithms finite for large logits.
    log_p = F.logsigmoid(logits)
    log_not_p = F.logsigmoid(-logits)
    p = torch.sigmoid(logits)
    positive = truth.eq(1).float()
    positive_loss = -((1 - p) ** 2) * log_p * positive
    negative_loss = -((1 - truth) ** 4) * (p ** 2) * log_not_p * (1 - positive)
    count = positive.sum().clamp(min=1)
    heat = (positive_loss.sum() + negative_loss.sum()) / count

    mask = encoded["mask"]
    objects = (mask.sum() / 2).clamp(min=1)
    size = F.l1_loss(outputs["size"] * mask, encoded["size"],
                     reduction="sum") / objects
    offset = F.l1_loss(outputs["offset"] * mask, encoded["offset"],
                       reduction="sum") / objects
    total = heat + size_weight * size + offset
    return total, {"heatmap": heat.item(), "size": size.item(),
                   "offset": offset.item()}


def decode(outputs, top_k=100, threshold=0.01):
    """Turn network outputs into per-image (boxes, scores, labels)."""
    heat = torch.sigmoid(outputs["heatmap"])
    # 3x3 max-pooling keeps local peaks only (a cheap form of NMS).
    heat = heat * (heat == F.max_pool2d(heat, 3, 1, 1))
    batch, num_classes, height, width = heat.shape
    scores, indices = heat.flatten(1).topk(min(top_k, heat[0].numel()))
    labels = indices // (height * width)
    cells = indices % (height * width)
    size = outputs["size"].view(batch, num_classes, 2, -1)
    offset = outputs["offset"].view(batch, num_classes, 2, -1)
    results = []
    for b in range(batch):
        keep = scores[b] > threshold
        c, cell = labels[b][keep], cells[b][keep]
        wh = size[b, c, :, cell].clamp(min=0)
        shift = offset[b, c, :, cell]
        centre = torch.stack([cell % width, cell // width], 1) + shift
        boxes = torch.cat([centre - wh / 2, centre + wh / 2], 1) * STRIDE
        results.append((boxes.cpu(), scores[b][keep].cpu(), c.cpu()))
    return results


# ------------------------------------------------------------------ evaluation
def map_at_50(ground_truth, detections, class_names):
    """mAP@0.5 with pycocotools. Inputs use [x1, y1, x2, y2] boxes."""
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
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = {
            "images": [{"id": i} for i in range(1, len(ground_truth) + 1)],
            "annotations": gt_anns,
            "categories": [{"id": i + 1, "name": n}
                           for i, n in enumerate(class_names)],
        }
        truth.createIndex()
        evaluator = COCOeval(truth, truth.loadRes(det_anns), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return max(float(evaluator.stats[1]), 0.0)


@torch.no_grad()
def evaluate(model, loader, class_names, device):
    model.eval()
    total, count, truths, detections = 0.0, 0, [], []
    for images, targets in loader:
        outputs = model(images.to(device, non_blocking=True))
        grid = images.shape[-1] // STRIDE
        encoded = encode_targets(targets, len(class_names), grid, device)
        loss, _ = detection_loss(outputs, encoded)
        total += loss.item() * len(images)
        count += len(images)
        truths += targets
        detections += decode(outputs)
    return total / count, map_at_50(truths, detections, class_names)


def train_one_epoch(model, loader, optimizer, num_classes, device):
    model.train()
    total, count = 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        encoded = encode_targets(
            targets, num_classes, images.shape[-1] // STRIDE, device)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = detection_loss(model(images), encoded)
        if not torch.isfinite(loss):
            raise RuntimeError("loss is not finite; lower the learning rate")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        total += loss.item() * len(images)
        count += len(images)
    return total / count


class EarlyStopping:
    """Stop after `patience` epochs without an improvement in val loss."""

    def __init__(self, patience=8, min_delta=1e-3):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.stale = 0

    def step(self, value):
        """Record a value; return True if it is a new best."""
        if value < self.best - self.min_delta:
            self.best, self.stale = value, 0
            return True
        self.stale += 1
        return False

    @property
    def should_stop(self):
        return self.stale >= self.patience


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


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    validate(args.annotations)  # schema compliance before training
    coco = json.loads(Path(args.annotations).read_text(encoding="utf-8"))
    train_ids, val_ids = split_by_author(coco["images"], seed=args.seed)
    augment = True
    if args.overfit:
        train_ids = val_ids = train_ids[:args.overfit]
        augment = False
    common = {"annotation_file": args.annotations,
              "image_dir": args.images, "size": args.size}
    train_set = CocoDetectionDataset(
        image_ids=train_ids, augment=augment, **common)
    val_set = CocoDetectionDataset(image_ids=val_ids, **common)
    train_loader = build_loader(
        train_set, args.batch_size, shuffle=True, seed=args.seed)
    val_loader = build_loader(val_set, args.batch_size)
    names = train_set.class_names

    model = CenterDetector(len(names)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=3)
    patience = args.epochs if args.overfit else args.patience
    stopper = EarlyStopping(patience)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "metrics.jsonl"
    log_path.write_text("", encoding="utf-8")
    writer = SummaryWriter(str(out / "tb"))
    parameters = sum(p.numel() for p in model.parameters())
    print(f"device={device} train={len(train_set)} val={len(val_set)} "
          f"parameters={parameters / 1e6:.2f}M")

    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(
            model, train_loader, optimizer, len(names), device)
        val_loss, val_map = evaluate(model, val_loader, names, device)
        scheduler.step(val_loss)
        improved = stopper.step(val_loss)

        record = {"epoch": epoch, "train_loss": round(train_loss, 4),
                  "val_loss": round(val_loss, 4),
                  "val_map50": round(val_map, 4), "lr": lr}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        for key in ("train_loss", "val_loss", "val_map50", "lr"):
            writer.add_scalar(key, record[key], epoch)
        # A separate loader-free sample keeps the training RNG stream intact.
        with torch.random.fork_rng():
            torch.manual_seed(args.seed + epoch)
            samples = [train_set[i] for i in range(min(4, len(train_set)))]
        canvases = draw_boxes(*zip(*samples))
        writer.add_images("augmented", canvases, epoch, dataformats="NHWC")
        grid = cv2.cvtColor(np.hstack(canvases), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out / "augmented_latest.jpg"), grid)
        writer.flush()

        state = {"model": model.state_dict(), "classes": names,
                 "size": args.size, "epoch": epoch}
        torch.save(state, out / "last.pt")
        if improved:
            torch.save(state, out / "best.pt")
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
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overfit", type=int, default=0)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
