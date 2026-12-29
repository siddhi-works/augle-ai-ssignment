"""Version 2 of the own detector. Still a CNN with centre heatmaps, trained from random weights.

What changed against version 1 (train.CenterDetector), and the measurement behind it:
- It sees the whole photo. One output of version 1 saw 215 px of 512, so large workers did not fit.
- Boxes per class. In version 1 a person and their vest shared one size map, and in 43% of the
  labelled pairs their centres are at most 5 cells apart: one place had to give two sizes.
- Many cells of an object train its box, not only the centre cell (as in TTFNet, arXiv 1909.00700),
  with an overlap loss (GIoU) instead of the size error in cells.
- Deeper where the picture is small. Batch norm, because it now trains with larger batches.
"""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

STRIDE = 4
REACH = 0.54  # the part of a box, around its centre, whose cells learn it (TTFNet's value)
BOX_UNIT = 16.0  # px; the network predicts distances in this unit
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def place(image, size, scale, dx=0.0, dy=0.0, flip=False):
    """The scaled photo on a grey square; dx, dy: its left and upper edge there. Training and the apps both use this."""
    height, width = image.shape[:2]
    if scale < 0.7:  # warpAffine only samples: much smaller photos are averaged first
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    sx, sy = width * scale / image.shape[1], height * scale / image.shape[0]
    # half pixels: OpenCV counts from the middle of a pixel, boxes from its edge
    matrix = np.float32([[-sx, 0, dx + width * scale - (sx + 1) / 2] if flip else [sx, 0, dx + (sx - 1) / 2], [0, sy, dy + (sy - 1) / 2]])
    return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))


def ready(images, device):
    """uint8 photos -> normalised input on the GPU."""
    x = images.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    return ((x - torch.tensor(MEAN, device=device).view(1, 3, 1, 1)) / torch.tensor(STD, device=device).view(1, 3, 1, 1)).contiguous(memory_format=torch.channels_last)


def conv(inputs, outputs, kernel=3, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(outputs), nn.SiLU(inplace=True))


class Residual(nn.Module):
    """Two 3x3 convolutions around a skip connection."""

    def __init__(self, channels):
        super().__init__()
        self.first = conv(channels, channels)
        self.second = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1, bias=False), nn.BatchNorm2d(channels))
        nn.init.zeros_(self.second[1].weight)  # each block starts as "change nothing"

    def forward(self, x):
        return F.silu(x + self.second(self.first(x)))


class Context(nn.Module):
    """The strongest answers from ever larger neighbourhoods, side by side (spatial pyramid pooling)."""

    def __init__(self, channels):
        super().__init__()
        self.shrink, self.merge = conv(channels, channels // 2, 1), conv(channels * 2, channels, 1)

    def forward(self, x):
        parts = [self.shrink(x)]
        for _ in range(3):
            parts.append(F.max_pool2d(parts[-1], 5, 1, 2))
        return self.merge(torch.cat(parts, 1))


class DetectorV2(nn.Module):
    """Outputs at stride 4: class heatmaps (logits) and distances to the four box sides, px.

    box_classes: 1 = one box map for all classes, num_classes = one per class."""

    def __init__(self, num_classes, box_classes=None, channels=(32, 64, 128, 256, 320), depths=(1, 2, 3, 2), neck=(64, 128, 192)):
        super().__init__()
        self.num_classes, self.box_classes = num_classes, box_classes or num_classes
        self.stem = conv(3, channels[0], 3, 2)
        self.stages = nn.ModuleList(
            nn.Sequential(conv(channels[i], channels[i + 1], 3, 2), *(Residual(channels[i + 1]) for _ in range(depths[i]))) for i in range(4))
        self.context = nn.Sequential(Context(channels[4]), Residual(channels[4]))
        # top-down path: stride 32 -> 16 -> 8 -> 4
        wide = [channels[4], neck[2], neck[1], neck[0]]
        self.merge = nn.ModuleList(
            nn.Sequential(conv(wide[k] + channels[3 - k], wide[k + 1], 1), Residual(wide[k + 1])) for k in range(3))
        self.heatmap = self._head(neck[0], num_classes)
        self.box = self._head(neck[0], 4 * self.box_classes)
        nn.init.constant_(self.heatmap[-1].bias, -4.6)  # starts at 1% "object" everywhere

    @staticmethod
    def _head(inputs, outputs):
        return nn.Sequential(conv(inputs, inputs), conv(inputs, inputs), nn.Conv2d(inputs, outputs, 1))

    def forward(self, x):
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        x = self.context(x)
        for k, merge in enumerate(self.merge):
            lower = features[2 - k]
            x = merge(torch.cat([F.interpolate(x, size=lower.shape[-2:], mode="nearest"), lower], 1))
        return {"heatmap": self.heatmap(x), "box": F.softplus(self.box(x).float()) * BOX_UNIT}


# ------------------------------------------------------------- targets and loss
def encode(boxes, labels, photo, batch, num_classes, box_classes, height, width):
    """All objects of a batch at once. boxes: N x 4 px (x1, y1, x2, y2); photo: N, the photo of each object.

    Returns the heatmaps, and for the cells that learn a box: photo, class map, row, column, box and weight."""
    device = boxes.device
    heat = torch.zeros(batch * num_classes, height, width, device=device)
    if not len(boxes):
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return heat.view(batch, num_classes, height, width), (empty, empty, empty, empty), boxes.new_zeros(0, 4), boxes.new_zeros(0)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = area.argsort(descending=True)  # the smaller object wins a shared cell
    boxes, labels, photo, area = boxes[order], labels[order], photo[order], area[order]
    cells = boxes / STRIDE
    cx = ((cells[:, 0] + cells[:, 2]) / 2).clamp(0, width - 1e-3).floor()
    cy = ((cells[:, 1] + cells[:, 3]) / 2).clamp(0, height - 1e-3).floor()
    half_w, half_h = (cells[:, 2] - cells[:, 0]) / 2 * REACH, (cells[:, 3] - cells[:, 1]) / 2 * REACH
    dx = torch.arange(width, device=device)[None] - cx[:, None]
    dy = torch.arange(height, device=device)[None] - cy[:, None]
    gx = torch.exp(-dx ** 2 / (2 * (half_w / 3).clamp(min=0.5)[:, None] ** 2))
    gy = torch.exp(-dy ** 2 / (2 * (half_h / 3).clamp(min=0.5)[:, None] ** 2))
    gaussian = gy[:, :, None] * gx[:, None, :]
    inside = (dy.abs() <= half_h[:, None])[:, :, None] & (dx.abs() <= half_w[:, None])[:, None, :]
    inside |= (dy == 0)[:, :, None] & (dx == 0)[:, None, :]  # the centre always
    heat.index_reduce_(0, photo * num_classes + labels, gaussian * inside, "amax")
    owner = torch.zeros(batch * box_classes, height, width, device=device)
    rank = torch.arange(1, len(boxes) + 1, device=device).float()
    group = photo * box_classes + (labels if box_classes > 1 else 0)
    owner.index_reduce_(0, group, inside * rank[:, None, None], "amax")
    g, y, x = owner.nonzero(as_tuple=True)
    winner = owner[g, y, x].long() - 1
    weight = gaussian[winner, y, x]
    total = torch.zeros(len(boxes), device=device).index_add_(0, winner, weight)
    weight = weight / total[winner] * (area[winner] / STRIDE ** 2).clamp(min=1).log1p()  # large objects count a little more
    return heat.view(batch, num_classes, height, width), (g // box_classes, g % box_classes, y, x), boxes[winner], weight


def places(boxes, labels, photo, batch, num_classes, height, width):
    """B x C x H x W, 1 at the cells whose middle lies in one of these boxes (N x 4 px) of that photo and class."""
    mask = torch.zeros(batch, num_classes, height, width)
    cells = (boxes / STRIDE - 0.5).ceil().clamp(min=0).long().tolist()
    for (x1, y1, x2, y2), c, p in zip(cells, labels.tolist(), photo.tolist()):
        mask[p, c, y1:y2, x1:x2] = 1
    return mask


def corners(side, x, y):
    """Boxes (x1, y1, x2, y2 in px) from the cells x, y and the distances to the four sides."""
    px, py = (x + 0.5) * STRIDE, (y + 0.5) * STRIDE
    return torch.stack([px - side[:, 0], py - side[:, 1], px + side[:, 2], py + side[:, 3]], 1)


def giou(a, b):
    """Generalised overlap of box pairs, -1 to 1."""
    inter = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp(min=0).prod(1)
    hull = (torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])).clamp(min=0).prod(1)
    union = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(1) + (b[:, 2:] - b[:, :2]).clamp(min=0).prod(1) - inter
    return inter / union.clamp(min=1e-6) - (hull - union) / hull.clamp(min=1e-6)


def loss_v2(outputs, boxes, labels, photo, unknown=None, box_weight=5.0):
    """Focal loss on the heatmaps and GIoU on the boxes, both in full precision.

    unknown: B x C x H x W, 1 where a class may be present without a label: no penalty there."""
    logits, distances = outputs["heatmap"].float(), outputs["box"].float()
    batch, num_classes, height, width = logits.shape
    truth, (b, c, y, x), wanted, weight = encode(boxes, labels, photo, batch, num_classes, distances.shape[1] // 4, height, width)
    p, positive = torch.sigmoid(logits), truth.eq(1)
    right = -((1 - p) ** 2 * F.logsigmoid(logits))[positive].sum()
    wrong = -(1 - truth) ** 4 * p ** 2 * F.logsigmoid(-logits) * ~positive
    if unknown is not None:
        wrong = wrong * (1 - unknown)
    heat = (right + wrong.sum()) / positive.sum().clamp(min=1)
    if not len(b):
        return heat + 0 * distances.sum(), {"heat": heat.item(), "box": 0.0}
    found = corners(distances.view(batch, -1, 4, height, width)[b, c, :, y, x], x, y)
    box = ((1 - giou(found, wanted)) * weight).sum() / weight.sum()
    return heat + box_weight * box, {"heat": heat.item(), "box": box.item()}


@torch.no_grad()
def decode_v2(outputs, top_k=100, threshold=0.01, nms_iou=0.6):
    """Per photo: boxes in px, scores and labels, as train.decode gives them."""
    heat = torch.sigmoid(outputs["heatmap"].float())
    heat = heat * (heat == F.max_pool2d(heat, 3, 1, 1))
    batch, num_classes, height, width = heat.shape
    scores, index = heat.flatten(1).topk(min(top_k, heat[0].numel()))
    results = []
    for b in range(batch):
        keep = scores[b] > threshold
        s, k = scores[b][keep], index[b][keep]
        c, y, x = k // (height * width), k % (height * width) // width, k % width
        maps = outputs["box"][b].float().view(-1, 4, height, width)
        boxes = corners(maps[c if len(maps) > 1 else torch.zeros_like(c), :, y, x], x, y)
        boxes = boxes.clamp(min=0).minimum(boxes.new_tensor([width, height, width, height]) * STRIDE)
        one = batched_nms(boxes, s, c, nms_iou)
        results.append((boxes[one].cpu(), s[one].cpu(), c[one].cpu()))
    return results


def start_from(model, weights, classes=None):
    """Copy pretrained weights. classes: for each class of the model, the old class whose last layer it starts from (or None)."""
    own, copied = model.state_dict(), 0
    for name, value in weights.items():
        last = name.startswith(("heatmap.2.", "box.2."))
        if name in own and own[name].shape == value.shape and not (last and classes):
            own[name] = value.clone()
            copied += 1
        elif last and classes:
            step = 4 if name.startswith("box") else 1
            old = len(value) // step
            for new, source in enumerate(classes):
                if source is not None and (step == 1 or model.box_classes > 1):
                    source = source if old > 1 else 0
                    own[name][new * step:(new + 1) * step] = value[source * step:(source + 1) * step]
            copied += 1
    model.load_state_dict(own)
    return copied, len(own)


def load(path, device="cpu"):
    """(model, class names, input size) of a saved detector."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = DetectorV2(len(saved["classes"]))
    model.load_state_dict(saved["model"])  # saved in half precision, copied into full precision
    return model.to(device).eval(), saved["classes"], saved["size"]
