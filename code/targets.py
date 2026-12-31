"""Which cells of an object learn "here it is", and what do they learn? Two switches, everything else stays as in detector_v2.loss_v2.

cells  = "centre": only the middle cell (as before)     | "chosen": up to 10 cells whose score and box are best right now
value  = "one":    these cells learn 1 (as before)      | "fit":    they learn how well their own box fits (0 to 1)

"centre" with "one" is exactly the old loss. The cells that train the box and the soft zone around the middle are the same in all four.
Chosen cells: score x fit^6 as in TOOD (arXiv 2108.07755), their number as in SimOTA (arXiv 2107.08430). Fit as target: VarifocalNet (arXiv 2008.13367).
"""
import torch
from torch.nn import functional as F

from detector_v2 import REACH, STRIDE, corners, encode, giou, loss_v2

MOST = 10


def iou(a, b):
    inter = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp(min=0).prod(1)
    area = lambda v: (v[:, 2:] - v[:, :2]).clamp(min=0).prod(1)
    return inter / (area(a) + area(b) - inter).clamp(min=1e-6)


def owned(boxes, group, batch, height, width):
    """Cells of the middle part of each object: number of the object, row, column. Of the objects of one group (one box map) a cell belongs to the smallest. And the middle cells."""
    device = boxes.device
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    order = area.argsort(descending=True)
    cells = boxes[order] / STRIDE
    cx = ((cells[:, 0] + cells[:, 2]) / 2).clamp(0, width - 1e-3).floor()
    cy = ((cells[:, 1] + cells[:, 3]) / 2).clamp(0, height - 1e-3).floor()
    half_w, half_h = (cells[:, 2] - cells[:, 0]) / 2 * REACH, (cells[:, 3] - cells[:, 1]) / 2 * REACH
    dx = (torch.arange(width, device=device)[None] - cx[:, None]).abs()
    dy = (torch.arange(height, device=device)[None] - cy[:, None]).abs()
    inside = (dy <= half_h[:, None])[:, :, None] & (dx <= half_w[:, None])[:, None, :]
    rank = torch.arange(1, len(boxes) + 1, device=device).float()
    owner = torch.zeros(batch, height, width, device=device)
    owner.index_reduce_(0, group[order], inside * rank[:, None, None], "amax")
    b, y, x = owner.nonzero(as_tuple=True)
    middle_y, middle_x = torch.empty_like(order), torch.empty_like(order)
    middle_y[order], middle_x[order] = cy.long(), cx.long()
    return order[owner[b, y, x].long() - 1], y, x, middle_y, middle_x


@torch.no_grad()
def choose(p, distances, boxes, labels, photo):
    """The best cells of each object: object, row, column, target "fit". p: B x C x H x W scores; distances: B x 4M x H x W, M = 1 or C box maps."""
    batch, _, height, width = p.shape
    maps = distances.shape[1] // 4
    group = photo * maps + (labels if maps > 1 else 0)
    distances = distances.reshape(batch * maps, 4, height, width)
    k, y, x, middle_y, middle_x = owned(boxes, group, batch * maps, height, width)
    without = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
    without[k] = False  # completely behind smaller objects: these keep their middle cell
    lost = without.nonzero()[:, 0]
    k, y, x = torch.cat([k, lost]), torch.cat([y, middle_y[lost]]), torch.cat([x, middle_x[lost]])
    fit = iou(corners(distances[group[k], :, y, x], x, y), boxes[k])
    good = p[photo[k], labels[k], y, x] * fit ** 6
    order = (good + 1e-12 * fit).argsort(descending=True, stable=True)
    order = order[k[order].argsort(stable=True)]  # object by object, the best first
    k, y, x, fit, good = k[order], y[order], x[order], fit[order], good[order]
    first = torch.searchsorted(k, torch.arange(len(boxes), device=k.device))
    place = torch.arange(len(k), device=k.device) - first[k]
    by_fit = fit.argsort(descending=True, stable=True)
    by_fit = by_fit[k[by_fit].argsort(stable=True)]  # the sum of the ten best fits says how many cells an object gets
    number = torch.zeros(len(boxes), device=k.device).index_add_(0, k, fit[by_fit] * (place < MOST)).round().clamp(1, MOST)
    best_good = torch.zeros(len(boxes), device=k.device).index_reduce_(0, k, good, "amax")
    best_fit = torch.zeros(len(boxes), device=k.device).index_reduce_(0, k, fit, "amax")
    take = place < number[k]
    value = torch.where(best_good[k] > 0, good / best_good[k].clamp(min=1e-20), (place == 0).float()) * best_fit[k]
    return k[take], y[take], x[take], value[take]


def loss_with(cells, value):
    """A function with the arguments of loss_v2. The heat part is divided by the sum of the targets (before: the number of objects)."""
    assert cells in ("centre", "chosen") and value in ("one", "fit")
    if (cells, value) == ("centre", "one"):
        return loss_v2

    def loss(outputs, boxes, labels, photo, unknown=None, box_weight=5.0):
        logits, distances = outputs["heatmap"].float(), outputs["box"].float()
        batch, num_classes, height, width = logits.shape
        maps = distances.shape[1] // 4
        distances = distances.reshape(batch * maps, 4, height, width)
        truth, (b, m, y, x), wanted, weight = encode(boxes, labels, photo, batch, num_classes, maps, height, width)
        p = torch.sigmoid(logits)
        target, positive = torch.zeros(p.shape, device=p.device), torch.zeros(p.shape, dtype=torch.bool, device=p.device)
        if len(boxes):
            if cells == "chosen":
                k, py, px, fit = choose(p.detach(), distances.detach().reshape(batch, 4 * maps, height, width), boxes, labels, photo)
                pb, pc = photo[k], labels[k]
            else:
                pb, pc, py, px = truth.eq(1).nonzero(as_tuple=True)
                fit = torch.zeros(len(pb), device=boxes.device)
                middle = ((boxes[:, :2] + boxes[:, 2:]) / 2 / STRIDE).clamp(min=0)
                mx, my = middle[:, 0].clamp(max=width - 1e-3).long(), middle[:, 1].clamp(max=height - 1e-3).long()
                own = iou(corners(distances.detach()[photo * maps + (labels if maps > 1 else 0), :, my, mx], mx, my), boxes)
                table = torch.zeros(p.shape, device=p.device)
                flat = ((photo * num_classes + labels) * height + my) * width + mx
                table.view(-1).index_reduce_(0, flat, own, "amax")  # two objects of one class in one cell: the better fit
                fit = table[pb, pc, py, px]
            positive[pb, pc, py, px] = True
            target.view(-1).index_reduce_(0, ((pb * num_classes + pc) * height + py) * width + px, torch.ones_like(fit) if value == "one" else fit, "amax")
        if value == "one":
            right = -((1 - p) ** 2 * F.logsigmoid(logits))[positive].sum()
        else:
            q = target[positive]
            right = -(q * (q * F.logsigmoid(logits[positive]) + (1 - q) * F.logsigmoid(-logits[positive]))).sum()
        wrong = -(1 - truth) ** 4 * p ** 2 * F.logsigmoid(-logits) * ~positive
        if unknown is not None:
            wrong = wrong * (1 - unknown)
        heat = (right + wrong.sum()) / target[positive].sum().clamp(min=1)
        if not len(b):
            return heat + 0 * distances.sum(), {"heat": heat.item(), "box": 0.0}
        found = corners(distances[b * maps + m, :, y, x], x, y)
        box = ((1 - giou(found, wanted)) * weight).sum() / weight.sum()
        return heat + box_weight * box, {"heat": heat.item(), "box": box.item()}
    return loss
