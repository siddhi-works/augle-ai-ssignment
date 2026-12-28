"""Where does version 2 lose an object: no answer, a wrong box, or a filter? And do its boxes follow each source's habits?

    python analysis/where_lost.py       needs analysis/raw_outputs.py first

For every labelled person, hard hat and vest, from the raw maps:
- stages: a peak of the right class with IoU >= 0.5 before any filter, in the best 100 of the photo, over 0.01, after the
  removal of double boxes, after the jacket rule, over the cut-off of the app;
- the box that the network gives at the labelled centre, whatever its score, and the best box anywhere inside the object;
- side by side: how far each side of the matched box lies outside (+) or inside (-) the label, as a part of its size.
Writes outputs/where_lost.json and one row per object to STORE/PPE_v2_diagnosis/objects.json.
"""
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import batched_nms, box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.raw_outputs import OUT, photo_list  # noqa: E402
from detector_v2 import REACH, STRIDE  # noqa: E402

NAMES, CUT, SIZE = ["person", "hard hat", "safety vest", "hi-vis jacket"], [0.25, 0.35, 0.25], 640
STAGES = ["any peak", "best 100", "over 0.01", "no double", "jacket rule", "app cut-off"]


def boxes_at(box, c, y, x):
    side = box[c, :, y, x]
    px, py = (x + 0.5) * STRIDE, (y + 0.5) * STRIDE
    return torch.stack([px - side[:, 0], py - side[:, 1], px + side[:, 2], py + side[:, 3]], 1).clamp(0, SIZE)


def matched(truth, boxes, scores, least=0.5):
    """COCO matching for one class: for each true box the index of its box, or -1."""
    hit = torch.full((len(truth),), -1)
    if not len(truth) or not len(boxes):
        return hit
    grid = box_iou(boxes, truth)
    close = (grid.max(1)[0] >= least).nonzero()[:, 0]  # all others can match nothing
    for k in close[scores[close].argsort(descending=True)].tolist():
        row = grid[k].clone()
        row[hit >= 0] = -1
        best, j = row.max(0)
        if best >= least:
            hit[j] = k
    return hit


def one_photo(job):
    k, r = job
    raw = np.load(OUT / "raw" / f"{k:05d}.npz")
    heat, box = torch.from_numpy(raw["heat"]).float(), torch.from_numpy(raw["box"]).float().view(4, 4, SIZE // STRIDE, SIZE // STRIDE)
    scale = SIZE / max(r["width"], r["height"])
    truth = torch.tensor([[x, y, x + w, y + h] for x, y, w, h, _ in r["boxes"]], dtype=torch.float32).reshape(-1, 4) * scale
    label = torch.tensor([b[4] - 1 for b in r["boxes"]], dtype=torch.long)
    peak = heat * (heat == F.max_pool2d(heat[None], 3, 1, 1)[0])
    c, y, x = (peak > 0.0005).nonzero(as_tuple=True)
    s = peak[c, y, x]
    b = boxes_at(box, c, y, x)
    top = torch.zeros(len(s), dtype=torch.bool)
    top[s.argsort(descending=True)[:100]] = True
    over = top & (s > 0.01)
    single = torch.zeros_like(over)
    index = over.nonzero()[:, 0]
    single[index[batched_nms(b[index], s[index], c[index], 0.6)]] = True
    ruled = single.clone()
    jackets = single & (c == 3)
    for v in (single & (c == 2)).nonzero()[:, 0].tolist():
        surer = jackets & (s > s[v])
        if surer.any() and box_iou(b[v][None], b[surer]).max() >= 0.5:
            ruled[v] = False
    rows = []
    for item in range(3):
        if NAMES[item] not in r["labeled"]:
            continue
        mine, real = c == item, truth[label == item]
        masks = [mine, mine & top, mine & over, mine & single, mine & ruled, mine & ruled & (s >= CUT[item])]
        hits = [matched(real, b[m], s[m]) for m in masks]
        near = matched(real, b[masks[4]], s[masks[4]], 0.3)
        loose = b[masks[4]][near.clamp(min=0)] if len(real) and masks[4].any() else real
        others = box_iou(real, real).fill_diagonal_(0).max(1)[0] if len(real) > 1 else torch.zeros(len(real))
        for j, t in enumerate(real):
            w, h = (t[2:] - t[:2]).clamp(min=1e-3).tolist()
            cx, cy = (int(min(v / STRIDE, SIZE / STRIDE - 1)) for v in ((t[0] + t[2]) / 2, (t[1] + t[3]) / 2))
            rx, ry = int(w / 2 * REACH / STRIDE), int(h / 2 * REACH / STRIDE)
            y0, y1, x0, x1 = max(0, cy - ry), min(159, cy + ry), max(0, cx - rx), min(159, cx + rx)
            yy, xx = (v.flatten() for v in torch.meshgrid(torch.arange(y0, y1 + 1), torch.arange(x0, x1 + 1), indexing="ij"))
            zone = boxes_at(box, torch.full_like(yy, item), yy, xx)
            quality, strength = box_iou(t[None], zone)[0], heat[item, yy, xx]
            sure = int(strength.argmax())
            row = {"photo": k, "set": r["set"], "item": NAMES[item], "height": h, "width": w, "crowd": round(float(others[j]), 3),
                   "stages": [bool(m[j] >= 0) for m in hits], "score in the object": round(float(strength[sure]), 3),
                   "IoU at the centre": round(float(quality[len(yy) // 2 if len(yy) == 1 else int(((yy - cy) ** 2 + (xx - cx) ** 2).argmin())]), 3),
                   "IoU at the surest cell": round(float(quality[sure]), 3), "best IoU in the object": round(float(quality.max()), 3),
                   "at the edge": bool(t[0] < 2 or t[1] < 2 or t[2] > r["width"] * scale - 2 or t[3] > r["height"] * scale - 2)}
            if near[j] >= 0:
                f = loose[j]
                row["sides"] = [round(float(v), 4) for v in ((t[0] - f[0]) / w, (t[1] - f[1]) / h, (f[2] - t[2]) / w, (f[3] - t[3]) / h)]
                row["score"] = round(float(s[masks[4]][near[j]]), 3)
                row["IoU"] = round(float(box_iou(t[None], f[None])[0, 0]), 3)
            rows.append(row)
    return rows


def main():
    jobs = [(k, r) for k, r in enumerate(photo_list()) if (OUT / "raw" / f"{k:05d}.npz").exists()]
    with ProcessPoolExecutor(5, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        objects = [o for rows in pool.map(one_photo, jobs, chunksize=8) for o in rows]
    (OUT / "objects.json").write_text(json.dumps(objects), encoding="utf-8")
    groups, report = defaultdict(list), {}
    for o in objects:
        groups[o["set"], o["item"]].append(o)
    for (name, item), rows in groups.items():
        near = [o for o in rows if "sides" in o]
        lost = [o for o in rows if not o["stages"][0]]
        report.setdefault(name, {})[item] = {
            "objects": len(rows), "found up to each stage": dict(zip(STAGES, np.sum([o["stages"] for o in rows], 0).tolist())),
            "no usable peak": {"all": len(lost), "good box at the surest cell": sum(o["IoU at the surest cell"] >= 0.5 for o in lost),
                               "good box somewhere in the object": sum(o["best IoU in the object"] >= 0.5 for o in lost),
                               "score in the object over the cut-off": sum(o["score in the object"] >= CUT[NAMES.index(item)] for o in lost)},
            "median IoU of near and right boxes": round(float(np.median([o["IoU"] for o in near])), 3) if near else None,
            "median side error, left top right bottom": np.round(np.median([o["sides"] for o in near], 0), 3).tolist() if near else None}
        print(name, "|", item, json.dumps(report[name][item]), flush=True)
    Path("outputs/where_lost.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
