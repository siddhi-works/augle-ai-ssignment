"""Free changes after the network: other limits for double boxes, and boxes averaged with their neighbours. CPU, no training.

    python analysis/decode_options.py       needs analysis/raw_outputs.py first

Compared on the development photos; the used-up final test and photos of the training are shown for information only.
Writes outputs/decode_options.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import batched_nms, box_iou

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.raw_outputs import OUT, photo_list  # noqa: E402
from analysis.where_lost import NAMES, SIZE, STRIDE, boxes_at, matched  # noqa: E402

OPTIONS = {"as it is (0.6)": (0.6, False), "limit 0.5": (0.5, False), "limit 0.7": (0.7, False), "limit 0.8": (0.8, False), "0.6 and averaged": (0.6, True), "0.7 and averaged": (0.7, True)}


def one_photo(job):
    k, r = job
    raw = np.load(OUT / "raw" / f"{k:05d}.npz")
    heat, box = torch.from_numpy(raw["heat"]).float(), torch.from_numpy(raw["box"]).float().view(4, 4, SIZE // STRIDE, SIZE // STRIDE)
    truth = torch.tensor([[x, y, x + w, y + h] for x, y, w, h, _ in r["boxes"]], dtype=torch.float32).reshape(-1, 4) * SIZE / max(r["width"], r["height"])
    label = torch.tensor([b[4] - 1 for b in r["boxes"]], dtype=torch.long)
    peak = heat * (heat == F.max_pool2d(heat[None], 3, 1, 1)[0])
    s, index = peak.flatten().topk(100)
    index, s = index[s > 0.01], s[s > 0.01]
    c, y, x = index // 160 ** 2, index % 160 ** 2 // 160, index % 160
    b = boxes_at(box, c, y, x)
    hc, hy, hx = (heat > 0.05).nonzero(as_tuple=True)
    around, weight = boxes_at(box, hc, hy, hx), heat[hc, hy, hx]
    out = {}
    for name, (limit, average) in OPTIONS.items():
        keep = batched_nms(b, s, c, limit)
        bb, ss, cc = b[keep].clone(), s[keep], c[keep]
        if average:  # every kept box becomes the score-weighted mean of the boxes of its class that overlap it by 0.65
            for i in range(len(bb)):
                same = hc == cc[i]
                if same.any():
                    w = weight[same] * (box_iou(bb[i][None], around[same])[0] >= 0.65)
                    if w.sum() > 0:
                        bb[i] = (around[same] * w[:, None]).sum(0) / w.sum()
        stay = torch.ones(len(bb), dtype=torch.bool)
        for v in (cc == 2).nonzero()[:, 0].tolist():
            surer = (cc == 3) & (ss > ss[v])
            stay[v] = not (surer.any() and box_iou(bb[v][None], bb[surer]).max() >= 0.5)
        for item in range(3):
            if NAMES[item] in r["labeled"]:
                mine, real = (cc == item) & stay, truth[label == item]
                hit = matched(real, bb[mine], ss[mine])
                right = np.zeros(int(mine.sum()), bool)
                right[hit[hit >= 0].numpy()] = True
                out[name, item] = (ss[mine].numpy(), right, len(real))
    return r["set"], out


def ap(parts):
    scores, right, count = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), sum(p[2] for p in parts)
    tp = np.cumsum(right[np.argsort(-scores, kind="stable")])
    precision = np.maximum.accumulate((tp / np.arange(1, len(tp) + 1))[::-1])[::-1]
    return 100 * np.r_[precision, 0][np.searchsorted(tp / count, np.linspace(0, 1, 101))].mean()


def main():
    jobs = [(k, r) for k, r in enumerate(photo_list()) if r["set"] != "sh17" and (OUT / "raw" / f"{k:05d}.npz").exists()]
    with ProcessPoolExecutor(5, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        done = list(pool.map(one_photo, jobs, chunksize=8))
    report = {}
    for name in dict.fromkeys(s for s, _ in done):
        mine = [o for s, o in done if s == name]
        for option in OPTIONS:
            values = [round(float(ap([o[option, i] for o in mine if (option, i) in o])), 1) for i in range(3)
                      if sum(o[option, i][2] for o in mine if (option, i) in o) > 20]
            report.setdefault(f"{name} ({len(mine)} photos)", {})[option] = [*values, "mean", round(float(np.mean(values)), 1)]
    Path("outputs/decode_options.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, r in report.items():
        print(name, *(f"\n   {k}: {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
