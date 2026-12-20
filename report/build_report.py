"""Build the project report from report/content.py and the files in outputs/.

Writes report/report_body.html (shown in the app's Project Report tab),
report/report_data.json (data for the interactive widgets) and
report/Project_Report.pdf (the same text, print layout).

Usage: python report/build_report.py        (needs playwright + chromium)
       python report/build_report.py --no-pdf
"""
import argparse
import html
import re
import json
import math
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import content as C  # noqa: E402

KIND = {"data": ("#e0f2f7", "#0e7490"), "prep": ("#e4eefc", "#1f63bd"), "model": ("#efe8fb", "#6d4bc3"),
        "eval": ("#f6ebe0", "#8a4b1d"), "llm": ("#f7e6f3", "#a1488e"), "ship": ("#eceff3", "#4a5866")}
SERIES = {"auto": "#2a78d6", "hand": "#e0a100", "ath": "#12805c"}
SHORT = {"s1": "Purpose", "s2": "Big picture", "s3": "Collect", "s4": "Auto-labels", "s5": "Label check", "s6": "Test split",
         "s7": "Photo changes", "s8": "Feeding", "s9": "Model", "s10": "Outputs", "s11": "Loss", "s12": "Training", "s13": "Best model",
         "s14": "Scores", "s15": "Boxes", "s16": "Hat/vest check", "s17": "Data helper", "s18": "Experiments", "s19": "Tests, hosting",
         "s20": "Limits, next"}
E = html.escape
PLAIN = {
    "dHash dedupe": "Remove near-copies", "<= 5 bits": "few pixels differ", "Mask to polygon": "Mask to outline", "approxPolyDP": "simplify shape",
    "Exact-name filter": "Keep exact names", "NMS per class": "Remove duplicate boxes", "IoU 0.5": "overlap 0.5", "SAM masks": "SAM draws outlines",
    "box prompts": "one per box", "COCO JSON": "Label file", "box from polygon": "box from outline", "jsonschema": "Format check", "shape": "fields and types",
    "IDs + references": "IDs and links", "bbox inside image": "Boxes inside photo", "even polygons": "valid outlines", "pycocotools load": "Standard tool opens it",
    "annotations.json": "Label file", "Author-grouped split": "Split by photographer", "Freeze val_files.json": "Freeze test list",
    "Hand-correct val": "Correct test labels", "Keep val authors out": "Keep test authors out", "Letterbox 512": "Resize to 512",
    "One 3x3 matrix": "One matrix", "Warp image + polygons": "Move photo and outlines", "Boxes from masks": "Boxes from outlines",
    "Colour jitter": "Colour changes", "Mosaic / copy-paste": "Mosaic, copy-paste", "Normalise": "Scale colours", "ImageNet constants": "fixed numbers",
    "CocoDetectionDataset": "Dataset code", "image 3x512x512 + target": "Photo + labels", "collate": "Group a batch", "stack images, list targets": "stack photos",
    "DataLoader": "Batch loader", "Top-down fusion": "Merge deep and fine layers", "Fuse block": "Smoothing block", "3 heads": "3 outputs",
    "Heatmap head": "Heatmap output", "Size head": "Size output", "Offset head": "Offset output", "Fused map": "Merged layers", "Decode": "Make boxes",
    "box = centre +- size/2": "centre, half size each way", "COCO boxes / 4": "Boxes / 4", "Gaussian at centre": "Soft blob at centre",
    "sigma = max(extent/8, 0.7)": "spread set by object size", "Sparse size + offset": "Size and offset at centre", "Focal loss": "Centre loss",
    "L1 size x 0.1": "Size error x 0.1", "L1 offset x 1.0": "Offset error x 1.0", "float32": "full precision", "Encode targets": "Build targets",
    "Forward (AMP)": "Predict (fast maths)", "CUDA only": "GPU only", "Loss float32": "Measure error", "Backward": "Learn from error", "GradScaler": "scaled",
    "Clip grad 10": "Limit big steps", "AdamW step": "Update the model", "Schedule + EMA": "Speed schedule + average", "Validate EMA model": "Score the model",
    "Log metrics.jsonl": "Write the log", "+ TensorBoard": "+ charts", "EarlyStopping": "Stop if no gain", "best.pt if mAP up": "Save best.pt if better",
    "last.pt always": "last.pt every round", "IoU with truth": "Overlap with truth", ">= 0.5": "at least 0.5", "TP / FP / FN": "Right, wrong, missed",
    "AP per class": "Score per item", "mAP@0.5": "Overall score", "Heatmap sigmoid": "Heatmap to chances", "3x3 max-pool peaks": "Keep local peaks",
    "Top 100, > 0.01": "Top 100 above 0.01", "Box from centre + offset + size": "Build a box", "Per-class NMS": "Remove duplicate boxes",
    "Optional TTA": "Careful check (optional)", "6 views": "6 versions", "Weighted box fusion": "Merge the versions",
    "Drop nested person boxes": "Drop boxes inside boxes", "> 70% inside": "over 70% inside", "Hat centre in top 35%": "Hat on the head",
    "+5% above": "top 35% of the body", "Vest centre inside box": "Vest on the body", "Each item used once": "Use each item once",
    "Hat: yes / not seen": "Hat: seen or not", "Vest: yes / not seen": "Vest: seen or not", "MiniLM embed": "Turn text into numbers",
    "all-MiniLM-L6-v2": "small search model", "Chroma top 6": "Find the 6 best facts", "Gemini, temp 0": "Gemini AI", "tools offered": "may ask for a tool",
    "Tool call?": "Needs a tool?", "allow-list + checks": "safe tools only", "Python tool runs": "Tool runs", "result back": "result returned",
    "Max 5 rounds": "At most 5 rounds", "Answer with [chunk ids]": "Answer with sources", "+ tool trace in UI": "+ tool trail shown",
    "Code + pinned requirements": "Code + fixed versions", "77 offline tests": "77 tests", "Secrets in .env": "Keys kept private", "git-ignored": "not in Git",
    "Hardened server": "Locked-down server", "Streamlit now": "Streamlit app", "HF Space planned": "Hugging Face planned", "Ablations + seeds": "One-change tests",
    "Pretrained baseline + export": "Pretrained comparison", "ONNX, timing": "speed test", "Monitoring + CI": "Monitoring, automatic tests",
    "Auto-label": "Auto-label", "Validate + split": "Check + split", "Augment": "Change photos", "CNN + loss": "Model + loss", "Decode + NMS": "Make boxes",
    "Score": "Score", "Auditor": "Data helper", "RAG + tools": "search + tools", "App + tests": "App + tests", "COCO, by author": "by photographer",
    "Per-worker check": "Hat/vest check", "hat? vest?": "hat? vest?", "Detect person / hat / vest": "Find people, hats, vests",
}



def wrap(text, width, lines):
    out = textwrap.wrap(text, max(6, width)) or [""]
    if len(out) > lines:
        out = out[:lines - 1] + [" ".join(out[lines - 1:])[:max(6, width) - 1] + "…"]
    return out


# ------------------------------------------------------------------ diagrams
def flow_svg(nodes, title, width=1000, maxrow=5, secs=None):
    nodes = [(PLAIN.get(a, a), PLAIN.get(b, b), k) for a, b, k in nodes]
    n = len(nodes)
    rows = math.ceil(n / maxrow)
    per = math.ceil(n / rows)
    gap = 30
    bw = (width - 16 - (per - 1) * gap) / per
    parts, y, prev = [], 6, None
    for r in range(rows):
        row = nodes[r * per:(r + 1) * per]
        lay = [(wrap(a, int(bw / 6.3), 3), wrap(b, int(bw / 5.4), 2) if b else [], k) for a, b, k in row]
        h = max(16 * len(a) + 13 * len(b) + 16 for a, b, _ in lay)
        xs = [8 + i * (bw + gap) for i in range(len(row))]
        for i, ((a, b, k), x) in enumerate(zip(lay, xs)):
            fill, stroke = KIND[k]
            sec = f' data-sec="{secs[r * per + i]}" tabindex="0" role="link" aria-label="{E(a[0] if a else "")}"' if secs else ""
            parts.append(f'<g class="node"{sec}><rect x="{x:.1f}" y="{y}" width="{bw:.1f}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')
            ty = y + 8 + 13
            for line in a:
                parts.append(f'<text x="{x + bw / 2:.1f}" y="{ty}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#15202b">{E(line)}</text>')
                ty += 16
            for line in b:
                parts.append(f'<text x="{x + bw / 2:.1f}" y="{ty - 2}" text-anchor="middle" font-size="10.5" fill="#46535f">{E(line)}</text>')
                ty += 13
            parts.append("</g>")
            if i:
                parts.append(f'<path d="M{x - gap + 3:.1f} {y + h / 2:.1f} L{x - 3:.1f} {y + h / 2:.1f}" stroke="#46535f" stroke-width="1.5" fill="none" marker-end="url(#ar)"/>')
        if prev:
            px, py = prev
            fx = xs[0] + bw / 2
            mid = y - 15
            parts.append(f'<path d="M{px:.1f} {py:.1f} L{px:.1f} {mid:.1f} L{fx:.1f} {mid:.1f} L{fx:.1f} {y - 3}" stroke="#46535f" stroke-width="1.5" fill="none" marker-end="url(#ar)"/>')
        prev = (xs[-1] + bw / 2, y + h)
        y += h + 30
    height = y - 24
    items = []
    for i, (a, b, k) in enumerate(nodes):
        fill, stroke = KIND[k]
        inner = f"{E(a)}" + (f"<small>{E(b)}</small>" if b else "")
        if secs:
            inner = f'<button type="button" data-sec="{secs[i]}">{inner}</button>'
        items.append(f'<li style="--c:{stroke};--f:{fill}">{inner}</li>')
    return (f'<svg class="flow" viewBox="0 0 {width} {height:.0f}" role="img" aria-label="{E(title)}">{ARROW}' + "".join(parts) + "</svg>"
            + f'<ol class="flowm" aria-label="{E(title)}">' + "".join(items) + "</ol>")


ARROW = ('<defs><marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
         '<path d="M2 1L8 5L2 9" fill="none" stroke="#46535f" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>')


def master_svg():
    lanes = [
        ("P1", "Data", "data", [("Collect photos", "s3"), ("Auto-labels", "s4"), ("Check label file", "s5"), ("Test split, hand-check, extra data", "s6")]),
        ("P2", "Preparing photos", "prep", [("Change photos: matrix, mosaic, paste", "s7"), ("Feed photos to the model", "s8")]),
        ("P3", "Model and training", "model", [("Model layers", "s9"), ("Outputs", "s10"), ("Targets and loss", "s11"), ("Training", "s12"), ("Best model", "s13")]),
        ("P4", "Measuring and predicting", "eval", [("How scoring works", "s14"), ("Predictions to boxes", "s15"), ("Hat/vest check", "s16")]),
        ("P5", "Data helper", "llm", [("AI helper with search and tools", "s17")]),
        ("P6", "Experiments and delivery", "ship", [("Experiments", "s18"), ("Tests and hosting", "s19"), ("Limits and fixes", "s20")]),
    ]
    W, lane_h, left = 1000, 66, 150
    out, y = [ARROW], 4
    for code, name, kind, nodes in lanes:
        fill, stroke = KIND[kind]
        out.append(f'<g class="lane" data-phase="{code}"><rect x="2" y="{y}" width="{W - 4}" height="{lane_h - 8}" rx="10" fill="{fill}" fill-opacity=".45" stroke="{stroke}" stroke-opacity=".35"/>'
                   f'<text x="14" y="{y + 24}" font-size="15" font-weight="800" fill="{stroke}">{code}</text>'
                   + "".join(f'<text x="14" y="{y + 38 + j * 12}" font-size="11" font-weight="600" fill="#15202b">{E(t)}</text>' for j, t in enumerate(wrap(name, 21, 2))))
        n = len(nodes)
        bw = min(150, (W - left - 30 - (n - 1) * 22) / n)
        for i, (label, sec) in enumerate(nodes):
            x = left + i * (bw + 22)
            lines = wrap(label, int(bw / 6.2), 3)
            out.append(f'<g class="node" data-sec="{sec}" tabindex="0" role="link" aria-label="{E(label)}"><rect x="{x:.1f}" y="{y + 7}" width="{bw:.1f}" height="{lane_h - 22}" rx="7" fill="#fff" stroke="{stroke}" stroke-width="1.3"/>')
            ty = y + 7 + (lane_h - 22) / 2 - (len(lines) - 1) * 7 + 4
            for line in lines:
                out.append(f'<text x="{x + bw / 2:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#15202b">{E(line)}</text>')
                ty += 14
            out.append("</g>")
            if i:
                out.append(f'<path d="M{x - 20:.1f} {y + lane_h / 2 - 4:.1f} L{x - 3:.1f} {y + lane_h / 2 - 4:.1f}" stroke="#46535f" stroke-width="1.5" fill="none" marker-end="url(#ar)"/>')
        out.append("</g>")
        y += lane_h
    for i in range(len(lanes) - 1):
        yy = 4 + (i + 1) * lane_h - 8
        out.append(f'<path d="M82 {yy - 4} L82 {yy + 6}" stroke="#46535f" stroke-width="1.8" fill="none" marker-end="url(#ar)"/>')
    h = y + 4
    out.append(f'<path d="M{W - 12} {4 + 3 * lane_h + 30} L{W - 12} {4 + 30}" stroke="#c4314b" stroke-width="1.6" stroke-dasharray="5 4" fill="none" marker-end="url(#ar)"/>')
    out.append(f'<text transform="translate({W - 18},{4 + 2 * lane_h + 40}) rotate(-90)" font-size="10.5" fill="#c4314b" text-anchor="middle">errors send work back to P1-P3</text>')
    lanes_html = "".join(
        f'<div class="mlane" style="--c:{KIND[k][1]};--f:{KIND[k][0]}"><b>{c} {E(n)}</b>' + "".join(f'<button type="button" data-sec="{sec}">{E(label)}</button>' for label, sec in nodes_) + "</div>"
        for c, n, k, nodes_ in lanes)
    return (f'<svg class="flow master" viewBox="0 0 {W} {h}" role="img" aria-label="Master workflow, six phases">' + "".join(out) + "</svg>"
            + f'<div class="masterm">{lanes_html}</div>')


def phase_strip(code):
    items = [s for s in C.SECTIONS if s["phase"] == code]
    kind = next(k for c, _, k, _ in C.PHASES if c == code)
    nodes = [(SHORT[s["id"]], f"section {s['id'][1:]}", kind) for s in items]
    return flow_svg(nodes, f"Phase {code} workflow", maxrow=6, secs=[s["id"] for s in items])


def grouped_bars():
    W, H, L, B = 640, 280, 44, 40
    top = 0.8
    keys = [("auto", "Own 31, automatic labels", 1), ("hand", "Own 31, hand-checked", 2), ("ath", "Atharion test, human labels", 3)]
    out = []
    for g in range(0, 9, 2):
        v = g / 10
        y = H - B - v / top * (H - B - 20)
        out.append(f'<line x1="{L}" x2="{W - 8}" y1="{y:.1f}" y2="{y:.1f}" stroke="#d3dae2"/><text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#5b6875">{v:.1f}</text>')
    gw = (W - L - 12) / len(C.SCORES)
    for gi, row in enumerate(C.SCORES):
        x0 = L + gi * gw + 8
        bw = (gw - 18) / 3
        for si, (key, label, idx) in enumerate(keys):
            v = row[idx]
            if v is None:
                continue
            h = v / top * (H - B - 20)
            x, y = x0 + si * bw, H - B - h
            out.append(f'<g class="bar" data-series="{key}"><rect x="{x:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" height="{h:.1f}" fill="{SERIES[key]}" rx="2" data-tip="{E(row[0])} · {E(label)}: {v:.3f}"><title>{E(row[0])} · {E(label)}: {v:.3f}</title></rect>'
                       f'<text x="{x + (bw - 2) / 2:.1f}" y="{y - 3:.1f}" text-anchor="middle" font-size="9.5" fill="#15202b">{v:.2f}</text></g>')
        out.append(f'<text x="{x0 + (gw - 14) / 2:.1f}" y="{H - B + 15}" text-anchor="middle" font-size="10.5" fill="#15202b">{E(row[0])}</text>')
    leg = "".join(f'<g class="legend" data-series="{k}"><rect x="{L + i * 205}" y="{H - 12}" width="10" height="10" fill="{SERIES[k]}"/><text x="{L + 14 + i * 205}" y="{H - 3}" font-size="10" fill="#15202b">{E(lab)}</text></g>' for i, (k, lab, _) in enumerate(keys))
    return f'<div class="chartwrap"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Score by model and test set">' + "".join(out) + leg + "</svg></div>"


def class_bars():
    W, H, L = 460, 230, 40
    out = []
    names = ("person", "hard hat", "safety vest")
    cols = ("#ff4d6d", "#e0a100", "#0fa37f")
    for g in range(0, 11, 2):
        v = g / 10
        y = 170 - v * 140
        out.append(f'<line x1="{L}" x2="{W - 6}" y1="{y:.1f}" y2="{y:.1f}" stroke="#d3dae2"/><text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end" font-size="10" fill="#5b6875">{v:.1f}</text>')
    for gi, (setname, vals) in enumerate(C.CLASS_AP.items()):
        x0 = L + gi * 205 + 14
        for ci, v in enumerate(vals):
            h = v * 140
            x = x0 + ci * 58
            out.append(f'<g class="bar"><rect x="{x}" y="{170 - h:.1f}" width="50" height="{h:.1f}" fill="{cols[ci]}" rx="2" data-tip="{E(setname)} · {names[ci]}: {v:.3f}"><title>{E(setname)} · {names[ci]}: {v:.3f}</title></rect>'
                       f'<text x="{x + 25}" y="{166 - h:.1f}" text-anchor="middle" font-size="10" fill="#15202b">{v:.2f}</text><text x="{x + 25}" y="184" text-anchor="middle" font-size="9.5" fill="#46535f">{names[ci].replace("safety ", "")}</text></g>')
        out.append(f'<text x="{x0 + 85}" y="206" text-anchor="middle" font-size="11" font-weight="700" fill="#15202b">{E(setname)}</text>')
    return f'<div class="chartwrap"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Final score per item">' + "".join(out) + "</svg></div>"


def dataset_bars():
    W, H = 460, 130
    top = max(v for _, v in C.DATASET)
    cols = ("#ff4d6d", "#e0a100", "#0fa37f")
    out = []
    for i, (name, v) in enumerate(C.DATASET):
        y = 10 + i * 38
        w = v / top * 290
        out.append(f'<g class="bar"><text x="4" y="{y + 18}" font-size="11.5" fill="#15202b">{name}</text><rect x="92" y="{y}" width="{w:.1f}" height="24" rx="3" fill="{cols[i]}" data-tip="{name}: {v:,} labels"><title>{name}: {v:,} labels</title></rect>'
                   f'<text x="{98 + w:.1f}" y="{y + 17}" font-size="11.5" font-weight="700" fill="#15202b">{v:,}</text></g>')
    return f'<div class="chartwrap"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="Own labels per item">' + "".join(out) + "</svg></div>"


def curve_svg(points, label):
    W, H, L = 460, 210, 44
    lo, hi = 0.0, 1.0
    def x(epoch):
        return L + (epoch - points[0]["e"]) / max(1, points[-1]["e"] - points[0]["e"]) * (W - L - 12)

    def y(value):
        return 170 - (value - lo) / (hi - lo) * 140
    out = []
    for v in (0.0, 0.5, 1.0):
        out.append(f'<line x1="{L}" x2="{W - 8}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#d3dae2"/><text x="{L - 6}" y="{y(v) + 4:.1f}" text-anchor="end" font-size="10" fill="#5b6875">{v:.2f}</text>')
    out.append('<polyline fill="none" stroke="#15202b" stroke-width="1.8" points="' + " ".join(f"{x(p['e']):.1f},{y(p['v']):.1f}" for p in points) + '"/>')
    best = max(points, key=lambda p: p["v"])
    for p in points:
        tip = f"epoch {p['e']} · mAP {p['v']:.3f}" + (f" · {p['t']}" if p.get("t") else "")
        r = 4.5 if p is best else 2.4
        out.append(f'<circle class="pt" cx="{x(p["e"]):.1f}" cy="{y(p["v"]):.1f}" r="{r}" fill="{"#c4314b" if p is best else "#15202b"}" data-tip="{E(tip)}"><title>{E(tip)}</title></circle>')
    out.append(f'<text x="{L}" y="192" font-size="10.5" fill="#46535f">round {points[0]["e"]} to {points[-1]["e"]}; red dot = best round ({best["e"]}, {best["v"]:.3f}); axis starts at 0</text>')
    out.append(f'<text x="{L}" y="206" font-size="10.5" fill="#46535f">{E(label)}</text>')
    return f'<div class="chartwrap"><svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{E(label)}">' + "".join(out) + "</svg></div>"


def timeline_svg():
    W, H = 1000, 130
    n = len(C.TIMELINE)
    out = [f'<line x1="70" x2="{W - 70}" y1="34" y2="34" stroke="#c0c9d2" stroke-width="3"/>']
    for i, (num, name, sub, metric) in enumerate(C.TIMELINE):
        x = 70 + i * (W - 140) / (n - 1)
        lines = wrap(name, 15, 2)
        out.append(f'<g class="mile" data-exp="{i}" tabindex="0" role="button" aria-label="{E(name)}"><circle cx="{x:.1f}" cy="34" r="16" fill="#fff" stroke="#15202b" stroke-width="2.4"/>'
                   f'<text x="{x:.1f}" y="39" text-anchor="middle" font-size="13" font-weight="800" fill="#15202b">{num}</text>')
        for j, line in enumerate(lines):
            out.append(f'<text x="{x:.1f}" y="{66 + j * 13}" text-anchor="middle" font-size="11" font-weight="700" fill="#15202b">{E(line)}</text>')
        for j, line in enumerate(wrap(metric, 17, 2)):
            out.append(f'<text x="{x:.1f}" y="{98 + j * 12}" text-anchor="middle" font-size="10" fill="#9a6b00">{E(line)}</text>')
        out.append("</g>")
    items = "".join(f'<li><button type="button" data-exp="{i}"><b>E{num}</b> {E(name)}<small>{E(metric)}</small></button></li>' for i, (num, name, sub, metric) in enumerate(C.TIMELINE))
    return (f'<svg class="flow timeline" viewBox="0 0 {W} {H}" role="img" aria-label="Experiment timeline">' + "".join(out) + "</svg>"
            + f'<ol class="tlm">{items}</ol>')


# -------------------------------------------------------------------- tables
def tech_table(rows):
    head = ["Technique", "Where we use it", "How it works in our project", "Why we chose it", "Alternatives and trade-offs", "Actual configuration"]
    body = "".join("<tr>" + "".join(f"<td>{'<b>' + E(c) + '</b>' if i == 0 else E(c)}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return '<table class="tech"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + f"</tr></thead><tbody>{body}</tbody></table>"


def experiments_table():
    head = ["Experiment", "Problem", "Observation", "Decision", "Implementation", "Result", "Learning", "Comparable?"]
    body = "".join(f'<tr data-exp="{i}">' + "".join(f"<td>{'<b>' + E(c) + '</b>' if j == 0 else E(c)}</td>" for j, c in enumerate(r)) + "</tr>" for i, r in enumerate(C.EXPERIMENTS))
    return '<table class="exp"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + f"</tr></thead><tbody>{body}</tbody></table>"


def simple_table(head, rows, cls=""):
    return (f'<table class="{cls}"><thead><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(f"<td>{E(c)}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")


def cutoff_table(study):
    sets = [("own31_hand", "Own 31, hand-checked"), ("atharion_valid", "Atharion valid (170)"), ("atharion_test", "Atharion test (169)")]
    rows = []
    for cls in ("person", "hard hat", "safety vest"):
        for key, label in sets:
            r = study[key]
            cells = [f"P {r[f'{cls}@{t}'][0]:.2f} / R {r[f'{cls}@{t}'][1]:.2f}" for t in (0.3, 0.4, 0.5)]
            rows.append((cls, label, *cells))
    return simple_table(["Class", "Test set", "Cut-off 0.3", "Cut-off 0.4", "Cut-off 0.5"], rows, "cut")


def limits_table():
    body = "".join(f'<tr data-status="{E(s)}"><td><b>{E(a)}</b></td><td>{E(b)}</td><td>{E(c)}</td><td><span class="st {s.split()[0].lower()}">{E(s)}</span></td></tr>' for a, b, c, s in C.LIMITS_MASTER)
    return '<table class="lim"><thead><tr><th>Limitation</th><th>Evidence</th><th>Solution</th><th>Status</th></tr></thead><tbody>' + body + "</tbody></table>"


# ------------------------------------------------------------------ sections
def curves():
    def load(name, tag):
        pts = []
        for line in (ROOT / "outputs" / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                a = r["ap50_per_class"]
                pts.append({"e": r["epoch"], "v": r["val_map50"], "t": f"person {a['person']:.2f}, hat {a['hard hat']:.2f}, vest {a['safety vest']:.2f}"})
        return pts
    return load("metrics.jsonl", "500"), load("final_metrics.jsonl", "final")


def sec_html(s, n, study):
    sid = s["id"]
    out = [f'<details class="sec" id="{sid}" data-phase="{s["phase"]}" open><summary><span class="no">{n}</span><span class="tt">{E(s["title"])}</span><span class="ph">{s["phase"]}</span></summary><div class="secbody">']
    out.append(f'<figure>{flow_svg(s["flow"], s["title"] + " flowchart")}</figure>')
    out.append('<div class="quick"><h4>Key points</h4><ul>' + "".join(f"<li>{E(k)}</li>" for k in s["key"]) + "</ul></div>")
    if sid == "s18":
        out.append('<h4>Experiment timeline (E1 to E9)</h4>' + timeline_svg() + '<div class="js-only" id="expCard"></div>')
        pts500, ptsfin = curves()
        out.append('<h4>Scores: which ones can be compared</h4><div class="charts2"><div>' + grouped_bars() + '<p class="small">* scored before duplicate boxes were removed. The 500-photo row and later rows include duplicate removal. '
                   'The same 31 own photos are used in every row, so those bars are comparable. The 155-photo model has no hand-checked or Atharion score. '
                   'The first prototype (10 photos, only 2 test photos, 0.055) is left out because it cannot be compared.</p></div><div>' + class_bars() + '<p class="small">Final score for each item. Hard hat is weak on my own photos (0.34) but strong on the Atharion photos (0.77): the model does worse on photos unlike its training photos.</p></div></div>')
        out.append('<div class="charts2"><div>' + curve_svg(pts500, "500-photo stage: validation mAP on own 31 photos (automatic labels)") + '</div><div>' + curve_svg(ptsfin, "Final stage: validation mAP on 170 Atharion images (picks the best epoch)") + '</div></div>')
        out.append('<div class="charts2"><div><h4>My labels per item (500 photos)</h4>' + dataset_bars() + '</div><div><h4>Set sizes</h4><ul class="small"><li>Own: 500 photos, 5,078 labels; 31 test photos (hand-checked 295 to 355 boxes)</li><li>Atharion: 1,130 images, 791 / 170 / 169</li>'
                   '<li>Final training set: 462 own + 791 Atharion = 1,253 images</li><li>Hard-hat boxes under 0.5% of the photo: 1,202 of 1,453</li></ul></div></div>')
        out.append('<p class="small"><b>Rule used here:</b> only E4 (hand-checked labels) and E7 (duplicate removal) change one thing on the same model. E2, E5 and E8 mix more data, longer training or a new method, so no single technique gets the credit.</p>')
        out.append('<div class="detail"><h4>Each experiment: problem, observation, decision, implementation, result, learning</h4>' + experiments_table())
    elif sid == "s14":
        out.append('<div class="js-only" id="cutoffLab"></div>')
        out.append('<div class="detail">' + tech_table(s["rows"]))
        out.append('<h4>Final model: precision (P) and recall (R) at three cut-offs</h4>' + cutoff_table(study) +
                   '<p class="small">Measured with analysis/cutoff_study.py (outputs/final_cutoff_study.json) on the final model. A box is right when IoU is 0.5 or more with an unused box of the same class.</p>')
    elif sid == "s20":
        out.append('<h4>Limitations and solutions (all solutions are proposals unless marked done)</h4><div class="chips js-only" id="limFilter"></div>' + limits_table())
        out.append("<h4>Adapting this pipeline</h4>" + simple_table(["Use case", "What stays the same", "What changes"], C.ADAPT, "ad"))
        out.append("<h4>What production needs</h4>" + simple_table(["Area", "Needed"], C.PRODUCTION, "ad"))
        out.append("<h4>Possible Text-to-SQL analytics (proposed, not built)</h4>" + simple_table(["Part", "Plan"], C.TEXT2SQL, "ad"))
        out.append('<div class="detail">')
    else:
        out.append('<div class="detail">' + tech_table(s["rows"]))
    if s["notes"]:
        out.append('<ul class="notes">' + "".join(f"<li>{E(x)}</li>" for x in s["notes"]) + "</ul>")
    out.append("</div>")
    if s["limits"] and sid != "s20":
        out.append('<h4>Limitations and solutions</h4>' + simple_table(["Limitation", "Solution (proposed)"], s["limits"], "lim2"))
    out.append(f'<p class="files">Where to look: <code>{E(s["files"])}</code></p>')
    out.append('<div class="qa"><h4>Questions and answers</h4>' + "".join(f'<details class="q"><summary>{E(q)}</summary><p class="ans">{E(a)}</p></details>' for q, a in s["qa"]) + "</div></div></details>")
    return "".join(out)


def star_html():
    cards = "".join(f'<div class="starcard"><div class="letter">{k}</div><div><h3>{C.STAR[k][0]}</h3><p>{E(C.STAR[k][1])}</p></div></div>' for k in "STAR")
    tiles = "".join(f'<div class="tile" style="--dot:{col}"><b data-count="{E(v)}">{E(v)}</b><span>{E(lab)}</span></div>' for (v, lab), col in zip(C.TILES, ("#0e7490", "#e0a100", "#1f63bd", "#6d4bc3", "#a1488e", "#0e7490", "#4a5866", "#8a4b1d")))
    return (f'<section class="star" id="star"><h2>STAR summary</h2><div class="stargrid">{cards}</div>'
            f'<div class="pitch"><b>In brief.</b> {E(C.PITCH)}</div><div class="tiles">{tiles}</div></section>')


def skills_html():
    rows = "".join(f"<tr><td><b>{E(a)}</b></td><td>{E(b)}</td><td><code>{E(c)}</code></td></tr>" for a, b, c in C.SKILLS)
    return ('<section id="skills"><h2>What this project demonstrates</h2><table class="sk"><thead><tr><th>Skill</th><th>Evidence in this project</th><th>Where</th></tr></thead><tbody>'
            f'{rows}</tbody></table><p class="small">{E(C.RELEVANCE)}</p></section>')


def glossary_html():
    rows = "".join(f"<tr><td><b>{E(a)}</b></td><td>{E(b)}</td></tr>" for a, b in C.GLOSSARY)
    return ('<section id="words"><h2>Words used in this report</h2><table class="glossary"><thead><tr><th>Word</th><th>In plain words</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></section>')


def cheat_html():
    boxes = "".join(f'<div class="cbox"><h4>{E(k)}</h4><ul>' + "".join(f"<li>{E(x)}</li>" for x in v) + "</ul></div>" for k, v in C.CHEAT.items())
    return f'<section class="cheat" id="cheat"><h2>One-page technical reference</h2><div class="cgrid">{boxes}</div></section>'



# --------------------------------------------------------------- quick sheet
QS_NAMES = {"+ Atharion": "+ outside photos (Atharion)", "+ copy-paste (final)": "+ pasted workers (final)"}
QS_STEPS = [
    ("Collect photos", "500 open-licence photos from Wikimedia Commons", "#0e7490"),
    ("Label automatically", "Two ready-made models draw boxes and outlines", "#0e7490"),
    ("Check and split", "Label file checked, test photos split by photographer, 31 fixed by hand", "#1f63bd"),
    ("Train my own model", "2.55 million learnable numbers, nothing pretrained", "#6d4bc3"),
    ("Measure honestly", "Three test sets, duplicate boxes removed", "#8a4b1d"),
    ("Use it", "Live app, hat and vest check per worker, AI data helper", "#4a5866"),
]
QS_SKILLS = [("Deep learning from scratch", "own network, loss, training loop"), ("Data work", "legal scraping, auto-labels, checked file"),
             ("Honest measuring", "hand-checked test, 3 test sets"), ("Finding causes", "429 duplicates found by counting"),
             ("Working with LLMs", "search + safe tools, cited answers"), ("Software quality", "77 tests, keys kept out of Git"),
             ("Product sense", "\"not seen\" wording, reliability table"), ("Communication", "79 decisions, experiment log")]
QS_LIMITS = [("Training labels are automatic, so they contain mistakes.", "Next: check many more by hand."),
             ("Only 31 test photos of my own.", "Next: a few hundred hand-checked photos from the real cameras."),
             ("0.71 is partly on familiar photos; 0.43 is the harder test.", "Next: test on the customer's cameras."),
             ("Not hosted yet; no one-change-at-a-time experiments.", "Next: host it and run those experiments.")]


def fmt(v):
    t = f"{v:.3f}"
    return t[:-1] if t.endswith("0") else t


def pair(label_a, a, label_b, b, top=1.0):
    return (f'<div class="pair"><div><span>{E(label_a)}</span><i class="bar before"><u style="width:{100 * a / top:.0f}%"></u></i><b>{fmt(a)}</b></div>'
            f'<div><span>{E(label_b)}</span><i class="bar after"><u style="width:{100 * b / top:.0f}%"></u></i><b>{fmt(b)}</b></div></div>')


def quick_sheet_html():
    tiles = [("0.71", "score on 169 outside photos", 0.710), ("0.43", "score on my 31 hard photos (hand-checked)", 0.428),
             ("500 + 1,130", "photos: mine + outside", None), ("77", "automatic tests, all passing", None)]
    t = "".join(f'<div class="qt"><b>{E(a)}</b><span>{E(b)}</span>' + (f'<i class="bar {"g" if i == 0 else "b"} big"><u style="width:{100 * c:.0f}%"></u></i>' if c else "") + "</div>" for i, (a, b, c) in enumerate(tiles))
    steps = "".join(f'<li style="--c:{col}"><b>{n}</b><div><strong>{E(a)}</strong><span>{E(b)}</span></div></li>' for n, (a, b, col) in enumerate(QS_STEPS, start=1))
    rows = "".join(
        f'<div class="srow"><span class="m">{E(QS_NAMES.get(label, label.replace("*", "")))}</span><div class="sb">'
        + (f'<div><i class="bar g"><u style="width:{100 * ath:.0f}%"></u></i><b>{ath:.2f}</b></div>' if ath is not None else "")
        + (f'<div><i class="bar b"><u style="width:{100 * hand:.0f}%"></u></i><b>{hand:.2f}</b></div>' if hand is not None else "")
        + ("" if ath is not None else f'<span class="na">only scored on my photos with automatic labels: {auto:.2f}</span>')
        + "</div></div>" for label, auto, hand, ath in C.SCORES)
    skills = "".join(f"<li><b>{E(a)}</b><span>{E(b)}</span></li>" for a, b in QS_SKILLS)
    limits = "".join(f"<li><b>{E(a)}</b><span>{E(b)}</span></li>" for a, b in QS_LIMITS)
    return (
        '<section id="qsheet" class="qs">'
        '<div class="qhead"><div><h2>PPE detection: the project at a glance</h2>'
        '<p>Finds people, hard hats and safety vests in construction photos. Built from scratch: the data, the model, the tests and an AI data helper.</p></div>'
        '<div class="qnote">Scores are out of 1.<br>Higher is better.</div></div>'
        f'<div class="qtiles">{t}</div>'
        '<div class="qgrid">'
        f'<div class="qp"><h3>How it was built</h3><ol class="qsteps">{steps}</ol></div>'
        '<div class="qp"><h3>Score of each version</h3><div class="legend2"><span><i class="bar g"></i> 169 outside photos</span><span><i class="bar b"></i> my 31 hard photos</span></div>'
        f'{rows}<p class="small">The first two versions were scored before duplicate boxes were removed. The last row is the final model.</p></div>'
        '<div class="qp"><h3>Three things I learned</h3>'
        '<div class="learn"><b>1. Check labels by hand.</b><p>Fixing the 31 test labels dropped my hard-hat score.</p>' + pair("before", 0.32, "after", 0.20) + "</div>"
        '<div class="learn"><b>2. Count the errors.</b><p>429 of 736 person boxes were duplicates. One fix removed them.</p>' + pair("before", 0.597, "after", 0.699) + "</div>"
        '<div class="learn"><b>3. Do not over-credit.</b><p>Pasting workers into photos added about 0.01, but I also trained longer, so it is unproven.</p></div></div>'
        '</div>'
        '<div class="qgrid2">'
        f'<div class="qp"><h3>What this project shows</h3><ul class="qskills">{skills}</ul></div>'
        f'<div class="qp"><h3>Honest limits and next steps</h3><ul class="qlimits">{limits}</ul></div></div>'
        '<p class="qfoot">The full report has 20 sections with a flowchart, a table and a short Q and A for each. Code and records: README.md, decisions.md, experiments.md.</p>'
        '</section>')


def build_body(study):
    parts = [quick_sheet_html(), star_html(), skills_html(), glossary_html(), '<section id="master"><h2>Master workflow</h2><p class="small">Six steps in order. Each step passes files to the next. The dashed line shows that mistakes found at the end send work back to earlier steps.</p>' + master_svg() + "</section>"]
    phase_seen = None
    for n, s in enumerate(C.SECTIONS, start=1):
        if s["phase"] != phase_seen:
            phase_seen = s["phase"]
            code, name, kind, io = next(p for p in C.PHASES if p[0] == phase_seen)
            parts.append(f'<div class="phase" id="phase-{code}" data-phase="{code}" style="--pc:{KIND[kind][1]};--pf:{KIND[kind][0]}"><h3><span>{code}</span>{E(name)}</h3><p>{E(io)}</p>{phase_strip(code)}</div>')
        parts.append(sec_html(s, n, study))
    parts.append(cheat_html())
    return "\n".join(parts)


def build_data(study):
    pts500, ptsfin = curves()
    return {
        "sections": [{"id": s["id"], "n": i, "title": s["title"], "phase": s["phase"], "short": SHORT[s["id"]], "key": s["key"][0], "files": s["files"]}
                     for i, s in enumerate(C.SECTIONS, start=1)],
        "phases": [{"code": c, "name": n, "kind": k, "color": KIND[k][1]} for c, n, k, _ in C.PHASES],
        "glossary": C.GLOSSARY,
        "timeline": [dict(zip(("n", "name", "sub", "metric"), t)) for t in C.TIMELINE],
        "experiments": [dict(zip(("name", "problem", "observation", "decision", "implementation", "result", "learning", "comparable"), e)) for e in C.EXPERIMENTS],
        "cutoff": study, "defaults": {"person": 0.30, "hard hat": 0.40, "safety vest": 0.40},
        "limits": [dict(zip(("limit", "evidence", "solution", "status"), r)) for r in C.LIMITS_MASTER],
    }


# ---------------------------------------------------------------------- css
CSS = """
.star h2,#master h2,.cheat h2{margin:0 0 8px;font-size:19px}
.stargrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.starcard{display:flex;gap:12px;border:1px solid var(--line);border-left:6px solid var(--hat);border-radius:8px;padding:10px 12px;background:#fff}
.starcard:nth-child(2){border-left-color:#2a78d6}.starcard:nth-child(3){border-left-color:#12805c}.starcard:nth-child(4){border-left-color:#c4314b}
.letter{font:800 34px/1 Bahnschrift,"Segoe UI",sans-serif;color:var(--ink);width:30px}
.starcard h3{margin:0 0 3px;font-size:14px}.starcard p{margin:0;font-size:12.5px;line-height:1.45}
.pitch{margin:10px 0;padding:10px 12px;border-radius:8px;background:#fff7d6;border:1px solid #ecd27a;font-size:12.5px}
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
.tile{position:relative;border:1px solid var(--line);border-radius:8px;padding:8px 10px;background:#fff;transition:transform .15s,box-shadow .15s}
.tile:before{content:"";position:absolute;right:9px;top:9px;width:8px;height:8px;border-radius:50%;background:var(--dot)}
.tile b{display:block;font:800 21px/1.2 Bahnschrift,"Segoe UI",sans-serif}.tile span{font-size:11px;color:#46535f}
.phase{margin:18px 0 8px;padding:10px 12px;border-radius:10px;background:var(--pf);border:1px solid var(--pc)}
.phase h3{margin:0;font-size:16px;display:flex;gap:8px;align-items:center}.phase h3 span{background:var(--pc);color:#fff;border-radius:5px;padding:1px 8px;font-size:13px}
.phase p{margin:4px 0 6px;font-size:12px;color:#33414d}
svg.flow,svg.chart{width:100%;height:auto;display:block}svg.master{max-width:1000px;margin:auto}
svg text{font-family:"Segoe UI",system-ui,sans-serif}
.node rect{transition:filter .12s}
details.sec{margin:8px 0;border:1px solid var(--line);border-radius:8px;background:#fff}
details.sec>summary{display:flex;gap:10px;align-items:center;padding:8px 12px;cursor:pointer;font-weight:700;list-style:none}
details.sec>summary::-webkit-details-marker{display:none}
details.sec .no{background:var(--ink);color:#fff;border-radius:5px;min-width:26px;text-align:center;font-size:13px;padding:1px 6px}
details.sec .tt{flex:1;font-size:15px}.details .ph,details.sec .ph{font-size:11px;background:#eceff3;border-radius:10px;padding:1px 8px;color:#46535f}
.secbody{padding:2px 12px 10px}
.secbody h4{margin:10px 0 4px;font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:#46535f}
.quick ul,.notes{margin:2px 0 0;padding-left:18px;font-size:13px}.quick li{margin:2px 0}
table{border-collapse:collapse;width:100%;font-size:11.5px;table-layout:fixed}
th,td{border:1px solid var(--line);padding:4px 6px;vertical-align:top;text-align:left;word-wrap:break-word;overflow-wrap:anywhere}
th{background:#eef1f4;font-size:11px}
table.tech th:nth-child(1){width:12%}table.tech th:nth-child(2){width:13%}table.tech th:nth-child(3){width:25%}table.tech th:nth-child(4){width:19%}table.tech th:nth-child(5){width:17%}
table.exp{font-size:10.5px}table.exp th:nth-child(1){width:9%}table.exp th:nth-child(8){width:9%}
table.glossary th:nth-child(1){width:22%}table.sk th:nth-child(1){width:22%}table.sk th:nth-child(3){width:22%}table.lim th:nth-child(1){width:20%}table.lim th:nth-child(4){width:9%}table.lim2 th:nth-child(1){width:45%}
.st{border-radius:9px;padding:1px 7px;font-size:10.5px;font-weight:700}.st.proposed{background:#fff3d6;color:#7a5200}.st.partly{background:#dff3ea;color:#0d6246}
.charts2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;align-items:start}
.small{font-size:11.5px;color:#46535f}.files{font-size:11.5px;color:#46535f;margin:8px 0 0}code{font:11px Consolas,monospace;background:#eef1f4;padding:0 4px;border-radius:3px}
.qa details.q{border:1px solid var(--line);border-radius:6px;margin:4px 0;background:#fafbfc}
.qa details.q summary{padding:5px 9px;cursor:pointer;font-size:12.5px;font-weight:600}.ans{margin:0;padding:2px 10px 8px;font-size:12.5px}
.cgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}.cbox{border:1px solid var(--line);border-radius:6px;padding:6px 8px;background:#fff}
.cbox h4{margin:0 0 3px;font-size:12px}.cbox ul{margin:0;padding-left:15px;font-size:10.8px;line-height:1.35}
mark{background:#ffe27a;padding:0 1px}
.qs{background:#fff;border:1px solid var(--line);border-top:8px solid var(--ink);padding:16px 18px}
.qhead{display:flex;justify-content:space-between;gap:20px;align-items:flex-start;margin-bottom:12px}
.qhead h2{margin:0 0 4px;font-size:26px}.qhead p{margin:0;max-width:78ch;font-size:14px;color:#33414d}
.qnote{font-size:12px;color:#46535f;text-align:right;white-space:nowrap}
.qtiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:14px}
.qt{border:1px solid var(--line);border-left:6px solid #ffd21f;padding:10px 12px}
.qt b{display:block;font:800 34px/1.1 Bahnschrift,"Segoe UI",sans-serif}.qt span{display:block;font-size:13px;color:#33414d;margin-bottom:6px}
.bar{display:block;height:10px;background:#e6eaee;border-radius:2px;position:relative;overflow:hidden}
.bar u{position:absolute;left:0;top:0;bottom:0;display:block;border-radius:2px}
.bar.before u{background:#9aa6b2}.bar.after u{background:#14212b}.legend2 .bar.g{background:#12795a}.legend2 .bar.b{background:#e0a100}.bar.a u{background:#12795a}.bar.b u{background:#e0a100}.bar.g u{background:#12795a}.bar.big{height:12px}
.qgrid{display:grid;grid-template-columns:1.05fr 1fr .95fr;gap:14px;margin-bottom:14px}
.qgrid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.qp{border:1px solid var(--line);padding:10px 12px;min-width:0}.qp h3{margin:0 0 8px;font-size:15px}
.qsteps{list-style:none;margin:0;padding:0}.qsteps li{display:flex;gap:10px;align-items:flex-start;padding:5px 0;position:relative}
.qsteps li:not(:last-child):before{content:"";position:absolute;left:13px;top:32px;bottom:-6px;width:2px;background:#cfd6dd}
.qsteps li>b{flex:none;width:28px;height:28px;border-radius:50%;background:var(--c);color:#fff;display:flex;align-items:center;justify-content:center;font-size:14px}
.qsteps strong{display:block;font-size:14px}.qsteps span{display:block;font-size:12.5px;color:#33414d;line-height:1.35}
.legend2{display:flex;gap:14px;font-size:12px;color:#33414d;margin-bottom:6px}.legend2 .bar{display:inline-block;width:22px;height:10px;vertical-align:middle}
.srow{display:grid;grid-template-columns:118px minmax(0,1fr);gap:8px;align-items:center;margin:7px 0;font-size:12.5px}
.srow .m{font-weight:600;line-height:1.25}.sb>div{display:grid;grid-template-columns:minmax(0,1fr) 38px;gap:6px;align-items:center;margin:2px 0}
.sb b{font-size:12.5px;text-align:right}.sb .na{font-size:11px;color:#8a96a3;display:block}
.learn{margin:0 0 10px}.learn b{font-size:14px}.learn p{margin:2px 0 4px;font-size:12.5px;color:#33414d;line-height:1.35}
.pair>div{display:grid;grid-template-columns:44px minmax(0,1fr) 40px;gap:6px;align-items:center;font-size:12px;margin:2px 0}.pair b{text-align:right}
.qskills,.qlimits{list-style:none;margin:0;padding:0}
.qskills{display:grid;grid-template-columns:1fr 1fr;gap:6px 14px}.qskills li{border-left:4px solid #1f63bd;padding-left:8px}
.qskills b,.qlimits b{display:block;font-size:13px}.qskills span,.qlimits span{display:block;font-size:12px;color:#33414d;line-height:1.35}
.qlimits li{border-left:4px solid #e0a100;padding-left:8px;margin:0 0 7px}
.qfoot{margin:12px 0 0;font-size:12px;color:#46535f}
@media(max-width:1000px){.qtiles{grid-template-columns:repeat(2,minmax(0,1fr))}.qgrid,.qgrid2{grid-template-columns:minmax(0,1fr)}}

.flowm,.masterm,.tlm{display:none;list-style:none;margin:6px 0;padding:0}
.flowm li{border:1.5px solid var(--c);background:var(--f);border-radius:6px;padding:7px 10px;margin:0 0 18px;position:relative;font-weight:600;font-size:14px}
.flowm li small{display:block;font-weight:400;font-size:12.5px;color:#33414d}
.flowm li:not(:last-child):after{content:"\\2193";position:absolute;left:50%;bottom:-20px;font-size:16px;color:#46535f}
.flowm li button{all:unset;cursor:pointer;display:block;width:100%;min-height:32px}
.mlane{border:1.5px solid var(--c);background:var(--f);border-radius:8px;padding:8px 10px;margin:0 0 12px}.mlane b{display:block;margin-bottom:4px}
.mlane button{display:block;width:100%;text-align:left;margin:4px 0;background:#fff;border:1px solid var(--c);border-radius:5px;padding:8px 10px;font:600 14px "Segoe UI",sans-serif;min-height:44px;color:#15202b}
.tlm li{margin:5px 0}.tlm button{display:block;width:100%;text-align:left;background:#fff;border:1.5px solid #15202b;border-radius:5px;padding:8px 10px;min-height:44px;font:600 14px "Segoe UI",sans-serif;color:#15202b}
.tlm button small{display:block;font-weight:400;color:#8a4b00}.tlm button.on{background:#ffd21f}
.chartwrap{overflow-x:auto}
.secbody figure{margin:6px 0}
.node:focus-visible rect{stroke:#1f5fbf;stroke-width:3.4}
@media(max-width:800px){.stargrid,.charts2,.cgrid,.tiles{grid-template-columns:minmax(0,1fr)}table{font-size:10.5px}}
@media(max-width:700px){svg.flow{display:none}.flowm,.masterm,.tlm{display:block}.chartwrap svg{min-width:540px}}
"""

PRINT_CSS = """
.flowm,.masterm,.tlm{display:none!important}svg.flow{display:block!important}.chartwrap svg{min-width:0!important}
@page{size:A4 landscape;margin:13mm 11mm 15mm}
:root{--ink:#15202b;--line:#c9d1d9;--hat:#ffc61a}
*{box-sizing:border-box}
body{margin:0;font:8.8pt/1.38 "Segoe UI",system-ui,sans-serif;color:var(--ink);-webkit-print-color-adjust:exact;print-color-adjust:exact}
.cover h1{font:800 24pt/1.1 Bahnschrift,"Segoe UI",sans-serif;margin:0}
.cover p{margin:2px 0 8px;color:#46535f;font-size:10pt}
.stripe{height:6px;background:repeating-linear-gradient(135deg,#ffc61a 0 12px,#15202b 12px 24px);margin:6px 0 8px}
.js-only{display:none!important}
details>summary{list-style:none}
.toc{columns:3;font-size:9pt;margin:6px 0}.toc a{color:inherit;text-decoration:none;display:block}
.cover{break-after:page}
.phase,figure,tr,.qa details.q,.cbox,.starcard,.tile,.pitch{break-inside:avoid}
details.sec>summary,.phase h3,.secbody h4{break-after:avoid}
details.sec{border:1px solid var(--line);margin:6px 0;border-radius:6px}
.cheat{break-before:page}
h2{font-size:14pt;margin:8px 0 4px}
svg.master{max-height:150mm}
.stargrid{gap:8px}.starcard p{font-size:8.6pt;line-height:1.38}.starcard h3{font-size:10pt}.letter{font-size:26pt}
.tile b{font-size:15pt}.tile span{font-size:7.8pt}.pitch{font-size:8.6pt}
.sec{border:1px solid var(--line);margin:6px 0;border-radius:6px;background:#fff}
.sec .sum{display:flex;gap:8px;align-items:center;padding:5px 10px;font-weight:700;border-bottom:1px solid var(--line);background:#f4f6f8;break-after:avoid}
.sec .no{background:var(--ink);color:#fff;border-radius:4px;min-width:22px;text-align:center;font-size:9pt;padding:0 5px}
.sec .tt{flex:1;font-size:11pt}.sec .ph{font-size:8pt;background:#e3e8ee;border-radius:8px;padding:0 6px}
.qa .q{border:1px solid var(--line);border-radius:5px;margin:3px 0;padding:3px 8px;background:#fafbfc}
.qa .qq{font-weight:700;font-size:8.8pt}.ans{margin:1px 0 2px!important;padding:0!important;font-size:8.6pt!important}
.secbody{padding:2px 10px 8px}.quick ul,.notes{font-size:8.8pt}
.tiles{grid-template-columns:repeat(4,minmax(0,1fr))}
.pagebreak{break-after:page}
"""


def page_html(body, print_mode):
    css = CSS + (PRINT_CSS if print_mode else "")
    return css, body


QUICK_PRINT_CSS = """
@page{size:A4 landscape;margin:7mm 8mm}
:root{--ink:#14212b;--line:#c9d1d9;--hat:#ffd21f}
*{box-sizing:border-box}
body{margin:0;font:9pt/1.3 "Segoe UI",system-ui,sans-serif;color:var(--ink);-webkit-print-color-adjust:exact;print-color-adjust:exact}
.qs{border:0;border-top:7px solid var(--ink);padding:8px 2px 0}
.qhead h2{font-size:20pt}.qhead p{font-size:9.5pt}.qnote{font-size:8pt}
.qt{padding:6px 10px}.qt b{font-size:22pt}.qt span{font-size:8.5pt;margin-bottom:4px}
.qgrid,.qgrid2{gap:10px;margin-bottom:9px}.qtiles{gap:10px;margin-bottom:9px}
.qp{padding:7px 10px}.qp h3{font-size:11pt;margin-bottom:5px}
.qsteps li{padding:3px 0}.qsteps strong{font-size:9.5pt}.qsteps span{font-size:8.5pt}.qsteps li>b{width:22px;height:22px;font-size:10pt}.qsteps li:not(:last-child):before{left:10px;top:25px}
.srow{font-size:8.5pt;margin:4px 0;grid-template-columns:96px minmax(0,1fr)}.sb b{font-size:8.5pt}.legend2{font-size:8pt}.small{font-size:7.5pt;margin:4px 0 0}
.learn{margin-bottom:6px}.learn b{font-size:9.5pt}.learn p{font-size:8.5pt}.pair>div{font-size:8pt}
.qskills b,.qlimits b{font-size:9pt}.qskills span,.qlimits span{font-size:8.2pt}.qlimits li{margin-bottom:4px}
.qfoot{font-size:8pt;margin-top:6px}
.qs{zoom:1.04}
"""


def write_quick_pdf():
    from playwright.sync_api import sync_playwright
    doc = ("<!doctype html><html><head><meta charset=\"utf-8\"><title>PPE detection at a glance</title><style>" + CSS + QUICK_PRINT_CSS + "</style></head><body>"
           + quick_sheet_html() + "</body></html>")
    path = HERE / "quick_print.html"
    path.write_text(doc, encoding="utf-8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto(path.as_uri())
        page.pdf(path=str(HERE / "Quick_Report.pdf"), format="A4", landscape=True, print_background=True,
                 margin={"top": "7mm", "bottom": "7mm", "left": "8mm", "right": "8mm"})
        browser.close()
    path.unlink()
    print("wrote Quick_Report.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    study = json.loads((ROOT / "outputs" / "final_cutoff_study.json").read_text(encoding="utf-8"))
    body = build_body(study)
    (HERE / "report_body.html").write_text(f"<style>{CSS}</style>\n<div id=\"reportDoc\">\n{body}\n</div>", encoding="utf-8")
    (HERE / "report_data.json").write_text(json.dumps(build_data(study), indent=1), encoding="utf-8")
    print("wrote report_body.html and report_data.json")
    if args.no_pdf:
        return
    write_quick_pdf()
    toc = "".join(f'<a href="#{s["id"]}">{i}. {E(s["title"])}</a>' for i, s in enumerate(C.SECTIONS, start=1))
    cover = (f'<div class="cover"><h1>PPE detection: project workflow and technical report</h1>'
             f'<p>Person, hard hat and safety vest detection with a from-scratch CNN, auto-labelled data and an LLM data auditor. '
             f'Written from the code, decisions.md, experiments.md and outputs/ of this repository.</p><div class="stripe"></div>'
             f'{star_html()}</div><div class="tocpage"><h2>Contents</h2><div class="toc">{toc}</div></div>')
    import re
    flat = re.sub(r'<section id="qsheet".*?</section>', "", body, count=1, flags=re.S)
    flat = re.sub(r'<details class="sec"([^>]*?) open><summary>', r'<div class="sec"\1><div class="sum">', flat)
    flat = flat.replace('<details class="q"><summary>', '<div class="q"><div class="qq">')
    flat = flat.replace("</summary>", "</div>").replace("</details>", "</div>")
    flat = re.sub(r'(<div class="qq">[^<]*</div>)<p class="ans">', r'\1<p class="ans">', flat)
    skills = skills_html() + glossary_html()
    flat = flat.replace(skills_html(), "", 1).replace(glossary_html(), "", 1).replace('<div class="phase" id="phase-P1"', skills + '<div class="phase" id="phase-P1"', 1)
    doc = ('<!doctype html><html><head><meta charset="utf-8"><title>PPE detection project report</title><style>'
           + CSS + PRINT_CSS + "</style></head><body>" + cover
           + "\n".join(x for x in flat.split("\n") if x).replace(star_html(), "", 1).replace('<section id="master">', '<section id="master" class="pagebreak0">', 1) + "</body></html>")
    (HERE / "report_print.html").write_text(doc, encoding="utf-8")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.goto((HERE / "report_print.html").as_uri())
        page.pdf(path=str(HERE / "Project_Report.pdf"), format="A4", landscape=True, print_background=True, display_header_footer=True,
                 margin={"top": "13mm", "bottom": "15mm", "left": "11mm", "right": "11mm"},
                 header_template="<div style='font-size:7px;width:100%;padding:0 11mm;color:#666'>PPE detection: project workflow and technical report</div>",
                 footer_template="<div style='font-size:8px;width:100%;text-align:center;color:#444'>Page <span class='pageNumber'></span> of <span class='totalPages'></span></div>")
        browser.close()
    (HERE / "report_print.html").unlink()
    print("wrote Project_Report.pdf")


if __name__ == "__main__":
    main()
