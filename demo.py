"""Local demo: upload a photo, see detections and a helmet / vest check.

Usage: python demo.py            then open http://localhost:8770
Needs runs/best.pt. Listens on this computer only.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import torch

from dataset import build_matrix, normalize, warp_image
from eval_tta import BASE, SIZES, fuse
from train import CenterDetector, decode

NAMES = ["person", "hard hat", "safety vest"]
MAX_BYTES = 15 * 1024 * 1024


@torch.no_grad()
def detect(model, image, threshold=0.3):
    """RGB image -> [{label, score, box}] in original pixels, using TTA."""
    height, width = image.shape[:2]
    parts = []
    for size in SIZES:
        matrix = build_matrix(width, height, size)
        tensor = normalize(warp_image(image, matrix, size))
        for flip in (False, True):
            view = tensor.flip(-1) if flip else tensor
            boxes, scores, labels = decode(model(view[None]))[0]
            if flip:
                boxes = torch.stack([size - boxes[:, 2], boxes[:, 1],
                                     size - boxes[:, 0], boxes[:, 3]], 1)
            parts.append((boxes * (BASE / size), scores, labels))
    boxes, scores, labels = fuse(parts)
    back = np.linalg.inv(build_matrix(width, height, BASE))
    found = []
    for box, score, label in zip(boxes.tolist(), scores.tolist(),
                                 labels.tolist()):
        if score < threshold:
            continue
        x1, y1 = (back @ [box[0], box[1], 1])[:2]
        x2, y2 = (back @ [box[2], box[3], 1])[:2]
        clipped = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
        if clipped[2] - clipped[0] > 1 and clipped[3] - clipped[1] > 1:
            found.append({"label": NAMES[label], "score": round(score, 3),
                          "box": [round(float(v), 1) for v in clipped]})
    return sorted(found, key=lambda d: -d["score"])


def drop_duplicate_people(detections, limit=0.7):
    """Remove a person box mostly covered by a higher-scoring one.

    One worker often gets several boxes, which would raise false alerts. Two
    people standing very close can be merged by this, which is the trade-off.
    """
    kept = []
    for item in sorted(detections, key=lambda d: -d["score"]):
        if item["label"] == "person":
            x1, y1, x2, y2 = item["box"]
            duplicate = False
            for other in (k for k in kept if k["label"] == "person"):
                a1, b1, a2, b2 = other["box"]
                shared = (max(0, min(x2, a2) - max(x1, a1))
                          * max(0, min(y2, b2) - max(y1, b1)))
                smaller = min((x2 - x1) * (y2 - y1), (a2 - a1) * (b2 - b1))
                if shared > limit * smaller:
                    duplicate = True
                    break
            if duplicate:
                continue
        kept.append(item)
    return kept


def safety_check(detections, min_height=80):
    """For each person, was a hard hat and a vest detected on them?

    A hat counts if its centre is in the top 35% of the person box; a vest if
    its centre is inside the box. Each hat or vest is used only once.
    "not detected" does not prove the item is missing.
    """
    people = [d for d in detections if d["label"] == "person"]
    used, report = set(), []
    for number, person in enumerate(people, start=1):
        x1, y1, x2, y2 = person["box"]
        entry = {"person": number, "box": person["box"]}
        if y2 - y1 < min_height:
            entry.update(hat="too small to judge", vest="too small to judge")
            report.append(entry)
            continue
        for key, label, bottom in (("hat", "hard hat", y1 + 0.35 * (y2 - y1)),
                                   ("vest", "safety vest", y2)):
            entry[key] = "not detected"
            for index, item in enumerate(detections):
                if item["label"] != label or index in used:
                    continue
                cx = (item["box"][0] + item["box"][2]) / 2
                cy = (item["box"][1] + item["box"][3]) / 2
                if x1 <= cx <= x2 and y1 - 0.05 * (y2 - y1) <= cy <= bottom:
                    entry[key] = "detected"
                    used.add(index)
                    break
        report.append(entry)
    return report


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PPE photo check</title><style>
body{margin:0;background:#0e2a47;color:#eef5fb;font:16px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:900px;margin:0 auto;padding:22px}h1{font-family:Bahnschrift,"Segoe UI",sans-serif;margin:0 0 6px}
.box{background:#12365c;border:1px solid #2d5a86;padding:16px;margin-top:14px}
canvas{max-width:100%;height:auto;display:block}table{border-collapse:collapse;width:100%}
th,td{text-align:left;padding:7px;border-bottom:1px solid #2d5a86}.no{color:#ff9aa6;font-weight:700}.yes{color:#4fe0b0}
input,button{font:inherit;color:inherit}</style></head><body><main>
<h1>PPE photo check</h1><p>Upload a construction photo. The model is small and often wrong (mAP@0.5 about 0.43 on hard photos),
so treat every result as a suggestion, not a safety decision.</p>
<div class="box"><input type="file" id="file" accept="image/jpeg,image/png">
<label>Confidence at least <input type="range" id="t" min="0.15" max="0.7" step="0.05" value="0.3"> <b id="tv">0.30</b></label>
<p id="status" aria-live="polite"></p></div>
<div class="box"><canvas id="c" width="0" height="0"></canvas></div><div class="box" id="report">No photo yet.</div></main><script>
const $=s=>document.querySelector(s),COL={'person':'#ff7a8a','hard hat':'#ffd23f','safety vest':'#4fe0b0'};
async function run(){const f=$('#file').files[0];if(!f)return;$('#status').textContent='Checking...';
const r=await fetch('/detect?threshold='+$('#t').value,{method:'POST',body:f});const d=await r.json();
if(!r.ok){$('#status').textContent=d.error;return;}
const img=await createImageBitmap(f),c=$('#c');c.width=img.width;c.height=img.height;
const x=c.getContext('2d');x.drawImage(img,0,0);const lw=Math.max(2,img.width/400);x.lineWidth=lw;x.font=(lw*6)+'px Segoe UI';
d.detections.forEach(o=>{const [a,b,e,g]=o.box;x.strokeStyle=x.fillStyle=COL[o.label];x.strokeRect(a,b,e-a,g-b);
x.fillText(o.label+' '+o.score.toFixed(2),a+lw,Math.max(lw*6,b-lw));});
d.report.forEach(p=>{x.fillStyle='#fff';x.fillText('P'+p.person,p.box[0]+lw*2,p.box[1]+lw*8);});
const cell=v=>'<td class="'+(v==='detected'?'yes':v==='not detected'?'no':'')+'">'+v+'</td>';
$('#report').innerHTML=d.report.length?'<table><tr><th>Person</th><th>Hard hat</th><th>Safety vest</th></tr>'+
d.report.map(p=>'<tr><td>P'+p.person+'</td>'+cell(p.hat)+cell(p.vest)+'</tr>').join('')+
'</table><p>"Not detected" can mean the item is missing, or the model missed it.</p>':'No person detected.';
$('#status').textContent=d.detections.length+' objects found.';}
$('#file').onchange=run;$('#t').oninput=()=>$('#tv').textContent=(+$('#t').value).toFixed(2);$('#t').onchange=run;
</script></body></html>"""


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, PAGE, "text/html")

        def do_POST(self):
            path, _, query = self.path.partition("?")
            length = int(self.headers.get("Content-Length", 0))
            if path != "/detect" or not 0 < length <= MAX_BYTES:
                self.reply(400, json.dumps(
                    {"error": "Send one image up to 15 MB."}))
                return
            raw = np.frombuffer(self.rfile.read(length), np.uint8)
            # OpenCV and the browser both apply EXIF rotation
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None:
                self.reply(400, json.dumps(
                    {"error": "That file is not a JPEG or PNG image."}))
                return
            try:
                threshold = float(query.partition("=")[2] or 0.3)
            except ValueError:
                threshold = 0.3
            found = detect(model, cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                           min(max(threshold, 0.05), 0.95))
            found = drop_duplicate_people(found)
            self.reply(200, json.dumps(
                {"detections": found, "report": safety_check(found)}))

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="runs/best.pt")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    model = CenterDetector(len(NAMES))
    state = torch.load(args.weights, map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()
    print(f"Open http://localhost:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), make_handler(model)).serve_forever()


if __name__ == "__main__":
    main()
