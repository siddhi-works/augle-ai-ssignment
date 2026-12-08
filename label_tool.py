"""Hand-correct the validation labels, then score against them.

Usage:
    python label_tool.py            # open http://localhost:8780
    python label_tool.py --score    # mAP on automatic vs corrected labels

Corrections go to data/val_gold.json; data/annotations.json is not changed.
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

AUTO = Path("data/annotations.json")
GOLD = Path("data/val_gold.json")
IMAGES = Path("data/images")


def load():
    """Corrected labels if present, else a copy of the automatic ones."""
    if GOLD.exists():
        return json.loads(GOLD.read_text(encoding="utf-8"))
    coco = json.loads(AUTO.read_text(encoding="utf-8"))
    names = set(json.loads(Path("data/val_files.json").read_text()))
    images = [i for i in coco["images"] if i["file_name"] in names]
    ids = {i["id"] for i in images}
    return {**coco, "images": images, "reviewed": [],
            "annotations": [a for a in coco["annotations"]
                            if a["image_id"] in ids]}


def save_image(name, boxes, gold):
    """Replace one image's annotations with [[class_id, x1, y1, x2, y2]]."""
    image = next(i for i in gold["images"] if i["file_name"] == name)
    old = {}
    for a in gold["annotations"]:
        if a["image_id"] == image["id"]:
            x, y, w, h = a["bbox"]
            old[(a["category_id"], round(x), round(y),
                 round(x + w), round(y + h))] = a
    others = [a for a in gold["annotations"] if a["image_id"] != image["id"]]
    next_id = max((a["id"] for a in gold["annotations"]), default=0)
    for category, x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((min(max(x1, 0), image["width"]),
                         min(max(x2, 0), image["width"])))
        y1, y2 = sorted((min(max(y1, 0), image["height"]),
                         min(max(y2, 0), image["height"])))
        if category not in (1, 2, 3) or x2 - x1 < 2 or y2 - y1 < 2:
            continue
        key = (category, round(x1), round(y1), round(x2), round(y2))
        if key in old:  # unchanged: keep its mask
            others.append(old.pop(key))
            continue
        next_id += 1
        others.append({
            "id": next_id, "image_id": image["id"], "category_id": category,
            "iscrowd": 0, "bbox": [x1, y1, x2 - x1, y2 - y1],
            "area": (x2 - x1) * (y2 - y1),
            "segmentation": [[x1, y1, x2, y1, x2, y2, x1, y2]]})
    gold["annotations"] = others
    gold["reviewed"] = sorted(set(gold["reviewed"]) | {name})
    temporary = GOLD.with_suffix(".tmp")
    temporary.write_text(json.dumps(gold), encoding="utf-8")
    temporary.replace(GOLD)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Label check</title><style>
body{margin:0;background:#101820;color:#eef2f6;font:15px/1.45 "Segoe UI",system-ui,sans-serif;padding:12px}
button{font:inherit;color:inherit;background:#1d2a38;border:2px solid #33475c;padding:7px 12px;cursor:pointer;margin-right:5px}
button.on{border-color:#fff;font-weight:700}canvas{max-width:100%;max-height:74vh;cursor:crosshair;display:block;margin-top:8px}
</style></head><body><div><button data-c="1" class="on" style="color:#ff7a8a">1 person</button>
<button data-c="2" style="color:#ffd23f">2 hard hat</button><button data-c="3" style="color:#4fe0b0">3 safety vest</button>
<button id="undo">Undo</button><button id="prev">Previous</button><button id="next">Save and next</button> <span id="info"></span></div>
<p><b>Drag</b> to add a box. <b>Click</b> inside a box to delete it. Keys 1, 2, 3 pick the class; Enter saves.</p>
<canvas id="c"></canvas><script>
const $=s=>document.querySelector(s),COL=['','#ff7a8a','#ffd23f','#4fe0b0'],c=$('#c'),x=c.getContext('2d');
let items=[],at=0,boxes=[],history=[],cls=1,start=null,img=new Image(),reviewed=new Set();
function draw(extra){x.drawImage(img,0,0);x.lineWidth=Math.max(2,c.width/500);
boxes.concat(extra?[extra]:[]).forEach(b=>{x.strokeStyle=COL[b[0]];x.strokeRect(b[1],b[2],b[3]-b[1],b[4]-b[2]);});
$('#info').textContent='Photo '+(at+1)+' of '+items.length+', '+boxes.length+' boxes, '+reviewed.size+' reviewed';}
function show(){const it=items[at];boxes=it.boxes.map(b=>b.slice());history=[];img=new Image();
img.onload=()=>{c.width=img.width;c.height=img.height;draw();};img.src='/image/'+it.name;}
const point=e=>{const r=c.getBoundingClientRect();return [(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height];};
c.onmousedown=e=>start=point(e);
c.onmousemove=e=>{if(start){const p=point(e);draw([cls,start[0],start[1],p[0],p[1]]);}};
c.onmouseup=e=>{if(!start)return;const p=point(e),s=start;start=null;const small=c.width/150;
if(Math.abs(p[0]-s[0])<small&&Math.abs(p[1]-s[1])<small){let best=-1,area=1e18;
boxes.forEach((b,i)=>{const a=(b[3]-b[1])*(b[4]-b[2]);if(p[0]>=b[1]&&p[0]<=b[3]&&p[1]>=b[2]&&p[1]<=b[4]&&a<area){best=i;area=a;}});
if(best>=0){history.push(boxes.slice());boxes.splice(best,1);}}
else{history.push(boxes.slice());boxes.push([cls,Math.min(s[0],p[0]),Math.min(s[1],p[1]),Math.max(s[0],p[0]),Math.max(s[1],p[1])]);}draw();};
function pick(n){cls=n;document.querySelectorAll('[data-c]').forEach(b=>b.classList.toggle('on',+b.dataset.c===n));}
document.querySelectorAll('[data-c]').forEach(b=>b.onclick=()=>pick(+b.dataset.c));
$('#undo').onclick=()=>{if(history.length){boxes=history.pop();draw();}};
async function next(){const it=items[at];const r=await fetch('/save',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({name:it.name,boxes:boxes})});if(!r.ok){alert('Save failed');return;}
it.boxes=boxes;reviewed.add(it.name);if(at<items.length-1){at++;show();}else{draw();alert('All photos done.');}}
$('#next').onclick=next;$('#prev').onclick=()=>{if(at>0){at--;show();}};
onkeydown=e=>{if('123'.includes(e.key))pick(+e.key);if(e.key==='Enter'){e.preventDefault();next();}};
fetch('/data').then(r=>r.json()).then(d=>{items=d.items;reviewed=new Set(d.reviewed);
at=Math.max(0,items.findIndex(i=>!reviewed.has(i.name)));show();});
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_):
        pass

    def do_GET(self):
        gold = load()
        if self.path == "/data":
            items = []
            for image in gold["images"]:
                boxes = []
                for a in gold["annotations"]:
                    if a["image_id"] == image["id"]:
                        x, y, w, h = a["bbox"]
                        boxes.append([a["category_id"], x, y, x + w, y + h])
                items.append({"name": image["file_name"], "boxes": boxes})
            self.reply(200, json.dumps(
                {"items": items, "reviewed": gold["reviewed"]}).encode())
        elif self.path.startswith("/image/"):
            name = self.path[len("/image/"):]
            if name not in {i["file_name"] for i in gold["images"]}:
                self.reply(404, b"{}")
                return
            self.reply(200, (IMAGES / name).read_bytes(), "image/jpeg")
        else:
            self.reply(200, PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        # requiring a JSON content type blocks cross-site form posts
        if (self.path != "/save" or
                self.headers.get("Content-Type") != "application/json"):
            self.reply(400, b"{}")
            return
        body = json.loads(self.rfile.read(
            int(self.headers.get("Content-Length", 0))))
        gold = load()
        if body["name"] not in {i["file_name"] for i in gold["images"]}:
            self.reply(404, b"{}")
            return
        save_image(body["name"], body["boxes"], gold)
        self.reply(200, b"{}")


def score(weights):
    from eval_tta import evaluate_checkpoint

    if not GOLD.exists():
        raise SystemExit("No corrected labels yet: run python label_tool.py")
    gold = load()
    print(f"{len(gold['reviewed'])} of {len(gold['images'])} photos reviewed")
    for title, path in (("automatic labels", AUTO),
                        ("hand-corrected labels", GOLD)):
        result = evaluate_checkpoint(weights, str(path))
        single = result["single_pass"]
        print(f"{title}: mAP@0.5 {single['map50']}  {single['per_class']}  "
              f"(with TTA {result['tta']['map50']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--weights", default="runs/best.pt")
    parser.add_argument("--port", type=int, default=8780)
    args = parser.parse_args()
    if args.score:
        score(args.weights)
        return
    print(f"Open http://localhost:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
