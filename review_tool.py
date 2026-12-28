"""Answer label questions on this computer, one marked box at a time.

    python review_tool.py              who wears what on the 31 hand-checked photos
    python review_tool.py --training   are the training labels right? (random sample)
    python review_tool.py --list FILE --photos FOLDER --answers FILE   questions made elsewhere
    then open http://localhost:8781

Shows the box up close and in the whole photo. Nothing any model said is sent to
the page, so it cannot steer the answers. Every answer is saved at once; closing
the page loses nothing. The rules are in labelling_rules.md.

Questions without --training: outputs/worker_check_to_review.csv, then the doubtful
labels in data/eval_corrections_v1.json; answers go to data/worker_review.json.
With --training: data/training_label_sample.json (made by analysis/label_check.py
sample); answers go to data/training_label_answers.json. Stop after any full round.
"""
import argparse
import ast
import csv
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

QUESTIONS = Path("outputs/worker_check_to_review.csv")
CORRECTIONS = Path("data/eval_corrections_v1.json")
ANSWERS = Path("data/worker_review.json")
IMAGES = Path("data/images")
LABELS = {"own31_hand": "data/val_gold.json", "atharion_valid": "data_ext/atharion_valid.json",
          "atharion_test": "data_ext/test.json", "sh17_val": "data_tests/sh17_val.json"}
TRAINING = {"sample": Path("data/training_label_sample.json"), "answers": Path("data/training_label_answers.json"),
            "images": Path("data_label_check/images"), "examples": Path("data_label_check/examples.jpg")}
# kind of question -> its answers: (stored answer, key, button)
YES, NO, UNSURE = ("yes", "Y", "Yes"), ("no", "N", "No"), ("cannot tell", "C", "Cannot tell")
BOX = (("right", "Y", "Right"), ("wrong", "W", "Wrong thing"), ("bad fit", "B", "Does not fit"), ("duplicate", "D", "Duplicate"), UNSURE)
CHOICES = {"worn": (YES, NO, UNSURE, ("duplicate", "D", "Duplicate")), "same": (YES, NO, UNSURE), "hat": (YES, NO, UNSURE),
           "box": BOX, "vest box": (("right", "Y", "Yes, a vest"), ("jacket", "J", "No, a hi-vis jacket (has sleeves)"), ("wrong", "W", "No, something else (also a normal jacket)"),
                                  ("bad fit", "B", "A vest, but the box is wrong"), ("duplicate", "D", "This vest has two boxes"), UNSURE),
           "hat state": (("worn", "Y", "On a head"), ("held", "H", "In a hand or lying down"), ("not a hard hat", "N", "Not a hard hat"),
                         ("bad fit", "B", "A hard hat, but the box is wrong"), UNSURE),
           "jacket kind": (("hi-vis jacket", "H", "Hi-vis jacket"), ("normal", "N", "Normal clothes or something else"), ("vest", "V", "A vest"),
                           ("bad fit", "B", "Hi-vis jacket or vest, but the box is wrong"), UNSURE),
           "uniform": (("hi-vis jacket", "H", "Hi-vis: neon AND strips, with sleeves"), ("uniform", "U", "Uniform or bodysuit, not hi-vis"), ("normal", "N", "Normal clothes or something else"),
                       ("vest", "V", "A vest"), ("bad fit", "B", "The box is wrong"), UNSURE),
           "person box": (("right", "Y", "Yes, a person"), ("wrong", "N", "No person"), ("bad fit", "B", "A person, but the box is wrong"),
                          ("duplicate", "D", "This person has two boxes"), UNSURE),
           "photo": (("right", "Y", "All right"), ("person", "P", "Person wrong, missing or double"), ("hard hat", "H", "Hard hat wrong, missing or double"),
                     ("vest", "V", "Vest or jacket wrong, missing or double"), ("several", "S", "Several kinds wrong"),
                     ("bad photo", "X", "Collage or mirrored photo"), UNSURE),
           "missing": (("complete", "Y", "Nothing missing"), ("person", "P", "Person"), ("hard hat", "H", "Hard hat"), ("vest", "V", "Vest"),
                       ("several", "S", "Several kinds"), UNSURE)}
RULE = {"hat": "A hard hat worn on the head; a work helmet with a chin strap counts. Army, cycle and sports helmets, caps and scarves are \"No\", and so is a hat held in the hand.",
        "vest": "A sleeveless high-visibility vest, also when worn over a jacket. A hi-vis jacket, shirt or overall is \"No\", even with reflective strips; so is a belt or sash."}


def choices(question):
    """The buttons of a question. A ready list can leave out those that cannot apply, such as {"without": ["duplicate"]}."""
    return [c for c in CHOICES[question["kind"]] if c[0] not in question.get("without", ())]


def close(a, b):
    """Two labels lie nearly on top of each other (IoU of at least 0.55)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both >= 0.55 * ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def boxes(path):
    """Label file -> {photo: {label id: (class, [x1, y1, x2, y2])}}"""
    coco = json.loads(Path(path).read_text(encoding="utf-8"))
    files, names = {i["id"]: i["file_name"] for i in coco["images"]}, {c["id"]: c["name"] for c in coco["categories"]}
    out = {}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        out.setdefault(files[a["image_id"]], {})[a["id"]] = (names.get(a["category_id"]), [x, y, x + w, y + h])
    return out


def load_questions():
    """What the page needs for each question, and nothing about any model's answer."""
    labels = {name: boxes(path) for name, path in LABELS.items() if Path(path).exists()}
    questions = []
    with open(QUESTIONS, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["set"] != "own31_hand":
                continue
            box, item = ast.literal_eval(row["worker box x1 y1 x2 y2"]), row["item"]
            others = [b for name, b in labels["own31_hand"][row["photo"]].values() if name == "person" and [round(v) for v in b] != box]
            questions.append({"id": f"{row['photo']}|{row['worker']}|{item}", "kind": "worn", "photo": row["photo"], "boxes": [box],
                              "others": others, "text": f"Is the marked worker wearing a {'hard hat' if item == 'hat' else 'safety vest'}?",
                              "help": RULE[item] + (" Another label lies almost on top of this one: press \"Duplicate\" if both mark the same person."
                                                    if any(close(box, b) for b in others) else "")})
    for ask in json.loads(CORRECTIONS.read_text(encoding="utf-8"))["open_questions"]:
        found = labels.get(ask["set"], {}).get(ask["photo"], {})
        if ask["first"] not in found or not (IMAGES / ask["photo"]).exists():
            continue
        pair = [found[k][1] for k in (ask["first"], ask["second"]) if k is not None]
        same = ask["second"] is not None
        questions.append({"id": f"{ask['photo']}|label {ask['first']}", "kind": "same" if same else "hat", "photo": ask["photo"], "boxes": pair, "others": [],
                          "text": f"Do both boxes mark the same {ask['label']}?" if same else "Is the marked thing a hard hat?",
                          "help": "\"Yes\" if one box is a second label on the same one." if same else RULE["hat"]})
    return questions


def load_training():
    """The random sample of training labels. The dataset's name stays out of the page: it could steer the answers."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "analysis"))
    from label_check import training_labels
    labels = {photo["file_name"]: found for photo, found in training_labels()}
    questions = []
    for q in json.loads(TRAINING["sample"].read_text(encoding="utf-8"))["questions"]:
        around, base = labels[q["photo"]], {"id": q["id"], "round": q["round"], "photo": q["photo"]}
        if q["kind"] == "missing":
            questions.append({**base, "kind": "missing", "boxes": [], "others": [],
                              "layers": [{"name": n, "boxes": [a["box"] for a in around if a["name"] == n and not a["ignore"]]} for n in ("person", "hard hat", "safety vest")]
                              + [{"name": "don't know", "boxes": [a["box"] for a in around if a["ignore"]]}],
                              "text": "What is missing its box?",
                              "help": "Look only at people taller than about a tenth of the photo, and the hats and vests on them. Dashed areas are already marked \"don't know\"."})
            continue
        others = [a["box"] for a in around if a["name"] == q["class"] and a["id"] != q["label"] and not a["ignore"]]
        rule = {"person": "Head (or hat) to feet, as far as visible. \"Does not fit\": cuts off a visible head or legs, or clearly much too big.",
                "hard hat": "Work helmets with a chin strap are right. Army, cycle and sports helmets, caps and scarves are \"Wrong thing\".",
                "safety vest": "A sleeveless hi-vis vest, also when worn over a jacket. A hi-vis jacket, shirt or overall is not a vest, even with reflective strips: press \"No, a hi-vis jacket\". A belt or a sash is \"No, something else\"."}[q["class"]]
        questions.append({**base, "kind": "vest box" if q["class"] == "safety vest" else "box", "boxes": [q["box"]], "others": others,
                          "text": f"Is this {q['class']} box right?",
                          "help": rule + (" Another box of this kind lies almost on top: say so if both mark the same one." if any(close(q["box"], b) for b in others) else "")})
    return questions


class Answers:
    """The answers file. Written to a temporary file first, so stopping in the middle never damages it."""

    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def save(self, question, answer):
        with self.lock:
            data = {**self.data, question: answer}
            partial = self.path.with_suffix(".tmp")
            partial.write_text(json.dumps(data, indent=1), encoding="utf-8")
            partial.replace(self.path)
            self.data = data


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Label review</title>
<style>
*{box-sizing:border-box}body{margin:0;font:16px/1.45 system-ui,sans-serif;background:#eef0f2;color:#16202a;height:100vh;display:flex;flex-direction:column}
header{display:flex;gap:18px;align-items:center;padding:10px 18px;background:#fff;border-bottom:1px solid #cfd6dc}
progress{flex:1;height:10px;accent-color:#1d6b4f}#saved{min-width:120px;text-align:right;color:#1d6b4f}#saved.bad{color:#b3261e;font-weight:600}
main{flex:1;min-height:0;display:grid;grid-template-columns:1fr 1.35fr;gap:12px;padding:12px 18px}
figure{margin:0;display:flex;flex-direction:column;min-height:0;background:#fff;border:1px solid #cfd6dc}
figcaption{padding:5px 10px;font-size:14px;color:#46535f}canvas{flex:1;min-height:0;width:100%}
footer{background:#fff;border-top:1px solid #cfd6dc;padding:12px 18px}h1{font-size:21px;margin:0 0 2px}#help{margin:0;color:#46535f}#how{margin:0 0 10px;color:#1d6b4f}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}button{font:inherit;padding:10px 20px;border:1px solid #7b8894;border-radius:4px;background:#fff;cursor:pointer}
button:hover{background:#eef4f1}button:focus-visible{outline:3px solid #f0a500}button.on{background:#1d6b4f;border-color:#1d6b4f;color:#fff}kbd{opacity:.65;font:13px system-ui;margin-left:6px}.gap{flex:1}label{font-size:14px}
main.one{grid-template-columns:1fr}main.one figure:first-child{display:none}i.key{display:inline-block;width:22px;border-top:3px solid;margin:0 5px 4px 14px}dialog{border:1px solid #7b8894;padding:16px;max-width:96vw}dialog img{display:block;max-width:92vw;max-height:78vh;margin-bottom:12px}[hidden]{display:none!important}
@media(max-width:760px){body{height:auto;min-height:100vh}header{padding:6px 10px;gap:10px;font-size:14px}#saved{min-width:0}main{flex:none;grid-template-columns:1fr;padding:6px;gap:6px}
canvas{flex:none;height:min(100vw,56vh)}main:not(.one) canvas{height:min(80vw,34vh)}footer{padding:8px 10px}h1{font-size:17px}#help{font-size:13px;line-height:1.3}#how{display:none}.row{gap:6px}button{padding:7px 10px;font-size:14px}}
</style>
<header><b id="count"></b><progress id="bar"></progress><span id="saved" role="status"></span></header>
<main><figure><figcaption>Close up</figcaption><canvas id="near"></canvas></figure><figure><figcaption id="name"></figcaption><canvas id="far"></canvas></figure></main>
<footer><h1 id="text"></h1><p id="help"></p><p id="how">One click saves your answer and opens the next question.</p><div class="row"><span id="buttons" class="row"></span><span class="gap"></span>
<label><input type="checkbox" id="others" checked> Outline other labels</label><button id="rules" hidden>Rules</button><button id="back">Back<kbd>&larr;</kbd></button><button id="next">Skip, answer later<kbd>&rarr;</kbd></button></div></footer>
<dialog id="examples"><img alt="Examples of right and wrong labels"><button onclick="this.parentNode.close()">Close</button></dialog>
<script>
const $=s=>document.querySelector(s),COLOUR=['#ffd400','#00c2ff'],LAYER={person:'#ff4d6d','hard hat':'#ffc61a','safety vest':'#1fd1a5','hi-vis jacket':'#b06cff',"don't know":'#ffffff'};
let questions=[],answers={},rounds=0,at=0,image=null,sending=false;
function paint(canvas,view){
  const r=canvas.getBoundingClientRect(),d=devicePixelRatio||1,W=canvas.width=Math.max(1,r.width*d),H=canvas.height=Math.max(1,r.height*d),c=canvas.getContext('2d'),q=questions[at];
  const k=Math.min(W/view[2],H/view[3]),ox=(W-view[2]*k)/2,oy=(H-view[3]*k)/2;c.imageSmoothingQuality='high';
  c.drawImage(image,view[0],view[1],view[2],view[3],ox,oy,view[2]*k,view[3]*k);c.save();c.beginPath();c.rect(ox,oy,view[2]*k,view[3]*k);c.clip();
  const box=(b,colour,width,dash)=>{c.setLineDash(dash);const p=[ox+(b[0]-view[0])*k,oy+(b[1]-view[1])*k,(b[2]-b[0])*k,(b[3]-b[1])*k];c.strokeStyle='rgba(0,0,0,.75)';c.lineWidth=(width+2)*d;c.strokeRect(...p);c.strokeStyle=colour;c.lineWidth=width*d;c.strokeRect(...p)};
  (q.layers||[]).forEach(l=>l.boxes.forEach(b=>box(b,LAYER[l.name],2,l.name==="don't know"?[6*d,5*d]:[])));if($('#others').checked)q.others.forEach(b=>box(b,'#fff',1,[5*d,5*d]));q.boxes.forEach((b,i)=>box(b,COLOUR[i],3,[]));c.restore();
}
function draw(){
  if(!image)return;const q=questions[at];if(!q.boxes.length){paint($('#far'),[0,0,image.naturalWidth,image.naturalHeight]);return}const W=image.naturalWidth,H=image.naturalHeight,x1=Math.min(...q.boxes.map(b=>b[0])),y1=Math.min(...q.boxes.map(b=>b[1])),x2=Math.max(...q.boxes.map(b=>b[2])),y2=Math.max(...q.boxes.map(b=>b[3]));
  const m=.3*Math.max(x2-x1,y2-y1),X=Math.max(0,x1-m),Y=Math.max(0,y1-m);paint($('#near'),[X,Y,Math.min(W,x2+m)-X,Math.min(H,y2+m)-Y]);paint($('#far'),[0,0,W,H]);
}
function progress(){const done=questions.filter(q=>answers[q.id]).length;const q=questions[at],mine=questions.filter(o=>o.round===q.round);$('#count').textContent=rounds?'Round '+q.round+' of '+rounds+': '+mine.filter(o=>answers[o.id]).length+' of '+mine.length+' answered':'Question '+(at+1)+' of '+questions.length+', '+done+' answered';$('#bar').max=questions.length;$('#bar').value=done;return done}
function show(i){
  at=Math.max(0,Math.min(questions.length-1,i));const q=questions[at];progress();$('#text').textContent=q.text;$('#help').textContent=q.help;$('#name').textContent='Whole photo'+(rounds?'':': '+q.photo);$('main').className=q.boxes.length?'':'one';$('#others').parentNode.hidden=!q.boxes.length||!q.others.length;if(q.layers)$('#name').append(...q.layers.filter(l=>l.boxes.length).flatMap(l=>{const k=document.createElement('i');k.className='key';k.style.color=l.name==="don't know"?'#888':LAYER[l.name];return[k,l.name]}));
  $('#buttons').replaceChildren(...q.choices.map(([a,key,name])=>{const b=document.createElement('button');b.textContent=name;const k=document.createElement('kbd');k.textContent=key;b.append(k);b.className=answers[q.id]===a?'on':'';b.onclick=()=>choose(a);return b}));
  image=null;const im=new Image();im.onload=()=>{if(questions[at]===q){image=im;draw()}};im.src='/photo/'+encodeURIComponent(q.photo);
}
async function choose(answer){
  const q=questions[at];if(sending||!q.choices.some(c=>c[0]===answer))return;sending=true;
  try{const r=await fetch('/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:q.id,answer})});if(!r.ok)throw 0;
    answers[q.id]=answer;$('#saved').className='';$('#saved').textContent='Saved';
    const left=[...questions.keys()].map(k=>(at+1+k)%questions.length).find(k=>!answers[questions[k].id]);
    const ended=rounds&&questions.every(o=>o.round!==q.round||answers[o.id]);
    if(ended&&left!==undefined){show(left);$('#saved').textContent='Round '+q.round+' done. You can stop here.'}else if(left===undefined){show(at);$('#text').textContent='All '+questions.length+' questions are answered. You can close this page.'}else show(left);
  }catch{$('#saved').className='bad';$('#saved').textContent='Not saved. Is review_tool.py still running?'}finally{sending=false}
}
$('#back').onclick=()=>show(at-1);$('#next').onclick=()=>show(at+1);$('#others').onchange=draw;onresize=draw;
onkeydown=e=>{if(e.ctrlKey||e.metaKey||e.altKey||e.repeat)return;if(e.key==='ArrowLeft')show(at-1);else if(e.key==='ArrowRight')show(at+1);else{if($('#examples').open)return;const a=questions[at].choices.find(c=>c[1].toLowerCase()===e.key.toLowerCase());if(a)choose(a[0])}};
fetch('/questions').then(r=>r.json()).then(d=>{questions=d.questions;answers=d.answers;rounds=d.rounds;$('#rules').hidden=!d.examples;$('#rules').onclick=()=>{$('#examples img').src='/examples';$('#examples').showModal()};const first=questions.findIndex(q=>!answers[q.id]);show(first<0?0:first)});
</script></html>"""


def make_handler(questions, answers, images=IMAGES, examples=None):
    by_id, photos = {q["id"]: q for q in questions}, {q["photo"] for q in questions}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, data, kind="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/questions":
                shown = [{**q, "choices": choices(q)} for q in questions]
                rounds = max((q.get("round", 0) for q in questions), default=0)
                self.reply(200, json.dumps({"questions": shown, "answers": answers.data, "rounds": rounds,
                                            "examples": bool(examples and Path(examples).exists())}).encode())
            elif self.path == "/examples" and examples and Path(examples).exists():
                self.reply(200, Path(examples).read_bytes(), "image/jpeg")
            elif self.path.startswith("/photo/") and unquote(self.path[7:]) in photos:
                self.reply(200, (images / unquote(self.path[7:])).read_bytes(), "image/jpeg")
            else:
                self.reply(404, b"{}")

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(size)) if 0 < size <= 1000 else {}
                question, answer = by_id[body["id"]], body["answer"]
                if (self.path != "/answer" or self.headers.get("Content-Type") != "application/json"  # another site cannot send this type unasked
                        or answer not in [c[0] for c in choices(question)]):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                self.reply(400, b"{}")
                return
            answers.save(question["id"], answer)
            self.reply(200, b"{}")

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8781)
    parser.add_argument("--training", action="store_true", help="check the random sample of training labels")
    parser.add_argument("--answers", type=Path, help="another answers file, for a second reviewer or a trial")
    parser.add_argument("--list", type=Path, help="a JSON list of ready questions; needs --photos and --answers")
    parser.add_argument("--photos", type=Path, help="the folder with the photos of --list")
    args = parser.parse_args()
    if args.training and not (TRAINING["sample"].exists() and TRAINING["images"].exists()):
        raise SystemExit("no sample yet: run python analysis/label_check.py sample")
    if args.list:
        if not (args.photos and args.answers):
            parser.error("--list needs --photos and --answers")
        questions, source = json.loads(args.list.read_text(encoding="utf-8")), (args.photos,)
    elif args.training:
        questions, source = load_training(), (TRAINING["images"], TRAINING["examples"])
    else:
        questions, source = load_questions(), ()
    answers = Answers(args.answers or (TRAINING["answers"] if args.training else ANSWERS))
    print(f"{len(questions)} questions. Open http://localhost:{args.port}  (answers: {answers.path})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(questions, answers, *source)).serve_forever()


if __name__ == "__main__":
    main()
