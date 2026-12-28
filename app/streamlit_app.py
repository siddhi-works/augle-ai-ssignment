"""Streamlit app: photo check, test results and questions about the data.

Run locally:  streamlit run app/streamlit_app.py
On Streamlit Community Cloud, set GEMINI_API_KEY in the app's secrets.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # the project code uses paths relative to the repository
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Site safety check", page_icon="🦺", layout="wide")

STYLE = """<style>
.block-container{padding-top:4.4rem;max-width:1240px}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#4a5866!important;opacity:1}
.top{background:#14212b;color:#fff;padding:18px 22px 16px;border-radius:4px 4px 0 0}
.top b{font:700 30px/1.15 Bahnschrift,"DIN Alternate","Segoe UI",sans-serif;display:block}
.top span{color:#d3dbe2;font-size:16px}
.stripe{height:8px;margin-bottom:10px;background:repeating-linear-gradient(135deg,#ffd21f 0 14px,#14212b 14px 28px)}
.verdict{font:700 25px/1.25 Bahnschrift,"DIN Alternate","Segoe UI",sans-serif;margin:0 0 2px}
.sub{color:#4a5866;margin:0 0 12px}
.worker{display:grid;grid-template-columns:40px 1fr 1fr;gap:8px;align-items:center;background:#fff;padding:9px 10px;border-bottom:1px solid #d3dae2}
.worker .no{background:#14212b;color:#fff;border-radius:50%;width:30px;height:30px;line-height:30px;text-align:center;font-weight:700}
.tag{border-radius:3px;padding:5px 8px;font-size:14px;font-weight:600}
.yes{background:#dff3ea;color:#0d5a41}.look{background:#fff0d0;color:#7a4200}.far{background:#eceff3;color:#4a5866;font-weight:400}
.key{display:flex;gap:16px;flex-wrap:wrap;font-size:14px;color:#33424f;margin-top:4px}
.key i{display:inline-block;width:16px;height:12px;border:3px solid;margin-right:6px;vertical-align:-1px}
@media(max-width:640px){.top b{font-size:24px}.worker{grid-template-columns:36px 1fr}.worker .tag+.tag{grid-column:2}}
</style>"""
st.html(STYLE)
st.html('<div class="top"><b>Site safety check</b><span>Does every worker wear a hard hat and a safety vest? '
        'Checked by a detector I built and trained from zero.</span></div><div class="stripe"></div>')
with st.spinner("Starting the model (only the first time)..."):  # these take seconds: the page must not stay empty
    import cv2
    import pandas as pd

    from demo import JACKET, MAX_QUESTION, TOO_SMALL, drop_duplicate_people, read_photo, safety_check
    from own_detector import OwnDetector

APP = Path(__file__).resolve().parent
WEIGHTS = APP / "ppe_cnn_v2.pt"
COLOURS = {"person": (255, 77, 109), "hard hat": (255, 198, 26), "safety vest": (31, 209, 165), JACKET: (74, 168, 255)}
SAMPLES = {"Break by the fence": "0014.jpg", "Road works": "0034.jpg", "At the dam": "0048.jpg", "Fence repair": "0052.jpg",
           "Harbour": "0077.jpg", "Army visit (hard)": "0102.jpg"}
NOTES = {"At the dam": "A real mistake of the model: it takes the red braces of one worker for a safety vest. "
                       "\"Only when sure\" removes it."}
STRICTNESS = {"Show more": -0.10, "Normal": 0.0, "Only when sure": 0.10}


@st.cache_resource(show_spinner=False)
def load_model():
    return OwnDetector(WEIGHTS)


@st.cache_resource
def load_auditor():
    from demo import Auditor
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets file when run locally
        key = None
    if key:
        os.environ.setdefault("GEMINI_API_KEY", key)
    os.environ.setdefault("GEMINI_MODEL", "gemini-flash-lite-latest")
    return Auditor(per_hour=30)


@st.cache_data(max_entries=4, show_spinner=False)  # few: an unpacked phone photo takes 36 MB and more
def unpack(data):
    """The photo, or the reason it cannot be used."""
    try:
        return read_photo(data)
    except ValueError as problem:
        return str(problem)


@st.cache_data(max_entries=32, show_spinner=False)
def check(data, stricter):
    """The boxes in a usable photo and the answer for each person."""
    found = drop_duplicate_people(load_model()(unpack(data), stricter))
    return found, safety_check(found)


def draw(image, detections, report):
    """RGB photo with a box for every find and a number for every person."""
    canvas = image.copy()
    unit = max(image.shape[:2]) / 1280
    line = max(2, round(3 * unit))
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (20, 33, 43), line + max(2, round(2 * unit)))  # a dark edge: visible on any background
        cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOURS[d["label"]], line)
    radius = max(11, round(17 * unit))
    for p in report:
        x1, y1, _, _ = (int(v) for v in p["box"])
        centre = (max(radius, min(x1, image.shape[1] - radius)), max(radius, y1))
        cv2.circle(canvas, centre, radius, (20, 33, 43), -1, cv2.LINE_AA)
        cv2.circle(canvas, centre, radius, (255, 255, 255), max(1, line // 2), cv2.LINE_AA)
        text, scale = str(p["person"]), radius / 21
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(canvas, text, (centre[0] - w // 2, centre[1] + h // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def verdict(report):
    """(headline, second line) for the whole photo."""
    judged = [p for p in report if p["hat"] != TOO_SMALL]
    far = len(report) - len(judged)
    if not report:
        return "No worker found", "Try a closer or sharper photo."
    more = f" {far} {'is' if far == 1 else 'are'} too far away to judge." if far else ""
    if not judged:
        return "Too far away to judge", "Try a closer photo of the workers."
    open_ones = sum(p["hat"] != "detected" or p["vest"] != "detected" for p in judged)
    workers = f"{len(judged)} worker{'s' if len(judged) > 1 else ''}"
    if not open_ones:
        return "Hat and vest seen on everyone" if len(judged) > 1 else "Hat and vest seen", f"{workers} checked.{more}"
    return f"Please check {open_ones} of {workers}", f"The yellow answers need a look.{more}"


def tag(item, value):
    if value == "detected":
        return f'<span class="tag yes">✓ {item} seen</span>'
    if value == JACKET:
        return '<span class="tag look">! Hi-vis jacket, please check</span>'
    if value == "not detected":
        return f'<span class="tag look">? {item} not seen</span>'
    return f'<span class="tag far">{item}: too far away</span>'


def choose_photo():
    """Bytes of the photo to check, or None, and a note about it."""
    source = st.segmented_control("Photo", ["Sample", "Upload", "Camera"], default="Sample", key="source") or "Sample"
    if source == "Sample":
        name = st.pills("Choose a sample", list(SAMPLES), default=next(iter(SAMPLES)), key="sample") or next(iter(SAMPLES))
        return (APP / "samples" / SAMPLES[name]).read_bytes(), NOTES.get(name)
    if source == "Upload":
        file = st.file_uploader("Your photo (JPEG or PNG)", type=["jpg", "jpeg", "png"])
        return file.getvalue() if file else None, None
    shot = st.camera_input("Take a photo")
    return shot.getvalue() if shot else None, None


def photo_tab():
    data, note = choose_photo()
    if data is None:
        st.info("Add a photo of a site to start. It is checked and not stored.")
        return
    left, right = st.columns([3, 2], gap="medium")
    with right:
        result = st.container()
        level = st.select_slider("How sure should the model be?", list(STRICTNESS), value="Normal",
                                 help="Show more: fewer missed items, more wrong ones. Only when sure: the other way round.")
    with left, st.spinner("Checking the photo..."):
        image = unpack(data)
        if not isinstance(image, str):
            found, report = check(data, STRICTNESS[level])
    if isinstance(image, str):
        left.error(image)
        return
    picture = draw(image, found, report)
    with left:
        st.image(picture, width="stretch")
        shown = {d["label"] for d in found}
        st.html('<div class="key">' + "".join(f'<span><i style="border-color:rgb{COLOURS[k]}"></i>{k.capitalize()}</span>' for k in COLOURS if k in shown) + "</div>")
        if note:
            st.info(note)
    with result:
        title, second = verdict(report)
        st.html(f'<p class="verdict">{title}</p><p class="sub">{second}</p>' + "".join(
            f'<div class="worker"><span class="no">{p["person"]}</span>{tag("Hat", p["hat"])}{tag("Vest", p["vest"])}</div>' for p in report))
    with right:
        done, jpeg = cv2.imencode(".jpg", picture[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        if done:
            st.download_button("Save the checked photo", jpeg.tobytes(), "site_check.jpg", "image/jpeg")
        st.caption('"Not seen" means: take a look. The item may be missing, or the model missed it. Photos are not stored.')


@st.cache_data
def final_test():
    return json.loads(Path("outputs/final_holdout.json").read_text(encoding="utf-8"))


def results_tab():
    test = final_test()
    models = test["models"]
    st.subheader("My model got much better in its second version")
    st.write(f"All were tested once on the same {test['photos']} photos, which were in no training list. 1.0 would be perfect (mAP@0.5).")
    rows = [("My first model", "model D", "2.6 million"), ("My second model (in this demo)", "version 2", "12.5 million"),
            ("Two pretrained models together (not in this demo)", "chosen pair", "30 million")]
    table = pd.DataFrame([{"Model": name, "Size (parameters)": size, "Score": models[k]["mAP50"], "People": models[k]["per item"]["person"],
                           "Hard hats": models[k]["per item"]["hard hat"], "Vests": models[k]["per item"]["safety vest"]} for name, k, size in rows])
    numbers = {c: st.column_config.NumberColumn(format="%.2f") for c in ("People", "Hard hats", "Vests")}
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Score": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1), **numbers})
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("#### How the second version was made")
        st.markdown("- Built and trained from random weights, first on everyday photos (COCO), then on photos of workers.\n"
                    "- It sees the whole photo at once. The first version saw only a part, so it missed large workers.\n"
                    "- It has five times as many parameters and was trained on more and better labelled photos. "
                    "All of this changed together, so I cannot say which part helped most.")
    with right:
        st.markdown("#### What it still gets wrong")
        st.markdown("- **Other sites:** scores are lower on photos that look different: 0.71 on 43 photos from another source.\n"
                    "- **Jackets and uniforms:** hi-vis jackets, orange uniforms and vests are still mixed up. "
                    "This demo looks for vests only.\n"
                    "- **Small or carried items:** helmets in a hand and people far away are often missed.\n"
                    "- **Not a safety system:** a person must always check.")
    st.caption("Full method, all tests and failed attempts are in the project's repository (README.md and decisions.md).")


def ask_tab():
    st.subheader("Ask about the training photos")
    st.write("An AI helper answers questions about the first 500 photos of this project, which were labelled automatically. It counts with real tools, and shows them.")
    history = st.session_state.setdefault("chat", [])
    picked = None if history else st.pills("Try one of these", ["Which class has the most tiny boxes?", "Is there a class imbalance?",
                                                              "How many annotations does image 5 have?"], key="example")
    for turn in history:
        with st.chat_message(turn["role"]):
            st.write(turn["text"])
            for tool in turn.get("tools", []):
                with st.expander(f"How it was counted: {tool['tool']}"):
                    st.json(tool)
    question = st.chat_input("Ask a question about the photos") or picked
    if not question:
        return
    question = question.strip()[:MAX_QUESTION]
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"), st.spinner("Thinking. The first answer can take a minute or two, the next ones take seconds."):
        try:
            result = load_auditor().ask(question)
            text, tools = result["answer"].replace("**", ""), result["tools"]
        except Exception as problem:  # the rest of the app must keep working
            print(f"auditor: {type(problem).__name__}: {problem}", file=sys.stderr)
            text, tools = "The helper is not available right now. The photo check works without it.", []
    history += [{"role": "user", "text": question}, {"role": "assistant", "text": text, "tools": tools}]
    st.rerun()


photo, results, chat = st.tabs(["Check a photo", "How good is it?", "Ask about the data"])
with photo:
    photo_tab()
with results:
    results_tab()
with chat:
    ask_tab()
