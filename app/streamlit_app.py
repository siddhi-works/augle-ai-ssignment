"""Streamlit app: photo check, data auditor chat and results.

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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from demo import (  # noqa: E402
    NAMES,
    Auditor,
    detect,
    drop_duplicate_people,
    safety_check,
    stats,
)
from train import CenterDetector  # noqa: E402

APP = Path(__file__).resolve().parent
COLOURS = {"person": (255, 77, 109), "hard hat": (255, 198, 26),
           "safety vest": (31, 209, 165)}

st.set_page_config(page_title="Site safety check", layout="wide")


@st.cache_resource
def load_model():
    model = CenterDetector(len(NAMES))
    state = torch.load(APP / "model.pt", map_location="cpu")
    model.load_state_dict(state["model"])
    return model.eval()


@st.cache_resource
def load_auditor():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets file when run locally
        key = None
    if key:
        os.environ.setdefault("GEMINI_API_KEY", key)
    os.environ.setdefault("GEMINI_MODEL", "gemini-flash-lite-latest")
    return Auditor(per_hour=30)


@st.cache_data
def load_stats():
    return stats()


@st.cache_data(max_entries=32)
def check(data, confidence, accurate):
    """Detections and per-person report; cached so reruns are instant."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    found = drop_duplicate_people(
        detect(load_model(), image, confidence, accurate))
    return image, found, safety_check(found)


def draw(image, detections, report):
    """RGB image with labelled boxes and person numbers."""
    canvas = image.copy()
    line = max(2, image.shape[1] // 350)
    scale = max(0.5, image.shape[1] / 1400)
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        colour = COLOURS[d["label"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, line)
        text = f"{d['label']} {d['score']:.0%}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        top = max(0, y1 - h - 8)
        cv2.rectangle(canvas, (x1, top), (x1 + w + 8, top + h + 8), colour, -1)
        cv2.putText(canvas, text, (x1 + 4, top + h + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (21, 32, 43), 1,
                    cv2.LINE_AA)
    for p in report:
        x1, _, _, y2 = (int(v) for v in p["box"])
        cv2.putText(canvas, f"P{p['person']}", (x1 + 6, y2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, scale * 1.2, (255, 255, 255),
                    2, cv2.LINE_AA)
    return canvas


def word(value):
    return {"detected": "yes", "not detected": "NOT SEEN"}.get(value,
                                                                  "too small")


def photo_tab():
    left, right = st.columns([3, 2])
    with right:
        source = st.radio("Photo from", ["Sample", "Upload", "Camera"],
                          horizontal=True)
        confidence = st.slider("Confidence", 0.15, 0.8, 0.35, 0.05)
        accurate = st.toggle(
            "Accurate mode", value=True,
            help="Merges mirrored and resized views. About six times slower.")
    data = None
    with right:
        if source == "Sample":
            samples = sorted((APP / "samples").glob("*.jpg"))
            choice = st.selectbox("Sample photo", [s.name for s in samples])
            data = (APP / "samples" / choice).read_bytes()
        elif source == "Upload":
            file = st.file_uploader("JPEG or PNG", type=["jpg", "jpeg", "png"])
            data = file.getvalue() if file else None
        else:
            shot = st.camera_input("Take a photo")
            data = shot.getvalue() if shot else None
    if data is None:
        left.info("Choose a sample, upload a photo or take one with the "
                  "camera.")
        return
    with st.spinner("Checking..."):
        checked = check(data, confidence, accurate)
    if checked is None:
        left.error("That file is not a readable image.")
        return
    image, found, report = checked
    left.image(draw(image, found, report), use_container_width=True)
    with right:
        counts = st.columns(3)
        for column, (name, label) in zip(counts, [
                ("person", "people"), ("hard hat", "hard hats"),
                ("safety vest", "vests")]):
            column.metric(label, sum(d["label"] == name for d in found))
        if report:
            st.dataframe(pd.DataFrame(
                [{"Person": f"P{p['person']}", "Hard hat": word(p["hat"]),
                  "Safety vest": word(p["vest"])} for p in report]),
                hide_index=True, use_container_width=True)
        else:
            st.write("No person detected.")
        st.caption('"Not seen" can mean the item is missing, or that the '
                   "model missed it. Photos are not stored.")


def ask_tab():
    st.write("A Gemini agent answers questions about the 500 own photos and "
             "their training log. It looks up facts in a vector store and "
             "calls Python tools for every count.")
    history = st.session_state.setdefault("chat", [])
    examples = ["Which class has the most tiny boxes?",
                "Is there a class imbalance?",
                "How many annotations does image 5 have?"]
    picked = None
    for column, example in zip(st.columns(len(examples)), examples):
        if column.button(example, use_container_width=True):
            picked = example
    for turn in history:
        with st.chat_message(turn["role"]):
            st.write(turn["text"])
            for tool in turn.get("tools", []):
                with st.expander(f"Tool: {tool['tool']}"):
                    st.json(tool)
    question = st.chat_input("Ask about the dataset or training") or picked
    if not question:
        return
    question = question.strip()[:400]
    history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking (the first question loads the agent)..."):
            try:
                result = load_auditor().ask(question)
                text = result["answer"].replace("**", "")
                tools = result["tools"]
            except Exception as problem:  # show the reason, keep the app up
                text, tools = f"The auditor failed: {problem}", []
        st.write(text)
        for tool in tools:
            with st.expander(f"Tool: {tool['tool']}"):
                st.json(tool)
    history.append({"role": "assistant", "text": text, "tools": tools})


def results_tab():
    data = load_stats()
    scores = data["scores"]
    sets = scores["sets"]
    st.subheader("mAP@0.5")
    table = pd.DataFrame([{"Model": row["model"],
                           **{sets[k]: (f"{row[k]:.3f}" if k in row else "")
                              for k in sets}}
                          for row in scores["progress"]])
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("The first two rows were scored before duplicate removal. "
               "Atharion test images were never trained on but share sources "
               "with added training data; the own photos are the harder "
               "check.")
    left, right = st.columns(2)
    with left:
        st.subheader("Final model by class")
        st.bar_chart(pd.DataFrame(
            {sets[k]: v["per_class"] for k, v in scores["final"].items()}),
            stack=False)
    with right:
        st.subheader("Validation mAP@0.5, final run")
        st.line_chart(pd.DataFrame(data["curve"], columns=["epoch", "validation mAP50"])
                      .set_index("epoch"))
    st.subheader("Own dataset (automatic labels)")
    classes = data["classes"]["classes"]
    st.bar_chart(pd.Series({k: v["instances"] for k, v in classes.items()},
                           name="objects"))


st.title("Site safety check")
st.caption("Finds people, hard hats and safety vests with a small CNN trained "
           "from scratch. The model makes mistakes; do not use it for real "
           "safety decisions.")
photo, chat, results = st.tabs(["Photo check", "Ask the data", "Results"])
with photo:
    photo_tab()
with chat:
    ask_tab()
with results:
    results_tab()
