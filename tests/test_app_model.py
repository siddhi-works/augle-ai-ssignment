"""The app runs exactly the weights it names, with the cut-offs chosen for those weights and that input size."""
import hashlib
import json
import re
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
import app_cutoffs  # noqa: E402
import demo  # noqa: E402
from train import CenterDetector  # noqa: E402


def test_missing_weights_stop(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        demo.check_weights(tmp_path / "model.pt")


def test_other_weights_stop(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"some other model")
    with pytest.raises(SystemExit, match="not the app's model"):
        demo.check_weights(path, demo.DEFAULT_SHA256)
    assert demo.check_weights(path, hashlib.sha256(b"some other model").hexdigest()) == hashlib.sha256(b"some other model").hexdigest()


def test_defaults_name_model_d_not_runs_best():
    assert demo.DEFAULT_WEIGHTS == Path("models/ppe_cnn_round2_D.pt") and demo.DEFAULT_SHA256.startswith("413c53fd")


def test_shifts_per_size_from_the_table(tmp_path):
    table = tmp_path / "cutoffs.json"
    table.write_text(json.dumps({"abc": {"source": "validation", "slider": 0.35, "cutoffs": {
        "384": {"person": 0.25, "hard hat": 0.4, "safety vest": 0.5},
        "512": {"person": 0.3, "hard hat": 0.45, "safety vest": 0.35}}}}))
    shifts, source = demo.class_shifts("abc", table)
    assert source == "validation"
    assert shifts[384] == {"person": -0.1, "hard hat": 0.05, "safety vest": 0.15}
    assert shifts[512] == {"person": -0.05, "hard hat": 0.1, "safety vest": 0.0}
    shifts, source = demo.class_shifts("unknown weights", table)
    assert source is None and shifts[384] == demo.CLASS_SHIFT


class OneOfEach:
    """A person, a hat and a vest, each with score 0.33."""
    def __call__(self, x):
        grid = x.shape[-1] // 4
        heat = torch.full((1, 3, grid, grid), -10.0)
        for c, k in enumerate((grid // 4, grid // 2, 3 * grid // 4)):
            heat[0, c, k, k] = float(torch.logit(torch.tensor(0.33)))
        return {"heatmap": heat, "size": torch.full((1, 2, grid, grid), 8.0), "offset": torch.zeros(1, 2, grid, grid)}


def test_detect_uses_the_given_shift():
    image = np.zeros((200, 300, 3), np.uint8)
    only_vest = {"person": 0.1, "hard hat": 0.1, "safety vest": -0.1}
    assert [d["label"] for d in demo.detect(OneOfEach(), image, 0.35, tta=False, shift=only_vest)] == ["safety vest"]
    assert [d["label"] for d in demo.detect(OneOfEach(), image, 0.35, tta=False)] == ["person"]  # round-1 shifts


def test_camera_and_photo_use_their_own_cut_offs():
    shifts = {384: {"person": -0.1, "hard hat": 0.5, "safety vest": 0.5},   # camera: person only
              512: {"person": 0.5, "hard hat": -0.1, "safety vest": 0.5}}   # photo: hat only
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), demo.make_handler(OneOfEach(), None, {"shifts": shifts, "cutoff_source": "test"}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    photo = cv2.imencode(".jpg", np.zeros((200, 300, 3), np.uint8))[1].tobytes()
    try:
        found = {}
        for size in (384, 512):
            request = urllib.request.Request(f"{base}/detect?threshold=0.35&size={size}", data=photo)
            with urllib.request.urlopen(request, timeout=20) as response:
                found[size] = [d["label"] for d in json.loads(response.read())["detections"]]
        with urllib.request.urlopen(base + "/healthz", timeout=20) as response:
            health = json.loads(response.read())["model"]
    finally:
        httpd.shutdown()
    assert found == {384: ["person"], 512: ["hard hat"]}
    assert health["cut_off_source"] == "test" and health["cut_offs"]["384"]["person"] == 0.25


def test_choose_takes_the_highest_cut_off_among_near_ties():
    rows = {"0.3": {"f1": 0.700}, "0.35": {"f1": 0.703}, "0.4": {"f1": 0.699}, "0.45": {"f1": 0.690}}
    assert app_cutoffs.choose(rows) == 0.4


def test_judge_counts_duplicates_as_wrong_and_unknown_areas_as_neither():
    truth, unknown = [[0, 0, 10, 20]], [[50, 50, 60, 70]]
    found = [{"label": "person", "score": 0.9, "box": [0, 0, 10, 20]},
             {"label": "person", "score": 0.8, "box": [0, 0, 10, 19]},     # second box on the same worker
             {"label": "person", "score": 0.7, "box": [50, 50, 60, 70]},   # on a "don't know" area
             {"label": "person", "score": 0.6, "box": [100, 100, 110, 120]}]
    assert app_cutoffs.judge(found, truth, unknown, "person", 0.5) == (1, 2, 0)
    assert app_cutoffs.judge(found, truth, unknown, "person", 0.95) == (0, 0, 1)


ORIGINAL = {"person": 0.30, "hard hat": 0.40, "safety vest": 0.40}


def test_active_cut_offs_of_model_d_are_the_original_ones_with_the_reason():
    entry = json.loads(demo.CUTOFFS.read_text(encoding="utf-8"))[demo.DEFAULT_SHA256]
    assert entry["cutoffs"] == {"384": ORIGINAL, "512": ORIGINAL} and entry["slider"] == demo.SLIDER_DEFAULT
    assert "informed by external evaluation" in entry["decision"]
    shifts, source = demo.class_shifts(demo.DEFAULT_SHA256)
    assert source and shifts[384] == shifts[512] == demo.CLASS_SHIFT


def test_the_page_starts_with_and_shows_the_active_cut_offs():
    page = (ROOT / "demo.html").read_text(encoding="utf-8")
    assert f'id="conf" min="0.15" max="0.8" step="0.05" value="{demo.SLIDER_DEFAULT}"' in page
    shown = re.search(r"const SHIFT = \{person: (\S+), hat: (\S+), vest: (\S+)\};", page).groups()
    for size, shift in demo.class_shifts(demo.DEFAULT_SHA256)[0].items():
        assert [float(v) for v in shown] == [shift[n] for n in ("person", "hard hat", "safety vest")], size
    assert "accurate = false" in page and "(size || 512)" in page and "analyse(blob, false, 384)" in page


def test_a_study_run_cannot_change_the_app(tmp_path, monkeypatch):
    before = demo.CUTOFFS.read_bytes()
    weights = tmp_path / "model.pt"
    torch.save({"model": CenterDetector(3).state_dict()}, weights)
    found = [{"label": n, "score": 0.9, "box": [0, 0, 10, 20]} for n in demo.NAMES]
    boxes = {n: [[0, 0, 10, 20]] for n in demo.NAMES}
    monkeypatch.setattr(app_cutoffs, "run", lambda engine, path, size: [(found, boxes, {n: [] for n in demo.NAMES})])
    out = tmp_path / "study.json"
    app_cutoffs.main([str(weights), "--report", "--out", str(out)])
    study = json.loads(out.read_text())
    assert study["status"].startswith("experimental") and study["sizes"]["384"]["chosen"]["person"] == 0.8
    assert demo.CUTOFFS.read_bytes() == before
    with pytest.raises(SystemExit, match="exists"):
        app_cutoffs.main([str(weights), "--out", str(out)])
    with pytest.raises(SystemExit, match="own configuration"):
        app_cutoffs.main([str(weights), "--overwrite", "--out", str(demo.CUTOFFS)])
    assert demo.CUTOFFS.read_bytes() == before


def test_the_page_quotes_the_measured_reliability_of_model_d():
    page = (ROOT / "demo.html").read_text(encoding="utf-8")
    own = json.loads((ROOT / "outputs" / "app_cutoffs_413c53fdbf3a_study.json").read_text())["sizes"]["512"]["tests"]["own31_hand"]["at_old"]
    # only test photos whose people and places are not also in the training photos
    scores = json.loads((ROOT / "outputs" / "atharion_test_groups.json").read_text())
    new = next(v for k, v in scores.items() if "413c53fdbf3a" in k)["no shared scene seen"]
    assert f"<th>{new['photos']} outside photos*</th>" in page
    for row, name in (("Person", "person"), ("Hard hat", "hard hat"), ("Vest", "safety vest")):
        first = next(iter(own[name].values()))
        cells = [(first["precision"], first["recall"]), new["precision, recall at the app's cut-offs"][name]]
        assert f"<td>{row}</td>" + "".join(f"<td>{p:.0%} right, {r:.0%} found</td>" for p, r in cells) in page
