"""Server health, logging, error handling and the supervisor (no model needed)."""
import json
import logging
import sys
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import demo  # noqa: E402
import supervise  # noqa: E402


@contextmanager
def server(model=None, auditor=None, info=None):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), demo.make_handler(model, auditor, info))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()


def call(url, data=None, headers=None):
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def jpeg():
    return cv2.imencode(".jpg", np.full((64, 96, 3), 128, np.uint8))[1].tobytes()


def test_health_shows_model_version_and_state():
    with server(None, None) as base:
        code, body = call(base + "/healthz")
        assert code == 503 and body["model"]["loaded"] is False
    with server(object(), None, {"model_version": "abc123-epoch50"}) as base:
        code, body = call(base + "/healthz")
        assert code == 200 and body["status"] == "ok"
        assert body["model"]["version"] == "abc123-epoch50"
        assert body["helper"]["loaded"] is False and body["requests"] >= 0


def test_detect_error_gives_a_clear_500_and_a_logged_traceback(caplog):
    class Broken:
        def __call__(self, x):
            raise RuntimeError("model exploded")

    caplog.set_level(logging.INFO, logger="safety_app")
    with server(Broken()) as base:
        code, body = call(base + "/detect", jpeg())
        assert code == 500 and "logs/app.log" in body["error"]
        code, body = call(base + "/healthz")
        assert body["errors"] == 1
    text = caplog.text
    assert "model exploded" in text and "Traceback" in text
    assert "POST /detect 500" in text


def test_requests_are_logged_without_the_question_text(caplog):
    class Echo:
        parts = None

        def ask(self, question):
            return {"answer": "ok", "tools": []}

    caplog.set_level(logging.INFO, logger="safety_app")
    with server(object(), Echo()) as base:
        code, _ = call(base + "/ask", json.dumps({"question": "my secret site name"}).encode())
        assert code == 200
    assert "POST /ask 200" in caplog.text and "question_chars=19" in caplog.text
    assert "secret" not in caplog.text


def test_bad_content_length_is_a_400_not_a_crash():
    import http.client

    with server(object()) as base:
        connection = http.client.HTTPConnection(base.split("//")[1], timeout=20)
        connection.putrequest("POST", "/detect")
        connection.putheader("Content-Length", "abc")
        connection.endheaders()
        response = connection.getresponse()
        assert response.status == 400
        assert "must be a number" in json.loads(response.read())["error"]
        code, body = call(base + "/detect", b"not a photo")
        assert code == 400 and "JPEG" in body["error"]


def test_threshold_and_careful_check_parsing():
    assert demo.read_threshold(["nan"]) == 0.3
    assert demo.read_threshold(["inf"]) == 0.3
    assert demo.read_threshold(["abc"]) == 0.3
    assert demo.read_threshold(None) == 0.3
    assert demo.read_threshold(["2"]) == 0.95
    assert demo.read_threshold(["0.4"]) == 0.4
    assert demo.read_tta({}) is False
    assert demo.read_tta({"tta": ["1"]}) is True


def test_stats_are_cached_until_a_file_changes(monkeypatch):
    calls = []
    monkeypatch.setattr(demo, "stats", lambda: calls.append(1) or {"n": len(calls)})
    demo._stats_cache.clear()
    assert demo.cached_stats() == demo.cached_stats()
    assert len(calls) == 1


def test_model_version_is_the_file_hash_and_epoch(tmp_path):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights")
    version = demo.model_version(weights, {"epoch": 7})
    assert len(version.split("-")[0]) == 12 and version.endswith("-epoch7")


def test_supervisor_restarts_and_records_the_exit_code(caplog):
    caplog.set_level(logging.INFO, logger="supervisor")
    code = supervise.run([sys.executable, "-c", "import sys; sys.exit(4)"], max_restarts=2, window=60, delay=0)
    assert code == 4
    assert caplog.text.count("exit code 4") == 3
    assert "not restarting again" in caplog.text


def test_supervisor_stops_after_a_clean_exit(caplog):
    caplog.set_level(logging.INFO, logger="supervisor")
    assert supervise.run([sys.executable, "-c", "pass"], delay=0) == 0
    assert caplog.text.count("starting") == 1


def test_a_startup_crash_is_still_shown_on_screen(tmp_path):
    import subprocess

    root = Path(__file__).resolve().parents[1]
    # run in a temporary folder so the real logs/app.log stays clean
    result = subprocess.run([sys.executable, str(root / "demo.py"), "--weights", "missing_weights.pt", "--port", "0"],
                            cwd=tmp_path, capture_output=True, text=True, timeout=900)
    assert (tmp_path / "logs" / "app.log").exists()
    assert result.returncode != 0
    assert "missing_weights.pt" in result.stderr


def test_size_parameter_only_allows_measured_sizes():
    assert demo.read_size({}) == 512
    assert demo.read_size({"size": ["384"]}) == 384
    assert demo.read_size({"size": ["4096"]}) == 512  # no arbitrary sizes
    assert demo.read_size({"size": ["abc"]}) == 512


def test_boxes_land_in_the_same_place_at_384_and_512():
    import torch

    class CentreModel:
        """One object in the middle of the input, 1/4 of its width wide."""
        def __call__(self, x):
            grid = x.shape[-1] // 4
            heat = torch.full((1, 3, grid, grid), -10.0)
            heat[0, 0, grid // 2, grid // 2] = 5.0
            size = torch.full((1, 2, grid, grid), grid / 4)
            return {"heatmap": heat, "size": size, "offset": torch.zeros(1, 2, grid, grid)}

    image = np.zeros((300, 400, 3), np.uint8)
    boxes = {s: demo.detect(CentreModel(), image, 0.3, tta=False, size=s)[0]["box"] for s in (384, 512)}
    for s, (x1, y1, x2, y2) in boxes.items():
        assert abs((x1 + x2) / 2 - 200) < 3 and abs((y1 + y2) / 2 - 150) < 3, (s, boxes)
        assert abs((x2 - x1) - 100) < 3, (s, boxes)  # a quarter of the 400 px width


def _tiny_weights(tmp_path, seed):
    import torch
    from train import CenterDetector

    torch.manual_seed(seed)
    model = CenterDetector(3)
    path = tmp_path / f"w{seed}.pt"
    torch.save({"model": model.state_dict(), "epoch": seed}, path)
    return path, model.eval()


def test_onnx_engine_matches_pytorch_and_falls_back_for_other_sizes(tmp_path):
    import pytest
    import torch
    pytest.importorskip("onnx")
    import export_onnx

    weights, model = _tiny_weights(tmp_path, 1)
    export_onnx.export(weights, sizes=(384,))
    version = demo.model_version(weights, torch.load(weights))
    engine = demo.load_onnx(weights, version, model, sizes=(384,))
    assert isinstance(engine, demo.OnnxModel)
    x = torch.rand(1, 3, 384, 384)
    with torch.no_grad():
        a, b = engine(x), model(x)
        assert all(torch.allclose(a[k], b[k], atol=1e-3) for k in ("heatmap", "size", "offset"))
        small = torch.rand(1, 3, 128, 128)
        assert torch.equal(engine(small)["heatmap"], model(small)["heatmap"])  # no file: PyTorch


def test_onnx_from_other_weights_is_refused(tmp_path, caplog):
    import pytest
    import torch
    pytest.importorskip("onnx")
    import export_onnx

    old, _ = _tiny_weights(tmp_path, 1)
    export_onnx.export(old, sizes=(384,))
    new, model = _tiny_weights(tmp_path, 2)
    demo.onnx_path(old, 384).rename(demo.onnx_path(new, 384))  # stale file next to new weights
    caplog.set_level(logging.INFO, logger="safety_app")
    assert demo.load_onnx(new, demo.model_version(new, torch.load(new)), model, sizes=(384,)) is None
    assert "other weights" in caplog.text
    assert demo.load_onnx(tmp_path / "none.pt", "x", model, sizes=(384,)) is None


def test_fast_average_precision_matches_pycocotools():
    import random as rnd
    import torch
    from analysis.compare_models import NAMES, average_precision, photo_matches
    from train import map_at_50

    for seed in range(6):
        r = rnd.Random(seed)
        g = torch.Generator().manual_seed(seed)
        truths, dets = [], []
        for _ in range(12):
            n = r.randint(0, 6)
            xy = torch.tensor([[r.uniform(0, 400), r.uniform(0, 400)] for _ in range(n)]).reshape(-1, 2)
            wh = torch.tensor([[r.uniform(8, 80), r.uniform(8, 120)] for _ in range(n)]).reshape(-1, 2)
            boxes = torch.cat([xy, xy + wh], 1)
            labels = torch.tensor([r.randrange(3) for _ in range(n)], dtype=torch.long)
            truths.append({"boxes": boxes, "labels": labels})
            moved = boxes + torch.randn(boxes.shape, generator=g) * 6
            moved = torch.cat([torch.minimum(moved[:, :2], moved[:, 2:]), torch.maximum(moved[:, :2], moved[:, 2:])], 1)
            extra = torch.tensor([[r.uniform(0, 300)] * 2 + [r.uniform(310, 400)] * 2 for _ in range(3)])
            all_boxes = torch.cat([moved, extra])
            scores = torch.tensor([r.random() for _ in range(len(all_boxes))])
            all_labels = torch.cat([labels, torch.tensor([r.randrange(3) for _ in range(3)])])
            dets.append((all_boxes, scores, all_labels))
        fast = average_precision([photo_matches(t, d) for t, d in zip(truths, dets)], list(range(12)))
        assert abs(fast - map_at_50(truths, dets, NAMES)[0]) < 1e-3, seed


def test_public_converter_maps_classes_and_marks_ignore():
    import prepare_public as pp

    mapping = {"0": "person", "1": "safety vest", "5": pp.IGNORE}
    boxes = pp.yolo_boxes("0 0.5 0.5 0.2 0.4\n1 0.5 0.5 0.1 0.1\n5 0.1 0.1 0.1 0.1\n9 0.5 0.5 0.1 0.1\nbad line", 200, 100, mapping)
    assert [b[0] for b in boxes] == ["person", "safety vest", pp.IGNORE]  # unknown class 9 and the bad line are skipped
    assert boxes[0][1] == [80.0, 30.0, 40.0, 40.0]  # centre format -> x, y, width, height in pixels
