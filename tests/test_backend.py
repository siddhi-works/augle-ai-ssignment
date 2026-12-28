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


class CountingHelper:
    parts = None

    def __init__(self):
        self.asked = []

    def ask(self, question):
        self.asked.append(question)
        return {"answer": "ok", "tools": []}


def test_other_websites_cannot_use_the_app_through_a_visitor():
    helper, body = CountingHelper(), json.dumps({"question": "hi"}).encode()
    with server(None, helper, {"local": True}) as base:
        host = base.split("//")[1]
        assert call(base + "/ask", body, {"Origin": "https://evil.example"})[0] == 403
        # a foreign name pointed at this computer: Host and Origin agree, but it is not a local name
        assert call(base + "/ask", body, {"Host": "evil.example", "Origin": "http://evil.example"})[0] == 403
        assert helper.asked == []
        assert call(base + "/ask", body, {"Origin": f"http://{host}"})[0] == 200  # the app's own page
        assert call(base + "/ask", body)[0] == 200                               # a script, no browser
    with server(None, helper) as base:  # hosted: any public name, as long as the page is its own
        assert call(base + "/ask", body, {"Host": "me.hf.space", "Origin": "https://me.hf.space"})[0] == 200


def test_huge_photos_are_refused_before_they_are_unpacked(monkeypatch):
    big = cv2.imencode(".png", np.zeros((9000, 9000, 3), np.uint8))[1].tobytes()  # 81 megapixels
    assert len(big) < 1_000_000
    monkeypatch.setattr(demo.cv2, "imdecode", lambda *_: (_ for _ in ()).throw(AssertionError("unpacked")))
    with server(object()) as base:
        code, body = call(base + "/detect", big)
        assert code == 400 and "too large" in body["error"]
        code, body = call(base + "/detect", b"not a photo")
        assert code == 400 and "not a JPEG or PNG" in body["error"]


def test_photo_is_read_the_same_way_as_before():
    data = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (40, 60, 3), np.uint8))[1].tobytes()
    expected = cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    assert np.array_equal(demo.read_photo(data), expected)


def test_a_stalled_upload_is_ended():
    import socket
    handler = demo.make_handler(object())
    assert handler.timeout == 30
    handler.timeout = 1
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(httpd.server_address, timeout=10) as client:
            client.sendall(b"POST /detect HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1000\r\n\r\nabc")
            assert b"408" in client.recv(100)
    finally:
        httpd.shutdown()


def test_unknown_pages_are_404_and_the_app_page_still_opens():
    with server() as base:
        assert call(base + "/nope")[0] == 404
        with urllib.request.urlopen(base + "/?tab=1", timeout=20) as response:
            assert response.status == 200 and b"<html" in response.read().lower()


def test_the_app_starts_where_log_files_cannot_be_written(tmp_path):
    import subprocess
    (tmp_path / "file").write_text("x")  # a folder cannot be made below a file
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import demo; from pathlib import Path; "
            "demo.setup_logging(Path(sys.argv[2])); demo.log.info('still logging')")
    done = subprocess.run([sys.executable, "-c", code, str(Path(demo.__file__).parent), str(tmp_path / "file" / "logs")],
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0 and "still logging" in done.stderr


def test_helper_reads_the_final_model(monkeypatch):
    import types
    import llm_auditor
    seen = {}
    monkeypatch.setattr(llm_auditor, "Retriever", lambda documents: seen.update(documents))
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    fake = types.ModuleType("google.genai")
    fake.Client = lambda **_: None
    fake.types = types.SimpleNamespace(HttpOptions=lambda **_: None, HttpRetryOptions=lambda **_: None)
    google = types.ModuleType("google")
    google.genai = fake
    for name, module in (("google", google), ("google.genai", fake), ("google.genai.types", fake.types)):
        monkeypatch.setitem(sys.modules, name, module)
    demo.Auditor()._load()
    text = seen["training-summary"]
    assert "0.7212" in text and "1253 images" in text and "0.7103" in text  # final log and final test score
    assert "only the 500 own photos" in text and "462 of the 500 own photos" in text


def test_secrets_stay_out_of_the_container():
    ignored = (Path(demo.__file__).parent / ".dockerignore").read_text(encoding="utf-8").split("\n")
    assert ".env" in ignored and "data/images" in ignored and ".git" in ignored


def test_the_photo_detector_answers_careful_checks_only(monkeypatch):
    class Photo:
        name = "abc123"
        shifts = []

        def __call__(self, image, shift):
            self.shifts.append(round(shift, 3))
            return [{"label": "person", "score": 0.9, "box": [0, 0, 10, 20]}, {"label": "hi-vis jacket", "score": 0.8, "box": [0, 5, 10, 15]}]
    monkeypatch.setattr(demo, "detect", lambda *a, **k: [{"label": "hard hat", "score": 0.5, "box": [0, 0, 5, 5]}])
    photo = Photo()
    with server(object(), info={"model_version": "own", "photo": photo}) as url:
        for query, model, labels in (("tta=1&threshold=0.45", "abc123", ["person", "hi-vis jacket"]), ("tta=0&size=384", "own", ["hard hat"])):
            status, body = call(url + "/detect?" + query, jpeg())
            answer = body
            assert (status, answer["model"], [d["label"] for d in answer["detections"]]) == (200, model, labels)
        assert call(url + "/healthz")[1]["model"]["photos_by"] == "abc123"
    assert photo.shifts == [0.1]
