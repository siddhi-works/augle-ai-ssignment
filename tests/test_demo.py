"""Helmet / vest matching logic (no model needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo import drop_duplicate_people, safety_check  # noqa: E402


def item(label, box):
    return {"label": label, "score": 0.9, "box": box}


def test_hat_must_be_on_the_head_and_is_used_once():
    people = [item("person", [0, 0, 100, 300]),
              item("person", [50, 0, 150, 300])]
    hat = item("hard hat", [60, 5, 90, 35])       # fits both, counts once
    low_hat = item("hard hat", [10, 200, 40, 230])  # in a hand, not on a head
    vest = item("safety vest", [110, 90, 140, 180])
    report = safety_check(people + [hat, low_hat, vest])
    assert [r["hat"] for r in report] == ["detected", "not detected"]
    assert [r["vest"] for r in report] == ["not detected", "detected"]


def test_a_hi_vis_jacket_is_its_own_answer_and_a_vest_comes_first():
    person, jacket, vest = item("person", [0, 0, 100, 300]), item("hi-vis jacket", [10, 60, 90, 180]), item("safety vest", [20, 70, 80, 170])
    assert safety_check([person, jacket])[0]["vest"] == "hi-vis jacket"
    assert safety_check([person, jacket, vest])[0]["vest"] == "detected"
    assert safety_check([person])[0]["vest"] == "not detected"


def test_tiny_people_are_not_judged():
    report = safety_check([item("person", [0, 0, 20, 50])])
    assert report[0]["hat"] == "too small to judge"


def test_duplicate_people_are_merged_but_neighbours_are_kept():
    same = [item("person", [0, 0, 100, 300]), item("person", [10, 0, 100, 250])]
    other = item("person", [90, 0, 190, 300])
    assert len(drop_duplicate_people(same + [other])) == 2


def test_server_validates_questions_and_serves_results():
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from demo import make_handler

    class FakeAuditor:
        def ask(self, question):
            return {"answer": "echo " + question, "tools": []}

    server = ThreadingHTTPServer(("127.0.0.1", 0),
                                 make_handler(None, FakeAuditor()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def ask(body):
        request = urllib.request.Request(base + "/ask", data=body)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, None

    try:
        assert ask(b'{"question": "hi"}') == (200, {"answer": "echo hi",
                                                    "tools": []})
        assert ask(b'{"question": "  "}')[0] == 400
        assert ask(b"not json")[0] == 400
        assert ask(json.dumps({"question": "x" * 401}).encode())[0] == 400
        with urllib.request.urlopen(base + "/sample/..%2f.env") as response:
            raise AssertionError("served a file outside the samples")
    except urllib.error.HTTPError as error:
        assert error.code == 404
    finally:
        server.shutdown()


def test_question_limit_blocks_extra_questions():
    import pytest

    from demo import Auditor

    auditor = Auditor(per_hour=1)
    auditor.parts = (None, None, None)
    auditor.asked = [__import__("time").time()]
    with pytest.raises(RuntimeError, match="limit"):
        auditor.ask("anything")


def test_each_class_has_its_own_cutoff():
    import numpy as np
    import torch

    from demo import detect

    logit = float(np.log(0.33 / 0.67))

    class FakeModel:
        def __call__(self, x):
            heat = torch.full((1, 3, 128, 128), -10.0)
            heat[0, 0, 40, 40] = logit   # person, score 0.33
            heat[0, 1, 80, 80] = logit   # hard hat, score 0.33
            heat[0, 2, 100, 100] = logit  # vest, score 0.33
            return {"heatmap": heat, "size": torch.full((1, 2, 128, 128), 10.0),
                    "offset": torch.zeros(1, 2, 128, 128)}

    image = np.zeros((200, 300, 3), np.uint8)
    strict = detect(FakeModel(), image, threshold=0.35, tta=False)
    loose = detect(FakeModel(), image, threshold=0.25, tta=False)
    assert [d["label"] for d in strict] == ["person"]  # 0.30 for person, 0.40 for hat and vest
    assert sorted(d["label"] for d in loose) == ["hard hat", "person", "safety vest"]


def test_report_routes_serve_files_or_a_clear_error():
    import json
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from demo import make_handler

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(None, None))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/report/body") as response:
            assert b"STAR summary" in response.read()
        with urllib.request.urlopen(base + "/report/data") as response:
            assert "sections" in json.loads(response.read())
        with urllib.request.urlopen(base + "/report.pdf") as response:
            assert response.read(5) == b"%PDF-"
            assert "attachment" in response.headers["Content-Disposition"]
        with urllib.request.urlopen(base + "/report/quick.pdf") as response:
            assert response.read(5) == b"%PDF-"
            assert "Quick_Sheet" in response.headers["Content-Disposition"]
    finally:
        server.shutdown()
