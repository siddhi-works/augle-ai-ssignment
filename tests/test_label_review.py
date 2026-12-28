"""The review page shows no model answers and loses no answer; corrected labels never touch the originals."""
import json
import random
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
import corrected_eval  # noqa: E402
import label_check as lc  # noqa: E402
import missed_workers as mw  # noqa: E402
import review_tool as rt  # noqa: E402

QUESTION = {"id": "a.jpg|0|hat", "kind": "worn", "photo": "a.jpg", "boxes": [[0, 0, 5, 9]], "others": [], "text": "?", "help": ""}


def post(base, body, kind="application/json"):
    request = urllib.request.Request(base + "/answer", data=json.dumps(body).encode(), headers={"Content-Type": kind})
    try:
        return urllib.request.urlopen(request, timeout=10).status
    except urllib.error.HTTPError as error:
        return error.code


def test_answers_are_saved_at_once_and_survive_a_restart(tmp_path):
    path = tmp_path / "answers.json"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), rt.make_handler([QUESTION], rt.Answers(path)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert post(base, {"id": QUESTION["id"], "answer": "no"}) == 200
        assert json.loads(path.read_text()) == {QUESTION["id"]: "no"}
        assert post(base, {"id": QUESTION["id"], "answer": "maybe"}) == 400
        assert post(base, {"id": "other", "answer": "yes"}) == 400
        assert post(base, {"id": QUESTION["id"], "answer": "yes"}, "text/plain") == 400
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/photo/..%2F..%2F.env", timeout=10)
    finally:
        httpd.shutdown()
    assert rt.Answers(path).data == {QUESTION["id"]: "no"}


def test_the_page_gets_no_model_answers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for folder in ("outputs", "data/images"):
        Path(folder).mkdir(parents=True)
    rt.QUESTIONS.write_text("set,photo,worker,item,worker box x1 y1 x2 y2,why,answer at 384,answer at 512,worn?\n"
                            'own31_hand,a.jpg,0,hat,"[0, 0, 5, 9]",a size saw an item that is not labelled,SECRET1,SECRET2,\n'
                            'atharion_valid,b.jpg,0,hat,"[0, 0, 5, 9]",x,yes,no,\n')
    rt.CORRECTIONS.write_text('{"open_questions": []}')
    Path("data/val_gold.json").write_text(json.dumps({"images": [{"id": 1, "file_name": "a.jpg"}], "categories": [{"id": 1, "name": "person"}],
                                                      "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 9]},
                                                                      {"id": 2, "image_id": 1, "category_id": 1, "bbox": [6, 0, 5, 9]}]}))
    questions = rt.load_questions()
    assert len(questions) == 1 and questions[0]["others"] == [[6, 0, 11, 9]]
    assert not any(word in json.dumps(questions) for word in ("SECRET", "size saw", "384", "512"))


def coco():
    return {"images": [{"id": 1, "file_name": "a.jpg"}], "categories": [{"id": 1, "name": "person"}],
            "annotations": [{"id": 7, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 9]}, {"id": 8, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 8]}]}


def test_only_the_listed_label_is_removed_and_a_changed_one_stops():
    change = {"remove": 8, "photo": "a.jpg", "label": "person", "bbox": [0, 0, 5, 8]}
    original = coco()
    assert [a["id"] for a in corrected_eval.corrected(original, [change])["annotations"]] == [7]
    assert original == coco()
    with pytest.raises(SystemExit, match="not the one"):
        corrected_eval.corrected(original, [{**change, "bbox": [0, 0, 5, 7]}])


def test_the_corrections_fit_the_tracked_labels():
    record = json.loads((ROOT / corrected_eval.CORRECTIONS).read_text(encoding="utf-8"))
    data = json.loads((ROOT / "data/val_gold.json").read_text(encoding="utf-8"))
    changes = [c for c in record["changes"] if c["set"] == "own31_hand"]
    assert len(data["annotations"]) - len(corrected_eval.corrected(data, changes)["annotations"]) == len(changes) == 25


def test_each_reason_for_a_missed_worker():
    me, far = [0, 0, 100, 200], [500, 0, 600, 200]
    good, half = [0, 0, 100, 190], [10, 0, 90, 90]
    why = lambda shown, raw: mw.reason(0, [me, far], shown, raw, 0.3)[0]
    assert why([(0.9, good)], [(0.9, good)]) == "matched to another worker"
    assert why([], [(0.5, good)]) == "suppressed"
    assert why([(0.5, half)], [(0.5, half), (0.2, good)]) == "wrong box"
    assert why([], [(0.2, good)]) == "low confidence"
    assert why([], [(0.2, half), (0.05, good)]) == "weak and wrong box"
    assert why([], [(0.05, good), (0.9, far)]) == "almost no response"


def fake_photos():
    label = lambda k, name: {"id": k, "name": name, "box": [0, 0, 5, 9], "ignore": False}
    return [({"file_name": f"{s}{k}.jpg", "dataset": s, "width": 100, "height": 100}, [label(f"{s}{k}{n}", n) for n in lc.NAMES.values()])
            for s in lc.SOURCES for k in range(80)]


def test_every_round_is_balanced_and_no_question_comes_twice():
    questions, sizes = lc.draw_sample(fake_photos(), random.Random(1))
    assert len({q["id"] for q in questions}) == len(questions) == lc.ROUNDS * 57 and sizes["chv/person"] == 80
    for r in range(1, lc.ROUNDS + 1):
        part = [q for q in questions if q["round"] == r]
        cells = [(q["dataset"], q["class"]) for q in part if q["kind"] == "box"]
        assert all(cells.count(c) == lc.PER_ROUND for c in cells) and len(set(cells)) == 9
        assert [q["round"] for q in questions[(r - 1) * 57:r * 57]] == [r] * 57


def test_hints_find_doubles_and_a_hat_on_nobody():
    label = lambda k, name, box: {"id": k, "name": name, "box": box, "ignore": False}
    found = lc.suspicious({"dataset": "chv", "width": 400, "height": 400}, [
        label(1, "person", [0, 0, 100, 300]), label(2, "person", [2, 0, 100, 300]), label(3, "hard hat", [30, 0, 70, 40]), label(4, "hard hat", [300, 0, 340, 40])])
    assert [(why, a["id"]) for why, a in found] == [("two boxes, nearly the same place", 2), ("hard hat on no labelled person", 4)]


def test_jackets_are_not_vests_and_unsure_counts_neither_way():
    questions = [{"id": str(k), "kind": "box", "dataset": "chv", "class": "safety vest"} for k in range(5)] + [{"id": "p", "kind": "missing", "dataset": "chv"}]
    answers = {"0": "right", "1": "bad fit", "2": "jacket", "3": "cannot tell", "p": "person"}
    result = lc.summary({"questions": questions, "population": {"chv/safety vest": 9}}, answers)
    row = result["boxes"]["chv/safety vest"]
    assert (row["judged"], row["wrong"], result["answered"]) == (3, 2, 5) and result["missing"]["chv"]["wrong"] == 1
    assert lc.wilson(0, 0) == (0.0, 1.0) and lc.wilson(0, 50)[1] < 0.08


def test_the_screen_follows_the_limits_settled_beforehand():
    verdict = lambda wrong, judged: lc.screen(wrong, judged, 0)["verdict"]
    assert [verdict(k, 60) for k in (0, 1, 2, 6, 7)] == ["lower priority"] * 2 + ["unresolved"] * 2 + ["investigate"]
    assert [verdict(k, 150) for k in (7, 8, 12, 13)] == ["lower priority", "unresolved", "unresolved", "investigate"]
    assert lc.screen(6, 60, 2)["could change with the unsure ones"] and not lc.screen(20, 60, 2)["could change with the unsure ones"]


def test_results_are_not_read_between_the_two_looks(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "ANSWERS", tmp_path / "answers.json")
    monkeypatch.setattr(lc, "SAMPLE", tmp_path / "sample.json")
    lc.SAMPLE.write_text(json.dumps({"questions": [{"id": str(r), "round": r, "kind": "missing", "dataset": "chv"} for r in range(1, 11)], "population": {}}))
    with pytest.raises(SystemExit, match="no answers yet"):
        lc.report()
    lc.ANSWERS.write_text(json.dumps({"1": "complete", "2": "complete"}))
    with pytest.raises(SystemExit, match="after round 4"):
        lc.report()


def test_every_answer_has_its_own_key():
    for choices in rt.CHOICES.values():
        assert len({key for _, key, _ in choices}) == len(choices)


def test_a_ready_list_can_leave_out_a_button():
    names = lambda q: [c[0] for c in rt.choices(q)]
    assert "duplicate" in names({"kind": "vest box"})
    assert names({"kind": "vest box", "without": ["duplicate"]}) == ["right", "jacket", "wrong", "bad fit", "cannot tell"]
