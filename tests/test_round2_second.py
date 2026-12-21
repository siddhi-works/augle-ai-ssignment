"""Round 2's second session: only a working teacher's labels may reach D2, only
files of this session count, and the first session's models stay as they are."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import qualify  # noqa: E402
import round2  # noqa: E402
from relabel import cutoffs, judged  # noqa: E402

CLASSES = ("person", "hard hat", "safety vest")
STEPS = ["T2", "R2", "Q2", "D2", "compare2"]


def option(cmd, flag):
    return cmd[cmd.index(flag) + 1]


@pytest.fixture
def session(tmp_path, monkeypatch):
    """A project folder with stand-in files; every command is recorded instead of run."""
    monkeypatch.chdir(tmp_path)
    for name in ("data_mix/annotations.json", "data_mix/val_files.json", "teacher.py", *round2.FIXED):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text(name)
    monkeypatch.setattr(round2, "FIXED", {name: qualify.sha(name) for name in round2.FIXED})
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    calls, problems = [], []

    def fake_run(cmd, log, env=None, tag="", stop_at=None):
        calls.append(cmd)
        script = Path(cmd[1]).name
        if script == "teacher.py" and cmd[2] == "train":
            made = [Path(option(cmd, "--out")) / "best/model.safetensors"]
        elif script == "teacher.py":
            made = [Path(option(cmd, "--out")) / f"teacher_{name}.json" for name in round2.TEACHER_SETS]
        elif script == "relabel.py":
            made = [Path(option(cmd, "--apply-out")) / "annotations.json", Path(option(cmd, "--apply-out")) / "val_files.json",
                    Path(option(cmd, "--out")) / "own.json", Path(option(cmd, "--report"))]
        else:
            made = [Path(option(cmd, "--out")) / "best.pt" if script == "train.py" else Path(option(cmd, "--out"))]
        for path in made:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{path} {len(calls)}")

    def fake_check(teacher_folder, labels_folder, relabel_report, mixed_folder, out_folder, report_file):
        Path(out_folder).mkdir(parents=True)
        for path in (f"{out_folder}/annotations.json", f"{out_folder}/val_files.json", report_file):
            Path(path).write_text("qualified")
        verdict = {"use": not problems, "use teacher-only boxes": False, "blockers": list(problems), "warnings": []}
        return dict.fromkeys(CLASSES, verdict)

    def go(*args):
        calls.clear()
        monkeypatch.setattr(sys, "argv", ["round2.py", *args])
        try:
            round2.main()
        except SystemExit as end:
            return end.code
        return 0

    monkeypatch.setattr(round2, "run", fake_run)
    monkeypatch.setattr(round2.qualify, "check", fake_check)
    go.calls, go.problems = calls, problems
    go.scripts = lambda: [Path(c[1]).name for c in calls]
    go.results = lambda: json.loads(Path("outputs/round2_d2_steps.json").read_text())
    return go


def test_a_qualified_teacher_leads_to_d2_and_the_old_models_stay(session):
    before = {name: Path(name).read_bytes() for name in round2.FIXED}
    assert session(*STEPS) == 0
    assert session.scripts() == ["teacher.py", "teacher.py", "relabel.py", "train.py"] + ["compare_models.py"] * 3 + ["false_hats.py"]
    assert {name: Path(name).read_bytes() for name in round2.FIXED} == before
    assert Path("runs_D2/best.pt").exists() and Path("round2_d2_results.zip").exists()
    assert not Path("runs_teacher").exists() and not Path("outputs/teacher").exists()  # the broken teacher's folders
    counted = session.calls[-1]
    assert {"runs_A/best.pt", "runs_D/best.pt", "runs_D2/best.pt", "outputs/teacher2/teacher_{set}.json"} <= set(counted)


def test_d2_differs_from_d_only_in_labels_output_and_copy_paste(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    commands = {}
    monkeypatch.setattr(round2, "run", lambda cmd, log, **options: commands.update({name: cmd}))
    for name in ("D", "D2"):
        path = Path(round2.Paths(False).data[name])
        path.parent.mkdir()
        path.write_text("{}")
        round2.student(name, round2.Paths(False), quick=False)
    settings = {name: dict(zip(cmd[2::2], cmd[3::2])) for name, cmd in commands.items()}
    changed = {k: (settings["D"].get(k), v) for k, v in settings["D2"].items() if settings["D"].get(k) != v}
    assert settings["D"].keys() == settings["D2"].keys()
    assert changed == {"--annotations": ("data_mix_relabel/annotations.json", "data_mix_qualified2/annotations.json"),
                       "--out": ("runs_D", "runs_D2"), "--copy-paste": ("0.5", "0.0")}
    assert settings["D2"]["--init"] == "runs/best.pt" and settings["D2"]["--seed"] == "42"


def test_labels_that_do_not_qualify_never_reach_d2(session):
    session.problems.append("0 confirmed training labels")
    assert session(*STEPS) == 0  # an honest stop, not a crash
    assert "train.py" not in session.scripts() and not Path("runs_D2").exists()
    results = session.results()
    assert results["Q2"].startswith("NOT QUALIFIED: neither hard hats nor vests") and results["D2"].startswith("not started")
    assert [c[2:4] for c in session.calls if "compare_models.py" in c[1]] == [["runs_D/best.pt", "outputs/teacher2/teacher_{set}.json"]]
    assert session("D2") == 1 and session.calls == []  # asking for D2 alone does not get around it


@pytest.mark.parametrize("path", ["outputs/teacher2/teacher_own_all.json", "data_mix_relabel2/annotations.json",
                                  "data_mix_qualified2/annotations.json", "outputs/round2_d2_qualification.json", "teacher.py"])
def test_a_changed_or_missing_file_blocks_d2(session, path):
    assert session("T2", "R2", "Q2") == 0
    Path(path).write_text("something older")
    assert session("D2") == 1 and session.calls == []
    Path(path).unlink()
    assert session("D2") == 1 and session.calls == []


def test_files_of_an_earlier_try_are_kept_apart(session, monkeypatch):
    Path("outputs/teacher2").mkdir(parents=True)
    Path("outputs/teacher2/teacher_own_all.json").write_text("stale")
    assert session("R2") == 1 and session.calls == []  # predictions no step here wrote
    assert session(*STEPS) == 0
    assert Path("outputs/teacher2.old1/teacher_own_all.json").read_text() == "stale"

    def broken(cmd, log, **options):
        raise SystemExit("failed, see nothing.log")
    monkeypatch.setattr(round2, "run", broken)
    assert session("T2") == 1
    assert session("D2") == 1  # a new failed teacher also cancels the old teacher's approval


def test_wrong_start_weights_stop_the_session_before_any_training(session):
    Path("runs/best.pt").write_text("another model")
    assert "not the model of the first session" in session(*STEPS)
    assert session.calls == []


def test_a_finished_model_is_not_trained_over(session):
    Path("data_ext").mkdir()
    Path("data_ext/annotations.json").write_text("{}")
    assert session("A") == 1 and session.calls == []
    assert Path("runs_A/best.pt").read_text() == "runs_A/best.pt"


def test_quick_writes_only_in_its_own_folder_and_approves_nothing(session):
    session.problems.append("0 confirmed training labels")
    before = {p for p in Path(".").rglob("*") if p.is_file()}
    assert session("--quick", *STEPS) == 0
    assert "train.py" in session.scripts()  # --quick tries every step, whatever the labels are like
    new = {p for p in Path(".").rglob("*") if p.is_file()} - before
    assert new and all(p.parts[0] == "quick" for p in new)
    assert session("D2") == 1 and session.calls == []


# ------------------------------------------------------------------ the rules
def facts(**changes):
    """What decide() reads for a healthy teacher; `changes` replaces numbers of the hard hat."""
    level = {"boxes": 200, "right": 170, "precision": 0.85, "recall": 0.6}
    quality = {n: {f"score >= {s}": dict(level) for s in (0.2, 0.3, 0.5)} for n in CLASSES}
    counts = {n: {"confirmed": 500, "teacher added": 40, "ignored (DINO only)": 500, "ignored (teacher unsure)": 9,
                  "accepted": 540, "accepted without an area": 0, "photos with an accepted box": 300} for n in CLASSES}
    dino = {n: {"labels": a, "right": b} for n, a, b in zip(CLASSES, (154, 83, 58), (151, 60, 43))}  # the real ones
    confirmed = {n: {"labels": 40, "right": 38} for n in CLASSES}
    added = {n: {"labels": 12, "right": 11} for n in CLASSES}
    parts = {"quality": quality["hard hat"]["score >= 0.5"], "counts": counts["hard hat"],
             "confirmed": confirmed["hard hat"], "added": added["hard hat"]}
    for part, change in changes.items():
        parts[part].update(change)
    return quality, counts, dino, confirmed, added


def hat(**changes):
    decision = qualify.decide(*facts(**changes))
    assert decision["person"]["use"] and decision["safety vest"]["use"]  # another class's trouble stays there
    return decision["hard hat"]


def test_a_healthy_teacher_passes_without_remarks():
    for verdict in qualify.decide(*facts()).values():
        assert verdict == {"use": True, "use teacher-only boxes": True, "blockers": [], "warnings": []}


@pytest.mark.parametrize("changes", [
    {"counts": {"confirmed": 99}},                    # too few to train on
    {"counts": {"accepted without an area": 1}},      # broken geometry
    {"confirmed": {"labels": 9, "right": 9}},         # too few to judge
    {"confirmed": {"labels": 40, "right": 34}},       # 85.0%: more than half of DINO's mistakes are left (86.1% needed)
    {"confirmed": {"labels": 10, "right": 9}},        # 90%, but a lucky pick of DINO boxes gives that too
    {"confirmed": {"labels": 83, "right": 60}},       # confirms whatever DINO drew
])
def test_each_blocker_stops_only_its_own_class(changes):
    verdict = hat(**changes)
    assert not verdict["use"] and not verdict["use teacher-only boxes"] and len(verdict["blockers"]) >= 1


@pytest.mark.parametrize("changes", [
    {"counts": {"confirmed": 100}}, {"confirmed": {"labels": 40, "right": 35}},  # exactly enough
    {"quality": {"boxes": 200, "precision": 0.44}},  # often wrong alone, right where DINO agrees
    {"quality": {"boxes": 29}}])
def test_borderline_and_warnings_do_not_stop_a_class(changes):
    assert hat(**changes)["use"]


def test_teacher_only_boxes_are_judged_apart_from_confirmed_ones():
    verdict = hat(added={"labels": 19, "right": 7})  # measured on the old teacher's boxes
    assert verdict["use"] and not verdict["use teacher-only boxes"] and "left out" in verdict["warnings"][0]
    assert hat(added={"labels": 0, "right": 0})["use teacher-only boxes"]


def test_d2_needs_equipment_and_unused_classes_become_dont_know():
    use = lambda *names: {n: {"use": n in names, "use teacher-only boxes": n == "person"} for n in CLASSES}
    assert qualify.ready(use("hard hat")) and qualify.ready(use("safety vest", "person")) and not qualify.ready(use("person"))
    boxes = [(1, 1, "both"), (1, 2, "both"), (1, 3, "both"), (1, 1, "teacher"), (1, 3, "teacher"), (2, 2, None)]
    mixed = {"images": [{"id": 1, "dataset": "own"}, {"id": 2, "dataset": "chv"}],
             "annotations": [{"image_id": i, "category_id": c, **({"source": s} if s else {})} for i, c, s in boxes]}
    kept = [not a.get("ignore") for a in qualify.keep_qualified(mixed, use("person", "safety vest"))["annotations"]]
    assert kept == [True, False, True, True, False, True]  # the public photo keeps its hat


def simulated(teacher, seed=0):
    """493 photos (31 of them checked) with one person, hat and vest each; DINO's hats and vests are
    about 73% right. `teacher(rng, is_real)` gives its score for a box; the whole relabel path runs."""
    import random
    from relabel import agreement, from_source, relabel
    rng, spots = random.Random(seed), {1: 0, 2: 100, 3: 200}
    images = [{"id": k, "file_name": f"{k}.jpg"} for k in range(493)]
    truth, dino, found = [], [], []
    for image in images:
        for cid, x in spots.items():
            for place, real in ((0, True), (40, False)):  # a real object, and a thing that looks like one
                box = {"image_id": image["id"], "category_id": cid, "bbox": [x + place, 0, 30, 30]}
                if real:
                    truth.append(box)
                if rng.random() < (0.85 if real else 0.02 if cid == 1 else 0.31):
                    dino.append(box)
                found.append({**box, "score": teacher(rng, cid, real)})
    pack = lambda annotations: {"images": images, "annotations": annotations, "categories": []}
    checked = lambda coco: {**coco, "images": images[:31], "annotations": [a for a in coco["annotations"] if a["image_id"] < 31]}
    new, _ = relabel(pack(dino), found, cutoffs(pack(truth), found))
    gold = checked(pack(truth))
    return qualify.decide(qualify.teacher_quality(pack(truth), found), qualify.label_counts(new), agreement(checked(pack(dino)), gold),
                          agreement(checked(from_source(new, "both")), gold), agreement(checked(from_source(new, "teacher")), gold))


def healthy(rng, cid, real):
    return rng.betavariate(8, 4) if real else rng.betavariate(2, 8)


def used(decision):
    return [name for name in CLASSES if decision[name]["use"]]


def test_simulated_teachers_get_the_right_verdict():
    assert used(simulated(healthy)) == list(CLASSES)
    assert used(simulated(lambda rng, cid, real: healthy(rng, cid, real) * 0.17)) == []  # the first teacher's score range
    assert used(simulated(lambda rng, cid, real: 0.95)) == ["person"]  # confirms everything: DINO's labels again
    no_vests = simulated(lambda rng, cid, real: healthy(rng, cid, real) * (0.2 if cid == 3 else 1))
    assert used(no_vests) == ["person", "hard hat"] and qualify.ready(no_vests)
    only_people = simulated(lambda rng, cid, real: healthy(rng, cid, real) * (1 if cid == 1 else 0.2))
    assert used(only_people) == ["person"] and not qualify.ready(only_people)


def photos(boxes, step=40):
    """One photo; box k of class hard hat sits at its own place. `boxes` lists the ignore flags."""
    return {"images": [{"id": 1, "file_name": "a.jpg"}], "annotations": [
        {"image_id": 1, "category_id": 2, "bbox": [k * step, 0, 20, 20], "ignore": flag} for k, flag in enumerate(boxes)]}


def test_dont_know_areas_never_count_as_confirmed():
    truth = photos([0] * 26 + [1] * 4)
    found = [{"image_id": 1, "category_id": 2, "bbox": a["bbox"], "score": 0.9} for a in truth["annotations"]]
    assert len(judged(truth, found, 2)) == 26
    assert cutoffs(truth, found)[2] is None  # 26 judged boxes are not 30
    assert cutoffs(photos([0] * 30), found)[2]["boxes"] == 30
    quality = qualify.teacher_quality(truth, found)["hard hat"]
    assert quality["labelled boxes"] == 26 and quality["score >= 0.5"] == {"boxes": 26, "right": 26, "precision": 1.0, "recall": 1.0}


def test_label_counts_separate_accepted_from_ignored():
    rows = [("both", 0, 5), ("dino", 1, 5), ("teacher", 0, 5), ("teacher", 1, 5), ("both", 0, 0)]
    labels = {"annotations": [{"image_id": k, "category_id": 3, "source": s, "ignore": i, "area": a} for k, (s, i, a) in enumerate(rows)]}
    row = qualify.label_counts(labels)["safety vest"]
    assert row == {"confirmed": 2, "teacher added": 1, "ignored (DINO only)": 1, "ignored (teacher unsure)": 1,
                   "accepted": 3, "accepted without an area": 1, "photos with an accepted box": 3}


def test_a_collapsed_teacher_stops_early_and_a_weak_one_does_not():
    from teacher import class_state, defect
    coco = {"images": [{"id": 1, "width": 100, "height": 100}], "categories": [{"id": k + 1, "name": n} for k, n in enumerate(CLASSES)],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [0, 0, 20, 20], "area": 400, "iscrowd": 0}]}
    seen = lambda score: class_state(coco, [{"image_id": 1, "category_id": 2, "bbox": [0, 0, 20, 20], "score": score}])
    assert seen(0.17)["hard hat"] == {"ap50": 1.0, "highest score": 0.17, "boxes >= 0.3": 0}
    assert defect(2, seen(0.17), 500, 0) is None  # too early to say
    assert "no hard hat" in defect(3, seen(0.17), 500, 0)
    assert defect(3, seen(0.45), 500, 3) is None  # below 0.6 alone is no reason
    assert "skipped" in defect(1, seen(0.45), 500, 251)
