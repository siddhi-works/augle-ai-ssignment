"""New data: reading parts of a ZIP, what each source may teach, and that nothing gets in unreviewed."""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_expansion as pe  # noqa: E402


def test_one_file_is_read_from_a_zip_by_its_parts():
    packed, files = io.BytesIO(), {"labels/a.txt": b"0 .5 .5 .1 .1\n" * 40, "images/a.jpg": bytes(range(256)) * 9}
    with zipfile.ZipFile(packed, "w") as z:
        for name, data in files.items():
            z.writestr(name, data, zipfile.ZIP_DEFLATED if name.endswith("txt") else zipfile.ZIP_STORED)
    raw = packed.getvalue()
    members = pe.zip_directory(lambda a, b: raw[a:b + 1], len(raw))
    for name, data in files.items():
        offset, size, _, crc = members[name]
        part = raw[offset:offset + size + 1000]
        assert pe.unpack(part, size, crc) == data
        with pytest.raises(ValueError):
            pe.unpack(part, size, crc ^ 1)


def test_crowded_frames_are_added_and_frames_without_people_are_not():
    listed = [{"image_path": "images/Video1_5.jpeg", "priority": "1", "review_focus": "rain"},
              {"image_path": "images/Video1_9.jpeg", "priority": "1", "review_focus": "rain"},
              {"image_path": "images/Video2_1.jpeg", "priority": "2", "review_focus": "x"}]
    people = {"Video1_5": 1, "Video1_9": 0, "Video2_1": 2, **{f"Video3_L_{k}": 4 for k in range(20)}}
    chosen = pe.choose_dresden(listed, people)
    assert chosen["Video1_5"] == "rain" and "Video1_9" not in chosen and "Video2_1" not in chosen
    assert sum(f.startswith("Video3") for f in chosen) == pe.PER_VIDEO
    assert pe.video_place("Video3_L_7") == pe.video_place("Video3_R_90") == "Video3"


def test_only_real_objects_become_boxes():
    labels = [["person", 0, 0, 50, 90], ["hardhat", 5, 0, 9, 9], ["hardhat_wrong", 20, 50, 9, 9], ["hardhat_wrong", 40, 50, 9, 9],
              ["no_hardhat", 20, 0, 9, 9], ["no_vest", 10, 20, 30, 30], ["vest", 10, 20, 30, 30], ["vest_wrong", 10, 60, 30, 20], ["gloves", 1, 1, 5, 5]]
    row = {"source": "simuletic", "labels": json.dumps(labels)}
    kinds = [k for k, _ in pe.boxes_for(row, ["carried", "unclear"], 100, 100)]
    assert kinds == ["hard hat", "hard hat", "ignore:hard hat"]  # its "vest" may be a jacket with strips
    row = {"source": "dresden", "labels": "0 .5 .5 .2 .4;1 .2 .5 .2 .4"}  # one recording uses class 1 for people
    assert [k for k, _ in pe.boxes_for(row, [], 100, 100)] == ["person", "person"]


@pytest.fixture
def small_plan(tmp_path, monkeypatch):
    rows = [{"source": "dresden", "file": f"Video{v}_{k}.jpeg", "place": f"Video{v}", "split": "train", "labels": "0 .5 .5 .4 .8"} for v in (1, 2) for k in (1, 2)]
    rows += [{"source": "simuletic", "file": "s.jpg", "place": "s", "split": "train", "labels": json.dumps([["person", 5, 5, 40, 50], ["hardhat_wrong", 8, 30, 9, 9]])},
             {"source": "open images", "file": "cap.jpg", "place": "cap", "split": "check", "labels": ""}]
    for name in ("PLAN", "REVIEW", "SCREEN", "OUT", "STORE"):
        monkeypatch.setattr(pe, name, tmp_path / name)
    with open(pe.PLAN, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, pe.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        pe.stored(r).parent.mkdir(parents=True, exist_ok=True)
        pe.stored(r).write_bytes(cv2.imencode(".jpg", np.full((64, 64, 3), 90, np.uint8))[1].tobytes())
    screened = {f"{r['source']}/{r['file']}": {"copy of": ["x.jpg"] if r["file"] == "Video1_2.jpeg" else [],
                                               "closest test photo": ["t.jpg", 0.2], "closest training photo": ["u.jpg", 0.2]} for r in rows}
    pe.SCREEN.write_text(json.dumps(screened))
    return rows


def test_nothing_gets_in_without_a_review_and_places_stay_on_one_side(small_plan, capsys):
    review = {"dresden": {"accept": ["Video1_1.jpeg", "Video1_2.jpeg", "Video2_1.jpeg"], "check places": ["Video2"]},
              "simuletic": {"accept": ["s.jpg"], "hats": {"s.jpg": ["carried"]}}, "open images": {"reject": {"cap.jpg": "a real hard hat"}}}
    pe.REVIEW.write_text(json.dumps(review))
    pe.build()
    text = capsys.readouterr().out
    assert "dresden: copy of a photo in use 1" in text and "dresden: not reviewed 1" in text and "open images: rejected 1" in text
    train, check = (json.loads((pe.OUT / f"exp_dresden_{s}.json").read_text()) for s in ("train", "check"))
    assert [i["scene"] for i in train["images"]] == ["Video1"] and [i["scene"] for i in check["images"]] == ["Video2"]
    assert not (pe.OUT / "exp_openimages_check.json").exists()
    review["simuletic"]["hats"] = {}
    pe.REVIEW.write_text(json.dumps(review))
    with pytest.raises(SystemExit):
        pe.build()


@pytest.mark.parametrize("close, check", (("closest test photo", []), ("closest training photo", ["Video1"])))
def test_a_look_alike_from_the_other_side_waits_for_a_look(small_plan, close, check):
    screened = json.loads(pe.SCREEN.read_text())
    screened["dresden/Video1_1.jpeg"][close] = ["other.jpg", 0.7]
    pe.SCREEN.write_text(json.dumps(screened))
    review = {"dresden": {"accept": ["Video1_1.jpeg"], "check places": check}}
    pe.REVIEW.write_text(json.dumps(review))
    with pytest.raises(SystemExit, match="other.jpg"):
        pe.build()
    review["dresden"]["different place"] = ["Video1_1.jpeg"]
    pe.REVIEW.write_text(json.dumps(review))
    pe.build()


def test_a_people_only_photo_beside_a_full_one_hides_only_its_own_hats_and_vests(small_plan, tmp_path):
    """A worker in a new photo may wear a vest that nobody labelled: that must not teach "no vest here"."""
    from dataset import CocoDetectionDataset
    pe.REVIEW.write_text(json.dumps({"dresden": {"accept": ["Video1_1.jpeg"]}, "simuletic": {"accept": ["s.jpg"], "hats": {"s.jpg": ["carried"]}}}))
    pe.build()
    people = CocoDetectionDataset(pe.OUT / "exp_dresden_train.json", pe.STORE / "out" / "images", size=64)[0][1]
    assert sorted(people["ignore_labels"].tolist()) == [1, 2] and people["labels"].tolist() == [0]
    hats = CocoDetectionDataset(pe.OUT / "exp_simuletic_train.json", pe.STORE / "out" / "images", size=64)[0][1]
    assert sorted(hats["ignore_labels"].tolist()) == [0, 2] and hats["labels"].tolist() == [1]  # a carried hat is a hat; people and vests are "don't know"
