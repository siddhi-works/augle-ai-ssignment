"""The cut-off study scores exactly the checkpoint it is given and never overwrites the round-1 study."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "analysis")]
import cutoff_study  # noqa: E402
from train import CenterDetector  # noqa: E402


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"model": CenterDetector(3).state_dict()}, path)
    return path


def test_right_hash_loads(checkpoint):
    model, digest = cutoff_study.load_checkpoint(checkpoint, cutoff_study.sha256(checkpoint))
    assert digest == cutoff_study.sha256(checkpoint) and not model.training


def test_wrong_hash_stops(checkpoint):
    with pytest.raises(SystemExit, match="expected"):
        cutoff_study.load_checkpoint(checkpoint, "0" * 64)


def test_missing_file_stops(tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        cutoff_study.load_checkpoint(tmp_path / "nothing.pt")


def test_weights_are_required():
    with pytest.raises(SystemExit):
        cutoff_study.main([])


def detections(rows):
    boxes = torch.tensor([r[0] for r in rows], dtype=torch.float32).reshape(-1, 4)
    return boxes, torch.tensor([r[1] for r in rows]), torch.tensor([r[2] for r in rows])


def test_second_box_on_one_object_is_wrong():
    truth = [{"boxes": torch.tensor([[0.0, 0, 10, 20]]), "labels": torch.tensor([0])}]
    found = [detections([([0, 0, 10, 20], 0.9, 0), ([0, 0, 10, 18], 0.8, 0), ([0, 0, 10, 20], 0.9, 2)])]
    assert cutoff_study.count_at(truth, found, 0, 0.3) == (1, 1, 0)
    assert cutoff_study.count_at(truth, found, 0, 0.85) == (1, 0, 0)
    assert cutoff_study.count_at(truth, found, 0, 0.95) == (0, 0, 1)


def test_boxes_without_truth_are_wrong():
    truth = [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]
    found = [detections([([0, 0, 10, 20], 0.9, 0)])]
    assert cutoff_study.count_at(truth, found, 0, 0.3) == (0, 1, 0)


def test_default_output_is_named_after_the_hash(checkpoint, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir()
    final = tmp_path / "outputs" / "final_cutoff_study.json"
    final.write_text("{}")
    monkeypatch.setattr(cutoff_study, "write_atharion_valid", lambda: None)
    monkeypatch.setattr(cutoff_study, "study", lambda model, path: ({"person@0.3": [1, 1, 1, 1]}, {"mAP50": 1.0},
                                                                   {"file": path, "photos": 1}))
    digest = cutoff_study.sha256(checkpoint)
    cutoff_study.main(["--weights", str(checkpoint), "--sha256", digest])
    written = json.loads((tmp_path / "outputs" / f"cutoff_study_{digest[:12]}.json").read_text())
    assert written["about"]["sha256"] == digest and written["about"]["input_size"] == 512
    assert set(written["about"]["sets"]) == {"atharion_valid", "atharion_test", "own31_hand"}
    assert final.read_text() == "{}"
