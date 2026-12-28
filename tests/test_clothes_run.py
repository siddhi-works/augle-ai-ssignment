"""The two runs of D103 differ only in how often the photos with jackets and uniforms are drawn."""
import pytest

from experiments.clothes import MIX, as_own_set, commands
from train import mix_weights, parse_mix


def test_photos_become_a_set_of_their_own():
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "dataset": "chv"}, {"id": 2, "file_name": "b.jpg", "dataset": "chv"}], "annotations": []}
    assert [i["dataset"] for i in as_own_set(coco, {"b.jpg"})["images"]] == ["chv", "clothes"]
    assert coco["images"][1]["dataset"] == "chv"
    with pytest.raises(ValueError):
        as_own_set(coco, {"c.jpg"})


def test_only_labels_and_mix_differ():
    a, b = (commands(n, "w", 26, False)[0] for n in MIX)
    assert {x for x, y in zip(a, b) if x != y} == {"data_v6/annotations.json", "runs_clothes_checked", MIX["checked"]}
    assert all(abs(sum(parse_mix(m).values()) - 1) < 1e-9 for m in MIX.values())


def test_shares():
    images = [{"dataset": d} for d in ("atharion", "chv", "sh17", "hfppe", "clothes", "clothes")]
    assert mix_weights(images, parse_mix(MIX["often"]))[-2:].sum() == pytest.approx(0.15)
