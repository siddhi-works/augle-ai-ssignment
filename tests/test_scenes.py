"""Scene grouping and the capped sampling of repeated scenes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "analysis")]
import scene_manifest as sm  # noqa: E402
from train import mix_weights  # noqa: E402

SHARES = {"a": 0.4, "b": 0.6}


def photos(dataset, *sizes):
    return [{"dataset": dataset, "scene": k} for k, n in enumerate(sizes) for _ in range(n)]


def test_a_cap_limits_the_large_scene_and_keeps_the_dataset_shares():
    images = photos("a", 100, 1, 1, 8) + photos("b", 5, 5)
    weights = mix_weights(images, SHARES, 10)
    assert abs(weights.sum() - 1) < 1e-12
    assert abs(weights[:110].sum() - 0.4) < 1e-12  # the share of the dataset stays
    assert abs(weights[:100].sum() - 0.4 * 10 / 20) < 1e-12  # 100 photos count as 10 of 10 + 1 + 1 + 8
    assert np.allclose(weights[:100], weights[0])  # spread evenly over the scene
    assert np.allclose(weights[110:], 0.6 / 10)  # scenes under the cap: every photo the same


def test_no_cap_is_the_old_sampler_and_a_high_cap_changes_nothing():
    images = photos("a", 7, 3) + photos("b", 4)
    old = np.array([0.4 / 10] * 10 + [0.6 / 4] * 4)
    assert np.array_equal(mix_weights([{"dataset": i["dataset"]} for i in images], SHARES), old)
    assert np.allclose(mix_weights(images, SHARES, 100), old)


def test_a_cap_needs_a_scene_for_every_photo():
    with pytest.raises(ValueError):
        mix_weights([{"dataset": "a"}, {"dataset": "b", "scene": 1}], SHARES, 10)


def test_a_scene_number_used_by_two_datasets_is_two_scenes():
    weights = mix_weights(photos("a", 20) + photos("b", 20), SHARES, 10)
    assert np.allclose(weights[:20], 0.4 / 20) and np.allclose(weights[20:], 0.6 / 20)


def test_turned_and_mirrored_copies_are_the_same_picture():
    rng = np.random.default_rng(0)
    one, other = rng.integers(0, 255, (2, 32, 32), dtype=np.uint8)
    small = np.stack([one, np.rot90(one, 3), one[:, ::-1], np.rot90(one[:, ::-1]), other])
    same = sm.same_picture(small, [0], list(range(5)))[0]
    assert (same[:4] > 0.999).all() and same[4] < 0.5


def test_originals_and_groups():
    sources = {"x1": "a_jpg.rf.111.jpg", "x2": "a_jpg.rf.222.jpg", "x3": "b.jpg"}
    assert sm.original_of("x1", sources) == sm.original_of("x2", sources) != sm.original_of("x3", sources)
    assert sm.joined(5, [(3, 4), (0, 3)]) == [0, 1, 2, 0, 0]


def test_a_group_does_not_grow_through_a_chain_of_pairs():
    table = np.eye(6)
    for a, b, v in ((0, 1, .9), (0, 2, .9), (1, 2, .9), (3, 4, .9), (2, 3, .8)):  # 2 and 3 look alike, the rest of their groups does not
        table[a, b] = table[b, a] = v
    g = sm.grouped(table)
    assert g[0] == g[1] == g[2] != g[3] == g[4] != g[5] != g[0]


def test_a_large_group_needs_a_verdict_and_plain_backgrounds_are_not_a_place():
    link = {"scene": {"a": "a", "a copy": "a", "b": "a", "c": "c", "d": "c", "e": "e"},
            "copy": {"a": "a", "a copy": "a", "b": "b", "c": "c", "d": "d", "e": "e"},
            "groups over the cap": {"a": ["a", "b"], "c": ["c", "d"]}}
    scene = sm.places(link, {"places": {"roof": ["b"]}, "not one place": ["c"]})
    assert scene == {"a": "roof", "a copy": "roof", "b": "roof", "c": "c", "d": "d", "e": "e"}
    with pytest.raises(SystemExit):
        sm.places(link, {"places": {"roof": ["b"]}, "not one place": []})


def test_no_other_copy_takes_the_place_of_a_photo_that_is_left_out():
    copies = {"a.jpg": "x", "a2.jpg": "x", "b.jpg": "y"}
    assert sm.with_copies({"a.jpg": "copy of a test photo"}, copies) == {"a.jpg": "copy of a test photo", "a2.jpg": "copy of a test photo"}


def test_known_test_pictures_are_not_trained_on():
    """Black bars hid these copies from the first version of the split."""
    split = json.loads((Path(sm.__file__).parents[1] / sm.MANIFEST).read_text(encoding="utf-8"))
    left_out, stand_ins = split["training photos left out"], split["copies left out (copy: kept photo)"].values()
    for name in ("sh17_train_01076.jpg", "chv_train_00084.jpg", "chv_train_01061.jpg"):
        assert name in left_out and name not in stand_ins
    assert {"ath_valid_a00152.jpeg", "ath_valid_a00101.jpg"} <= set(split["valid"])
