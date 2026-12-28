"""The one-time final test: scores, scenes and boxes, without opening the holdout."""
import pytest
import torch

from analysis.final_holdout import back_to_photo, joined, names_checked, one_box_each, score


def test_a_better_model_is_shown_and_photos_of_a_scene_stay_together():
    images = [{"id": k, "scene": f"s{k // 2}"} for k in range(12)]
    truth = [{"image_id": k, "category_id": c, "bbox": [10, 10 * c, 20, 8]} for k in range(12) for c in (1, 2, 3)]
    good = [{**a, "score": 0.9} for a in truth]
    poor = [a for a in good if a["image_id"] % 3 or a["category_id"] != 2]
    report = score({"images": images, "annotations": truth}, {"poor": poor, "good": good}, [("good", "poor")])
    assert report["scenes"] == 6 and report["models"]["good"]["mAP50"] == 1.0
    assert report["models"]["poor"]["per item"]["person"] == 1.0 and report["models"]["poor"]["per item"]["hard hat"] < 0.75
    difference, low, high = report["differences"]["good minus poor, 95% interval"]
    assert 0 < low <= difference <= high


def test_boxes_return_to_the_pixels_of_the_photo():
    info = {"width": 1000, "height": 500}  # at 512: scaled by 0.512, 128 px of padding above
    box = torch.tensor([[0.512 * 100, 0.512 * 50 + 128, 0.512 * 300, 0.512 * 250 + 128]])
    assert torch.allclose(torch.tensor(back_to_photo(box, info, 512)), torch.tensor([[100.0, 50.0, 200.0, 200.0]]), atol=0.01)


def test_joined_boxes_need_both_models_for_a_full_score():
    a = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.8}]
    b = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.6}, {"image_id": 1, "category_id": 1, "bbox": [50, 0, 10, 10], "score": 0.6}]
    rows = sorted(joined([a, b]), key=lambda r: -r["score"])
    assert [round(r["score"], 3) for r in rows] == [0.7, 0.3]


def test_workers_are_counted_until_the_false_boxes_run_out():
    from analysis.workers_found import at_false, outcomes
    coco = {"images": [{"id": 1, "height": 100}], "annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 50]}, {"image_id": 1, "category_id": 1, "bbox": [50, 0, 5, 10]}]}
    found = [{"image_id": 1, "category_id": 1, "bbox": b, "score": s} for b, s in (([0, 0, 10, 50], 0.9), ([1, 0, 10, 50], 0.8), ([80, 0, 5, 5], 0.7), ([50, 0, 5, 10], 0.6))]
    rows, people = outcomes(coco, found)
    assert [r[1] for r in rows] == [0.5, None, None, 0.1] and people == [0.5, 0.1]  # the second box on a worker is false
    assert at_false(rows, 1) == {"found": 1, "small": 0, "score": 0.8} and at_false(rows, 2) == {"found": 2, "small": 1, "score": 0.6}


def test_boxes_are_scored_as_the_app_shows_them():
    from analysis.pass_marks import shown
    vest, jacket = ({"image_id": 1, "category_id": c, "bbox": [0, 0, 10, 10], "score": s} for c, s in ((3, 0.6), (4, 0.7)))
    assert [r["category_id"] for r in shown([vest, jacket])] == [4]
    assert len(shown([vest, {**jacket, "score": 0.5}])) == len(shown([vest, {**jacket, "image_id": 2}])) == 2
    assert {r["category_id"]: r["score"] for r in joined([[vest], [vest, jacket]])} == {3: 0.6, 4: 0.7}  # only one detector knows jackets


def test_a_misspelt_name_stops_the_final_test_before_any_model_runs(tmp_path):
    a, b = f"a={tmp_path}", f"b={tmp_path}"
    assert names_checked([a, b], ["a", "b"], ["pair=a+b"], ["pair:a"])[1:] == ({"pair": ["a", "b"]}, [("pair", "a")])
    for wrong in (([a, b], ["a", "B"], ["pair=a+b"], ["pair:a"]), ([a, b], ["a", "b"], ["pair=a+c"], ["pair:a"]), ([a, b], ["a", "b"], ["pair=a+b"], ["pear:a"]),
                  ([a, b], ["a"], ["pair=a+b"], ["pair:a"]), ([a, "b=nowhere"], [], [], ["a:b"])):
        with pytest.raises(ValueError):
            names_checked(*wrong)


def test_double_boxes_are_removed_per_photo():
    rows = [{"image_id": i, "category_id": 1, "bbox": [0, 0, 10, 10], "score": s} for i, s in ((1, 0.9), (1, 0.8), (2, 0.7))]
    assert [r["score"] for r in one_box_each(rows)] == [0.9, 0.7]
