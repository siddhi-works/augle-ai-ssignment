"""The cut-off study of the photo detector: counting and the side that near ties go to."""
from analysis.photo_cutoffs import at, choose, outcomes


def test_each_label_counts_once_and_unknown_areas_do_not_count():
    coco = {"annotations": [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
                            {"image_id": 1, "category_id": 1, "bbox": [50, 50, 10, 10], "ignore": 1},
                            {"image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10]}]}
    found = [{"image_id": 1, "category_id": 1, "bbox": b, "score": s} for b, s in
             (([0, 0, 10, 10], 0.9), ([1, 0, 10, 10], 0.8), ([50, 50, 10, 10], 0.7), ([80, 80, 5, 5], 0.6))]
    rows, count = outcomes(coco, found, 1, {1})
    assert rows == [(0.9, True), (0.8, False), (0.6, False)] and count == 1
    assert at(rows, count, 0.85, 2.0) == {"precision": 1.0, "recall": 1.0, "F": 1.0}
    assert outcomes(coco, [], 1, {1, 2}) == ([], 2) and at([], 2, 0.5, 2.0)["F"] == 0


def test_near_ties_hide_fewer_violations():
    means = {0.2: 0.798, 0.3: 0.80, 0.4: 0.796, 0.5: 0.6}
    assert choose(means, "person") == 0.2 and choose(means, "hard hat") == 0.4
