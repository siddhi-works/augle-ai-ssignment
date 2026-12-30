"""The three label states: sure, doubtful, nothing seen."""
from analysis.teacher_labels import band, build, three_states

row = lambda box, score, kind=1: {"bbox": box, "score": score, "category_id": kind}
A, B, C, D = [0, 0, 100, 200], [300, 0, 100, 200], [0, 300, 60, 100], [300, 300, 60, 100]


def test_bands():
    assert [band(s) for s in (0.59, 0.6, 0.75, 0.8, 1.0)] == [None, 0.6, 0.7, 0.8, 0.8]


def test_states():
    teacher = [row(A, 0.9), row(B, 0.9), row(C, 0.65), row([600, 0, 50, 50], 0.1)]
    second = [row(A, 0.4), row(B, 0.2), row(C, 0.9), row(D, 0.6), row([600, 300, 50, 50], 0.4)]
    sure, doubtful = three_states(teacher, second, {0.7, 0.8})
    assert sure == [A]  # B is not confirmed, the band of C did not pass
    assert doubtful == [B, C, D]  # D: only the second detector is sure
    assert three_states(teacher, second, {0.6})[0] == [C]


def test_a_marked_helmet_without_a_sure_hat_is_doubtful():
    hat = [10, 0, 40, 30]
    assert three_states([row(hat, 0.9)], [row(hat, 0.9)], {0.8}, [[0, 0, 60, 80], [200, 0, 60, 80]]) == ([hat], [[200, 0, 60, 80]])


def photo(teacher, second, marks=()):
    return {"teacher": teacher, "second": second, "marks": marks, "info": {"width": 640, "height": 640, "author": "x"}}


COCO = {"categories": [], "images": [{"id": 1, "file_name": "old.jpg", "labeled": ["person"]}, {"id": 2, "file_name": "vague.jpg", "labeled": ["person"]},
                                      {"id": 3, "file_name": "hh_1.jpg", "labeled": ["hard hat", "safety vest"]}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": A}, {"id": 2, "image_id": 2, "category_id": 1, "bbox": A, "ignore": 1},
                        {"id": 3, "image_id": 3, "category_id": 2, "bbox": C}]}


def test_the_new_file():
    photos = {"hh_1.jpg": photo([row(A, 0.9)], [row(A, 0.9)]), "hh_2.jpg": photo([row(B, 0.4)], [])}
    new, count = build(COCO, photos, {1: {0.8}, 2: set()})
    images = {i["file_name"]: i for i in new["images"]}
    assert set(images) == {"old.jpg", "hh_1.jpg", "hh_2.jpg"}  # the old photo with a "don't know" place stays out
    assert images["hh_1.jpg"]["labeled"] == ["person", "hard hat"] and images["hh_2.jpg"]["labeled"] == ["person"]
    of = lambda n: [(a["category_id"], a["bbox"], bool(a.get("ignore"))) for a in new["annotations"] if a["image_id"] == images[n]["id"]]
    assert of("old.jpg") == [(1, A, False)]
    assert of("hh_1.jpg") == [(2, C, False), (1, A, False)]  # no band for hats: the labels of today stay
    assert of("hh_2.jpg") == [(1, B, True)]
    assert len({a["id"] for a in new["annotations"]}) == len(new["annotations"]) and COCO["images"][2]["labeled"] == ["hard hat", "safety vest"]
