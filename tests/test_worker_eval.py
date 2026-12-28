"""Small made-up scenes: the same boxes, given to different workers, must get different scores."""
from worker_eval import count, match, score

LEFT, RIGHT = [0, 0, 100, 200], [60, 0, 160, 200]  # two workers who stand close together, one vest


def person(box, hat="yes", vest="yes", **more):
    return {"box": box, "hat": hat, "vest": vest, **more}


def scene(*found):
    return [{"people": [person(LEFT, "yes", "no"), person(RIGHT, "yes", "yes")], "found": list(found)}]


def test_the_same_boxes_given_to_the_wrong_worker_cost_twice():
    right = scene(person(LEFT, "yes", "no", score=0.9), person(RIGHT, "yes", "yes", score=0.8))
    wrong = scene(person(LEFT, "yes", "yes", score=0.9), person(RIGHT, "yes", "no", score=0.8))
    assert score(right)["all answers right"] == 100 and score(right)["vest"]["not worn, called worn"] == 0
    assert score(wrong)["all answers right"] == 0 and score(wrong)["vest"]["not worn, called worn"] == 100
    assert score(wrong)["people found"] == 100 and score(wrong)["hat"]["worn, seen"] == 100


def test_order_does_not_matter():
    a, b = person(LEFT, "yes", "no", score=0.9), person(RIGHT, "no", "yes", score=0.8)
    assert score(scene(a, b)) == score(scene(b, a))


def test_a_missed_worker_counts_against_the_system():
    result = score(scene(person(LEFT, "yes", "no", score=0.9)))
    assert result["people found"] == 50 and result["all answers right"] == 50 and result["hat"]["worn, seen"] == 50
    assert result["vest"]["not worn, noticed"] == 100 and result["vest"]["answered"] == 50


def test_a_carried_helmet_called_worn_is_the_dangerous_error():
    result = score([{"people": [person(LEFT, "no", "no")], "found": [person(LEFT, "yes", "no", score=0.9)]}])
    assert result["hat"]["not worn, called worn"] == 100 and result["hat"]['"worn" is right'] == 0


def test_a_jacket_is_its_own_answer():
    photo = lambda answer: [{"people": [person(LEFT, "yes", "jacket")], "found": [person(LEFT, "yes", answer, score=0.9)]}]
    assert score(photo("jacket"))["vest"]["not worn, noticed"] == 100
    assert score(photo("yes"))["vest"]["not worn, called worn"] == 100
    assert score(photo("no"))["vest"]["not worn, noticed"] == 0 and score(photo("no"))["vest"]["not worn, called worn"] == 0


def test_unknown_truth_counts_for_nobody_and_an_undecided_answer_is_no_error():
    total = count([{"people": [person(LEFT, None, "yes")], "found": [person(LEFT, "yes", None, score=0.9)]}])
    assert total["hat", "worn"] == total["hat", "not worn"] == total["judged on all"] == 0
    assert total["vest", "worn", "undecided"] == 1 and total["vest", "worn", "wrong"] == 0
    assert score([{"people": [person(LEFT, None, "yes")], "found": []}])["hat"]["worn, seen"] is None


def test_one_person_is_found_once():
    twice = [person(LEFT, score=0.9), person(LEFT, score=0.8)]
    assert match([person(LEFT)], twice) == {0: 0} and count([{"people": [person(LEFT)], "found": twice}])["false people"] == 1
    assert match([person(LEFT)], [person([300, 0, 400, 200], score=0.9)]) == {}


def test_empty_photos():
    assert score([{"people": [], "found": []}])["people found"] is None
