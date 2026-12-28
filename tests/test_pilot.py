"""The training list with new varied photos (prepare_pilot.py): only trusted kinds teach, and never a vest or jacket."""
from prepare_pilot import OLD_MIX, SHARE, shares_a_hat, taught

HAT, PERSON = [45, 5, 20, 20], [30, 0, 50, 200]
found = lambda c, box, score=0.9: {"category_id": c, "label": ("person", "hard hat", "safety vest", "hi-vis jacket")[c - 1], "bbox": box, "score": score}


def test_two_boxes_on_one_worker_share_the_hat():
    assert shares_a_hat([PERSON, [28, 0, 60, 120]], [HAT])
    assert not shares_a_hat([PERSON, [100, 0, 50, 200]], [HAT, [115, 5, 20, 20]])
    assert not shares_a_hat([PERSON, [100, 0, 50, 200]], [HAT])  # the second one wears none


def test_only_trusted_kinds_teach():
    sure, helmets = [found(1, PERSON), found(2, HAT), found(3, [35, 50, 40, 60])], [[43, 3, 26, 34]]
    assert taught(sure, [], helmets) == (["person", "hard hat"], [(1, PERSON), (2, HAT)])  # the vest is left out
    assert taught(sure, [found(1, [200, 0, 40, 90], 0.3)], helmets)[0] == ["hard hat"]
    assert taught(sure, [], [*helmets, [300, 3, 26, 34]])[0] == []
    assert taught([*sure, found(1, [28, 0, 60, 120])], [], helmets)[0] == ["hard hat"]


def test_the_shares_add_up():
    assert abs(sum(OLD_MIX.values()) * (1 - SHARE) + SHARE - 1) < 1e-9
