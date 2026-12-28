"""Scores PPE answers per worker, not per box. Needs only numpy.

    from worker_eval import score
    score([{"people": [{"box": [x1, y1, x2, y2], "hat": "yes", "vest": None}],                  # the truth of one photo
            "found": [{"box": [x1, y1, x2, y2], "score": 0.9, "hat": "yes", "vest": "no"}]}])    # the answers of a system

Any words can be used as answers ("yes", "no", "jacket"); "yes" means worn. None in the truth: nobody can tell, so it counts for and
against nobody. None in an answer: the system does not decide. A found person belongs to at most one real one (overlap of at least 0.5,
the surest first). Two systems with the same boxes can get different scores here, because it matters whom an item is given to.
"""
from collections import Counter

import numpy as np


def overlaps(box, others):
    """Intersection over union of one box with N others, all x1, y1, x2, y2."""
    others = np.asarray(others, float).reshape(-1, 4)
    inner = np.clip(np.minimum(others[:, 2:], box[2:]) - np.maximum(others[:, :2], box[:2]), 0, None).prod(1)
    return inner / np.maximum((others[:, 2:] - others[:, :2]).prod(1) + (box[2] - box[0]) * (box[3] - box[1]) - inner, 1e-9)


def match(people, found, least=0.5):
    """{number of the real person: number of the found one}, one to one."""
    pairs, boxes = {}, [p["box"] for p in people]
    for k in sorted(range(len(found)), key=lambda k: -found[k]["score"]):
        free = [(o, j) for j, o in enumerate(overlaps(found[k]["box"], boxes)) if o >= least and j not in pairs]
        if free:
            pairs[max(free, key=lambda f: f[0])[1]] = k
    return pairs


def count(photos, items=("hat", "vest"), least=0.5):
    """Raw counts, which can be added over photos."""
    total = Counter()
    for photo in photos:
        pairs = match(photo["people"], photo["found"], least)
        total["people"] += len(photo["people"])
        total["people found"] += len(pairs)
        total["false people"] += len(photo["found"]) - len(pairs)
        for j, person in enumerate(photo["people"]):
            answer = photo["found"][pairs[j]] if j in pairs else None
            for item in items:
                if person[item] is None:
                    continue
                worn = "worn" if person[item] == "yes" else "not worn"
                total[item, worn] += 1
                result = "missed" if answer is None else "undecided" if answer[item] is None else "right" if answer[item] == person[item] else "wrong"
                total[item, worn, result] += 1
                if worn == "not worn" and answer and answer[item] == "yes":
                    total[item, "false worn"] += 1  # the dangerous one: a worker without the item is called safe
            if all(person[item] is not None for item in items):
                total["judged on all"] += 1
                total["all right"] += answer is not None and all(answer[item] == person[item] for item in items)
    return total


def rates(total, items=("hat", "vest")):
    share = lambda a, b: round(100 * a / b, 1) if b else None
    result = {"people found": share(total["people found"], total["people"]), "false people": total["false people"],
              "all answers right": share(total["all right"], total["judged on all"])}
    for item in items:
        worn, bare, false = total[item, "worn"], total[item, "not worn"], total[item, "false worn"]
        result[item] = {"worn, seen": share(total[item, "worn", "right"], worn), "not worn, noticed": share(total[item, "not worn", "right"], bare),
                        "not worn, called worn": share(false, bare), '"worn" is right': share(total[item, "worn", "right"], total[item, "worn", "right"] + false),
                        "answered": share(worn + bare - sum(total[item, w, r] for w in ("worn", "not worn") for r in ("missed", "undecided")), worn + bare)}
    return result


def score(photos, items=("hat", "vest"), least=0.5):
    return rates(count(photos, items, least), items)
