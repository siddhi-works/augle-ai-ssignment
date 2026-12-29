"""From boxes to one answer per worker, with every rule behind a switch. Needs only numpy. The apps do not use this file yet.

    from worker_rules import CANDIDATE, TODAY, answers, keep_people
    kept = keep_people(boxes, **CANDIDATE["people"])            boxes: [{"label", "score", "box": [x1, y1, x2, y2]}]
    answers(kept, **CANDIDATE["items"])                         one entry per person: "hat" and "vest" as in the app, the number of
                                                                the box behind each answer, and "check": what a person should look at
TODAY gives exactly the answers of demo.py (drop_duplicate_people, then safety_check).
"""
import numpy as np

SMALL, JACKET, YES, NO = "too small to judge", "hi-vis jacket", "detected", "not detected"
KINDS = {"hat": ("hard hat", 0.35), "vest": ("safety vest", 1.0), "jacket": (JACKET, 1.0)}  # label, lowest place of the centre in the person box
# The usual place of the centre in a person box, and the distance that 99% of the worn items in the training labels keep.
# Photos with one person and one item: 1,793 hats, 661 vests. Jackets are worn in the same place as vests.
PLACE = {"hat": (0.49, 0.10, 0.49), "vest": (0.49, 0.40, 0.55), "jacket": (0.49, 0.40, 0.55)}
TODAY = {"people": {"covered": 0.7, "same": 0.0}, "items": {"how": "first"}}
CANDIDATE = {"people": {"covered": 0.7, "same": 0.4}, "items": {"how": "best", "small": "in"}}


def keep_people(boxes, covered=0.7, same=0.4):
    """Leaves out a person box if more than `covered` of the smaller box is shared with a surer one and their overlap (IoU) is more than `same`.
    With same=0 a far worker inside the outline of a near one is lost."""
    kept = []
    for item in sorted(boxes, key=lambda d: -d["score"]):
        if item["label"] == "person":
            x1, y1, x2, y2 = item["box"]
            for a1, b1, a2, b2 in (k["box"] for k in kept if k["label"] == "person"):
                shared = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
                one, two = (x2 - x1) * (y2 - y1), (a2 - a1) * (b2 - b1)
                if shared > covered * min(one, two) and shared > same * (one + two - shared):
                    break
            else:
                kept.append(item)
        else:
            kept.append(item)
    return kept


def cheapest(cost):
    """The column of each row that makes the sum smallest, no column twice (Hungarian method). Needs at least as many columns as rows."""
    rows, columns = cost.shape
    u, v, owner = np.zeros(rows + 1), np.zeros(columns + 1), np.zeros(columns + 1, int)
    for r in range(1, rows + 1):
        owner[0], j = r, 0
        least, before, done = np.full(columns + 1, np.inf), np.zeros(columns + 1, int), np.zeros(columns + 1, bool)
        while owner[j]:
            done[j] = True
            i, left = owner[j], ~done[1:]
            now = cost[i - 1] - u[i] - v[1:]
            better = left & (now < least[1:])
            least[1:][better], before[1:][better] = now[better], j
            following = 1 + int(np.where(left, least[1:], np.inf).argmin())
            step = least[following]
            u[owner[done]] += step
            v[done] -= step
            least[~done] -= step
            j = following
        while j:
            owner[j], j = owner[before[j]], before[j]
    result = np.zeros(rows, int)
    result[owner[1:][owner[1:] > 0] - 1] = np.flatnonzero(owner[1:] > 0)
    return result


def fits(person, item, bottom):
    """The centre of the item as a part of the person box (0 to 1), or None if it is not in the zone of this kind."""
    x1, y1, x2, y2 = person
    cx, cy = (item[0] + item[2]) / 2, (item[1] + item[3]) / 2
    if x1 <= cx <= x2 and y1 - 0.05 * (y2 - y1) <= cy <= y1 + bottom * (y2 - y1):
        return (cx - x1) / max(x2 - x1, 1e-9), (cy - y1) / max(y2 - y1, 1e-9)
    return None


def give(people, items, kind, how, place):
    """{number of the person: number of the item}, and the numbers of the persons whose item lies too far from the usual place."""
    where = [[fits(p, i, KINDS[kind][1]) for i in items] for p in people]
    if how == "first":  # the app: the surest person takes the surest item that fits
        given, used = {}, set()
        for a, row in enumerate(where):
            b = next((b for b, spot in enumerate(row) if spot and b not in used), None)
            if b is not None:
                given[a] = b
                used.add(b)
        return given, set()
    if not people or not items:
        return {}, set()
    x, y, limit = place[kind]
    away = np.array([[abs(s[0] - x) + abs(s[1] - y) if s else np.inf for s in row] for row in where])
    cost = np.hstack([np.where(away <= limit, away, 1e6), np.full((len(people), len(people)), limit)])  # the last columns mean "nobody's"
    given = {a: int(b) for a, b in enumerate(cheapest(cost)) if b < len(items)}
    return given, {a for a in range(len(people)) if a not in given and np.isfinite(away[a]).any()}


def answers(boxes, how="best", min_height=80, small="out", place=PLACE):
    """One entry per person, in the order of the boxes. small="in": people under min_height can take their own item (nobody else gets it),
    their answer stays "too small". "check" names the kinds where an item lies in the person box but was given to nobody or to a neighbour."""
    people = [d for d in boxes if d["label"] == "person"]
    tall = [d["box"][3] - d["box"][1] >= min_height for d in people]
    out = [{"box": d["box"], "score": d["score"], "hat": NO if t else SMALL, "vest": NO if t else SMALL, "hat box": None, "vest box": None, "check": []} for d, t in zip(people, tall)]
    for kind, (label, _) in KINDS.items():
        key = "vest" if kind == "jacket" else kind
        numbers = [n for n, d in enumerate(boxes) if d["label"] == label]
        asking = [a for a, o in enumerate(out) if (tall[a] or small == "in") and o[key + " box"] is None]
        given, open_ = give([people[a]["box"] for a in asking], [boxes[n]["box"] for n in numbers], kind, how, place)
        for a, b in given.items():
            entry = out[asking[a]]
            entry[key + " box"] = numbers[b]
            if entry[key] == NO:
                entry[key] = JACKET if kind == "jacket" else YES
        for a in open_:
            if out[asking[a]][key] == NO:
                out[asking[a]]["check"].append(kind)
    return out
