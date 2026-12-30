"""Follows every real worker through a detection system: which step lost them, whose equipment they got, and what a change does to each one.
Needs only numpy and worker_eval.py.

    from worker_trace import changes, summary, trace
    photo = {"photo": "a.jpg",
             "people": [{"box": [x1, y1, x2, y2], "hat": "yes", "vest": None, "hat box": [...]}],     the truth, as in worker_eval.py
             "stages": [("detector", [box, ...]), ("cut-off", [...]), ("double boxes", [...])],        person boxes left after each step
             "found": [{"box": [...], "score": 0.9, "hat": "yes", "vest": "no", "hat box": [...]}]}    the answers of the system
    before, after = trace([photo]), trace([the same photo, other system])
    changes(before, after)      only the workers for whom something changed, one entry each, with what got better and what got worse
    summary(after)              counts

"hat box" and "vest box" may be left out: where the item of this worker really is, and the item behind the answer. With both, an answer
that is right only by chance, with the item of a neighbour, becomes visible. Net counts hide such cases, and also swaps between workers.
An answer of None means "cannot tell". It never counts as right, and it is counted apart for workers without the item.
"""
from collections import Counter

from worker_eval import match, overlaps

BAD, GOOD = ("missed", "false worn", "all clear", "another's item", "undecided"), ("right",)


def judge(person, answer, items, least):
    """What is true of the answer for one worker."""
    known = [i for i in items if person[i] is not None]
    lacking = [i for i in known if person[i] != "yes"]
    facts = set()
    if not known:
        return facts
    if answer is None:
        return {"missed"} | ({"missed, lacks an item"} if lacking else set())
    if len(known) == len(items) and all(answer[i] == person[i] for i in items):
        facts.add("right")
    if any(answer[i] is None for i in known):
        facts.add("undecided")
        if any(answer[i] is None for i in lacking):
            facts.add("undecided, lacks the item")
    for i in lacking:
        if answer[i] == "yes":
            facts |= {"false worn", f"false worn: {i}"}
    if lacking and all(answer[i] == "yes" for i in items):
        facts.add("all clear")
    for i in known:
        if person[i] == "yes" and answer[i] == "no":
            facts.add(f"false alarm: {i}")
        own, given = person.get(f"{i} box"), answer.get(f"{i} box")
        if person[i] == "yes" == answer[i] and own is not None and given is not None and overlaps(given, [own])[0] < least:
            facts |= {"another's item", f"another's item: {i}"}
    return facts


def trace(photos, items=("hat", "vest"), least=0.5):
    """One row per real worker, in the order of the photos, and one row per found person that belongs to nobody."""
    rows = []
    for photo in photos:
        pairs, found = match(photo["people"], photo["found"], least), photo["found"]
        for j, person in enumerate(photo["people"]):
            answer = found[pairs[j]] if j in pairs else None
            seen = [bool(len(boxes)) and overlaps(person["box"], boxes).max() >= least for _, boxes in photo.get("stages", [])]
            lost = None
            if answer is None and seen:
                last = max((n for n, s in enumerate(seen) if s), default=-1)
                lost = photo["stages"][last + 1][0] if last + 1 < len(seen) else "taken by a neighbour"
            rows.append({"photo": photo["photo"], "worker": j, "box": person["box"], "truth": {i: person[i] for i in items}, "answer": answer, "lost at": lost,
                         "facts": judge(person, answer, items, least), "all found": found})
        for k in sorted(set(range(len(found))) - set(pairs.values())):
            rows.append({"photo": photo["photo"], "worker": None, "box": found[k]["box"], "truth": None, "answer": found[k], "lost at": None,
                         "facts": {"nobody"} | {f"nobody has a {i}" for i in items if found[k][i] == "yes"}, "all found": found})
    return rows


def changes(before, after, items=("hat", "vest"), least=0.5):
    """The real workers for whom the facts, the answers or the items behind them differ. "moved" names the kinds where another item is behind
    the answer now, also when the words stay the same. "only paired differently": the new system gives the old person box the old answers,
    but the score gave this worker another box: the change is in the scoring, not in what a user sees."""
    old = {(r["photo"], r["worker"]): r for r in before if r["worker"] is not None}
    new = {(r["photo"], r["worker"]): r for r in after if r["worker"] is not None}
    assert old.keys() == new.keys(), "not the same workers"
    result, words = [], lambda a: None if a is None else tuple(a[i] for i in items)
    item = lambda r, i: None if r["answer"] is None else r["answer"].get(f"{i} box")
    for key, a in old.items():
        b = new[key]
        pairs = {i: (item(a, i), item(b, i)) for i in items}
        moved = [i for i, (x, y) in pairs.items() if (x is None) != (y is None) or x is not None and overlaps(x, [y])[0] < least]
        if a["facts"] == b["facts"] and words(a["answer"]) == words(b["answer"]) and not moved:
            continue
        came, went = b["facts"] - a["facts"], a["facts"] - b["facts"]
        other = a["answer"] is not None and (b["answer"] is None or list(a["answer"]["box"]) != list(b["answer"]["box"]))
        same = other and any(list(f["box"]) == list(a["answer"]["box"]) and words(f) == words(a["answer"]) for f in b["all found"])
        result.append({"photo": key[0], "worker": key[1], "box": a["box"], "truth": a["truth"], "before": words(a["answer"]), "after": words(b["answer"]),
                       "moved": {i: pairs[i] for i in moved},
                       "better": sorted([f for f in came if f in GOOD] + [f"no longer {f}" for f in went if f in BAD]),
                       "worse": sorted([f for f in came if f in BAD] + [f"no longer {f}" for f in went if f in GOOD]),
                       "was lost at": a["lost at"], "now lost at": b["lost at"], "only paired differently": same})
    return result


def summary(rows):
    total = Counter(f for r in rows for f in r["facts"])
    total.update(f"lost at: {r['lost at']}" for r in rows if r["lost at"])
    return dict(total)
