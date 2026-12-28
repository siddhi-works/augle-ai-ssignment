"""Does version 2 miss people who stand close together, and is that also so on photos it was trained on?

    python analysis/covered_people.py       needs analysis/where_lost.py first; writes outputs/covered_people.json

Covered: the largest part of a person's box that lies in the box of another person. This is not the same as hidden (the
person may stand in front). Copies and altered pictures are left out.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.check_set import FACTS  # noqa: E402
from analysis.raw_outputs import OUT, photo_list  # noqa: E402
from analysis.scene_manifest import read  # noqa: E402

GROUPS = {"alone (under 10%)": (0, 0.1), "touching (10 to 50%)": (0.1, 0.5), "covered (50% or more)": (0.5, 1.01)}
NAMES = {"43 photos": "new, Atharion", "plant": "new, plant", "sh17": "new, SH17", "final test": "new, CHV (used-up final test)"}


def cover(box, others):
    x, y, w, h = box
    return max((max(0, min(x + w, o[0] + o[2]) - max(x, o[0])) * max(0, min(y + h, o[1] + o[3]) - max(y, o[1])) / (w * h) for o in others), default=0)


def main():
    facts, photos, seen = read(FACTS), photo_list(), defaultdict(list)
    out = set(facts["altered"]) | set(facts["copies"])
    for o in read(OUT / "objects.json"):
        if o["item"] == "person":
            seen[o["photo"]].append(o)
    rows = []
    for k, found in seen.items():
        people = [b[:4] for b in photos[k]["boxes"] if b[4] == 1]
        if photos[k]["file"] in out:
            continue
        assert len(people) == len(found)
        for n, (box, o) in enumerate(zip(people, found)):
            rows.append((k, NAMES.get(o["set"], o["set"]), cover(box, people[:n] + people[n + 1:]), o["stages"][-1], o["height"]))
    report, draw = {}, np.random.default_rng(0)
    for name in dict.fromkeys(r[1] for r in rows):
        for group, (low, high) in GROUPS.items():
            some = [r for r in rows if r[1] == name and low <= r[2] < high]
            if some:
                by = defaultdict(list)
                for r in some:
                    by[r[0]].append(r[3])
                parts = list(by.values())
                spread = [np.mean(np.concatenate([parts[j] for j in draw.integers(0, len(parts), len(parts))])) for _ in range(500)]
                report.setdefault(name, {})[group] = {"people": len(some), "photos": len(parts), "found": f"{100 * np.mean([r[3] for r in some]):.0f}%",
                                                      "95% interval over photos": [round(100 * float(v)) for v in np.percentile(spread, [2.5, 97.5])]}
        print(name, json.dumps(report[name]))
    Path("outputs/covered_people.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
