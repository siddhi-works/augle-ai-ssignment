"""From raw boxes to one line of evidence per worker. A pure function: the same boxes always give the same evidence.

The order of the steps is the one of the tested app: jackets without a hi-vis colour go, a surer jacket takes away the
vest on the same place, then the cut-offs, then one garment gets one name. Which item belongs to whom: worker_rules.py.
"""

from collections.abc import Sequence
from typing import Any
from uuid import UUID

import numpy as np

from assure.contract import Evidence, Kind, ModelManifest, Observation, Seen
from assure.worker_rules import CANDIDATE, JACKET, NO, SMALL, TODAY, YES, answers, keep_people

RULES: dict[str, dict[str, Any]] = {"today-1": TODAY, "candidate-1": CANDIDATE}
APPLIED = "today-1"  # the candidate did not pass its closed test: it is kept for comparison and decides nothing
LABEL = {Kind.PERSON: "person", Kind.HARD_HAT: "hard hat", Kind.SAFETY_VEST: "safety vest", Kind.HIVIS_JACKET: JACKET}


class Linked(Evidence):
    """Evidence with the boxes behind it."""

    hard_hat_id: UUID | None = None
    safety_vest_id: UUID | None = None
    hivis_jacket_id: UUID | None = None


def _overlap(one: Observation, others: Sequence[Observation]) -> float:
    """The largest overlap (intersection over union) with one of the others."""
    if not others:
        return 0.0
    a = np.array([one.box.x1, one.box.y1, one.box.x2, one.box.y2])
    b = np.array([[o.box.x1, o.box.y1, o.box.x2, o.box.y2] for o in others])
    inner = np.clip(np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2]), 0, None).prod(1)
    return float((inner / ((a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(1) - inner)).max())


def shown(found: Sequence[Observation], cutoffs: dict[Kind, float]) -> list[Observation]:
    """The boxes that count, the surest first."""
    rows = [o for o in found if o.colour_ok is not False]
    jackets = [o for o in rows if o.kind is Kind.HIVIS_JACKET]
    rows = [
        o
        for o in rows
        if o.kind is not Kind.SAFETY_VEST or _overlap(o, [j for j in jackets if j.score > o.score]) < 0.5
    ]
    rows = [o for o in rows if o.kind in cutoffs and o.score >= cutoffs[o.kind]]
    vests = [o for o in rows if o.kind is Kind.SAFETY_VEST]
    rows = [o for o in rows if o.kind is not Kind.HIVIS_JACKET or _overlap(o, vests) < 0.5]
    return sorted(rows, key=lambda o: -o.score)


def build(found: Sequence[Observation], model: ModelManifest, rules: str = APPLIED) -> list[Linked]:
    """One entry per worker. `found` has to be in the order in which the detector gave the boxes."""
    use = RULES[rules]
    boxes = [
        {"label": LABEL[o.kind], "score": o.score, "box": [o.box.x1, o.box.y1, o.box.x2, o.box.y2], "id": o.id}
        for o in shown(found, dict(model.cutoffs))
    ]
    kept = keep_people(boxes, **use["people"])
    result = []
    for person, answer in zip((b for b in kept if b["label"] == "person"), answers(kept, **use["items"]), strict=True):
        hat, garment, open_ = answer["hat"], answer["vest"], answer["check"]
        seen = {
            Kind.HARD_HAT: {YES: Seen.WORN, SMALL: Seen.UNCLEAR}.get(hat, Seen.NOT_SEEN),
            Kind.SAFETY_VEST: {YES: Seen.WORN, SMALL: Seen.UNCLEAR}.get(garment, Seen.NOT_SEEN),
            Kind.HIVIS_JACKET: {JACKET: Seen.WORN, SMALL: Seen.UNCLEAR}.get(garment, Seen.NOT_SEEN),
        }
        if hat == NO and "hat" in open_:
            seen[Kind.HARD_HAT] = Seen.UNCLEAR
        if garment == NO:
            seen |= {
                k: Seen.UNCLEAR for k, n in ((Kind.SAFETY_VEST, "vest"), (Kind.HIVIS_JACKET, "jacket")) if n in open_
            }
        ids = {
            Kind.HARD_HAT: answer["hat box"],
            Kind.SAFETY_VEST: answer["vest box"] if garment == YES else None,
            Kind.HIVIS_JACKET: answer["vest box"] if garment == JACKET else None,
        }
        states: dict[str, Any] = {k.value: seen[k] if k in model.judges else Seen.UNSUPPORTED for k in seen}
        links: dict[str, Any] = {
            f"{k.value}_id": kept[n]["id"]
            for k, n in ids.items()
            if n is not None and seen[k] is Seen.WORN and k in model.judges
        }
        result.append(Linked(person=person["id"], **states, **links))
    return result
