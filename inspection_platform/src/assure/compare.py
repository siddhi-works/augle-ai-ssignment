"""Compares what a model saw with what a person saw, or two models with each other. Pure functions, no database.

Both sides go through the same safety rule. Every worker ends in exactly one row, also the ones that cannot be judged,
so all numbers can be added up and each number can show its cases.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from uuid import UUID

import numpy as np

from assure import policy
from assure.contract import CheckedPerson, Evidence, Kind, Observation, PolicyRule, Result, Seen
from assure.matching import OUTSIDE, State, match, solve

ITEMS = (Kind.HARD_HAT, Kind.SAFETY_VEST, Kind.HIVIS_JACKET)
SAME_WORKER = 0.5  # two models mean the same worker if their boxes share at least half of the joined area


@dataclass(frozen=True)
class Side:
    """The workers that one run shows under one version of the worker rules."""

    people: tuple[Observation, ...]
    evidence: Mapping[UUID, Evidence]
    judges: frozenset[Kind]


class Outcome(StrEnum):
    """What became of a worker on the side of the model."""

    VIOLATION = "violation"
    CHECK = "check"
    OK = "ok"
    NOT_FOUND = "not_found"
    UNCLEAR_LINK = "unclear_link"  # nobody can say which box belongs to this worker
    NOT_CLAIMED = "not_claimed"  # an unsure tap, or a box in a photo that was not checked completely


@dataclass(frozen=True)
class Row:
    """One worker. `tap` empty: only the model shows somebody there."""

    tap: UUID | None
    box: UUID | None
    outcome: Outcome
    person_says: Result | None
    model_says: Result | None
    same_reason: bool | None  # only if both say violation: is at least one missing thing the same
    items: Mapping[str, tuple[Seen | None, Seen | None]]  # (person, model)


def missing(evidence: Evidence, rule: PolicyRule) -> set[int]:
    """The groups of the rule that are violated."""
    return {
        n
        for n, group in enumerate(rule.requires)
        if policy.one_group([Seen(getattr(evidence, k.value)) for k in group]) is Result.VIOLATION
    }


def _items(left: Evidence | None, right: Evidence | None) -> dict[str, tuple[Seen | None, Seen | None]]:
    return {k.value: (getattr(left, k.value, None), getattr(right, k.value, None)) for k in ITEMS}


def with_person(
    side: Side, people: Sequence[CheckedPerson], rule: PolicyRule, width: int, height: int, *, complete: bool
) -> list[Row]:
    said, result = {p.id: p.evidence() for p in people}, []
    for m in match(people, side.people, width, height, complete=complete):
        person = said[m.tap] if m.tap else None
        clear = m.state is State.MATCHED or m.tap is None
        model = side.evidence[m.box] if m.box and clear else None
        person_says = policy.decide(person, rule).result if person else None
        model_says = policy.decide(model, rule).result if model else None
        if m.state is State.MATCHED and model_says:
            outcome = Outcome(model_says.value)
        elif m.state is State.POSSIBLE_MISS:
            outcome = Outcome.NOT_FOUND
        elif m.state is State.POSSIBLE_EXTRA and model_says:
            outcome = Outcome(model_says.value)
        else:
            outcome = Outcome.UNCLEAR_LINK if m.state is State.AMBIGUOUS else Outcome.NOT_CLAIMED
        both = person and model and person_says is model_says is Result.VIOLATION
        same = bool(missing(person, rule) & missing(model, rule)) if both and person and model else None
        result.append(
            Row(m.tap, m.box if clear else None, outcome, person_says, model_says, same, _items(person, model))
        )
    return result


# ---------------------------------------------------------------- numbers, each with its cases
VIOLATIONS = {
    "caught": Outcome.VIOLATION,
    "sent_to_a_person": Outcome.CHECK,
    "called_ok": Outcome.OK,
    "worker_not_found": Outcome.NOT_FOUND,
    "unclear_link": Outcome.UNCLEAR_LINK,
    "not_claimed": Outcome.NOT_CLAIMED,
}
FINE = VIOLATIONS | {"false_alarm": Outcome.VIOLATION, "right": Outcome.OK}
del FINE["caught"], FINE["called_ok"]


def count(cases: Iterable[tuple[UUID, Row]]) -> dict[str, Any]:
    """Each number together with its workers: (inspection, tap or box)."""
    found: dict[tuple[Result | None, Outcome], list[dict[str, UUID | None]]] = defaultdict(list)
    lucky: list[dict[str, UUID | None]] = []
    extra: list[dict[str, Any]] = []
    workers: dict[Result, list[dict[str, UUID | None]]] = {r: [] for r in Result}
    for inspection, row in cases:
        where = {"inspection": inspection, "tap": row.tap, "box": row.box}
        if row.person_says is None:
            extra.append(where | {"outcome": row.outcome})
            continue
        workers[row.person_says].append(where)
        found[row.person_says, row.outcome].append(where)
        if row.same_reason is False:
            lucky.append(where)

    def part(says: Result, names: Mapping[str, Outcome]) -> dict[str, Any]:
        cases = {name: found[says, outcome] for name, outcome in names.items()}
        return {"workers": len(workers[says])} | {k: {"count": len(v), "cases": v} for k, v in cases.items()}

    unclaimed = (Outcome.UNCLEAR_LINK, Outcome.NOT_CLAIMED)
    only_model = [e for e in extra if e["outcome"] not in unclaimed]
    open_boxes = [e for e in extra if e["outcome"] in unclaimed]
    return {
        "violations": part(Result.VIOLATION, VIOLATIONS)
        | {"caught_for_another_reason": {"count": len(lucky), "cases": lucky}},  # a part of "caught"
        "fine": part(Result.OK, FINE),
        "person_cannot_tell": {"count": len(workers[Result.CHECK]), "cases": workers[Result.CHECK]},
        "only_the_model_shows_somebody": {"count": len(only_model), "cases": only_model},
        "boxes_without_a_clear_worker": {"count": len(open_boxes), "cases": open_boxes},
    }


# ---------------------------------------------------------------- two models, nobody is right by definition
@dataclass(frozen=True)
class Pair:
    left: UUID | None
    right: UUID | None
    left_says: Result | None
    right_says: Result | None
    items: Mapping[str, tuple[Seen | None, Seen | None]]
    differs: tuple[str, ...]  # only among the items that both can judge
    not_comparable: tuple[str, ...]


def overlap(a: Observation, b: Observation) -> float:
    """Intersection over union."""
    one, two = a.box, b.box
    wide, high = min(one.x2, two.x2) - max(one.x1, two.x1), min(one.y2, two.y2) - max(one.y1, two.y1)
    if wide <= 0 or high <= 0:
        return 0.0
    areas = (one.x2 - one.x1) * (one.y2 - one.y1) + (two.x2 - two.x1) * (two.y2 - two.y1)
    return wide * high / (areas - wide * high)


def two_sides(left: Side, right: Side, rule: PolicyRule) -> list[Pair]:
    """Workers of two runs of one photo. If both sides use the same boxes, the number of the box decides."""
    a, b = (sorted(s.people, key=lambda p: p.id) for s in (left, right))
    same = {p.id for p in a} & {p.id for p in b}
    cost = np.array(
        [[1 - overlap(p, q) if overlap(p, q) >= SAME_WORKER else OUTSIDE for q in b] for p in a], dtype=np.float64
    ).reshape(len(a), len(b))
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            if p.id in same or q.id in same:
                cost[i, j] = 0 if p.id == q.id else OUTSIDE
    joined = solve(cost)
    lines: list[tuple[Observation | None, Observation | None]] = [
        (p, b[joined[i]] if i in joined else None) for i, p in enumerate(a)
    ]
    lines += [(None, q) for j, q in enumerate(b) if j not in joined.values()]
    both_judge, result = left.judges & right.judges, []
    for one, two in lines:
        x = left.evidence[one.id] if one else None
        y = right.evidence[two.id] if two else None
        items = _items(x, y)
        result.append(
            Pair(
                left=one.id if one else None,
                right=two.id if two else None,
                left_says=policy.decide(x, rule).result if x else None,
                right_says=policy.decide(y, rule).result if y else None,
                items=items,
                differs=tuple(k.value for k in ITEMS if x and y and k in both_judge and len(set(items[k.value])) > 1),
                not_comparable=tuple(k.value for k in ITEMS if k not in both_judge),
            )
        )
    return result
