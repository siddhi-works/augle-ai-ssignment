"""Gives tapped people to the person boxes of one run. Hats, vests and scores never take part.

First as many pairs as possible, then the smallest total distance to the middle of the boxes, measured in box widths and
heights. A tap with several boxes or a box with several taps (so also every tie) is not clear: it is marked for a
person and never counted as right or wrong.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

import numpy as np
from numpy.typing import NDArray

from assure.contract import Box, Observation, Tap

METHOD = "taps-2"  # since 2: a sure tap without a box is a miss even if the rest of the photo was not checked
NOBODY = 1e3  # price of a tap without a box; the largest distance in a box is 0.71, so a pair is always cheaper
OUTSIDE = 1e9


class State(StrEnum):
    MATCHED = "matched"
    AMBIGUOUS = "ambiguous"
    POSSIBLE_MISS = "possible_miss"
    POSSIBLE_EXTRA = "possible_extra"
    NOT_CLAIMED = "not_claimed"  # a tap that was not sure, or a box in a photo that was not checked completely


@dataclass(frozen=True)
class Match:
    state: State
    tap: UUID | None
    box: UUID | None
    candidates: tuple[UUID, ...] = ()


def cheapest(cost: NDArray[np.float64]) -> list[int]:
    """The column of each row that makes the sum smallest, no column twice (Hungarian method). Needs columns >= rows."""
    rows, columns = cost.shape
    u, v, owner = np.zeros(rows + 1), np.zeros(columns + 1), np.zeros(columns + 1, int)
    for row in range(1, rows + 1):
        owner[0], j = row, 0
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
    result = [0] * rows
    for column in range(1, columns + 1):
        if owner[column]:
            result[owner[column] - 1] = column - 1
    return result


def distance(x: float, y: float, box: Box) -> float:
    """0 in the middle, about 0.71 in a corner, OUTSIDE if the point is not in the box."""
    if not (box.x1 <= x <= box.x2 and box.y1 <= y <= box.y2):
        return OUTSIDE
    return float(
        np.hypot((x - (box.x1 + box.x2) / 2) / (box.x2 - box.x1), (y - (box.y1 + box.y2) / 2) / (box.y2 - box.y1))
    )


def solve(cost: NDArray[np.float64]) -> dict[int, int]:
    """{tap: box}. The added columns mean "nobody"."""
    taps, boxes = cost.shape
    if not taps:
        return {}
    chosen = cheapest(np.hstack([cost, np.full((taps, taps), NOBODY)]))
    return {t: b for t, b in enumerate(chosen) if b < boxes}


def match(
    taps: Sequence[Tap], people: Sequence[Observation], width: int, height: int, *, complete: bool
) -> list[Match]:
    """People: only the person boxes that this configuration shows. The order of the inputs never matters."""
    taps, people = sorted(taps, key=lambda t: t.id), sorted(people, key=lambda p: p.id)
    cost = np.array(
        [[distance(t.x * width, t.y * height, p.box) for p in people] for t in taps], dtype=np.float64
    ).reshape(len(taps), len(people))
    fits = cost < OUTSIDE
    pairs = solve(cost)
    result: list[Match] = []
    for t, tap in enumerate(taps):
        candidates = tuple(people[b].id for b in np.flatnonzero(fits[t]))
        if t not in pairs:
            state = State.AMBIGUOUS if candidates else State.POSSIBLE_MISS
            if state is State.POSSIBLE_MISS and tap.unsure:
                state = State.NOT_CLAIMED
            result.append(Match(state, tap.id, None, candidates))
            continue
        b = pairs[t]
        clear = len(candidates) == 1 and int(fits[:, b].sum()) == 1 and not tap.unsure
        result.append(Match(State.MATCHED if clear else State.AMBIGUOUS, tap.id, people[b].id, candidates))
    contested = {c for m in result if m.state is State.AMBIGUOUS for c in m.candidates}
    for b, person in enumerate(people):
        if b in pairs.values():
            continue
        unclaimed = State.POSSIBLE_EXTRA if complete else State.NOT_CLAIMED
        state = State.AMBIGUOUS if person.id in contested else unclaimed
        result.append(Match(state, None, person.id))
    return result
