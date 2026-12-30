"""From boxes to evidence, on the invented photo and on small cases worked out by hand."""

import json
from pathlib import Path
from uuid import UUID

import pytest

from assure.contract import Box, Kind, ModelManifest, Observation, Seen
from assure.evidence import APPLIED, RULES, build, shown
from assure.registry import detectors

MODELS = {m.name: m for m in detectors().values()}
PAIR, CNN = MODELS["photo-pair"], MODELS["own-cnn-v2"]
WORN, NOT_SEEN, UNCLEAR, UNSUPPORTED = Seen.WORN, Seen.NOT_SEEN, Seen.UNCLEAR, Seen.UNSUPPORTED


def box(
    n: int, kind: Kind, score: float, at: tuple[float, float, float, float], colour: bool | None = None
) -> Observation:
    return Observation(
        id=UUID(int=n),
        kind=kind,
        score=score,
        box=Box(**dict(zip(("x1", "y1", "x2", "y2"), at, strict=True))),
        colour_ok=colour,
    )


PERSON = box(1, Kind.PERSON, 0.9, (100, 100, 200, 400))
VEST, JACKET = (110, 160, 190, 280), (105, 155, 195, 285)


def states(found: list[Observation], model: ModelManifest = PAIR) -> list[tuple[Seen, Seen, Seen]]:
    return [(e.hard_hat, e.safety_vest, e.hivis_jacket) for e in build(found, model)]


def test_the_invented_photo() -> None:
    known = json.loads(Path("fixtures/known_case.json").read_text(encoding="utf-8"))
    found = [Observation.model_validate(o) for o in known["observations"]]
    lines = {e.person.int & 0xFF: e for e in build(found, PAIR)}
    assert (lines[1].hard_hat, lines[1].safety_vest, lines[1].hivis_jacket) == (WORN, WORN, NOT_SEEN)
    assert (lines[2].hard_hat, lines[2].safety_vest, lines[2].hivis_jacket) == (WORN, NOT_SEEN, WORN)
    assert lines[3].hard_hat is NOT_SEEN  # the hat is carried at the hip
    assert lines[4].safety_vest is NOT_SEEN  # the vest lies on a table
    assert lines[5].hard_hat is WORN
    assert (lines[7].hard_hat, lines[7].safety_vest, lines[7].hivis_jacket) == (UNCLEAR, UNCLEAR, UNCLEAR)
    assert lines[1].hard_hat_id == UUID("00000000-0000-0001-0000-000000000009")
    assert lines[3].hard_hat_id is None


def test_a_model_that_cannot_judge_jackets_says_so_and_does_not_say_missing() -> None:
    small = box(2, Kind.PERSON, 0.8, (300, 100, 320, 140))
    jacket = box(3, Kind.HIVIS_JACKET, 0.99, JACKET)
    assert states([PERSON, small, jacket], CNN) == [(NOT_SEEN, NOT_SEEN, UNSUPPORTED), (UNCLEAR, UNCLEAR, UNSUPPORTED)]


def test_one_garment_gets_one_name() -> None:
    vest = box(2, Kind.SAFETY_VEST, 0.8, VEST)
    assert states([PERSON, vest, box(3, Kind.HIVIS_JACKET, 0.9, JACKET, True)]) == [(NOT_SEEN, NOT_SEEN, WORN)]
    assert states([PERSON, vest, box(3, Kind.HIVIS_JACKET, 0.7, JACKET, True)]) == [(NOT_SEEN, WORN, NOT_SEEN)]
    # a jacket without a hi-vis colour goes first, so it cannot take the vest away
    assert states([PERSON, vest, box(3, Kind.HIVIS_JACKET, 0.9, JACKET, False)]) == [(NOT_SEEN, WORN, NOT_SEEN)]


def test_the_cut_off_belongs_to_the_model() -> None:
    limit = PAIR.cutoffs[Kind.HARD_HAT]
    hat = (130, 95, 170, 130)
    assert states([PERSON, box(2, Kind.HARD_HAT, limit, hat)])[0][0] is WORN
    assert states([PERSON, box(2, Kind.HARD_HAT, limit - 0.001, hat)])[0][0] is NOT_SEEN


def test_no_boxes_give_no_workers_and_the_same_boxes_give_the_same_evidence() -> None:
    assert build([], PAIR) == []
    found = [PERSON, box(2, Kind.SAFETY_VEST, 0.8, VEST)]
    assert build(found, PAIR) == build(list(found), PAIR)
    assert shown(found, dict(PAIR.cutoffs))[0] == PERSON


@pytest.mark.parametrize("rules", list(RULES))
def test_both_versions_of_the_worker_rules_work(rules: str) -> None:
    assert len(build([PERSON], PAIR, rules)) == 1
    assert APPLIED in RULES
