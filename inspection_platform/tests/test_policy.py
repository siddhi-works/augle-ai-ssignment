"""The clothing rule as a table: first the table, then the code in src/assure/policy.py.

One line is one worker: what is known about the hat, the vest and the jacket, then the right answer. The rule asks
for a hard hat, and for a safety vest or a hi-vis jacket.
"""

from uuid import UUID

import pytest

from assure.contract import Evidence, Kind, PolicyRule, Result, Seen
from assure.policy import decide

WORN, NOT_SEEN, NOT_WORN = Seen.WORN, Seen.NOT_SEEN, Seen.NOT_WORN
UNCLEAR, UNSUPPORTED = Seen.UNCLEAR, Seen.UNSUPPORTED
OK, VIOLATION, CHECK = Result.OK, Result.VIOLATION, Result.CHECK

RULE = PolicyRule(requires=((Kind.HARD_HAT,), (Kind.SAFETY_VEST, Kind.HIVIS_JACKET)))

TABLE: list[tuple[Seen, Seen, Seen, Result]] = [
    # hat, vest, jacket, answer
    (WORN, WORN, NOT_SEEN, OK),
    (WORN, NOT_SEEN, WORN, OK),
    (NOT_SEEN, WORN, NOT_SEEN, VIOLATION),
    (WORN, NOT_SEEN, NOT_SEEN, VIOLATION),
    (WORN, NOT_SEEN, UNSUPPORTED, CHECK),
    (WORN, WORN, UNSUPPORTED, OK),
    (UNCLEAR, WORN, NOT_SEEN, CHECK),
    (UNCLEAR, NOT_SEEN, NOT_SEEN, VIOLATION),
    (UNCLEAR, UNCLEAR, UNCLEAR, CHECK),
    (NOT_WORN, WORN, NOT_WORN, VIOLATION),
]


@pytest.mark.parametrize(("hat", "vest", "jacket", "answer"), TABLE)
def test_the_table(hat: Seen, vest: Seen, jacket: Seen, answer: Result) -> None:
    worker = Evidence(person=UUID(int=1), hard_hat=hat, safety_vest=vest, hivis_jacket=jacket)
    assert decide(worker, RULE).result is answer


def test_the_reasons_name_only_what_is_not_fine() -> None:
    worker = Evidence(person=UUID(int=1), hard_hat=WORN, safety_vest=NOT_SEEN, hivis_jacket=UNSUPPORTED)
    assert decide(worker, RULE).reasons == ("safety vest not seen, hivis jacket unsupported",)
