"""The clothing rule as a table: first the table, then the code in src/assure/policy.py.

One line is one worker: what is known about the hat, the vest and the jacket, then the right answer under version 1
(hat and vest) and under version 2 (hat, and vest or jacket).
"""

from uuid import UUID

import pytest

from assure.contract import Evidence, Kind, PolicyRule, Result, Seen
from assure.policy import decide

WORN, NOT_SEEN, NOT_WORN = Seen.WORN, Seen.NOT_SEEN, Seen.NOT_WORN
UNCLEAR, UNSUPPORTED = Seen.UNCLEAR, Seen.UNSUPPORTED
OK, VIOLATION, CHECK = Result.OK, Result.VIOLATION, Result.CHECK

VERSION_1 = PolicyRule(requires=((Kind.HARD_HAT,), (Kind.SAFETY_VEST,)))
VERSION_2 = PolicyRule(requires=((Kind.HARD_HAT,), (Kind.SAFETY_VEST, Kind.HIVIS_JACKET)))

TABLE: list[tuple[Seen, Seen, Seen, Result, Result]] = [
    # hat, vest, jacket, version 1, version 2
    (WORN, WORN, NOT_SEEN, OK, OK),
    (WORN, NOT_SEEN, WORN, VIOLATION, OK),
    (NOT_SEEN, WORN, NOT_SEEN, VIOLATION, VIOLATION),
    (WORN, NOT_SEEN, NOT_SEEN, VIOLATION, VIOLATION),
    (WORN, NOT_SEEN, UNSUPPORTED, VIOLATION, CHECK),
    (WORN, WORN, UNSUPPORTED, OK, OK),
    (UNCLEAR, WORN, NOT_SEEN, CHECK, CHECK),
    (UNCLEAR, NOT_SEEN, NOT_SEEN, VIOLATION, VIOLATION),
    (UNCLEAR, UNCLEAR, UNCLEAR, CHECK, CHECK),
    (NOT_WORN, WORN, NOT_WORN, VIOLATION, VIOLATION),
]


@pytest.mark.parametrize(("hat", "vest", "jacket", "first", "second"), TABLE)
def test_the_table(hat: Seen, vest: Seen, jacket: Seen, first: Result, second: Result) -> None:
    worker = Evidence(person=UUID(int=1), hard_hat=hat, safety_vest=vest, hivis_jacket=jacket)
    assert decide(worker, VERSION_1).result is first
    assert decide(worker, VERSION_2).result is second


def test_the_reasons_name_only_what_is_not_fine() -> None:
    worker = Evidence(person=UUID(int=1), hard_hat=WORN, safety_vest=NOT_SEEN, hivis_jacket=UNSUPPORTED)
    assert decide(worker, VERSION_1).reasons == ("safety vest not seen",)
    assert decide(worker, VERSION_2).reasons == ("safety vest not seen, hivis jacket unsupported",)
