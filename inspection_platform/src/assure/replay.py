"""What would change with another rule? The saved evidence is judged a second time, the models do not run again.

Nothing is saved. The real decisions stay as they are, and a trial can never be mistaken for one of them.
"""

from collections import defaultdict
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import Connection

from assure import evidence, policy
from assure.checks import Case, sides
from assure.compare import number
from assure.contract import PolicyRule, Result
from assure.store import rows

NOT_PASSED = (
    "The worker rules candidate-1 did not pass their closed test (+2.0 points, interval -0.5 to 4.7)."
    " They are shown for comparison and decide nothing."
)
LIMIT = "Only workers that the model found are counted. Workers it missed are missing here as well."


def saved_results(c: Connection, runs: Sequence[UUID]) -> dict[tuple[UUID, UUID], Result]:
    """{(run, person): the newest real decision}. These exist only for the worker rules that are in use."""
    found = rows(
        c,
        "select distinct on (e.id) e.run_id, e.person_id, d.result from evidence e join decision d on d.evidence_id = e.id"
        " where e.run_id = any (:r) and e.rules_version = :v and d.purpose = 'applied' order by e.id, d.decided_at desc",
        r=list(runs),
        v=evidence.APPLIED,
    )
    return {(f["run_id"], f["person_id"]): Result(f["result"]) for f in found}


def over(c: Connection, wanted: Sequence[Case], trial: PolicyRule, worker_rules: str) -> dict[str, Any]:
    shown = sides(c, wanted, worker_rules)
    saved = saved_results(c, [w.run for w in wanted]) if worker_rules == evidence.APPLIED else {}
    same: dict[str, list[Any]] = {r.value: [] for r in Result}
    changed: dict[tuple[str, str], list[Any]] = defaultdict(list)
    outdated = []
    for case in wanted:
        if case.rule is None:
            continue
        for person, seen in shown[case.run].evidence.items():
            now, then = policy.decide(seen, case.rule), policy.decide(seen, trial)
            where = {"inspection": case.inspection, "run": case.run, "box": person}
            if saved.get((case.run, person), now.result) is not now.result:
                outdated.append(where)  # the code of the rule has changed since: apply the rule again first
            if now.result is then.result:
                same[now.result.value].append(where)
            else:
                why = {"real_reasons": now.reasons, "trial_reasons": then.reasons}
                changed[now.result.value, then.result.value].append(where | why)
    per_photo: dict[UUID, int] = defaultdict(int)
    for w in wanted:
        per_photo[w.inspection] += len(shown[w.run].people)
    return {
        "worker_rules": worker_rules,
        "trial_rule": trial.model_dump(mode="json"),
        "changed": number([case for cases in changed.values() for case in cases]),
        "groups": [{"real": a, "trial": b, **number(cases)} for (a, b), cases in sorted(changed.items())],
        "same": {result: number(cases) for result, cases in same.items()},
        "limit": LIMIT,
        "photos": len(per_photo),
        "photos_without_any_worker_found": [i for i, n in per_photo.items() if n == 0],
        "photos_without_a_policy": [w.inspection for w in wanted if w.rule is None],
        "saved_decision_is_outdated": outdated,
    }


def grid(c: Connection, wanted: Sequence[Case], trial: PolicyRule) -> dict[str, Any]:
    """Both versions of the worker rules, each under the real rule and the trial rule: same boxes, four answers."""
    cells = []
    for worker_rules in evidence.RULES:
        shown = sides(c, wanted, worker_rules)
        for name in ("real", "trial"):
            found: dict[str, list[Any]] = {r.value: [] for r in Result}
            for case in wanted:
                rule = case.rule and (case.rule if name == "real" else trial)
                for person, seen in shown[case.run].evidence.items() if rule else ():
                    assert rule is not None  # noqa: S101
                    where = {"inspection": case.inspection, "run": case.run, "box": person}
                    found[policy.decide(seen, rule).result.value].append(where)
            cells.append({"worker_rules": worker_rules, "rule": name} | {k: number(v) for k, v in found.items()})
    left_out = [w.inspection for w in wanted if w.rule is None]
    return {"cells": cells, "photos_without_a_policy": left_out, "limit": LIMIT, "note": NOT_PASSED}
