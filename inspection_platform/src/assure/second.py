"""Which photos of the small model at the site also go to the bigger one? A model that misses somebody is not unsure.

So it is not enough to send the photos on which the small model hesitates. The photos where it found nobody, the ones with
a faint trace of somebody, and a fixed sample of all others go as well. The sample shows what the rule overlooks.

The rule did not pass its own test (decision D144 in decisions.md), so it is switched off unless ASSURE_SECOND_CHECK is "on".
"""

from collections.abc import Mapping, Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import Connection

from assure import checks, policy
from assure.compare import number, overlap
from assure.contract import Evidence, Kind, ModelManifest, Observation, PolicyRule, Result
from assure.evidence import APPLIED, build
from assure.store import add_run, observations, one

NEXT = {"own-cnn-v2-edge": "photo-pair"}  # {model at the site: model that checks again}
FAINT = 0.10  # a person box from this score up to the cut-off is a trace
SAMPLE = 10  # percent
STATUS = "This rule did not pass its test on the development photos: no safety gain was shown."
WHY = {
    "nobody_found": "The model found nobody.",
    "a_person_has_to_look": "The model could not decide about a worker.",
    "faint_trace": "There is a faint trace of somebody whom the model did not count.",
    "sample": "The photo belongs to the fixed sample that is always checked again.",
}


def in_sample(photo: str) -> bool:
    """The fingerprint decides, so nobody can steer which photos are in it, and the answer is always the same."""
    return int(photo[:8], 16) % 100 < SAMPLE


def reasons(
    found: Sequence[Observation], workers: Sequence[Evidence], model: ModelManifest, rule: PolicyRule | None, photo: str
) -> list[str]:
    """Why this photo is checked again. An empty list: it is not."""
    counted = [o for o in found if o.id in {w.person for w in workers}]
    faint = [o for o in found if o.kind is Kind.PERSON and FAINT <= o.score < model.cutoffs[Kind.PERSON]]
    yes = {
        "nobody_found": not workers,
        "a_person_has_to_look": rule is not None
        and any(policy.decide(w, rule).result is Result.CHECK for w in workers),
        "faint_trace": any(all(overlap(f, c) < 0.5 for c in counted) for f in faint),
        "sample": in_sample(photo),
    }
    return [name for name, true in yes.items() if true]


def _reasons(c: Connection, case: checks.Case) -> list[str]:
    about = one(
        c,
        "select m.sha256, d.manifest from run r join inspection i on i.id = r.inspection_id"
        " join media m on m.id = i.media_id join detector d on d.sha256 = r.detector_sha256 where r.id = :r",
        r=case.run,
    )
    assert about is not None  # noqa: S101
    model, found = ModelManifest.model_validate(about["manifest"]), observations(c, case.run)
    return reasons(found, build(found, model, APPLIED), model, case.rule, about["sha256"])


def ask(c: Connection, run: UUID, detectors: Mapping[str, str]) -> bool:
    """Adds the job for the bigger model if the photo needs one. Doing it again adds nothing."""
    case = next(iter(checks.cases(c, run=run)), None)
    if case is None or case.detector not in NEXT or not _reasons(c, case):
        return False
    about = one(
        c,
        "select r.organisation_id as o, r.site_id as s, m.sha256 from run r join inspection i on i.id = r.inspection_id"
        " join media m on m.id = i.media_id where r.id = :r",
        r=run,
    )
    assert about is not None  # noqa: S101
    add_run(c, {"o": about["o"], "s": about["s"]}, case.inspection, about["sha256"], detectors[NEXT[case.detector]])
    return True


def about(c: Connection, inspection: UUID) -> dict[str, Any] | None:
    """For one photo: was it checked again and why. None: no model at the site has judged it."""
    case = next((x for x in checks.cases(c, inspection=inspection) if x.detector in NEXT), None)
    if case is None:
        return None
    names = _reasons(c, case)
    return {"by": NEXT[case.detector], "needed": bool(names), "reasons": [WHY[n] for n in names]}


def report(c: Connection, small: str, detectors: Mapping[str, str], corrected: bool, on: bool) -> dict[str, Any]:
    """The site alone against the site with a second check, on the same photos and measured by the same answers."""
    alone = checks.cases(c, detector=detectors[small])
    big = {x.inspection: x for x in checks.cases(c, detector=detectors[NEXT[small]])}
    why = {x.inspection: _reasons(c, x) for x in alone}
    sent = [i for i, names in why.items() if names]
    waiting = [i for i in sent if i not in big]
    together = [big[x.inspection] if why[x.inspection] and x.inspection in big else x for x in alone]
    return {
        "status": STATUS,
        "switched_on": on,
        "photos": len(alone),
        "sent": number(sent),
        "reasons": {name: number([i for i, names in why.items() if name in names]) for name in WHY},
        "without_a_second_result": number(waiting),  # for these the answer of the small model counts
        "site_alone": checks.against_person(c, alone, APPLIED, corrected),
        "with_second_check": checks.against_person(c, together, APPLIED, corrected),
    }
