"""Loads what a comparison needs and says openly what cannot be compared. A detector is named by its fingerprint."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import Connection

from assure import compare, reviews
from assure.contract import Box, Evidence, Kind, ModelManifest, Observation, PolicyRule, Seen
from assure.matching import METHOD
from assure.store import ITEMS, POLICY_THEN, STATE, rows

Rules = Literal["today-1", "candidate-1"]  # the versions of the worker rules, see evidence.py
NO_RESULT = "No model has finished a photo yet."
NO_POLICY = "No policy was valid on that day."
NOBODY = "Nobody has checked this photo without seeing the model, so nobody knows what was missed."


@dataclass(frozen=True)
class Case:
    """One finished run and what is needed to judge it."""

    inspection: UUID
    run: UUID
    detector: str
    width: int
    height: int
    judges: frozenset[Kind]
    rule: PolicyRule | None
    policy_version: str | None


THESE_DAYS = (  # days on the clock of the site, both included
    " and (cast(:site as uuid) is null or i.site_id = :site)"
    " and (cast(:start as date) is null or (i.captured_at at time zone s.timezone)::date >= :start)"
    " and (cast(:end as date) is null or (i.captured_at at time zone s.timezone)::date <= :end)"
)


def cases(
    c: Connection,
    *,
    inspection: UUID | None = None,
    run: UUID | None = None,
    detector: str | None = None,
    site: UUID | None = None,
    start: date | None = None,
    end: date | None = None,
) -> list[Case]:
    """Finished runs only. What is not finished is listed by unfinished()."""
    found = rows(
        c,
        "select i.id as inspection, r.id as run, d.name, d.manifest, m.width, m.height, p.version, p.rule"
        " from run r join run_result x on x.run_id = r.id join inspection i on i.id = r.inspection_id"
        " join media m on m.id = i.media_id join detector d on d.sha256 = r.detector_sha256"
        " join site s on s.id = i.site_id"
        f" left join lateral ({POLICY_THEN}) p on true"
        " where (cast(:i as uuid) is null or i.id = :i) and (cast(:r as uuid) is null or r.id = :r)"
        " and (cast(:d as text) is null or d.sha256 = :d)"
        f"{THESE_DAYS}"
        " order by i.captured_at, r.id",
        i=inspection,
        r=run,
        d=detector,
        site=site,
        start=start,
        end=end,
        name="clothing",
    )
    return [
        Case(
            f["inspection"],
            f["run"],
            f["name"],
            f["width"],
            f["height"],
            frozenset(ModelManifest.model_validate(f["manifest"]).judges),
            PolicyRule.model_validate(f["rule"]) if f["rule"] else None,
            f["version"],
        )
        for f in found
    ]


def unfinished(
    c: Connection, detector: str, site: UUID | None = None, start: date | None = None, end: date | None = None
) -> list[dict[str, Any]]:
    """Photos that are in no number, because this model has not finished them or failed."""
    return [
        dict(f)
        for f in rows(
            c,
            f"select r.inspection_id as inspection, {STATE} as state from run r join job j on j.run_id = r.id"
            " join inspection i on i.id = r.inspection_id join site s on s.id = i.site_id"
            f" where r.detector_sha256 = :d and j.state <> 'done'{THESE_DAYS} order by j.created_at, r.id",
            d=detector,
            site=site,
            start=start,
            end=end,
        )
    ]


def sides(c: Connection, wanted: Sequence[Case], rules: str) -> dict[UUID, compare.Side]:
    """Only the workers that this version of the rules shows, never the raw boxes below the cut-offs."""
    people: dict[UUID, list[Observation]] = {w.run: [] for w in wanted}
    evidence: dict[UUID, dict[UUID, Evidence]] = {w.run: {} for w in wanted}
    for e in rows(
        c,
        "select e.*, o.score, o.x1, o.y1, o.x2, o.y2 from evidence e join observation o on o.id = e.person_id"
        " where e.run_id = any (:r) and e.rules_version = :v",
        r=list(people),
        v=rules,
    ):
        box = Box(x1=e["x1"], y1=e["y1"], x2=e["x2"], y2=e["y2"])
        people[e["run_id"]].append(Observation(id=e["person_id"], kind=Kind.PERSON, score=e["score"], box=box))
        evidence[e["run_id"]][e["person_id"]] = Evidence(person=e["person_id"], **{k: Seen(e[k]) for k in ITEMS})
    return {w.run: compare.Side(tuple(people[w.run]), evidence[w.run], w.judges) for w in wanted}


def against_person(c: Connection, wanted: Sequence[Case], rules: str, corrected: bool) -> dict[str, Any]:
    """Numbers over all these runs. Without any answer of a person there are no numbers, not zeros."""
    answers = reviews.chosen(c, [w.inspection for w in wanted], corrected)
    shown = sides(c, wanted, rules)
    used = [w for w in wanted if w.inspection in answers and w.rule]
    lines: list[tuple[dict[str, Any], compare.Row]] = []
    for w in used:
        said = answers[w.inspection]
        assert w.rule is not None  # noqa: S101
        found = compare.with_person(shown[w.run], said["people"], w.rule, w.width, w.height, complete=said["complete"])
        where = {"inspection": w.inspection, "run": w.run, "review": said["id"]}
        lines += [(where, row) for row in found]
    return {
        "method": METHOD,
        "worker_rules": rules,
        "answers": "corrected" if corrected else "first",
        "photos_compared": len(used),
        "photos_not_checked_completely": [w.inspection for w in used if not answers[w.inspection]["complete"]],
        "photos_without_an_answer": [w.inspection for w in wanted if w.inspection not in answers],
        "photos_without_a_policy": [w.inspection for w in wanted if w.inspection in answers and not w.rule],
        "numbers": compare.count(lines) if used else None,
        "why_no_numbers": None if used else NO_POLICY if answers else NOBODY if wanted else NO_RESULT,
        "workers": [where | vars(row) for where, row in lines],
    }


def two_runs(c: Connection, inspection: UUID, left: tuple[UUID, str], right: tuple[UUID, str]) -> dict[str, Any] | None:
    """Two finished runs of one photo, or one run under two versions of the worker rules. None: one is missing."""
    known = {w.run: w for w in cases(c, inspection=inspection)}
    if left[0] not in known or right[0] not in known:
        return None
    a, b = known[left[0]], known[right[0]]
    if a.rule is None:
        return {"policy_version": None, "numbers": None, "why_no_numbers": NO_POLICY}
    pairs = compare.two_sides(sides(c, [a], left[1])[a.run], sides(c, [b], right[1])[b.run], a.rule)
    found = [{"left": p.left, "right": p.right} for p in pairs]
    return {
        "left": {"detector": a.detector, "worker_rules": left[1]},
        "right": {"detector": b.detector, "worker_rules": right[1]},
        "policy_version": a.policy_version,
        "numbers": {
            "both_found": compare.number([f for f in found if f["left"] and f["right"]]),
            "only_left": compare.number([f for f in found if not f["right"]]),
            "only_right": compare.number([f for f in found if not f["left"]]),
            "different_decision": compare.number(
                [f for f, p in zip(found, pairs, strict=True) if p.left and p.right and p.left_says is not p.right_says]
            ),
        },
        "why_no_numbers": None,
        "workers": [vars(p) for p in pairs],
    }
