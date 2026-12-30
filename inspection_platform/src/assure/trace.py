"""One worker with everything behind the decision. Each case of a number can be opened here."""

from typing import Any
from uuid import UUID

from sqlalchemy import Connection

from assure import compare, policy, receipt, reviews
from assure.checks import Case, sides
from assure.contract import CheckedPerson
from assure.evidence import APPLIED
from assure.store import ITEMS, one, policy_for, rows


def _about(c: Connection, case: Case) -> dict[str, Any]:
    found = one(
        c,
        "select i.id as inspection, i.external_key, i.captured_at, s.name as site, s.timezone, m.sha256 as photo,"
        " m.width, m.height, r.id as run, r.source, d.name as model, d.sha256 as model_sha256, x.device, x.milliseconds"
        " from run r join run_result x on x.run_id = r.id join inspection i on i.id = r.inspection_id"
        " join site s on s.id = i.site_id join media m on m.id = i.media_id join detector d on d.sha256 = r.detector_sha256"
        " where r.id = :r",
        r=case.run,
    )
    assert found is not None  # noqa: S101
    return {**found, "photo_address": f"/inspections/{case.inspection}/photo"}


def _rule(c: Connection, version: UUID) -> dict[str, Any]:
    """One version of a rule with the text it comes from."""
    found = one(
        c,
        "select v.name, v.version, v.rule, v.valid_from, v.valid_until, t.document, t.document_version, t.section, t.page,"
        " t.body from policy_version v join clause t on t.id = v.clause_id where v.id = :v",
        v=version,
    )
    assert found is not None  # noqa: S101
    return dict(found)


def rule_of(c: Connection, inspection: UUID) -> dict[str, Any] | None:
    """The rule for the day of the photo, looked up now. A saved decision may come from an earlier one."""
    version = policy_for(c, inspection)
    return _rule(c, version["id"]) if version else None


def _seen(c: Connection, case: Case, rules: str, box: UUID) -> dict[str, Any] | None:
    e = one(
        c,
        "select * from evidence where run_id = :r and rules_version = :v and person_id = :p",
        r=case.run,
        v=rules,
        p=box,
    )
    if e is None:
        return None
    links = {"person": e["person_id"]} | {i: e[f"{i}_id"] for i in ITEMS}
    boxes = {
        o["id"]: {"id": o["id"], "score": o["score"], "box": [o["x1"], o["y1"], o["x2"], o["y2"]]}
        for o in rows(c, "select * from observation where id = any (:o)", o=[v for v in links.values() if v])
    }
    decision = one(
        c,
        "select result, reasons, code_version, decided_at, policy_version_id from decision where evidence_id = :e"
        " and purpose = 'applied' order by decided_at desc limit 1",
        e=e["id"],
    )
    return {
        "person": boxes[e["person_id"]],
        "items": {i: {"seen": e[i], "box": boxes.get(links[i])} for i in ITEMS},
        "real_decision": {k: v for k, v in decision.items() if k != "policy_version_id"}
        | {"rule": _rule(c, decision["policy_version_id"])}
        if decision
        else None,
        "why_no_decision": None
        if decision
        else "These worker rules decide nothing."
        if rules != APPLIED
        else "Not made yet.",
    }


def _matching(found: list[compare.Row], tap: UUID | None, box: UUID | None) -> compare.Row | None:
    return next((row for row in found if (row.tap == tap if tap else row.tap is None and row.box == box)), None)


def worker(
    c: Connection, case: Case, rules: str, *, box: UUID | None, review: UUID | None, tap: UUID | None
) -> dict[str, Any] | None:
    """None: this run has no such worker. With `review` the row is worked out in the same way as for the numbers."""
    seen = _seen(c, case, rules, box) if box else None
    if (box and seen is None) or (tap and not review) or not (box or tap):
        return None
    said: dict[str, Any] | None = None
    if review:
        answer = next((r for r in reviews.all_of(c, case.inspection) if r["id"] == review), None)
        if answer is None or case.rule is None:
            return None
        side = sides(c, [case], rules)[case.run]
        found = compare.with_person(
            side, answer["people"], case.rule, case.width, case.height, complete=answer["complete"]
        )
        row = _matching(found, tap, box)
        if row is None or (tap and box != row.box):
            return None
        person: CheckedPerson | None = next((p for p in answer["people"] if p.id == tap), None)
        about = {k: answer[k] for k in ("id", "revision", "blind", "complete", "saved_at")}
        said = {"review": about, "person": person, "outcome": row.outcome, "same_reason": row.same_reason}
        if person:
            said["says"] = policy.decide(person.evidence(), case.rule)
    return {
        "about": _about(c, case),
        "worker_rules": rules,
        "rule": rule_of(c, case.inspection),
        "model_saw": seen,
        "person_said": said,
    }


def receipt_of(c: Connection, case: Case) -> dict[str, Any]:
    """Names, places and addresses are left out on purpose: a receipt is made to be passed on."""
    about = one(
        c,
        "select i.id as inspection, i.captured_at, m.sha256 as photo, d.sha256, d.manifest, x.boxes, x.finished_at, x.device"
        " from run r join run_result x on x.run_id = r.id join inspection i on i.id = r.inspection_id"
        " join media m on m.id = i.media_id join detector d on d.sha256 = r.detector_sha256 where r.id = :r",
        r=case.run,
    )
    assert about is not None  # noqa: S101
    found = rows(c, "select * from observation where run_id = :r order by ordinal", r=case.run)
    lines = rows(
        c,
        "select e.*, d.result, d.reasons, d.code_version, d.decided_at, d.policy_version_id from evidence e left join lateral ("
        "   select * from decision where evidence_id = e.id and purpose = 'applied' order by decided_at desc limit 1"
        " ) d on true where e.run_id = :r and e.rules_version = :v order by e.id",
        r=case.run,
        v=APPLIED,
    )
    made_with = {
        e["policy_version_id"] for e in lines if e["result"]
    }  # one version: a run is always decided as a whole
    assert len(made_with) < 2  # noqa: S101
    seen = [*ITEMS, *(f"{i}_id" for i in ITEMS)]
    corners = ("x1", "y1", "x2", "y2")
    return receipt.seal(
        {
            "inspection": about["inspection"],
            "run": case.run,
            "captured_at": about["captured_at"].isoformat(),
            "finished_at": about["finished_at"].isoformat(),
            "device": about["device"],
            "photo": about["photo"],
            "model": {"sha256": about["sha256"], "manifest": about["manifest"]},
            "boxes": about["boxes"],
            "found": [
                {k: o[k] for k in ("id", "kind", "score", "colour_ok")} | {"box": {k: o[k] for k in corners}}
                for o in found
            ],
            "worker_rules": APPLIED,
            "evidence": [{"person": e["person_id"]} | {k: e[k] for k in seen} for e in lines],
            "policy": _rule(c, made_with.pop()) if made_with else rule_of(c, case.inspection),
            "decisions": [
                {"person": e["person_id"], "decided_at": e["decided_at"].isoformat()}
                | {k: e[k] for k in ("result", "reasons", "code_version")}
                for e in lines
                if e["result"]
            ],
        }
    )
