"""The SQL for photos, jobs, results and decisions. Reviews and comparisons have their own files.

Every function gets a connection that already has the scope of the login.
The text of the queries is fixed. What comes from outside is always a parameter.
"""

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4, uuid5

from sqlalchemy import Connection, RowMapping, text

from assure import evidence, policy
from assure.contract import (
    Box,
    Evidence,
    Job,
    Kind,
    ModelManifest,
    Observation,
    PolicyRule,
    RunRequest,
    RunResult,
    Seen,
    Source,
    fingerprint,
)
from assure.photos import Photo

LEASE = "5 minutes"
Place = dict[str, UUID]  # {"o": organisation, "s": site}


class ConflictError(Exception):
    """The request does not fit to what is already saved."""


def rows(c: Connection, sql: str, **values: Any) -> list[RowMapping]:
    return list(c.execute(text(sql), values).mappings())


def one(c: Connection, sql: str, **values: Any) -> RowMapping | None:
    return c.execute(text(sql), values).mappings().one_or_none()


# ---------------------------------------------------------------- photos and inspections
def add_inspection(
    c: Connection, place: Place, photo: Photo, captured_at: datetime, key: str, detectors: Sequence[str]
) -> tuple[UUID, bool]:
    """(number of the inspection, is it new). The same key with the same photo is the same inspection, sent twice."""
    c.execute(
        text(
            "insert into media (organisation_id, site_id, sha256, mime, width, height, content, changes)"
            " values (:o, :s, :sha, :mime, :w, :h, :content, :changes) on conflict do nothing"
        ),
        {**place, "sha": photo.sha256, "mime": photo.mime, "w": photo.width, "h": photo.height}
        | {"content": photo.content, "changes": photo.changes},
    )
    media = one(
        c,
        "select id from media where organisation_id = :o and site_id = :s and sha256 = :sha",
        **place,
        sha=photo.sha256,
    )
    assert media is not None  # noqa: S101
    added = one(
        c,
        "insert into inspection (organisation_id, site_id, media_id, external_key, captured_at)"
        " values (:o, :s, :media, :key, :at) on conflict do nothing returning id",
        **place,
        media=media["id"],
        key=key,
        at=captured_at,
    )
    known = added or one(
        c,
        "select id from inspection where organisation_id = :o and site_id = :s and external_key = :key"
        " and media_id = :media and captured_at = :at",
        **place,
        media=media["id"],
        key=key,
        at=captured_at,
    )
    if known is None:
        raise ConflictError("This key was already used for another photo, site or time.")
    for sha in detectors:
        add_run(c, place, known["id"], photo.sha256, sha)
    return known["id"], added is not None


def add_run(c: Connection, place: Place, inspection: UUID, photo: str, detector: str) -> None:
    key = fingerprint(RunRequest(inspection=inspection, photo=photo, manifest=detector, source=Source.LIVE))
    run = one(
        c,
        "insert into run (organisation_id, site_id, inspection_id, detector_sha256, run_key, source)"
        " values (:o, :s, :i, :d, :key, 'live') on conflict do nothing returning id",
        **place,
        i=inspection,
        d=detector,
        key=key,
    )
    if run:
        c.execute(
            text("insert into job (run_id, organisation_id, site_id) values (:r, :o, :s)"), {**place, "r": run["id"]}
        )


# ---------------------------------------------------------------- jobs
def take_job(c: Connection, member: UUID, detectors: Sequence[str]) -> Job | None:
    """The oldest open job this worker can do. A job whose worker went silent is given out again, but not for ever."""
    c.execute(
        text(
            "update job set state = 'failed', lease_until = null, updated_at = now(),"
            " last_error = 'The worker stopped ' || attempts || ' times without an answer.'"
            " where state = 'taken' and lease_until < now() and attempts >= max_attempts"
        )
    )
    taken = one(
        c,
        "update job set state = 'taken', attempts = attempts + 1, fence = fence + 1, taken_by = :member,"
        " lease_until = now() + cast(:lease as interval), updated_at = now()"
        " where run_id = (select j.run_id from job j join run r on r.id = j.run_id"
        "   where r.detector_sha256 = any (:detectors) and j.attempts < j.max_attempts"
        "   and (j.state = 'waiting' or (j.state = 'taken' and j.lease_until < now()))"
        "   order by j.created_at limit 1 for update of j skip locked)"
        " returning run_id, fence, lease_until",
        member=member,
        lease=LEASE,
        detectors=list(detectors),
    )
    if taken is None:
        return None
    about = one(
        c,
        "select r.inspection_id, r.detector_sha256, m.sha256, m.width, m.height from run r"
        " join inspection i on i.id = r.inspection_id join media m on m.id = i.media_id where r.id = :r",
        r=taken["run_id"],
    )
    assert about is not None  # noqa: S101
    return Job(
        run=taken["run_id"],
        inspection=about["inspection_id"],
        detector=about["detector_sha256"],
        photo=about["sha256"],
        width=about["width"],
        height=about["height"],
        fence=taken["fence"],
        lease_until=taken["lease_until"],
    )


def _held(c: Connection, run: UUID, member: UUID, fence: int) -> RowMapping | None:
    """The locked job, if this worker still holds it or has finished it. None: no such job is visible."""
    job = one(
        c,
        "select j.*, r.detector_sha256, m.width, m.height from job j join run r on r.id = j.run_id"
        " join inspection i on i.id = r.inspection_id join media m on m.id = i.media_id"
        " where j.run_id = :r for update of j",
        r=run,
    )
    if job and (job["taken_by"] != member or job["fence"] != fence or job["state"] not in ("taken", "done")):
        raise ConflictError("This job was given to somebody else, or it is closed.")
    return job


def save_result(
    c: Connection, run: UUID, member: UUID, result: RunResult, models: dict[str, ModelManifest]
) -> str | None:
    """Everything or nothing. Sent a second time by the same worker it changes nothing and is no error."""
    job = _held(c, run, member, result.fence)
    if job is None:
        return None
    if job["state"] == "done":
        return "already saved"
    model = models[job["detector_sha256"]]
    for f in result.found:
        if f.kind not in model.finds or f.score < model.lowest_score:
            raise ValueError("a box that this detector cannot give")
        if f.box.x1 < -1 or f.box.y1 < -1 or f.box.x2 > job["width"] + 1 or f.box.y2 > job["height"] + 1:
            raise ValueError("a box outside the photo")
    place = {"o": job["organisation_id"], "s": job["site_id"], "r": run}
    found = [Observation(id=uuid5(run, str(n)), **dict(f)) for n, f in enumerate(result.found)]
    c.execute(
        text(
            "insert into run_result (run_id, organisation_id, site_id, milliseconds, device, boxes)"
            " values (:r, :o, :s, :ms, :device, :boxes)"
        ),
        {**place, "ms": result.milliseconds, "device": result.device, "boxes": len(found)},
    )
    if found:
        c.execute(
            text(
                "insert into observation (id, organisation_id, site_id, run_id, ordinal, kind, score, x1, y1, x2, y2, colour_ok)"
                " values (:id, :o, :s, :r, :n, :kind, :score, :x1, :y1, :x2, :y2, :colour)"
            ),
            [
                {
                    **place,
                    "id": f.id,
                    "n": n,
                    "kind": f.kind.value,
                    "score": f.score,
                    "colour": f.colour_ok,
                    **dict(f.box),
                }
                for n, f in enumerate(found)
            ],
        )
    lines = [
        {**place, "rules": rules, "id": uuid5(run, f"{rules}/{e.person}"), **e.model_dump()}
        for rules in evidence.RULES
        for e in evidence.build(found, model, rules)
    ]
    if lines:
        c.execute(
            text(
                "insert into evidence (id, organisation_id, site_id, run_id, rules_version, person_id, hard_hat, safety_vest,"
                " hivis_jacket, hard_hat_id, safety_vest_id, hivis_jacket_id) values (:id, :o, :s, :r, :rules, :person,"
                " :hard_hat, :safety_vest, :hivis_jacket, :hard_hat_id, :safety_vest_id, :hivis_jacket_id)"
            ),
            lines,
        )
    c.execute(
        text(
            "update job set state = 'done', lease_until = null, last_error = null, updated_at = now() where run_id = :r"
        ),
        {"r": run},
    )
    return "saved"


def observations(c: Connection, run: UUID) -> list[Observation]:
    """The raw boxes in the order of the detector. The rules depend on that order."""
    return [
        Observation(
            id=o["id"],
            kind=o["kind"],
            score=o["score"],
            colour_ok=o["colour_ok"],
            box=Box(x1=o["x1"], y1=o["y1"], x2=o["x2"], y2=o["y2"]),
        )
        for o in rows(c, "select * from observation where run_id = :r order by ordinal", r=run)
    ]


def save_failure(c: Connection, run: UUID, member: UUID, fence: int, error: str, again: bool) -> str | None:
    job = _held(c, run, member, fence)
    if job is None:
        return None
    if job["state"] == "done":
        raise ConflictError("This job is already done.")
    state = "waiting" if again and job["attempts"] < job["max_attempts"] else "failed"
    c.execute(
        text(
            "update job set state = :state, lease_until = null, last_error = :e, updated_at = now() where run_id = :r"
        ),
        {"state": state, "e": error, "r": run},
    )
    return state


# ---------------------------------------------------------------- policy and decisions
# The version that counted when the photo i was taken. The start belongs to it, the end does not. A rule of the site wins.
POLICY_THEN = (
    "select v.id, v.version, v.rule from policy_version v where v.name = :name"
    " and (v.site_id = i.site_id or v.site_id is null) and v.valid_from <= i.captured_at"
    " and (v.valid_until is null or v.valid_until > i.captured_at) order by v.site_id nulls last limit 1"
)


def policy_for(c: Connection, inspection: UUID, name: str = "clothing") -> RowMapping | None:
    return one(
        c,
        f"select p.* from inspection i cross join lateral ({POLICY_THEN}) p where i.id = :i",
        i=inspection,
        name=name,
    )


def decide_run(c: Connection, run: UUID) -> int | None:
    """Applies the policy of the day of the photo. Doing it again adds nothing. None: this run is not visible."""
    about = one(
        c,
        "select organisation_id, site_id, inspection_id from run where id = :r",
        r=run,
    )
    if about is None:
        return None
    version = policy_for(c, about["inspection_id"])
    if version is None:
        raise ConflictError("No policy was valid on the day of this photo.")
    rule, new = PolicyRule.model_validate(version["rule"]), []
    for e in rows(c, "select * from evidence where run_id = :r and rules_version = :v", r=run, v=evidence.APPLIED):
        said = policy.decide(Evidence(person=e["person_id"], **{k: Seen(e[k]) for k in ITEMS}), rule)
        new.append(
            {"o": about["organisation_id"], "s": about["site_id"], "e": e["id"], "p": version["id"]}
            | {"code": policy.CODE_VERSION, "result": said.result.value, "reasons": list(said.reasons)}
        )
    if new:
        c.execute(
            text(
                "insert into decision (organisation_id, site_id, evidence_id, policy_version_id, purpose, code_version,"
                " result, reasons) values (:o, :s, :e, :p, 'applied', :code, :result, :reasons) on conflict do nothing"
            ),
            new,
        )
    return len(new)


# ---------------------------------------------------------------- what the screens show
ITEMS = (Kind.HARD_HAT.value, Kind.SAFETY_VEST.value, Kind.HIVIS_JACKET.value)
# A silent worker is shown as what will happen to its job, even if no other worker asks for one.
STATE = (
    "case when j.state <> 'taken' or j.lease_until >= now() then j.state"
    " when j.attempts >= j.max_attempts then 'failed' else 'waiting' end"
)


def inspections(c: Connection, reviewer: UUID | None = None, most: int = 50) -> list[dict[str, Any]]:
    """For a reviewer the models stay empty until the own answer: two of them would tell that the first one hesitated."""
    found = rows(
        c,
        "select i.id, i.captured_at, i.recorded_at, s.name as site, s.timezone,"
        " to_char(i.captured_at at time zone s.timezone, 'DD Mon YYYY, HH24:MI') as captured_local,"
        " case when cast(:reviewer as uuid) is null or exists (select 1 from review v where v.inspection_id = i.id"
        "   and v.reviewer_id = :reviewer) then"
        f" (select array_agg({STATE} order by d.name) from run r join job j on j.run_id = r.id"
        "   join detector d on d.sha256 = r.detector_sha256 where r.inspection_id = i.id) end as states"
        " from inspection i join site s on s.id = i.site_id order by i.recorded_at desc, i.id limit :most",
        reviewer=reviewer,
        most=most,
    )
    return [dict(r) for r in found]


def inspection(c: Connection, number: UUID) -> dict[str, Any] | None:
    about = one(
        c,
        "select i.id, i.captured_at, i.recorded_at, i.external_key, s.name as site,"
        " s.timezone, m.sha256 as photo,"
        " to_char(i.captured_at at time zone s.timezone, 'DD Mon YYYY, HH24:MI') as captured_local,"
        " m.width, m.height, m.changes from inspection i join site s on s.id = i.site_id join media m on m.id = i.media_id"
        " where i.id = :i",
        i=number,
    )
    if about is None:
        return None
    version = policy_for(c, number)
    runs = rows(
        c,
        f"select r.id, r.source, d.name as detector, d.sha256 as detector_sha256, {STATE} as state, j.attempts,"
        " j.max_attempts, j.last_error, x.milliseconds, x.device, x.boxes, x.finished_at from run r"
        " join detector d on d.sha256 = r.detector_sha256 join job j on j.run_id = r.id"
        " left join run_result x on x.run_id = r.id where r.inspection_id = :i order by d.name",
        i=number,
    )
    return {
        **about,
        "policy": {"version": version["version"], "rule": version["rule"]} if version else None,
        "runs": [{**r, "workers": _workers(c, r["id"], version)} for r in runs],
    }


def _workers(c: Connection, run: UUID, version: RowMapping | None) -> list[dict[str, Any]]:
    lines = rows(
        c,
        "select e.*, d.result, d.reasons, d.code_version from evidence e join observation o on o.id = e.person_id"
        " left join lateral (select result, reasons, code_version from decision where evidence_id = e.id"
        "   and policy_version_id = :p and purpose = 'applied' order by decided_at desc limit 1) d on true"
        " where e.run_id = :r and e.rules_version = :v order by o.x1, o.ordinal",
        r=run,
        p=version["id"] if version else None,
        v=evidence.APPLIED,
    )
    wanted = {e[k] for e in lines for k in ("person_id", *(f"{i}_id" for i in ITEMS)) if e[k]}
    boxes = {
        b["id"]: {"box": [b["x1"], b["y1"], b["x2"], b["y2"]], "score": b["score"]}
        for b in rows(c, "select * from observation where id = any (:ids)", ids=list(wanted))
    }
    return [
        {
            "person": boxes[e["person_id"]],
            "items": {i: {"seen": e[i], **boxes.get(e[f"{i}_id"], {})} for i in ITEMS},
            "result": e["result"],
            "reasons": e["reasons"],
            "code_version": e["code_version"],
        }
        for e in lines
    ]


def photo_size(c: Connection, number: UUID) -> RowMapping | None:
    """Also the test whether this inspection is visible at all."""
    return one(
        c,
        "select i.organisation_id as o, i.site_id as s, m.width as w, m.height as h"
        " from inspection i join media m on m.id = i.media_id where i.id = :i",
        i=number,
    )


def photo(c: Connection, number: UUID) -> RowMapping | None:
    return one(
        c, "select m.content, m.mime from inspection i join media m on m.id = i.media_id where i.id = :i", i=number
    )


def photo_of_job(c: Connection, run: UUID, member: UUID, fence: int) -> RowMapping | None:
    """A worker account sees only the photo of the job it holds."""
    return one(
        c,
        "select m.content, m.mime from job j join run r on r.id = j.run_id join inspection i on i.id = r.inspection_id"
        " join media m on m.id = i.media_id where j.run_id = :r and j.taken_by = :m and j.fence = :f and j.state = 'taken'",
        r=run,
        m=member,
        f=fence,
    )


def sites(c: Connection) -> list[dict[str, Any]]:
    return [dict(r) for r in rows(c, "select id, name, timezone from site order by name")]


def moment_at(c: Connection, site: UUID, local: datetime) -> datetime:
    """The clock time of a site as a moment. PostgreSQL knows all time zones, a small container may not."""
    found = one(
        c, "select cast(:t as timestamp) at time zone timezone as moment from site where id = :s", t=local, s=site
    )
    if found is None:
        raise ConflictError("This site does not exist.")
    moment: datetime = found["moment"]
    return moment


def new_key() -> str:
    return f"upload-{uuid4()}"


def sync_detectors(c: Connection, models: dict[str, ModelManifest]) -> None:
    """Done by the owner of the tables. A detector that is already there stays as it is."""
    for sha, model in models.items():
        c.execute(
            text(
                "insert into detector (sha256, name, manifest) values (:sha, :name, cast(:m as jsonb)) on conflict do nothing"
            ),
            {"sha": sha, "name": model.name, "m": json.dumps(model.model_dump(mode="json"))},
        )
