"""What people say about a photo. An answer is never changed: a correction is a new revision, the first one stays."""

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, text

from assure.contract import CheckedPerson, NewReview
from assure.store import ConflictError, one, photo_size, rows


def has_answered(c: Connection, inspection: UUID, reviewer: UUID) -> bool:
    found = one(
        c,
        "select exists (select 1 from review where inspection_id = :i and reviewer_id = :m) as yes",
        i=inspection,
        m=reviewer,
    )
    return bool(found and found["yes"])


def _people(c: Connection, reviews: Sequence[UUID]) -> dict[UUID, tuple[CheckedPerson, ...]]:
    found: dict[UUID, list[CheckedPerson]] = {r: [] for r in reviews}
    for t in rows(
        c,
        "select review_id, id, x, y, unsure, hard_hat, safety_vest, hivis_jacket from tap"
        " where review_id = any (:r) order by x, id",
        r=list(reviews),
    ):
        found[t["review_id"]].append(CheckedPerson.model_validate({k: v for k, v in t.items() if k != "review_id"}))
    return {r: tuple(people) for r, people in found.items()}


def _already_saved(c: Connection, inspection: UUID, reviewer: UUID, new: NewReview) -> int | None:
    """The revision, if exactly this was saved before. None: it can be added. Everything else is a conflict."""
    last = one(
        c,
        "select id, revision, complete, reason from review where inspection_id = :i and reviewer_id = :m"
        " order by revision desc limit 1",
        i=inspection,
        m=reviewer,
    )
    if (last["revision"] if last else 0) == new.base:
        return None
    if last and last["revision"] == new.base + 1 and (last["complete"], last["reason"]) == (new.complete, new.reason):
        saved = {p.id: p for p in _people(c, [last["id"]])[last["id"]]}
        if saved == {p.id: p for p in new.people}:
            return new.base + 1
    raise ConflictError("Another answer of yours was saved in the meantime. Load the photo again.")


def save(c: Connection, inspection: UUID, reviewer: UUID, new: NewReview) -> tuple[int, bool] | None:
    """(revision, is it new). None: this inspection is not visible. The same answer sent twice is one answer.

    Only for reviewers: they see no result before their first answer, so the first answer is blind.
    """
    about = photo_size(c, inspection)
    if about is None:
        return None
    if known := _already_saved(c, inspection, reviewer, new):
        return known, False
    added = one(
        c,
        "insert into review (organisation_id, site_id, inspection_id, reviewer_id, revision, blind, complete, width,"
        " height, reason) values (:o, :s, :i, :m, :n, :blind, :complete, :w, :h, :reason)"
        " on conflict (inspection_id, reviewer_id, revision) do nothing returning id",
        **about,
        i=inspection,
        m=reviewer,
        n=new.base + 1,
        blind=new.base == 0,
        complete=new.complete,
        reason=new.reason,
    )
    if added is None:  # the same moment, for example a double click: the other one is saved now
        return _already_saved(c, inspection, reviewer, new) or new.base + 1, False
    if new.people:
        c.execute(
            text(
                "insert into tap (id, organisation_id, site_id, review_id, x, y, unsure, hard_hat, safety_vest, hivis_jacket)"
                " values (:id, :o, :s, :r, :x, :y, :unsure, :hard_hat, :safety_vest, :hivis_jacket)"
            ),
            [{"o": about["o"], "s": about["s"], "r": added["id"], **p.model_dump(mode="json")} for p in new.people],
        )
    return new.base + 1, True


def all_of(c: Connection, inspection: UUID) -> list[dict[str, Any]]:
    """Every answer to this photo, the first ones included."""
    found = rows(
        c,
        "select r.id, r.reviewer_id, m.display_name as reviewer, r.revision, r.blind, r.complete, r.reason, r.saved_at"
        " from review r join member m on m.id = r.reviewer_id where r.inspection_id = :i"
        " order by r.saved_at, r.revision",
        i=inspection,
    )
    people = _people(c, [r["id"] for r in found])
    return [{**r, "people": people[r["id"]]} for r in found]


def chosen(c: Connection, inspections: Sequence[UUID], corrected: bool) -> dict[UUID, dict[str, Any]]:
    """One answer per photo: the first blind one, or, if `corrected`, the newest revision of that same reviewer."""
    found = rows(
        c,
        "with first as (select distinct on (inspection_id) inspection_id, reviewer_id from review"
        "   where blind and inspection_id = any (:i) order by inspection_id, saved_at, id)"
        " select distinct on (r.inspection_id) r.inspection_id, r.id, r.revision, r.complete from review r"
        " join first f using (inspection_id, reviewer_id) where :corrected or r.blind"
        " order by r.inspection_id, r.revision desc",
        i=list(inspections),
        corrected=corrected,
    )
    people = _people(c, [r["id"] for r in found])
    return {r["inspection_id"]: {**r, "people": people[r["id"]]} for r in found}
