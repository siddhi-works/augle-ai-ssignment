"""Questions in plain words. A language model only chooses from the menu below; everything else is ordinary code.

It never writes SQL, never sees a result and never writes a number: the sentences and their numbers are made here.
So a wrong choice gives the right answer to another question, and the answer always says which question that was.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import Field, ValidationError, model_validator
from sqlalchemy import Connection

from assure import checks, replay
from assure.compare import number
from assure.contract import PolicyRule, Record, Result
from assure.evidence import APPLIED
from assure.store import rows, sites

MEASURES = {  # what can be measured with the answers of a person: (group, name, how it is said)
    "violations": ("violations", "workers", "workers with a violation, as a person saw them"),
    "caught": ("violations", "caught", "violations that the model also called a violation"),
    "sent_to_a_person": ("violations", "sent_to_a_person", "violations that the model sent to a person"),
    "called_ok": ("violations", "called_ok", "violations that the model called OK"),
    "worker_not_found": ("violations", "worker_not_found", "workers with a violation whom the model did not find"),
    "false_alarm": ("fine", "false_alarm", "workers without a violation whom the model called a violation"),
}
WHY_NOT = {
    "not_in_data": "This cannot be answered from the inspections and rules that are stored here.",
    "about_a_person": "The system does not know who the workers are, and it does not judge single people.",
    "changes_something": "The assistant can only read. Changes are made by a person on the pages for it.",
    "not_understood": "I did not understand this as one of the questions I can answer.",
    "unknown_name": "The question names a model or a site that you cannot see here.",
}
SAME_PERSON = "Workers are counted per photo. Somebody who is in two photos counts twice."


class Filter(Record):
    model: str
    site: UUID | None = None
    start: date | None = None  # days on the clock of the site, both included
    end: date | None = None

    @model_validator(mode="after")
    def in_order(self) -> Self:
        if self.start and self.end and self.end < self.start:
            raise ValueError("the end is before the start")
        return self


class Decisions(Filter):
    do: Literal["decisions"]
    result: Result


class Measure(Filter):
    do: Literal["measure"]
    what: Literal["violations", "caught", "sent_to_a_person", "called_ok", "worker_not_found", "false_alarm"]


class TryRule(Filter):
    do: Literal["try_rule"]
    rule: PolicyRule


class FindClause(Record):
    do: Literal["clause"]
    words: str = Field(min_length=2, max_length=200)
    on: date | None = None


class Refuse(Record):
    do: Literal["refuse"]
    why: Literal["not_in_data", "about_a_person", "changes_something", "not_understood"]


class Plan(Record):
    steps: tuple[Annotated[Decisions | Measure | TryRule | FindClause | Refuse, Field(discriminator="do")], ...] = (
        Field(min_length=1, max_length=3)
    )

    @model_validator(mode="after")
    def refuses_alone(self) -> Self:
        if len(self.steps) > 1 and any(isinstance(s, Refuse) for s in self.steps):
            raise ValueError("a refusal stands alone")
        return self


class Question(Record):
    question: str = Field(min_length=3, max_length=500)


@dataclass(frozen=True)
class Menu:
    """All that a language model gets to see besides the question: names, no results."""

    models: dict[str, str]  # {name: fingerprint}
    sites: dict[UUID, str]
    today: date


Planner = Callable[[str, Menu], str]  # gives back a plan as JSON text, which nobody trusts


def menu(c: Connection, models: dict[str, str]) -> Menu:
    """Today is the day on the clock of the sites, which begins in Kolkata five and a half hours before UTC."""
    (now,) = rows(c, "select coalesce(max((now() at time zone timezone)::date), current_date) as today from site")
    return Menu(models, {s["id"]: s["name"] for s in sites(c)}, now["today"])


def many(n: int, one: str, more: str) -> str:
    return f"{n} {one if n == 1 else more}"


def refusal(why: str) -> dict[str, Any]:
    return {"refused": WHY_NOT[why], "parts": []}


def _where(step: Filter, menu: Menu) -> str:
    """The question as it was understood, in words."""
    place = f"at {menu.sites[step.site]}" if step.site else "at all your sites"
    if step.start and step.end:
        when = f"on {step.start}" if step.start == step.end else f"from {step.start} to {step.end}"
    else:
        when = f"since {step.start}" if step.start else f"until {step.end}" if step.end else "on all days"
    return f"model {step.model}, {place}, {when}"


def _decisions(c: Connection, step: Decisions, wanted: Sequence[checks.Case]) -> dict[str, Any]:
    known = {w.run: w for w in wanted}
    found = rows(
        c,
        "select e.run_id, e.person_id, d.result from evidence e left join lateral ("
        "   select result from decision where evidence_id = e.id and purpose = 'applied' order by decided_at desc limit 1"
        " ) d on true where e.run_id = any (:r) and e.rules_version = :v order by e.run_id, e.id",
        r=list(known),
        v=APPLIED,
    )

    def those(result: str | None) -> dict[str, Any]:
        lines = [f for f in found if f["result"] == result]
        return number(
            [{"inspection": known[f["run_id"]].inspection, "run": f["run_id"], "box": f["person_id"]} for f in lines]
        )

    hits, open_ = those(step.result.value), those(None)
    words = {Result.OK: "called OK", Result.VIOLATION: "called a violation", Result.CHECK: "sent to a person"}
    say = f"{hits['count']} of {len(found)} workers whom the model found were {words[step.result]}."
    notes = [SAME_PERSON, replay.LIMIT]
    if open_["count"]:
        notes.append(f"{many(open_['count'], 'worker has', 'workers have')} no decision yet.")
    return {"say": say, "numbers": {step.result.value: hits, "without_a_decision": open_}, "notes": notes}


def _measure(c: Connection, step: Measure, wanted: Sequence[checks.Case]) -> dict[str, Any]:
    found = checks.against_person(c, wanted, APPLIED, corrected=False)
    if found["numbers"] is None:
        return {"say": f"There is no number for this. {found['why_no_numbers']}", "numbers": {}, "notes": []}
    group, name, words = MEASURES[step.what]
    numbers = found["numbers"][group]
    hit = numbers[name]
    everyone = numbers["workers"]
    unclear = number(numbers["unclear_link"]["cases"] + numbers["not_claimed"]["cases"])
    whole = "" if step.what == "violations" else f" of {everyone['count']}"
    say = f"{hit['count']}{whole}: {words}."
    notes = [
        f"Measured on {many(found['photos_compared'], 'photo', 'photos')} that a person checked before seeing the model.",
        SAME_PERSON,
    ]
    if unclear["count"]:
        notes.append(
            f"For {unclear['count']} of these {everyone['count']} workers it is not clear whether the model found them."
        )
    if left := len(found["photos_without_an_answer"]):
        notes.append(f"{many(left, 'photo is', 'photos are')} not in it, because nobody has checked them.")
    if left := len(found["photos_not_checked_completely"]):
        notes.append(f"In {many(left, 'photo', 'photos')} the person did not check everything.")
    return {"say": say, "numbers": {step.what: hit, "of": everyone, "not_clear": unclear}, "notes": notes}


def _try_rule(c: Connection, step: TryRule, wanted: Sequence[checks.Case]) -> dict[str, Any]:
    found = replay.over(c, wanted, step.rule, APPLIED)
    everyone = found["changed"]["count"] + sum(n["count"] for n in found["same"].values())
    groups = [" or ".join(k.value.replace("_", " ") for k in group) for group in step.rule.requires]
    say = f"With the rule “{', and '.join(groups)}” {found['changed']['count']} of {everyone} workers would change."
    turns = {f"{g['real']} to {g['trial']}": {"count": g["count"], "cases": g["cases"]} for g in found["groups"]}
    return {
        "say": say,
        "numbers": {"changed": found["changed"]} | turns,
        "notes": ["This is only a trial. No real decision changes.", replay.LIMIT, SAME_PERSON],
    }


# ---------------------------------------------------------------- clauses
def find_clauses(c: Connection, words: str, on: date | None, most: int = 3) -> list[dict[str, Any]]:
    """The best clauses with the days on which they counted. On a day of change both versions are given."""
    found = rows(
        c,
        "with q as (select plainto_tsquery('english', :words) as every,"
        "   cast(replace(cast(plainto_tsquery('english', :words) as text), '&', '|') as tsquery) as some),"
        " used as (select clause_id, min(valid_from) as valid_from,"
        "   case when bool_or(valid_until is null) then null else max(valid_until) end as valid_until,"
        "   bool_or(cast(:on as date) is null or exists (select 1 from site s"
        "     where (v.site_id is null or s.id = v.site_id)"
        "     and v.valid_from at time zone s.timezone < cast(:on as date) + 1"
        "     and (v.valid_until is null or v.valid_until at time zone s.timezone > cast(:on as date)))) as fits"
        "   from policy_version v group by clause_id)"
        " select t.id, t.document, t.document_version, t.section, t.page, t.body, u.valid_from, u.valid_until,"
        " u.clause_id is not null as has_dates, t.words @@ q.every as all_words from clause t cross join q"
        " left join used u on u.clause_id = t.id where t.words @@ q.some and coalesce(u.fits, true)"
        " order by all_words desc, ts_rank(t.words, q.some) desc, has_dates desc, t.id limit :most",
        words=words,
        on=on,
        most=most,
    )
    return [dict(f) for f in found]


def _clause(c: Connection, step: FindClause) -> dict[str, Any]:
    found = find_clauses(c, step.words, step.on)
    when = f" for {step.on}" if step.on else ""
    if not found:
        return {
            "say": f"No clause{when} contains these words: {step.words}.",
            "numbers": {},
            "notes": [],
            "clauses": [],
        }
    best = found[0]
    notes = []
    start = f"The clause{when} with these words"
    if not best["all_words"]:  # words are compared, not meanings: this one can be about something else
        start = f"No clause{when} contains all of these words. The nearest one, which may not answer the question"
    if not best["has_dates"]:
        notes.append("For your sites nobody has stored from when to when this clause counts.")
    name = f"{best['document']}, version {best['document_version']}, {best['section']}"
    return {
        "say": f"{start}: “{best['body']}” ({name}).",
        "numbers": {},
        "notes": notes,
        "clauses": found,
    }


# ---------------------------------------------------------------- from a plan to an answer
def answer(c: Connection, plan: Plan, menu: Menu) -> dict[str, Any]:
    for step in plan.steps:
        if isinstance(step, Refuse):
            return refusal(step.why)
        if isinstance(step, Filter) and (step.model not in menu.models or (step.site and step.site not in menu.sites)):
            return refusal("unknown_name")  # otherwise "0 violations" would be said about a site that is only invisible
    parts = []
    for step in plan.steps:
        if isinstance(step, FindClause):
            part = {"understood_as": f"search the rules for: {step.words}"} | _clause(c, step)
        else:
            assert isinstance(step, Filter)  # noqa: S101
            only: dict[str, Any] = {
                "detector": menu.models[step.model],
                "site": step.site,
                "start": step.start,
                "end": step.end,
            }
            wanted = checks.cases(c, **only)
            open_ = checks.unfinished(c, **only)
            part = {"understood_as": f"{step.do.replace('_', ' ')}: {_where(step, menu)}"}
            if not wanted:
                part |= {"say": "No photo with a finished result fits this question.", "numbers": {}, "notes": []}
            elif isinstance(step, Decisions):
                part |= _decisions(c, step, wanted)
            elif isinstance(step, Measure):
                part |= _measure(c, step, wanted)
            elif isinstance(step, TryRule):
                part |= _try_rule(c, step, wanted)
            if open_:
                part["notes"] = [
                    *part["notes"],
                    f"{many(len(open_), 'photo has', 'photos have')} no result of this model yet.",
                ]
        parts.append(part)
    return {"refused": None, "parts": parts}


def ask(c: Connection, text: str, menu: Menu) -> dict[str, Any]:
    """What the language model sends back is only text from outside: whatever does not fit the menu is a refusal."""
    try:
        plan = Plan.model_validate_json(text)
    except ValidationError:
        return refusal("not_understood")
    return answer(c, plan, menu)
