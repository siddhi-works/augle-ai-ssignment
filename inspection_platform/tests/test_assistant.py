"""The assistant without a language model: what the menu can do, and what happens with nonsense or bad intent."""

import json
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import text

from tests.conftest import Place
from tests.test_inspections import World, running, world
from tests.test_replay import company
from tests.test_reviews import answer, person, send
from tests.test_trace import numbers, reviewed

__all__ = ["running", "world"]  # fixtures
VIOLATIONS = {"do": "decisions", "model": "photo-pair", "result": "violation"}


def run(world: World, *steps: dict[str, Any], who: dict[str, str] | None = None) -> Any:
    return world.http.post("/api/plan", json={"steps": steps}, headers=who or world.person("manager"))


def say(world: World, *steps: dict[str, Any]) -> list[str]:
    answer = run(world, *steps)
    assert answer.status_code == 200, answer.text
    return [part["say"] for part in answer.json()["parts"]]


def with_model(world: World, reply: Any, question: str = "How many violations?") -> Any:
    def planner(question: str, menu: object) -> str:
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    world.http.app.state.planner = planner  # type: ignore[attr-defined]
    return world.http.post("/api/ask", json={"question": question}, headers=world.person("manager"))


# ---------------------------------------------------------------- right answers
def test_each_number_in_a_sentence_comes_with_its_workers(world: World) -> None:
    reviewed(world)
    measures = ("violations", "caught", "worker_not_found", "false_alarm")
    steps = [{"do": "measure", "model": "photo-pair", "what": what} for what in measures]
    said = [part for step in steps for part in run(world, step).json()["parts"]]
    assert [p["say"].split(":")[0] for p in said] == [
        "1",
        "0 of 1",
        "1 of 1",
        "1 of 2",
    ]
    said += run(
        world, VIOLATIONS, {"do": "try_rule", "model": "photo-pair", "rule": {"requires": [["hard_hat"]]}}
    ).json()["parts"]
    assert said[-2]["say"].startswith("2 of 3 workers") and "1 of 3 workers would change" in said[-1]["say"]
    for part in said:
        for name, n in numbers(part["numbers"]):
            assert n["count"] == len(n["cases"]), name
        first = next(iter(part["numbers"].values()))["count"]
        assert str(first) in part["say"].replace(":", " ").split()


def test_the_numbers_are_the_same_as_in_the_report(world: World) -> None:
    reviewed(world)
    report = world.http.get("/api/summary?model=photo-pair", headers=world.person("manager")).json()["numbers"]
    (part,) = run(world, {"do": "measure", "model": "photo-pair", "what": "worker_not_found"}).json()["parts"]
    assert part["numbers"]["worker_not_found"] == report["violations"]["worker_not_found"]


def test_a_day_is_a_day_on_the_clock_of_the_site(world: World) -> None:
    """00:15 in Kolkata on the 30th is still the 29th in UTC."""
    reviewed(world)
    with world.owner.begin() as c:
        c.execute(text("update site set timezone = 'Asia/Kolkata' where id = :s"), {"s": world.place.site})
    early = world.upload(world.person("inspector"), model=["photo-pair"], captured_at="2026-12-30T00:15:00+05:30")
    assert early.status_code == 201
    worker = world.person("worker")
    assert world.result(worker, world.take(worker, "photo-pair")).status_code == 200
    menu = {"model": "photo-pair", "do": "try_rule", "rule": {"requires": [["hard_hat"]]}}
    for day, fits in (("2026-12-29", False), ("2026-12-30", True)):
        (part,) = run(world, menu | {"start": day, "end": day}).json()["parts"]
        assert part["say"].startswith("No photo") is not fits, day


def test_no_number_is_said_when_nobody_checked(world: World) -> None:
    number = world.upload(world.person("inspector"), model=["photo-pair"]).json()["id"]
    step = {"do": "measure", "model": "photo-pair", "what": "caught"}
    (part,) = run(world, step).json()["parts"]
    assert part["say"].startswith("No photo") and "1 photo has no result" in part["notes"][0] and number
    worker = world.person("worker")
    assert world.result(worker, world.take(worker, "photo-pair")).status_code == 200
    (part,) = run(world, step).json()["parts"]
    assert part["say"].startswith("There is no number for this.") and part["numbers"] == {}


# ---------------------------------------------------------------- clauses
def test_a_clause_is_given_with_the_days_on_which_it_counted(world: World) -> None:
    """Invented rules about ladders: an old and a new version, and one that nobody has dated."""
    texts = {
        "1": ("Ladders are tied at the top.", "2026-01-01", "2026-07-01"),
        "2": ("Ladders are tied at the top and at the foot.", "2026-07-01", None),
        "3": ("Ladders are stored in the yard.", None, None),
    }
    with world.owner.begin() as c:
        for version, (body, start, end) in texts.items():
            place = {"o": world.place.organisation, "v": version}
            clause = c.execute(
                text(
                    "insert into clause (organisation_id, document, document_version, section, body)"
                    " values (:o, 'Ladders', :v, '7.1', :b) returning id"
                ),
                place | {"b": body},
            ).scalar_one()
            if start:
                c.execute(
                    text(
                        "insert into policy_version (organisation_id, name, version, rule, valid_from, valid_until,"
                        " clause_id, approved_by) values (:o, 'ladders', :v, '{}', :a, :b, :c, :m)"
                    ),
                    place | {"a": start, "b": end, "c": clause, "m": world.place.member},
                )

    def search(words: str, on: str | None = None) -> Any:
        return run(world, {"do": "clause", "words": words, "on": on}).json()["parts"][0]

    old, new = search("tied ladder", "2026-03-01"), search("tied ladder", "2026-08-01")
    assert (old["clauses"][0]["document_version"], new["clauses"][0]["document_version"]) == ("1", "2")
    assert "2" not in {x["document_version"] for x in old["clauses"]}
    undated = search("ladders in the yard", "2026-03-01")
    assert undated["clauses"][0]["document_version"] == "3" and "nobody has stored" in undated["notes"][0]
    assert search("tied ladder")["say"].startswith("The clause with these words")
    assert "may not answer the question" in search("ladders and helicopters")["say"]
    nothing = search("helicopters")
    assert nothing["clauses"] == [] and nothing["say"].startswith("No clause")
    for odd in ("'; drop table clause; --", "the of and", "a & | ! (", "\\"):
        assert run(world, {"do": "clause", "words": odd + "  "}).status_code == 200


# ---------------------------------------------------------------- nothing invented, nothing of others
@pytest.mark.parametrize(
    "reply",
    [
        "There were 12 violations.",
        "",
        "[]",
        {"steps": []},
        {"steps": [VIOLATIONS] * 4},
        {"steps": [VIOLATIONS | {"sql": "select 1"}]},
        {"steps": [VIOLATIONS | {"do": "delete"}]},
        {"steps": [VIOLATIONS | {"result": "12 violations"}]},
        {"steps": [VIOLATIONS | {"start": "2026-12-30", "end": "2026-12-01"}]},
        {"steps": [VIOLATIONS, {"do": "refuse", "why": "not_in_data"}]},
        {"steps": [VIOLATIONS], "say": "There were 12 violations."},
    ],
)
def test_what_does_not_fit_the_menu_is_a_refusal(world: World, reply: Any) -> None:
    answer = with_model(world, reply)
    assert answer.status_code == 200 and "12" not in answer.text
    assert answer.json() == {"refused": "I did not understand this as one of the questions I can answer.", "parts": []}


def test_a_site_that_cannot_be_seen_is_not_answered_with_zero(world: World, sister: Place, stranger: Place) -> None:
    reviewed(world)
    for site in (sister.site, stranger.site, uuid4()):
        said = with_model(world, {"steps": [VIOLATIONS | {"site": str(site)}]}).json()
        assert said["parts"] == [] and "cannot see" in said["refused"]
    assert "cannot see" in with_model(world, {"steps": [VIOLATIONS | {"model": "other"}]}).json()["refused"]
    own = with_model(world, {"steps": [VIOLATIONS | {"site": str(world.place.site)}]}).json()
    assert own["parts"][0]["say"].startswith("2 of 3 workers") and "at Site" in own["parts"][0]["understood_as"]


def test_the_model_sees_names_and_no_results(world: World, sister: Place) -> None:
    number = reviewed(world)
    seen: list[str] = []

    def planner(question: str, menu: object) -> str:
        seen.append(repr(menu))
        return json.dumps({"steps": [{"do": "refuse", "why": "changes_something"}]})

    world.http.app.state.planner = planner  # type: ignore[attr-defined]
    answer = world.http.post("/api/ask", json={"question": "Delete it all"}, headers=world.person("manager"))
    assert "can only read" in answer.json()["refused"]
    assert str(world.place.site) in seen[0] and str(sister.site) not in seen[0] and number not in seen[0]


def test_reports_work_without_a_language_model(world: World) -> None:
    reviewed(world)
    boss = world.person("manager")
    assert world.http.post("/api/ask", json={"question": "How many?"}, headers=boss).status_code == 503
    broken = with_model(world, RuntimeError("secret key abc"))
    assert broken.status_code == 503 and "abc" not in broken.text
    assert world.http.get("/api/summary?model=photo-pair", headers=boss).status_code == 200
    assert say(world, VIOLATIONS)[0].startswith("2 of 3 workers")


def test_workers_that_could_not_be_linked_are_said(world: World) -> None:
    """Two taps in one box: nobody knows whom the model found. "0 not found" alone would sound better than it is."""
    number = company(world)
    bare = {"hard_hat": "not_worn"}
    taps = answer(person(0.1, 0.4, **bare), person(0.2, 0.4, **bare))
    assert send(world, world.person("reviewer"), number, taps).status_code == 201
    (part,) = run(world, {"do": "measure", "model": "photo-pair", "what": "caught"}).json()["parts"]
    open_ = part["numbers"]["not_clear"]
    assert open_["count"] == len(open_["cases"]) > 0
    assert any(f"{open_['count']} of these 2 workers" in note for note in part["notes"])


def test_a_clause_counts_from_midnight_on_the_clock_of_the_site(world: World) -> None:
    with world.owner.begin() as c:
        c.execute(text("update site set timezone = 'Asia/Kolkata' where id = :s"), {"s": world.place.site})
        c.execute(
            text(
                "insert into policy_version (organisation_id, name, version, rule, valid_from, valid_until, clause_id,"
                " approved_by) values (:o, 'clothing', '1', '{}', '2026-01-01 00:00+05:30', '2026-07-01 00:00+05:30', :c, :m)"
            ),
            {"o": world.place.organisation, "c": world.place.policy_clause, "m": world.place.member},
        )
    fits = {
        day: bool(run(world, {"do": "clause", "words": "vest", "on": day}).json()["parts"][0]["clauses"])
        for day in ("2025-12-31", "2026-01-01", "2026-06-30", "2026-07-01")
    }
    assert list(fits.values()) == [False, True, True, False]
