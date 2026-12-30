"""A receipt can be checked without the database, and a changed one is found out even with a new sum."""

import copy
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from assure import receipt
from tests.samples import chunk, png
from tests.test_inspections import World, running, world
from tests.test_replay import company
from tests.test_reviews import answer, person, send

__all__ = ["running", "world"]  # fixtures
ROOT = Path(__file__).parents[1]
PHOTO = png(extra=chunk(b"tEXt", b"GPS\x0015.49 N"))  # the upload removes the place, the checker has to do the same
Change = Callable[[dict[str, Any]], Any]


@pytest.fixture
def paper(world: World) -> dict[str, Any]:
    number = company(world, PHOTO)
    run = world.look(world.person("manager"), number)["runs"][0]["id"]
    answer = world.http.get(f"/api/runs/{run}/receipt", headers=world.person("inspector"))
    assert answer.status_code == 200 and "attachment" in answer.headers["content-disposition"]
    found: dict[str, Any] = answer.json()
    return found


def wrong(r: dict[str, Any]) -> list[str]:
    return [name for name, mark in receipt.check(r).items() if mark == "WRONG"]


def test_a_fresh_receipt_is_right_in_every_step(paper: dict[str, Any]) -> None:
    done = receipt.check(paper, PHOTO)
    assert set(done.values()) == {"ok"} and len(done) == 7
    assert len(paper["decisions"]) == len(paper["evidence"]) == 3
    assert receipt.check(paper)["the photo is the one that was judged"] == "not checked"
    assert receipt.check(paper, png(shade=77))["the photo is the one that was judged"] == "WRONG"
    assert receipt.check(paper, b"no photo")["the photo is the one that was judged"] == "WRONG"


def test_names_and_addresses_are_not_in_it(paper: dict[str, Any], world: World) -> None:
    text = json.dumps(paper)
    assert "@" not in text and "Site" not in text and str(world.place.organisation) not in text


SUM, MODEL, BOXES, WORKERS, DAY, DECISIONS = receipt.STEPS


@pytest.mark.parametrize(
    ("change", "step"),
    [
        (
            lambda r: r["decisions"][0].update(result="ok" if r["decisions"][0]["result"] != "ok" else "violation"),
            DECISIONS,
        ),
        (lambda r: r["decisions"].pop(), DECISIONS),
        (lambda r: r["decisions"].append(r["decisions"][0]), DECISIONS),
        (lambda r: r["decisions"][0].update(reasons=["other"]), DECISIONS),
        (lambda r: r["policy"]["rule"].update(requires=[["hivis_jacket"]]), DECISIONS),
        (lambda r: r["evidence"][0].update(hard_hat="unclear"), WORKERS),
        (lambda r: r["evidence"].pop(), WORKERS),
        (lambda r: r["found"].pop(), BOXES),
        (lambda r: r["found"].reverse(), BOXES),
        (lambda r: r["found"][0].update(score=0.01), WORKERS),
        (lambda r: r["model"]["manifest"]["cutoffs"].update(person=0.99), MODEL),
        (lambda r: r["policy"].update(valid_from="2027-01-01T00:00:00+00:00"), DAY),
        (lambda r: r["policy"].update(valid_until="2026-02-01T00:00:00+00:00"), DAY),
        (lambda r: r.pop("found"), WORKERS),
        (lambda r: r.update(policy="x"), DECISIONS),
    ],
)
def test_a_change_is_found_even_with_a_new_sum(paper: dict[str, Any], change: Change, step: str) -> None:
    changed = copy.deepcopy(paper)
    change(changed)
    assert SUM in wrong(changed)
    changed["sum"] = receipt.total(changed)
    assert SUM not in wrong(changed) and step in wrong(changed)


def test_what_cannot_be_checked_is_not_called_right(paper: dict[str, Any]) -> None:
    older = copy.deepcopy(paper)
    older["decisions"][0]["code_version"] = "other"
    assert receipt.check(older)[DECISIONS] == "not checked"
    none: dict[str, Any] = copy.deepcopy(paper) | {"policy": None, "decisions": []}
    assert (receipt.check(none)[DAY], receipt.check(none)[DECISIONS]) == ("not checked", "not checked")
    assert receipt.check({"kind": "x"}) == {"this is a receipt that can be read here": "WRONG"}


def test_the_checker_runs_without_a_database(paper: dict[str, Any], tmp_path: Path) -> None:
    file, photo = tmp_path / "r.json", tmp_path / "p.png"
    photo.write_bytes(PHOTO)

    def run(content: str) -> tuple[int, str]:
        file.write_text(content, encoding="utf-8")
        nothing = {"SYSTEMROOT": "C:\\Windows", "ASSURE_APP_URL": "", "ASSURE_OWNER_URL": ""}
        command = [sys.executable, str(ROOT / "scripts" / "check_receipt.py"), str(file), str(photo)]
        done = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path, env=nothing, check=False)  # noqa: S603
        return done.returncode, done.stdout

    code, said = run(json.dumps(paper))
    assert code == 0 and said.count("ok  ") == 7 and "no signature" in said
    assert run(json.dumps(paper | {"boxes": 1}))[0] == 1
    assert run("[]")[0] == run("{")[0] == 2


def test_a_careful_forger_is_not_found_and_the_receipt_says_so(paper: dict[str, Any]) -> None:
    """The honest limit: whoever changes everything so that it fits again passes. Only a signature would help."""
    forged = copy.deepcopy(paper)
    forged["found"], forged["boxes"], forged["evidence"], forged["decisions"] = [], 0, [], []
    forged["sum"] = receipt.total(forged)
    assert wrong(forged) == []
    assert any("not who wrote it" in limit for limit in paper["limits"])


def test_the_receipt_names_the_rule_the_decision_was_made_with(world: World) -> None:
    """A rule of the site that comes later covers the same day. The saved decisions are still those of the first rule."""
    boss = world.person("manager")
    run = world.look(boss, company(world))["runs"][0]["id"]

    def paper() -> dict[str, Any]:
        found: dict[str, Any] = world.http.get(f"/api/runs/{run}/receipt", headers=boss).json()
        assert wrong(found) == [] and receipt.check(found)[DECISIONS] == "ok"
        return found

    with world.owner.begin() as c:
        c.execute(
            text(
                "insert into policy_version (organisation_id, site_id, name, version, rule, valid_from, clause_id, approved_by)"
                " values (:o, :s, 'clothing', 'site', '{\"requires\": [[\"hard_hat\"]]}', '2026-01-01', :c, :m)"
            ),
            {
                "o": world.place.organisation,
                "s": world.place.site,
                "c": world.place.policy_clause,
                "m": world.place.member,
            },
        )
    old = paper()
    assert old["policy"]["version"] == "1"
    box = {"box": old["decisions"][0]["person"]}
    said = world.http.get(f"/api/runs/{run}/worker", params=box, headers=boss).json()
    assert (said["model_saw"]["real_decision"]["rule"]["version"], said["rule"]["version"]) == ("1", "site")
    assert world.http.post(f"/api/runs/{run}/decide", headers=boss).status_code == 200
    assert paper()["policy"]["version"] == "site"


def test_a_reviewer_gets_no_receipt_before_the_own_answer(world: World) -> None:
    number, boss, who = company(world), world.person("manager"), world.person("reviewer")
    address = f"/api/runs/{world.look(boss, number)['runs'][0]['id']}/receipt"
    assert world.http.get(address, headers=who).status_code == 403
    assert send(world, who, number, answer(person())).status_code == 201
    assert world.http.get(address, headers=who).status_code == 200
