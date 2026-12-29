"""What the database itself refuses, tried with the rights of the website and not with those of the owner."""

from typing import Any

import pytest
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from assure.db import scope

from .conftest import Place

TABLES = [
    "organisation",
    "site",
    "member_site",
    "media",
    "inspection",
    "run",
    "job",
    "run_result",
    "observation",
    "evidence",
    "clause",
    "policy_version",
    "decision",
    "review",
    "tap",
    "tap_match",
]


def count(connection: Connection, table: str) -> int:
    return int(connection.execute(text(f"select count(*) from {table}")).scalar_one())


def policy(place: Place, start: str, end: str | None = None, site: Any = None, name: str = "hi-vis") -> dict[str, Any]:
    return {
        "o": place.organisation,
        "s": site,
        "n": name,
        "v": start,
        "f": start,
        "u": end,
        "c": place.policy_clause,
        "m": place.member,
    }


POLICY = text(
    "insert into policy_version "
    "(organisation_id, site_id, name, version, rule, valid_from, valid_until, clause_id, approved_by) "
    "values (:o, :s, :n, :v, '{}', :f, :u, :c, :m) returning id"
)


def test_without_a_login_nothing_is_visible(app_engine: Engine, place: Place) -> None:
    with app_engine.begin() as c:
        assert {t: count(c, t) for t in TABLES} == dict.fromkeys(TABLES, 0)


def test_a_login_sees_its_own_site_and_nothing_else(
    app_engine: Engine, place: Place, sister: Place, stranger: Place
) -> None:
    with scope(app_engine, place.organisation, [place.site]) as c:
        assert c.execute(text("select id from inspection")).scalars().all() == [place.inspection]
        assert c.execute(text("select id from media")).scalars().all() == [place.media]
        assert c.execute(text("select id from site")).scalars().all() == [place.site]
        for other in (sister, stranger):
            assert not c.execute(text("select 1 from inspection where id = :i"), {"i": other.inspection}).all()


def test_a_site_of_another_organisation_in_the_list_opens_nothing(
    app_engine: Engine, place: Place, stranger: Place
) -> None:
    with scope(app_engine, place.organisation, [stranger.site]) as c:
        assert count(c, "inspection") == 0


def test_the_rights_end_with_the_transaction(app_engine: Engine, place: Place) -> None:
    for _ in range(12):  # more than the pool holds, so connections come back
        with scope(app_engine, place.organisation, [place.site]) as c:
            assert count(c, "inspection") == 1
        with app_engine.begin() as c:
            assert count(c, "inspection") == 0


def test_nobody_can_write_into_another_site(app_engine: Engine, place: Place, sister: Place) -> None:
    with (
        pytest.raises(DBAPIError, match="row-level security"),
        scope(app_engine, place.organisation, [place.site]) as c,
    ):
        c.execute(
            text(
                "insert into inspection (organisation_id, site_id, media_id, external_key, captured_at) "
                "values (:o, :s, :m, 'x', now())"
            ),
            {"o": place.organisation, "s": sister.site, "m": sister.media},
        )


def test_an_inspection_cannot_use_a_photo_of_another_site(owner: Engine, place: Place, sister: Place) -> None:
    with pytest.raises(IntegrityError), owner.begin() as c:
        c.execute(
            text(
                "insert into inspection (organisation_id, site_id, media_id, external_key, captured_at) "
                "values (:o, :s, :m, 'x', now())"
            ),
            {"o": place.organisation, "s": place.site, "m": sister.media},
        )


def test_the_website_is_not_the_owner_and_cannot_read_passwords(app_engine: Engine, place: Place) -> None:
    with app_engine.begin() as c:
        assert not c.execute(
            text("select rolsuper or rolbypassrls from pg_roles where rolname = current_user")
        ).scalar_one()
        assert not c.execute(
            text("select 1 from pg_tables where schemaname = 'public' and tableowner = current_user")
        ).all()
    with pytest.raises(DBAPIError, match="permission denied"), scope(app_engine, place.organisation, [place.site]) as c:
        c.execute(text("select password_hash from member"))


def test_the_login_door_gives_only_one_address(app_engine: Engine, place: Place) -> None:
    with app_engine.begin() as c:
        row = c.execute(text("select * from find_login(:e)"), {"e": place.email.upper()}).one()
        assert (row.member_id, row.organisation_id, row.sites) == (place.member, place.organisation, [place.site])
        assert not c.execute(text("select * from find_login('%')")).all()


@pytest.mark.parametrize(
    "change", ["update inspection set external_key = 'new'", "delete from inspection", "delete from media"]
)
def test_facts_are_never_changed_not_even_by_the_owner(owner: Engine, place: Place, change: str) -> None:
    with pytest.raises(DBAPIError, match="never changed"), owner.begin() as c:
        c.execute(text(change))


def test_the_same_inspection_sent_twice_is_one(app_engine: Engine, place: Place) -> None:
    again = text(
        "insert into inspection (organisation_id, site_id, media_id, external_key, captured_at) "
        "select organisation_id, site_id, media_id, external_key, captured_at from inspection on conflict do nothing"
    )
    with scope(app_engine, place.organisation, [place.site]) as c:
        assert c.execute(again).rowcount == 0
        assert count(c, "inspection") == 1


def test_two_versions_of_a_rule_are_never_valid_together(owner: Engine, place: Place) -> None:
    with owner.begin() as c:
        c.execute(POLICY, policy(place, "2026-01-01", "2026-06-01"))
        c.execute(POLICY, policy(place, "2026-06-01"))  # starts in the moment the first one ends
        c.execute(POLICY, policy(place, "2026-03-01", site=place.site))  # a rule for one site may exist beside it
        c.execute(POLICY, policy(place, "2026-03-01", name="hats"))
    with pytest.raises(IntegrityError), owner.begin() as c:
        c.execute(POLICY, policy(place, "2026-05-31", "2026-06-02"))


@pytest.mark.parametrize(
    "change", ["rule = '{\"a\": 1}'", "valid_from = '2025-01-01'", "valid_until = '2027-01-01', version = 'x'"]
)
def test_a_policy_can_only_be_ended_once(owner: Engine, app_engine: Engine, place: Place, change: str) -> None:
    with owner.begin() as c:
        number = c.execute(POLICY, policy(place, "2026-01-01")).scalar_one()
    with pytest.raises(DBAPIError, match="only be given an end"), owner.begin() as c:
        c.execute(text(f"update policy_version set {change} where id = :i"), {"i": number})
    end = text("update policy_version set valid_until = :u where id = :i")
    with scope(app_engine, place.organisation, [place.site]) as c:
        assert c.execute(end, {"i": number, "u": "2026-12-31"}).rowcount == 1
    with (
        pytest.raises(DBAPIError, match="only be given an end"),
        scope(app_engine, place.organisation, [place.site]) as c,
    ):
        c.execute(end, {"i": number, "u": "2027-12-31"})


def test_words_of_a_clause_are_found_in_another_form(app_engine: Engine, place: Place) -> None:
    with scope(app_engine, place.organisation, [place.site]) as c:

        def find(words: str) -> int:
            query = text("select 1 from clause where words @@ websearch_to_tsquery('english', :q)")
            return len(c.execute(query, {"q": words}).all())

        assert (find("vests"), find("requires vest"), find("gloves")) == (1, 1, 0)


def test_every_table_with_an_organisation_has_row_rules(owner: Engine) -> None:
    open_tables = text(
        "select c.relname from pg_class c join pg_attribute a on a.attrelid = c.oid and a.attname = 'organisation_id' "
        "where c.relkind = 'r' and c.relnamespace = 'public'::regnamespace and not c.relrowsecurity"
    )
    with owner.begin() as c:
        assert c.execute(open_tables).scalars().all() == []
