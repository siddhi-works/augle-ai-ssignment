"""A real PostgreSQL for the tests: a new database for each run of pytest, deleted afterwards."""

import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, create_engine, make_url, text
from sqlalchemy.pool import NullPool

from assure.config import setting
from assure.db import connect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from setup_database import prepare


@dataclass(frozen=True)
class Place:
    organisation: UUID
    site: UUID
    member: UUID
    media: UUID
    inspection: UUID
    policy_clause: UUID
    email: str


@pytest.fixture(scope="session")
def addresses() -> Iterator[tuple[str, str]]:
    name = f"assure_test_{os.getpid()}"
    admin = setting("ASSURE_ADMIN_URL")
    owner, app = (
        make_url(setting(f"ASSURE_{who}_URL")).set(database=name).render_as_string(hide_password=False)
        for who in ("OWNER", "APP")
    )
    prepare(admin, owner, app)
    yield owner, app
    engine = create_engine(admin, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    with engine.connect() as connection:
        connection.execute(text(f"drop database {name} with (force)"))
    engine.dispose()


@pytest.fixture(scope="session")
def owner(addresses: tuple[str, str]) -> Iterator[Engine]:
    engine = connect(addresses[0])
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def app_engine(addresses: tuple[str, str]) -> Iterator[Engine]:
    engine = connect(addresses[1])
    yield engine
    engine.dispose()


def make_place(engine: Engine, organisation: UUID | None = None) -> Place:
    """One site with a member, a photo, an inspection and a policy clause, written by the owner of the tables."""
    with engine.begin() as c:

        def new(table: str, **values: object) -> UUID:
            names = ", ".join(values)
            marks = ", ".join(f":{n}" for n in values)
            return UUID(
                str(
                    c.execute(text(f"insert into {table} ({names}) values ({marks}) returning id"), values).scalar_one()
                )
            )

        mark = uuid4().hex
        org = organisation or new("organisation", name=f"Invented {mark[:6]}", synthetic=True)
        site = new("site", organisation_id=org, name=f"Site {mark[:6]}")
        email = f"{mark}@example.test"
        member = new(
            "member", organisation_id=org, email=email, display_name="Test", role="reviewer", password_hash="none"
        )
        c.execute(text("insert into member_site values (:o, :m, :s)"), {"o": org, "m": member, "s": site})
        media = new(
            "media",
            organisation_id=org,
            site_id=site,
            sha256=mark * 2,
            mime="image/png",
            width=1000,
            height=800,
            content=b"photo",
        )
        inspection = new(
            "inspection",
            organisation_id=org,
            site_id=site,
            media_id=media,
            external_key=mark,
            captured_at="2026-12-30T09:00:00Z",
        )
        clause = new(
            "clause",
            organisation_id=org,
            document="SOP",
            document_version=mark,
            section="4.2",
            body="A vest is required.",
        )
    return Place(org, site, member, media, inspection, clause, email)


@pytest.fixture
def place(owner: Engine) -> Place:
    return make_place(owner)


@pytest.fixture
def stranger(owner: Engine) -> Place:
    return make_place(owner)


@pytest.fixture
def sister(owner: Engine, place: Place) -> Place:
    """Another site of the same organisation."""
    return make_place(owner, place.organisation)
