"""Database access. Every query of a user runs in a scope that comes from the login."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from uuid import UUID

from sqlalchemy import Connection, Engine, create_engine, text


def connect(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5, connect_args={"connect_timeout": 10})


@contextmanager
def scope(engine: Engine, organisation: UUID, sites: Sequence[UUID]) -> Iterator[Connection]:
    """One transaction that sees only these sites of this organisation. The values end with the transaction,
    so a connection that is used again starts without any rights."""
    with engine.begin() as connection:
        connection.execute(
            text("select set_config('app.organisation', :o, true), set_config('app.sites', :s, true)"),
            {"o": str(organisation), "s": ",".join(map(str, sites))},
        )
        yield connection


def revision(engine: Engine) -> str | None:
    """The version of the tables, or None if the database cannot be reached."""
    with engine.connect() as connection:
        return connection.execute(text("select version_num from alembic_version")).scalar_one_or_none()
