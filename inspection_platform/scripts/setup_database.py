"""Creates the two roles and the database if they are missing, then brings the tables up to date.

python scripts/setup_database.py            uses the three addresses in .env or in the environment
"""

import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from psycopg import sql
from sqlalchemy import create_engine, make_url
from sqlalchemy.pool import NullPool

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assure.config import setting  # noqa: E402


def prepare(admin: str, owner: str, app: str) -> None:
    target, user = make_url(owner), make_url(app)
    names = [target.database, target.username, user.username]
    database, owner_role, app_role = (sql.Identifier(name or "") for name in names)
    engine = create_engine(admin, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    with engine.connect() as connection:
        raw = connection.connection.driver_connection
        assert raw is not None  # noqa: S101
        raw.execute(
            "select pg_advisory_lock(hashtext('assure setup'))"
        )  # one set-up at a time; ends with the connection
        for url, role in ((target, owner_role), (user, app_role)):
            known = raw.execute("select 1 from pg_roles where rolname = %s", [url.username]).fetchone()
            verb = "alter" if known else "create"
            raw.execute(sql.SQL(verb + " role {} login password {}").format(role, sql.Literal(url.password)))
        if not raw.execute("select rolsuper from pg_roles where rolname = current_user").fetchone()[0]:
            # a hosted database gives no superuser, and only a member of the owner may create a database for it
            raw.execute(sql.SQL("grant {} to current_user with inherit true, set true").format(owner_role))
        if not raw.execute("select 1 from pg_database where datname = %s", [target.database]).fetchone():
            raw.execute(sql.SQL("create database {} owner {}").format(database, owner_role))
        raw.execute(sql.SQL("revoke all on database {} from public").format(database))
        raw.execute(sql.SQL("grant connect on database {} to {}").format(database, app_role))
    engine.dispose()
    config = Config(str(ROOT / "alembic.ini"))
    config.attributes["url"] = owner
    command.upgrade(config, "head")


if __name__ == "__main__":
    prepare(*(setting(f"ASSURE_{who}_URL") for who in ("ADMIN", "OWNER", "APP")))
    print("Database is ready.")
