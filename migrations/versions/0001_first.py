"""First tables: people, photos, runs, policies, reviews."""

from pathlib import Path

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

SQL = Path(__file__).parents[1] / "sql" / "0001_first.sql"


def upgrade() -> None:
    raw = op.get_bind().connection.driver_connection  # the plain driver: a % in the SQL is only a %
    raw.execute(SQL.read_text(encoding="utf-8"))


def downgrade() -> None:
    raise NotImplementedError("the first version has nothing to go back to: restore a backup or create a new database")
