"""Changes the database as its owner. The application itself never has these rights."""

from alembic import context
from sqlalchemy import create_engine

from assure.config import setting

url = context.config.attributes.get("url") or setting("ASSURE_OWNER_URL")
engine = create_engine(url)
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=None)
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()
