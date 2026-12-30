"""The website's API. It never loads a model: the worker does that on another computer."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from html import escape

from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse
from sqlalchemy.exc import SQLAlchemyError

from assure import __version__
from assure.config import setting
from assure.contract import CONTRACT, Health, Version
from assure.db import connect, revision
from assure.registry import detectors

log = logging.getLogger("assure")
STYLE = (
    "body{font:17px/1.55 system-ui,sans-serif;max-width:44rem;margin:12vh auto;padding:0 1.2rem;color:#14212b}"
    "h1{line-height:1.2}dt{color:#4a5866}dd{margin:0 0 .7rem;font-weight:600;overflow-wrap:anywhere}"
)

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Inspection assurance</title><style>{style}</style>
<h1>Can we trust what the inspection AI decided?</h1>
<p>This site will show which workers a model missed, which rule was used, and how to repeat a decision.
It is being built, and the client in it is invented.</p>
<dl>{facts}</dl></html>"""


@asynccontextmanager
async def life(app: FastAPI) -> AsyncIterator[None]:
    app.state.engine = connect(setting("ASSURE_APP_URL"))
    app.state.detectors = {m.name: key for key, m in detectors().items()}
    app.state.started = datetime.now(UTC)
    yield
    app.state.engine.dispose()


app = FastAPI(title="Inspection assurance", version=__version__, lifespan=life)


@app.middleware("http")
async def safe_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["X-Frame-Options"] = "DENY"
    return response


def _revision(request: Request) -> str | None:
    try:
        return revision(request.app.state.engine)
    except SQLAlchemyError as problem:
        log.error("database not reachable: %s", type(problem).__name__)  # the full text could hold the address
        return None


@app.get("/health")
def health(request: Request, response: Response) -> Health:
    ready = _revision(request) is not None
    response.status_code = 200 if ready else 503
    return Health(status="ok" if ready else "degraded", database=ready)


@app.get("/version")
def version(request: Request) -> Version:
    return Version(
        version=__version__,
        commit=setting("ASSURE_COMMIT", "local"),
        contract=CONTRACT,
        schema_revision=_revision(request),
        models=request.app.state.detectors,
        started=request.app.state.started,
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home(request: Request) -> str:
    now = version(request)
    tables = f"ready, tables {escape(now.schema_revision)}" if now.schema_revision else "not reachable"
    facts = {"Version": f"{now.version} ({escape(now.commit[:12])})", "Database": tables}
    facts |= {escape(name): key[:12] for name, key in now.models.items()}
    return PAGE.format(style=STYLE, facts="".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in facts.items()))
