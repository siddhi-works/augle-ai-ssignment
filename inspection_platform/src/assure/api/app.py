"""The website's API. It never loads a model: the worker does that on another computer."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from html import escape

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from sqlalchemy.exc import SQLAlchemyError

from assure import __version__, gemini
from assure.api.pages import page, pages
from assure.api.routes import api
from assure.config import setting
from assure.contract import CONTRACT, Health, Version
from assure.db import connect, revision
from assure.registry import detectors

log = logging.getLogger("assure")
LARGEST_REQUEST = 16_000_000
ALLOWED = (  # no scripts at all, and nothing from other sites
    "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none';"
    " frame-ancestors 'none'"
)


@asynccontextmanager
async def life(app: FastAPI) -> AsyncIterator[None]:
    app.state.engine = connect(setting("ASSURE_APP_URL"))
    app.state.manifests = detectors()
    app.state.detectors = {m.name: key for key, m in app.state.manifests.items()}
    key = setting("ASSURE_GEMINI_KEY", "")  # without it the assistant is switched off, and everything else works
    app.state.planner = gemini.planner(key, setting("ASSURE_GEMINI_MODEL", gemini.MODELS)) if key else None
    app.state.second_check = setting("ASSURE_SECOND_CHECK", "off") == "on"
    app.state.started = datetime.now(UTC)
    yield
    app.state.engine.dispose()


app = FastAPI(title="Inspection assurance", version=__version__, lifespan=life)
app.include_router(api)
app.include_router(pages)


@app.middleware("http")
async def safe_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
    if request.method not in ("GET", "HEAD"):  # before anything of the body is read
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse({"detail": "The request has to say how long it is."}, 411)
        if int(length) > LARGEST_REQUEST:
            return JSONResponse({"detail": "The photo is larger than 15 MB."}, 413)
    response = await call_next(request)
    if request.url.path not in ("/docs", "/redoc"):  # these two load their scripts from elsewhere
        response.headers["Content-Security-Policy"] = ALLOWED
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.exception_handler(HTTPException)
async def refused(request: Request, problem: HTTPException) -> Response:
    """Programs get JSON. People get the login page or a sentence."""
    if request.url.path.startswith("/api"):
        return await http_exception_handler(request, problem)
    if problem.status_code == 401:
        return RedirectResponse("/login", 303)
    return page("This did not work", f"<p>{escape(str(problem.detail))}</p>", status=problem.status_code)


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
def home(request: Request) -> HTMLResponse:
    now = version(request)
    tables = f"ready, tables {escape(now.schema_revision)}" if now.schema_revision else "not reachable"
    facts = {"Version": f"{now.version} ({escape(now.commit[:12])})", "Database": tables}
    facts |= {escape(name): key[:12] for name, key in now.models.items()}
    lines = "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in facts.items())
    return page(
        "Can we trust what the inspection AI decided?",
        "<p>This site shows what a model saw on a photo, which rule was used, and how to repeat a decision. "
        'It is being built, and the client in it is invented.</p><p><a href="/login">Log in</a></p>'
        f"<section><dl>{lines}</dl></section>",
    )
