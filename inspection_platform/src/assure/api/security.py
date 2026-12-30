"""Who is asking? The answer comes from the signed token and, at each request, from the database."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from sqlalchemy import Connection, text

from assure.auth import Throttle, make_token, password_fits, read_token
from assure.config import setting
from assure.contract import Login
from assure.db import scope

COOKIE = "assure_login"
throttle = Throttle(tries=10)


@dataclass(frozen=True)
class Visitor:
    member: UUID
    organisation: UUID
    name: str
    role: str
    sites: tuple[UUID, ...]


def _secret() -> str:
    secret = setting("ASSURE_TOKEN_SECRET", "")
    if len(secret) < 32:
        raise HTTPException(503, "Login is not set up on this server.")
    return secret


def log_in(request: Request, login: Login) -> tuple[str, int]:
    """(token, end). The answer never says whether the address or the password was wrong."""
    secret, address = _secret(), login.email.strip().lower()
    if throttle.blocked(address):
        raise HTTPException(429, "Too many wrong tries. Please wait five minutes.")
    with request.app.state.engine.connect() as c:
        found = c.execute(text("select * from find_login(:a)"), {"a": address}).mappings().one_or_none()
    if not password_fits(login.password, found["password_hash"] if found else None) or found is None:
        throttle.failed(address)
        raise HTTPException(401, "The address or the password is wrong.")
    throttle.passed(address)
    return make_token(found["member_id"], found["organisation_id"], secret)


def _same_site(request: Request) -> bool:
    """A form on a foreign page can make the browser send our cookie. It cannot change the Origin header."""
    origin = request.headers.get("origin")
    return origin is not None and urlsplit(origin).netloc == request.headers.get("host")


def visitor(request: Request) -> Visitor:
    kind, _, token = request.headers.get("authorization", "").partition(" ")
    if kind.lower() != "bearer":
        token = request.cookies.get(COOKIE, "")
        if token and request.method not in ("GET", "HEAD") and not _same_site(request):
            raise HTTPException(403, "This request came from another site.")
    known = read_token(token, _secret()) if token else None
    if known is None:
        raise HTTPException(401, "Please log in.", {"WWW-Authenticate": "Bearer"})
    member, organisation = known
    with scope(request.app.state.engine, organisation, []) as c:
        row = (
            c.execute(
                text(
                    "select display_name, role, array(select site_id from member_site where member_id = m.id) as sites"
                    " from member m where id = :m and active"
                ),
                {"m": member},
            )
            .mappings()
            .one_or_none()
        )
    if row is None:
        raise HTTPException(401, "Please log in.", {"WWW-Authenticate": "Bearer"})
    return Visitor(member, organisation, row["display_name"], row["role"], tuple(row["sites"]))


def only(*roles: str) -> Callable[[Visitor], Visitor]:
    def check(who: Annotated[Visitor, Depends(visitor)]) -> Visitor:
        if who.role not in roles:
            raise HTTPException(403, "Your role may not do this.")
        return who

    return check


Anyone = Annotated[Visitor, Depends(only("inspector", "reviewer", "manager"))]
Uploader = Annotated[Visitor, Depends(only("inspector", "manager"))]
Reviewer = Annotated[Visitor, Depends(only("reviewer"))]
Manager = Annotated[Visitor, Depends(only("manager"))]
Machine = Annotated[Visitor, Depends(only("worker"))]


@contextmanager
def data(request: Request, who: Visitor) -> Iterator[Connection]:
    with scope(request.app.state.engine, who.organisation, who.sites) as c:
        yield c
