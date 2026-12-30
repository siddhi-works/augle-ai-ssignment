"""The simple screens. All text that comes from outside goes through escape()."""

from datetime import datetime
from html import escape
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import ValidationError

from assure import store
from assure.api.actions import add_photo, decide, look
from assure.api.security import COOKIE, Anyone, Manager, Uploader, Visitor, data, log_in
from assure.auth import LIFETIME
from assure.contract import Login

pages = APIRouter(include_in_schema=False, default_response_class=HTMLResponse)
STYLE = """
:root{--ink:#14212b;--soft:#4a5866;--line:#d5dce2;--paper:#f5f7f8;--act:#0b5c8a;--ok:#1c6b3a;--bad:#a3261b;--ask:#7a5200}
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;margin:0;color:var(--ink);background:var(--paper)}
main{max-width:68rem;margin:0 auto;padding:1.5rem 1.2rem 4rem}
header{display:flex;flex-wrap:wrap;gap:.4rem 1.5rem;align-items:center;padding:.7rem 1.2rem;background:var(--ink);color:#fff}
header a{color:#fff}header form{margin-left:auto}h1{font-size:1.7rem;line-height:1.2;margin:.5rem 0 1rem}h2{font-size:1.2rem;margin:2rem 0 .6rem}
section,.box{background:#fff;border:1px solid var(--line);border-radius:6px;padding:1rem 1.2rem;margin:0 0 1rem}section h2{margin-top:0}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:.5rem .6rem;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--soft);font-weight:600}dl{display:grid;grid-template-columns:max-content 1fr;gap:.25rem 1rem;margin:0}
dt{color:var(--soft)}dd{margin:0;overflow-wrap:anywhere}label{display:block;font-weight:600;margin:.8rem 0 .2rem}
label.tick{font-weight:400;margin:.2rem 0}input:not([type=checkbox]),select{font:inherit;padding:.5rem;border:1px solid #8795a1;border-radius:4px;max-width:100%}
button{font:inherit;font-weight:600;padding:.55rem 1.1rem;border:0;border-radius:4px;background:var(--act);color:#fff;cursor:pointer;margin-top:1rem}
header button{margin:0;background:none;text-decoration:underline;padding:.2rem;font-weight:400}a{color:var(--act)}
:focus-visible{outline:3px solid #e0a100;outline-offset:2px}.photo{position:relative;margin:1rem 0}.photo img,.photo svg{display:block;width:100%;height:auto}
.photo svg{position:absolute;inset:0;height:100%}.scroll{overflow-x:auto}.ok{color:var(--ok)}.bad{color:var(--bad)}.ask{color:var(--ask)}
.ok,.bad,.ask{font-weight:600}.note{color:var(--soft)}
"""
STATES = {
    "waiting": ("ask", "Waiting for a worker"),
    "taken": ("ask", "Being checked now"),
    "done": ("ok", "Checked"),
    "failed": ("bad", "Failed"),
}
SEEN = {
    "worn": ("ok", "Worn"),
    "not_seen": ("ask", "Not seen"),
    "unclear": ("ask", "Can't tell"),
    "unsupported": ("note", "This model can't judge it"),
}
RESULTS = {"ok": ("ok", "OK"), "violation": ("bad", "Violation"), "check": ("ask", "Please check")}
ITEMS = {"hard_hat": "Hard hat", "safety_vest": "Vest", "hivis_jacket": "Hi-vis jacket"}


def page(title: str, body: str, who: Visitor | None = None, status: int = 200, refresh: bool = False) -> HTMLResponse:
    top = ""
    if who:
        top = (
            f'<header><a href="/inspections">Inspections</a><span>{escape(who.name)} ({escape(who.role)})</span>'
            '<form method="post" action="/logout"><button>Log out</button></form></header>'
        )
    again = '<meta http-equiv="refresh" content="4">' if refresh else ""
    return HTMLResponse(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        f"{again}<title>{escape(title)}</title><style>{STYLE}</style>{top}<main><h1>{escape(title)}</h1>{body}</main></html>",
        status,
    )


def mark(names: dict[str, tuple[str, str]], value: str) -> str:
    look, words = names[value]
    return f'<span class="{look}">{words}</span>'


def problem(message: str | None) -> str:
    return f'<p class="box bad" role="alert">{escape(message)}</p>' if message else ""


# ---------------------------------------------------------------- login
def login_page(message: str | None = None, status: int = 200) -> HTMLResponse:
    return page(
        "Log in",
        f"""{problem(message)}<form class="box" method="post" action="/login">
<label for="email">Email</label><input id="email" name="email" type="email" autocomplete="username" required>
<label for="password">Password</label>
<input id="password" name="password" type="password" autocomplete="current-password" required><br>
<button>Log in</button></form><p class="note">The company, its sites and its people are invented.</p>""",
        status=status,
    )


@pages.get("/login")
def show_login() -> HTMLResponse:
    return login_page()


@pages.post("/login")
def do_login(request: Request, email: Annotated[str, Form()] = "", password: Annotated[str, Form()] = "") -> Response:
    try:
        token, _ = log_in(request, Login(email=email, password=password))
    except ValidationError:
        return login_page("The address or the password is wrong.", 401)
    except HTTPException as refused:
        return login_page(str(refused.detail), refused.status_code)
    answer = RedirectResponse("/inspections", 303)
    secure = request.url.scheme == "https"
    answer.set_cookie(COOKIE, token, max_age=LIFETIME, httponly=True, samesite="strict", secure=secure)
    return answer


@pages.post("/logout")
def logout() -> Response:
    answer = RedirectResponse("/login", 303)
    answer.delete_cookie(COOKIE)
    return answer


# ---------------------------------------------------------------- list and upload
def list_page(request: Request, who: Visitor, message: str | None = None, status: int = 200) -> HTMLResponse:
    with data(request, who) as c:
        found, places = store.inspections(c), store.sites(c)
    lines = "".join(
        f'<tr><td><a href="/inspections/{i["id"]}">{escape(i["captured_local"])}</a></td><td>{escape(i["site"])}</td>'
        f"<td>{', '.join(mark(STATES, s) for s in i['states'] or [])}</td></tr>"
        for i in found
    )
    table = (
        f'<div class="scroll"><table><tr><th>Photo taken</th><th>Site</th><th>Models</th></tr>{lines}</table></div>'
        if found
        else "<p>No inspections yet. Upload the first photo above.</p>"
    )
    form = ""
    if who.role in ("inspector", "manager"):
        options = "".join(f'<option value="{p["id"]}">{escape(p["name"])}</option>' for p in places)
        ticks = "".join(
            f'<label class="tick"><input type="checkbox" name="model" value="{escape(m)}" checked> {escape(m)}</label>'
            for m in request.app.state.detectors
        )
        form = f"""<section><h2>New inspection</h2><form method="post" action="/inspections" enctype="multipart/form-data">
<input type="hidden" name="key" value="{store.new_key()}">
<label for="photo">Photo (JPEG or PNG, up to 15 MB)</label>
<input id="photo" name="photo" type="file" accept="image/jpeg,image/png" required>
<label for="site">Site</label><select id="site" name="site">{options}</select>
<label for="captured">Taken on (clock of the site)</label>
<input id="captured" name="captured" type="datetime-local" required>
<label>Models</label>{ticks}<button>Upload photo</button></form></section>"""
    return page("Inspections", f"{problem(message)}{form}<section>{table}</section>", who, status)


@pages.get("/inspections")
def show_list(request: Request, who: Anyone) -> HTMLResponse:
    return list_page(request, who)


@pages.post("/inspections")
def upload(
    request: Request,
    who: Uploader,
    photo: UploadFile,
    site: Annotated[UUID, Form()],
    captured: Annotated[datetime, Form()],
    key: Annotated[str, Form(min_length=1, max_length=200)],
    model: Annotated[list[str] | None, Form()] = None,
) -> Response:
    try:
        number, _ = add_photo(request, who, site, captured, key, model or [], photo)
    except HTTPException as refused:
        return list_page(request, who, str(refused.detail), refused.status_code)
    return RedirectResponse(f"/inspections/{number}", 303)


# ---------------------------------------------------------------- one inspection
def picture(number: UUID, width: int, height: int, workers: list[dict[str, Any]]) -> str:
    thick = max(width, height) / 350
    shapes = ""
    for n, w in enumerate(workers, 1):
        for name, thing in (("person", w["person"]), *w["items"].items()):
            if "box" not in thing:
                continue
            x1, y1, x2, y2 = thing["box"]
            colour = "#ffffff" if name == "person" else "#ffd400"
            shapes += (
                f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{x2 - x1:.1f}" height="{y2 - y1:.1f}" fill="none"'
                f' stroke="#14212b" stroke-width="{thick * 2:.1f}"/>'
                f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{x2 - x1:.1f}" height="{y2 - y1:.1f}" fill="none"'
                f' stroke="{colour}" stroke-width="{thick:.1f}"/>'
            )
        x, y, size = w["person"]["box"][0], w["person"]["box"][1], thick * 9
        shapes += (
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{size * (0.5 + 0.6 * len(str(n))):.1f}" height="{size * 1.2:.1f}" fill="#14212b"/>'
            f'<text x="{x + size * 0.25:.1f}" y="{y + size * 0.95:.1f}" font-size="{size:.1f}" fill="#fff">{n}</text>'
        )
    return (
        f'<div class="photo"><img src="/inspections/{number}/photo" width="{width}" height="{height}"'
        f' alt="The uploaded photo{f" with {len(workers)} numbered workers" if workers else ""}">'
        f'<svg viewBox="0 0 {width} {height}" aria-hidden="true">{shapes}</svg></div>'
    )


def decided(worker: dict[str, Any]) -> str:
    if not worker["result"]:
        return '<span class="note">No decision yet</span>'
    why = "".join(f"<br>{escape(r)}" for r in worker["reasons"])
    return f'{mark(RESULTS, worker["result"])}{why}<br><span class="note">rule code {escape(worker["code_version"])}</span>'


def run_section(found: dict[str, Any], run: dict[str, Any], who: Visitor) -> str:
    facts = {
        "State": mark(STATES, run["state"]),
        "Model fingerprint": escape(run["detector_sha256"]),
        "Tries": f"{run['attempts']} of {run['max_attempts']}",
    }
    if run["last_error"]:
        facts["Last problem"] = escape(run["last_error"])
    if run["milliseconds"] is not None:
        facts |= {
            "Time": f"{run['milliseconds'] / 1000:.1f} seconds on {escape(run['device'])}",
            "Raw boxes": f"{run['boxes']}, saved before any cut-off",
        }
    body = f"<dl>{''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k, v in facts.items())}</dl>"
    workers = run["workers"]
    if run["state"] == "done" and not workers:
        body += '<p class="ask">The model found no person. That does not prove that nobody is there. Please check the photo.</p>'
        body += picture(found["id"], found["width"], found["height"], [])
    if workers:
        lines = "".join(
            f"<tr><td>{n}</td>{''.join(f'<td>{mark(SEEN, w["items"][i]["seen"])}</td>' for i in ITEMS)}"
            f"<td>{decided(w)}</td></tr>"
            for n, w in enumerate(workers, 1)
        )
        heads = "".join(f"<th>{h}</th>" for h in ("Worker", *ITEMS.values(), "Decision"))
        body += picture(found["id"], found["width"], found["height"], workers)
        body += f'<div class="scroll"><table><tr>{heads}</tr>{lines}</table></div>'
        if who.role == "manager":
            body += (
                f'<form method="post" action="/runs/{run["id"]}/decide">'
                f'<input type="hidden" name="inspection" value="{found["id"]}"><button>Apply the rule</button></form>'
            )
    return f"<section><h2>{escape(run['detector'])}</h2>{body}</section>"


@pages.get("/inspections/{number}")
def show_inspection(request: Request, who: Anyone, number: UUID) -> HTMLResponse:
    found = look(request, who, number)
    policy = found["policy"]
    groups = [" or ".join(ITEMS[k].lower() for k in group) for group in policy["rule"]["requires"]] if policy else []
    facts = {
        "Site": escape(found["site"]),
        "Photo taken": f"{escape(found['captured_local'])} ({escape(found['timezone'])})",
        "Rule on that day": f"version {escape(policy['version'])}: {', and '.join(groups)}" if policy else "none",
        "Photo fingerprint": escape(found["photo"]),
    }
    if found["changes"]:
        facts["Changed on upload"] = escape(found["changes"])
    top = f"<section><dl>{''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k, v in facts.items())}</dl></section>"
    busy = any(r["state"] in ("waiting", "taken") for r in found["runs"])
    if found["hidden"]:
        states = "".join(f"<dt>{escape(r['detector'])}</dt><dd>{mark(STATES, r['state'])}</dd>" for r in found["runs"])
        note = "<p>What the models saw is shown after you have saved your own answer.</p>"
        body = f"<section>{note}<dl>{states}</dl>{picture(number, found['width'], found['height'], [])}</section>"
    else:
        body = "".join(run_section(found, r, who) for r in found["runs"])
    return page("Inspection", top + body, who, refresh=busy)


@pages.post("/runs/{run}/decide")
def apply_rule(request: Request, who: Manager, run: UUID, inspection: Annotated[UUID, Form()]) -> Response:
    decide(request, who, run)
    return RedirectResponse(f"/inspections/{inspection}", 303)


@pages.get("/inspections/{number}/photo", response_class=Response)
def show_photo(request: Request, who: Anyone, number: UUID) -> Response:
    with data(request, who) as c:
        found = store.photo(c, number)
    if found is None:
        raise HTTPException(404, "This photo does not exist.")
    return Response(bytes(found["content"]), media_type=found["mime"])
