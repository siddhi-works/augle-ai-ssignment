"""Fills the database with an invented company: two sites, four accounts and a few safety rules.

python scripts/seed_demo.py       can be run again: what is there stays, only passwords follow .env

Missing passwords and the key for login tokens are made here and added to the private .env file. They are never printed.
"""

import json
import secrets
import sys
from pathlib import Path

from sqlalchemy import Connection, text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assure import store  # noqa: E402
from assure.auth import hash_password, password_fits  # noqa: E402
from assure.config import setting  # noqa: E402
from assure.db import connect  # noqa: E402
from assure.registry import detectors  # noqa: E402

COMPANY = "Demo Homes (invented)"
SITES = ("Riverside flats", "Hill road flats")
PEOPLE = {
    "inspector": ("Ina Inspector", SITES[:1]),  # sees one site only
    "reviewer": ("Ravi Reviewer", SITES),
    "manager": ("Mira Manager", SITES),
    "worker": ("Computer that runs the models", SITES),
}
# version, rule, valid from (included), valid until (not included; None: still valid), words
RULES = (
    ("1", [["hard_hat"], ["safety_vest", "hivis_jacket"]], "2026-01-01 00:00+05:30", None,
     "Everybody on site wears a hard hat and either a safety vest or a hi-vis jacket with sleeves."),
)  # fmt: skip

# more invented rules of the same book, only to search in: they decide nothing (section, page, words)
OTHER_CLAUSES = (
    ("2.1 Visitors", 1, "Visitors report at the gate and are accompanied by a site engineer at all times."),
    ("4.3 Damaged equipment", 1, "A cracked or painted hard hat is taken out of use and replaced on the same day."),
    (
        "4.4 Who provides equipment",
        1,
        "The company provides hard hats and vests free of charge, also for subcontractors.",
    ),
    ("5.1 Work at height", 2, "Above two metres a safety harness is worn and tied to a fixed point."),
    ("5.2 Ladders", 2, "A ladder is tied at the top and stands one metre above the landing."),
    ("6.1 Vehicles", 2, "Nobody walks behind a reversing vehicle. A flagman guides every reversing vehicle."),
    ("7.1 Photos", 3, "Photos are taken for safety checks only and never to judge the work of a single person."),
    (
        "7.2 Unclear photos",
        3,
        "If a photo does not show clearly what a worker wears, a safety officer looks at it on site.",
    ),
)


def private(name: str) -> str:
    """The value of a setting. If there is none, a new one is added to .env."""
    if value := setting(name, "") or None:
        return value
    value, file = secrets.token_urlsafe(32), ROOT / ".env"
    before = file.read_text(encoding="utf-8") if file.is_file() else ""
    gap = "" if before.endswith("\n") or not before else "\n"
    file.write_text(f"{before}{gap}{name}={value}\n", encoding="utf-8", newline="\n")
    return value


def seed(c: Connection, passwords: dict[str, str]) -> None:
    def number(table: str, where: str, values: dict[str, object]) -> object:
        """The id of the row, which is added if it is missing."""
        test = " and ".join(f"{n} = :{n}" for n in where.split())
        found = c.execute(text(f"select id from {table} where {test}"), values).scalar_one_or_none()  # noqa: S608
        if found is None:
            names = ", ".join(values)
            marks = ", ".join(f":{n}" for n in values)
            sql = f"insert into {table} ({names}) values ({marks}) returning id"  # noqa: S608
            found = c.execute(text(sql), values).scalar_one()
        return found

    store.sync_detectors(c, detectors(ROOT / "models.json"))
    org = number("organisation", "name", {"name": COMPANY, "synthetic": True})
    places = {
        name: number("site", "organisation_id name", {"organisation_id": org, "name": name, "timezone": "Asia/Kolkata"})
        for name in SITES
    }
    members = {}
    for role, (name, own) in PEOPLE.items():
        email, password = f"{role}@demo.example", passwords[role]
        person: dict[str, object] = {"organisation_id": org, "email": email, "display_name": name, "role": role}
        known = c.execute(text("select password_hash from member where email = :e"), {"e": email}).scalar_one_or_none()
        mark = known if known and password_fits(password, known) else hash_password(password)
        members[role] = number("member", "email", person | {"password_hash": mark})
        if known and mark != known:
            c.execute(text("update member set password_hash = :h where email = :e"), {"h": mark, "e": email})
        for site in own:
            c.execute(
                text("insert into member_site values (:o, :m, :s) on conflict do nothing"),
                {"o": org, "m": members[role], "s": places[site]},
            )
    book: dict[str, object] = {"organisation_id": org, "document": "Site safety rules (invented)"}
    for section, page, words in OTHER_CLAUSES:
        about: dict[str, object] = {"document_version": "1", "section": section, "page": page, "body": words}
        number("clause", "organisation_id document document_version section", book | about)
    for version, groups, start, end, words in RULES:
        clause = number(
            "clause",
            "organisation_id document document_version section",
            book | {"document_version": version, "section": "4.2 Clothing", "page": 1, "body": words},
        )
        number(
            "policy_version",
            "organisation_id name version",
            {"organisation_id": org, "name": "clothing", "version": version, "rule": json.dumps({"requires": groups})}
            | {"valid_from": start, "valid_until": end, "clause_id": clause, "approved_by": members["manager"]},
        )


if __name__ == "__main__":
    private("ASSURE_TOKEN_SECRET")
    words = {role: private(f"ASSURE_DEMO_{role.upper()}_PASSWORD") for role in PEOPLE}
    engine = connect(setting("ASSURE_OWNER_URL"))
    with engine.begin() as connection:
        seed(connection, words)
    engine.dispose()
    print("The demo company is ready. The passwords are in the private .env file (ASSURE_DEMO_..._PASSWORD).")
