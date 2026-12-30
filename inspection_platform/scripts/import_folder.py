"""Sends a folder of photos to the website and writes a receipt with one line for every file.

python scripts/import_folder.py FOLDER --site "Riverside flats"

The folder needs a photos.csv with the columns file and captured_at (for example 2026-12-20 10:00, clock of the site).
A photo without a time is not sent: the time decides which rule counts, so it is never guessed.
Stopped halfway? Start it again. What has arrived is recognised and not saved twice.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "worker")]
import httpx  # noqa: E402
from loop import Website  # noqa: E402

from assure.config import setting  # noqa: E402
from assure.photos import LARGEST, BadPhotoError, Photo, read_photo  # noqa: E402

LIST, RECEIPT = "photos.csv", "receipt.json"


class State(StrEnum):
    NEW = "new"
    KNOWN = "known"  # arrived in an earlier import
    COPY = "copy"  # the same photo with the same time is already in this folder
    REFUSED = "refused"
    NOT_SENT = "not_sent"  # the website did not answer: start the import again


@dataclass(frozen=True)
class Line:
    file: str
    state: State
    why: str | None = None
    sha256: str | None = None
    inspection: str | None = None
    models: dict[str, str] | None = None  # a photo that arrives can still fail in a model


Send = Callable[[Photo, datetime, str], httpx.Response]


def times(folder: Path) -> tuple[dict[str, str], set[str]]:
    """({file: time}, files that are listed twice)"""
    with (folder / LIST).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"file", "captured_at"} <= set(reader.fieldnames or ()):
            raise SystemExit(f"{LIST} needs the columns file and captured_at.")
        rows = [((r["file"] or "").strip(), (r["captured_at"] or "").strip()) for r in reader]
    listed = Counter(name for name, _ in rows)
    return dict(rows), {name for name, n in listed.items() if n > 1}


def moment(written: str, clock: ZoneInfo) -> datetime:
    found = datetime.fromisoformat(written)
    return found if found.tzinfo else found.replace(tzinfo=clock)


def key_of(site: str, captured: datetime, sha256: str) -> str:
    """Made from what the photo is, not from its file name: a renamed file is still the same case."""
    return "import-" + hashlib.sha256(f"{site}|{captured.astimezone(UTC).isoformat()}|{sha256}".encode()).hexdigest()


def import_folder(folder: Path, site: str, clock: ZoneInfo, send: Send) -> list[Line]:
    listed, twice = times(folder)
    files = sorted(p.name for p in folder.iterdir() if p.is_file() and p.name not in (LIST, RECEIPT))
    seen: dict[str, str] = {}
    lines = [
        Line(name, State.REFUSED, f"In {LIST}, but not in the folder.") for name in sorted(set(listed) - set(files))
    ]
    for name in files:

        def refused(why: str, sha: str | None = None, name: str = name) -> None:
            lines.append(Line(name, State.REFUSED, why, sha))

        if name in twice:
            refused(f"Listed more than once in {LIST}.")
            continue
        if not listed.get(name):
            refused(f"No time in {LIST}.")
            continue
        try:
            captured = moment(listed[name], clock)
        except ValueError:
            refused("The time cannot be read.")
            continue
        try:
            with (folder / name).open("rb") as file:
                photo = read_photo(file.read(LARGEST + 1))
        except BadPhotoError as problem:
            refused(str(problem))
            continue
        key = key_of(site, captured, photo.sha256)
        if key in seen:
            lines.append(Line(name, State.COPY, f"The same photo as {seen[key]}.", photo.sha256))
            continue
        try:
            answer = send(photo, captured, key)
        except ConnectionError as problem:
            lines.append(Line(name, State.NOT_SENT, str(problem), photo.sha256))
            continue
        if answer.status_code not in (200, 201):
            detail = answer.json().get("detail") if "json" in answer.headers.get("content-type", "") else None
            refused(detail if isinstance(detail, str) else f"The website said {answer.status_code}.", photo.sha256)
            continue
        seen[key] = name
        state = State.NEW if answer.status_code == 201 else State.KNOWN
        lines.append(Line(name, state, None, photo.sha256, answer.json()["id"]))
    return lines


def write_receipt(folder: Path, site: str, lines: Sequence[Line]) -> dict[str, int]:
    numbers = {"lines": len(lines)} | {s.value: sum(x.state is s for x in lines) for s in State}
    content = {"site": site, "written": datetime.now(UTC).isoformat(timespec="seconds"), "numbers": numbers}
    text = json.dumps(content | {"files": [asdict(x) for x in lines]}, indent=1, ensure_ascii=False)
    (folder / RECEIPT).write_text(text + "\n", encoding="utf-8", newline="\n")
    return numbers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--site", required=True)
    parser.add_argument("--models", nargs="+", default=["own-cnn-v2", "photo-pair"])
    args = parser.parse_args()
    if not (args.folder / LIST).is_file():
        raise SystemExit(f"There is no {LIST} in this folder.")
    address = setting("ASSURE_API", "http://127.0.0.1:8000")
    if not address.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise SystemExit("ASSURE_API has to start with https, or the password could be read on the way.")
    with httpx.Client(base_url=address, timeout=60) as http:
        website = Website(http, "inspector@demo.example", setting("ASSURE_DEMO_INSPECTOR_PASSWORD"))
        website.log_in()
        places = {p["name"]: p for p in website.ask("GET", "/api/sites").json()}
        if args.site not in places:
            raise SystemExit(f"Unknown site. This account can use: {', '.join(places)}.")
        site = places[args.site]

        def send(photo: Photo, captured: datetime, key: str) -> httpx.Response:
            form = {"site": site["id"], "captured_at": captured.isoformat(), "key": key, "model": args.models}
            return website.ask("POST", "/api/inspections", data=form, files={"photo": ("photo", photo.content)})

        def states(line: Line) -> Line:
            if line.inspection is None:
                return line
            runs = website.ask("GET", f"/api/inspections/{line.inspection}").json()["runs"]
            return replace(line, models={r["detector"]: r["state"] for r in runs})

        lines = import_folder(args.folder, site["id"], ZoneInfo(site["timezone"]), send)
        write_receipt(args.folder, args.site, lines)  # first what is certain, then the states of the models
        numbers = write_receipt(args.folder, args.site, [states(x) for x in lines])
    for line in lines:
        if line.state not in (State.NEW, State.KNOWN):
            print(f"{line.state:9} {line.file}: {line.why}")
    print(", ".join(f"{n} {name}" for name, n in numbers.items()))
    if numbers[State.NOT_SENT]:
        raise SystemExit("Not everything arrived. Start the same command again.")


if __name__ == "__main__":
    main()
