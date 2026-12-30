"""A folder with every kind of trouble gives a receipt in which each file has exactly one line."""

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest
from import_folder import RECEIPT, State, import_folder, write_receipt

from assure.photos import Photo
from tests.samples import png

GOA = ZoneInfo("Asia/Kolkata")
LIST = """file,captured_at
a.png,2026-12-20 10:00
b copy of a.png,2026-12-20T10:00:00+05:30
c other day.png,2026-12-21 10:00
d broken.png,2026-12-20 10:00
e notes.txt,2026-12-20 10:00
f bad time.png,yesterday
g twice.png,2026-12-20 10:00
g twice.png,2026-12-20 11:00
i gone.png,2026-12-20 10:00
"""


class Site:
    """Stands for the website: remembers the keys, and can lose the connection."""

    def __init__(self, dies_after: int = 99) -> None:
        self.keys: dict[str, datetime] = {}
        self.left = dies_after

    def __call__(self, photo: Photo, captured: datetime, key: str) -> httpx.Response:
        if self.left == 0:
            raise ConnectionError("no answer")
        self.left -= 1
        new = key not in self.keys
        self.keys[key] = captured
        return httpx.Response(201 if new else 200, json={"id": key})


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    good = png()
    for name in ("a.png", "b copy of a.png", "c other day.png"):
        (tmp_path / name).write_bytes(good)
    (tmp_path / "d broken.png").write_bytes(good[:60])
    (tmp_path / "e notes.txt").write_text("hello")
    for n, name in enumerate(("f bad time.png", "g twice.png", "h no time.png"), 1):
        (tmp_path / name).write_bytes(png(shade=n))
    (tmp_path / "photos.csv").write_text(LIST, encoding="utf-8")
    return tmp_path


def test_every_file_has_one_line_and_the_numbers_add_up(folder: Path) -> None:
    site = Site()
    lines = import_folder(folder, "site", GOA, site)
    assert {x.file[0]: x.state for x in lines} == {
        "a": State.NEW,
        "b": State.COPY,
        "c": State.NEW,  # the same photo at another time is another case
        **dict.fromkeys("defghi", State.REFUSED),
    }
    assert all(x.why for x in lines if x.state is not State.NEW)
    numbers = write_receipt(folder, "Riverside", lines)
    assert numbers["lines"] == len(lines) == 9 == sum(n for name, n in numbers.items() if name != "lines")
    assert json.loads((folder / RECEIPT).read_text(encoding="utf-8"))["numbers"] == numbers
    assert {m.isoformat() for m in site.keys.values()} == {"2026-12-20T10:00:00+05:30", "2026-12-21T10:00:00+05:30"}


@pytest.mark.parametrize("dies_after", [0, 1])
def test_stopped_halfway_and_started_again_nothing_is_lost_or_doubled(folder: Path, dies_after: int) -> None:
    site = Site(dies_after)
    first = import_folder(folder, "site", GOA, site)
    assert State.NOT_SENT in {x.state for x in first}
    site.left = 99
    second = {x.file[0]: x.state for x in import_folder(folder, "site", GOA, site)}
    assert (second["a"], second["c"]) == (State.KNOWN if dies_after else State.NEW, State.NEW)
    third = import_folder(folder, "site", GOA, site)
    assert {x.state for x in third} == {State.KNOWN, State.COPY, State.REFUSED} and len(site.keys) == 2


def test_a_renamed_file_is_still_the_same_case(folder: Path) -> None:
    site = Site()
    import_folder(folder, "site", GOA, site)
    (folder / "a.png").rename(folder / "z.png")
    (folder / "photos.csv").write_text("file,captured_at\nz.png,2026-12-20 10:00\n", encoding="utf-8-sig")
    assert {x.file: x.state for x in import_folder(folder, "site", GOA, site)}["z.png"] is State.KNOWN


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        (lambda: httpx.Response(409, json={"detail": "This key was already used."}), "This key was already used."),
        (lambda: httpx.Response(422, json={"detail": [{"loc": "x"}]}), "The website said 422."),
        (lambda: httpx.Response(413, text="too large"), "The website said 413."),
    ],
)
def test_a_refusal_of_the_website_is_shown(folder: Path, reply: Callable[[], httpx.Response], why: str) -> None:
    lines = import_folder(folder, "site", GOA, lambda *_: reply())
    assert {x.file[0]: x.why for x in lines}["a"] == why
