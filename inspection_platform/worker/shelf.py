"""What the computer at the site keeps on its disk: photos that wait for a model, and results that wait for a connection.

A file gets its real name only when it is complete, so a break in the middle leaves nothing half-written behind.
"""

import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from assure.contract import Job

log = logging.getLogger("worker")


class Shelf:
    def __init__(self, folder: Path) -> None:
        self.photos, self.results, self.refused = (folder / n for n in ("photos", "results", "refused"))
        for place in (self.photos, self.results, self.refused):
            place.mkdir(parents=True, exist_ok=True)
            for half in place.glob("*.half"):
                half.unlink()
        for photo in self.photos.glob("*.photo"):
            if not photo.with_suffix(".json").exists():  # the break came between the two files
                photo.unlink()
        for _ in self.jobs():  # puts damaged ones aside, so that they are not counted as work
            pass

    @staticmethod
    def _write(path: Path, content: bytes) -> None:
        half = path.with_name(path.name + ".half")
        with half.open("wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())  # really on the disk before it gets its name, also if the power goes
        half.replace(path)

    def keep_photo(self, job: Job, content: bytes) -> None:
        self._write(self.photos / f"{job.run}.photo", content)
        self._write(self.photos / f"{job.run}.json", job.model_dump_json().encode())  # last: it says "complete"

    def jobs(self) -> Iterator[tuple[Job, bytes]]:
        """The oldest first."""
        for path in sorted(self.photos.glob("*.json"), key=lambda p: p.stat().st_mtime_ns):
            try:
                found = Job.model_validate_json(path.read_bytes()), path.with_suffix(".photo").read_bytes()
            except (ValueError, FileNotFoundError):
                self.put_aside(path)  # the website gives the job out again later
                continue
            yield found

    def count(self) -> int:
        return len(list(self.photos.glob("*.json")))

    def keep_result(self, job: Job, kind: str, body: dict[str, Any]) -> None:
        """First the result is safe, then the photo goes."""
        self._write(self.results / f"{job.run}.json", json.dumps({"kind": kind, "body": body}).encode())
        self.drop_photo(job)

    def drop_photo(self, job: Job) -> None:
        for end in ("json", "photo"):
            (self.photos / f"{job.run}.{end}").unlink(missing_ok=True)

    def waiting(self) -> list[tuple[Path, str, dict[str, Any]]]:
        """[(file, kind of message, message)], the oldest first."""
        files = sorted(self.results.glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
        found = []
        for path in files:
            try:
                read = json.loads(path.read_bytes())
                found.append((path, str(read["kind"]), dict(read["body"])))
            except (ValueError, KeyError, TypeError):
                self.put_aside(path)
        return found

    def put_aside(self, path: Path) -> None:
        log.error("%s was put aside", path.name)
        path.replace(self.refused / path.name)
