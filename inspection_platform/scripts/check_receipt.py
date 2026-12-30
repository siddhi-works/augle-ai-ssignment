"""Checks a receipt on any computer. It needs this code, but no website, no database and no login.

    python scripts/check_receipt.py receipt.json [photo.jpg]

Ends with 0 if nothing is wrong, 1 if something is, 2 if the file cannot be read."""

import json
import sys
from pathlib import Path

from assure.receipt import check


def main(args: list[str]) -> int:
    if len(args) not in (1, 2):
        print(__doc__)
        return 2
    try:
        content = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        photo = Path(args[1]).read_bytes() if len(args) == 2 else None
    except (OSError, ValueError) as problem:
        print(f"The file cannot be read: {problem}")
        return 2
    if not isinstance(content, dict):
        print("This is not a receipt.")
        return 2
    done = check(content, photo)
    for name, mark in done.items():
        print(f"{mark:12} {name}")
    for limit in content.get("limits", ()):
        print(f"Please note: {limit}")
    return int("WRONG" in done.values())


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
