"""Writes fixtures/known_case.json: an invented photo of 1000 x 800 pixels.

Its right answers were worked out by hand."""

import json
from pathlib import Path
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]


def number(group: int, n: int) -> str:
    return str(UUID(int=(group << 64) + n))


# name: person box, tap (share of the photo), hat, vest, jacket as a person sees them, what this worker is for
WORKERS = {
    "complete": ((50, 200, 150, 500), (0.10, 0.42), "worn", "worn", "not_worn", "wears a hat and a vest"),
    "jacket": ((200, 200, 300, 500), (0.25, 0.42), "worn", "not_worn", "worn", "a hi-vis jacket instead of a vest"),
    "carried hat": ((350, 200, 450, 500), (0.40, 0.42), "not_worn", "worn", "not_worn", "holds the hat at the hip"),
    "bare": (
        (500, 200, 600, 500),
        (0.55, 0.42),
        "not_worn",
        "not_worn",
        "not_worn",
        "vest lies on a table next to them",
    ),
    "front": ((650, 200, 770, 520), (0.70, 0.44), "worn", "worn", "not_worn", "stands in front of the next one"),
    "behind": (
        (730, 190, 830, 480),
        (0.755, 0.41),
        "worn",
        "not_worn",
        "not_worn",
        "their tap also lies in the box of the one in front",
    ),
    "missed": (None, (0.93, 0.30), "not_worn", "not_worn", "not_worn", "the detector does not see them"),
    "far": ((900, 600, 925, 660), (0.9125, 0.78), "unclear", "unclear", "unclear", "too small to judge"),
}
ITEMS = [  # kind, box, score, colour_ok, belongs to
    ("hard_hat", (80, 195, 120, 230), 0.92, None, "complete"),
    ("safety_vest", (60, 260, 140, 380), 0.90, None, "complete"),
    ("hard_hat", (230, 195, 270, 230), 0.91, None, "jacket"),
    ("hivis_jacket", (205, 250, 295, 380), 0.85, True, "jacket"),
    ("hard_hat", (430, 370, 470, 405), 0.88, None, None),
    ("safety_vest", (360, 260, 440, 380), 0.89, None, "carried hat"),
    ("safety_vest", (610, 400, 680, 440), 0.80, None, None),
    ("hard_hat", (690, 195, 730, 230), 0.93, None, "front"),
    ("safety_vest", (665, 260, 755, 390), 0.90, None, "front"),
    ("hard_hat", (760, 185, 800, 218), 0.84, None, "behind"),
]


def main() -> None:
    corner = ("x1", "y1", "x2", "y2")
    boxes: list[dict[str, object]] = []
    people: dict[str, str] = {}
    for name, (box, *_rest) in WORKERS.items():
        if box:
            people[name] = number(1, len(boxes) + 1)
            boxes.append(
                {
                    "id": people[name],
                    "kind": "person",
                    "score": 0.95 - 0.02 * len(boxes),
                    "box": dict(zip(corner, box, strict=True)),
                    "colour_ok": None,
                }
            )
    extra = number(1, len(boxes) + 1)
    boxes.append(
        {
            "id": extra,
            "kind": "person",
            "score": 0.5,
            "box": dict(zip(corner, (20, 600, 80, 780), strict=True)),
            "colour_ok": None,
        }
    )
    for kind, box, score, colour, _owner in ITEMS:
        boxes.append(
            {
                "id": number(1, len(boxes) + 1),
                "kind": kind,
                "score": score,
                "box": dict(zip(corner, box, strict=True)),
                "colour_ok": colour,
            }
        )
    taps, matches = [], []
    for n, (name, (_box, (x, y), hat, vest, jacket, why)) in enumerate(WORKERS.items(), 1):
        taps.append(
            {
                "id": number(2, n),
                "x": x,
                "y": y,
                "unsure": False,
                "hard_hat": hat,
                "safety_vest": vest,
                "hivis_jacket": jacket,
                "name": name,
                "why": why,
            }
        )
        state = "possible_miss" if name == "missed" else "ambiguous" if name in ("front", "behind") else "matched"
        matches.append({"tap": number(2, n), "box": people.get(name), "state": state})
    matches.append({"tap": None, "box": extra, "state": "possible_extra"})
    case = {
        "about": "Invented. No real person, place or model.",
        "source": "synthetic",
        "width": 1000,
        "height": 800,
        "observations": boxes,
        "review": {"complete": True, "blind": True, "taps": taps},
        "matches": matches,
    }
    (ROOT / "fixtures" / "known_case.json").write_text(
        json.dumps(case, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
