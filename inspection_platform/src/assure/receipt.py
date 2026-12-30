"""A receipt for one run: everything needed to work out its decisions again, without the website and its database.

What a passed check means: the content is complete and fits together, and today's code gives the same answers.
What it does not mean: that the receipt came from this company. Whoever changes the content can also write a new sum.
For that it would need a signature with a secret key.
"""

import hashlib
import json
from collections.abc import Callable
from datetime import datetime
from typing import Any, Literal
from uuid import UUID, uuid5

from assure import evidence, policy
from assure.contract import Evidence, ModelManifest, Observation, PolicyRule, fingerprint
from assure.photos import read_photo

KIND = "inspection-receipt-1"
LIMITS = (
    "The receipt shows how the decisions follow from the boxes of the model. It does not show that the boxes are right.",
    "Workers whom the model did not find are not in it.",
    "The sum shows whether the content fits together, not who wrote it. There is no signature.",
    "The code of the worker rules is named by its version only, without a fingerprint.",
)
Mark = Literal["ok", "WRONG", "not checked"]


def total(content: dict[str, Any]) -> str:
    """The sum over everything but the sum itself."""
    rest = {k: v for k, v in content.items() if k != "sum"}
    text = json.dumps(rest, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def seal(content: dict[str, Any]) -> dict[str, Any]:
    plain: dict[str, Any] = json.loads(json.dumps({"kind": KIND, "limits": LIMITS} | content, default=str))
    return plain | {"sum": total(plain)}


def _manifest(r: dict[str, Any]) -> Mark:
    return (
        "ok" if fingerprint(ModelManifest.model_validate(r["model"]["manifest"])) == r["model"]["sha256"] else "WRONG"
    )


def _found(r: dict[str, Any]) -> list[Observation]:
    return [Observation.model_validate(o) for o in r["found"]]


def _numbers(r: dict[str, Any]) -> Mark:
    """The number of a box follows from the run and its place, so none can be left out or put elsewhere unseen."""
    return "ok" if [o.id for o in _found(r)] == [uuid5(UUID(r["run"]), str(n)) for n in range(r["boxes"])] else "WRONG"


def _workers(r: dict[str, Any]) -> Mark:
    if r["worker_rules"] not in evidence.RULES:
        return "not checked"
    again = evidence.build(_found(r), ModelManifest.model_validate(r["model"]["manifest"]), r["worker_rules"])
    said = {e["person"]: e for e in r["evidence"]}
    same = {str(e.person): e.model_dump(mode="json") for e in again} == said
    return "ok" if same and len(said) == len(r["evidence"]) else "WRONG"


def _valid_then(r: dict[str, Any]) -> Mark:
    if r["policy"] is None:
        return "not checked"
    start, end = (r["policy"][k] and datetime.fromisoformat(r["policy"][k]) for k in ("valid_from", "valid_until"))
    then = datetime.fromisoformat(r["captured_at"])
    return "ok" if start <= then and (end is None or then < end) else "WRONG"


def _decisions(r: dict[str, Any]) -> Mark:
    if not r["decisions"]:
        return "not checked"
    if {d["code_version"] for d in r["decisions"]} != {policy.CODE_VERSION}:
        return "not checked"  # made with another version of the rule's code: that version has to check it
    rule = PolicyRule.model_validate(r["policy"]["rule"])
    fields = set(Evidence.model_fields)
    again = {
        e["person"]: policy.decide(Evidence(**{k: v for k, v in e.items() if k in fields}), rule).model_dump(
            mode="json"
        )
        for e in r["evidence"]
    }
    said = {d["person"]: {"result": d["result"], "reasons": d["reasons"]} for d in r["decisions"]}
    return "ok" if again == said and len(said) == len(r["decisions"]) else "WRONG"


STEPS: dict[str, Callable[[dict[str, Any]], Mark]] = {
    "the sum fits the content": lambda r: "ok" if total(r) == r["sum"] else "WRONG",
    "the description of the model fits its fingerprint": _manifest,
    "no box is missing or was put elsewhere": _numbers,
    "the boxes give the same workers again": _workers,
    "the rule was valid on the day of the photo": _valid_then,
    "the rule gives the same decisions again": _decisions,
}


def check(r: dict[str, Any], photo: bytes | None = None) -> dict[str, Mark]:
    """{what was checked: how it ended}. A broken receipt never raises an error: it is WRONG."""
    if r.get("kind") != KIND:
        return {"this is a receipt that can be read here": "WRONG"}
    done: dict[str, Mark] = {}
    for name, step in STEPS.items():
        try:
            done[name] = step(r)
        except (KeyError, TypeError, ValueError, AttributeError):
            done[name] = "WRONG"
    name = "the photo is the one that was judged"
    if photo is None:
        done[name] = "not checked"
    else:
        try:  # place, device and comments are removed on upload, so the same is done here
            done[name] = "ok" if read_photo(photo).sha256 == r.get("photo") else "WRONG"
        except ValueError:
            done[name] = "WRONG"
    return done
