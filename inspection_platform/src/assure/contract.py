"""The shapes that all parts of the system exchange. A field may be added; an existing one never changes its meaning."""

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

CONTRACT: Literal["1.0"] = "1.0"

Share = Annotated[float, Field(ge=0, le=1)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Kind(StrEnum):
    PERSON = "person"
    HARD_HAT = "hard_hat"
    SAFETY_VEST = "safety_vest"
    HIVIS_JACKET = "hivis_jacket"


class Seen(StrEnum):
    """What is known about one item of one worker."""

    WORN = "worn"
    NOT_SEEN = "not_seen"  # a model that can judge this kind found none: no proof that it is missing
    NOT_WORN = "not_worn"  # a person looked and it is not there
    UNCLEAR = "unclear"  # too small, hidden, or the evidence contradicts itself
    UNSUPPORTED = "unsupported"  # this model cannot judge this kind: never the same as missing


class Result(StrEnum):
    OK = "ok"
    VIOLATION = "violation"
    CHECK = "check"  # a person has to look


class Source(StrEnum):
    LIVE = "live"
    SAVED = "saved"
    SYNTHETIC = "synthetic"


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Box(Record):
    """Corners in the pixels of the upright photo."""

    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def has_an_area(self) -> Self:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("a box needs a width and a height above 0")
        return self


class Observation(Record):
    """One box exactly as the detector gave it, before cut-offs and rules."""

    id: UUID
    kind: Kind
    score: Share
    box: Box
    colour_ok: bool | None = None  # only for jackets of the photo pair: did the neon check accept it


class Tap(Record):
    """One person marked by a reviewer, near the middle of the visible upper body."""

    id: UUID
    x: Share
    y: Share
    unsure: bool = False


class Evidence(Record):
    """What one run says about one worker, before any policy."""

    person: UUID
    hard_hat: Seen
    safety_vest: Seen
    hivis_jacket: Seen


Checked = Literal[Seen.WORN, Seen.NOT_WORN, Seen.UNCLEAR]  # the only answers a person can give


class CheckedPerson(Tap):
    """What a reviewer says about one tapped person."""

    hard_hat: Checked
    safety_vest: Checked
    hivis_jacket: Checked

    def evidence(self) -> Evidence:
        return Evidence(
            person=self.id, hard_hat=self.hard_hat, safety_vest=self.safety_vest, hivis_jacket=self.hivis_jacket
        )


class NewReview(Record):
    """All people of one photo. A correction sends all of them again and says from which revision it started."""

    base: int = Field(ge=0, le=1000)  # 0: the first answer
    complete: bool  # was the whole photo checked
    reason: str | None = Field(default=None, min_length=1, max_length=500)
    people: tuple[CheckedPerson, ...] = Field(max_length=300)

    @model_validator(mode="after")
    def fits_together(self) -> Self:
        if len({p.id for p in self.people}) != len(self.people):
            raise ValueError("a person is in the list twice")
        if (self.base > 0) != (self.reason is not None):
            raise ValueError("a correction needs a reason, a first answer has none")
        return self


class PolicyRule(Record):
    """All groups are required. Within a group one item is enough."""

    requires: tuple[tuple[Kind, ...], ...] = Field(max_length=10)

    @model_validator(mode="after")
    def names_only_equipment(self) -> Self:
        if not self.requires or any(not group or Kind.PERSON in group for group in self.requires):
            raise ValueError("every group needs at least one item of equipment")
        return self


class Trial(Record):
    """A rule that counts for nobody: what would change with it?"""

    model: str
    rule: PolicyRule
    worker_rules: Literal["today-1", "candidate-1"] = "today-1"


class Decision(Record):
    result: Result
    reasons: tuple[str, ...]


class ModelManifest(Record):
    """Everything that can change the raw boxes of a detector."""

    name: str
    weights: tuple[Digest, ...] = Field(min_length=1)
    code: dict[str, Digest]
    settings: dict[str, Digest]  # files next to the weights: size, normalisation, names of the classes
    input: dict[str, Any]
    lowest_score: Share
    finds: tuple[Kind, ...]
    judges: tuple[Kind, ...]  # kinds whose absence means something; the others give "unsupported"
    cutoffs: dict[Kind, Share]
    licence: str

    @model_validator(mode="after")
    def judges_what_it_finds(self) -> Self:
        if not set(self.judges) <= set(self.finds) or set(self.cutoffs) != set(self.judges):
            raise ValueError("a detector judges only kinds it finds, each with a cut-off")
        return self


class RunRequest(Record):
    inspection: UUID
    photo: Digest
    manifest: Digest
    source: Source
    contract: Literal["1.0"] = CONTRACT


class Found(Record):
    """One box as the worker sends it. Its number is its place in the list."""

    kind: Kind
    score: Share
    box: Box
    colour_ok: bool | None = None


class TakeJob(Record):
    detectors: tuple[Digest, ...] = Field(min_length=1, max_length=20)


class Job(Record):
    """The work a worker has taken. `fence` grows with each taking: an old number can no longer write."""

    run: UUID
    inspection: UUID
    detector: Digest
    photo: Digest
    width: int
    height: int
    fence: int
    lease_until: AwareDatetime


class RunResult(Record):
    fence: int
    milliseconds: int = Field(ge=0, le=86_400_000)
    device: str = Field(min_length=1, max_length=100)
    found: tuple[Found, ...] = Field(max_length=5000)


class RunFailure(Record):
    fence: int
    error: str = Field(min_length=1, max_length=500)
    again: bool  # False: trying again would not help, for example with a photo that cannot be opened


class Login(Record):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=1, max_length=200)


class Health(Record):
    status: Literal["ok", "degraded"]
    database: bool


class Version(Record):
    version: str
    commit: str
    contract: str
    schema_revision: str | None
    models: dict[str, str]
    started: AwareDatetime


def fingerprint(value: BaseModel) -> str:
    """The same content gives the same 64 characters, whatever the order of the fields."""
    text = json.dumps(value.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()
