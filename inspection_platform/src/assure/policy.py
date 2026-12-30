"""The safety rule: what does the evidence about one worker mean under one version of a policy?

A pure function. It reads no database, no clock and no photo, so it can be tested with a table and repeated years later.
"""

import hashlib
from pathlib import Path

from assure.contract import Decision, Evidence, PolicyRule, Result, Seen


def one_group(words: list[Seen]) -> Result:
    """The answer for one group, for example [NOT_SEEN, WORN] for "vest or jacket"."""
    if Seen.WORN in words:
        return Result.OK
    if Seen.UNCLEAR in words or Seen.UNSUPPORTED in words:  # it could be there, and nobody can say
        return Result.CHECK
    return Result.VIOLATION


def all_groups(answers: list[Result]) -> Result:
    """The answer for the worker, from the answers of the groups, for example [OK, CHECK]."""
    if Result.VIOLATION in answers:  # one missing item is enough, whatever is unclear about the others
        return Result.VIOLATION
    if Result.CHECK in answers:
        return Result.CHECK
    return Result.OK


def decide(evidence: Evidence, rule: PolicyRule) -> Decision:
    """Every group of the rule is required. Within a group one worn item is enough."""
    answers, reasons = [], []
    for group in rule.requires:
        words = [Seen(getattr(evidence, kind.value)) for kind in group]
        answer = one_group(words)
        answers.append(answer)
        if answer is not Result.OK:
            known = [f"{k.value} {w.value}".replace("_", " ") for k, w in zip(group, words, strict=True)]
            reasons.append(", ".join(known))
    return Decision(result=all_groups(answers), reasons=tuple(reasons))


# Changes with every change of this file, so an old decision always names the code it came from.
CODE_VERSION = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
