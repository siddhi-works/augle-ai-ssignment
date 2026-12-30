"""Passwords, tokens and the wait after wrong tries."""

from uuid import uuid4

import pytest

from assure.auth import LIFETIME, Throttle, hash_password, make_token, password_fits, read_token

SECRET = "only-for-tests-" * 4


def test_a_password_is_not_stored_and_can_be_checked() -> None:
    stored = hash_password("correct horse")
    assert "correct" not in stored
    assert stored != hash_password("correct horse")  # another salt
    assert password_fits("correct horse", stored)
    assert not password_fits("correct horsf", stored)
    assert not password_fits("correct horse", None)
    assert not password_fits("none", "none")


def test_a_token_ends_and_cannot_be_changed() -> None:
    member, organisation = uuid4(), uuid4()
    token, ends = make_token(member, organisation, SECRET, now=1000)
    assert ends == 1000 + LIFETIME
    assert read_token(token, SECRET, now=ends - 1) == (member, organisation)
    assert read_token(token, SECRET, now=ends) is None
    assert read_token(token, "x" * 40, now=1001) is None
    body, _, mark = token.partition(".")
    other = make_token(uuid4(), organisation, SECRET, now=1000)[0].partition(".")[0]
    assert read_token(f"{other}.{mark}", SECRET, now=1001) is None
    assert read_token(f"{body}.", SECRET, now=1001) is None


@pytest.mark.parametrize("token", ["", ".", "a.b", "é.é", "a" * 5000])
def test_nonsense_is_no_token(token: str) -> None:
    assert read_token(token, SECRET) is None


def test_after_wrong_tries_one_has_to_wait() -> None:
    door = Throttle(tries=3, seconds=60)
    for second in range(3):
        assert not door.blocked("a", now=second)
        door.failed("a", now=second)
    assert door.blocked("a", now=3)
    assert not door.blocked("b", now=3)
    assert not door.blocked("a", now=61)
    door.failed("b", now=3)
    door.passed("b")
    assert "b" not in door.wrong
