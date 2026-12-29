"""Settings come from the environment. On a developer's computer a private .env file fills the gaps."""

import os
from functools import cache
from pathlib import Path

ENV_FILE = Path(".env")


@cache
def _file() -> dict[str, str]:
    if not ENV_FILE.is_file():
        return {}
    lines = (line.strip() for line in ENV_FILE.read_text(encoding="utf-8").splitlines())
    pairs = (line.partition("=") for line in lines if line and not line.startswith("#"))
    return {name.strip(): value.strip() for name, _, value in pairs}


def setting(name: str, default: str | None = None) -> str:
    value = os.environ.get(name) or _file().get(name) or default
    if value is None:
        raise RuntimeError(f"{name} is not set. See .env.example")
    return value
