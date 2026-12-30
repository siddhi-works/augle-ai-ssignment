"""The first pages, with a database and without one."""

import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from assure.api.app import app


@pytest.fixture
def site(addresses: tuple[str, str], monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("ASSURE_APP_URL", addresses[1])
    monkeypatch.setenv("ASSURE_COMMIT", "<b>abc</b>")
    monkeypatch.setenv("ASSURE_TOKEN_SECRET", "")
    with TestClient(app) as client:
        yield client


def test_the_site_says_what_is_running(site: TestClient) -> None:
    answer = site.get("/version").json()
    assert answer["schema_revision"] == "0001"
    assert set(answer["models"]) == {"own-cnn-v2", "own-cnn-v2-edge", "photo-pair"}
    assert all(re.fullmatch("[0-9a-f]{64}", key) for key in answer["models"].values())
    assert site.get("/health").json() == {"status": "ok", "database": True}


def test_the_first_page_is_readable_and_safe(site: TestClient) -> None:
    page = site.get("/")
    assert "tables 0001" in page.text
    assert "invented" in page.text
    assert "<b>" not in page.text
    assert page.headers["X-Content-Type-Options"] == "nosniff"


def test_without_a_database_it_says_so_and_shows_no_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASSURE_APP_URL", "postgresql+psycopg://someone:secret-word@127.0.0.1:1/none")
    with TestClient(app) as client:
        health = client.get("/health")
        assert (health.status_code, health.json()) == (503, {"status": "degraded", "database": False})
        page = client.get("/")
        assert "not reachable" in page.text
        assert "secret-word" not in page.text


def test_the_api_works_without_any_model_library() -> None:
    code = "import sys, assure.api.app; print([m for m in ('torch', 'transformers', 'cv2') if m in sys.modules])"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path("src"), check=True)  # noqa: S603
    assert done.stdout.strip() == "[]"
