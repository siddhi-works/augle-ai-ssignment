# Inspection assurance

Can we trust what an AI safety inspection decided? This project checks which workers a model missed, compares two
configurations, and repeats a decision under another rule. **Work in progress. The client in it is invented.**

## Run it

Needs Python 3.13 and PostgreSQL 17. All commands run inside this folder.

```
python -m venv .venv
.venv/Scripts/pip install -c requirements.lock -e ".[dev]"
copy .env.example .env                        (then put in your own passwords)
.venv/Scripts/python scripts/setup_database.py
.venv/Scripts/python scripts/seed_demo.py     (an invented company; its passwords are written to .env)
.venv/Scripts/uvicorn assure.api.app:app      (http://127.0.0.1:8000, API pages under /docs)
.venv/Scripts/pytest
```

A whole folder of photos with a `photos.csv` (columns `file` and `captured_at`) goes in with one command. It writes a receipt
with one line per file and can be started again if it was stopped:

```
.venv/Scripts/python scripts/import_folder.py FOLDER --site "Riverside flats"
```

Every decision can be taken along as a receipt and worked out again on any computer, without the website and its database:

```
.venv/Scripts/python scripts/check_receipt.py receipt.json photo.jpg
```

The models run in a second program with its own environment (PyTorch, transformers, OpenCV, Pillow, httpx, pydantic). Put the
places of the weights in `.env`, then:

```
.venv-worker/Scripts/python worker/main.py --once
```

How it is built and why: [docs/architecture.md](docs/architecture.md).

## Limits

The detectors may be used for non-commercial purposes only, because part of their training photos is CC BY-NC-SA 4.0.
No result here certifies that a place is safe.
