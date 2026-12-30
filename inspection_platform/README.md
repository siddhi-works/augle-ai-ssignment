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

**On a small computer at the site** the own CNN runs without PyTorch: only onnxruntime, OpenCV, numpy, Pillow, httpx and
pydantic. The file is written once on a computer with PyTorch, and its place goes into `ASSURE_EDGE_WEIGHTS`:

```
.venv-worker/Scripts/python worker/export_edge.py ppe_cnn_v2.pt ppe_cnn_v2_edge.onnx
.venv-worker/Scripts/python worker/main.py --ahead 50
```

If the connection breaks, it goes on with up to 50 photos that it has fetched already, and sends the results later.

| Own CNN, one photo, 4 threads of a laptop processor | PyTorch | Edge file |
|---|---|---|
| Median time | 770 ms | 480 ms |
| Memory at most | 431 MB | 300 MB |
| Start | 10 s | 0.5 s |
| Answers per worker on 106 photos | | the same on all |

Measured on a laptop, not on a real edge device.

**Questions in words** need a key for Gemini in `ASSURE_GEMINI_KEY`. Without it everything else works.

How it is built and why: [docs/architecture.md](docs/architecture.md).

## Limits

The detectors may be used for non-commercial purposes only, because part of their training photos is CC BY-NC-SA 4.0.
No result here certifies that a place is safe.
