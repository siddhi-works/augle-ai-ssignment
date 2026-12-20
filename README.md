# Construction PPE detection and LLM data audit

Detects **person**, **hard hat** and **safety vest**. Photos are scraped and
auto-labelled, a CNN is trained from scratch, and an LLM agent audits the data.

## Setup and run

```
python -m pip install -r requirements.txt
python -m playwright install chromium
```

Put `GEMINI_API_KEY=your-key` in a `.env` file (git-ignored).

```
python collect_and_annotate.py scrape --target 500
python collect_and_annotate.py annotate
python train.py --epochs 100 --batch-size 8 --mosaic 0.5 --workers 2
python train.py --init runs/best.pt --epochs 30 --lr 5e-4   # after adding photos
python prepare_atharion.py <folder>                         # add the Atharion set
python train.py --annotations data_ext/annotations.json --init runs/best.pt --epochs 50 --lr 3e-4 --copy-paste 0.5
python evaluate.py runs/best.pt
python analysis/error_breakdown.py               # where the score is lost
python analysis/compare_models.py A.pt B.pt      # paired comparison with a 95% range
python llm_auditor.py --demo
python demo.py      # app at http://localhost:8770: live camera, ask the data, results
python supervise.py # same app, restarted automatically if it stops
python export_onnx.py  # optional: ONNX files, about 20-25% faster on CPU; the app uses them if they match the weights
python -m pytest tests
```

## Live demo

* **Streamlit app** (`app/streamlit_app.py`): photo check from samples, upload
  or a camera snapshot, a Gemini chat about the data, and the results.
  Deployed on Streamlit Community Cloud: *link to be added*.
* **Full local app** (`python demo.py`, http://localhost:8770): adds live
  camera video.
* **Planned host:** live video needs a long-running server with more memory, so
  the full app is meant for a Hugging Face Docker Space
  (`deploy/huggingface/`). Streamlit is used for now because of time.

## Running it

* `GET /healthz` shows whether the model and the AI helper are loaded, the model version
  (file hash and epoch), uptime, request and error counts.
* Every request is logged with its time in `logs/app.log`; crashes also go to `logs/crash.log`,
  and `supervise.py` records each stop and its exit code in `logs/supervisor.log`.
* Each `/detect` answer carries the model version. Question text is never logged.

## Project report

The app has a **Project report** tab with three views: a one-page **quick sheet** (numbers, steps, score bars,
lessons, limits), a short version, and the **detailed** report (a flowchart and table per stage, experiment
timeline and graphs, limitations with solutions). Each has a PDF download. The Live check page can also save a
result sheet (photo and worker checklist) as an image. `python report/build_report.py` rebuilds the tab and
`report/Project_Report.pdf` from `report/content.py` and `outputs/`.

## Tests

77 offline tests (no downloads, GPU or API key) cover scraping filters, COCO
validation, image and mask geometry, data loading, targets, loss, a training
step, mAP, test-time augmentation, label correction, the safety check and the
auditor's tools and call limit, the per-class cut-offs, the structure of the project report, and the server's
health check, logging, error handling and auto-restart.

## Architecture

* **Data:** Playwright on Wikimedia Commons (open licences, see
  `data/manifest.csv`); Grounding DINO + SAM labels in validated COCO JSON.
* **Preprocessing:** one affine matrix for pixels and polygons; boxes are
  recomputed from the warped masks; flip, rotate, scale, shift, colour, mosaic.
* **Model:** custom anchor-free centre-point CNN, 2.55M parameters, no
  pretrained backbone. Residual stages with top-down fusion to stride 4 keep
  small hard hats visible; GroupNorm suits batch size 8; heatmap, size and
  offset heads.
* **Inference:** heatmap peaks, then per-class non-maximum suppression.
* **Training:** focal + L1 loss, AdamW, warm-up and cosine schedule, EMA, early
  stopping on mAP, TensorBoard. Split by photographer.
* **Auditor:** Chroma retrieval over annotations and training log, with Python
  tools for box areas and class balance, in a capped Gemini tool-calling loop.

## Results

The final model trains on 462 own photos plus 791 images of the public
**Atharion PPE v1.0** set (human labels, from Ultralytics Construction-PPE,
AGPL-3.0, and Construction Site Safety, CC BY 4.0). The detector is the same
custom CNN with no pretrained backbone. Atharion images are not in this
repository.

| mAP@0.5 | 500 own photos | + Atharion | + copy-paste (final) |
|---|---|---|---|
| Atharion test, 169 human-labelled images | 0.306 | 0.699 | **0.710** |
| Own 31 photos, hand-corrected labels | 0.357 | 0.418 | **0.428** |
| Own 31 photos, automatic labels | 0.391 | 0.452 | **0.468** |

| Final model, AP@0.5 | Atharion test | Own, hand-corrected |
|---|---|---|
| person | 0.555 | 0.404 |
| hard hat | 0.772 | 0.343 |
| safety vest | 0.804 | 0.536 |

* The Atharion test images were never trained on, but come from the same
  sources as the added training data. The own photos are the harder, separate check.
* Duplicate removal (NMS, IoU 0.5) accounts for a large part of the gain: before
  it, most person boxes were duplicates. Values from 0.4 to 0.6 scored alike.
* Earlier runs, scored without it: 0.198 (155 photos), 0.316 (239), 0.370 (500).
* Copy-paste added little (about 0.01).

**Limits:** own-photo scores remain modest; their 31 images are a small sample;
person is the weakest class.

## Sample output and run log

![Augmented samples](outputs/sample_checked.jpg)

The augmentation pipeline on hand-checked photos: boxes and masks follow the
pixels. Automatic training labels do contain errors; a training-time sample is in
`outputs/augmented_sample.jpg`.

```
VALID: 1423 images, 9217 annotations
device=cuda train=1253 val=170 parameters=2.55M
epoch  1  train_loss 1.9982  val_loss 3.3747  mAP@0.5 0.6808
epoch 10  train_loss 1.95  val_loss 3.3503  mAP@0.5 0.6762
epoch 20  train_loss 1.8143  val_loss 3.3632  mAP@0.5 0.677
epoch 30  train_loss 1.7128  val_loss 3.3445  mAP@0.5 0.688
epoch 40  train_loss 1.6427  val_loss 3.2991  mAP@0.5 0.6958
epoch 50  train_loss 1.9331  val_loss 3.2725  mAP@0.5 0.7212
```

Auditor tool calls from the demo run on the 500 own photos (full answers in
[outputs/auditor_demo.md](outputs/auditor_demo.md)):

* *Find suspiciously small bounding boxes (under 0.5% of the image area). Which class is worst affected?*
  calls `find_small_boxes({"max_area_fraction": 0.005})`
* *Is there a class imbalance in this dataset, and could it explain the validation results in the training log?*
  calls `class_distribution({})`
