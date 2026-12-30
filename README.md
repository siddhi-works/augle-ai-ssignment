# Construction PPE detection and LLM data audit

Detects **person**, **hard hat** and **safety vest** on construction photos and checks who wears what.
Two detectors: my own CNN, trained from random weights (12.5M parameters, mAP@0.5 **0.853** on the final test), and a pair
of pretrained open-source detectors fine-tuned here (**0.913**). An LLM agent answers questions about the data.
On photos that share no known scene with the training data the scores are lower, see [Results](#results).

**In progress:** [inspection_platform](inspection_platform/README.md), a platform that tests what such a detector misses and
repeats its decisions under another rule. The client in it is invented.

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

The commands above train the first version. Version 2 is made by `pretrain_v2.py` (COCO) and `finetune_v2.py` (PPE photos).
Large photo collections are kept outside the repository: set `PPE_STORE` to their folder (`paths.py`).

## Live demo

* **Streamlit app** (`app/streamlit_app.py`): checks a sample, an uploaded photo or a camera
  snapshot with version 2 of my CNN, shows the final test, and answers questions about the data.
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

274 offline tests (no downloads, GPU or API key) cover scraping filters, COCO
validation, image and mask geometry, data loading, targets, loss, a training
step, mAP, test-time augmentation, label correction, the safety check and the
auditor's tools and call limit, the per-class cut-offs, the structure of the project report, and the server's
health check, logging, error handling and auto-restart.

## Architecture

* **Data:** Playwright on Wikimedia Commons (open licences, see
  `data/manifest.csv`); Grounding DINO + SAM labels in validated COCO JSON.
* **Preprocessing:** one affine matrix for pixels and polygons; boxes are
  recomputed from the warped masks; flip, rotate, scale, shift, colour, mosaic.
* **Model, version 2** (`detector_v2.py`): custom anchor-free centre-point CNN, 12.5M parameters, trained from random
  weights. Residual stages with top-down fusion to stride 4 keep small hard hats visible; one box map per class;
  many cells of an object learn its box (GIoU loss).
* **Model, version 1** (`train.py`): 2.55M parameters, GroupNorm, heatmap, size and offset heads.
* **Photo pair** (`photo_detector.py`): RT-DETR-R18 and D-FINE-S, pretrained, fine-tuned here.
* **Inference:** heatmap peaks, then per-class non-maximum suppression.
* **Training, version 1:** focal + L1 loss, AdamW, warm-up and cosine schedule, EMA, early
  stopping on mAP, TensorBoard. Split by photographer.
* **Auditor:** Chroma retrieval over annotations and training log, with Python
  tools for box areas and class balance, in a capped Gemini tool-calling loop.

## Results

### Final test

Run once on 122 closed photos (95 scenes, 1,016 labelled objects) that are in no training list.
The choice of models was written down before. All scores are mAP@0.5.

| | Final test | 43 photos, no overlap found | People on 40 plant cameras (AP) | 300 SH17 photos |
|---|---|---|---|---|
| Own CNN, model D (2.6M parameters) | 0.705 | 0.514 | 0.491 | 0.402 |
| **Own CNN, version 2** (12.5M) | **0.853** | 0.708 | 0.808 | 0.614 |
| RT-DETR-R18, pretrained, fine-tuned here | 0.896 | 0.786 | 0.889 | 0.668 |
| **RT-DETR + D-FINE-S, joined** | **0.913** | 0.830 | 0.947 | 0.700 |

* **Version 2** is trained from random weights: first on COCO, then on the PPE photos. It starts from no
  pretrained weights. Its training labels are mostly made by people (public sets), but were partly made, checked or
  corrected with pretrained models. Against model D: +0.148 on the final test (95% interval 0.099 to 0.201). Size, COCO, labels and photos
  changed together, so the cause of the gain is not known.
* **The pair** looks at each photo whole and in two enlarged halves. Against RT-DETR: +0.017 (0.002 to 0.031), a
  small gain. If double boxes are first removed from RT-DETR's result, +0.014 is left (-0.002 to 0.028, not shown).
  `python demo.py --photo-model <RT-DETR folder> <D-FINE-S folder>` (in this order) uses it for the careful photo check, about 5 s per photo on a
  laptop. The camera uses model D.
* **Vest or jacket:** at the app's cut-off the pair takes 1 of 32 other garments with sleeves for a vest and finds 48 of 71 real vests.
  A person later sorted the 32 by a strict rule (neon cloth and reflective strips): 17 are hi-vis jackets, 12 uniforms, 2 vests, 1 normal.
* **Not solved:** the pair finds almost no helmet that is carried in the hand (1 of 41). A D-FINE-M trained with
  pasted carried helmets finds 31 of 41, and 8 of 14 from another source, but scores lower on the 43 photos.
* The 71 vests, 32 garments with sleeves and 41 carried helmets helped to choose and correct the models, so these counts are not
  independent. The 14 are. A person judged the 32 garments; the vests and helmets were sorted by eye with image models.
* The 43 photos hold some altered pictures and wrong vest labels, found later (`decisions.md`, D105 and D106).
* The last three columns were used to choose models. They come from
  `analysis/pass_marks.py`; `analysis/scene_scores.py` (table below) gives model D 0.510 on the same 43 photos.
* The final test comes from a photo collection that is also in the training data (other scenes), so it is not a
  test of a new site.
* Version 2 also learned people from 228 frames of *Person Detection on Construction Sites* (V. Waurich, J. Taesch,
  G. Siedel, F. Wolny, v2, 2025, [doi:10.5281/zenodo.14884208](https://doi.org/10.5281/zenodo.14884208), CC BY-SA 4.0).
* The weights of version 2 are in `app/ppe_cnn_v2.pt`, for non-commercial use only, because of the training data
  (`app/CREDITS.md`). The weights of the pair and of model D are not in this repository.

### Photos with no training scene found

77 photos (251 people) with labels checked by hand; no scene shared with the training photos was found. They were used for many decisions, so these are development scores,
not a final test. The labels have faults; places with a missing label are added here as real objects.

| | mAP@0.5 | People found | Workers with hat and vest both right |
|---|---|---|---|
| **Own CNN, version 2** | 79.4 | 70.1% | 64.0% |
| **Photo pair**, whole photo, cut-offs of the app | **88.2** | 78.1% | 68.5% |
| Photo pair, whole photo, cut-offs 0.1 lower | same | 82.1% | 74.5% |

* **Per worker** (`worker_eval.py`): 200 people judged on both items; a worker who is not found counts as wrong. Good box
  scores hide this: 88 for boxes is only 68.5% of workers fully right.
* **The app also looks at two enlarged halves of a photo.** Measured that way the pair finds 81.3% of the people and gets the same 68.5% of the workers right,
  with 41 instead of 36 false people and 9 instead of 7 people wrongly said to wear an item.
* **Lower cut-offs have a price** (whole photos)**:** people wrongly said to wear an item rise from 7 to 12, false people from 36 to 55. The app keeps the
  careful cut-offs.
* The score of the pair moves between 87.1 and 89.0 with the way label faults are handled.
* The lead of the pair per worker is clear only if boxes must fit well: 7.0 points at overlap 0.5 (0.6 to 13.7), 2.0 at 0.3 (-4.9 to 8.9),
  compared with the best newer training run of the own CNN at a similar number of false people.
* Newer trainings of the own CNN gained 0.9 to 1.5 points and did not reach the mark set before, so version 2 stays.
* **161 closed photos** from an open photo collection (453 workers judged, labels by image models): the photo pair with the app's settings gets hat and vest both right for
  73.1% (67.6 to 78.7) and wrongly says "worn" for 9.7% of the people who lack an item. Own CNN version 2: 60.3% and 16.4%. New rules that join boxes to
  workers were tested there too: 75.1%, not a proven gain (+2.0 points, -0.5 to 4.7), so the app does not use them.
* **Performance at a real site is not verified.**

Rules, intervals and failed attempts: `decisions.md`, D94 to D138.

### First version (round 1)

The first model trains on 462 own photos plus 791 images of the public
**Atharion PPE v1.0** set (human labels, from Ultralytics Construction-PPE,
AGPL-3.0, and Construction Site Safety, CC BY 4.0). The detector is the same
custom CNN with no pretrained backbone. Atharion images are not in this
repository.

| mAP@0.5 | 500 own photos | + Atharion | + copy-paste |
|---|---|---|---|
| Atharion test, 169 human-labelled images | 0.306 | 0.699 | **0.710** |
| Own 31 photos, hand-corrected labels | 0.357 | 0.418 | **0.428** |
| Own 31 photos, automatic labels | 0.391 | 0.452 | **0.468** |

| First model, AP@0.5 | Atharion test | Own, hand-corrected |
|---|---|---|
| person | 0.555 | 0.404 |
| hard hat | 0.772 | 0.343 |
| safety vest | 0.804 | 0.536 |

* The Atharion test images were never trained on, but the set shares scenes with
  the training data (next table). The own photos are the harder, separate check.
* Duplicate removal (NMS, IoU 0.5) accounts for a large part of the gain: before
  it, most person boxes were duplicates. Values from 0.4 to 0.6 scored alike.
* Earlier runs, scored without it: 0.198 (155 photos), 0.316 (239), 0.370 (500).
* Copy-paste added little (about 0.01).

#### The outside score includes scenes from training

A later by-eye review put each of the 169 Atharion test photos beside its closest
training photos. Many show a person or place from training. Model D was trained on
more data, which even holds some of the same photos, so fewer test photos are new to it.

| Model, mAP@0.5, original labels | All 169 | Overlap with its training | No overlap found | People found there (score 0.30) |
|---|---|---|---|---|
| First model (round 1) | 0.710 | 0.922 (91 photos) | **0.561** (71 photos) | 65 of 212 |
| Model D (round 2, used by the local app) | 0.749 | 0.929 and 0.887 (91 and 28 photos) | **0.510** (43 photos) | 42 of 167 |

7 photos are unclear and only count in "All". The last columns of the two rows are
different photos: on the same 43 photos the round 1 model scores 0.471 (34 of 167 people).

The photos without overlap are also harder: more people per photo, and smaller ones.
They were picked after testing, are not separate sites, and the review can have missed
overlaps. Performance at a new site is not verified. (`analysis/scene_scores.py`)

**Limits:** own-photo scores remain modest; their 31 images are a small
sample; person is the weakest class.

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
