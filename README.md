# Construction PPE pipeline: curation, detection and LLM data audit

Scrape openly licensed construction photos, auto-label **person**, **hard hat**
and **safety vest**, train a small detector from scratch, then audit the dataset
and training run with a retrieval + tool-calling LLM agent.

## Setup

Tested with Python 3.13 on Windows, CPU only.

```
python -m pip install -r requirements.txt
python -m playwright install chromium
```

For the auditor, put a Gemini API key in a `.env` file (it is git-ignored):

```
GEMINI_API_KEY=your-key
```

## Run

```
python collect_and_annotate.py scrape --target 220
python collect_and_annotate.py annotate
python train.py
python llm_auditor.py --demo
python -m pytest tests
tensorboard --logdir runs/tb
```

## Data

* **Source:** Wikimedia Commons category and file pages, fetched with
  Playwright. `Special:` search and `api.php` are disallowed by robots.txt and
  are not used. Requests are sequential, at least 1 s apart, and honour
  `Retry-After`. Set `SCRAPER_CONTACT` to add contact details to the User-Agent.
* **Filtering:** open licences only, JPEG, short side of at least 720 px, near
  duplicates removed by difference hash, at most 12 photos per author.
* **Attribution:** `data/manifest.csv` records each photo's page, author and
  licence. Image files are not committed.
* **Labels:** Grounding DINO tiny proposes boxes (one combined prompt; merged
  phrases are discarded; per-class NMS); SAM ViT-B turns each box into a mask. Boxes and areas are
  recomputed from the saved polygons so the three fields agree.
* **Validation:** JSON schema, unique ids, valid references, boxes inside the
  image, and loading through `pycocotools`. A failure raises an error.

## Preprocessing geometry

* One 3x3 matrix per sample composes letterbox, flip, rotation, scale and shift,
  and is applied to both pixels and polygons.
* COCO coordinates are continuous (pixel 0 covers `[0, 1)`), while
  `cv2.warpAffine` puts pixel centres at integers, so the image matrix is
  conjugated with a half-pixel shift.
* Boxes are recomputed from the transformed masks. Rotating box corners would
  inflate them.
* Objects with less than 25% of their area left on the canvas are dropped.
* Large downscales are pre-shrunk with `INTER_AREA` to limit aliasing.
* Images are normalised with ImageNet mean and standard deviation (used only as
  fixed constants; no pretrained weights are loaded by the detector).

## Model

A compact anchor-free, centre-point detector.

| Decision | Reason |
|---|---|
| 3x3 kernels only | Stacked small kernels give a large receptive field with few parameters |
| Stem plus four stride-2 stages (stride 32) | Enough context for a whole person at 384 px |
| One residual block per stage | Skip connections ease optimisation; deeper stacks would overfit this little data |
| Top-down fusion to stride 4 | Hard hats are small and need fine spatial detail |
| GroupNorm, SiLU | Behaves the same in training and evaluation with batch size 8 |
| Per-class size and offset heads | A person and a vest often share a centre cell |

It is not a ResNet: no pretrained weights, no off-the-shelf layout.

* **Loss (hand-written):** penalty-reduced focal loss on Gaussian centre
  heatmaps, plus masked L1 on size (weight 0.1) and offset.
* **Optimiser:** AdamW, gradient clipping, `ReduceLROnPlateau` (patience 3).
* **Early stopping:** on validation loss, patience 8, longer than the
  scheduler's so a lower learning rate gets a chance first.
* **Split:** 80/20 grouped by author, so one photo shoot cannot be in both.
* **Tracking:** TensorBoard curves and augmented samples every epoch, plus
  `runs/metrics.jsonl` for the auditor.

## Auditor

* The JSON is turned into short text chunks (dataset, class, image, epoch),
  embedded with MiniLM into an in-memory Chroma store. The dataset and training
  summaries are always included in the context.
* Tools: `find_small_boxes`, `class_distribution`, `get_image_annotations`.
  Arguments are validated, errors are returned to the model, and the loop is
  capped at 5 rounds.
* The loop is written by hand with `google-genai` (no agent framework).

## Results

**Partial run.** 155 photos were collected, but only 10 were labelled
(110 annotations) before this version, because labelling ran on CPU. The
detector was trained for 8 epochs with `python train.py --epochs 8 --batch-size 4`.
These numbers show that the pipeline runs, not model quality.

| Epoch | Train loss | Val loss | mAP@0.5 |
|---|---|---|---|
| 1 | 8.2378 | 7.4704 | 0.0 |
| 2 | 6.3522 | 9.7998 | 0.0 |
| 3 | 6.2903 | 6.0401 | 0.0 |
| 4 | 5.2008 | 5.363 | 0.0 |
| 5 | 4.8444 | 5.1047 | 0.0 |
| 6 | 4.4959 | 4.8584 | 0.0 |
| 7 | 4.6118 | 4.2696 | 0.0554 |
| 8 | 4.0334 | 4.9242 | 0.0554 |

Logs: `outputs/train.log`, `outputs/metrics.jsonl`, `outputs/auditor_demo.md`.
Augmented sample: `outputs/augmented_sample.jpg`.

### Auditor demo (two tool-call scenarios)

Run with `GEMINI_MODEL=gemini-flash-lite-latest`, because the default model was not responding.

#### Question
Find suspiciously small bounding boxes (under 0.5% of the image area). Which class is worst affected?

Retrieved: class-hard-hat, class-person, class-safety-vest, image-5, image-2, image-7, dataset-overview, training-summary

**Tool call:** `find_small_boxes({"max_area_fraction": 0.005})`
```json
{"threshold_fraction": 0.005, "small_boxes": 26, "boxes_checked": 110, "per_class": {"person": {"small": 1, "total": 50, "share": 0.02}, "safety vest": {"small": 3, "total": 33, "share": 0.0909}, "hard hat": {"small": 22, "total": 27, "share": 0.8148}}, "smallest": [{"annotation_id": 10, "image_id": 1, "category": "hard hat", "bbox": [588.0, 30.0, 23.0, 17.0], "area_fraction": 0.000358}, {"annotation_id": 69, "image_id": 6, "category": "hard hat", "bbox": [823.0, 338.0, 25.0, 16.0], "area_fraction": 0.000366}, {"annotation_id": 73, "image_id": 6, "category": "hard hat", "bbox": [781.0, 343.0, 22.0, 19.0], "area_fraction": 0.000383}, {"annotation_id": 12, "image_id": 1, "category": "hard hat", "bbox": [462.0, 193.0, 29.0, 21.0], "area_fraction": 0.000558}, {"annotation_id": 109, "image_id": 10, "category": "hard hat", "bbox": [273.0, 211.0, 32.0, 20.0], "area_fraction": 0.000585}, {"annotation_id": 72, "image_id": 6, "category": "hard hat", "bbox": [883.0, 331.0, 32.0, 25.0], "area_fraction": 0.000733}, {"annotation_id": 68, "image_id": 6, "category": "hard hat", "bbox": [744.0, 334.0, 39.0, 24.0], "area_fraction": 0.000857}, {"annotation_id": 91, "image_id": 9, "category": "hard hat", "bbox": [677.0, 201.0, 35.0, 28.0], "area_fraction": 0.000898}, {"annotation_id": 94, "image_id": 9, "category": "hard hat", "bbox": [730.0, 175.0, 37.0, 30.0], "area_fraction": 0.001017}, {"annotation_id": 108, "image_id": 10, "category": "hard hat", "bbox": [392.0, 199.0, 40.0, 28.0], "area_fr
```

**Answer** (gemini-3.5-flash-lite)
To find suspiciously small bounding boxes (under 0.5% of the image area), we can check the tool results for small boxes across all classes [find_small_boxes]:

- **Total small boxes found:** 26 out of 110 annotations [find_small_boxes].
- **Breakdown by class:**
  - **Hard hat:** 22 small boxes out of 27 total instances (81.48% of the class is under 0.5% area) [find_small_boxes].
  - **Safety vest:** 3 small boxes out of 33 total instances (9.09% of the class) [find_small_boxes].
  - **Person:** 1 small box out of 50 total instances (2.00% of the class) [find_small_boxes].

Note that the dataset labels are unverified pseudo-labels from Grounding DINO and SAM [dataset-overview]. 

**Conclusion:** The **hard hat** class is the worst affected, with 22 of its 27 instances falling under the 0.5% area threshold [find_small_boxes, class-hard-hat].

#### Question
Is there a class imbalance in this dataset, and could it explain the validation results in the training log?

Retrieved: dataset-overview, epoch-6, epoch-3, epoch-5, epoch-1, epoch-4, training-summary

**Tool call:** `class_distribution({})`
```json
{"classes": {"person": {"instances": 50, "images_containing": 9, "mean_box_area_fraction": 0.0486}, "hard hat": {"instances": 27, "images_containing": 9, "mean_box_area_fraction": 0.0135}, "safety vest": {"instances": 33, "images_containing": 9, "mean_box_area_fraction": 0.0219}}, "imbalance_ratio_max_over_min": 1.85, "total_images": 10, "images_without_annotations": 0}
```

**Answer** (gemini-3.5-flash-lite)
Based on the dataset overview and class distribution tool results:

1. **Class Imbalance**: Yes, there is a class imbalance with an imbalance ratio (largest/smallest) of **1.85** [dataset-overview]. The dataset contains 50 instances of `person`, 33 instances of `safety vest`, and 27 instances of `hard hat` across 10 images [class_distribution]. 

2. **Explanation of Validation Results**: While class imbalance is present, it is relatively mild (1.85). The training logs show that the validation mAP@0.5 remained at **0.0** for most of the training run (epochs 1 through 6) and only reached **0.0554** at epoch 7 [epoch-1, epoch-3, epoch-4, epoch-5, epoch-6, training-summary]. This severe lack of performance (mAP near zero) is primarily driven by the fact that the dataset labels are unverified pseudo-labels generated by Grounding DINO and SAM [dataset-overview], rather than the mild class imbalance ratio of 1.85 [dataset-overview].

**Check on answer 2:** its causal claim is not supported. mAP is near zero mainly because training used only 8 images for 8 epochs. Pseudo-labels cannot explain it, since validation labels come from the same labelling model.

## Limitations

* **No human ground truth.** Validation labels are also model pseudo-labels, so
  mAP measures agreement with Grounding DINO, not real accuracy.
* Very little data for a from-scratch detector.
* `gemini-flash-latest` is a moving alias; set `GEMINI_MODEL` to pin one. The
  demo log records the version that answered.
* Commons pages and files can change, so a fresh scrape may not give identical
  images.
