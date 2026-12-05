# Construction PPE pipeline: curation, detection and LLM data audit

Scrape openly licensed construction photos, auto-label **person**, **hard hat**
and **safety vest**, train a small detector from scratch, then audit the dataset
and training run with a retrieval + tool-calling LLM agent.

## Setup

Code and tests were run with Python 3.13 on Windows (CPU). The full
training run used a Google Colab T4 GPU. Labelling ran in batches: 25 photos on
the CPU and the rest on Colab. Colab's package versions differ from the pins in
`requirements.txt` and are listed in `outputs/colab_env.txt`.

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
python collect_and_annotate.py scrape --target 239
python collect_and_annotate.py annotate
python train.py --epochs 100 --batch-size 8 --mosaic 0.5 --workers 2
python llm_auditor.py --demo
python -m pytest tests
tensorboard --logdir runs/tb
```

To audit the committed run without retraining:
`python llm_auditor.py --demo --metrics outputs/metrics.jsonl`.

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
* Training augmentation: flip, rotation up to 10 degrees, scale 0.6 to 1.5,
  shift up to 20%, plus hue, saturation, contrast and brightness jitter.
* Mosaic: with probability 0.5 a sample is a 2x2 grid of four augmented images,
  adding variety per batch. It is switched off after 85% of the epochs so
  training ends on whole images.
* Images are normalised with ImageNet mean and standard deviation (used only as
  fixed constants; no pretrained weights are loaded by the detector).

## Model

A compact anchor-free, centre-point detector.

| Decision | Reason |
|---|---|
| 3x3 kernels only | Stacked small kernels give a large receptive field with few parameters |
| Stem plus four stride-2 stages (stride 32) | Enough context for a whole person at 512 px |
| One residual block per stage | Skip connections ease optimisation; deeper stacks would overfit this little data |
| Top-down fusion to stride 4 | Hard hats are small and need fine spatial detail |
| GroupNorm, SiLU | Behaves the same in training and evaluation with batch size 8 |
| Size and offset heads shared by all classes | Every object trains them, which matters with little data; in a shared centre cell the smaller object wins |

It is not a ResNet: no pretrained weights, no off-the-shelf layout.

* **Loss (hand-written):** penalty-reduced focal loss on Gaussian centre
  heatmaps, plus masked L1 on size (weight 0.1) and offset.
* **Optimiser:** AdamW with gradient clipping and mixed precision on GPU.
* **LR schedule:** linear warm-up, then cosine decay.
* **EMA:** an exponential moving average of the weights is evaluated and saved.
* **Early stopping and best checkpoint:** on validation mAP@0.5, patience 40,
  never before epoch 60.
* **Split:** 80/20 grouped by author, so one photo shoot cannot be in both. The
  validation file list is saved to `data/val_files.json` and reused. Photos
  added later by a validation author are left out of training.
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

239 photos, 2483 pseudo-labelled objects, 206 training and
31 validation photos. Trained on a Colab T4 with
`python train.py --epochs 100 --batch-size 8 --mosaic 0.5 --workers 2`.

**Best validation mAP@0.5: 0.3161 at epoch 100.** This is still a
modest detector; see the limitations.

| Epoch | Train loss | Val loss | mAP@0.5 |
|---|---|---|---|
| 1 | 5.8802 | 6.5244 | 0.0 |
| 10 | 3.6326 | 4.8954 | 0.0208 |
| 25 | 2.8046 | 3.9926 | 0.1256 |
| 50 | 1.9698 | 3.5484 | 0.2457 |
| 75 | 1.6087 | 3.5306 | 0.2763 |
| 85 | 1.4539 | 3.5643 | 0.2888 |
| 100 | 1.7323 | 3.6423 | 0.3161 |

Mosaic stops after epoch 85, so training loss before and after is not directly
comparable. Validation loss was lowest at epoch 64 (3.4897). The best mAP came at
the last epoch, so early stopping did not trigger.

### Comparison with the previous run

Both runs used the same 31 validation photos with identical labels.

| | Previous run | This run |
|---|---|---|
| Training photos | 124 | 206 |
| Epochs | 150 | 100 |
| Mosaic | no | yes |
| mAP@0.5 | 0.1983 | 0.3161 |
| person AP | 0.1515 | 0.2652 |
| hard hat AP | 0.2015 | 0.3238 |
| safety vest AP | 0.242 | 0.3595 |

More data and mosaic were changed together, so their separate effects are not
known.

**Sanity check** (run with the previous code): overfitting 8 real photos reached
mAP@0.5 1.0.

Logs: `outputs/train.log`, `outputs/metrics.jsonl`, `outputs/auditor_demo.md`.
Augmented sample: `outputs/augmented_sample.jpg`.

### Auditor demo (two tool-call scenarios)

Run with `GEMINI_MODEL=gemini-flash-lite-latest`.

#### Question
Find suspiciously small bounding boxes (under 0.5% of the image area). Which class is worst affected?

Retrieved: class-hard-hat, class-person, class-safety-vest, image-5, image-45, image-111, dataset-overview, training-summary

**Tool call:** `find_small_boxes({"max_area_fraction": 0.005})`
```json
{"threshold_fraction": 0.005, "small_boxes": 1172, "boxes_checked": 2483, "per_class": {"person": {"small": 417, "total": 1327, "share": 0.3142}, "safety vest": {"small": 149, "total": 405, "share": 0.3679}, "hard hat": {"small": 606, "total": 751, "share": 0.8069}}, "smallest": [{"annotation_id": 1650, "image_id": 176, "category": "hard hat", "bbox": [653.0, 246.0, 10.0, 7.0], "area_fraction": 5.8e-05}, {"annotation_id": 2421, "image_id": 234, "category": "hard hat", "bbox": [30.0, 188.0, 12.0, 7.0], "area_fraction": 6.8e-05}, {"annotation_id": 1571, "image_id": 167, "category": "hard hat", "bbox": [731.0, 458.0, 11.0, 8.0], "area_fraction": 7.2e-05}, {"annotation_id": 1022, "image_id": 98, "category": "hard hat", "bbox": [311.0, 484.0, 9.0, 9.0], "area_fraction": 7.4e-05}, {"annotation_id": 1311, "image_id": 133, "category": "hard hat", "bbox": [257.0, 628.0, 14.0, 7.0], "area_fraction": 7.7e-05}, {"annotation_id": 1574, "image_id": 167, "category": "hard hat", "bbox": [619.0, 455.0, 12.0, 8.0], "area_fraction": 7.8e-05}, {"annotation_id": 1649, "image_id": 176, "category": "hard hat", "bbox": [925.0, 236.0, 12.0, 8.0], "area_fraction": 7.9e-05}, {"annotation_id": 2411, "image_id": 233, "category": "hard hat", "bbox": [1097.0, 323.0, 14.0, 7.0], "area_fraction": 8e-05}, {"annotation_id": 1737, "image_id": 184, "category": "hard hat", "bbox": [1198.0, 559.0, 12.0, 8.0], "area_fraction": 8.1e-05}, {"annotation_id": 1185, "image_id": 120, "category": "hard hat", "bbox": [734.0
```

**Answer** (gemini-3.5-flash-lite)
To find suspiciously small bounding boxes (under 0.5% of the image area), we can use the `find_small_boxes` tool with a threshold of `0.005` [default_api:find_small_boxes].

### Findings:
- **Total small boxes (< 0.5% area):** 1,172 out of 2,483 total annotations [default_api:find_small_boxes].
- **Per-class breakdown of small boxes:**
  - **'hard hat':** 606 small boxes out of 751 total instances (**80.69%** of the class) [default_api:find_small_boxes].
  - **'safety vest':** 149 small boxes out of 405 total instances (**36.79%** of the class) [default_api:find_small_boxes].
  - **'person':** 417 small boxes out of 1,327 total instances (**31.42%** of the class) [default_api:find_small_boxes].

### Conclusion:
The class **'hard hat'** is worst affected, with **80.69%** of its instances falling under the 0.5% image area threshold (having a mean box area of 0.65% overall) [class-hard-hat, default_api:find_small_boxes]. Note that the dataset uses unverified pseudo-labels from Grounding DINO and SAM [dataset-overview].

#### Question
Is there a class imbalance in this dataset, and could it explain the validation results in the training log?

Retrieved: dataset-overview, epoch-55, epoch-89, epoch-51, epoch-100, epoch-91, training-summary

**Tool call:** `class_distribution({})`
```json
{"classes": {"person": {"instances": 1327, "images_containing": 234, "mean_box_area_fraction": 0.0433}, "hard hat": {"instances": 751, "images_containing": 225, "mean_box_area_fraction": 0.0065}, "safety vest": {"instances": 405, "images_containing": 216, "mean_box_area_fraction": 0.0299}}, "imbalance_ratio_max_over_min": 3.28, "total_images": 239, "images_without_annotations": 1}
```

**Answer** (gemini-3.5-flash-lite)
Based on the dataset overview and class distribution statistics:

1. **Class Imbalance:**
   - Yes, there is a class imbalance in the dataset. The class imbalance ratio (largest/smallest class) is **3.28** [dataset-overview]. 
   - Looking at the specific instance counts per class from the distribution tool:
     - `person`: 1,327 instances
     - `hard hat`: 751 instances
     - `safety vest`: 405 instances

2. **Can it explain the validation results?**
   - **Dataset context & training setup:** The dataset consists of 239 images (206 training, 31 validated) trained over 100 epochs [training-summary], with labels that are unverified pseudo-labels from Grounding DINO and SAM [dataset-overview].
   - **Validation results:** The model achieves a best validation mAP@0.5 of **0.3161** at epoch 100 [training-summary], with per-class AP@0.5 scores of:
     - `person`: 0.2652 [training-summary]
     - `hard hat`: 0.3238 [training-summary]
     - `safety vest`: 0.3595 [training-summary]
   - **Analysis:** While there is a moderate class imbalance (ratio of 3.28) [dataset-overview], the per-class AP@0.5 scores show that the minority class (`safety vest`, with 405 instances) actually achieves the *highest* AP@0.5 (0.3595), whereas the majority class (`person`, with 1,327 instances) achieves the *lowest* AP@0.5 (0.2652) [training-summary]. Therefore, direct class imbalance alone does not cleanly explain the relative validation performance across classes. 
   - Given the small scale of the dataset (239 total images) [dataset-overview] and the use of unverified pseudo-labels [dataset-overview], factors such as object scale, visual occlusion, or pseudo-label noise are more likely contributors to the validation results. (Note: Any specific underlying cause beyond the numbers remains a hypothesis.)

Note on the second answer: naming object scale, occlusion or label noise as
"more likely" causes is the language model's hypothesis. No experiment here
tests it.

## Limitations

* There is no separate test set. The best epoch is chosen on the validation
  set, so the reported best mAP is optimistic.
* **No human ground truth.** Validation labels are also model pseudo-labels, so
  mAP measures agreement with Grounding DINO, not real accuracy.
* The pseudo-labels have visible errors. In `outputs/augmented_sample.jpg` the
  hard hats in a group photo are unlabelled, some people there have no person
  box, and a blue T-shirt is labelled as a safety vest.
* Still little data for a from-scratch detector, and only 31 validation photos.
* `gemini-flash-latest` is a moving alias; set `GEMINI_MODEL` to pin one. The
  demo log records the version that answered.
* Commons pages and files can change, so a fresh scrape may not give identical
  images.
