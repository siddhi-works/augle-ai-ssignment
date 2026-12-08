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
python llm_auditor.py --demo
python demo.py                                              # upload a photo
python -m pytest tests
```

## Tests

44 offline tests (no downloads, GPU or API key) cover scraping filters, COCO
validation, image and mask geometry, data loading, targets, loss, a training
step, mAP, test-time augmentation, label correction, the safety check and the
auditor's tools and call limit.

## Architecture

* **Data:** Playwright on Wikimedia Commons (open licences, see
  `data/manifest.csv`); Grounding DINO + SAM labels in validated COCO JSON.
* **Preprocessing:** one affine matrix for pixels and polygons; boxes are
  recomputed from the warped masks; flip, rotate, scale, shift, colour, mosaic.
* **Model:** custom anchor-free centre-point CNN, 2.55M parameters, no
  pretrained backbone. Residual stages with top-down fusion to stride 4 keep
  small hard hats visible; GroupNorm suits batch size 8; heatmap, size and
  offset heads.
* **Training:** focal + L1 loss, AdamW, warm-up and cosine schedule, EMA, early
  stopping on mAP, TensorBoard. Split by photographer.
* **Auditor:** Chroma retrieval over annotations and training log, with Python
  tools for box areas and class balance, in a capped Gemini tool-calling loop.

## Results

500 photos, 5078 labelled objects, 462 training and 31 validation photos.

| mAP@0.5 on the same 31 photos | 155 photos | 239 photos | 500 photos |
|---|---|---|---|
| Automatic labels | 0.198 | 0.316 | **0.370** |
| Hand-corrected labels | | 0.287 | **0.342** |
| Automatic labels, test-time augmentation* | | 0.371 | 0.437 |

| Class, final model | Automatic | Hand-corrected |
|---|---|---|
| person | 0.347 | 0.303 |
| hard hat | 0.396 | 0.282 |
| safety vest | 0.370 | 0.442 |

\* Mirrored and resized views merged (`eval_tta.py`). Its settings were chosen on
these photos, so it is optimistic.

Separate human-labelled test set (Atharion PPE v1.0, 169 images, not used in
training): 0.208 with the 239-photo model, 0.281 with the final model.

**Limits:** labels are mostly automatic and contain errors; the validation set
is small and was also used to pick the best epoch.

## Sample output and run log

![Augmented training samples](outputs/augmented_sample.jpg)

```
VALID: 500 images, 5078 annotations
device=cuda train=462 val=31 parameters=2.55M
epoch  1  train_loss 2.3316  val_loss 3.3651  mAP@0.5 0.2719
epoch 10  train_loss 2.1049  val_loss 3.1027  mAP@0.5 0.3202
epoch 20  train_loss 1.8423  val_loss 3.0634  mAP@0.5 0.358
epoch 29  train_loss 2.0509  val_loss 3.0654  mAP@0.5 0.3702
epoch 30  train_loss 2.036  val_loss 3.0686  mAP@0.5 0.37
```

Auditor tool calls from the demo run (full answers in
[outputs/auditor_demo.md](outputs/auditor_demo.md)):

* *Find suspiciously small bounding boxes (under 0.5% of the image area). Which class is worst affected?*
  calls `find_small_boxes({"max_area_fraction": 0.005})`
* *Is there a class imbalance in this dataset, and could it explain the validation results in the training log?*
  calls `class_distribution({})`
