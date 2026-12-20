# Project overview: how it all fits together

Plain words. Where this project stands today, how the parts connect, why each part is the way it is, and where it is weak.

## 1. In one paragraph

The project finds **people, hard hats and safety vests** in construction photos. It collects open-licence photos, labels them with ready-made AI models, trains my own small neural network (2.55M parameters, no pretrained model), measures it honestly, and has an LLM agent that answers questions about the data. A small app lets anyone try it.

## 2. The flow

```mermaid
flowchart LR
    A[1 Collect photos] --> B[2 Auto-label]
    B --> C[3 Check and split]
    C --> D[4 Prepare images]
    D --> E[5 Model and training]
    E --> F[6 Pick boxes: peaks then NMS]
    F --> G[7 Measure]
    G --> H[8 Study errors]
    H -.fix labels, data.-> B
    H -.fix augmentation, training.-> D
    H -.fix decoding.-> F
    B --> I[Auditor]
    G --> I
    E --> J[Live app]
    I --> J
    G --> J
```

## 3. The files that connect the stages

Each stage hands the next one a file. If a file is wrong, everything after it is wrong.

| File | Made by | Used by |
|---|---|---|
| `data/manifest.csv` | scraper | labeller, credits, licences |
| `data/annotations.json` (COCO format) | labeller | dataset loader, auditor, app results page |
| `data/val_files.json` | split step | training, every score, so tests stay the same |
| `data/val_gold.json` | my hand-check tool | scoring |
| `runs/best.pt` (the model) | training | scoring, demo, app |
| `outputs/metrics.jsonl` | training | auditor, results page |

## 4. Stage by stage

### Stage 1. Collect photos
* **Does:** a browser script (Playwright) reads Wikimedia Commons pages and saves photos with author and licence.
* **Why this way:** open licences and its rules allow it. Only big photos, at most 12 per photographer, near-copies removed, one request per second.
* **Changes made:** the script hung on thumbnails, so images and styles are blocked. First 155 photos, later 500 by adding more categories.
* **Why more photos:** more data was the biggest lever for a model trained from zero.
* **Connects to:** the labeller reads these photos.

### Stage 2. Auto-label
* **Does:** Grounding DINO draws boxes from the words "person, hard hat, safety vest". SAM draws the outline of each. Everything is saved as COCO labels.
* **Why this way:** no time to draw 150+ photos by hand. Both models run on a free GPU.
* **Changes made:** one prompt for all classes (64 s down to 26 s per photo on CPU). Merged answers like "hard hat safety vest" are dropped. Box and area are taken from the outline, so all three agree.
* **Weakness:** the labels contain mistakes, and the thresholds were never tuned.
* **Connects to:** the check step, the dataset loader and the auditor.

### Stage 3. Check and split
* **Does:** a validator checks the label file. The photos are split 80/20 **by photographer** and the test list is frozen. Later I hand-checked all 31 test photos.
* **Why this way:** photos from one photographer look alike, so a random split leaks. A frozen list keeps every model comparable.
* **Changes made:** new photos by a test photographer are kept out of training. The hand check showed the automatic labels flattered the model (0.316 became 0.287).
* **Connects to:** every score later.

### Stage 4. Prepare the images
* **Does:** resize to 512 with grey padding, then flip, rotate, zoom, shift, change colours, join four photos (mosaic) and paste extra people with their hat and vest.
* **Why this way:** few photos, so each one must look new every epoch. One matrix moves the photo and its outline together, so labels never drift.
* **Changes made:** colour and zoom changes, mosaic, copy-paste. Mosaic and copy-paste switch off at the end so training finishes on normal photos.
* **Connects to:** turns labels into the three targets the network learns: where centres are, how big, and a small correction.

### Stage 5. Model and training
* **Does:** a small CNN with skip links and fine-grid output. Loss, optimiser and schedule are hand-set.
* **Why this way:** the task required my own network. Fine grid because hats are tiny. GroupNorm because the batch is only 8. Focal loss because most of a photo is background.
* **Changes made:** shared size heads, warm-up and cosine learning rate, weight averaging, best epoch picked by mAP not loss. Training was done in stages, each continuing from the last model. Later a public human-labelled set (Atharion) was added.
* **Weakness:** I changed many things at once, so I cannot say what each is worth.
* **Connects to:** saves `best.pt`.

### Stage 6. Pick boxes (decode)
* **Does:** turn the three outputs into boxes: take heatmap peaks, then remove overlapping boxes of the same class (NMS).
* **Why NMS was added:** big people gave several peaks. 429 of 736 person boxes were duplicates. Adding NMS lifted the outside test from 0.597 to 0.699.
* **Connects to:** scoring and the app.

### Stage 7. Measure
* **Does:** mAP at IoU 0.5 with the standard tool. Every model is scored on three sets: my 31 photos with automatic labels, the same photos hand-checked, and 169 human-labelled outside images.
* **Why three:** one number can hide a problem. The outside set is easy for the model (same sources as part of training), my own photos are the hard check.
* **Connects to:** the error study, the auditor's summary and the results page.

### Stage 8. Study errors (the loop)
* **Does:** look at what goes wrong instead of only the score.
* **Found so far:** duplicate boxes, optimistic automatic labels, no good confidence cut-off, misses at every size, hat labels missing.
* **Each finding sent me back:** NMS to decoding, hand check to splitting, more photos to collecting, copy-paste to preparation.

### Stage 9. Auditor
* **Does:** a Gemini agent answers questions. It finds facts in a small vector store and calls Python tools for every count.
* **Why this way:** an LLM miscounts. Short sentences search better than raw JSON. Tools only run from a fixed list with checked inputs, and the loop is capped at 5 steps.
* **Connects to:** reads the label file (stage 2) and the training log (stage 5). Powers the chat in the app.

### Stage 10. Live app and hosting
* **Does:** upload a photo or use a camera, see boxes, a hat and vest check for each person, ask the auditor, see the results. Local version has live video. A Streamlit version (photos only) is ready.
* **Why this way:** a reviewer can test it. The check says "not seen", never "missing", because the model misses things.
* **Hosting:** live video needs a bigger server. Plan: a Hugging Face Space. Now: Streamlit. Neither is confirmed deployed.

### Stage 11. Tests, docs, safety
* **Does:** 77 offline tests guard geometry, labels, scoring, tools and the server. The README has setup, design and results. Keys stay in a local file or a hosting secret.
* **Why:** a silent mistake in geometry or labels changes every result.

## 5. How the loops work

* More photos (stage 1) then labels (2) then retrain (5): each doubling of data raised the score.
* Error found (8) then fix in 2, 4 or 6, then measure again (7).
* Hand-checked test set (3) then honest scores (7).
* Training log (5) then auditor (9) then results page (10).

## 6. Where it stands now

| Item | Value |
|---|---|
| Own photos | 500, 5,078 automatic labels |
| Extra data | public Atharion set (human labels), not in the repo |
| Final score, human-labelled outside test | **0.71** |
| Final score, my 31 hard photos | **0.43** (hand-checked), 0.47 (automatic) |
| Weakest class | person on the outside test (0.55); hard hat on my own hand-checked photos (0.34) |
| Speed on a laptop CPU | about 0.3 s per photo, 1.3 s with the accurate mode |
| Tests | 48 |

## 7. Limits

**Data**
* Training labels are automatic and noisy. I never cleaned them.
* Photos are staged and well lit. Not factory cameras, so scores would drop in real use.
* Only 31 own test photos. One object moves a score by points.

**Model and training**
* No ablations. I cannot say what EMA, mosaic or shared heads are worth.
* One run per setting. Differences near 0.01 are noise.
* No pretrained baseline, so I cannot say how far a pretrained model would go.
* Training was done in stages from earlier models, not as one clean run.

**Measuring**
* The outside test set is partly in-domain. I looked at its NMS sweep, so it is no longer fully untouched.
* Inference tricks (mirror and resize merge) were picked on the same photos I report, so they are optimistic.

**Product**
* For an earlier model, only about 39% of drawn boxes were right at a 0.3 cut-off. I did not re-measure this for the final model, but the hat and vest check will still be wrong often.
* Hosting is not confirmed. The Docker build was never tested.
* `requirements.txt` was never tested in a clean install.
* Part of the training data is AGPL. It needs a legal check before selling anything.

## 8. One-minute version

I built a pipeline: collect photos, label automatically, check and split carefully, augment, train my own small CNN, remove duplicate boxes, and measure on three test sets. The final model scores 0.71 on a human-labelled outside set and 0.43 on my own hard photos. The most useful things were hand-checking the test labels and counting the errors: that found duplicate boxes and a score that was too optimistic. The main weaknesses are noisy labels, few test photos, no ablations and no real-camera data.
