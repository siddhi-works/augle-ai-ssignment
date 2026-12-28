# Project overview: how it all fits together

Plain words. Where this project stands today, how the parts connect, why each part is the way it is, and where it is weak.

## 1. In one paragraph

The project finds **people, hard hats and safety vests** in construction photos. The first version collected open-licence photos, labelled them with ready-made AI models and trained my own small neural network. Version 2 of that network (12.5M parameters) learned from random weights, first on COCO, then on public photos labelled by people. Beside it stands a pair of pretrained detectors fine-tuned here. The project also has an LLM agent that answers questions about the data, and an app that lets anyone try it.

Sections 2 to 4 describe the first version. Sections 6 to 8 give the state of 28 December 2026.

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
* **Does:** 274 offline tests guard geometry, labels, scoring, tools and the server. The README has setup, design and results. Keys stay in a local file or a hosting secret.
* **Why:** a silent mistake in geometry or labels changes every result.

## 5. How the loops work

* More photos (stage 1) then labels (2) then retrain (5): each doubling of data raised the score.
* Error found (8) then fix in 2, 4 or 6, then measure again (7).
* Hand-checked test set (3) then honest scores (7).
* Training log (5) then auditor (9) then results page (10).

## 6. Where it stands now

| Item | Value |
|---|---|
| Own CNN, version 2 | **0.853** on the final test (122 closed photos, mAP@0.5); version 1 (model D) 0.705 |
| Pair of pretrained detectors | **0.913** on the same test |
| On 77 photos with no training scene found | version 2 0.79, pair 0.88 (development scores, used for many choices) |
| Workers with hat and vest both right, same photos | version 2 64%, pair 68.5% |
| Cut-offs (person / hat / vest) | version 2 0.25 / 0.35 / 0.25, pair 0.45 / 0.60 / 0.65 |
| Speed on a laptop CPU | version 2 0.6 to 0.9 s per photo, pair about 5 s |
| Tests | 274 |

The public demo uses version 2. The local app uses model D for the camera and, if started with it, the pair for photos.

## 7. Limits

**Data**
* A new building site is not tested yet. The final test comes from a collection that is also in the training data (other scenes).
* The labels of the 77 photos have faults: missing people and loose boxes. This moves the score of the pair between 0.87 and 0.89.
* Some training sources label only some of the classes. Those classes are left out of the training there.

**Model and training**
* From version 1 to 2, size, COCO, labels and photos changed together, so the cause of the gain is not known.
* Two runs of the same recipe differ by up to 2.5 points in workers fully right. Smaller gains cannot be seen.
* Longer COCO training (+0.9) and more photos (+1.5) did not reach the marks set before.

**Product**
* Most wrong answers are workers who are not found. Helmets carried in the hand are almost never found.
* A person without a helmet or vest can be called safe. The app says "please check" when it is not sure, and it is not a safety device.
* `requirements.txt` was never tested in a clean install.
* The weights are for non-commercial use only: one training source is CC BY-NC-SA. Another part of the data is AGPL.

## 8. One-minute version

I built a pipeline that collects and labels photos, trains my own CNN and measures it. The first version reached 0.71 on an outside test, but a check showed that many of those photos shared a scene with training: 0.56 was left on the others. So I repaired the labels, split the data by scene and trained a second version from random weights: 0.853 on a closed test, against 0.705 for the older one. A pair of pretrained detectors reaches 0.913. The most useful lesson: a good score for boxes is not a right answer about a worker, so I now also score each worker.
