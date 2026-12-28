# Experiments log

A plain record of what I did, why, and what I found. Only finished work.

* **mAP** = a score from 0 to 1 for finding objects. Higher is better. It is not accuracy.
* Tags: **[log]** saved in the repo, **[run]** printed while working, **[est]** my estimate.
* Original submission = first push (4 Dec). Everything after = later work.
* This log ends on 10 December and describes the first version of the model. Later experiments are in `decisions.md`, D79 to D119.

---

## 1. At a glance

* Task: find **person, hard hat, safety vest** in construction photos.
* Model: my own small CNN (2.55M parameters). No pretrained model.
* Data: 500 scraped photos with automatic labels, later plus a public human-labelled set (Atharion).
* **Final: 0.71 mAP on 169 human-labelled test images (0.56 on the 71 with no scene overlap found). 0.43 on my own 31 hard photos.**
* Three big lessons:
  1. Check labels by hand. My score dropped when I did.
  2. Look at the errors, not only the score. That found a one-line fix worth +0.10.
  3. I changed too many things at once, so I can't say what each one gave.

---

## 2. Why this matters for Augle AI

*My reading of their public website, not something they said.* They build vision systems for factories (inspection, bin picking, robot guidance).

* **No labelled data at the start.** Auto-labelling gives a first dataset fast, but it is noisy.
* **They must quote honest accuracy.** Hand-checking 31 labels moved my score from 0.316 to 0.287.
* **Customer cameras are not stock photos.** My scores would not carry over. I'd need their images first.
* **Runs on ordinary hardware.** Small model, about 0.3 s per image on a laptop CPU [run].
* **Licences matter.** My photos are open-licence. Part of the extra data is AGPL, which needs a legal check before selling anything.

---

## 3. Time spent [est]

| When | What |
|---|---|
| 4 Dec, 15:13 to 15:59 | Empty folder to first push (scraper, labels, model, auditor, tests) |
| 4 Dec, 16:18 to 20:45 | Two GPU runs (155 and 239 photos) and fixes |
| 5 Dec, about 13:00 to 14:03 | Applied run 2, threshold check, website |
| 8 Dec, 22:05 to 9 Dec, 03:10 | 500-photo run, hand-checked labels, Atharion data, duplicate fix, copy-paste, live demo |
| 10 Dec | Chat page, results page, Streamlit app |

* About **13 to 14 hours** of work over 5 days. About **5 hours** of that on free GPUs (Colab, then Kaggle).
* Cost in money: zero. About 3,300 lines of Python, 48 tests, 26 commits (tests now 77).

---

## 4. Results

mAP, same 31 own photos unless stated.

| Model | Own 31, auto labels | Own 31, hand-checked | Atharion test (169, human) |
|---|---|---|---|
| 10 photos (2-photo test) | 0.055 | | |
| 155 photos | 0.198 | | |
| 239 photos | 0.316 | 0.287 | 0.208 |
| 500 photos | 0.391 | 0.357 | 0.306 |
| + Atharion training data | 0.452 | 0.418 | 0.699 |
| **+ copy-paste (final)** | **0.468** | **0.428** | **0.710** |

* First two rows were scored without duplicate removal. Later rows include it **[log]**.
* Final model by class (hand-checked / Atharion test): person 0.40 / 0.55, hard hat 0.34 / 0.77, vest 0.54 / 0.80.

---

## 5. Part A: original submission (4 Dec)

### Choices and reasons

| Choice | Why |
|---|---|
| Photos from Wikimedia Commons | Open licences and author names. Its robots.txt allows category and file pages. Google Images has no licence info |
| Keep only big photos, max 12 per photographer, drop near-copies | Needed high resolution. Photos from one photographer look alike and leak into the test set |
| Labels from Grounding DINO + SAM | No time to hand-label 150+ photos |
| Box, area and outline all taken from the outline | They always agree |
| One transform for photo and outline | Labels can't drift when I flip or rotate. Tests check it |
| Centre-point detector (CenterNet style) | Simple, no box sizes to tune. I wrongly thought it needed no duplicate removal |
| Small 3x3 layers with skip links | Few parameters. Deeper would overfit small data |
| Output on a fine grid | Hard hats are tiny |
| GroupNorm | Works with a batch of only 8 |
| Focal loss | Most of every photo is background |
| Auditor: Python tools do the counting | An LLM miscounts. Short sentences search better than raw JSON |

### Small experiments

* **Scraper hung.** I blocked images and styles. Pages now load as plain text.
* **Labelling was slow.** One prompt for all classes cut CPU time from about 64 s to 26 s per image [run]. On a GPU it is 1.1 s [log]. I drop merged answers like "hard hat safety vest" because they fit no class.
* **First run (10 photos).** mAP 0.055, tested on only 2 photos. Meaningless. Do not compare it with later runs.
* **Auditor made an unproven claim.** I changed its rules: unproven causes must be called a hypothesis. The default Gemini model also hung, so I use flash-lite with retries.

---

## 6. Part B: later experiments

### B1. 155 photos on a GPU (4 Dec)
* **Changed (all at once):** shared size heads, warm-up and cosine learning rate, weight averaging (EMA), colour and zoom changes, best epoch picked by mAP, fixed test split by photographer.
* **Result:** mAP **0.198** [run]. Test split: 124 train / 31 test.
* **Sanity test:** the model memorised 8 photos to mAP 1.0 [log]. That shows the code can learn. It does not show the model generalises.
* **Learned:** test loss was lowest at epoch 51 but mAP kept rising to epoch 139. So pick the best epoch by mAP, not loss.
* **Weakness:** at least 7 changes together. No way to credit any one.

### B2. 239 photos plus mosaic (4 Dec)
* **Why:** test loss rose while data was small, so I added data.
* **Mosaic** = join 4 photos into one training image (half the time, off for the last 15% of epochs).
* **Result:** **0.316** [run].
* **Weakness:** data and mosaic changed together. One run only.
* **Bug found later:** the saved model is from epoch 99, but the log says best epoch 100.

### B3. Threshold check (5 Dec)
* Run-2 model, auto labels [run]:

| Confidence cut-off | Boxes drawn | Right | Precision | Found |
|---|---|---|---|---|
| 0.2 | 620 | 145 | 23% | 49% |
| 0.3 | 272 | 105 | 39% | 36% |
| 0.5 | 77 | 45 | 58% | 15% |

* **Learned:** no cut-off is good. Where to set the alarm is a business choice (false alarms vs missed cases).

### B4. Fixes without retraining (8 Dec)
* Remove duplicate boxes (NMS): 0.316 to **0.330**.
* Bigger input alone made it **worse**: 0.263 at 640 px. The model was trained at 512.
* Merge mirrored and resized views (TTA): **0.365**.
* **Caution:** I tried 8 versions on the same 31 photos and kept the best. So 0.365 is too optimistic. A check on the Atharion test set (settings not chosen there) also gained: 0.597 to 0.645 [run].
* **Cost:** about 1.3 s per image instead of 0.3 s.

### B5. Hand-checking the 31 test labels (8 Dec)
* **Why:** both training and test labels come from a model, so my score only measured agreement with it.
* **What:** I fixed every box with a small local tool (`label_tool.py`). It shows labels only, not model guesses.
* **Result:** 295 boxes became 355. The 239-photo model fell from 0.316 to **0.287**. Hard hat fell 0.32 to 0.20. Vest rose 0.36 to 0.42 [run].
* **Why:** the auto-labeller missed many hats, and my model missed the same ones. Wrong vest labels were removed.
* **Caveats:** one person did it and could see the auto boxes. 5 duplicate boxes remain in the set.
* **For Augle AI:** this is the key lesson. Auto-labels are a fast start, but check a small set by hand before quoting accuracy.

### B6. Is it a small-object problem? (8 to 9 Dec)
* After resizing to 512 px, the median hard hat is 14 px and 58% are under 16 px (239-photo set).
* But the model misses big objects too. Found: person 12% / 21% / 30% (small / medium / big), hat 26% / 25% / 40% [run].
* **Idea rejected:** person and vest centres sharing a grid cell. Only 1% of people do.

### B7. 500 photos, continued training (8 Dec)
* Labelled 261 spare photos (about 5 min on a GPU). Trained 30 more epochs from the old model.
* **Result:** 0.370 on auto labels, 0.342 hand-checked, 0.281 on Atharion test [run].
* All three test sets improved, so the gain is real, not just agreement with auto labels.

### B8. Public human-labelled data (8 to 9 Dec)
* **Data:** Atharion PPE v1.0: 1,130 images, same 3 classes. Split already by scene (791 train / 170 check / 169 test).
* I was told the data rule was relaxed. I keep that message.
* **Fair test set-up:** the 169 test images are never trained on or used to pick settings. My own 31 test photos were kept out of training too. A script confirmed zero overlap [run].
* **Result before the duplicate fix:** Atharion test 0.558 after 12 epochs, 0.597 after 50 more [run].

### B9. The person puzzle (9 Dec)
* Person was weak (0.30) while hat and vest were above 0.73.
* **I counted instead of guessing.** 736 person boxes were drawn for 356 people. **429 were duplicates** [run].
* **Cause:** a big person gives several peaks, and my peak picking only removed direct neighbours.
* **Fix:** remove overlapping boxes of the same class (NMS 0.5).
* **Result:** 0.597 to **0.699**. Person 0.30 to 0.53. Cut-offs 0.4 to 0.6 gave the same result [run].
* **My mistake:** I measured NMS three hours earlier (+0.014) and chose not to add it. On the bigger model it was worth about +0.10.

### B10. Copy-paste of people (9 Dec)
* **Why:** person was still weakest.
* **What:** paste up to two people from another photo **with their hat and vest**, using real outlines. Otherwise pasted hats would have no label.
* **Result:** about **+0.01** on every set (0.699 to 0.710, 0.418 to 0.428, 0.452 to 0.468) [log].
* **Weakness:** I also trained 50 more epochs, so I can't separate the two. I call it unproven.

### B11. Advice from a research report
* **Did:** use the spare photos, hand-check test labels, copy-paste, stop tuning on the test set.
* **Skipped:** multi-scale training (I already zoom 0.6 to 1.5), new box losses, tiling, self-training. No time to test, and some did not apply to my code.
* I did not verify its citations. Its "0.42 to 0.55 possible" was only a guess.

### B12. Demo and hosting (9 to 10 Dec)
* Live app: upload, camera, hat/vest check per person, chat with the auditor, results page.
* It says **"not seen"**, not "missing", because the model misses things. One sample labelled part of a machine as a person.
* Hosting: Vercel (too small for PyTorch), Render free (about 512 MB, as I understand it, too little). Plan: Hugging Face Space for live video. Now: Streamlit (photos only). **Neither is confirmed deployed.**
* 77 automatic tests guard the geometry, data, server and tools. They do not test model quality.

---

## 7. Mistakes

1. Changed too much at once (B1, B2).
2. Left out NMS after seeing it help (B9).
3. Trusted auto labels as truth for too long (B5).
4. Chose TTA and NMS settings on data I also reported on (B4, B9).
5. Free GPUs failed many times. I should have packaged each run in one small archive from the start.
6. My `requirements.txt` was never tested in a clean install. The notebooks used newer versions.

---

## 8. Not done, and limits

* **No ablations.** I can say why I chose EMA, cosine, shared heads, mosaic. I can't say what each is worth.
* **One run per setting.** Differences near 0.01 are noise.
* **31 test photos** is small. One object moves a score by points.
* **No pretrained baseline.** I can't say how far a pretrained model would go.
* **No tests on factory or camera images.** The domain gap is reasoning, not measurement.
* **0.71 includes scenes from training.** Found later by eye: 91 of the 169 test photos show a person or place that is also in the training photos. The final model scores 0.92 on them and 0.56 on the 71 with no overlap found; 7 are unclear. My own photos (0.43) are the harder check.
* **Training labels are still noisy.** I never cleaned them.
* **No speed test on target hardware.**

---

## 9. Interview points

* **Say both numbers:** 0.71 on the human-labelled test set, 0.43 on my own hard photos.
* **Best story:** person score was low, I counted, 429 of 736 boxes were duplicates, one fix took person from 0.30 to 0.53.
* **Key lesson:** hand-checking 31 labels showed my hard-hat score of 0.32 was really 0.20.
* **My mistake:** I said the detector needed no duplicate removal. For big objects it does.
* **Why not YOLO:** the task required my own CNN. I now know its weak spot.
* **Next at Augle AI:** get images from the customer's cameras, hand-label a test set first, measure before changing anything, add a pretrained baseline, time it on the real hardware.
* **Copy-paste:** about +0.01, one run, mixed with extra training. Unproven.
