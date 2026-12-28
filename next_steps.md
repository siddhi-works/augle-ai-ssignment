# Next steps

**State of 28 December 2026** (details: `decisions.md`, D94 to D119)

* **Best models:** own CNN version 2 (0.853 on the final test) and the pair RT-DETR + D-FINE-S (0.913). On 77 photos with no training scene found: 79.4 and 88.2.
* **What limits them:** workers on new scenes are seen with too little certainty, or their box fits badly.

**Next, in this order:**
1. **Closed test from new places:** openly licensed photos from many countries, labelled twice without a model's boxes. Rules are fixed (D118).
2. **Exact labels** for the 77 development photos, as a new version.
3. **One larger pretrained detector** for photos, only after the closed test is frozen, with a pass mark fixed before.
4. **One own network taught by the six trained ones.** Joined they score 83.3, about 3.4 more than their average, but they are too slow for the app.
5. **Worker scores as a small tool** (`worker_eval.py`) that others can use.

Sections A and B below are the plan of 21 December and are finished. They stay as a record.

---

## A. Where the round 1 model lost its score (done)

The 169 Atharion photos include 91 that show a person or place from training (score 0.92; 0.56 on the 71 with no overlap found).

From `analysis/error_breakdown.py` (outputs/error_breakdown.json), final model, 512 px, single pass:

| | My 31 photos, hand-checked | 169 Atharion test photos |
|---|---|---|
| Score mAP@0.5 (95% range from resampling) | 0.429 (0.34 to 0.52) | 0.710 (0.65 to 0.78) |
| Score if boxes may be looser (mAP@0.3) | 0.577 | 0.795 |
| Person found, IoU 0.5 / 0.3 | 62% / 84% | 78% / 88% |
| Hard hat found, IoU 0.5 / 0.3 | 57% / 77% | 84% / 90% |
| Vest found, IoU 0.5 / 0.3 | 67% / 88% | 87% / 96% |
| Wrong person boxes at the app cut-off: misplaced / background / duplicate | 22 / 29 / 3 (of 125) | 70 / 24 / 9 (of 284) |
| Hard-hat boxes on background | 23 of 72 | 9 of 241 |

Automatic training labels compared with my hand-checked labels (same 31 photos):

| | Auto boxes that are right | Real objects the auto labels found |
|---|---|---|
| Person | 98% | 85% |
| Hard hat | 72% | **59%** |
| Vest | 74% | **57%** |

Other checks:
* **Box sizes** are not biased (median size ratio 0.96 to 1.12) but scattered: a typical box is about 25 to 29% too big or too small.
* **Training was still improving:** the best epoch was the last (50), and the score rose 0.034 over the last 10 epochs.
* **31 photos cannot show small gains.** The 95% range is about ±0.08. Every comparison must use the same photos for both models (`analysis/compare_models.py`).

What this means:
1. **Boxes are found but badly sized.** Many person boxes overlap the truth only 30 to 50%. This is the biggest loss for person.
2. **The model stopped too early.**
3. **On my own photos, about 40% of hats and vests were never labelled,** so training teaches them as background. This probably adds to the weak hard-hat score on my photos (0.34, against 0.77 on Atharion). The other candidate is that my photos simply look different from the Atharion photos. The two causes are not yet separated.
4. **Small objects** in my photos are often missed.

## B. Plan without manual labelling (done)

**Idea:** a pretrained detector learns from public datasets that people already labelled. It becomes the **teacher**: it is the side-by-side comparison, and it relabels my 462 photos together with DINO. My own from-scratch CNN (the **student**) then trains on the cleaned, combined data. My current model cannot be the teacher: it found only about 20% of the labels DINO missed.

| Step | What | Why | How we know it worked (no manual labels) |
|---|---|---|---|
| 0 | Control run A (now inside round 2; the size-loss run B was dropped to save GPU time) | A is the control for everything below | Paired comparison (`compare_models.py`) |
| 1 | **Collect public PPE datasets** (list below), each in its own folder, short file names, licence recorded in `data_sources.md`. Run the dHash duplicate check across all sets | More kinds of sites, cameras and people; the same image often appears in several sets | No duplicates across splits |
| 2 | **Check that class names mean the same thing.** For each dataset and class, compare box size and shape statistics with ours and save a sheet of samples. Map, drop or ignore any class that differs (for example, SHWD's "person" is a head) | Wrong mapping silently teaches wrong labels | Statistics close to ours |
| 3 (**done**) | **Per-image class mask in the loss.** Unlabelled classes become whole-photo ignore areas that follow every augmentation; no background penalty there (`tests/test_mixing.py`). A dataset without vests must not teach "vest = background". The same mechanism makes "ignore" areas | The bug diagnosed in section A, created again by mixing sets | Unit tests |
| 4 | **Hold out one whole public dataset** (from real plant cameras if its classes match) | The only honest test of unseen sites without labelling anything myself | Its score is never used for tuning |
| 5 | **Train the teacher: RT-DETR-R18** (Apache-2.0, COCO-pretrained, in transformers 5.5) on the public sets. Not Ultralytics/YOLO (AGPL) | Strong and openly licensed; also the side-by-side model | Scores on the held-out set and the Atharion test |
| 6 | **Relabel my photos.** Keep a box where the teacher and DINO agree; mark disagreements as ignore. Tune DINO's per-class thresholds and prompts on a public validation split, never on my 31 test photos | Replaces the 59% / 57% hat and vest recall of DINO alone | Label recall and precision on my 31 hand-checked photos (measuring only, not tuning) |
| 7 | **Cleanlab ObjectLab with the teacher** (trained without my photos) ranks the worst images | Finds remaining bad labels; it misses many, so use it to drop or ignore, not to fix | Fewer flagged images after cleaning |
| 8 | **Train the student** on balanced data (a sampler weighted by dataset), one change against round 1 A | Diverse, cleaner data for my own CNN | Paired comparison against round 1 A, plus the held-out set |
| 9 | `compare_models.py` also reads a COCO detections file, so it can score the teacher | Fair, paired comparison of teacher and student | Same 95% ranges for both |

**Status (21 Dec):**
* **Steps 1 to 4 done.** Data: CHV (all three classes), SH17 (all three; 6,479 train photos), HF PPE_Detection (vests only, 2,492 photos). Not used: Roboflow Hard Hats and HF helmets (whole-head boxes), SFCHD helmets and clothes. Details and box statistics in `data_sources.md`.
* **Held-out tests (step 4):** 300 SFCHD frames from 40 plant cameras (people only) and 300 SH17 validation photos, never trained on (`experiments/make_tests.py`). Near-copies of test or validation photos are dropped from training.
* **Code ready, first GPU run in progress (21 Dec):** mixing by dataset shares (`build_mix.py`, `train.py --mix`), the teacher (`teacher.py`, step 5), relabelling (`relabel.py`, step 6), scoring the teacher from a detections file (step 9).
* **Round 2 replaces round 1** (one Kaggle session, `experiments/round2.py`, package from `experiments/pack_kaggle.py`). Order, most valuable first: T teacher -> R relabel -> D my CNN on mixed + relabelled data -> A control (old data) -> C mixed data with old labels -> paired comparisons on four test sets. Results are zipped after every step, and a failed step does not stop the others. Run `round2.py --quick` first: a few minutes, every step on a handful of photos.
* **Not done:** step 7 (Cleanlab); class masks for a DETR (so the teacher could also learn from partly labelled sets).

**Compute:** about 36,000 public images is about 30 times the last run. Sample each set down so one run fits a Kaggle T4 session, and use copies already on Kaggle where they exist instead of downloading through this laptop.

**Candidate datasets (licences not yet read in the original sources):**

| Dataset | Images | Classes that matter | Licence as found | Note |
|---|---|---|---|---|
| Hard Hat Workers (Roboflow) | about 7,000 | helmet, head, person (rare) | public domain on Roboflow mirrors | no vests |
| SHWD | 7,581 | hat, "person" = bare head | MIT per an aggregator; photos from search engines | no vests, no bodies |
| CHV | 1,330 | person, vest, 4 helmet colours | no explicit licence found | small, all three classes |
| SH17 | 8,099 | person, helmet, safety vest (17 classes) | CC BY-NC-SA 4.0, Pexels photos | non-commercial only |
| SFCHD | 12,373 | person, helmet, safety clothing, head | not found | two real chemical plants: good held-out test candidate |
| SODA | 19,846 | person, helmet, vest | no licence or download found | only if a source is found |

---

# Later: speed, robustness and hosting (non-functional)

## Backend roadmap for real-time use

**Assumption (change it if wrong):** one camera, an ordinary laptop CPU, at least 5 checks per second, and a person reviews every alert.

Each item reads: **today in the code → problem → change → done when** (a number we can measure). Efforts are estimates.

## How it works today, and where it should go

```
Today:   browser camera --JPEG per frame--> demo.py (one Python process, stdlib HTTP server)
                                              |-- detector lock: one inference at a time
                                              |-- AI helper: loads on the first question, one lock
         browser <--------- boxes (JSON) -----'    nothing is saved, no logs

Target:  camera (RTSP or webcam) --> capture worker (keeps only the newest frame)
                                      --> inference worker (384 px, ONNX if faster)
                                      --> tracker + alert rules (per worker, N of M frames)
                                      --> SQLite (detections, alerts)  --> AI helper with an SQL tool
                                      --> live updates to the browser (SSE or WebSocket)
         plus: log file, /healthz, model version in every answer
```

## 1. Logs and health checks first: done

* **Built:**
  * Every request is logged with its timing in `logs/app.log` (question text is never logged).
  * Python crashes are logged there too; native crashes go to `logs/crash.log`.
  * `/healthz` shows the model state, the model version (file hash and epoch), uptime, and request and error counts.
  * Each `/detect` answer carries the model version.
  * An error inside `/detect` now returns a clear 500 instead of dropping the connection.
  * `supervise.py` restarts the app and records the exit code in `logs/supervisor.log`.
* **Measured:**
  * After the app was killed on purpose, the supervisor logged the exit and the app was back in 20 s.
  * Restart used to take 91 s, because importing TensorBoard loaded TensorFlow (about 35 s). It is now imported only for training.
* **Still unknown:** the earlier exit code 4. If it happens again, the logs will show it.

## 2. Faster inference, no retraining: done (except the Atharion check)

* **Built:**
  * The camera sends `size=384`; photos stay at 512. The server accepts only those two sizes.
  * The camera loop prepares the next frame during the current check. It sends a 384 px copy and shows 640 px. Boxes were checked against the photo path and match within a few pixels.
  * ONNX Runtime: `export_onnx.py` writes one file per size, stamped with the weights' version. The app uses them only if the stamp matches.
  * The rate on screen is the real number of frames per second.
* **Measured on this laptop:**

| | PyTorch 512 | PyTorch 384 | **ONNX 384** |
|---|---|---|---|
| Model only | 241 to 266 ms | 134 to 165 ms | **101 ms** |
| Light Python client, 640 px frames | 3.0 per second | 6.5 per second | **7.7 per second** |
| Browser camera loop, counted from the server log | about 2 to 3 | 3.9 per second | **7.0 per second** |
| Score, my 31 hand-checked photos | 0.429 | 0.440 | 0.440 |

* The goal of 5 checks per second is met in the browser.
* ONNX gives the same scores as PyTorch (largest output difference 0.00017).
* The best per-item cut-offs were the same at 384 and 512, so they were not changed.
* **Still open:**
  * Confirm 384 on the 169 Atharion test photos. They must be downloaded again.
  * Re-run `export_onnx.py` after every retraining. The app warns and falls back to PyTorch if it is forgotten.

## 3. Server-side video pipeline (3 to 4 days), the main architecture change

* **Today:** the browser grabs a frame, posts a JPEG and waits before sending the next one. One detector lock means a second camera or user just waits in line. Cameras work only through the browser.
* **Change:**
  * A capture worker per camera (RTSP or webcam through OpenCV) that keeps only the newest frame, so old frames are dropped instead of piling up.
  * An inference worker separate from the web server.
  * Results pushed to the browser with Server-Sent Events or WebSocket.
  * The stdlib server may need replacing with an async framework. FastAPI is not in requirements today.
* **Done when:** one camera runs at 5 or more checks per second with under 1 s from camera to screen, and the page never slows the inference loop.

## 4. Tracking and alert rules on the server (2 to 3 days)

* **Today:** every frame is judged alone. On hard photos, per frame, only 53% of hat boxes are right and 37% of hats are found, so live alerts would flicker.
* **Change:**
  * Follow each worker across frames with a simple overlap tracker that gives them an ID.
  * Give each worker a state: OK, checking, or alert. Raise the alert only when, for example, the hat is not seen in 8 of the last 10 frames. Add a cool-down so it does not repeat.
  * Emit alert events, not raw boxes.
* **Done when:** on 1 or 2 recorded clips with hand-labelled truth per worker, false alerts per minute and missed workers are measured. Unit tests use made-up tracks.

## 5. Store detections (2 days), SQLite first

* **Today:** nothing is saved ("Nothing you show it is saved").
* **Change:**
  * Tables for cameras, frames (time, camera, model version), detections (item, box, score, worker ID) and alerts (worker, item, start, end, acknowledged).
  * A retention rule, for example 30 days. Save images only as alert snapshots, with faces blurred.
* **Done when:** "alerts per camera per day" and "hat not seen, by hour" are one query each. This also makes the Text-to-SQL idea real (section 6).

## 6. AI helper fixes (2 to 3 days)

* **Today:**
  * It loads on the first question (about 150 s) and re-embeds every fact at each start.
  * One lock is held for the whole Gemini call, so questions wait in line.
  * The tool trail is recorded by temporarily replacing `tools.call`, which is safe only because of that lock.
  * It indexes the 500-photo training log and my own labels, so it describes an older model, not the final one.
  * The question limit lives in memory, and nothing checks that the numbers in an answer match the tool output.
* **Change:**
  * Load at start-up in a background thread (shown in `/healthz`), and save the embeddings to disk.
  * Pass a recorder into each call instead of replacing `tools.call`, then lock only what is not thread-safe.
  * Rebuild the facts from the final log and the detection store.
  * Check the numbers in the answer against the tool JSON.
  * Add a read-only SQL tool: SELECT only, row limit, timeout, allow-listed tables.
* **Done when:** the first answer comes in under 10 s after start, two questions run at once, and the number check has tests.

## 7. Learn from real use (ongoing)

* Save frames where the model is unsure, or where the tracker flickers, into a review queue. Label them with `label_tool.py`.
* Version every dataset. Privacy rules apply: blur faces, keep images briefly, tell workers.

## 8. Model lifecycle (1 week)

* One command that retrains the final recipe from zero. Today it came from staged runs.
* A list of checkpoints with their scores on fixed test sets, including a test set from the real cameras.
* A new model goes live only if it beats the current one on that set.
* A pretrained detector as a comparison, allowed outside the assignment.

## 9. Before hosting it for other people

* Login or token, HTTPS through a reverse proxy, a question limit that survives restarts, and keys in a secrets store.
* Load weights only from our own checkpoint list.
* Do not bind to `0.0.0.0` without login.

## Small bugs found while reading the code: fixed

* `threshold=nan` (or text, or infinity) now falls back to 0.30.
* `/detect` uses the fast check unless `tta=1` is sent.
* `/stats` is cached until one of its files changes.

## Not now

Kafka, Kubernetes or many small services. One camera on a laptop does not need them.
