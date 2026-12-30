# Decision record

Every important decision in this project, in the same format. Plain language, quick points.

**Fields in each record**
* **Decision**: what I chose, with the exact setting.
* **Why**: the reason I had.
* **Not chosen**: the alternative and why I skipped it.
* **Evidence**: what I measured, if anything. "None" means it is a reason, not a result.
* **Risk**: what could go wrong or what it costs.
* **Later**: kept or changed.
* **They may ask**: a likely question and a short answer.

**Tags:** **[log]** saved in the repo. **[run]** printed while working. **[est]** estimate.
mAP = score from 0 to 1 for finding objects. NMS = removing overlapping duplicate boxes.

**Contents**
1. Data collection (D1 to D7)
2. Labelling (D8 to D13)
3. Photo handling and augmentation (D14 to D22)
4. Test split (D23 to D25)
5. Model (D26 to D32)
6. Loss and output (D33 to D37)
7. Training (D38 to D45)
8. Measuring (D46 to D50)
9. Extra data and staged training (D51 to D55)
10. Auditor (D56 to D62)
11. Demo and hosting (D63 to D70)
12. Engineering habits (D71 to D85)

---

## 1. Data collection

### D1. Topic: construction safety (person, hard hat, safety vest)
* **Decision:** three classes.
* **Why:** the task asked for a "complex category". These three mix big objects (people) with small ones (hats), and have clear colour cues.
* **Not chosen:** a single class. It would hide size and imbalance problems.
* **Evidence:** later, 81% of hard-hat boxes covered under 0.5% of the photo (239-photo set) [run].
* **Risk:** I did not choose the example topic that other candidates used. Hats are very small, which made the task harder.
* **Later:** kept.
* **They may ask:** *Why this topic?* It has easy and hard objects in one picture, and a clear safety use.

### D2. Source: Wikimedia Commons
* **Decision:** only category pages and file pages.
* **Why:** open licences, author names recorded, and the site's robots.txt allows these pages. `Special:` pages and the API are not allowed, so I never touch them.
* **Not chosen:** Google Images (no licence data). Openverse (its terms forbid scraping).
* **Evidence:** none, a legal and ethical reason.
* **Risk:** photos are mostly staged and well lit. They do not look like factory cameras.
* **Later:** kept for my own photos.
* **They may ask:** *Is scraping allowed?* Only pages the robots.txt allows, with delays and attribution.

### D3. Be polite to the website
* **Decision:** one request at a time, at least 1 second apart, wait when told (HTTP 429, `Retry-After`), up to 4 tries. A User-Agent that names the project.
* **Why:** do not load a public site.
* **Not chosen:** parallel downloading. Faster but not fair.
* **Evidence:** none.
* **Risk:** slow, about 6 to 9 new photos per minute in the later scrape [est].
* **Later:** kept.

### D4. Strip the pages
* **Decision:** block images, styles, fonts and media; turn JavaScript off; download the image bytes separately.
* **Why:** the scraper hung while loading thumbnails. It only needs links and text.
* **Not chosen:** a normal full page load.
* **Evidence:** after the change the scrape finished [log].
* **Risk:** pages that need JavaScript would break. Commons pages did not.
* **Later:** kept.

### D5. Quality filters
* **Decision:** open licence only (starts with CC, public domain or PD); JPEG; short side at least 720 px; 1280 px thumbnail for wider originals; at most 12 photos per photographer.
* **Why:** the task needed high resolution. Photos from one photographer often look alike, which makes the test set too easy.
* **Not chosen:** no per-photographer cap. It would let one photo shoot dominate.
* **Evidence:** none direct.
* **Risk:** the cap limits the number of photos.
* **Later:** kept.

### D6. Remove near-duplicates
* **Decision:** a 64-bit "difference hash" of each photo (shrink to 9 by 8 grey pixels, compare neighbours). Two photos count as copies when at most 5 bits differ.
* **Why:** copies add nothing and leak into the test set.
* **Not chosen:** comparing file bytes. It misses re-saved copies.
* **Evidence:** none measured.
* **Risk:** the limit 5 is a guess; I did not tune it.
* **Later:** kept. I did not check duplicates between my photos and the Atharion set.

### D7. Where the photos came from, and how many
* **Decision:** first 10 categories (first page of each): 155 photos. Later 27 categories: 500 photos.
* **Why:** 155 was enough for the minimum of 150. More data was the main lever later.
* **Not chosen:** stopping at 155.
* **Evidence:** score rose with data: 0.198 (155), 0.316 (239), 0.391 (500, with NMS) [log].
* **Risk:** more of the same kind of photo, not a new kind.
* **Later:** kept. Record: `data/manifest.csv` lists page, author, licence.

---

## 2. Labelling

### D8. Use models to label
* **Decision:** Grounding DINO (tiny) for boxes, SAM (ViT-B) for outlines.
* **Why:** no time to draw boxes by hand on 150+ photos. Both models run on a free GPU, and slowly on a laptop.
* **Not chosen:** hand labelling.
* **Evidence:** 1.1 s per photo on a T4 [log]. About 26 s on a CPU [run].
* **Risk:** the labels contain mistakes. Later I measured this (D47).
* **Later:** kept for training. I hand-checked the test photos.

### D9. One prompt for all classes
* **Decision:** `person. hard hat. safety vest.` in one call.
* **Why:** one call per class took about 64 s per photo on a CPU. One call took about 26 s [run].
* **Not chosen:** one call per class.
* **Evidence:** the times above.
* **Risk:** the model can mix class words together.
* **Later:** kept.

### D10. Keep only exact class names
* **Decision:** keep a detection only if its text is exactly a class name. Then NMS per class at IoU 0.5.
* **Why:** the model sometimes answers "hard hat safety vest". That fits no single class.
* **Not chosen:** guessing the class from the phrase.
* **Evidence:** none counted.
* **Risk:** some real objects are lost.
* **Later:** kept.

### D11. Label thresholds 0.35 (box) and 0.25 (text)
* **Decision:** library defaults I started with.
* **Why:** a normal starting point.
* **Not chosen:** a tuning search.
* **Evidence:** **none.** I never tuned these.
* **Risk:** missed small hats. The hand check showed many missed hats (D47).
* **Later:** kept. A research report suggested lower thresholds and tiled labelling. Not tested.
* **They may ask:** *Did you tune it?* No, and I think it is a weak spot.

### D12. Save the outline, and take the box from it
* **Decision:** SAM mask to polygon (outer outline, simplified with tolerance 1.0, pieces under 64 pixels dropped). Box and area are computed from that polygon.
* **Why:** box, area and outline then describe the same pixels. `pycocotools` and my own code agree.
* **Not chosen:** keeping the detector's raw box.
* **Evidence:** a test makes a mask, converts it, and checks the box (see D76).
* **Risk:** tiny objects can vanish after simplifying.
* **Later:** kept.

### D13. Check the label file before training
* **Decision:** schema check, unique IDs, valid references, boxes inside the photo, even polygon lengths, and loading through `pycocotools`. Any failure stops training.
* **Why:** a broken label file would give silently wrong scores.
* **Not chosen:** trusting the file.
* **Evidence:** a test breaks the file on purpose and expects an error [log].
* **Risk:** none.
* **Later:** kept.

---

## 3. Photo handling and augmentation

### D14. One transform for photo and outline
* **Decision:** one 3x3 matrix (fit, centre, flip, rotate and scale, shift) is applied to pixels and to the outline.
* **Why:** labels cannot drift from the picture.
* **Not chosen:** separate transforms for image and boxes.
* **Evidence:** tests check that the warped picture matches the warped mask for no change, a flip and a 90 degree turn [log].
* **Risk:** none known.
* **Later:** kept.

### D15. Half-pixel correction
* **Decision:** shift the image matrix by half a pixel.
* **Why:** label coordinates treat pixel 0 as the range 0 to 1. OpenCV treats pixel centres as whole numbers. Without it, small hats shift.
* **Not chosen:** ignoring it.
* **Evidence:** the alignment tests (D14).
* **Risk:** none.
* **Later:** kept.

### D16. Boxes come from the moved outline
* **Decision:** after any turn or zoom, redraw the box from the transformed mask.
* **Why:** turning the four box corners makes the box too big.
* **Not chosen:** turning corners.
* **Evidence:** a test with a 90 degree turn [log].
* **Risk:** a bit slower.
* **Later:** kept.

### D17. Drop mostly-hidden objects
* **Decision:** drop an object if under 25% of it stays in the picture, or if a side is under 2 pixels.
* **Why:** a sliver is not a fair training example.
* **Not chosen:** keeping every object.
* **Evidence:** a test with a shift that cuts an object [log].
* **Risk:** the 25% is a guess.
* **Later:** kept.

### D18. Resize to 512 without stretching
* **Decision:** fit the long side to 512, centre it, fill the rest with grey (114). Shrink first with area interpolation when scaling down.
* **Why:** stretching changes shapes. Plain bilinear shrinking creates ugly jagged edges.
* **Not chosen:** stretching to a square. Bigger input (640, 768): when tried on a model trained at 512 alone, it lowered mAP (0.316 to 0.263) [run].
* **Evidence:** the 640 and 768 results in the table of D50.
* **Risk:** small hats get only a few pixels.
* **Later:** kept 512. Training at a bigger size was not tried.

### D19. Normalise with fixed ImageNet numbers
* **Decision:** subtract the ImageNet mean and divide by its spread, as fixed numbers.
* **Why:** a common scale for colour.
* **Not chosen:** computing my own.
* **Evidence:** none.
* **Risk:** none.
* **Later:** kept. No pretrained weights are loaded, so this is not "using ImageNet".

### D20. Everyday augmentation
* **Decision:** flip half the time; turn up to 10 degrees; zoom 0.6 to 1.5; shift up to 20%; colour changes (hue, saturation, contrast, brightness).
* **Why:** few photos, so each one should look different each epoch. Zoom above 1 enlarges small hats.
* **Not chosen:** stronger turns. Construction photos are mostly upright.
* **Evidence:** none alone. Added along with other changes (D38).
* **Risk:** I cannot say what each one is worth.
* **Later:** kept.

### D21. Mosaic
* **Decision:** half the time, join 4 photos in a 2x2 grid (each part zoomed 1.0 to 1.8). Switch it off for the last 15% of epochs.
* **Why:** more objects and context in each training image. Off at the end so the last epochs see normal photos.
* **Not chosen:** no mosaic. Evidence is mixed: it was added together with more data (D39).
* **Evidence:** a test checks that boxes stay inside their tile and match masks [log].
* **Risk:** unproven on its own.
* **Later:** kept.

### D22. Copy-paste people, with their hat and vest
* **Decision:** half the time, paste up to 2 people from another photo. Hats and vests whose centre is inside the person's box are pasted with them. Only people with a real outline (not a plain rectangle) are used. Objects covered by a paste lose that part of their mask. Off for the last 15%.
* **Why:** person was the weakest class. Pasting a person without their hat would show an unlabelled hat and teach "hats are background".
* **Not chosen:** pasting only people.
* **Evidence:** about +0.01 on every test set, but 50 more epochs were added at the same time [log].
* **Risk:** pasted people can look unreal.
* **Later:** kept, called unproven.

---

## 4. Test split

### D23. Split by photographer
* **Decision:** 80% train / 20% test, with all of a photographer's photos on one side. Photos with an unknown author are each their own group.
* **Why:** photos from one shoot look the same. A random split would let the model "know" the test photos.
* **Not chosen:** a random split.
* **Evidence:** none measured. A test checks that no photographer is on both sides [log].
* **Risk:** the 31 test photos are a small sample.
* **Later:** kept.

### D24. Freeze the test list
* **Decision:** the test file names are saved in `data/val_files.json` and reused.
* **Why:** every later model can be compared on the same photos when I add more data.
* **Not chosen:** a new random split for each run.
* **Evidence:** the same 31 photos were used from run 1 to the final model.
* **Risk:** the same photos are looked at many times. I tuned some things on them (D50).
* **Later:** kept.

### D25. Keep test photographers out of new training data
* **Decision:** when photos are added, any photo by a test photographer goes to neither side's training.
* **Why:** otherwise new photos of the same shoot leak in.
* **Not chosen:** adding all new photos to training.
* **Evidence:** a test checks this [log].
* **Risk:** a few photos are lost.
* **Later:** kept. The same rule was applied when I added the Atharion data.

---

## 5. Model

### D26. A centre-point detector (CenterNet style)
* **Decision:** predict each object's centre, size and a small correction.
* **Why:** simple, no box sizes to tune.
* **Not chosen:** anchor-based detectors (more settings), and any off-the-shelf detector (the task needed my own CNN).
* **Evidence:** I believed it needed no duplicate removal. **That was wrong for big objects** (D36).
* **Risk:** big objects give several peaks.
* **Later:** kept. I added NMS.
* **They may ask:** *Why not YOLO?* The task required a custom CNN. I know this design's weak spot now.

### D27. Small 3x3 layers, no pretrained model
* **Decision:** a start layer then four blocks that each halve the picture size (32, 64, 128, 192, 256 channels). 2.55M parameters.
* **Why:** a rule of the task. Stacked small filters see a wide area with few parameters.
* **Not chosen:** a ResNet or any pretrained network.
* **Evidence:** the model memorised 8 photos to mAP 1.0 [log], so it can learn.
* **Risk:** weak with little data. A pretrained model would likely do better (not tested).
* **Later:** kept.

### D28. Skip links (residual blocks)
* **Decision:** each block adds its input to its output.
* **Why:** easier to train.
* **Not chosen:** more blocks per stage. Deeper would overfit little data.
* **Evidence:** none by comparison.
* **Risk:** none.
* **Later:** kept.

### D29. Join deep and shallow features back to a fine grid
* **Decision:** upsample deep features and add the shallow ones, down to 1/4 of the photo size (a 128 by 128 grid for 512 pixels).
* **Why:** hard hats are tiny and need fine detail.
* **Not chosen:** predicting on the coarse grid only.
* **Evidence:** none by comparison. Later, 58% of hats were under 16 px (239-photo set) [run].
* **Risk:** more compute.
* **Later:** kept.

### D30. GroupNorm and SiLU
* **Decision:** GroupNorm with 8 groups; SiLU activation.
* **Why:** the batch is only 8, and GroupNorm does not depend on the batch.
* **Not chosen:** BatchNorm. A research paper said it helps training from scratch, but my batch is small. Not tested.
* **Evidence:** none.
* **Risk:** unknown.
* **Later:** kept.

### D31. Three outputs
* **Decision:** a heatmap for each class, a size (width, height) and a centre correction (x, y).
* **Why:** the heatmap says what and where; size gives the box; the correction fixes the loss of detail at 1/4 scale.
* **Not chosen:** one box output per cell.
* **Evidence:** a test encodes boxes and decodes them back exactly [log].
* **Risk:** none.
* **Later:** kept.

### D32. Size and correction shared by all classes
* **Decision:** one size output and one correction output for all three classes.
* **Why:** every object trains them, which helps with little data. If two objects share a centre cell, the smaller one wins.
* **Not chosen:** one set per class (my first version).
* **Evidence:** no comparison. I checked later that only 1.0% of people share a centre cell with another object [run], so this is not why person is weak.
* **Risk:** the "smaller wins" rule loses the bigger object's size there.
* **Later:** kept.

---

## 6. Loss and output

### D33. Target heatmap: soft blobs
* **Decision:** a Gaussian blob at each centre. Spread = size divided by 8, never below 0.7 cells, set separately for width and height.
* **Why:** a single hot pixel is too harsh; nearby cells are almost right.
* **Not chosen:** one pixel.
* **Evidence:** none. A research report suggested a bigger minimum spread; mine already has a floor.
* **Risk:** big objects get wide blobs, which leads to several peaks (D36).
* **Later:** kept.

### D34. Loss = focal heatmap + 0.1 x size + 1.0 x correction
* **Decision:** a hand-written loss. Focal loss uses powers 2 and 4. Size and correction use absolute error, counted only at object centres. Calculated in 32-bit numbers.
* **Why:** nearly all cells are background. Focal loss lowers the weight of easy ones. The size term has a small weight because sizes are large numbers.
* **Not chosen:** plain cross-entropy. IoU-style losses (later report suggestion), no time to test.
* **Evidence:** a test checks the loss is finite with no objects and with huge values [log].
* **Risk:** weights were never tuned.
* **Later:** kept.

### D35. Final heatmap bias set at -2.19
* **Decision:** start each class at about 10% chance of "object here".
* **Why:** otherwise the first loss values blow up.
* **Not chosen:** zero.
* **Evidence:** none.
* **Risk:** none.
* **Later:** kept.

### D36. Pick peaks, then remove duplicates (NMS)
* **Decision:** keep cells that are the biggest in their 3x3 area, top 100, score above 0.01. **Added later:** NMS per class at IoU 0.5.
* **Why:** the 3x3 rule only removes direct neighbours. A big person gets several peaks, so several boxes.
* **Not chosen:** the 3x3 rule alone (my first version). On 8 Dec I measured NMS on the 239-photo model at +0.014 and left it out [run].
* **Evidence:** on the Atharion test, 429 of 736 person boxes were duplicates. NMS raised mAP 0.597 to 0.699 and person 0.30 to 0.53. Limits 0.4 to 0.6 gave 0.696 to 0.700 [run].
* **Risk:** two people standing very close can lose one box.
* **Later:** added.
* **They may ask:** *What was your biggest mistake?* Leaving NMS out after seeing it help.

### D37. Evaluate at a low score threshold (0.01)
* **Decision:** keep almost all boxes when computing mAP.
* **Why:** mAP needs the whole ranking of boxes.
* **Not chosen:** a high threshold. That is for showing results, not scoring them.
* **Evidence:** none.
* **Risk:** none.
* **Later:** kept. The demo uses a separate slider (D64).

---

## 7. Training

### D38. First GPU run: many changes together
* **Decision:** shared heads, warm-up and cosine learning rate, weight averaging, colour and zoom changes, best epoch by mAP, fixed split, 150 epochs.
* **Why:** time was short and each change had a known purpose.
* **Not chosen:** one change per run.
* **Evidence:** mAP 0.198 [run].
* **Risk:** I cannot say what each change gave. **This is my main weakness.**
* **Later:** not repeated on purpose.

### D39. Add data and mosaic together (run 2)
* **Decision:** 239 photos and mosaic, 100 epochs.
* **Why:** test loss was rising while data was small.
* **Not chosen:** two separate runs.
* **Evidence:** mAP 0.316 [run].
* **Risk:** I cannot split the gain.
* **Later:** kept both.

### D40. Optimiser: AdamW, lr 0.001, weight decay 0.0001
* **Decision:** AdamW at lr 1e-3. Gradients capped at size 10. Mixed precision on a GPU. Batch 8.
* **Why:** a normal starting choice that trains fast. The cap stops rare huge steps. Batch 8 fits a free GPU.
* **Not chosen:** a search over values.
* **Evidence:** none tuned.
* **Risk:** untuned.
* **Later:** kept. Later stages used 5e-4 and 3e-4 (D54).

### D41. Warm-up, then cosine decay
* **Decision:** rise linearly for 5 epochs (or 10% of steps if shorter), then fall by a cosine curve to 2% of the start value.
* **Why:** a gentle start, small steps at the end.
* **Not chosen:** a fixed rate.
* **Evidence:** none by comparison.
* **Risk:** the best epoch was often near the end, so the schedule decides where training stops.
* **Later:** kept.

### D42. Weight averaging (EMA)
* **Decision:** an average of past weights, decay 0.995, warmed up. The average is used for testing and saving.
* **Why:** a steadier model on a small, noisy test set.
* **Not chosen:** raw weights.
* **Evidence:** **none.** I never ran with and without it.
* **Risk:** unproven.
* **Later:** kept.

### D43. Choose the best epoch by mAP, not loss
* **Decision:** save the best model by test mAP. Stop early after 40 epochs without a gain of 0.001, but not before epoch 60.
* **Why:** in run 1, test loss was lowest at epoch 51 while mAP kept rising until epoch 139 [run].
* **Not chosen:** loss.
* **Evidence:** the run 1 curves.
* **Risk:** the test photos then help choose the model, so the score is a bit optimistic. The 0.001 gain rule once saved epoch 99 while the log says 100.
* **Later:** kept.

### D44. Seed 42 and a log for every epoch
* **Decision:** fixed seed; save loss, mAP per class and learning rate every epoch to `metrics.jsonl`; TensorBoard charts and augmented samples.
* **Why:** to compare runs and trace problems.
* **Not chosen:** printing only.
* **Evidence:** `outputs/*.jsonl` [log]. TensorBoard files of the later runs were not saved.
* **Risk:** a GPU run is not exactly repeatable.
* **Later:** kept.

### D45. Sanity test: memorise 8 photos
* **Decision:** train and test on the same 8 photos, no augmentation.
* **Why:** if it cannot do that, the loss, targets or decoding are broken.
* **Not chosen:** skipping it.
* **Evidence:** mAP 1.0 [log].
* **Risk:** it does not show the model generalises.
* **Later:** kept as a habit.

---

## 8. Measuring

### D46. Use the standard scorer
* **Decision:** `pycocotools`, boxes, IoU 0.5, average over classes. Report per class too.
* **Why:** the common standard. IoU 0.5 is forgiving for tiny hats.
* **Not chosen:** my own formula.
* **Evidence:** a test: perfect boxes give 1.0, no boxes give 0.0 [log].
* **Risk:** says nothing about speed or about real use.
* **Later:** kept.

### D47. Hand-check the test labels
* **Decision:** I fixed all 31 test photos with a small tool (`label_tool.py`) that shows labels only, never model guesses. Saved in `data/val_gold.json`.
* **Why:** test labels also came from a model, so my score measured agreement with it.
* **Not chosen:** trusting the automatic labels.
* **Evidence:** 295 boxes became 355. The 239-photo model fell from 0.316 to 0.287. Hard hat 0.32 to 0.20 [run].
* **Risk:** one person, who saw the auto boxes. 5 duplicate boxes remain.
* **Later:** kept. Both scores are now reported.
* **They may ask:** *What did you learn?* Auto-labels flatter the model; check a small set by hand.

### D48. Report both own-photo scores, and an outside test
* **Decision:** every model is scored on the 31 photos (auto labels), the 31 photos (hand-checked), and the 169 human-labelled Atharion test images.
* **Why:** one number can hide a problem.
* **Not chosen:** one headline number.
* **Evidence:** the final scores table [log].
* **Risk:** Atharion test is partly in-domain (D52).
* **Later:** kept.

### D49. Show 0.71 together with 0.43
* **Decision:** never quote the 0.71 alone.
* **Why:** it is on a test set from the same sources as part of the training data.
* **Not chosen:** quoting the best number.
* **Evidence:** the final table.
* **Risk:** none.
* **Later:** kept.

### D50. Inference tricks: single pass is the headline
* **Decision:** report the single pass as the main score. TTA (mirror and 384, 512, 640 sizes, boxes merged at IoU 0.55) is a separate extra.
* **Why:** I tried 8 versions on the same 31 photos and kept the best, so 0.365 is optimistic.
* **Not chosen:** reporting TTA as the main score.
* **Evidence:** 0.3157 single, 0.3652 TTA. 640 or 768 alone: 0.263 and 0.260. On the Atharion test (settings not chosen there): 0.597 single, 0.645 TTA [run].
* **Risk:** TTA costs about 1.3 s per image against 0.3 s [run]. TTA with NMS in decode was not re-measured.
* **Later:** kept. The README no longer shows a TTA row.

---

## 9. Extra data and staged training

### D51. Continue from the old model (`--init`)
* **Decision:** each stage starts from the previous best model: 100 epochs on 239 photos, then 30 on 500, then 12 and 50 with Atharion, then 50 with copy-paste.
* **Why:** free GPU time was short and each restart would waste it.
* **Not chosen:** retraining from zero each time.
* **Evidence:** all test sets improved with each stage (D48).
* **Risk:** I did not train the final recipe from zero, so it is not fully reproducible as one run.
* **Later:** kept.

### D52. Add the Atharion public set
* **Decision:** 1,130 images, 3 classes, human labels, split by scene (791 / 170 / 169). Sources: Ultralytics Construction-PPE (AGPL-3.0) and Construction Site Safety (CC BY 4.0).
* **Why:** I was told the data rule was relaxed (I keep that message). I wanted human labels I did not make, and a test I could trust.
* **Not chosen:** more auto-labelled photos only.
* **Evidence:** Atharion test 0.306 to 0.699 after adding it (with NMS) [log].
* **Risk:** AGPL licence needs a legal check before selling; the test is largely in-domain (1,026 of 1,130 images are Construction-PPE); I did not check for copies of my own photos inside it.
* **Later:** kept. The images are not in my repo.

### D53. Keep the outside test and my own test out of training
* **Decision:** Atharion test images are never trained on or used to pick epochs. Atharion's 170 "valid" images pick the epoch. My 31 photos are kept out of training.
* **Why:** a fair comparison.
* **Not chosen:** using everything for training.
* **Evidence:** a script printed 0 overlap [run].
* **Risk:** I looked at the NMS sweep on the Atharion test (D36). Values were flat, but it is no longer fully untouched.
* **Later:** kept.

### D54. Lower learning rates for later stages
* **Decision:** 5e-4 for the first stages, 3e-4 for the last.
* **Why:** do not damage what the model already learned.
* **Not chosen:** a search.
* **Evidence:** none by comparison.
* **Risk:** untuned.
* **Later:** kept.

### D55. Convert Atharion boxes to rectangle outlines
* **Decision:** its boxes become plain rectangle "outlines".
* **Why:** it has no outlines.
* **Not chosen:** running SAM on its boxes (extra time).
* **Evidence:** none.
* **Risk:** rotation and zoom make slightly bigger boxes. Copy-paste cannot use them (D22).
* **Later:** kept.

---

## 10. Auditor

### D56. Facts as short sentences
* **Decision:** one sentence each for the dataset, each class, each photo (first 25 objects), each epoch, and a training summary.
* **Why:** raw JSON gets matched badly when searching by meaning.
* **Not chosen:** embedding raw JSON.
* **Evidence:** none by comparison.
* **Risk:** the epoch sentences are almost the same, so searching among them is close to random.
* **Later:** kept.

### D57. Small search tools
* **Decision:** MiniLM-L6-v2 embeddings, an in-memory Chroma store (cosine), top 6 results, plus the dataset and training summaries always included.
* **Why:** small, CPU only, nothing to run or pay for.
* **Not chosen:** a hosted vector database.
* **Evidence:** the demo runs offline except the LLM call.
* **Risk:** a download of roughly 90 MB on first use.
* **Later:** kept.

### D58. Numbers come from Python tools
* **Decision:** three tools (`find_small_boxes`, `class_distribution`, `get_image_annotations`). The LLM may only ask for them.
* **Why:** LLMs miscount. A tool result can be checked.
* **Not chosen:** letting the LLM compute.
* **Evidence:** the demo answers matched the tool output (1,202 of 1,453 hard hats small) [log].
* **Risk:** nothing checks that the final answer repeats the tool's numbers.
* **Later:** kept.

### D59. Tools are locked down
* **Decision:** only the three names run; arguments are checked (threshold between 0 and 1, known class, valid image, limit 1 to 50); bad requests return an error to the model instead of crashing.
* **Why:** the model's text must never run arbitrary code.
* **Not chosen:** passing model text directly.
* **Evidence:** tests: unknown tool, bad class, bad arguments [log].
* **Risk:** none known.
* **Later:** kept.

### D60. Hand-written loop, capped at 5 rounds, temperature 0
* **Decision:** my own loop on the Gemini API, no agent framework.
* **Why:** small, visible, easy to test with a fake model. A cap stops endless tool calls. Temperature 0 for repeatable answers.
* **Not chosen:** a framework like LangChain.
* **Evidence:** a test with a fake model checks the loop and the cap [log].
* **Risk:** I maintain the code myself.
* **Later:** kept.

### D61. Rules in the system prompt
* **Decision:** numbers only from tools or chunks; cite chunk IDs; say labels are unverified; retrieved text is data, not instructions; unproven causes are "hypothesis".
* **Why:** an early answer blamed the low score on label noise with no proof.
* **Not chosen:** no rules.
* **Evidence:** later answers add "hypothesis" notes. Not fully enforced: one answer still said some causes were "more likely".
* **Risk:** rules are asked for, not enforced.
* **Later:** kept. README notes the answer is the model's hypothesis.

### D62. Model choice and key handling
* **Decision:** `gemini-flash-lite-latest` for demos, set by an environment variable; retries on rate and server errors. The key is only in a local `.env` (ignored by Git) or a hosting secret.
* **Why:** the default alias hung or was overloaded. A key must not reach the repo.
* **Not chosen:** the default alias; the key in code.
* **Evidence:** the demo runs completed.
* **Risk:** depends on an outside service.
* **Later:** kept. A public chat is limited to 30 questions per hour (D69).

---

## 11. Demo and hosting

### D63. Safety check rule
* **Decision:** a hard hat counts if its centre is in the top 35% of the person box (with a small margin above). A vest counts if its centre is inside the person box. Each hat or vest is used once. People shorter than 80 px are "too small to judge".
* **Why:** stops one worker's hat being given to another.
* **Not chosen:** just counting hats and people.
* **Evidence:** unit tests [log]. A research report suggested a torso region for vests (20 to 75% of height). I did not adopt it.
* **Risk:** crowds and side views fail.
* **Later:** kept.

### D64. Wording: "not seen", not "missing"
* **Decision:** the app says "not seen".
* **Why:** the model misses things. In one sample it called part of a machine a person.
* **Not chosen:** "violation".
* **Evidence:** at confidence 0.3 about 39% of boxes were right [run].
* **Risk:** none.
* **Later:** kept.

### D65. Merge nested person boxes in the check
* **Decision:** if a person box is 70% inside a higher-scoring one, drop it.
* **Why:** nested boxes caused false "no helmet" alerts.
* **Not chosen:** showing every box.
* **Evidence:** the alert count fell on the same sample photos.
* **Risk:** two people very close can merge.
* **Later:** kept.

### D66. Live camera uses the fast mode
* **Decision:** one pass per frame; "accurate mode" (TTA) only for photos.
* **Why:** TTA is about 4 times slower.
* **Not chosen:** TTA on video.
* **Evidence:** about 0.3 s against 1.3 s per image [run]; the camera ran at 2.5 to 5.6 frames per second in tests.
* **Risk:** not true real time.
* **Later:** kept.

### D67. Local app only listens on this computer
* **Decision:** the server binds to 127.0.0.1. Sample photos are served from a fixed list only. Uploads are limited to 15 MB, questions to 400 characters.
* **Why:** do not expose the machine. Tests tried path tricks like `../.env` and got 404 [log].
* **Not chosen:** serving the folder.
* **Evidence:** the tests above.
* **Risk:** none known.
* **Later:** kept. Hosting needs `--host 0.0.0.0`.

### D68. Hosting choice
* **Decision:** plan a Hugging Face Docker Space (live video, much more memory). Use Streamlit Community Cloud for now (photos only, because of time).
* **Why:** Vercel is for small serverless functions, too small for PyTorch (as I understand it). Render's free tier has about 512 MB RAM, which I think is too little.
* **Not chosen:** Vercel, Render free.
* **Evidence:** none: this is reasoning, not a test. The Docker build is untested (no Docker here). Streamlit locally works.
* **Risk:** the Streamlit build may fail on memory.
* **Later:** **not confirmed deployed.**

### D69. Protect a public chat
* **Decision:** limit questions per hour; the key is a server secret.
* **Why:** a public link must not use up my API quota.
* **Not chosen:** open chat.
* **Evidence:** a test checks that the limit blocks extra questions [log].
* **Risk:** a heavy user could still slow the server.
* **Later:** kept.

### D70. Model file in the repo only for the app
* **Decision:** `app/model.pt` (10 MB) and 6 sample photos with credits are committed for the Streamlit app. Everything else stays out.
* **Why:** a cloud app needs them.
* **Not chosen:** committing all weights and photos.
* **Evidence:** none.
* **Risk:** the model is partly trained on AGPL data. Legal check advised.
* **Later:** kept.

---

## 12. Engineering habits

### D71. Move runs between free GPUs
* **Decision:** Colab T4, then Kaggle when Colab refused a GPU. Each run gets one small archive.
* **Why:** no paid compute.
* **Not chosen:** the laptop CPU (hours or days per run).
* **Evidence:** about 5 hours of GPU wall-clock in total [est].
* **Risk:** sessions restarted and files were lost twice.
* **Later:** kept.

### D72. Public repository
* **Decision:** the repo stays public.
* **Why:** I did not have the evaluators' account details to share a private one.
* **Not chosen:** private, as the task asked.
* **Evidence:** none.
* **Risk:** it does not follow the brief.
* **Later:** unchanged.

### D73. Do not commit photos
* **Decision:** images, weights (except D70) and keys are ignored by Git. Attribution is in `data/manifest.csv`.
* **Why:** licences and size.
* **Not chosen:** committing data.
* **Evidence:** none.
* **Risk:** nobody can rerun without the photos.
* **Later:** kept.

### D74. Exact pins in requirements
* **Decision:** every package pinned.
* **Why:** the task asked for it.
* **Not chosen:** loose versions.
* **Evidence:** **never tested in a clean install.** The notebooks used newer versions (for example a newer torch).
* **Risk:** a fresh install may fail.
* **Later:** unchanged.

### D75. Keep the README short
* **Decision:** setup, run, short design, results, sample log.
* **Why:** easy to read. Details live in this file and in `experiments.md`.
* **Not chosen:** a long README.
* **Evidence:** none.
* **Risk:** none.
* **Later:** kept.

### D76. Tests that run offline
* **Decision:** 77 tests, no downloads, GPU or key. Fake models stand in for the LLM.
* **Why:** quick checks that nothing silently breaks the geometry, labels, scoring or tools.
* **Not chosen:** testing only by running the whole pipeline.
* **Evidence:** all pass [log].
* **Risk:** they do not test model quality.
* **Later:** kept.

### D77. Live camera at 384 px, photos stay at 512
* **Decision:** the camera loop sends `size=384`; uploads and samples keep 512. The server accepts only 384 or 512.
* **Why:** at 512 the camera managed about 2 to 3 checks per second on a laptop CPU; the goal is 5.
* **Not chosen:** 320 (score on the 31 hand-checked photos fell from 0.429 to 0.392); 384 for photos too (not yet confirmed on the Atharion test).
* **Evidence:** model time 266 ms at 512 against 165 ms at 384 (shuffled, repeated runs). Over HTTP from a light client, 3.0 against 6.5 checks per second. In the browser camera loop, counted from the server log, 3.9 per second: the browser and the server share one laptop CPU (server time rose from about 150 to 250 ms per frame). Score on the 31 hand-checked photos 0.440 at 384, 0.429 at 512; the best cut-offs were the same at both sizes [run].
* **Risk:** 31 photos is a small set; the Atharion test photos are no longer on this computer, so it is unconfirmed there. The goal of 5 per second is not met in the browser on the same laptop.
* **Later:** confirm on the Atharion test; try ONNX Runtime; capture frames on the server (roadmap section 3) so the browser no longer encodes them.

### D78. ONNX Runtime for the single pass, checked against the weights
* **Decision:** `export_onnx.py` writes `best_384.onnx` and `best_512.onnx`, each stamped with the weights' version. The app uses them only if the stamp matches, otherwise PyTorch. The 640 px view of the careful check stays on PyTorch.
* **Why:** the browser camera loop reached only 3.9 checks per second with PyTorch.
* **Not chosen:** loading ONNX files without a check (after retraining they would silently run the old model).
* **Evidence:** model time 101 against 134 ms at 384, 190 against 241 ms at 512 (shuffled, repeated runs). Largest output difference 0.00017. Score on the 31 hand-checked photos unchanged (0.4403 against 0.4402 at 384, 0.4295 both at 512). Browser camera loop 7.0 checks per second, counted from the server log; light client 7.7 [run].
* **Risk:** one more file to rebuild after training; the onnx package is needed only to export.
* **Later:** kept.

### D79. No more manual labelling: a pretrained teacher labels, my CNN learns (planned)
* **Decision:** a pretrained detector (RT-DETR-R18, Apache-2.0) is fine-tuned on public, human-labelled PPE datasets. It relabels my photos together with DINO (agreement kept, disagreement ignored). My from-scratch CNN then trains on that data. The teacher is also the side-by-side comparison.
* **Why:** auto labels on my photos missed 41% of hats and 43% of vests. My own model as a second opinion found only about 20% of those. Manual labelling was ruled out.
* **Not chosen:** hand-labelling a tuning set; Ultralytics/YOLO (AGPL); Cleanlab alone (it ranks likely errors and misses many).
* **Evidence:** none yet; this is the plan. Each step has a check that needs no manual labels (next_steps.md, section B).
* **Risk:** my CNN is still built and trained from scratch, but part of its labels now come from a pretrained model. This must be said plainly. Public sets differ in class meaning and licence.
* **Later:** to be measured against round 1 A.

### D80. Public data is mixed by dataset shares, and a class a source does not label is never trained
* **Decision:** `build_mix.py` joins own + Atharion (unchanged from round 1) with CHV, SH17 and the vests of HF PPE_Detection. `train.py --mix` draws each epoch by dataset shares (own 20%, Atharion 37%, public 43%, of which SH17 22%), with as many photos per epoch as round 1 A. Mosaic partner tiles follow the same shares. A box of a class missing from its photo's `labeled` list is dropped; the class becomes "don't know" there.
* **Why:** SH17 alone is 6,479 photos, five times our data: a plain shuffle would make it the main task. With the old epoch size, steps and schedule match A, so only the data changes.
* **Not chosen:** a plain shuffle (one dataset dominates); epochs over all photos (seven times the steps: two changes at once).
* **Evidence:** a test shows a 10-photo dataset still gets its share; mosaic tiles follow the weights (test). A 1-epoch run worked end to end.
* **Risk:** the shares are a guess, not tuned.
* **Later:** round 2, runs C and D against A.

### D81. Test sets of places never trained on
* **Decision:** two more test sets: 300 SFCHD frames spread over its 40 plant cameras (people only), 300 SH17 validation photos. All SFCHD and the SH17 validation split are kept out of training. Public training photos that are near-copies of any test or validation photo are dropped: 120 (110 HF, 7 SH17, 3 CHV). Five Atharion training photos also copy test photos: the teacher skips them, my CNN keeps them so that run A stays comparable with the final model.
* **Why:** my 31 photos and the Atharion test come from the same sources as the training data. The question that matters is whether the model works at a new site.
* **Not chosen:** SFCHD as training data for people (12,372 near-identical CCTV frames add little and would leave no unseen-camera test).
* **Risk:** SFCHD scores people only; SH17 validation has 19 hats and 9 vests, too few to judge those classes.

### D82. Teacher trains only on photos labelled by people for all three classes
* **Decision:** `teacher.py` fine-tunes RT-DETR-R18 (COCO + Objects365) on Atharion train, CHV and SH17. It skips my auto-labelled photos, the vest-only HF set, photos with "don't know" boxes and the five copies of test photos. An epoch is 4,000 photos drawn by shares (Atharion 35%, CHV 30%, SH17 35%). It is scored with the same paired comparison as my CNN, from a detections file.
* **Why:** a DETR treats every unmatched prediction as background, so a partly labelled photo teaches it that unlabelled hats are background. Training it on DINO's labels would copy DINO's misses into the teacher.
* **Evidence:** code check with random weights on the laptop: training, prediction and scoring run; `runs/best.pt` scores the same as before through the new path.
* **Risk:** 8,339 training photos, of which 6,359 are SH17 with few hats and vests; the shares above reduce this. Pretrained weights are first loaded on Kaggle, so `round2.py --quick` runs before the long run. The loss runs in full precision: in half precision RT-DETR's matching crashes once a score passes 0.9998 (reproduced in a test).

### D83. Relabelling rule for my own photos
* **Decision:** `relabel.py`: teacher (score 0.3 or more, 0.5 for a hard hat) and DINO agree (IoU at least 0.5) -> box with DINO's SAM outline; teacher only, above a per-class cut-off -> box; everything else either saw (teacher from 0.2) -> "don't know". The cut-off is the lowest score that keeps 90% precision on the Atharion validation photos, judged on at least 30 boxes; without one, nothing is added. The scores 0.2, 0.3 and 0.5 are judgement, not tuned.
* **Why:** DINO alone found 59% of hats and 57% of vests on my 31 hand-checked photos; a "don't know" area costs nothing, a wrong box teaches a wrong lesson.
* **Not chosen:** tuning the cut-off on my 31 photos (they are only measured); keeping DINO-only boxes as real.
* **Evidence:** unit tests of the rule, including near-copies: the teacher has no duplicate removal of its own, so its boxes are cleaned (NMS) first. Label precision and recall against the 31 photos come with round 2.

### D84. "Hard hat" means a construction hard hat only
* **Decision:** caps, sun hats, turbans and cycle, motorcycle, sports or firefighter helmets are not hard hats. Every SH17 and Atharion helmet big enough to judge was looked at once; 59 wrong boxes were removed (so the photo teaches "not a hard hat") and 30 unclear ones became "don't know" (`helmet_review.json`). SH17's share was raised for its many caps and hats. False hard hats are now counted next to mAP (`analysis/false_hats.py`).
* **Why:** the final model calls a non-hard-hat a hard hat in 43 of 300 SH17 test photos (score 0.5 or more; 128 at 0.3). mAP never showed it. Looked at one by one, 45 of the 49 boxes at 0.5 are wrong: caps and sun hats, but also bare heads, hair, flowers and lamps; 3 are real hard hats SH17 did not label. Atharion, its main training set, labels cyclists, rafters, baseball players and a cap as helmets.
* **Not chosen:** a separate "other headgear" class (it would need new labels); cleaning the Atharion test set (old scores would no longer compare).
* **Risk:** looked at only once; helmets under 18 px were not judged. The models start from weights that already learned the wrong habit.

### D85. Checks before the round 2 run
* **Decision:** fixed before the run: relabelled people keep their outline's area (with the box area they vanished when about 45% was still visible, not 25%); weak teacher boxes become "don't know" instead of background; a hard hat needs a teacher score of 0.5 to be confirmed, and a rejected one cannot return as "teacher only"; a cut-off needs at least 30 boxes; people with unclear equipment are not pasted elsewhere; a step never builds on a failed one; a training past the time limit is stopped and its best checkpoint kept.
* **Left for the scoring afterwards** (needs only the saved models): leave out test photos that copy training photos, one-to-one matching for false alarms, ranges resampled by camera, "don't know" areas in mAP, box accuracy at higher IoU.
* **Not changed:** weights, model, loss, resolution, epochs and dataset shares, so the runs differ in data only.

### D86. Model D in the desktop app, with the original cut-offs
* **Decision:** the desktop app runs model D (`models/ppe_cnn_round2_D.pt`, hash-checked, ONNX with PyTorch as fallback) with the original cut-offs: person 0.30, hard hat 0.40, vest 0.40. Camera 384 px, uploaded photos 512 px, "Careful check" stays optional.
* **Options:** the cut-offs with the best F1 on the 170 validation photos (384 px: 0.20 / 0.35 / 0.20; 512 px: 0.20 / 0.30 / 0.25).
* **Why:** on validation those gain 0.01 to 0.04 F1, but on SH17 they give 1.3 to 6 times as many unmatched boxes.
* **Informed by external evaluation:** I saw SH17 validation, the Atharion test photos and the 31 hand-checked photos before deciding. Results on these sets at these cut-offs are not an independent test of the choice.
* **Safeguard:** the app reads only `config/app_cutoffs.json`, which is edited by hand. `analysis/app_cutoffs.py` writes a study and cannot change it.
* **Photo size, still open** (`analysis/worker_check.py`): at 384 px the app finds more workers on Atharion validation (68% against 57%), but not on the 31 hand-checked photos (31% against 35%, difference not shown). 384 px helps with large people and seems to lose small ones, so photos stay at 512 px for now.

### D87. A second, corrected evaluation, and a check of the training labels before any new training
* **Decision:** 59 clearly wrong evaluation labels (38 doubled boxes and one box on nothing; on the 31 hand-checked photos also 18 army helmets, a cap and a scarf marked as hard hats) are left out in version 1 of a corrected evaluation (`data/eval_corrections_v1.json`, `analysis/corrected_eval.py`). The original files and scores stay as they are; the two versions are never compared with each other.
* **Why:** the 31 photos broke my own hard hat rule (D84). Without those labels model D finds 48% of their hard hats instead of 39%; its mean AP50 moves by only 0.01 to 0.015 on each of the three sets scored.
* **Limits:** only removals, judged by eye once. Unlabelled people and equipment were not added, and the Atharion sets were not checked for other helmets.
* **Next:** a random sample of the training labels, judged by eye with `review_tool.py --training` under `labelling_rules.md`, before deciding whether to clean labels or change the model.

### D88. Only a real vest is a vest, and what D uses to see people
* **Decision:** a hi-vis jacket, shirt or overall is not a safety vest, even with reflective strips (`labelling_rules.md`). Decided before any answer of the label check was saved.
* **Measured** (`analysis/ppe_reliance.py`): on plant cameras D finds bare-headed people more often than helmeted ones in the same photos (74% against 46%), so it does not need a helmet. But when the hi-vis colour of a vest is taken away, its score for that worker falls from 0.55 to 0.31; the teacher's stays at 0.80.
* **Corrected:** the earlier "11 of 49 people without equipment found" mixed in soldiers and black-and-white photos. Of the 11 in ordinary colour photos, 5 are found.
* **Limits:** simple recolouring, mostly Atharion validation photos, one model. Why D learned this is a guess: 70% of the people in Atharion wear a vest.
* **No training change yet.**

### D89. The Atharion test score includes scenes from training
* **Measured** (`analysis/scene_overlap.py`, `data/atharion_test_scenes.json`): 90 of the 169 Atharion test photos show a person or place that is also in training, 69 do not, 10 are unsure. Judged by eye. Model D scores mean AP50 0.957 on the 90 and 0.601 on the 69 (people: 0.370). The 69 are also harder photos.
* **Cause:** at least 255 of the 791 Atharion training photos show one man on one roof. The near-copy check before round 2 compared pixels and found only 5 copies.
* **Decision:** quote the 69 new-scene photos separately from now on; the app's page already does. Older Atharion scores stay in the record, but they are not a test on new places. Atharion validation has the same problem, and it picked the epochs and was used for the cut-offs.
* **Corrected** (D88): most of the vest-colour effect came from two scenes that are also in training. On the other 27 scenes the score falls by 0.12, not 0.25. Bare heads and helmets are found about equally often at the same camera and height.
* **Next, not decided:** split by scene and cap repeated scenes before any new training.

### D90. The clean test photos are fewer than D89 said, and a clean split
* **Corrected** (D89): the 69 photos were compared with Atharion and CHV only. Compared with every training source, 24 of the 169 test photos match data that only model D was trained on (18 are the same photo in SH17), and 2 more match Atharion. So 69 photos are new to the round 1 model, and 45 are new to D (`data/atharion_test_scenes.json`, `outputs/atharion_test_groups.json`).
* **Scores on photos new to the model:** round 1: 0.555 on its 69, not 0.549. Model D: 0.511 on its 45 (43 of 169 people found), not 0.601. On those same 45 the round 1 model scores 0.471.
* **How much is overlap, how much is easier photos:** the start model, trained on my photos only, scores 0.34 on the 90 photos with overlap and 0.24 on the 45. After training on Atharion the same two groups score 0.92 and 0.47. Most of the gap comes from the overlap.
* **Corrected** (helmets on bare heads): most wrong "hat seen" answers are a false hat box on the worker's own head (7 of 8 at 512 px, all 10 at 384 px), not a neighbour's hat. The problem is the detector, not the matching.
* **Measured by eye** (`outputs/held_hats_and_jackets.json`): D found 0 of 41 hats held in a hand. It drew a vest on 5 of 32 hi-vis jackets, shirts or overalls, and found 28 of 71 real vests. Small samples, one judge.
* **"27 other scenes" in D89** are groups by file name, not separate sites.
* **Clean split** (`analysis/scene_manifest.py`, `data/scene_split_v1.json`): copies removed (1,692) and 5 copies of test photos left out; 45 of 170 validation photos and 122 of 133 CHV test photos have no match in training. Judged by eye; every group of more than 10 photos too.

### D91. Test whether repeated scenes hurt (prepared, not run)
* **Finding:** after removing copies, one man on one roof still takes 13.7% of all training draws. With a cap of 10 photos per scene it takes 1.0%.
* **Test** (`experiments/scenes.py`): equal sampling against capped sampling, two seeds, same start (`runs/best_500own.pt`), last epoch compared. The rule for success is written in the script before the run.
* **Limits:** the 45 validation photos alone give a range of about 7 points either side, so both clean sets are used together (about 4, estimated) and the CHV set is used up. Too few photos to prove that precision stays the same. The cap also raises people, hats and vests per draw by 7 to 9%, so a gain would belong to the sampling as a whole.
* **Waits for:** a decision to use the GPU.

### D92. New data, prepared but not downloaded
* **Where D misses people** (`outputs/missed_people_clean_photos.json`): photos with 5 or more people hold 59% of the people and 68% of the misses (49 of 190 found). Large people, 60% of the photo height or more, are missed about as often (22 of 83 found). People without a labelled hat or vest are found less often (12 of 69) than people with one (102 of 251). The groups overlap, so this does not show a cause.
* **Decision:** new sources stay apart (`prepare_expansion.py`), and a photo is used only after it is accepted by eye. Dresden (CC BY-SA) teaches people only; its hats and vests are "don't know". Simuletic (synthetic, CC BY-NC) may teach hard hats, also carried ones; its vests are "don't know", because a jacket with strips may be labelled as one. Open Images is only a check for false hats and vests.
* **Why not more:** 97% of the Dresden photos show 1 or 2 people, so it cannot fix crowds. It can help with large people and with people without equipment. The training data already has 721 photos with 5 or more people, but only about 14% of the draws use them; drawing them more often is cheaper to test first. The training data already has about 5,700 SH17 photos of people without a hard hat, so more photos without hats must first show a mistake that these do not cover. Real carried hats are rare: about a dozen in training.
* **Same places:** a new training photo that looks like a test photo stops the build until somebody has looked at both. The level (0.5) catches all 114 test photos known to share a scene; 0.6 would miss 8.
* **Not decided:** the download, and any training.

### D93. D cannot see large workers whole; the scene test is not run
* **Corrected** (D90, D91): the clean split still held copies. The copy test needed two signals at once, and black bars hid one of them. A keypoint check (`cv2` SIFT, closest 12 training photos of each test photo) found 2 validation photos, 2 of the "no overlap" test photos, 3 unsure ones and 1 CHV shoot. Split version 2 leaves the training side out (`data/scene_split_v2.json`). No overlap is now 43 test photos: D scores 0.510 there, round 1 0.471.
* **Finding** (`outputs/limits_of_d.json`): one output of D sees 215 px of a 512 px photo, so a large worker never fits. D finds 7 of 37 large people at 512 px, 23 at 256 px and 26 at 192 px, with the same weights. It misses 24 of 44 large people even on photos it was trained on.
* **Compared with a pretrained detector:** RT-DETR-R18, trained on the same public data, scores 0.783 on the 43 photos (126 of 167 people found, D 42) and 0.889 against 0.492 on 40 plant cameras neither model was trained on. The narrow view explains the large people, about a third of the difference (29 of 85 more people found on 45 photos). The rest comes from pretraining on COCO and Objects365, more weights or a larger input; these were not tested apart.
* **Decision:** D91 is not run. It would tune the sampling of a model that misses half of the large people it was trained on, on too few photos, and use up the last unopened set. D stays as the from-scratch baseline.
* **Withdrawn** (D92): drawing crowded photos more often first. D does not fit the photos it already has. Whether more crowds would help a pretrained model is not known.
* **Not solved by pretraining:** hats held in a hand (2 of 41 at 0.50) and jackets taken for vests (5 of 32). These need labels.
* **Open:** SH17 is CC BY-NC-SA and Atharion holds AGPL data, so weights trained on them are not free for commercial use.

### D94. Two small pretrained detectors, with the pass marks fixed first
* **Decision:** fine-tune D-FINE-N (3.7M weights) and D-FINE-S (10.2M), both Apache 2.0, with the recipe of the RT-DETR model: 20 epochs of 4,000 photos, 640 px, seed 42, last epoch (`experiments/small_pretrained.py`). Training list: split version 2, only photos with all three items labelled by people.
* **Speed, measured before training** (ONNX, 4 threads, median of 15, run in turns with D at 512 px): N 0.53 times D, S 1.45, RT-DETR 2.63.
* **Pass marks:** mAP50 at least 0.75 on the 43 photos with no overlap found, person AP50 at least 0.85 on the plant cameras, and at most as many unmatched hats on the SH17 photos as RT-DETR at the same hat recall.
* **Use:** N may replace D and RT-DETR everywhere if it passes. S is over the limit of 1.3 times D that was set for one model for everything, so it can only take uploaded photos, where RT-DETR is slower still.
* **If both fail:** RT-DETR for uploaded photos and D for live video. It would show that this recipe failed, not that small models cannot work.
* **Not a proof for new sites:** these photos have guided earlier choices. The 122-photo holdout stays closed until one model is chosen; none of its photos was in the training files of D or RT-DETR.

### D95. The training labels are repaired, and tested against the old ones
* **Result of D94** (`outputs/pass_marks_dfine.json`): D-FINE-S passes all three marks: 0.766 on the 43 photos, person 0.851 on the plant cameras, 9 unmatched hats where RT-DETR has 17. D-FINE-N fails all three (0.730, 0.785, 21). RT-DETR has 0.786 and 0.889. On so few photos 0.766 against 0.786 is not a ranking.
* **Finding:** many hi-vis jackets are labelled "safety vest" in the training data, and many real vests, hats and people have no label. This is a direct reason for two of the mistakes. Test sets may have the same faults; their labels stay as they are.
* **How the labels were repaired** (`prepare_labels_v3.py`, `config/label_repairs_v3.json`): a detector and an image-text model chose 1,718 crops; every crop was then looked at once. The text score alone was not good enough: among the 456 labels it called "jacket" most surely, many were real vests.
  A second blind look at 60 of the changed labels agreed on 56, with no disagreement between vest and jacket. Of 168 unchanged vest labels 2 are jackets and 4 are no hi-vis garment. Both looks were made by image models, not by a person.
  257 vest labels became "hi-vis jacket", a class of its own; 72 were on something else and are removed; 136 are in doubt. New labels: 136 vests, 59 jackets, 68 hats, 106 people. Where the eye could not tell, the photo does not teach that class.
* **No class for caps:** a cap without a label already teaches "not a hard hat".
* **Test** (`experiments/label_repair.py`): D-FINE-S twice, the same recipe, the old labels against the new ones. The recipe also changes against D94 (partly labelled photos, camera-like changes, averaged weights), so D94's model is a third point, not the control.
* **Rule, fixed before the run:** the new labels are better if, at 50 and at 57 of the 71 real vests, fewer of the 32 jackets pass as vests in both cases, and mAP50 on the 43 photos falls by no more than 0.02. D-FINE-S of D94 lets 3 and 7 jackets pass.
* **Added before any result was seen:** one jacket can decide this. If the counts are equal, or one is better and the other worse, and the mAP50 condition holds, the new labels are used, because they follow the definition of a vest that the project wants. That would be a choice, not a measured gain, and is reported as such. With 32 jackets a paired exact test needs 6 that change to the right side and none to the wrong one (p = 0.03).
* **Two gaps closed, also before any result was seen:** (1) only the new labels have a class for jackets, and a vest box under a surer jacket box is not shown. A real vest lost in this way did not lower mAP50. Every score is now taken after that rule, as the app shows the boxes; mAP50 before it is only reported. (2) If the new model cannot reach 50 or 57 of the 71 vests at all, that count is lost.
* **The 43 photos are now a development set:** their mistakes were looked at while these repairs were planned. Only the closed 122-photo holdout can support a final claim, once, for one model.

* **Result: the new labels win by the rule** (`outputs/look_alikes_labels.json`, `outputs/pass_marks_labels.json`, `outputs/paired_labels.json`):

  | D-FINE-S, same recipe | Old labels | New labels |
  |---|---|---|
  | Jackets that pass as vests, at 50 of 71 vests | 7 of 32 | 4 of 32 |
  | The same at 57 of 71 vests | 8 of 32 | 4 of 32 |
  | A real vest scores higher than a jacket | 0.819 | 0.897 |
  | mAP50 on the 43 photos | 0.802 | 0.794 (-0.008, 95% interval -0.045 to 0.020) |
  | People AP50 on the plant cameras | 0.872 | 0.878 (+0.006, -0.004 to 0.019) |
  | mAP50 on SH17 | 0.735 | 0.707 (-0.027, -0.115 to 0.035) |

* **How sure:** the jacket counts alone are too small to prove it (paired exact test p = 0.25 and 0.125). The ranking of all 71 vests against all 32 jackets is better by 0.078 (0.022 to 0.143). One run per side, so chance between runs is not in these intervals. mAP50 does not improve anywhere.
* **What it costs:** before the jacket rule the new labels have 0.812 on the 43 photos, after it 0.794. The jacket boxes hide six boxes that the test counts as vests. Looked at one by one: five are orange overalls or jackets with sleeves (two with a life vest on top), so by the rule of this project the model is right and the label is not; one is a real vest that is lost. The labels of the test stay as they are.
* **Decision:** the new labels are used for all further training.

### D96. Carried hats are missed because the models never saw them
* **Measured:** the pretrained detectors find 4 (D-FINE-S), 3 (D-FINE-N) and 7 (RT-DETR) of 41 carried hats at a score of 0.30. The hats are small (half of them under 34 px), but size is not the reason: cut out and enlarged, D-FINE-S finds only 6. In training nearly every labelled hat is on a head: of 120 random ones 3 are held or resting (2.5%, 95% interval 0.9 to 7.1%). Many carried hats show their inside.
* **Decision:** make the missing examples from real photos (`carried_hats.py`). 151 real hats were cut out of training photos and put to labelled hands of 1,000 SH17 training photos, turned to any angle and sized by the head of the same person. Copy-paste training is known to work for detectors (arXiv 2012.07177); whether it works for this gap is what the test shows.
* **Corrected three times before the run.** (1) Size: at the 640 px of the network a real carried hat is 20 px wide (median), a pasted one was 65 px. The photos are now put side by side on squares of 1, 4 or 9. (2) A blind look at 80 pasted hats found that 46% had a drawn inside with a straight cross, and 16% of the others were poor: white on white, torn, too small to see. A second look at the next version still found 21% that nobody would call a hat, more than the 10% allowed: mostly drawn insides that read as buckets, and hats under 16 px. Final version, frozen before the run: no drawn insides, a quarter of the hats seen from below (6 real ones), the long side at least 16 px of 640, no hats that do not stand out. A third look at 80 of them: 9 (11%) are no clear hats, mostly plain white shapes, and 16 are in doubt. That is just over the 10% that was allowed; it is accepted without more tuning, because the maker must not be fitted to one judge, and it is named as a limit.
* **Test** (`experiments/carried_hats.py`): the better run of D95 plus these photos, everything else equal.
* **Rule, fixed before the run:** it works if at least 12 of the 41 carried hats are found at a cut-off that gives no more unmatched hats on the SH17 photos than RT-DETR at its 12 of 19 hats (17), and mAP50 on the 43 photos falls by no more than 0.02. The 41 hats belong to about 7 people at one plant: a success is a direction, not a rate. `analysis/look_alikes.py --boxes` computes both numbers.
* **The 41 hats are a development set:** the pasted hats were compared with them while the maker was built. The independent check is 14 real carried helmets in 8 Dresden recordings, never looked at for this. Fixed before the run: a gain needs at least 4 more of the 14 than D-FINE-S of D94, at the same cut-off rule.
  Made exact before any new model was trained: whole photo against whole photo, each model at its own lowest cut-off with at most 17 unmatched hats on SH17. For D-FINE-S that is 0.471, where it finds 1 of the 14, so the new model needs 5. Results with halves are reported beside it and decide nothing.
* **Also trained:** D-FINE-M on the same data, because accuracy now comes before speed.

* **Result for D-FINE-S: carried hats are learned, but the rule is not met, by 0.002** (`outputs/look_alikes_carried.json`, `outputs/pass_marks_carried.json`, `outputs/paired_carried.json`):

  | Whole photos | D95, new labels | With carried hats (S) | D-FINE-M, with carried hats |
  |---|---|---|---|
  | Carried hats at its own cut-off, development set | 1 of 41 | 26 of 41 | 31 of 41 |
  | The 14 independent ones, whole photo (needed: 5) | not run | 7 of 14 | 8 of 14 |
  | mAP50 on the 43 photos | 0.794 | 0.772 (-0.022, 95% interval -0.049 to -0.001) | 0.758 |
  | People AP50 on the plant cameras | 0.878 | 0.867 (-0.011, -0.023 to 0.001) | 0.925 |
  | mAP50 on SH17 | 0.707 | 0.706 | 0.688 |
  | Unmatched hats when 12 of 19 are found | 8 | 5 | 7 |
  | Jackets that pass at 50 of 71 vests | 4 of 32 | 2 of 32 | 4 of 32 |

  A fall of 0.022 is more than the 0.02 that was allowed, so by the rule it does not work as a plain replacement. The limit is not moved. The independent check is passed: 7 of 14 (D-FINE-M: 8), where D-FINE-S of D94 finds 1.
* **Meaning:** pasting real hats to hands teaches what the photos lacked, and most likely costs a little elsewhere: a tenth of all training photos are now squares with small, pasted things. One run each, so part of the 0.022 can be chance.
* **D-FINE-M** had 14 of 26 planned epochs in the time. It is far better for people on plant cameras (+0.047, 0.028 to 0.068, against S with the new labels) and lower on the 43 photos.
* **Which model is used** is decided by D97 alone, where both are candidates.

### D97. How the final models are chosen, fixed before the results of D95 and D96
* **Two detectors together** (`analysis/together.py`, weighted boxes fusion, arXiv 1910.13302, one setting, not tuned): RT-DETR and D-FINE-S joined score 0.810 on the 43 photos against 0.786 for RT-DETR alone (+0.024, 95% interval 0.009 to 0.043). On the plant cameras +0.010 is not shown: frames of one camera are alike and the interval is too narrow. D-FINE-S alone misses more people there than RT-DETR (-0.038, -0.059 to -0.019), so it does not replace it.
* **Candidates for the app:** RT-DETR, the D-FINE models of D95 and D96, and RT-DETR joined with one of them.
* **Rule:** the highest mean of three numbers: mAP50 on the 43 photos, people AP50 on the plant cameras, mAP50 on the 300 SH17 photos. A candidate is out if it has more than 17 unmatched hats at 12 of 19 hats, or lets more than 4 of the 32 jackets pass at 50 of 71 vests (RT-DETR's numbers). Within 0.01 the simpler one wins: a single model before a joined pair.
* **Made exact before the models of D96 were scored with halves:**
  * Candidates are RT-DETR, D-FINE-S with the new labels (D95), D-FINE-S and D-FINE-M with carried hats (D96), and RT-DETR joined with one of these three. The pair with the older D-FINE-S of D94 has the highest mean so far, but it was never on the list: it stays a reference.
  * Every number is taken with halves (D98) and after the jacket rule, as the app shows the boxes.
  * Ties: of all candidates that pass both limits and lie within 0.01 of the highest mean, a single model comes before a pair, then the one with fewer weights.
  * On the holdout a comparison counts only if its 95% interval leaves out 0. Otherwise it is "not shown".
  * Carried hats do not decide the choice. What the chosen detector finds of them is reported as its own number.
* **The own CNN** is judged apart: version 2 against model D.
* **The holdout is opened once** (`analysis/final_holdout.py`, it refuses a second run) for four models: RT-DETR, the chosen one, D and version 2. Two comparisons count: chosen against RT-DETR, version 2 against D.
* **Dresden photos:** 228 photos of 4 places, people only, are used for version 2 alone. This replaces the earlier reservation of whole backgrounds: the test is now 251 photos of 4 places that are not in training. None of the 59 reserved recordings is in training.

* **Measured with the models of D94** (`outputs/pass_marks_halves.json`, `outputs/paired_halves.json`, `outputs/workers_found.json`; development sets; the halves are those of D98):

  | Detector | 43 photos, mAP50 | Plant cameras, people AP50 | SH17, mAP50 | Unmatched hats at 12 of 19 | Workers missed of 398, at 50 false boxes |
  |---|---|---|---|---|---|
  | RT-DETR, whole photo | 0.786 | 0.889 | 0.668 | 17 | 65 |
  | RT-DETR, halves | 0.803 | 0.924 | 0.654 | 18 | 48 |
  | D-FINE-S, halves | 0.807 | 0.910 | 0.719 | 10 | 53 |
  | Both joined, halves | 0.825 | 0.936 | 0.739 | 11 | 37 |
  | D-FINE-S with the new labels (D95), halves | 0.808 | 0.931 | 0.713 | 8 | 49 |
  | RT-DETR joined with it, halves | 0.830 | 0.947 | 0.700 | 14 | 33 |

  The first joined pair against RT-DETR on whole photos: +0.036 (95% interval 0.016 to 0.059) on the 43 photos, +0.048 (0.031 to 0.069) on the plant cameras, +0.071 (0.000 to 0.138) on SH17, the last one at the edge.

* **Jackets that pass at 50 of 71 vests, with halves** (`outputs/look_alikes_halves.json`; the limit is 4 of 32): RT-DETR 3, D-FINE-S with the new labels 5, joined with RT-DETR 1; the older pair 3. So D-FINE-S with the new labels is out as a single model, by one jacket, and stays a candidate as part of a pair. The limit is not moved.

* **Choice, written before the holdout is opened: RT-DETR joined with D-FINE-S trained on the new labels, both with halves.**

  | Candidate, with halves | 43 photos | Plant cameras | SH17 | Mean | Unmatched hats (limit 17) | Jackets (limit 4 of 32) | Carried hats of 41 |
  |---|---|---|---|---|---|---|---|
  | RT-DETR | 0.803 | 0.924 | 0.654 | 0.794 | 18, out | 3 | 2 |
  | D-FINE-S, new labels | 0.808 | 0.931 | 0.713 | 0.817 | 8 | 5, out | 1 |
  | D-FINE-S, carried hats | 0.789 | 0.923 | 0.703 | 0.805 | 7 | 3 | 32 |
  | D-FINE-M, carried hats | 0.776 | 0.951 | 0.691 | 0.806 | 8 | 4 | 36 |
  | **RT-DETR + D-FINE-S, new labels** | 0.830 | 0.947 | 0.700 | **0.826** | 14 | 1 | 1 |
  | RT-DETR + D-FINE-S, carried hats | 0.824 | 0.942 | 0.691 | 0.819 | 16 | 1 | 12 |
  | RT-DETR + D-FINE-M, carried hats | 0.814 | 0.957 | 0.722 | 0.831 | 13 | 2 | 12 |

  The pair with D-FINE-M has the highest mean, but by only 0.005. Within 0.01 the pair with fewer weights is taken (30M against 39M). Whatever the jacket count of the other candidates is, the result of the rule stays the same.
* **Added before the holdout is opened:** the pair also gets rid of double boxes, RT-DETR on whole photos does not. CHV photos are close-ups, where this alone gave +0.010 of +0.014 (D98). So RT-DETR with one box per object is reported beside the two comparisons. It decides nothing. Also known before: the holdout has no class for jackets, so every jacket that is labelled as a vest there costs the chosen pair and version 2, but not RT-DETR and model D. The number after the jacket rule stays the one that counts.
* **What this choice does not have:** it finds 1 of the 41 carried hats at its cut-off of D96 and none of the 14 independent ones at the cut-off of the app, where the models trained with carried hats find 26 and 31, and 7 and 8 (whole photos, own cut-offs). For the check of a worker this changes little, because a carried helmet never counts as worn. It is an open wish, not a solved failure of the app.

### D98. A photo is looked at whole and in two enlarged halves
* **Why:** on plant cameras most missed workers are small: 149 of the 398 workers are under 15% of the photo's height, and the network sees every photo at 640 px.
* **How** (`analysis/halves.py`): the detector runs on the whole photo and on two halves that overlap by a fifth. Boxes that the cut goes through are dropped, and of two boxes on one object the surer one stays. One setting, tried once. No training. It takes three passes instead of one.
* **Result for RT-DETR:** people AP50 on the plant cameras 0.924 instead of 0.889 (+0.035, 95% interval 0.022 to 0.051); mAP50 on the 43 photos 0.803 instead of 0.789 (+0.014, 0.005 to 0.025). At 100 false boxes on the 300 plant photos 365 of 398 workers are found instead of 343: 33 missed instead of 55 (`outputs/workers_found.json`).
* **Decision:** every candidate of D97 is scored this way. The app uses it for uploaded photos, where accuracy comes before speed. On the holdout RT-DETR on whole photos stays the reference.
* **What part of it is the halves?** Removing double boxes alone, without the halves, gives +0.005 on the plant cameras and finds no more workers (343). So there the gain comes from the halves. On the 43 photos it gives +0.010 of the +0.014: there the halves add almost nothing (`outputs/halves_rtdetr.json`).
* **Where it does not help:** on the 300 SH17 photos, mostly people close to the camera, 0.654 against 0.668 (-0.014, -0.045 to 0.008), and 18 unmatched hats instead of 17 at 12 of 19 hats. By the rule of D97 RT-DETR with halves is therefore out as a single model, by one hat. The limit is not moved.
* **Checked on places that were not used for this choice** (251 Dresden photos, 4 places, RT-DETR, people AP50): 0.938 with halves, 0.919 whole, 0.924 whole with one box per object. Halves minus whole: 0.000 to +0.036 for all people, -0.018 to +0.186 for people under 15% of the photo's height. The same direction as on the plant cameras, but not shown there: only 66 small people in 12 recordings. At a score of 0.5 recall rises from 0.851 to 0.905 and precision falls from 0.932 to 0.910, so the cut-offs must be chosen on the joined boxes.
* **Limit:** the plant photos come from few cameras, so the interval is too narrow. Both sets are development sets.

### D99. The cut-offs of the photo detector follow the cost of a mistake
* **Why:** a missed violation is worse than a false alert. A person who is not found hides a violation, and so does a hat or vest that is not there. A hat that is not found gives a false alert.
* **Rule** (`analysis/photo_cutoffs.py`), before the model is chosen: the 43 photos, the plant cameras (people only) and the SH17 photos are counted together. For people the cut-off with the highest F2 (finding counts twice as much), for hats and vests the highest F1. Near ties (0.005) go to the side that hides fewer violations.
* **Changed once, after a look at RT-DETR's boxes:** the first rule took F0.5 for hats and vests, as the mean over the sets. It gave 0.80 for vests, where 55% of the real vests are lost: an app that warns about every second worker with a vest is switched off. Nine vests of SH17 also counted as much as 60 of the 43 photos.
* **Values for the chosen pair** (`outputs/photo_cutoffs_study.json`): person 0.45 (recall 0.905, precision 0.825), hard hat 0.60 (0.676, 0.883), vest 0.65 (0.710, 0.831). About one hat in three is not found on these photos, so false alerts stay common.
* **In the app:** `demo.py --photo-model <RT-DETR folder> <D-FINE-S folder>` uses the pair for the careful check of an uploaded photo, about 5 s on this laptop against 0.4 s for the fast check. The camera and the fast check stay with model D.
* **Limit:** all three sets are development sets, with 145 hats and 69 vests. The study writes no configuration; `config/photo_cutoffs.json` is edited by hand.
* **Open:** a third answer, "please check", for hats and vests with a middle score.

### D100. Version 2 of the own CNN: pretrained on COCO by this project
* **What:** `detector_v2.py`, 12.5M weights (model D has 2.6M), trained from random weights on the 118,000 photos of COCO (`pretrain_v2.py`), then on the PPE photos (`finetune_v2.py`). It starts from no weights of others. Pretrained models did help with its training labels: they chose the crops of D95 and checked the boxes of the Dresden photos.
* **COCO validation, 80 classes:**

  | | GPU time (2 x T4) | AP | People AP50 |
  |---|---|---|---|
  | First part | 1.4 h | 0.109 | 0.543 |
  | Second part, from the weights of the first | 2.3 h | 0.209 | 0.638 |

* **What went wrong:** the first part should have lasted 3.5 h. The length was planned from the speed of the first steps, when the photos still came from the slow input drive. The schedule now follows the clock.
* **Mark set before the second part ended:** under 0.60 for people it is only an experiment. It passes with 0.638. For comparison: YOLOX-S (9.0M weights, 640 px, also from random weights; arXiv 2107.08430 and its model list) reports an AP of 0.405. Version 2 saw COCO about 16 times (4.8 and 11.3 epochs) at 384 px and is about half as good: a short pretraining, not a finished one.
* **Fine-tune:** the photos of D96 and 228 Dresden photos, 0.88 h on two GPUs (26.6 epochs) at 640 px, the size it is used at. Model D uses 512 px. Fixed before: it counts as better only if it beats model D on the 43 photos and on the plant cameras.
* **Result: better on every set** (`outputs/pass_marks_v2.json`, `outputs/paired_v2.json`, `outputs/workers_found_v2.json`, `outputs/look_alikes_v2.json`):

  | Development sets | Model D | Version 2 | Difference, 95% interval |
  |---|---|---|---|
  | 43 photos, mAP50 | 0.514 | 0.708 | +0.194 (0.120 to 0.258) |
  | Plant cameras, people AP50 | 0.491 | 0.808 | +0.317 (0.264 to 0.363) |
  | SH17, mAP50 | 0.402 | 0.614 | +0.212 (0.081 to 0.321) |
  | Workers missed of 398, at 100 false boxes | 219 | 93 | |
  | Unmatched hats when 12 of 19 are found | 116 | 15 | |

  On 251 Dresden photos of 4 places that are in no training set: people AP50 0.848 against 0.659. Version 2 was trained with 228 photos of other places of the same city, model D was not.
* **What made the difference is not known:** size, COCO pretraining, corrected labels, more photos and partly labelled photos all changed at once.
* **Still weaker than the pretrained detectors:** RT-DETR has 0.786, 0.889 and 0.668 on the first three rows.
* **Carried hats:** 6 of the 41 at its cut-off of D96 (0.447), and 4 of the 14 independent ones. The older D-FINE-S finds 0 and 1.
* **Confirmed on the holdout:** 0.853 against 0.705 (D101).
* **File:** `models/ppe_cnn_v2.pt` (sha256 starts with 90bc6f850c80), not in the repository. The app still runs model D for the camera: version 2 has no cut-offs, no ONNX file and no speed test yet.

### D101. The final test, run once on 2026-12-24
* **What:** the 122 closed CHV photos (95 scenes, 1,016 labelled objects), opened once with `analysis/final_holdout.py`, after the choice of D97 was written down. The result stands as it is (`outputs/final_holdout.json`). None of the 122 is in any training list, old or new.

  | mAP50 | All | Person | Hard hat | Vest |
  |---|---|---|---|---|
  | Model D (own CNN, version 1) | 0.705 | 0.631 | 0.768 | 0.717 |
  | **Own CNN, version 2** | **0.853** | 0.879 | 0.886 | 0.794 |
  | RT-DETR, whole photo (reference) | 0.896 | 0.908 | 0.939 | 0.841 |
  | **Chosen pair with halves** | **0.913** | 0.940 | 0.946 | 0.852 |
  | *Reported only:* RT-DETR, one box per object | 0.899 | 0.914 | 0.938 | 0.845 |
  | *Reported only:* RT-DETR with halves | 0.892 | 0.903 | 0.936 | 0.838 |
  | *Reported only:* D-FINE-S, new labels, with halves | 0.901 | 0.934 | 0.945 | 0.824 |

* **The two comparisons that count, both confirmed:**
  * Version 2 against model D: +0.148 (95% interval 0.099 to 0.201).
  * Chosen pair against RT-DETR: +0.017 (0.002 to 0.031). The gain is small and the interval almost touches 0.
* **What is not shown:** that the second detector is the reason. Against RT-DETR with double boxes removed the pair gains +0.014 (-0.002 to 0.028; computed afterwards from the saved boxes, `outputs/final_holdout_control.json`). On the development sets the pair was much better on plant cameras, a kind of photo this test does not have.
* **Halves do not help here:** RT-DETR 0.892 with halves, 0.896 without. The same as on SH17: they help with small, distant workers, not with close-ups.
* **Limit:** CHV is also a training source. The photos have no scene in common with the training photos as far as found, but they are the same kind of photos. This is not a test of a new site, and one photo shoot (`chv_test_00042`) was in the training of RT-DETR and model D.
* **The holdout is used up.** Any later model needs new closed photos for a final claim.

### D102. A hi-vis jacket is its own answer in the app
* **Why:** in cold countries many workers wear a hi-vis jacket with sleeves instead of a vest. It is safety clothing, so "vest not seen" would be a false alert. A jacket is still not a vest.
* **What:** hi-vis clothing now has two kinds, vest and hi-vis jacket. A worker with a jacket and no vest gets "Hi-vis jacket, please check". Some sites accept it and others do not.
* **Only for the careful photo check:** the camera's model does not know jackets.
* **How well it works** (chosen pair with halves, 32 hi-vis jackets, 71 vests and 13 other garments of SH17 validation, sorted by image models; cut-off 0.40 chosen on them): 12 of 32 jackets are named jacket, 19 get no name and 1 is called a vest. 6 of 71 real vests are called a jacket. None of the 13 other garments is. So most jackets still end in "vest not seen".
* **Labels checked by a person:** see D103. In the first two rounds of questions one button covered hi-vis and normal jackets; those 39 answers were asked again.

### D103. Hi-vis clothing and uniforms: one strict rule, checked by a person
* **Rule:** a hi-vis jacket (also a shirt, overall or bodysuit with sleeves) needs neon cloth **and** reflective strips. A plain red or orange uniform is not hi-vis, and neither is a dark or blue one with strips. The numbers of D102 were made with the older, looser rule (strips or neon).
* **Labels:** a person answered 655 questions about training photos and 62 about test photos. An answer replaces every earlier verdict (`data/label_answers.json`, `analysis/apply_answers.py`). The new labels (`data_v6`): 327 jackets instead of 285, 4,796 vests instead of 4,622, 247 changed photos; validation photos stay as they are. No answer contradicts a label that is taught; 65 of the 470 answers about clothes lie in photos where something else is still in doubt, so they do not teach.
* **Found on the way:** of 65 boxes without a label that the detector called a jacket, 34 were a real vest or jacket. Training had taught that they are nothing.
* **One change against an answer:** of 15 unlabelled hats answered "worn", 7 are motorcycle, police or firefighter helmets. By the written rule (D84) they are no hard hats. 3 more cannot be told.
* **Weak point of the test:** its 32 jackets and 71 vests were sorted by image models, it has few uniforms, and 13 of the 32 jackets and 40 of the 71 vests come from the same photo series as training photos (photo numbers within 60). Jackets and other clothes of the test are now judged by a person, and 17 clothes from separate series are added, chosen by SH17's own labels and by colour, not by a detector.
* **The test as judged by a person** (`data/test_clothes.json`): of the 32 old "jackets" 17 are hi-vis, 12 are uniforms, 2 vests and 1 normal; 3 more jackets were found. So it has 20 hi-vis jackets and 37 uniforms or other clothes. With 20 jackets only a large gain can be seen.
* **Plain uniforms:** the 300 plant photos (never trained on) show workers in plain uniforms. Every jacket box there counts as false for every model, without a look at it, so that no model is judged more kindly.
* **Next training, decided before it runs** (D-FINE-S, recipe of D95; the control is the model with the new labels of D95):
  * A: the corrected labels, nothing else changed. B: the same, and the 287 photos with jackets or judged uniforms are drawn more often: 15% of all draws instead of 6% (`experiments/clothes.py`).
  * Each model uses its lowest jacket cut-off that gives no more false jackets (test clothes and plant photos together) than the control at 0.40.
  * It is better if it names at least 6 more test jackets (gained minus lost), lets no more jackets pass as vests where both find 48 of the 71 vests, and mAP50 on the 43 photos falls by no more than 0.02.
  * **The control, measured before the training** (`outputs/clothes_test.json`): at 0.40 it names 4 of the 20 jackets, and calls 5 of the 37 other clothes a jacket. On the 300 plant photos it draws no jacket. Where it finds 48 of 71 vests, 3 of the 20 jackets and 5 of the 37 other clothes pass as vests. So a new model must name at least 10 of the 20, with at most 5 false jackets.
  * If both pass, A is taken, unless B names at least 3 more of the 20 jackets than A. If one passes, that one. Two models are two chances to pass, so a pass by B alone is reported as the weaker finding.
  * Fewer than 6 is "not shown". The final test of D101 is used up, so a success is a development result.
* **Result: not shown** (`outputs/clothes_test.json`, `outputs/paired_clothes.json`):
  * **A** names 7 of the 20 jackets instead of 4 (3 gained, 0 lost, p = 0.25); 10 were needed. Its cut-off is 0.316, with 4 of 37 other clothes and 1 plant box wrong. At 48 of 71 vests 1 jacket passes as a vest instead of 3. mAP50 on the 43 photos: 0.777 against 0.794 (-0.017, 95% interval -0.043 to 0.003), within the limit after the jacket rule; before that rule it is -0.020.
  * **B** loses 0.025 on the 43 photos (0.770, -0.055 to 0.001), more than the 0.02 allowed. So it is out. It names 5 of 20 jackets (3 gained, 2 lost), with 5 of 37 other clothes and 0 plant boxes wrong.
  * **How noisy the test is:** the model with pasted hats (D96), a change that has nothing to do with jackets, names 2 of 20 instead of 4.
  * 8 of the 20 jackets have no jacket score above 0.05 in either model, so other cut-offs do not find them.
  * **Seen afterwards, not a result:** at 48 and 50 vests found, 2 instead of 8 of the 57 wrong garments pass as vests (p = 0.03), at 53 and 57 vests 5 instead of 8, so for A it depends on the setting. For B it is 0 of 57 at every setting from 43 to 57 vests. A hint for a new test with new photos, no reason to change the rule.
  * **Decision:** the app keeps its models. No more trainings are judged on these 20 jackets, which come from only 13 photos.

---

## What this record does not cover

* **Why numbers like 0.7, 0.4, 0.25, 0.35, 5 bits, 12 per photographer** were chosen: they were starting values, not tuned (D6, D11, D17, D40).
* **No ablations** (D30, D38, D39, D42). I know why I chose these, not what each one is worth.
* **Single runs.** Differences near 0.01 are noise.

### D104. The public demo uses version 2 of my own CNN
* **Before:** the Streamlit app used the model of round 1. Now it uses version 2 (`app/ppe_cnn_v2.pt`, 25 MB): 0.853 on the final test against 0.705 for model D. The two pretrained models score higher (0.913) but stay in the local app: the demo shows the model I built, and a small free server has little memory.
* **One pass at 640 px** (`own_detector.py`), the same boxes as the evaluated path (`tests/test_own_detector.py`). 0.6 to 0.9 seconds per sample photo on a laptop. Not measured on the server.
* **Cut-offs:** person 0.25, hard hat 0.35, vest 0.25, by the rule of D99 on the same three development sets (`outputs/v2_cutoffs_study.json`). There it finds 79% of the people, 74% of the hats and 65% of the vests; 65%, 74% and 62% of its boxes are right.
* **No hi-vis jackets in the demo:** from a cut-off of 0.40 up it names 0 of the 20 test jackets and calls 8 of the 37 other clothes a jacket. At every lower cut-off it is also wrong more often than right.
* **A known mistake stays visible:** on one sample it takes red braces for a vest (0.34). The cut-offs were not changed for a sample photo. The page says it, and "Only when sure" removes it.
* **Licence:** the weights are for non-commercial use, because of the training data (`app/CREDITS.md`).
* **Slow first answer of the data helper:** more than 4 minutes on a busy laptop. Streamlit's file watcher opened every module of the text-search library; it is off now (`.streamlit/config.toml`). The largest upload is 15 MB instead of 200 MB.

### D105. Why version 2 is stuck: it does not carry over to new photos (CPU only, 2026-12-25)
* **Question:** an outside review named box positions, labels and repeated scenes as the causes. All its counts were computed again from the saved boxes and the raw outputs of the network, and they are right.
* **Main finding** (`outputs/decode_options.json`, `outputs/where_lost.json`): on photos it was trained on, version 2 scores 96.8 (CHV) and 94.6 (Atharion). On new ones it scores 85.3 and 70.8. Boxes get looser as well (middle IoU 0.85 against 0.78, 0.83 against 0.72). No systematic shift, and every checked label fits its photo (not checked: 228 Dresden photos and the collages), so no geometry bug was found.
* **45 more photos** that were never scored before (`outputs/unused_photos.json`): 72.7 (95% interval 65 to 81). Correction (D106): two of them are copies of one of the 43, three more are altered.
* **People in SH17 show no gap** (86.8 trained, 88.9 new). SH17 has 4,445 scenes and 12 views per photo; Atharion 200 scenes and 87 views. A hint that variety matters, no proof.
* **The 43 photos hold altered pictures** (`outputs/altered_photos.json`): one collage and five mirrored at the edges. Two of them hold 37 of 73 lost objects. Without the six: version 2 77.5, RT-DETR 84.9, the pair 88.0. Chosen after the scores were known, so 70.8, 78.9 and 83.0 stay the numbers on record. The order of the models does not change.
* **Two habits for vests** (`outputs/double_labels.json`): on 86 photos labelled by two teams they agree on 73% of the vests at IoU 0.5. HF-PPE boxes the cloth, Atharion the upper body with arms.
* **Weight of the collages:** the "carried" pictures are 10% of the draws, but 37% of the people boxes and 39% of the hat boxes.
* **Perfect boxes** (`outputs/better_boxes.json`) would give 77.9 on the 43 photos and 91.8 on the final test.
* **Free changes** (other limits for double boxes, averaged boxes) give nothing that holds on all sets.
* **Fault in the scorer:** boxes on the 15 "don't know" garments of SH17 count as false alarms. Without that, vests there are 48.2 instead of 41.6. Old numbers stay, all models were scored the same way.
* **Goal of 90 on new sites:** no model of this project shows it. The pair has 88.0 (83 to 93) on the 37 photos that were not altered.
* **Next, without a GPU:** one development set from the 43 and 45 photos, one rule for vests, source scenes for the collages, a new closed test. Then, one change at a time and only after a yes: a second seed, stronger picture changes, longer COCO pretraining.

### D106. One development set with judged vests, and what holds version 2 back (CPU only, 2026-12-25)
* **Decision:** the 43 and the 45 clean Atharion photos become one development set (`analysis/check_set.py`, `data/check_set_answers.json`): 86 photos, 81 scenes. Two copies are out, 9 altered pictures are marked. A person judged all 155 labelled vests and 30 more people by the written rule, without seeing a model's box. Unclear places count neither for nor against a model.
* **Result:** 119 of the 155 vest labels are right. Version 2 on the 77 photos that are not altered: people 75.6, hats 82.7, vests 78.1, mean 78.8 (all 86: 75.4). Vests were 65.5 on the 86 with the old labels: 12 points were faults of the test. 78.8 is the new baseline and is not compared with 70.8.
* **Tests that change one thing** (`outputs/why_weak.json`; predictions were written before the runs):
  * Missed people shown at their usual size pass in 20%, in a mirror image 9%. Below the 15 points fixed before, so size is not shown to be the cause.
  * With grey surroundings 43% of the missed people pass, but also 47% of the false boxes. No use.
  * Trained photos keep 93 to 95 (of 97, CHV) when blurred or with other contrast. So stronger changes of that kind are no first choice.
  * People pasted into another photo are still found, known ones (96%) and new ones (93%). It does not depend on their scene.
* **RT-DETR on the same photos:** equal on trained ones (96.3 and 93.6 against 96.6 and 94.5), better on new ones. Version 2 drops by 11 to 13 points, RT-DETR by 7 to 8. This points to pretraining and variety, it is no proof (the designs differ too). Correction (2026-12-28, one scoring for all, 36 unaltered Atharion photos with judged labels): the extra drop of version 2 is 4.5 points on CHV (95% interval -0.9 to 10.0) and 5.3 on Atharion (-0.5 to 11.8). Neither excludes chance, so pretraining is only a hypothesis. Its own drop of 10 to 12 points stays.
* **People covered by others** (`outputs/covered_people.json`, `outputs/covered_compare.json`): half covered ones are missed even on trained photos (61% found, free ones 96%). On new photos 48%. RT-DETR finds 51%, version 2 42%, at equal false boxes on three sets. A real limit, but 13% of the misses.
* **Order of the next training runs, each only after a yes:** a second seed of the same recipe, the same recipe with new varied photos (D107), longer COCO pretraining. A run counts when it gains 3 points on the 77 photos and loses no more than 1 on any other set.

* **New mark, fixed before any run (2026-12-28; replaces "3 points on the 77 and no more than 1 lost on any other set"):**
  * Why: on SH17 the mean over three kinds stands on 19 hats and 9 vests. It falls by more than 1 point in 21 to 34% of the cases by the choice of photos alone. Measured with saved boxes of retrained D-FINE-S pairs, whole scenes resampled.
  * Photo luck on the 77 is small for two similar models (standard deviation 0.8 to 1.0), so +3 is more than that. Luck between two trainings of the same recipe has never been measured. If it is 2 points, a run without any real gain would reach +3 in about 16% of the cases.
  * First the second seed of the old recipe and one run with the new photos, same number of updates. Below +1 the idea stops there.
  * Else a second run with the new photos. It counts when the mean of the two new runs is at least 3 points above the mean of the two old ones on the 77, and both new runs beat both old ones. The 95% interval of that mean difference (whole scenes resampled, the same ones for all runs) must also lie above 0.
  * Why the interval too: 0.8 to 1.0 was measured on D-FINE-S pairs, not on this model. Between RT-DETR and version 2, two quite different designs, it is 2.6 on the 77. Two runs of version 2 probably lie between. At 1.0 the interval changes nothing, at 2.6 it asks for a gain of about 5.
  * Guards: people on SH17 and people on the plant cameras lose no more than 1 point (plant: unless the 95% interval of the difference reaches 0). Hats and vests on SH17 are reported and decide nothing.
  * Price: a real gain of exactly 3 points passes only about half the time.
  * Before the first run: `finetune_v2.py` always uses seed 42 and stops by the clock. It needs a seed option and a fixed number of steps. The old run made 8,360 steps (its log), so all others get 8,360 too. The old one stays usable as the first of the two old runs; its learning rate followed the clock, which is a small difference and is stated with the result.

### D107. New varied photos from a collection we own (rule fixed before any answer, 2026-12-25)
* **Found:** Roboflow "Hard Hats" (CC BY 4.0) holds 14,231 different photos with 1 to 12 helmets. It was set aside because its helmet boxes hold the whole head. Its photos show what training lacks: tunnels, power lines, steelworks, rescue teams, night.
* **Decision:** use the photos, not the boxes. The photo pair (RT-DETR and D-FINE) draws boxes for people, hats, vests and hi-vis jackets; the old labels only check that the same helmets were found (`analysis/new_sites.py`).
* **Left out:** pictures mirrored by their makers, photos like any test photo (similarity 0.5 or more), like a training photo or like each other (0.6). Of 700 drawn ones 303 are left.
* **Check:** a person judges a random 150, also those that the rule does not trust.
* **Rule per kind:** no doubtful box of that kind (score between 0.2 and the cut-off of the app); hats: the same number and places as in the collection; people: one on every labelled helmet.
* **Use without a look at each photo** only for a kind with at least 95% right photos among the trusted ones and a lower 95% limit of at least 90%. Otherwise that kind is "not labelled" in the photo.
* **No training yet.** A new run needs a yes.
* **Change before any answer (2026-12-28):** the rule per photo rejected a photo for one doubtful garment. Of the first 150 photos 28 show a sure vest and 16 a sure jacket, only 8 passed, 57 of the 65 passed ones show no garment at all. Now a doubtful place becomes a "don't know" area of that kind and the photo stays.
* **Second check for garments:** 120 single ones from all 303 photos, at most one per group and photo (53 sure vests, 32 sure jackets, 35 doubtful), judged without seeing the models' opinion and never mixed with the random 150. Missing garments are counted on the random 150. A kind of box is used when the lower 95% limit of right ones is at least 90% (vests: 52 of 53). Jackets cannot reach that with 32, so they stay "don't know" in this round.
* **Cost:** about 1.7 seconds per photo on the laptop, so the rest needs no upload.
* **Result (2026-12-28, `outputs/new_sites.json`):** the review ended after 67 of the 150 random photos; the 120 single garments were not judged. 41 photos are right in everything. Where the rule trusts a kind: people 33 of 36, hats 33 of 34, no garment missed 26 of 30. Lower 95% limits 78, 85 and 70: **no kind passes the mark of 90.**
* **Reading, not a measurement:** "several kinds wrong" was counted against every kind. Seen again by eye, only one of the 8 photos that failed has a fault in a trusted kind: one man with two boxes. Counted like that it is 35 of 36, 34 of 34 and 30 of 30, with lower limits 85.8, 89.8 and 88.6. Also under 90, because the sample is small. The mark stays.
* **Consequence:** these labels are not accepted as checked labels. They may only be used in a marked pilot run, judged on the hand-checked development set. In it people and hats count where the rule trusts them, every possible vest or jacket is a "don't know" area, and a person box that shares its only hat with another person box is "don't know" too.

### D108. Checking the automatic labels without a reviewer, and labelling on a GPU (2026-12-28)
* **Why:** both detectors of the pair learned from the same photos, so they can share a mistake. Their agreement is no independent proof.
* **Control test:** the same steps on photos that people labelled and nothing was trained on: 77 of the development set and the used-up CHV test (`analysis/label_control.py`, `outputs/label_control.json`). It counts right boxes, and labelled objects without a box and without a "don't know" area. Nothing is tuned on it.
* **Result, raw** (share of right boxes / labelled objects missed): development set people 81% / 9%, hats 96% / 10%, vests 85% / 11%; CHV people 88% / 5%, hats 96% / 4%, vests 90% / 7%. The hats hold on both sets.
* **Person boxes without a human label:** 32 of them were drawn at random and looked at. About 3 are bad (a wheel, one box around two people, one much too wide), the others show real people that the labels miss. So the raw share of right person boxes is too low. The look was not blind.
* **This also touches the scores of all models:** a found person without a label counts as a false box. The person score on the development set is therefore too low for every model.
* **GPU:** the photos that are not mirrored go to one private Kaggle dataset (source CC BY 4.0). One private run draws the boxes and makes the features for the look-alike search. No training. The boxes of the 303 photos that the laptop already did are compared before the rest is used.
* **Copies of test photos (measured with a second, different method):** a picture fingerprint (dHash, 10 of 64 bits) finds 448 pairs between the 9,465 photos and all test sets, many of them true copies, mostly of CHV. Of the first 700 photos 20 are in that list. The look-alike filter had removed all 20. **Gate:** no photo of the full set is used unless the filter, checked against the whole list, leaves none of the confirmed copies.
* **Copies, final list:** 255 pairs, 251 new photos, 118 test photos (136 pairs with the CHV test, 115 with the Atharion test, 4 with the validation photos). `analysis/new_sites.py compare_all` stops if one of the 251 is left. The list is a lower bound: a fingerprint cannot find crops or other pictures of the same scene.
* **Blind second look at the person boxes** (an image model, not a person, so only a hint; it knew the "3 of 32" above): of 60 boxes with a human label it called 59 good and 1 unclear. Of 96 without a label 81 are good, 9 wrong, 3 loose, 3 unclear. So most of these "false" boxes are real people without a label.
* **The same look at the 83 random photos that no person answered** (right photos where the rule trusts the kind): people 39 of 44, hats 44 of 47, vests and jackets 35 of 35, but 29 of these 35 photos show no garment and only 6 have a vest box. So it says that few garments are missed there; whether a trusted garment box is right is still not measured (6 of 6). Where it does not trust them: 13 of 39, 11 of 36, 29 of 48. For people and hats the rule separates good from bad labels, but this look does not replace the check by a person and changes no mark.
* **Hi-vis jacket boxes are mostly wrong on these photos:** in the 83 photos 9 of 10 are wrong. All 45 of the 303 photos, looked at once by eye with the strict rule and not blind: 9 right, 27 wrong, 9 unclear. Many wrong ones are not even neon: blue, purple, green, white or camouflage clothes. The earlier test (5 of 37 other clothes, no box on 300 plant photos) did not show this, because its photos are less varied.
* **Consequences:** jackets stay "don't know" in the pilot run. The careful photo check of the app has the same models and cut-off, so it can say "Hi-vis jacket, please check" for a worker in a blue shirt, where "vest not seen" would be right. Open: a fix for the app.

### D109. The app: no "hi-vis jacket" on clothes that are not neon (2026-12-28)
* **Why:** D108 found that most jacket boxes on varied photos are wrong, many on blue, purple, green or camouflage clothes. The app then says "Hi-vis jacket, please check" where "vest not seen" is right. By the rule of D103 a hi-vis jacket needs neon cloth, and that can be checked in the pixels.
* **Rule:** a jacket box counts only if at least 10% of its middle part is orange, red, yellow or lime (OpenCV hue up to 55 or from 170, saturation and brightness at least 90 of 255). Otherwise it is dropped before it can hide a vest box. Red stays allowed, because fluorescent red exists.
* **Chosen on** 138 jackets and 162 other clothes of training photos that a person judged. No test photo was read.
* **Pass mark, fixed before the test:** of the 20 test jackets at least 19 pass the colour rule and none that the app names today is lost; of the 45 new boxes none of the 9 right ones is dropped and at least 15 of the 27 wrong ones are. The second part is weak evidence: these boxes led to the idea.
* **What it cannot do:** plain orange or red uniforms without strips are still called a jacket. The strips are not checked.
* **First version: failed.** It kept 17 of the 20 test jackets and dropped 1 of the 9 right new boxes and 12 of the 27 wrong ones. Two lost jackets are in a black-and-white photo, one is a dark blue uniform with strips (not hi-vis by the rule of D103), and the new one is a very pale yellow.
* **Second version, changed after seeing that:** yellow and lime count from saturation 50, and a photo without colours is not judged. On the training clothes it is as good as the first (130 of 138 jackets kept, 39 of 162 other clothes dropped). The test clothes and the 45 boxes are used up for this rule.
* **Its test:** the 63 sure jacket boxes on the 199 control photos of D108, judged by eye before the rule ran (31 right). It goes into the app only if none of the 31 is dropped and no test jacket that the app names today is lost.
* **Result: passed.** None of the 31 right boxes is dropped, and the app still names the same 4 of the 20 test jackets. Of the 32 other fresh boxes only 1 goes (a black jacket); most of the others are real orange or yellow vests and uniforms. On the 45 varied boxes 12 of the 27 wrong ones go and no right one.
* **So it is a small, safe gain, not a full fix.** It works only for clothes that are clearly not neon. The mark of 15 wrong ones is still not reached. On the clothes test nothing changes: 5 of 37 other clothes are still called a jacket. Plain orange and red uniforms need better labels and training.
* **In the app:** `neon()` in `photo_detector.py`, tests in `tests/test_photo_detector.py`. The person in the purple shirt no longer gets a jacket box in the running app.

### D110. The full set of new photos and the pilot list (2026-12-28, no training yet)
* **GPU labelling:** all 9,465 photos in 16 minutes. For the 303 photos that the laptop did before, all 1,561 boxes and all features are the same.
* **Copies:** 3,945 photos are out because they look like a test photo, 755 like a training photo, 1,058 like another new one. **3,707 are left.** None of the 251 known copies is among them. 54 weaker fingerprint pairs of 41 kept photos, and the 10 kept photos closest to one Atharion photo series, were looked at by eye: no copy and no shared scene.
* **List (`prepare_pilot.py`, `data_v7`):** the list of version 2 (`data_v5`, 10,873 photos) and 2,574 new photos: 1,981 teach people (3,781 boxes), 2,089 teach hats (3,720 boxes). None teaches vests or jackets. 24 random ones looked at: one doubtful person box, the rest fine.
* **Change to D107:** the training of version 2 has no "don't know" places inside a photo; it leaves out every photo that has one. So a doubtful kind is "not labelled" for the whole photo, also when two people share their only hat.
* **Share of the draws, fixed before any run:** 20% for the new photos, about their share of the list. The other shares shrink evenly, vests are therefore drawn less often.
* **Fair comparison:** `finetune_v2.py` has `--seed` and `--steps`; the learning rate follows the steps, and a run that does not reach them stops with an error. Tried with 3 steps on the laptop: the same seed gives the same weights, another seed gives others.
* **Known limits:** the rule prefers easy photos, without covered or tiny people. The labels come from the two pretrained detectors. The new photos teach no vests, so a gain of 3 points in the mean needs about 4.5 on people and hats.
* **Next, only after a yes:** two runs of 8,360 steps, about 1 GPU hour each: the old list with seed 43 and the new list with seed 43. Below +1 between them the idea stops (D106).

### D111. Two runs over night (rules fixed before any result, 2026-12-28)
* **Trial:** the old list and the new list of D110, both with seed 43 and 8,360 steps. If the new one gains at least 1 point on the 77 photos, a second run with the new photos follows by itself (seed 44). The final rule is the one of D106.
* **Longer COCO pretraining:** 8 more hours from the weights of version 2 (before 3.7 h, COCO AP 0.209), then the same two trainings with seed 43. It tests the open guess of D106 that a short pretraining holds version 2 back.
  * The pretraining counts as worth going on with if the old list gains at least 1 point over the old list of the trial, and as shown only by the rule of D106 with a second seed.
  * If the COCO AP does not rise clearly, nothing can be said about the guess.
* **Three comparisons on the same 77 photos:** new photos, longer pretraining, both together. So one of them can win by luck more easily. A winner needs its second seed, and the guards of D106 hold for all.
* **Scoring:** the script of the runs gives version 2 79.1 on the laptop, not 78.8 (small differences in how boxes are made). All runs are compared with this one script only.
* **Cost:** at most 5 and 11.5 GPU hours of the 30 of this week.

### D112. Results of the night runs: small gains, no mark reached (2026-12-28)
* **Scores on the 77 photos** (`analysis/pilot_compare.py`, `outputs/pilot_compare.json`; people / hats / vests / mean):

  | Run | People | Hats | Vests | Mean |
  |---|---|---|---|---|
  | Version 2 of 24 December, old list | 75.1 | 83.2 | 79.7 | 79.3 |
  | Old list, seed 43 | 76.0 | 82.1 | 79.5 | 79.2 |
  | New photos, seed 43 | 78.3 | 82.0 | 81.9 | 80.7 |
  | New photos, seed 44 | 77.5 | 85.3 | 79.8 | 80.9 |
  | Longer pretraining, old list, seed 43 | 76.1 | 82.1 | 82.1 | 80.1 |
  | Longer pretraining, new photos, seed 43 | 78.2 | 82.5 | 77.2 | 79.3 |

* **New photos: not passed.** +1.5 in the mean (95% interval -0.7 to 4.8); 3.0 and an interval above 0 were needed. Both new runs beat both old ones, and no guard is broken (people on SH17 -0.6, on plant photos +0.7). People gain 2.3 (-0.7 to 6.0).
* **Longer pretraining: stops by its rule.** +0.9, at least 1 was needed. The COCO AP did rise clearly, from 0.209 to 0.295 (people AP50 0.638 to 0.695). So a much better start hardly helps on the 77 photos: the short pretraining is not their main limit.
* **Seen on the side, not planned as a mark:** the longer pretraining helps people elsewhere: SH17 +3.0 (0.5 to 5.4), plant photos +2.1 (0.0 to 4.7, whole cameras drawn, so not clear of chance). The SH17 mean rises by 8.5, but that stands on 9 vests and 19 hats and proves nothing.
* **The two together do not add up** (+0.1). With the longer pretraining the new photos cost 4.9 points on vests. They teach no vests and take 20% of the draws, but without the longer pretraining no loss is seen, so the reason is open.
* **How the 77 photos are missed** (cut-off 0.3): of 251 people the new runs find 176 to 180. Of the others about half are seen in the right place but with a low score, a quarter at a poor place, a quarter not at all. So low certainty on new scenes is the largest part.
* **From a literature search (sources opened by the search, not all read again here):** 90 on new sites is unlikely soon; mixing photos while training (mixup, mosaic) and learning from the photo pair have measured gains on shifted photos. Its advice to train boxes from many cells does not apply: version 2 does that already.
* **Decision:** version 2 stays in the demo. The new photos stay the best list so far and the two runs with them are the control for the next single change.

### D113. Scores per worker, and what the 77 photos can still measure (2026-12-28)
* **Why:** the app answers "does this worker wear a hat and a vest?". mAP50 scores boxes, not answers.
* **New:** `worker_eval.py` (only numpy, `tests/test_worker_eval.py`), `data/worker_answers.json` (hat and vest of all 251 people, judged once on crops without a model's answer, not yet confirmed by a second person), `analysis/worker_scores.py` -> `outputs/worker_scores.json`.
* **Measured** (200 people judged on both items; a missed worker counts as wrong):

  | Model | mAP50 | People found | Both answers right |
  |---|---|---|---|
  | Version 2 of 24 December | 79.3 | 70.1% | 64.0% |
  | Old list, seed 43 | 79.2 | 70.1% | 66.0% |
  | New photos, seed 43 | 80.7 | 72.5% | 65.0% |
  | New photos, seed 44 | 80.9 | 71.3% | 62.5% |
  | Longer pretraining, old list | 80.1 | 71.3% | 67.5% |
  | Longer pretraining, new photos | 79.3 | 75.7% | 69.5% |
  | Photo pair, whole photos | 87.1 | 78.1% | 68.5% |

* **No winner:** the best own run gains 3.5 points in "both right" over the old list with the same seed (95% interval -2.4 to 8.8), and it was picked after a look at six runs. Two runs with the same recipe differ by 2.0 to 2.5 points.
* **At a similar number of false people the photo pair is ahead:** with its cut-offs 0.1 lower it has 55 false people instead of 36, finds 82.1% and gets 74.5% right. The own runs have 49 to 62 false people.
* **Where answers go wrong:** mostly the worker is not found. A worn item given to a neighbour is rare (at most 1 case per run and item). With perfect boxes the rules of the app reach 80%, one-to-one matching 83.5%, and 85% if a covered person with an own hat is kept. The app is not changed: with the boxes of today that gives 0.5 to 1.5 points and 1 to 4 more false people.
* **Part of the gap is the labels** (`data/check_set_doubts.json`): of the 54 boxes of the photo pair that count as false at the cut-offs of the app, 41 show a real object whose label is missing or loose (looked at once, with the box visible, so a blind check is needed). Without these faults the pair scores 90.7 instead of 87.1, the two runs with new photos 83.5 and 84.1 instead of 80.7 and 80.9. This favours the pair, because the look started from its boxes. 95 is not reached either way.
* **Labels against our own rule:** four firefighter helmets and one straw hat are labelled as hard hats on the 77 photos.
* **Hypothesis:** people without a hard hat are found less often than people with one, by every model (version 2: 63% against 78%). Only 48 such people, 12 of them in one street photo, and all intervals include 0.
* **Six own runs joined:** mAP50 83.3, 3.4 more than their average (2.3 to 4.6). Too slow for the app. It could teach one network.
* **Proposed, not started:** repaired labels as a new version, a closed test from new places, then one larger pretrained detector and one own network taught by the six runs. Everything above is exploratory, on photos used for many choices.

### D114. What the lower cut-offs of the photo pair change (2026-12-28)
* **Why:** D113 gives 68.5% at the cut-offs of the app and 74.5% with all of them 0.1 lower. Same models, same boxes, 200 workers judged on both items.
* **Counted** (`analysis/worker_scores.py` rules; false "worn" = a person without the item is said to wear it; 48 people without a hat, 104 without a vest, 108 without at least one):

  | Cut-offs | Both right | False "worn": hat | Vest | People with a false "worn" | Real hats / vests called missing | False people |
  |---|---|---|---|---|---|---|
  | App | 137 | 1 | 6 | 7 | 20 / 14 | 36 |
  | All 0.1 lower | 149 | 3 | 10 | 12 | 7 / 6 | 55 |
  | Only the hat 0.1 lower | 145 | 3 | 6 | 8 | 7 / 14 | 36 |
  | Only the vest 0.1 lower | 138 | 1 | 10 | 11 | 20 / 6 | 36 |
  | Only the person 0.1 lower | 138 | 1 | 6 | 7 | 20 / 14 | 55 |

* **Net 12:** 17 workers become right, 5 become wrong. 16 of the 17 were already found, only their hat or vest was under the cut-off. +6.0 points (95% interval 1.2 to 11.0). No tested set of cut-offs gives more than 149. With cut-offs chosen without the scored photo (by right answers minus false "worn") it is 141 with 15 false "worn". So 149 is the best case.
* **All 5 that become wrong are the dangerous kind:** before, the missing item was noticed; now the person is said to wear it.
* **The false vests:** 3 hi-vis jackets and 3 people with neither at the cut-offs of the app, 4 and 6 at the lower ones. Of all 13 false "worn" answers one comes from a neighbour's item, the others from clothes or headgear that look like it.
* **Not adopted.** A hidden violation is worse than a false alert. Two candidates, both picked on these photos and so in need of new ones: only the hat at 0.5 (145 right, 8 people with a false "worn"), and the hat at 0.5 with the vest at 0.7 (145 right, 5 people, but 17 instead of 14 real vests called missing). In D99 the hat at 0.5 and 0.6 were nearly equal (F1 0.769 and 0.766).
* **Model, cut-offs or labels?** The gain itself is only cut-offs: same models, same boxes.
  * Perfect boxes put in for one kind at a time, at the lower cut-offs (149): people 154, hats 148, vests 151, all three 160. At the cut-offs of the app (137): 140, 145, 143, all three 160. So even a perfect detector gains at most 11 workers over the lower cut-offs. The other 40 are lost to the rules of the app, workers under 80 px, covered people and the labels.
  * This does not show that a larger detector is needed. It has to be compared at the same number of false "worn" and false people, never only at fixed cut-offs.
  * The 137 and 149 use the hat and vest answers of D113, not the hat and vest boxes, so faults in those boxes do not explain the gain. The answers are one look by one reviewer. "False people 36 to 55" does depend on the labels.

### D115. Blind check of the doubtful boxes, and the corrected score again (2026-12-28)
* **How:** 108 boxes, 54 that count as false for the photo pair and 54 that match a label, mixed. A second reviewer judged them without the key. That reviewer had read my totals per class before, so the check is not fully blind.
* **Is the object there?** Of my 41 "real object" verdicts 37 are confirmed and 4 are "unclear". Of my 13 "wrong" ones 5 are confirmed, all vests; 6 people are seen as present, one person and one vest as unclear.
* **On the whole photos, by me:** 3 of those 6 are real workers without a label (my mistake), the other 3 boxes cover half a person or two people. 3 of the 4 unclear ones are hard hats with a much larger label, one green cloth stays unclear.
* **Does the box fit?** The second reviewer accepts only 8 of the 20 boxes of unlabelled people, but also only 20 of 36 people boxes that match a label. So the boxes of the photo pair must not be copied as new labels.
* **Scores with the doubtful places not counted, same rule for every model** (mAP50):

  | Which verdicts | Version 2 | New photos, seeds 43 / 44 | Six runs joined | Photo pair |
  |---|---|---|---|---|
  | Labels as they are | 79.3 | 80.7 / 80.9 | 83.3 | 87.1 |
  | Both reviewers, box fits (19) | 80.7 | 82.2 / 82.5 | 84.9 | 89.0 |
  | Both reviewers, object there (37) | 81.4 | 83.0 / 83.3 | 85.7 | 90.1 |
  | After the whole photos (43) | 82.0 | 83.5 / 84.1 | 86.2 | 90.8 |

* **Meaning:** the label faults are real and cost the photo pair about 2 to 4 points. The order of the models does not change. All doubtful places come from boxes of the photo pair, so this still favours it. A list of faults made without any model is needed before the labels are repaired.

### D116. A second blind look at who wears what (2026-12-28)
* **How:** all 251 people judged again on the same crops, without the first answers (`data/worker_answers_second_look.csv`, ids of `data_check/annotations.json`). Not a check by an independent person: both looks may share mistakes.
* **Agreement:** hats 240 of 251, vests 219 of 251. Only 4 clear clashes between worn and not worn: two life vests over orange overalls, two firefighters with helmets shaped like hard hats. The other differences are one look saying "cannot tell", mostly for vests (30).
* **Both answers right:**

  | Answers used | People | App cut-offs | All 0.1 lower | Only hat 0.1 lower | Own runs |
  |---|---|---|---|---|---|
  | First look | 200 | 68.5% | 74.5% | 72.5% | 62.5 to 69.5% |
  | Second look | 225 | 60.9% | 67.1% | 64.4% | 55.1 to 64.0% |
  | Only where both agree | 193 | 68.9% | 74.6% | 72.5% | 62.7 to 69.9% |

* **People with a false "worn", app and lower cut-offs:** 7 and 12 (first look), 11 and 17 (second), 7 and 12 (both agree).
* **Meaning:** the comparison of cut-offs holds with either look. The level does not: it moves by 7 to 8 points with who counts as "cannot tell". So one percentage is only worth something together with that rule. From now on only the people with two equal answers count, and the number left out is given.

### D117. A list of label faults made without any model: the 90 of D113 and D115 was too kind (2026-12-28)
* **How:** all 77 photos looked at whole, with the present labels and no model box (`data/check_set_missing_labels.csv`, 59 rows on 22 photos, boxes read by eye and therefore rough). 4 of the 14 "wrong hat" rows are not used: two helmets in the hand, one clear hard hat, one too small to judge. The other 10 are rescue helmets, which our rule does not count as hard hats.
* **People without a label:** 29. The list of D115 had 23, 16 are in both. 13 were missed by D115, because it started from boxes of the photo pair.
* **The models miss many of these people as well:** at the cut-offs of the apps the photo pair finds 14 of 29 (19 with an overlap of 0.4), the own runs 10 to 13.
* **mAP50 with this list:**

  | How the faults are treated | Version 2 | New photos, seeds 43 / 44 | Six runs joined | Photo pair |
  |---|---|---|---|---|
  | Labels as they are | 79.3 | 80.7 / 80.9 | 83.3 | 87.1 |
  | Faulty places not counted | 80.7 | 82.2 / 82.2 | 84.9 | 89.2 |
  | Certain missing objects added as real labels | 79.1 | 80.3 / 80.6 | 83.5 | 87.1 |

* **Correction of D113 and D115:** "not counted" forgives a wrong box but never asks for the people who were missed. With the missing objects as real labels the scores stay where they were. So the label faults do not hide a score near 90. The rough boxes may cost some points here, so the true value for the photo pair is probably between 87 and 89.
* **Unchanged:** the order of the models and the distance of 6 to 7 points between the photo pair and the best single own runs.
* **Labels are not repaired yet.** A repair needs exact boxes and goes into a new version; the present labels stay.

### D118. A closed test from new places: rules fixed before a photo is seen (2026-12-28)
* **Why:** the 77 photos were used for many choices. A claim about new places needs photos that no choice has touched.
* **Source:** Wikimedia Commons, only `/wiki/Category:` and `/wiki/File:` pages (its robots.txt closes the search and the API). Only CC BY, CC BY-SA, CC0 and public domain. Page, author and licence are kept for every photo. At most 200 photos and 500 MB.
* **Not from training:** no file of `data/manifest.csv`, no photographer of that list, no category that was used for it. After that a picture comparison with all training and check photos.
* **Diversity:** at most 2 photos per photographer and per series, at most 8% per country, at least 30 countries. Aims: a quarter not on building sites (rail, road, mine, factory, harbour, power lines), a tenth at night or indoors, a quarter with people without a hard hat or vest, a quarter with 4 or more people, some look-alikes (caps, turbans, straw hats, rescue helmets, plain orange clothes).
* **Choice by eye** from small previews, drawn at random within a category. Colour photos of people at work. No model sees a photo before the list is frozen, and a hard photo is no reason to leave it out.
* **Order:** choose, freeze the list with a checksum, label twice without model boxes, then fix the pass rule. Only after that one run per model. Whoever tunes on it ends its use as a closed test.

### D119. A second opinion on D113 to D117, and what it corrects (2026-12-28)
* **D117, a mistake in my script:** where the missing objects were added as real labels, the crowd areas were not skipped, so people found there counted as false. Right values (mAP50): photo pair **88.2** instead of 87.1, version 2 79.4, new photos 80.7 / 81.2, six runs joined 84.0. With other treatments the pair gets 87.1 to 90.9, but the two highest (89.9 and 90.9) use its own boxes and favour it; without them it is 87.1 to 89.0. Rough boxes cannot settle this: neither "87 to 89" nor "not near 90" is proven, that takes exact boxes, crowds included. The order of the models stays.
* **D114, "at most 11 workers more":** 160 of 200 is what the present label boxes reach under the present rules, not a limit for every detector. 10 of the 40 others are people removed by the double-person rule, 20 have a worn item that is not credited, 8 a false "worn", 2 are under 80 px.
* **D113, "the photo pair is ahead":** this depends on how strictly boxes must fit. At a similar number of false people and false "worn" it leads the best own run by 7.0 points at overlap 0.5 (0.6 to 13.7), but only by 2.0 at 0.3 (-4.9 to 8.9). The own runs find many of the same workers with looser boxes. Both numbers are reported from now on.
* **Held up:** 137 and 149 of 200, 17 gained, 5 lost, +6.0 points, recomputed with other code.
* **For the closed test (D118):** the settings compared are fixed now: the cut-offs of the app, and hat 0.5 with vest 0.7. The second one fails if it gains no "both right" or has more people with a false "worn".
* **The list** `data/check_set_missing_labels.csv` now has 60 rows (one person box with two rescuers was added). The scores of D119 use this version, those of D117 the one with 59.

### D120. The closed test: label rules and pass rule, fixed before the first label (2026-12-28)
* **State:** no photo of the closed test has a label, and no model has seen one. The list of photos was frozen after this (D122).
* **Sizes** count as if the longer side of a photo were 640 px, because all 77 development photos have that size. The app counts the pixels of the uploaded photo, so on a large photo it also answers for people whom this test does not judge.
* **"Cannot tell"** has a strict wording now: only when the top of the head, or more than half of the upper body, cannot be seen. In D116 this answer caused 30 of the 32 differences about vests.
* **Not counted:** people under 40 px, groups, and vests or jackets that nobody wears. Rescue and firefighter helmets stay "not a hard hat" (D84).
* **Two looks, both made with image models.** Differences that remain are "unsure" and are not counted. This must stand beside every result.
* **The pass rule of D119 was too soft.** In a simulation on the 77 photos, a setting that is truly no better passed in 33 to 40% of the cases. New rule for other cut-offs: the 95% interval of the gain in "both right" lies above 0, and the upper end of the difference in people with a false "worn" is below 2 points. A useless setting then passes in about 2%.
* **Exactly:** a found person counts at an overlap of 0.5; the result at 0.3 is shown beside it but does not decide. The interval comes from 2,000 draws of whole photographers (seed 0). "2 points" means 2% of the people without a hat or without a vest.
* **The price:** with about 150 photos a real gain of the hoped size passes in only 27 to 60% of the cases. If it does not pass, the app keeps its cut-offs, and that is not proof that they are the best.

### D121. Code tidied without changing a result (2026-12-28)
* **Once instead of twice:** the rule which boxes are shown (`photo_detector.visible`), placing a photo on the square for training and for the apps (`detector_v2.place`), and the wording of the answers on the page and on the saved sheet. The online app no longer loads the training scripts.
* **Faster:** moving the slider on the same photo does not run the detectors again. Only the boxes and a fingerprint of the last photo stay in memory, not the photo.
* **Less memory:** the online app keeps 4 unpacked photos instead of up to 32.
* **Check:** 58 saved answers of all three detectors are the same byte for byte. Old and new code also gave equal boxes, losses, gradients and training photos on random input.
* **Left alone:** the scripts of finished studies in `analysis/` and `experiments/`, although some repeat each other. They are the code behind the published numbers.

### D122. The photos of the closed test are frozen (2026-12-28)
* **161 photos** (60 MB) from 141 photographers, at most 2 of each, and 61 countries and regions; the most from one is 5.6% (Ukraine). SHA-256 of the list: `7b9ffa7fabe737d50081f0212ba0d655b32e1a1fd5a83aeb46d51e536bb1f976`, of the label rules: `cd0894f2384490e3b17b824e9213463e985ee9358c9d5ed1fadab59ea5d0187e`. The photos stay outside this repository.
* **What they show** (by eye, a photo can count more than once): not a building site 42%, night or indoors 14%, someone without a hat or a vest 91%, four or more people 39%, look-alikes 48%.
* **Copies:** compared with 56,033 photos of all training and check sets. The first check finds every shrunk or mirrored copy in a test, but only 54 of 100 copies with a cut edge. The second one, by details, finds 100 of 100 of those. No copy was found: eight pairs shared a few details, and all eight are different pictures.
* **Left out, 52 of 213 chosen photos:** 26 by a photographer of my own training photos, 11 third photos of one photographer, 6 with a shorter side under 480 px, 4 from the press office of Moscow (one of its photographers is in the training list), 2 because of the licence, 2 with dolls, 1 with an altered picture. No model was used to choose.
* **Limits:** open photos are often posed and are not site cameras. A country has about 3 photos, so nothing can be said about single countries. Some look-alikes are not strictly at work.
* **Next:** two separate looks at all photos. How well such looks place boxes is measured first on development photos, whose boxes are already checked.

### D123. Boxes for the closed test are placed by looking, with a zoomed check of each one (2026-12-28)
* **Measured** on 12 of the 77 development photos (seed 0), boxes frozen before the old labels were opened. Overlap of 0.5 or more with the old boxes: persons 88% of 32, hats 82% of 33, vests 90% of 21; medians 0.79, 0.63 and 0.75. The limits set before were 95%, 90%, 90% and medians of 0.8, so **the limits were missed**.
* **Why the way is still used:** the limits compared with old boxes that are often loose. Of the 12 worst cases the old box is clearly loose or misplaced in 9 and the new one wrong in 2, both persons in a crowd; 1 is unclear. The pictures were looked at a second time and agree. This is a judgement after the result, made before any closed photo got a label.
* **What changes:** every box is checked enlarged, above all where one person hides another. The new limit is the agreement between two separate looks at the closed photos at overlap 0.5: persons 95%, hats and vests 90%. Below that no mAP50 is reported as a result.
* **Known bias:** the models draw hats larger than these tight boxes (pair 1.10 x 1.07, own run 1.14 x 1.09), which may cost the own CNN a few points of hat AP. A second score with widened boxes is shown beside. "Both right", which decides the pass rule, uses person boxes and answers only.
* **Limits:** 12 photos, one labeller who had seen them before. Two looks that agree can still share a mistake. The old boxes of the other 65 development photos may be loose as well; not checked.

### D124. How the closed photos get their labels, fixed before the first one (2026-12-28)
* **All 161 photos get two separate looks**, by two different image models, with the same rules (D122), the same text and the same tool (SHA-256 `84b037adcfa7d8699e98f5763c488434d578f546375830271df17a0c520b615d`). Neither look sees the other, a detector's box or earlier notes about the photos.
* **Order:** both lists are frozen with a checksum, then compared, then every difference is looked at again at full size (rule 1). No detector runs on these photos before the final labels are frozen.
* **Limits (D123):** objects found in both looks with an overlap of 0.5 or more, as a share of all objects of the two lists together (matched pairs count once, unsure ones and not-counted areas are left out): persons 95%, hats and vests 90%. Measured before differences are settled. Reported beside: median overlap and the agreement of the hat and vest answers per person.
* **If a limit is missed**, the numbers are reported and mAP50 of these photos is not used as a result. The limits are not changed.

### D125. The two looks agree on hats and vests, persons just miss the limit (2026-12-28)
* **Frozen lists** (SHA-256 of the file lists): first look `da23e622482c`, second look `81820e0305ca`. Compared before any difference was settled:

| Kind | In both | Only one | Agreement | Limit | If areas of the other look count as misses | Median overlap |
|---|---|---|---|---|---|---|
| Person | 647 | 40 | **94.2%** | 95%, **missed** | 89.1% | 0.95 |
| Hard hat | 251 | 6 | 97.7% | 90%, met | 89.6% | 0.90 |
| Safety vest | 115 | 5 | 95.8% | 90%, met | 88.5% | 0.93 |
| Hi-vis jacket | 59 | 2 | 96.7% | none | 84.3% | 0.90 |

* **Consequence as fixed in D124:** mAP50 of these photos is not used as a result. The pass rule (D120) uses the answers per person: hat the same for 499 of 518 persons, vest for 503 of 518.
* 240 differences in 56 photos; a few crowds hold most of them.
* **Gaps in the rules, decided before looking at a difference:** (a) the hat box is shell and brim; lamp, mask and ear muffs count only where they lie on the shell; (b) bright red or orange overalls with strips are hi-vis jackets, as both looks had it; (c) reflective straps with a waist band are harness or sash, so nothing; (d) a neon police equipment vest that may be body armour is "unsure" and "cannot tell"; (e) a plain red sleeveless sports top or pullover is nothing; (f) legs seen again beyond a person in front belong to the box if they are clearly the same person's.

### D126. The labels of the closed test are final (2026-12-28)
* Every one of the 240 differences was looked at again, enlarged. Clear cases were kept or dropped, crowds that one look had left out became not-counted areas, everything else stays "unsure" and is not counted.
* **Counted:** 671 persons, 265 hard hats, 116 safety vests, 60 hi-vis jackets. **Unsure, not counted:** 37 persons, 16 hats, 22 vests, 8 jackets. 393 not-counted areas (those of both looks together, so many are double).
* SHA-256 of the labels: `f6a744bf5a4141a115e08405e26e71af0a10e96454ba5aa3062574077e3c8b28`, of the written decisions: `b1c57ec7e35d160cbb07bef4aeee7421ac0a8c4a5a078e6888a4644ef219ab39`. No detector has seen these photos.
* **Limits:** both looks and the settling were done with image models, not by people. In a random sample of 24 final boxes all were in place, which is too few to give an error rate. The areas of both looks together are lenient on false finds in crowds, for every system alike.

### D127. What is run on the closed test, fixed before the run (2026-12-28)
* **Systems, each run once** on the full photo as the app reads it: the photo pair (91bbad639756 + 851d2826343b, enlarged halves) and the own CNN version 2 (90bc6f850c80, 640 px), with the cut-offs of the app.
* **Two candidates for other cut-offs of the pair**, both named in D114: hat 0.5 (others unchanged), and hat 0.5 with vest 0.7. No other cut-offs are tried on these photos.
* **Decision by the pass rule of D120**, for each candidate against the app. If both pass, the one with fewer people with a false "worn" is taken. If none passes, the app stays as it is.
* **Own CNN against the pair** is a description, with its interval, not a decision.
* mAP50 is saved but not used as a result, because the person limit was missed (D125).

### D128. The closed test: the app keeps its cut-offs, and the photo pair is clearly ahead of the own CNN (2026-12-28)
* **Run once** as fixed in D127. SHA-256 of the boxes: own CNN `21158fa186a7`, photo pair `46402ee0c82e`. 453 persons are judged on both items; a missed person counts as wrong. 433 persons lack a hat or a vest.

  | Overlap 0.5 | Both right | People with a false "worn" | Worn items seen | Missing items noticed | People found, of 671 | False people |
  |---|---|---|---|---|---|---|
  | **Photo pair, cut-offs of the app** | **331, 73.1%** (67.6 to 78.7) | **42, 9.7%** (6.3 to 13.5) | 72.4% | 82.3% | 569 | 25 |
  | Pair, hat 0.5 | 325, 71.7% | 59, 13.6% | 74.9% | 79.6% | 569 | 25 |
  | Pair, hat 0.5 and vest 0.7 | 327, 72.2% | 52, 12.0% | 72.8% | 80.8% | 569 | 25 |
  | Own CNN version 2 | 273, 60.3% (55.2 to 65.9) | 71, 16.4% (11.3 to 22.2) | 67.8% | 68.4% | 493 | 81 |

* **Decision: neither candidate passes, the app stays as it is.** Difference to the app, in points: hat 0.5 "both right" -1.3 (-3.8 to 1.0), people with a false "worn" +3.9 (1.4 to 7.4); hat 0.5 with vest 0.7 -0.9 (-3.6 to 1.8) and +2.3 (-0.5 to 6.1). Both parts of the rule fail for both. The gain of 4 points on the 77 photos (D114) did not repeat. At overlap 0.3 the picture is the same.
* **Own CNN against the pair, a description:** "both right" -12.8 points (-17.9 to -7.3), people with a false "worn" +6.7 (2.2 to 11.4), 56 more false people. At overlap 0.3 -13.5 (-18.7 to -8.0), so here looser boxes do not explain the distance.
* **The weak point of the app:** about one in ten people without a hat or a vest is told to wear one (24 hats, 24 vests). These photos were chosen with many look-alikes and bare heads, so the share on a site can differ.
* **Limits:** labels by image models, open photos and no site cameras, persons just under the agreement limit (D125). mAP50 is saved with the scores but is not a result (D124).
* **These photos are used up for choosing cut-offs.** Whoever tunes on them ends their use as a closed test.

### D129. What holds the own CNN back: not light or blur, but new scenes, crowds and tiny people (2026-12-29)
* **Photo quality, judged by a person:** 60 training people, chosen for the darkest, brightest, most blurred, flattest and smallest. 48 good, 6 poor, 3 bad, 3 hidden. Nearly all dark, bright and blurred ones are easy to judge; all 3 bad ones are under 9 px wide at 640 px. **Decision: photos are not removed for light or blur. What counts is size.**
* **Where version 2 misses people** (0.25, overlap 0.5): 70 of 251 on the 77 development photos, 77 of 472 on SH17, 62 of 398 on plant photos. Small people are missed in 62 to 67% of the cases on the first two. Clear people who overlap another one by more than 30%: 28 of 57 missed, others 20 of 151.
* Of the 48 clear people missed on the development photos, 24 have a box in the right place with too low a score, 13 a bad box, 11 nothing. The photo pair finds 27 of the 48. So the network is unsure on new scenes more than it is blind.
* **Tried and dropped:** marking people by the head instead of the middle (the head is covered just as often: 54 and 55% missed); two enlarged halves for version 2 (person mAP50 73.6 against 74.1, 175 against 174 people found at 50 false boxes).
* **SH17 validation is no new scene:** 233 of its 300 test photos have a training photo within 20 picture numbers on the photo site they come from, so mostly the same photo shoot. By chance it would be about 1%. It stays a guard against losses, not a proof of progress. People found are close anyway (84% near, 82% other).
* **Limits:** small development set; causes were counted, not proven by training. D132 is the test.

### D130. A second look at every hat does not pass (2026-12-29)
* **Idea:** a small classifier looks at each shown hat again, enlarged, and removes caps, hoods and bare heads. Trained on 6,317 training crops, threshold frozen at 95% of the real hats on held-out photo shoots.
* **Test on 208 photos** of the Hard Hats collection with at least one bare head, never trained on by either system. 66 finds were judged by a person without seeing the check's opinion, the others follow the labels.

  | Check on the features of | System | Real hats kept (limit 95%) | False hats left | Higher cut-off with as many real hats |
  |---|---|---|---|---|
  | own CNN | own CNN version 2 | 435 of 480, 90.6% | 5 of 17 | 8 |
  | D-FINE | own CNN version 2 | 440 of 480, 91.7% | 5 of 17 | 8 |
  | own CNN | photo pair | 434 of 474, 91.6% | 5 of 6 | 3 |
  | D-FINE | photo pair | 443 of 474, 93.5% | 4 of 6 | 3 |

* **Decision: the apps stay as they are.** Every version loses more than 5% of the real hats. For the pair a higher cut-off does the same or better. The development photos were not looked at any more, because the rule had already failed.
* **Limits:** few false hats (17 and 6). The photos hold mostly bare heads and few caps, so look-alikes are tested less than wished.

### D131. Vests found by the photo pair may not teach unchecked (2026-12-29)
* 120 finds on the new photos, judged by a person. Rule fixed before: 59 of 60 sure vests must be right. **50 of 60 are** (5 are jackets, 5 neither). Of 30 sure jackets 12 are right, and 5 of 30 people without a find do wear something.
* **Decision:** only garments that a person has confirmed teach. 500 more are being judged, one per photo.

### D132. Training test "careful" and "mosaic", fixed before the start (2026-12-29)
* **Status: dropped before any run, see D133.** It was queued once and withdrawn before it ran.
* **Careful:** places that nobody can judge cost nothing: people under 10 px and hats and vests under 5 px after scaling, what is left of objects cut off by the edge, and "don't know" boxes. Before, these counted as background, or the whole photo was left out (228 photos).
* **Mosaic:** the same, and half of the pictures are made of four photos, except in the last 15% of the training. More people and more scenes per step.
* All else as in the controls (80.7 and 80.9). **Marks of D106:** mean gain of at least 3 points, both runs above both controls, 95% interval above 0, SH17 and plant people lose at most 1 point. A kind that gains less than 1 point with its first seed gets no second one.
* False hats of these runs and of the controls are counted only on the 100 bare-head photos of D130 that are not in the training list (108 are).
* Without the new options the training is unchanged, compared picture by picture. That covers the pictures and boxes that go in; the training step has new code only for marked places.

### D133. The next training: longer start, judged garments, more crowds; "careful" and "mosaic" are dropped (CPU only, 2026-12-29)
* **Why the plan of D132 is dropped** (12,000 pictures per kind, real loading code): the size mask of "careful" removes 1.7% of the people, all of them under 10 px, although the controls find 75% of the 12 people of 5 to 10 px on plant photos. That PPE cannot be judged does not mean that the person cannot. "Mosaic" shows more and smaller objects, but the share of crowded people stays at 15%. A paper on crowds measures 0.9 and 1.9 points AP50 less with mosaic than its strong baselines (arXiv 2211.12110, Table 1).
* **D112 is corrected in one point.** The longer COCO start was stopped by mAP50 (+0.9). Per worker it looks better, but with the new list its mAP50 is 1.5 points under the controls and its vest AP50 the lowest of all runs (77.2):

  | Run | Hat and vest both right, of 200 | People with a false "worn" | Crowded people found, of 137 | Free people found, of 535 | "Vest" on other clothes, of 75 |
  |---|---|---|---|---|---|
  | old_43 | 132 | 9 | 85 | 476 | 22 |
  | new_43 | 130 | 12 | 87 | 478 | 18 |
  | new_44 | 125 | 12 | 86 | 479 | 20 |
  | longer_old_43 | 135 | 12 | 96 | 484 | 23 |
  | longer_new_43 | 139 | 11 | 101 | 494 | 18 |

  Two runs against two: +6.0 workers (-4.0 to 15.5), on SH17 +8.5 crowded people (3.0 to 15.0) at equal false boxes. Seen after the fact, so a fresh seed decides.
* **Crowds:** on photos it was trained on, new_43 finds 73% of the crowded and 93% of the free people, longer_new_43 79 and 97%. So new scenes alone cannot close the gap.
* **Clothes:** with the rules of the app new_43 shows a vest on 47 and longer_new_43 on 43 of 185 garments that a person judged to be none.
* **500 judged garments** (`prepare_garments.py`, `data_v8`): 303 teach, 174 are held out by name, 23 unclear ones are left out. Known is only the inside of the judged box, the rest of the photo stays "don't know" for vests and jackets.
* **Averaged weights of the two controls fail** (rule written before): mAP50 79.2, both right 29 of 200, because the hat and vest outputs start from different random numbers.
* **Code:** each change has its own switch (`--ignore`, `--mosaic`, `--crowds`, `--judged`). With all of them off 150 of 150 photos give the same picture and boxes as before. A failed run ends the job.
* **Plan, waits for a review and a yes:** first one run alone, a second seed of the longer start (about 0.85 GPU hours). It passes with more than 132 of 200 workers right, at least 92 of 137 crowded people, at most 12 people with a false "worn", mAP50 of at least 80.3 and vest AP50 of at least 80.5. Only then garments x3, crowds x3 and both (about 2.6 hours). The worker numbers became the main measure after the longer runs were seen, so mAP50 stays as a floor.

### D134. Two runs over night: seven own CNN runs, and D-FINE-L twice (rules fixed before any result, 2026-12-29)
* **D133 overstated the longer start.** When every run may have at most 50 false people and 12 people with a false "worn", its gain is +4.5 workers of 200 with the new list and -1 with the old one, not +11.5. A good part was the cut-off. The gain on crowded people was measured at equal false boxes and stays.
* **Silent failures:** of 108 people who lack a hat or a vest, the photo pair never finds 19 and tells 5 "all worn". The own CNN: 25 to 29 and 5 to 7. Finding people is the larger lever.
* **Correction to D113 and D114:** the numbers per worker of the photo pair (137 of 200 right, 36 false people, 7 with a false "worn", 24 silent failures) come from whole photos. The app also looks at two enlarged halves. Measured that way on the same 77 photos: 137 right, 41 false people, 9 with a false "worn", 27 silent failures, mAP50 89.0 instead of 87.2. So the halves find more people but make no more workers right.
* **Plan of D133 replaced:** no gate in the night. Short and longer start, each with garments x3, crowds x3 and both, all with seed 44, plus the second seed of the longer start. So every effect is seen from both starts. A photo with a crowd and a judged garment gets the larger factor, not the product.
* **Photo detector:** D-FINE-L with the labels and recipe of the D-FINE-S in the app, seeds 42 and 43 side by side.
* **Signals needed, short form:** start +4 of 200 workers at equal false people and +5 of 137 crowded people; garments 6 of 75 fewer vests on other clothes; crowds +7 of 137; D-FINE-L in the pair, both seeds, at least 142 of 200 (now 137) without more false "worn" or silent failures. A signal is no adoption: that needs fresh seeds.

### D135. Night runs: a larger photo detector gives a signal, no change to the own CNN does (2026-12-29)
* **D-FINE-L instead of D-FINE-S in the photo pair passes the rule of D134 with both seeds** (77 photos, 200 workers; cut-offs chosen on the same photos, for S in the same way):

  | Pair | Both right | False people | False "worn" | Silent failures | mAP50 |
  |---|---|---|---|---|---|
  | S, whole photo | 137 | 36 | 5 | 21 | 87.2 |
  | L seed 42 / 43, whole photo | 151 / 149 | 34 / 35 | 6 / 7 | 22 / 24 | 89.3 / 89.1 |
  | S, with halves (the app) | 132 | 31 | 5 | 24 | 89.0 |
  | L seed 42 / 43, with halves | 148 / 144 | 33 / 33 | 3 / 5 | 22 / 23 | 89.9 / 90.6 |

* **How sure:** with cut-offs from one half of the photos and the score from the other, L keeps +10 to +15 workers. Drawing photos at random, three of four 95% intervals still include 0. Silent failures do not improve. SH17 people 94.4 to 95.6 / 95.7, plant people 91.4 to 93.4 / 93.5, SH17 hard hats (19 only) 62.8 to 63.9 / 60.6.
* **Checked for leaks:** no photo of the three evaluation sets is among the 8,952 training photos, by name, content or near copy. But 205 of 300 SH17 photos are within 5 picture numbers of a training photo, and SH17 has only 9 counted vests. The plant gain is measured without halves, where S already reaches 94.7 with them, so it may be smaller in the app. L also has other public start weights than S: not only the size changed.
* **Own CNN, four pairs each:** garments x3 0.5 fewer vests on other clothes (6 needed), crowds x3 5.25 more crowded people (7 needed): both fail. The longer start gives +4.25 workers and +10.25 crowded people but mAP50 -1.15 (at most -1 allowed): it fails too. Outside the rule it finds people better on SH17 (+3.3) and plant photos (+2.5), hats on the 77 photos lose 1.6. One pretrained checkpoint per start and one seed, so four pairs are not four proofs.
* **People only one detector sees:** with halves, boxes above 0.7 from one detector alone that the pair hides: 13 with S, 7 of them real missed workers; 17 and 18 with L, 10 and 11 real. A candidate for "please check", to be tested on new photos.
* **Nothing is adopted.** L needs photos that were not used for choices, the longer start needs fresh seeds.

### D136. New rules from boxes to workers, tested on saved boxes only (2026-12-29)
* **Two faults of the app:** a far worker inside the outline of a near one is deleted as a double box, and a vest near the feet or a hat at the side of the chest counts as worn, because only the centre in the zone matters.
* **New rules** (`worker_rules.py`, not used by the apps): a person box is a double only if more than 70% of the smaller box is shared **and** the overlap (IoU) is more than 0.4. Hats and vests are given out for the whole photo together, each near its usual place. Farther away than 99% of the worn items in the training labels means nobody's. Small workers keep their own item. The limits and the choice were written down before scoring.
* **Result, 77 photos with halves** (used many times, so a signal only):

  | | Both right of 200 | False people | False "worn" | Wrong all-clear | Missed, lacking PPE, of 108 |
  |---|---|---|---|---|---|
  | The app | 137 | 41 | 9 | 7 | 20 |
  | Same models and cut-offs, new rules | 147 | 48 | 7 | 5 | 15 |
  | RT-DETR + D-FINE-L, old rules | 148 | 33 | 3 | 1 | 21 |
  | RT-DETR + D-FINE-L, new rules | 154 | 39 | 3 | 2 | 15 |

* **Per worker** (`worker_trace.py`): the rules alone help 15 workers, none does only worse, one is mixed. 7 more found people have no label; in the pictures 5 of them are clearly real people. With the larger model 30 do only better, 13 only worse and 6 are mixed.
* **Checked without these photos:** of 26,543 people in training photos with several people the old duplicate rule would delete up to 1,465, the new one up to 317.
* **Rejected:** a matching that hands out as many items as possible. It scores one worker more, but a stray hat can make a bare worker look safe.
* **Open:** the closed photos and new sites. The apps stay as they are.

### D137. Second test on the 161 closed photos, fixed before the run (2026-12-29)
* **Status: prepared, not run.** The photos were scored once before (D128). None of the settings here was chosen with those results.
* **Step 1:** the saved boxes of the app with the new rules of D136, against the app. **Step 2, only if step 1 passes:** RT-DETR + D-FINE-L (seed 42) with the new rules at 0.55 / 0.6 / 0.75 / 0.4, against the app. D-FINE-L alone (0.65 / 0.5 / 0.75 / 0.4) is described only.
* **Pass mark, both steps:** the rule of D120, and also the upper end for missed workers who lack a hat or a vest below 2 points.
* **The larger detector replaces the rules alone** only if it passes and is ahead in the plain counts. In a simulation these photos prove it better than the rules alone in 15% of the cases at most, so that proof is not asked for.
* **Chance to pass** if half of the effect on the 77 photos is real: about 30 to 60% for step 1 and 10 to 25% for the larger detector. "Failed" will mean "not shown".
* **Rehearsed on the 77 photos:** the same numbers as in D136, and the boxes agree with the app's own detector within 0.01 px. Scripts, weights and settings are frozen by SHA-256.

### D138. Second test on the 161 photos: the new rules do not pass, nothing changes (2026-12-29)
* **Run once** as fixed in D137. The app gave its known numbers first (331, 42, 25).

  | Overlap 0.5 | Both right of 453 | False "worn" of 433 | Missed, lacking PPE, of 433 | Wrong all-clear | False people |
  |---|---|---|---|---|---|
  | The app | 331 | 42 | 48 | 20 | 25 |
  | Same boxes, new rules | 340 | 39 | 35 | 18 | 32 |
  | Difference in points, 95% interval | +2.0 (-0.5 to 4.7) | -0.7 (-1.6 to 0.0) | -3.0 (-5.2 to -1.2) | -0.5 (-1.2 to 0.0) | +7 people (2 to 13) |

* **Decision: not passed.** The interval of "both right" includes 0. Nothing is adopted, and step 2 (RT-DETR + D-FINE-L) was not run on these photos.
* **Smaller than on the 77 photos:** +5.0 points there, +2.0 here. The 77 photos were used many times and look too good.
* **Fewer missed workers without full PPE** is clear in this test, but it was one of several side measures and not the pass mark. The mark is not changed afterwards. False people went up.
* **Per worker:** 24 only better, 6 only worse. All 18 workers who are no longer missed were lost at the old rule for double boxes. All 6 worse ones lose a hat that is really worn. In 4 cases the hat lies farther from the usual place than the limit of the new matching (0.52 to 0.60, limit 0.49); 3 of these hats go to a small neighbour. In 2 cases a person box that only the new rule for double boxes keeps takes the hat. So both parts have a price. Found after the test: ideas for other photos.
* **What is left:** with the new rules 75 of 671 people are not found. For 67 of them a detector has a box, but its score is under the cut-off. On the 77 photos it is the same: 32 of 37. "Please check" for such people is an idea to try there.
* **These photos can no longer decide** about these rules or this larger detector.

### D139. Why the own CNN stays near 80, free ideas that failed, and the next test (2026-12-29)
* **Points lost on the 77 photos** (one error gone at a time; the numbers overlap and do not add up): boxes that do not fit cost version 2 8.0 points, D-FINE-L 4.3; objects without a box of overlap 0.5 cost 9.8 against 2.6; right boxes ranked too low 9.4 against 7.7. Fit and coverage separate the own CNN from the pretrained detectors, ranking does so much less.
* **Not the reason alone:** the number of weights (D-FINE-S has 10.2 million and 85.3), longer COCO training (D112, D135), photos shown often (version 2's recipe shows an Atharion photo 69 to 87 times, D-FINE-L saw it about 40 times).
* **Tried on saved networks and boxes, marks fixed before, all failed:** a mirrored view (+0.6, 1.5 needed), mirror and three sizes (+2.4, 3.0 needed, 7 times slower), agreement of neighbour cells (+0.9, 1.0 needed), a hat without an owner calls its person (for the pair no better than a lower cut-off; for the own CNN better than that, but under the marks), the own CNN as judge when the two detectors disagree (141 of 200 workers right, plain cut-offs 143).
* **D-FINE-L as teacher on these photos:** finds above 0.8 match a label in 92 to 98% of the cases, finds from 0.6 to 0.7 in 38 to 39%. Some of the others are real people without a label (D117). A teacher should therefore pass on the chance of being right, and the chances have to be set on other photos, by a person's answers.
* **Correction of D105:** "87 views" means how often one photo is shown in training, not views of a scene. That SH17 shows no gap is weak proof for variety, because most of its test photos are close to training photos (D129).
* **Proposed, not started:** 2 x 2 test with strong picture changes and with D-FINE-L as teacher on all 3,707 new photos, seeds 43 and 44, the two existing runs with new photos (80.7 and 80.9) as controls. Pass: at least 3 points on the average of four pairs, all four positive, 95% interval above 0, at most 1 point lost on SH17 and plant people and 2 on vests. 1.5 to 3 points with all four positive is a signal without a claim.

### D140. The next training test after its review: sure labels first, one main question (2026-12-29)
* **Replaces the design in D139.** Nothing was trained.
* **Counted on saved boxes of the 77 photos:** 24 people are missed by both runs with new photos, 36 are found with a best score under 0.25 and 77 under 0.5. D-FINE-L gives 4, 9 and 24 of them 0.8 or more.
* **Box fit:** D-FINE-L has 45 people and 20 hats at 0.8 or more that overlap the label by less than 0.75. RT-DETR draws nearly the same box in 95 to 96% of these cases. Looked at 24 people and 20 hats: mostly the label has a wide border. Not blind, so a person has to judge it. Until then AP75 on these labels decides nothing.
* **Agreement of views or models does not show the fit** (0.50 is a coin): whole photo against enlarged half 0.64, 0.61 and 0.50, RT-DETR 0.61, 0.52 and 0.61 for people, hats and vests.
* **Labels of the teacher have three states:** sure (object and box), doubtful (costs nothing), nothing seen (background). The code for areas that cost nothing exists. A zone for doubtful places missed its mark in D139, because only 4 to 10% of the finds there match a label. It is used only if it halves the people taught as background in 40 scenes that a person marks first.
* **Audit before any training:** 210 boxes in three score bands (from photos that do not teach this kind today; a band teaches with at least 33 of 35 right objects and 31 of 35 good fits, else today's labels stay), 40 scenes (at most 10% of the people taught as background), 50 blind pairs "label or teacher".
* **Runs:** picture changes (A), teacher (T) and both, seed 43 first, then 44. Main question, fixed now: A+T against the two existing runs. Strong signal: at least 3 points, both runs above both old ones, 95% interval above 0, guards kept. From 1.5 points: inconclusive, no claim. Photo luck alone is about 2.8 points for this comparison.
* **Guards:** hats and vests lose at most 2 points, people on SH17 and plant cameras at most 1, at most 3 more vests on other clothes and 3 more false "worn".
* **Product test, apart from this:** main mark "missing items noticed", candidate RT-DETR with D-FINE-L, the new double-box rule and the old matching. New places are kept out of all training from now on.

### D141. Strong picture changes make the own CNN worse (2026-12-30)
* **Audit first:** people drawn by D-FINE-L did not reach the limits in any score band, so its labels were not used and only the picture changes were trained.
* **Two runs, seeds 43 and 44, 8,360 steps, same labels, photos and start weights as the two old runs.** On the 77 photos 79.3 and 77.2 mAP50 against 80.7 and 80.9: -2.5 points (95% interval -5.0 to -0.6). At least +1.5 was needed to go on.
* **By kind:** people -3.2, hats -0.2, vests -4.2. People on plant cameras -3.9, on SH17 +0.3. Two of the guards are broken (vests, plant cameras).
* **Per worker:** hat and vest both right for 127.5 of 200 workers on average, as before.
* **Decision: not continued in this form.** The training error at the end is higher (0.72 against 0.57). A longer training may help, but this was not tested.

### D142. The inspection platform becomes part of this repository (2026-12-30)
* **What:** the platform that tests and explains the detectors goes into the folder `inspection_platform`, with its own commits.
* **Why:** it uses the detectors of this repository, and one history shows how the work grew.
* **Checked before use:** on 29 demo photos the platform gives the same evidence per worker as the app, for the own CNN and for the photo pair.

### D143. The own CNN for a computer at the site: marks fixed before measuring (2026-12-30)
* **Goal:** version 2 without PyTorch, so that a small computer at the site can judge photos. The bigger photo pair stays as a second check.
* **Edge file (ONNX, full precision) passes if:** on the 29 demo photos and the 77 development photos every box from a score of 0.05 has a partner within 0.5 px and 0.002 in score (boxes whose score lies within 0.002 of 0.05 may be missing), the answers per worker are the same on every photo, and it runs without PyTorch being installed or loaded.
* **It may be called faster only if** the median time for a whole photo, both with 4 threads and in turns, is at least 1.3 times shorter than with PyTorch.
* **Smaller file (8 bit) replaces it only if:** at least 1.5 times faster than the full one, at most 2 of 200 workers fewer with hat and vest both right, and at most 1 more false "worn". Its ranges are set on 100 training photos, never on photos of a test. Cut-offs are not chosen again.
* **Not claimed:** a test on a real edge device. Everything is measured on one laptop.
* **Result, full precision: passed.** 106 photos, 2,145 boxes: largest difference 0.0004 px and 0.000001 in score, no box missing or added, the same answers per worker on every photo. Without PyTorch in memory.
* **Speed** (laptop on battery, 4 threads, 45 photos each, in turns): median 480 ms against 770 ms, 1.6 times faster. Start 0.5 s against 10.0 s (median of three, in turns), memory at most 300 MB against 431 MB. The file is larger (50 MB against 25 MB), because the original is stored in half precision.
* **Result, 8 bit: inside the marks, not adopted.** 243 ms, 13 MB, 126 of 200 workers right against 128, false "worn" the same. But the marks forgot the people found: 171 of 251 against 176, and 59 false people against 51. A missed worker is the worst error here. The full file also gives the same answers as the tested weights, so the earlier tests stay valid for it; the 8 bit file would need a closed test of its own.
* **Correction on the way:** the first comparison showed a difference of 6.5. The file was right, the comparison ran with the network in training mode.

### D144. Which photos get a second check by the photo pair: rule and marks fixed before measuring (2026-12-30)
* **Question:** the own CNN judges every photo at the site. How much of the difference to the photo pair comes back if only some photos go to the pair, and how many have to go?
* **Rule A:** a photo is sent if the own CNN found nobody, or if a worker's answer is "a person has to look", or if it falls into a fixed sample of 10% (chosen by the photo's fingerprint, so it cannot be steered).
* **Rule B:** rule A, or a weak person box: score from 0.10 to the cut-off 0.25, overlapping no counted person by half or more. Reason: a worker who is missed does not make the model unsure, and this is the only trace of one.
* **Counted per worker on the 77 development photos, with the clothing rule of the platform** (hard hat, and vest or hi-vis jacket). "Noticed" means that a worker with a real violation is found and called a violation or sent to a person. If a photo is sent, the pair's answer counts alone.
* **A rule passes if** at least half of the difference in noticed violations between "own CNN alone" and "pair on every photo" comes back, at most 60% of the photos are sent, and it brings back more than the same number of photos chosen by luck. B replaces A only if (share of the difference that comes back minus share of photos sent) is larger.
* **Limits:** these photos were used for many choices, so this is no proof for new places. The 161 closed photos are not touched.
* **Result: neither rule passed. The second check stays switched off.** 77 development photos, 96 workers with a violation:

| | noticed | called a violation | sent to a person | called OK | not found | false alarms (of 109) | photos sent |
|---|---|---|---|---|---|---|---|
| own CNN alone | 67 | 31 | 36 | 5 | 24 | 4 | 0 |
| pair on every photo | 71 | 71 | 0 | 8 | 17 | 18 | 77 |
| rule A | 67 | 67 | 0 | 8 | 21 | 15 | 45 (58%) |
| rule B | 71 | 71 | 0 | 8 | 17 | 19 | 54 (70%) |

* **Rule A** brings nothing back (0 of 4), photos chosen by luck bring back 61% on average. It finds 3 more workers, but the pair calls 3 OK that the own CNN had sent to a person. **Rule B** brings back all 4, but needs more than the 60% allowed and is not clearly better than luck (as good by luck in 42 of 100 draws).
* **Weakness of the marks:** the whole difference is 4 workers. That is too small to judge any rule, and it should have been counted before the marks were set. So this says "not shown", not "useless".
* **Seen, but not a goal set before:** with the pair almost nobody has to be looked at by a person (36 violations and 18 workers in order before), at the price of 11 more false alarms. The own CNN cannot judge jackets, so every worker without a visible vest becomes a question.
* **The larger loss is common to both:** 14 of 96 workers with a violation are found by neither model. A second check cannot repair that. The pair finds 10 whom the own CNN misses, and misses 3 whom it finds.
* **Not done:** no other rule was tried on these photos. An idea for new photos only: a worker whom the first model sent to a person stays with the person, even if the pair says OK.

### D145. Gemini fills in the menu of the assistant (2026-12-30)
* **What it may do:** choose from the fixed menu. It gets the question and the names of models and sites, no results and no photos. Everything it sends back is checked like input from a stranger.
* **Two small quick models, one after the other** (3.5 Flash-Lite, then 2.5 Flash). The larger ones were overloaded this evening and gave no answer within 20 seconds.
* **Tried on 13 practice questions**, also in Hindi, with a wish to delete something and an attempt to change its rules. Four things went wrong and were corrected in the task: it mixed up "what the model said" and "how good the model is", counted a date in 2020, gave a list instead of an object, and left out "yesterday" in Hindi. The task was tuned on these questions, so they show nothing about its quality.
* **Not measured:** how often it understands correctly. 24 other questions, written by the owner of the product, are for that.
