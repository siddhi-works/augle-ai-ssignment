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

---

## What this record does not cover

* **Why numbers like 0.7, 0.4, 0.25, 0.35, 5 bits, 12 per photographer** were chosen: they were starting values, not tuned (D6, D11, D17, D40).
* **No ablations** (D30, D38, D39, D42). I know why I chose these, not what each one is worth.
* **Single runs.** Differences near 0.01 are noise.
