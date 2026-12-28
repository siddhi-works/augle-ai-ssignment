# Data sources

Personal, non-commercial practice project. Dataset photos are not committed to this repository.
The only photo files in it are 6 samples for the app (`app/samples`, credits in `app/CREDITS.md`) and 2 sample sheets in `outputs/`.
Unpacked photos of the public sets are in `ppe_datasets/images/` of the main folder, which is set in `paths.py` (`PPE_STORE`). What is left of the downloads: see "Downloaded archives" below.

## Datasets

| Dataset | Where it came from | Size | Classes we use | Licence as stated | Status |
|---|---|---|---|---|---|
| Own photos | Wikimedia Commons, scraped by `collect_and_annotate.py` | 500 photos | person, hard hat, safety vest (automatic labels) | Per photo, see `data/manifest.csv`: CC BY, CC BY-SA, CC0 or public domain | **Trained round 1 and model D** (462 photos). Not used to train version 2 or the photo pair, because the labels are automatic. 31 photos with hand-checked labels are a test |
| Atharion PPE v1.0 | `atharion-v1.0-public.zip` (Ultralytics Construction-PPE + Construction Site Safety) | 1,130 photos | person, hard hat, safety vest | AGPL-3.0 and CC BY 4.0 | **Training, checking and testing.** Of its 169 test photos 119 show a person or place that is also in the training data and 7 are unclear. Only 43 count as new (`data/atharion_test_scenes.json`, decisions.md, D93) |
| CHV (Color Helmet and Vest) | [github.com/ZijianWang-ZW/PPE_detection](https://github.com/ZijianWang-ZW/PPE_detection), Google Drive link in its README | 440 MB zip, 1,330 photos | person, vest, helmets in 4 colours -> all three of ours | "Open for free use" in the README; no licence file | **Training, all three classes** (box shapes match ours). 122 photos of its test split were the closed final test (D101). That test is used up. Drop `chv_train_01016.jpg`: a copy of an Atharion test photo |
| SFCHD | [github.com/lijfrank/SFCHD-SCALE](https://github.com/lijfrank/SFCHD-SCALE), Google Drive link in its README; paper [arXiv 2306.02098](https://arxiv.org/abs/2306.02098) | 1.97 GB zip, 12,372 photos from about 40 CCTV cameras in two chemical plants | person | No licence file found | **Test only, never trained on** (unseen real cameras): `data_tests/sfchd_unseen.json`, 300 frames spread evenly over its 40 cameras, people only. Helmet boxes include part of the head (shape 1.08 against our 0.70) and "safety_clothes" are full work uniforms, so only people are scored. Its own train/val split shares all 40 cameras. 68 other frames were used once to study how model D sees people (D88) |
| Roboflow "Hard Hats" (downloaded instead of Hard Hat Workers) | Hugging Face copy [keremberke/hard-hat-detection](https://huggingface.co/datasets/keremberke/hard-hat-detection), from [roboflow-universe-projects/hard-hats-fhbh5](https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5) | 1.1 GB, 19,745 photos resized to 640 px | person, hard hat (our own automatic labels, not its boxes) | CC BY 4.0 | **Only in the trial runs of 2026-12-28** (D107, D110, D112): 2,574 of its photos, with boxes drawn by the photo pair. A person checked 67 random photos and the labels did not reach the mark, so they are not checked labels. No model in the apps was trained on them. **Its own boxes are not used:** its "hardhat" box is the whole head with the helmet (shape 1.42 / 1.05 against our 0.70). It also has many near-copies across its own splits and about 1,650 pairs with Atharion |
| SH17 | Kaggle [mugheesahmad/sh17-dataset-for-ppe-detection](https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection), downloaded in the browser | 14 GB zip, 8,099 Pexels photos up to 8,192 px (stored at 1,280 px) | person 13,800, helmet 927 -> hard hat, safety-vest 530; safety-suit (hi-vis overalls) -> "don't know" for vest; 13 other classes unused | CC BY-NC-SA 4.0 | **Train on its train split (6,479), test on 300 of its val photos.** 39 val photos (10 of them among the 300) are the test for vests and hi-vis jackets (D103). 1,000 training photos were also used a second time, with pasted carried hats (D96). Mostly not construction (factories, labs, hospitals): diversity of people and scenes. Hats and vests are few. Helmet crops are mostly hard hats, but SH17 calls any helmet a helmet: 22 cycle, motorcycle, rider and firefighter helmets were removed and 22 unclear ones ignored (`helmet_review.json`). Labels checked with the round 1 model on 600 photos: about 4 of 25 confident vests without a label were real vests, and 2 of the 24 strongest such hats were real hats; the rest were our model's mistakes (caps, sun hats, turbans, red shirts), which this set teaches it to avoid. Person boxes are shorter than ours (height/width 1.52 against 1.9 to 2.4: many half-body close-ups) |
| HF PPE_Detection | Hugging Face [ggilabert/PPE_Detection](https://huggingface.co/datasets/ggilabert/PPE_Detection), a Roboflow export ([tanish-y7iqo/ppe-detection_data-adcya](https://universe.roboflow.com/tanish-y7iqo/ppe-detection_data-adcya)) | 668 MB, 12,078 photos stretched to 640 x 640 | **vest only**: 2,492 photos, 4,418 vests | CC BY 4.0 | **Training, vests only:** for my CNN and for the D-FINE models. Never for RT-DETR. Merged from single-purpose sets, so a photo is labelled only for vests and only photos with vests are used. Its helmet boxes cover the whole head (shape 1.60 against our 0.70; about 7,000 near-copy pairs with the rejected Hard Hats set): not used. Stretching makes vests about 15% taller. RT-DETR did not use it, because partly labelled photos would teach it that unlabelled people are background. The D-FINE models were trained later in a way that skips the unlabelled classes (D95) |
| COCO 2017 | [cocodataset.org](https://cocodataset.org), T.-Y. Lin and others, [arXiv 1405.0312](https://arxiv.org/abs/1405.0312) | about 118,000 training photos | 80 everyday classes | Annotations CC BY 4.0; photos under the Flickr terms of each photo | **First training of version 2 of my CNN**, from random weights (D100). Its validation photos gave the COCO score. How many of them: not checked |
| Person Detection on Construction Sites, v2 (2025) | V. Waurich, J. Taesch, G. Siedel, F. Wolny, [doi:10.5281/zenodo.14884208](https://doi.org/10.5281/zenodo.14884208) | 228 video frames for training, 251 for testing. Size of the whole set: not checked | **people only**: hats and vests are not labelled there | CC BY-SA 4.0 | **Trains version 2 of my CNN** (228 frames of 4 places). **Tests people** (251 frames of 4 other places, D97, D98, D100). 14 carried helmets in its videos are a separate small test (D96). The frames were not taken from the plan in `data/expansion_plan.csv`: only 8 of the 228 are in it |

## How many photos, and for what

"Training list" is the list of version 2 of my CNN (`data_v5`, 10,873 photos with the 45 photos for checking). Copies are already removed.
"Really used" leaves out photos with a doubtful box, photos without a usable class and my own photos. It is counted from the label file with the rules of `finetune_v2.py`.

| Dataset | Photos in the set | Training list | Really used | Checking and testing |
|---|---|---|---|---|
| Own photos | 500 | 462 | 0 | 31 test photos (the 6 app samples are among them). 7 more are by the same photographers as test photos and are not used |
| Atharion PPE v1.0 | 1,130 (791 / 170 / 169) | 652 | 646 | Check set: 86 photos, 44 from its validation part and 42 from its test part. 77 of them are not altered (D106) |
| CHV | 1,330 | 1,171 | 1,171 | 122 photos, the final test, used up (D101) |
| SH17 | 8,099 (6,479 / 1,620) | 6,467 | 6,350 | 300 validation photos, and 39 for vests and jackets |
| SH17 with pasted hats | 1,000 made photos | 1,000 | 895 | none |
| HF PPE_Detection | 12,078, of which 2,492 with vests | 848 | 785 | none |
| Person Detection on Construction Sites | not checked | 228 | 228 | 251 frames |
| SFCHD | 12,372 | 0 | 0 | 300 frames, and 68 for one study |
| Roboflow "Hard Hats" | 19,745 | 0 (2,574 in the trial list `data_v7`) | 0 (2,574 in the trial) | none |
| COCO 2017 | about 118,000 for training | separate first training | about 118,000 | not checked |

Which model learned from what:
* **Round 1:** 462 own photos and 791 of Atharion.
* **Model D** (camera of the local app): the same, plus CHV (1,194), SH17 (6,472) and HF PPE_Detection (2,382).
* **Version 2** (public demo): COCO first, then the photos under "Really used".
* **RT-DETR** (one half of the photo pair): 8,339 photos of Atharion, CHV and SH17 (D82). It started from weights that others trained on COCO and Objects365.
* **D-FINE-S** (the other half): Atharion, CHV, SH17 and the vests of HF PPE_Detection, with the repaired labels (D95). It also started from weights that others trained, by their name on Objects365 and COCO (`dfine-small-obj2coco`).

Licences of the 500 own photos (`data/manifest.csv`): 201 CC BY-SA, 123 public domain, 93 CC BY, 83 CC0.

## Planned or prepared, not used

* **Closed test from new places** (D118): new photos from Wikimedia Commons, at most 200, only CC BY, CC BY-SA, CC0 or public domain. No photographer and no category of my own 500 photos. Only for one final test, never for training. Number of photos: not checked.
* **Simuletic** (made by a computer, CC BY-NC 4.0, 44 photos planned) and **Open Images** (371 photos planned, listed as CC BY 2.0, not checked one by one): only in the plan `data/expansion_plan.csv`. No model was trained or tested on them (D92).

## Downloaded archives

* On 2026-12-28 the original archives of CHV, SFCHD, SH17, HF PPE_Detection and "Hard Hats" were removed. The Atharion archive is still there.
* Kept: the unpacked photos (`ppe_datasets\images\`) and the original label files (`ppe_datasets\original_labels.zip`).
* Not kept: SH17 in full size (the kept photos are at most 1,280 px) and the HF PPE_Detection photos without a vest.
* `prepare_public.py` reads the photos and labels from the archives (`chv.zip`, `sfchd.zip`, `sh17.zip`, `hf_ppe.zip` and the three of "Hard Hats"). Download the datasets again before you run it. Only its step `review_sh17` works without them.
* `analysis/ppe_reliance.py` reads `sfchd.zip` in its step `prepare`. Download SFCHD again before you run that step. The other steps use files that are already there.
* `analysis/label_check.py` reads the training package of round 2 (`kaggle_round2.zip`), which was removed too. `experiments/pack_kaggle.py` makes it again.
* The results in `data_pub/`, `data_tests/` and the training lists do not need the archives.

## Notes

* Class names differ between sets (for example SHWD's "person" is a bare head). Every mapping is checked against box size and shape statistics before use.
* The same photos can appear in several sets. A cross-set near-duplicate check runs before any split.
* Dataset loading scripts that come with downloads are never run; only the data files are read.

Checks: `analysis/check_public.py` (box size and shape per class, crop sheets in `outputs/class_check/`, near-duplicates across all sets), `analysis/scene_manifest.py` (copies and repeated scenes) and `analysis/new_sites.py` (copies among the new "Hard Hats" photos).
