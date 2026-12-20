# Data sources

Personal, non-commercial practice project. Images are never committed to this repository.
Raw downloads live in `D:\Downloads new\ppe_datasets\<name>\`, one folder per dataset.

| Dataset | Where it came from | Size | Classes we use | Licence as stated | Status |
|---|---|---|---|---|---|
| Own photos | Wikimedia Commons, scraped by `collect_and_annotate.py` | 500 photos | person, hard hat, safety vest (automatic labels) | Per photo, see `data/manifest.csv` | In use |
| Atharion PPE v1.0 | `atharion-v1.0-public.zip` (Ultralytics Construction-PPE + Construction Site Safety) | 1,130 photos | person, hard hat, safety vest | AGPL-3.0 and CC BY 4.0 | In use |
| CHV (Color Helmet and Vest) | [github.com/ZijianWang-ZW/PPE_detection](https://github.com/ZijianWang-ZW/PPE_detection), Google Drive link in its README | 440 MB zip, 1,330 photos | person, vest, helmets in 4 colours -> all three of ours | "Open for free use" in the README; no licence file | **Use all three classes** (box shapes match ours). Drop `chv_train_01016.jpg`: a copy of an Atharion test photo |
| SFCHD | [github.com/lijfrank/SFCHD-SCALE](https://github.com/lijfrank/SFCHD-SCALE), Google Drive link in its README; paper [arXiv 2306.02098](https://arxiv.org/abs/2306.02098) | 1.97 GB zip, 12,372 photos from about 40 CCTV cameras in two chemical plants | person | No licence file found | **Use person only.** Helmet boxes include part of the head (shape 1.08 against our 0.70); "safety_clothes" are full work uniforms, not vests. Its own train/val split shares all 40 cameras, so any test split must be by camera |
| Roboflow "Hard Hats" (downloaded instead of Hard Hat Workers) | Hugging Face copy [keremberke/hard-hat-detection](https://huggingface.co/datasets/keremberke/hard-hat-detection), from [roboflow-universe-projects/hard-hats-fhbh5](https://universe.roboflow.com/roboflow-universe-projects/hard-hats-fhbh5) | 1.1 GB, 19,745 photos resized to 640 px | hardhat, no-hardhat | CC BY 4.0 | **Not used.** Its "hardhat" box is the whole head with the helmet (shape 1.42 / 1.05 against our 0.70). It also has many near-copies across its own splits and about 1,650 pairs with Atharion |
| SH17 | Kaggle [mugheesahmad/sh17-dataset-for-ppe-detection](https://www.kaggle.com/datasets/mugheesahmad/sh17-dataset-for-ppe-detection) (needs a Kaggle login); a partial Hugging Face copy has only about 990 photos | 8,099 photos | person, helmet, safety vest | CC BY-NC-SA 4.0 | To attach in the Kaggle notebook |

Notes:
* Class names differ between sets (for example SHWD's "person" is a bare head). Every mapping is checked against box size and shape statistics before use.
* The same photos can appear in several sets. A cross-set near-duplicate check runs before any split.
* Dataset loading scripts that come with downloads are never run; only the data files are read.

Checks: `analysis/check_public.py` (box size and shape per class, crop sheets in `outputs/class_check/`, near-duplicates across all sets).
