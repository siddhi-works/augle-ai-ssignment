# Auditor demo

## Question
Find suspiciously small bounding boxes (under 0.5% of the image area). Which class is worst affected?

Retrieved: class-hard-hat, class-person, class-safety-vest, image-5, image-45, image-111, dataset-overview, training-summary

**Tool call:** `find_small_boxes({"max_area_fraction": 0.005})`
```json
{"threshold_fraction": 0.005, "small_boxes": 1172, "boxes_checked": 2483, "per_class": {"person": {"small": 417, "total": 1327, "share": 0.3142}, "safety vest": {"small": 149, "total": 405, "share": 0.3679}, "hard hat": {"small": 606, "total": 751, "share": 0.8069}}, "smallest": [{"annotation_id": 1650, "image_id": 176, "category": "hard hat", "bbox": [653.0, 246.0, 10.0, 7.0], "area_fraction": 5.8e-05}, {"annotation_id": 2421, "image_id": 234, "category": "hard hat", "bbox": [30.0, 188.0, 12.0, 7.0], "area_fraction": 6.8e-05}, {"annotation_id": 1571, "image_id": 167, "category": "hard hat", "bbox": [731.0, 458.0, 11.0, 8.0], "area_fraction": 7.2e-05}, {"annotation_id": 1022, "image_id": 98, "category": "hard hat", "bbox": [311.0, 484.0, 9.0, 9.0], "area_fraction": 7.4e-05}, {"annotation_id": 1311, "image_id": 133, "category": "hard hat", "bbox": [257.0, 628.0, 14.0, 7.0], "area_fraction": 7.7e-05}, {"annotation_id": 1574, "image_id": 167, "category": "hard hat", "bbox": [619.0, 455.0, 12.0, 8.0], "area_fraction": 7.8e-05}, {"annotation_id": 1649, "image_id": 176, "category": "hard hat", "bbox": [925.0, 236.0, 12.0, 8.0], "area_fraction": 7.9e-05}, {"annotation_id": 2411, "image_id": 233, "category": "hard hat", "bbox": [1097.0, 323.0, 14.0, 7.0], "area_fraction": 8e-05}, {"annotation_id": 1737, "image_id": 184, "category": "hard hat", "bbox": [1198.0, 559.0, 12.0, 8.0], "area_fraction": 8.1e-05}, {"annotation_id": 1185, "image_id": 120, "category": "hard hat", "bbox": [734.0
```

### Answer (gemini-3.5-flash-lite)
To find suspiciously small bounding boxes (under 0.5% of the image area), we can use the `find_small_boxes` tool with a threshold of `0.005` [default_api:find_small_boxes].

### Findings:
- **Total small boxes (< 0.5% area):** 1,172 out of 2,483 total annotations [default_api:find_small_boxes].
- **Per-class breakdown of small boxes:**
  - **'hard hat':** 606 small boxes out of 751 total instances (**80.69%** of the class) [default_api:find_small_boxes].
  - **'safety vest':** 149 small boxes out of 405 total instances (**36.79%** of the class) [default_api:find_small_boxes].
  - **'person':** 417 small boxes out of 1,327 total instances (**31.42%** of the class) [default_api:find_small_boxes].

### Conclusion:
The class **'hard hat'** is worst affected, with **80.69%** of its instances falling under the 0.5% image area threshold (having a mean box area of 0.65% overall) [class-hard-hat, default_api:find_small_boxes]. Note that the dataset uses unverified pseudo-labels from Grounding DINO and SAM [dataset-overview].

## Question
Is there a class imbalance in this dataset, and could it explain the validation results in the training log?

Retrieved: dataset-overview, epoch-55, epoch-89, epoch-51, epoch-100, epoch-91, training-summary

**Tool call:** `class_distribution({})`
```json
{"classes": {"person": {"instances": 1327, "images_containing": 234, "mean_box_area_fraction": 0.0433}, "hard hat": {"instances": 751, "images_containing": 225, "mean_box_area_fraction": 0.0065}, "safety vest": {"instances": 405, "images_containing": 216, "mean_box_area_fraction": 0.0299}}, "imbalance_ratio_max_over_min": 3.28, "total_images": 239, "images_without_annotations": 1}
```

### Answer (gemini-3.5-flash-lite)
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