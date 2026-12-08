# Auditor demo

## Question
Find suspiciously small bounding boxes (under 0.5% of the image area). Which class is worst affected?

Retrieved: class-hard-hat, class-person, class-safety-vest, image-5, image-45, image-365, dataset-overview, training-summary

**Tool call:** `find_small_boxes({"max_area_fraction": 0.005})`
```json
{"threshold_fraction": 0.005, "small_boxes": 2402, "boxes_checked": 5078, "per_class": {"person": {"small": 892, "total": 2780, "share": 0.3209}, "safety vest": {"small": 308, "total": 845, "share": 0.3645}, "hard hat": {"small": 1202, "total": 1453, "share": 0.8273}}, "smallest": [{"annotation_id": 1650, "image_id": 176, "category": "hard hat", "bbox": [653.0, 246.0, 10.0, 7.0], "area_fraction": 5.8e-05}, {"annotation_id": 2620, "image_id": 250, "category": "hard hat", "bbox": [818.0, 555.0, 9.0, 10.0], "area_fraction": 6.8e-05}, {"annotation_id": 2421, "image_id": 234, "category": "hard hat", "bbox": [30.0, 188.0, 12.0, 7.0], "area_fraction": 6.8e-05}, {"annotation_id": 2807, "image_id": 270, "category": "hard hat", "bbox": [171.0, 768.0, 11.0, 7.0], "area_fraction": 7e-05}, {"annotation_id": 1571, "image_id": 167, "category": "hard hat", "bbox": [731.0, 458.0, 11.0, 8.0], "area_fraction": 7.2e-05}, {"annotation_id": 2814, "image_id": 270, "category": "hard hat", "bbox": [1197.0, 489.0, 9.0, 9.0], "area_fraction": 7.4e-05}, {"annotation_id": 1022, "image_id": 98, "category": "hard hat", "bbox": [311.0, 484.0, 9.0, 9.0], "area_fraction": 7.4e-05}, {"annotation_id": 2936, "image_id": 283, "category": "hard hat", "bbox": [522.0, 247.0, 11.0, 8.0], "area_fraction": 7.5e-05}, {"annotation_id": 3776, "image_id": 379, "category": "hard hat", "bbox": [1146.0, 989.0, 12.0, 10.0], "area_fraction": 7.5e-05}, {"annotation_id": 2617, "image_id": 250, "category": "hard hat", "bbox": [349
```

### Answer (gemini-3.5-flash-lite)
Based on the dataset analysis, out of 5078 total annotations, there are 2402 suspiciously small bounding boxes under 0.5% of the image area. 

Breaking this down by class:
* **hard hat**: 1202 small boxes out of 1453 total instances (82.73% of the class is under the threshold) [class-hard-hat, find_small_boxes].
* **safety vest**: 308 small boxes out of 845 total instances (36.45% of the class) [class-safety-vest, find_small_boxes].
* **person**: 892 small boxes out of 2780 total instances (32.09% of the class) [class-person, find_small_boxes].

The **hard hat** class is by far the worst affected, with over 82% of its instances falling below 0.5% of the image area [find_small_boxes]. (Note that these labels are unverified pseudo-labels from Grounding DINO and SAM [dataset-overview].)

## Question
Is there a class imbalance in this dataset, and could it explain the validation results in the training log?

Retrieved: dataset-overview, epoch-25, epoch-7, epoch-11, epoch-10, epoch-6, training-summary

**Tool call:** `class_distribution({})`
```json
{"classes": {"person": {"instances": 2780, "images_containing": 491, "mean_box_area_fraction": 0.0437}, "hard hat": {"instances": 1453, "images_containing": 458, "mean_box_area_fraction": 0.0054}, "safety vest": {"instances": 845, "images_containing": 456, "mean_box_area_fraction": 0.0309}}, "imbalance_ratio_max_over_min": 3.29, "total_images": 500, "images_without_annotations": 3}
```

### Answer (gemini-3.5-flash-lite)
Based on the dataset overview and class distribution tool, there is indeed a class imbalance in the dataset, with a class imbalance ratio (largest/smallest) of **3.29** [dataset-overview]. Specifically, the dataset contains 2,780 instances of `person`, 1,453 instances of `hard hat`, and 845 instances of `safety vest`.

However, when considering whether this class imbalance can explain the validation results in the training log, we must evaluate it alongside the training setup:
1. **Training Scale:** The model was trained on 462 images (out of 500 total images, with 31 validated on) for 30 epochs [dataset-overview, training-summary]. 
2. **Per-Class AP@0.5:** The per-class AP@0.5 results at the end of training are:
   - `person` (most frequent class): **0.3467** [training-summary]
   - `hard hat`: **0.3941** [training-summary]
   - `safety vest` (least frequent class): **0.37** [training-summary]

**Conclusion:** 
An imbalance ratio of 3.29 is relatively mild for object detection datasets. Furthermore, the per-class performance shows that the minority class (`safety vest`, AP 0.37) and `hard hat` (AP 0.3941) actually achieve slightly *higher* validation AP than the majority class (`person`, AP 0.3467) [training-summary]. Therefore, class imbalance does not appear to be the primary factor explaining the validation results. Given the small number of training images (462) and the fact that the labels are unverified pseudo-labels from Grounding DINO and SAM [dataset-overview, training-summary], any limitations or trends in the validation mAP (which peaks at a modest 0.3702 at epoch 29) are more likely attributable to label noise from the pseudo-labels and the small training scale rather than the mild class imbalance.