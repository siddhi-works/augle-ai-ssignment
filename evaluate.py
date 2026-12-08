"""Score checkpoints on every labelled test set (single pass, mAP@0.5).

Usage: python evaluate.py ckpt [ckpt ...]
"""
import json
import sys
from pathlib import Path

import torch

from dataset import CocoDetectionDataset, build_loader
from train import CenterDetector, evaluate

SETS = {
    "atharion_test_human": "data_ext/test.json",
    "our31_hand_corrected": "data_ext/val_gold.json",
    "our31_automatic": "data_ext/val_auto.json",
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for path in sys.argv[1:]:
    state = torch.load(path, map_location=device)
    model = CenterDetector(3).to(device)
    model.load_state_dict(state["model"])
    for title, annotations in SETS.items():
        if not Path(annotations).exists():
            continue
        data = CocoDetectionDataset(annotations, "data/images", size=512)
        _, score, per_class = evaluate(
            model, build_loader(data, 8), data.class_names, device)
        print(json.dumps({"model": path, "set": title, "images": len(data),
                          "map50": round(score, 4), "per_class": per_class}),
              flush=True)
