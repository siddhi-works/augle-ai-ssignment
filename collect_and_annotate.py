"""Phase 1: scrape openly licensed photos, auto-label them, write COCO JSON.

Usage:
    python collect_and_annotate.py scrape --target 220
    python collect_and_annotate.py annotate
    python collect_and_annotate.py validate
"""

import argparse
import csv
import json
import os
import re
import time
from itertools import zip_longest
from pathlib import Path

import cv2
import jsonschema
import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

DATA_DIR = Path("data")
IMAGE_DIR = DATA_DIR / "images"
MANIFEST = DATA_DIR / "manifest.csv"
ANNOTATIONS = DATA_DIR / "annotations.json"

BASE_URL = "https://commons.wikimedia.org"
# Only /wiki/Category: and /wiki/File: pages are visited. Special:, /w/ and
# api.php are disallowed by the Commons robots.txt and are never requested.
SEED_CATEGORIES = [
    "People_wearing_hard_hats",
    "Men_wearing_hard_hats",
    "People_wearing_hard_hats_in_the_United_States",
    "People_wearing_hard_hats_in_Canada",
    "Construction_workers",
    "Construction_workers_in_the_United_States",
    "Road_workers",
    "High-visibility_vests",
    "High-visibility_clothing",
    "Hard_hats",
    "High-visibility_work_clothing",
    "Construction_workers_in_the_United_Kingdom",
    "Construction_workers_in_Canada",
    "Construction_workers_in_Australia",
    "Construction_workers_in_Germany",
    "Construction_workers_in_the_Netherlands",
    "Construction_workers_in_Japan",
    "Construction_workers_in_Norway",
    "Construction_workers_in_Sweden",
    "Construction_workers_in_Switzerland",
    "Construction_workers_in_Taiwan",
    "Construction_workers_in_France",
    "Construction_workers_in_China",
    "Construction_workers_in_Poland",
    "Construction_workers_in_the_United_Arab_Emirates",
    "Road_workers_in_Spain",
    "Road_workers_in_Taiwan",
]
CLASSES = ["person", "hard hat", "safety vest"]
MANIFEST_FIELDS = ["file_name", "page_url", "image_url", "author", "license"]
THUMB_WIDTH = 1280  # a standard Wikimedia thumbnail size
MIN_SHORT_SIDE = 720
MAX_PER_AUTHOR = 12

DETECTOR_ID = "IDEA-Research/grounding-dino-tiny"
SEGMENTER_ID = "facebook/sam-vit-base"


# --------------------------------------------------------------------- scraping
def difference_hash(image):
    """Return a 64-bit perceptual hash used to drop near-duplicate photos."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def is_duplicate(value, seen, max_distance=5):
    """True if the hash is within max_distance bits of any seen hash."""
    return any(bin(value ^ other).count("1") <= max_distance for other in seen)


def polite_get(fetch, url, delay=1.0, retries=4):
    """Call fetch(url) sequentially, honouring HTTP 429 Retry-After."""
    for attempt in range(retries):
        time.sleep(delay)
        response = fetch(url)
        if response.status != 429:
            return response
        wait = response.headers.get("retry-after", "")
        seconds = int(wait) if wait.isdigit() else 30 * (attempt + 1)
        print(f"  rate limited, waiting {seconds}s")
        time.sleep(seconds)
    return response


def list_category_files(page, category):
    """Return file-page paths from the first page of one category."""
    response = polite_get(page.goto, f"{BASE_URL}/wiki/Category:{category}")
    print(f"  {category}: HTTP {response.status}", flush=True)
    return page.eval_on_selector_all(
        "#mw-category-media .gallerybox a.mw-file-description",
        "els => els.map(e => e.getAttribute('href'))",
    )


def block_assets(route):
    """Skip page images and styles: faster, and lighter on the server."""
    if route.request.resource_type in {"image", "stylesheet", "font", "media"}:
        route.abort()
    else:
        route.continue_()


def read_file_page(page, path):
    """Extract license, author and a download URL from a Commons file page."""
    polite_get(page.goto, BASE_URL + path)

    def first_text(selector):
        node = page.query_selector(selector)
        return " ".join(node.text_content().split()) if node else ""

    license_name = first_text(".licensetpl_short")
    info = first_text(".fileInfo")
    match = re.search(r"([\d,]+)\s*×\s*([\d,]+)", info)
    if not match:
        return None
    width, height = (int(g.replace(",", "")) for g in match.groups())
    if width > THUMB_WIDTH:
        out_w, out_h = THUMB_WIDTH, round(height * THUMB_WIDTH / width)
        links = page.eval_on_selector_all(
            "a.mw-thumbnail-link",
            "els => els.map(e => e.getAttribute('href'))",
        )
        url = next((u for u in links if f"/{THUMB_WIDTH}px-" in u), None)
    else:
        out_w, out_h = width, height
        node = page.query_selector(".fullMedia a")
        url = node.get_attribute("href") if node else None
    if url is None or min(out_w, out_h) < MIN_SHORT_SIDE:
        return None
    return {
        "page_url": BASE_URL + path,
        "image_url": url,
        "author": first_text("#fileinfotpl_aut + td")[:120] or "unknown",
        "license": license_name,
    }


def is_open_license(name):
    """Accept only Creative Commons, CC0 and public-domain files."""
    return name.upper().startswith(("CC", "PUBLIC DOMAIN", "PD"))


def read_manifest():
    """Load the scrape manifest (empty list if none exists)."""
    if not MANIFEST.exists():
        return []
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def scrape(target):
    """Collect `target` photos with Playwright. Safe to re-run (resumes)."""
    from playwright.sync_api import sync_playwright

    contact = os.environ.get("SCRAPER_CONTACT", "student research project")
    user_agent = f"DatasetResearchBot/0.1 ({contact}) playwright"
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    rows = read_manifest()
    done = {row["page_url"] for row in rows}
    hashes = [
        difference_hash(cv2.imread(str(IMAGE_DIR / row["file_name"])))
        for row in rows
    ]
    per_author = {}
    for row in rows:
        per_author[row["author"]] = per_author.get(row["author"], 0) + 1

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        context = browser.new_context(
            user_agent=user_agent, java_script_enabled=False
        )
        page = context.new_page()
        page.route("**/*", block_assets)
        listings = [list_category_files(page, c) for c in SEED_CATEGORIES]
        # Interleave categories so one category cannot dominate the dataset.
        queue = [p for group in zip_longest(*listings) for p in group if p]
        queue = [
            p for p in dict.fromkeys(queue)
            if p.lower().endswith((".jpg", ".jpeg"))
        ]
        print(f"{len(queue)} candidate files")

        write_header = not MANIFEST.exists()
        with MANIFEST.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            if write_header:
                writer.writeheader()
            for path in queue:
                if len(rows) >= target:
                    break
                if BASE_URL + path in done:
                    continue
                try:
                    meta = read_file_page(page, path)
                    if meta is None or not is_open_license(meta["license"]):
                        continue
                    if per_author.get(meta["author"], 0) >= MAX_PER_AUTHOR:
                        continue
                    response = polite_get(
                        context.request.get, meta["image_url"]
                    )
                    if not response.ok:
                        print(f"  HTTP {response.status}: {path}")
                        continue
                    buffer = np.frombuffer(response.body(), np.uint8)
                    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
                except Exception as error:  # one bad page must not stop a run
                    print(f"  skipped {path}: {error}")
                    continue
                if image is None or min(image.shape[:2]) < MIN_SHORT_SIDE:
                    continue
                value = difference_hash(image)
                if is_duplicate(value, hashes):
                    continue
                hashes.append(value)
                name = f"{len(rows) + 1:04d}.jpg"
                cv2.imwrite(str(IMAGE_DIR / name), image,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                row = {"file_name": name, **meta}
                writer.writerow(row)
                handle.flush()
                rows.append(row)
                per_author[meta["author"]] = (
                    per_author.get(meta["author"], 0) + 1
                )
                if len(rows) % 10 == 0:
                    print(f"{len(rows)}/{target} images", flush=True)
        browser.close()
    print(f"Done: {len(rows)} images in {IMAGE_DIR}")


# ------------------------------------------------------------------ annotation
def mask_to_annotation(mask, min_area=64):
    """Convert a boolean mask to COCO polygon segmentation, bbox and area.

    bbox and area are computed from the rasterised polygons, so all three
    fields describe exactly the same pixels. Returns None for empty masks.
    """
    height, width = mask.shape
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        approx = cv2.approxPolyDP(contour, 1.0, True)
        if len(approx) >= 3:
            # +0.5 moves pixel indices to pixel centres (COCO coordinates).
            polygons.append((approx.reshape(-1) + 0.5).tolist())
    if not polygons:
        return None
    rle = mask_utils.merge(mask_utils.frPyObjects(polygons, height, width))
    area = float(mask_utils.area(rle))
    if area < min_area:
        return None
    return {
        "segmentation": polygons,
        "bbox": [float(v) for v in mask_utils.toBbox(rle)],
        "area": area,
        "iscrowd": 0,
    }


def load_models(device):
    """Load Grounding DINO (boxes) and SAM (masks)."""
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        SamModel,
        SamProcessor,
    )

    det_processor = AutoProcessor.from_pretrained(DETECTOR_ID)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(
        DETECTOR_ID
    ).to(device).eval()
    sam_processor = SamProcessor.from_pretrained(SEGMENTER_ID)
    segmenter = SamModel.from_pretrained(SEGMENTER_ID).to(device).eval()
    return det_processor, detector, sam_processor, segmenter


def detect(image, processor, model, device, threshold):
    """Detect all classes in one text-prompted pass, then per-class NMS.

    Grounding DINO can return merged or partial phrases (for example "hard
    hat safety vest"). Those cannot be mapped to one category, so only exact
    class names are kept.
    """
    import torch
    from torchvision.ops import batched_nms

    prompt = " ".join(f"{name}." for name in CLASSES)
    inputs = processor(
        images=image, text=prompt, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    result = processor.post_process_grounded_object_detection(
        outputs,
        inputs["input_ids"],
        threshold=threshold,
        text_threshold=0.25,
        target_sizes=[image.shape[:2]],
    )[0]
    keep = [i for i, name in enumerate(result["text_labels"])
            if name in CLASSES]
    if not keep:
        return [], [], []
    boxes = result["boxes"][keep].cpu()
    scores = result["scores"][keep].cpu()
    labels = torch.tensor(
        [CLASSES.index(result["text_labels"][i]) + 1 for i in keep])
    order = batched_nms(boxes, scores, labels, 0.5)
    return (boxes[order].tolist(), scores[order].tolist(),
            labels[order].tolist())


def segment(image, boxes, processor, model, device):
    """Return one boolean mask per box, using SAM with box prompts."""
    import torch

    inputs = processor(
        images=image, input_boxes=[boxes], return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        outputs = model(
            pixel_values=inputs["pixel_values"],
            input_boxes=inputs["input_boxes"].float(),
            multimask_output=False,
        )
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )[0]
    return masks[:, 0].numpy().astype(bool)


def new_dataset(threshold):
    """Empty COCO structure."""
    return {
        "info": {
            "description": "Construction PPE pseudo-labels (not hand-checked)",
            "detector": DETECTOR_ID,
            "segmenter": SEGMENTER_ID,
            "box_threshold": threshold,
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": i, "name": n} for i, n in enumerate(CLASSES, start=1)
        ],
    }


def license_id(coco, name):
    """Return the COCO licence id for a licence name, adding it if new."""
    for entry in coco["licenses"]:
        if entry["name"] == name:
            return entry["id"]
    coco["licenses"].append({"id": len(coco["licenses"]) + 1, "name": name})
    return len(coco["licenses"])


def annotate(threshold):
    """Label every scraped image and write COCO JSON.

    Re-running resumes: images already in the output file are skipped.
    """
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    det_processor, detector, sam_processor, segmenter = load_models(device)
    if ANNOTATIONS.exists():
        coco = json.loads(ANNOTATIONS.read_text(encoding="utf-8"))
    else:
        coco = new_dataset(threshold)
    done = {image["file_name"] for image in coco["images"]}
    rows = [r for r in read_manifest() if r["file_name"] not in done]
    print(f"{len(done)} already labelled, {len(rows)} to do", flush=True)
    started = time.time()
    for count, row in enumerate(rows, start=1):
        bgr = cv2.imread(str(IMAGE_DIR / row["file_name"]))
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        image_id = len(coco["images"]) + 1
        coco["images"].append({
            "id": image_id,
            "file_name": row["file_name"],
            "width": width,
            "height": height,
            "license": license_id(coco, row["license"]),
            "author": row["author"],
            "coco_url": row["page_url"],
        })
        boxes, scores, labels = detect(
            image, det_processor, detector, device, threshold
        )
        if boxes:
            masks = segment(image, boxes, sam_processor, segmenter, device)
            for mask, score, label in zip(masks, scores, labels):
                annotation = mask_to_annotation(mask)
                if annotation is None:
                    continue
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1,
                    "image_id": image_id,
                    "category_id": label,
                    "score": round(score, 4),
                    **annotation,
                })
        if count % 5 == 0 or count == len(rows):
            # Write to a temp file first so an interrupt cannot corrupt it.
            temporary = ANNOTATIONS.with_suffix(".tmp")
            temporary.write_text(json.dumps(coco), encoding="utf-8")
            temporary.replace(ANNOTATIONS)
            rate = (time.time() - started) / count
            print(f"{count}/{len(rows)} images, {rate:.1f}s each, "
                  f"{len(coco['annotations'])} annotations", flush=True)
    validate(ANNOTATIONS)


# ------------------------------------------------------------------ validation
NUMBER_LIST = {"type": "array", "items": {"type": "number"}}
COCO_SCHEMA = {
    "type": "object",
    "required": ["images", "annotations", "categories"],
    "properties": {
        "images": {"type": "array", "minItems": 1, "items": {
            "type": "object",
            "required": ["id", "file_name", "width", "height"],
            "properties": {
                "id": {"type": "integer"},
                "file_name": {"type": "string"},
                "width": {"type": "integer", "minimum": 1},
                "height": {"type": "integer", "minimum": 1},
            },
        }},
        "annotations": {"type": "array", "minItems": 1, "items": {
            "type": "object",
            "required": ["id", "image_id", "category_id", "bbox", "area",
                         "segmentation", "iscrowd"],
            "properties": {
                "id": {"type": "integer", "minimum": 1},
                "image_id": {"type": "integer"},
                "category_id": {"type": "integer"},
                "bbox": {**NUMBER_LIST, "minItems": 4, "maxItems": 4},
                "area": {"type": "number", "exclusiveMinimum": 0},
                "segmentation": {"type": "array", "minItems": 1, "items": {
                    **NUMBER_LIST, "minItems": 6}},
                "iscrowd": {"enum": [0, 1]},
            },
        }},
        "categories": {"type": "array", "minItems": 1, "items": {
            "type": "object", "required": ["id", "name"]}},
    },
}


def validate(path):
    """Schema + referential + geometric checks. Raises ValueError on failure."""
    coco = json.loads(Path(path).read_text(encoding="utf-8"))
    jsonschema.validate(coco, COCO_SCHEMA)
    images = {i["id"]: i for i in coco["images"]}
    categories = {c["id"] for c in coco["categories"]}
    ids = [a["id"] for a in coco["annotations"]]
    errors = []
    if len(images) != len(coco["images"]):
        errors.append("duplicate image ids")
    if len(ids) != len(set(ids)):
        errors.append("duplicate annotation ids")
    for ann in coco["annotations"]:
        image = images.get(ann["image_id"])
        if image is None or ann["category_id"] not in categories:
            errors.append(f"annotation {ann['id']}: dangling reference")
            continue
        x, y, w, h = ann["bbox"]
        if (w <= 0 or h <= 0 or x < 0 or y < 0
                or x + w > image["width"] + 1e-3
                or y + h > image["height"] + 1e-3):
            errors.append(f"annotation {ann['id']}: bbox outside image")
        if any(len(p) % 2 for p in ann["segmentation"]):
            errors.append(f"annotation {ann['id']}: odd polygon length")
    if errors:
        raise ValueError("COCO validation failed: " + "; ".join(errors[:10]))
    COCO(str(path))  # the reference implementation must be able to index it
    print(f"VALID: {len(images)} images, {len(ids)} annotations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["scrape", "annotate", "validate"])
    parser.add_argument("--target", type=int, default=220)
    parser.add_argument("--threshold", type=float, default=0.35)
    args = parser.parse_args()
    if args.stage == "scrape":
        scrape(args.target)
    elif args.stage == "annotate":
        annotate(args.threshold)
    else:
        validate(ANNOTATIONS)


if __name__ == "__main__":
    main()
