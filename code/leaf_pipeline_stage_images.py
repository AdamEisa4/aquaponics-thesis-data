"""
Leaf Pipeline -- Stage-by-Stage Demo Images (for thesis Methods figure)
==========================================================================

What this is
------------
Runs the REAL detect_full_leaf_v3.py pipeline on ONE real drone photo and
saves a separate, full-resolution PNG after every processing stage, so the
figure shows genuine pipeline output rather than a reconstruction.

Every stage below calls the actual, unmodified pipeline functions, imported
directly -- nothing is reimplemented:
  - YOLO model path/conf/iou: same defaults as detect_full_leaf.parse_arguments()
    (lettuce_detector_v2/best.pt, conf=0.07, iou=0.4), and
    base.remove_duplicate_boxes() for de-duplication (duplicate_iou=0.35 default).
  - The per-plant color mask (stage 4) is base.get_full_color_lettuce_mask_v3()
    from detect_full_leaf_v3.py, called on the real crop.
  - The red-cap scale detection (stage 5) is base.get_scale_from_red_cap()
    from detect_full_leaf.py, called with a debug_dir so it writes its own
    genuine debug images (mask + detected-circle overlay) exactly as the
    real pipeline does when it calibrates scale for every image.

Output: one PNG per stage in OUT_DIR (no JPEG re-compression at any stage).

Usage:
    .venv/bin/python leaf_pipeline_stage_images.py [image_path] [out_dir]
"""

import os
import sys

import cv2
import numpy as np

import detect_full_leaf as base
from detect_full_leaf_v3 import get_full_color_lettuce_mask_v3

DEFAULT_IMAGE = "/Users/adameisa/Desktop/experiment3/cutexp3/2807/rightsystem/DJI_20260728111631_0798_D.JPG"
DEFAULT_OUT_DIR = "/Users/adameisa/Desktop/experiment3/cutexp3/leaf_pipeline_stage_demo"

MODEL_PATH = "/Users/adameisa/Desktop/PythonProject4/runs/detect/lettuce_detector_v2/weights/best.pt"
CONF = 0.07
IOU = 0.4
DUPLICATE_IOU = 0.35


def save(out_dir, stage_name, array):
    path = os.path.join(out_dir, stage_name + ".png")
    cv2.imwrite(path, array)
    print(f"  saved: {path}  shape={array.shape}")


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE
    out_dir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    print(f"Image: {image_path}")
    print(f"Output dir: {out_dir}")

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)
    img_h, img_w = image.shape[:2]
    filename = os.path.basename(image_path)

    # ---- Stage 1: original image ----
    save(out_dir, "01_original", image)

    # ---- Stage 5 data (computed early -- it's a full-image, not per-plant,
    # step): real red-cap detection, with its own genuine debug images ----
    cap_debug_dir = os.path.join(out_dir, "05_red_cap_debug_raw")
    px_per_cm = base.get_scale_from_red_cap(image, debug_dir=cap_debug_dir, filename=filename)
    print(f"  red-cap px_per_cm: {px_per_cm}")
    # Copy the real detection-overlay image (written by get_scale_from_red_cap
    # itself) up to the numbered stage name for consistency with the others.
    stem = os.path.splitext(filename)[0]
    detection_src = os.path.join(cap_debug_dir, f"{stem}_red_cap_detection.jpg")
    if os.path.isfile(detection_src):
        save(out_dir, "05_red_cap_detection", cv2.imread(detection_src))
    mask_src = os.path.join(cap_debug_dir, f"{stem}_red_cap_mask.jpg")
    if os.path.isfile(mask_src):
        save(out_dir, "05b_red_cap_mask", cv2.imread(mask_src))

    # ---- YOLO detection (real model, real thresholds) ----
    print(f"Loading YOLO model: {MODEL_PATH}")
    from ultralytics import YOLO
    model = YOLO(MODEL_PATH)
    results = model(image, conf=CONF, iou=IOU, verbose=False)
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        raise RuntimeError("No YOLO detections on this image -- pick a different demo image.")

    boxes_raw = r.boxes.data.cpu().numpy()
    before_count = len(boxes_raw)
    boxes_raw = base.remove_duplicate_boxes(boxes_raw, iou_threshold=DUPLICATE_IOU)
    print(f"  YOLO boxes: {before_count} -> {len(boxes_raw)} after de-duplication")

    # ---- Stage 2: image with all YOLO boxes drawn ----
    vis_boxes = image.copy()
    for box in boxes_raw:
        x1, y1, x2, y2 = map(int, box[:4])
        conf_score = float(box[4])
        cv2.rectangle(vis_boxes, (x1, y1), (x2, y2), (255, 0, 255), 4)
        cv2.putText(vis_boxes, f"{conf_score:.2f}", (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3)
    save(out_dir, "02_yolo_boxes", vis_boxes)

    # ---- Pick one plant box (highest confidence) for stages 3-4 ----
    best = max(boxes_raw, key=lambda b: b[4])
    x1, y1, x2, y2 = map(int, best[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)
    print(f"  chosen plant box: ({x1},{y1})-({x2},{y2})  conf={best[4]:.3f}")

    roi = image[y1:y2, x1:x2]

    # ---- Stage 3: crop of one plant ----
    save(out_dir, "03_plant_crop", roi)

    # ---- Stage 4: its color/HSV mask (real get_full_color_lettuce_mask_v3) ----
    full_mask, green_seed = get_full_color_lettuce_mask_v3(roi)
    save(out_dir, "04a_plant_color_mask", full_mask)
    save(out_dir, "04b_plant_green_seed", green_seed)

    overlay = roi.copy()
    overlay[full_mask > 0] = (0, 255, 0)
    overlay_blend = cv2.addWeighted(overlay, 0.4, roi, 0.6, 0)
    save(out_dir, "04c_plant_mask_overlay", overlay_blend)

    print(f"\nDone. All stage images written to: {out_dir}")


if __name__ == "__main__":
    main()
