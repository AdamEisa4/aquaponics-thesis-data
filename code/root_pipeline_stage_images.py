"""
Root Pipeline -- Stage-by-Stage Demo Images (for thesis Methods figure)
==========================================================================

What this is
------------
Runs the REAL experiment-3 root pipeline on ONE real root photo and saves
a separate, full-resolution PNG after every processing stage, so the
figure shows genuine pipeline output rather than a reconstruction.

Nothing here reinvents the segmentation logic: the YOLO model path and
confidence threshold are imported directly from root_additional_metrics_exp3.py
(MODEL_PATH, CONF_THRESHOLD), and the box-selection / mask-building code in
build_masks_with_stages() below is copied VERBATIM, line-for-line, from that
file's segment_root() -- the only change is inserting cv2.imwrite() calls
between the existing lines to capture each intermediate array before it's
overwritten by the next operation. The skeleton stage (stage 8) calls the
REAL compute_solidity() / compute_structural_metrics() / save_debug_visualization()
functions from root_additional_metrics_exp3.py directly (imported, not
duplicated) -- their code doesn't need duplicating since they're already
importable standalone functions.

Output: one PNG per stage in OUT_DIR, numbered in pipeline order (no
JPEG re-compression at any stage -- everything is written as PNG).

Usage:
    .venv/bin/python root_pipeline_stage_images.py [image_path] [out_dir]
"""

import os
import sys

import cv2
import numpy as np

from root_additional_metrics_exp3 import (
    MODEL_PATH, CONF_THRESHOLD,
    compute_solidity, compute_structural_metrics, save_debug_visualization,
)

DEFAULT_IMAGE = "/Users/adameisa/Desktop/experiment3/roots/2807/rightsystem/board5/a2.jpeg"
DEFAULT_OUT_DIR = "/Users/adameisa/Desktop/experiment3/roots/pipeline_stage_demo"

# pixels_per_cm for this image's date (2807), from calibrate_scale_exp3.py's
# output table -- needed only for stage 8's cm-based labels, not for any of
# the mask-building stages (1-7), which are purely pixel-space.
PIXELS_PER_CM_2807 = 109.71428571428571


def save(out_dir, stage_name, array):
    path = os.path.join(out_dir, stage_name + ".png")
    cv2.imwrite(path, array)
    print(f"  saved: {path}  shape={array.shape}")


def build_masks_with_stages(image, model, out_dir):
    """Identical logic to root_additional_metrics_exp3.segment_root(),
    with save() calls inserted between the existing lines to capture each
    intermediate stage. Every line of actual computation below is copied
    unchanged from that function."""
    img_h, img_w = image.shape[:2]

    # ---- Stage 1: original image ----
    save(out_dir, "01_original", image)

    # ---- YOLO detection (real model, real threshold) ----
    results = model(image, conf=CONF_THRESHOLD, verbose=False)
    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        raise RuntimeError("No YOLO detection on this image -- pick a different demo image.")

    boxes = result.boxes
    best_idx = int(np.argmax(boxes.conf.cpu().numpy()))
    best_box = boxes[best_idx]

    x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)
    conf = float(best_box.conf[0])
    print(f"  YOLO best box: ({x1},{y1})-({x2},{y2})  conf={conf:.3f}")

    # ---- Stage 2: image with the YOLO box drawn ----
    vis_box = image.copy()
    cv2.rectangle(vis_box, (int(x1), int(y1)), (int(x2), int(y2)), (0, 140, 255), 6)
    cv2.putText(vis_box, f"YOLO conf={conf:.2f}", (int(x1), max(50, int(y1) - 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 140, 255), 5)
    save(out_dir, "02_yolo_box", vis_box)

    margin = 5
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(img_w, x2 + margin)
    y2 = min(img_h, y2 + margin)

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        raise RuntimeError("Empty crop -- pick a different demo image.")

    # ---- Stage 3: crop (box + 5px margin) ----
    save(out_dir, "03_crop_with_margin", crop)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    H, S, V = cv2.split(hsv)
    L, A, B = cv2.split(lab)

    mask_body = (
        (B > 140) &
        (L > 90) &
        (A > 110) &
        (A < 155)
    ).astype(np.uint8) * 255

    mask_white = (
        (L > 170) &
        (S < 100)
    ).astype(np.uint8) * 255

    _, mask_gray_bright = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

    # ---- Stage 4: the three sub-masks, separately ----
    save(out_dir, "04a_submask_body_LAB", mask_body)
    save(out_dir, "04b_submask_white", mask_white)
    save(out_dir, "04c_submask_bright", mask_gray_bright)

    mask_crop = cv2.bitwise_or(mask_body, mask_white)
    mask_crop = cv2.bitwise_or(mask_crop, mask_gray_bright)

    # ---- Stage 5: combined mask after OR ----
    save(out_dir, "05_mask_combined_or", mask_crop)

    red_mask = (
        (((H < 10) | (H > 170)) & (S > 80) & (V > 50))
    ).astype(np.uint8) * 255
    mask_crop[red_mask > 0] = 0

    _, not_dark = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY)
    mask_crop = cv2.bitwise_and(mask_crop, not_dark)

    kernel = np.ones((2, 2), np.uint8)
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_CLOSE, kernel, iterations=1)

    # ---- Stage 6: after red-cap exclusion + dark-pixel removal + morphological open/close ----
    save(out_dir, "06_mask_cleaned_dark_morph", mask_crop)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_crop, connectivity=8)
    clean_mask_crop = np.zeros_like(mask_crop)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 8:
            continue
        clean_mask_crop[labels == i] = 255

    # ---- Stage 7: final mask, after removing components < 8px ----
    save(out_dir, "07_mask_final", clean_mask_crop)

    full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = clean_mask_crop

    return clean_mask_crop, full_mask, (x1, y1, x2, y2)


def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMAGE
    out_dir = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT_DIR
    os.makedirs(out_dir, exist_ok=True)

    print(f"Image: {image_path}")
    print(f"Output dir: {out_dir}")

    from ultralytics import YOLO
    print(f"Loading YOLO model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)

    clean_mask_crop, full_mask, box = build_masks_with_stages(image, model, out_dir)

    # ---- Stage 8: skeleton (real compute_solidity / compute_structural_metrics
    # / save_debug_visualization from root_additional_metrics_exp3.py) ----
    solidity_result = compute_solidity(clean_mask_crop, PIXELS_PER_CM_2807)
    structural = compute_structural_metrics(
        clean_mask_crop, PIXELS_PER_CM_2807, solidity_result["convex_hull_area_cm2"]
    )
    save_debug_visualization(
        os.path.join(out_dir, "08_skeleton_debug.png"),
        clean_mask_crop, structural, solidity_result, browning=None,
    )
    print(f"  saved: {os.path.join(out_dir, '08_skeleton_debug.png')}")

    print(f"\nDone. All stage images written to: {out_dir}")


if __name__ == "__main__":
    main()
