#!/usr/bin/env python3
"""
Lettuce Leaf Image Analysis Pipeline - Full-Color Mask Edition
===============================================================

This is a separate experimental version derived from detect.py.
The original detect.py is intentionally left unchanged.
What this code does:
--------------------
This script analyzes lettuce images from the aquaponics experiment.

Main steps:
-----------
1. Load a YOLO model for lettuce detection.
2. Detect lettuce plants in each image.
3. Remove only clearly overlapping duplicate detections.
4. Detect the red calibration cap and calculate pixels-per-cm.
5. Save red cap debug images to verify the calibration object.
6. If YOLO segmentation masks are not available, use green pixels as reliable
   foreground seeds and expand the mask to connected green, pale-green, yellow,
   and brown lettuce tissue inside each YOLO bounding box.
7. Extract image-based plant features.
8. Save a separate CSV file for each date/system folder.

Folder structure expected:
--------------------------
Main experiment folder:
experiment 1/cutted_exp1/

Inside it:
0406/
    left/
    right/
1006/
    left/
    right/

Example input folder:
---------------------
/Users/adameisa/Desktop/experiment 1/cutted_exp1/0406/left

The code extracts:
------------------
date   = 0406
system = left

Output CSV:
-----------
leaf_results_fullmask_0406_left.csv

It is saved inside the same input folder:
----------------------------------------
/Users/adameisa/Desktop/experiment 1/cutted_exp1/0406/left/leaf_results_fullmask_0406_left.csv

This prevents overwriting results when running left and right separately.

Measured features:
------------------
- Leaf area in cm²
- Solidity
- Necrosis percentage
- RGB mean values
- HSV mean values
- Lab mean values
- ExG index
- VARI index

Outputs:
--------
1. CSV file with leaf measurements.
2. mask_visualizations_full_leaf folder:
   - Green overlay: reliable green seed pixels.
   - Orange overlay: yellow/brown/pale lettuce pixels added by mask expansion.
3. red_cap_debug_full_leaf folder:
   - Red cap mask image.
   - Red cap detection image with circle and px/cm value.

How to run:
-----------
From Terminal:

cd /Users/adameisa/Desktop/PythonProject4

python3 detect_full_leaf.py

Or with specific folder:

python3 detect_full_leaf.py \
  --input_dir "/Users/adameisa/Desktop/experiment 1/cutted_exp1/0406/left"

For right system:

python3 detect_full_leaf.py \
  --input_dir "/Users/adameisa/Desktop/experiment 1/cutted_exp1/0406/right"

Using virtual environment:

/Users/adameisa/Desktop/PythonProject4/.venv/bin/python /Users/adameisa/Desktop/PythonProject4/detect_full_leaf.py \
  --input_dir "/Users/adameisa/Desktop/experiment 1/cutted_exp1/0406/left"
"""

import cv2
import numpy as np
import pandas as pd
import os
import argparse
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO


# =====================================================
# 1. Settings
# =====================================================

# Real red cap diameter in cm
REAL_CAP_DIAMETER_CM = 3.0

# Default scale if red cap is not detected
DEFAULT_PIXELS_PER_CM = 50.0

# Minimum leaf area to keep
MIN_AREA_CM2 = 5.0


# =====================================================
# 2. Arguments
# =====================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Aquaponics Lettuce Phenotyping Pipeline with full-color lettuce masks"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="/Users/adameisa/Desktop/PythonProject4/runs/detect/lettuce_detector_v2/weights/best.pt",
        help="Path to the YOLO model"
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        default="/Users/adameisa/Desktop/experiment 1/cutted_exp1/1006/left",
        help="Directory containing images"
    )

    parser.add_argument(
        "--output_csv",
        type=str,
        default="auto",
        help="Output CSV filename. Use 'auto' to create filename from date and system."
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.07,
        help="YOLO confidence threshold"
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.4,
        help="YOLO NMS IoU threshold"
    )

    parser.add_argument(
        "--duplicate_iou",
        type=float,
        default=0.35,
        help="Remove duplicate boxes if IoU is above this value"
    )

    parser.add_argument(
        "--min_area",
        type=float,
        default=5.0,
        help="Minimum leaf area in cm2 to keep"
    )

    return parser.parse_args()


# =====================================================
# 3. Extract date and system from folder path
# =====================================================

def extract_date_system_from_input_dir(input_dir):
    """
    Extract date and system from folder path.

    Example:
    /Users/adameisa/Desktop/experiment 1/cutted_exp1/0406/left

    date   = 0406
    system = left
    """
    path = Path(input_dir)

    system_id = path.name.lower()
    date_str = path.parent.name

    if system_id not in ["left", "right"]:
        system_id = "Unknown"

    return date_str, system_id


def get_output_csv_path(input_dir, output_csv):
    """
    Create output CSV path.

    If output_csv == 'auto', save inside input_dir with date and system name.

    Example:
    input_dir = /Users/adameisa/Desktop/experiment 1/cutted_exp1/0406/left

    output:
    /Users/adameisa/Desktop/experiment 1/cutted_exp1/0406/left/leaf_results_fullmask_0406_left.csv
    """
    date_str, system_id = extract_date_system_from_input_dir(input_dir)

    if output_csv == "auto":
        output_csv = f"leaf_results_fullmask_{date_str}_{system_id}.csv"

    output_path = os.path.join(input_dir, output_csv)

    return output_path


# =====================================================
# 4. Box utilities
# =====================================================

def box_iou(box1, box2):
    """
    Calculate IoU between two bounding boxes.

    Box format:
    [x1, y1, x2, y2]
    """
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    inter_width = max(0, x_right - x_left)
    inter_height = max(0, y_bottom - y_top)
    inter_area = inter_width * inter_height

    box1_area = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    box2_area = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


def remove_duplicate_boxes(boxes, iou_threshold=0.35):
    """
    Remove duplicate detections.

    Keeps the box with the highest confidence when two boxes overlap strongly.
    This is safer than aggressive merging.
    """
    if boxes is None or len(boxes) == 0:
        return boxes

    # YOLO boxes format:
    # x1, y1, x2, y2, confidence, class
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)

    kept_boxes = []

    for box in boxes:
        duplicate = False

        for kept_box in kept_boxes:
            iou = box_iou(box[:4], kept_box[:4])

            if iou > iou_threshold:
                duplicate = True
                break

        if not duplicate:
            kept_boxes.append(box)

    return np.array(kept_boxes)


# =====================================================
# 4b. Full-color lettuce mask for detection-only models
# =====================================================

def keep_components_connected_to_seed(candidate_mask, seed_mask):
    """
    Keep only candidate components that touch the reliable green seed.

    This prevents isolated yellow/brown objects elsewhere in the YOLO box from
    being treated as part of the lettuce merely because their color is similar.
    """
    candidate_binary = (candidate_mask > 0).astype(np.uint8)
    seed_binary = (seed_mask > 0).astype(np.uint8)

    if cv2.countNonZero(candidate_binary) == 0:
        return np.zeros_like(candidate_mask)

    connection_seed = cv2.dilate(
        seed_binary,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1
    )

    component_count, labels = cv2.connectedComponents(
        candidate_binary,
        connectivity=8
    )

    kept = np.zeros_like(candidate_binary)

    for component_id in range(1, component_count):
        component = labels == component_id

        if np.any(component & (connection_seed > 0)):
            kept[component] = 1

    return kept * 255


def get_full_color_lettuce_mask(roi_bgr):
    """
    Build a lettuce mask that includes non-green leaf tissue.

    The previous fallback kept only HSV-green pixels. Here, green pixels remain
    the reliable seed, while nearby connected pixels with plausible leaf colors
    are added. The broad candidate range covers green, pale green, yellow, and
    brown tissue, while excluding typical white foam, gray pipe, black holes,
    and the highly saturated red calibration cap.

    Returns:
        full_mask: full-color lettuce mask (0 or 255)
        green_seed: original reliable green seed mask (0 or 255)
    """
    if roi_bgr is None:
        empty = np.zeros((0, 0), dtype=np.uint8)
        return empty, empty

    if roi_bgr.size == 0:
        empty = np.zeros(roi_bgr.shape[:2], dtype=np.uint8)
        return empty, empty

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h_channel, s_channel, v_channel = cv2.split(hsv)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    _, a_lab_channel, b_lab_channel = cv2.split(lab)

    b_channel = roi_bgr[:, :, 0].astype(np.int16)
    g_channel = roi_bgr[:, :, 1].astype(np.int16)
    r_channel = roi_bgr[:, :, 2].astype(np.int16)

    # Reliable plant seed: deliberately conservative and still mainly green.
    green_seed = cv2.inRange(
        hsv,
        np.array([30, 35, 30]),
        np.array([100, 255, 255])
    )
    reliable_green = (
        (green_seed > 0)
        & (a_lab_channel <= 125)
        & (b_lab_channel >= 145)
        & (g_channel >= r_channel - 3)
        & (g_channel >= b_channel + 8)
    )
    green_seed = reliable_green.astype(np.uint8) * 255

    seed_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    green_seed = cv2.morphologyEx(
        green_seed,
        cv2.MORPH_OPEN,
        seed_kernel,
        iterations=1
    )
    green_seed = cv2.morphologyEx(
        green_seed,
        cv2.MORPH_CLOSE,
        seed_kernel,
        iterations=1
    )

    # Broad color family for lettuce tissue, including chlorotic and necrotic
    # regions. Low-saturation bright foam and low-saturation gray/black objects
    # are intentionally excluded below.
    green_or_yellow = (
        (h_channel >= 20)
        & (h_channel <= 105)
        & (s_channel >= 26)
        & (v_channel >= 25)
        & (a_lab_channel <= 132)
    )
    yellow_or_brown = (
        (h_channel >= 5)
        & (h_channel < 35)
        & (s_channel >= 35)
        & (v_channel >= 25)
        & (a_lab_channel <= 134)
    )

    likely_white_or_gray_background = (
        ((s_channel < 24) & (v_channel > 80))
        | ((s_channel < 32) & (v_channel > 185))
    )
    likely_dark_neutral_background = (s_channel < 22) & (v_channel < 85)
    likely_red_cap = (
        ((h_channel < 5) | (h_channel > 170))
        & (s_channel > 90)
        & (v_channel > 60)
    )

    # Yellow lettuce stays chromatically close to its green tissue in Lab even
    # when brightness changes. Wood, foam, and gray pipe are usually much
    # farther from the median green-seed chroma.
    if cv2.countNonZero(green_seed) > 0:
        seed_ab = lab[green_seed > 0, 1:3].astype(np.float32)
        median_seed_a, median_seed_b = np.median(seed_ab, axis=0)
        chroma_distance = np.sqrt(
            (a_lab_channel.astype(np.float32) - median_seed_a) ** 2
            + (b_lab_channel.astype(np.float32) - median_seed_b) ** 2
        )
        green_or_yellow &= chroma_distance <= 27.0
        yellow_or_brown &= chroma_distance <= 30.0
    else:
        chroma_distance = np.full(green_seed.shape, np.inf, dtype=np.float32)

    # The relative G/R check is an additional guard against reddish wood.
    yellow_or_brown &= g_channel >= (r_channel - 22)

    broad_candidate = green_or_yellow | yellow_or_brown
    broad_candidate &= ~likely_white_or_gray_background
    broad_candidate &= ~likely_dark_neutral_background
    broad_candidate &= ~likely_red_cap

    candidate_mask = broad_candidate.astype(np.uint8) * 255

    if cv2.countNonZero(green_seed) == 0:
        # Conservative fallback for an unusual detection without green pixels.
        # Keep only the largest plausible color component rather than the bbox.
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (candidate_mask > 0).astype(np.uint8),
            connectivity=8
        )

        if component_count <= 1:
            return np.zeros_like(candidate_mask), green_seed

        largest_component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        full_mask = (labels == largest_component).astype(np.uint8) * 255
        return full_mask, green_seed

    # Limit color expansion to the neighborhood of actual green plant pixels.
    # The adaptive distance is large enough for yellow leaf margins but blocks
    # distant wood/pipe/background regions inside a loose YOLO rectangle.
    roi_h, roi_w = green_seed.shape
    growth_distance = float(np.clip(0.12 * min(roi_h, roi_w), 20, 80))
    distance_from_green = cv2.distanceTransform(
        (green_seed == 0).astype(np.uint8),
        cv2.DIST_L2,
        5
    )
    candidate_mask[distance_from_green > growth_distance] = 0

    # Truly brown tissue can be more red than the yellow-leaf rule above. Keep
    # it only when it lies directly beside reliable green tissue; this includes
    # necrotic spots without allowing a connected wooden frame to spread.
    brown_growth_distance = float(np.clip(0.02 * min(roi_h, roi_w), 6, 14))
    close_brown_tissue = (
        (h_channel >= 5)
        & (h_channel < 30)
        & (s_channel >= 35)
        & (v_channel >= 20)
        & (a_lab_channel <= 150)
        & (chroma_distance <= 48.0)
        & (distance_from_green <= brown_growth_distance)
    )
    candidate_mask[close_brown_tissue] = 255

    candidate_mask = cv2.bitwise_or(candidate_mask, green_seed)
    candidate_mask = cv2.morphologyEx(
        candidate_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1
    )
    candidate_mask = cv2.morphologyEx(
        candidate_mask,
        cv2.MORPH_OPEN,
        seed_kernel,
        iterations=1
    )

    full_mask = keep_components_connected_to_seed(
        candidate_mask,
        green_seed
    )
    full_mask = cv2.bitwise_or(full_mask, green_seed)

    return full_mask, green_seed


# =====================================================
# 5. Red cap scale calibration + debug images
# =====================================================

def get_scale_from_red_cap(image, debug_dir=None, filename="image"):
    """
    Detect the red calibration cap and calculate pixels per cm.

    Also saves:
    1. red cap binary mask
    2. image with detected cap circle and px/cm value
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Red color range in HSV
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    red_mask = mask1 + mask2

    # Clean noise
    kernel = np.ones((5, 5), np.uint8)

    red_mask_clean = cv2.morphologyEx(
        red_mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    red_mask_clean = cv2.morphologyEx(
        red_mask_clean,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    contours, _ = cv2.findContours(
        red_mask_clean,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    debug_image = image.copy()

    if debug_dir is not None:
        os.makedirs(debug_dir, exist_ok=True)

        mask_path = os.path.join(
            debug_dir,
            os.path.splitext(filename)[0] + "_red_cap_mask.jpg"
        )

        cv2.imwrite(mask_path, red_mask_clean)

    if not contours:
        if debug_dir is not None:
            out_path = os.path.join(
                debug_dir,
                os.path.splitext(filename)[0] + "_red_cap_NOT_FOUND.jpg"
            )

            cv2.putText(
                debug_image,
                "Red cap NOT found",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3
            )

            cv2.imwrite(out_path, debug_image)

        return None

    # Use largest red object as cap
    c = max(contours, key=cv2.contourArea)

    (cx, cy), radius = cv2.minEnclosingCircle(c)

    diameter_pixels = radius * 2

    if diameter_pixels < 10:
        if debug_dir is not None:
            out_path = os.path.join(
                debug_dir,
                os.path.splitext(filename)[0] + "_red_cap_TOO_SMALL.jpg"
            )

            cv2.putText(
                debug_image,
                "Red object too small",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3
            )

            cv2.imwrite(out_path, debug_image)

        return None

    pixels_per_cm = diameter_pixels / REAL_CAP_DIAMETER_CM

    # Draw circle around detected cap
    cv2.circle(
        debug_image,
        (int(cx), int(cy)),
        int(radius),
        (0, 255, 255),
        3
    )

    # Draw center point
    cv2.circle(
        debug_image,
        (int(cx), int(cy)),
        5,
        (255, 0, 0),
        -1
    )

    cv2.putText(
        debug_image,
        f"Red cap detected | {pixels_per_cm:.2f} px/cm",
        (max(10, int(cx) - 180), max(30, int(cy) - int(radius) - 15)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    if debug_dir is not None:
        overlay_path = os.path.join(
            debug_dir,
            os.path.splitext(filename)[0] + "_red_cap_detection.jpg"
        )

        cv2.imwrite(overlay_path, debug_image)

    return pixels_per_cm


# =====================================================
# 6. Necrosis analysis
# =====================================================

def analyze_necrosis(roi_bgr, mask_binary):
    """
    Estimate necrosis percentage inside the plant area.
    Necrosis is approximated using yellow/brown HSV range.
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    lower_necro = np.array([10, 50, 50])
    upper_necro = np.array([30, 255, 200])

    necro_mask = cv2.inRange(hsv, lower_necro, upper_necro)

    combined_mask = cv2.bitwise_and(
        necro_mask,
        necro_mask,
        mask=mask_binary
    )

    necro_pixels = cv2.countNonZero(combined_mask)
    total_plant_pixels = cv2.countNonZero(mask_binary)

    if total_plant_pixels == 0:
        return 0.0

    return (necro_pixels / total_plant_pixels) * 100.0


# =====================================================
# 7. Solidity calculation
# =====================================================
# NOTE: superseded by get_shape_metrics() below, which computes solidity
# plus compactness/circularity/extent from the same contour. Kept here
# unused, in case anything else in your codebase still imports it.

def get_clean_solidity(pixel_area, mask_binary):
    """
    Clean the mask and calculate solidity.

    Solidity = plant area / convex hull area
    """
    kernel = np.ones((5, 5), np.uint8)

    mask_cleaned = cv2.morphologyEx(
        mask_binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    mask_cleaned = cv2.morphologyEx(
        mask_cleaned,
        cv2.MORPH_OPEN,
        kernel
    )

    contours, _ = cv2.findContours(
        mask_cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if contours:
        c = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)

    return 0.0


# =====================================================
# 7b. Extra shape metrics: compactness, circularity, extent
# =====================================================
#
# NEW (added to complement solidity):
# - Compactness  = perimeter^2 / area          (higher = more elongated/irregular outline)
# - Circularity  = 4*pi*area / perimeter^2     (1.0 = perfect circle, lower = less round)
# - Extent       = mask area / bounding-box area
#
# These reuse the same contour/hull already computed for solidity, so this is
# essentially free extra information from the same mask.

def get_shape_metrics(pixel_area, mask_binary, bbox_w, bbox_h):
    """
    Compute solidity, compactness, circularity, and extent from the plant mask.

    bbox_w, bbox_h: width and height of the YOLO bounding box (used for 'extent').
    """
    kernel = np.ones((5, 5), np.uint8)

    mask_cleaned = cv2.morphologyEx(mask_binary, cv2.MORPH_CLOSE, kernel)
    mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        mask_cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    solidity = 0.0
    compactness = 0.0
    circularity = 0.0

    if contours:
        c = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        perimeter = cv2.arcLength(c, True)

        if hull_area > 0:
            solidity = pixel_area / hull_area

        if pixel_area > 0 and perimeter > 0:
            compactness = (perimeter ** 2) / pixel_area
            circularity = (4 * np.pi * pixel_area) / (perimeter ** 2)

    bbox_area = bbox_w * bbox_h
    extent = (pixel_area / bbox_area) if bbox_area > 0 else 0.0

    return {
        "solidity": solidity,
        "compactness": compactness,
        "circularity": circularity,
        "extent": extent,
    }


# =====================================================
# 8. CSV saving
# =====================================================

def save_csv_robust(df, csv_path):
    """
    Save CSV.
    If file is open in Excel and locked, save with timestamp.
    """
    try:
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"CSV saved: {csv_path}")

    except PermissionError:
        alt_path = (
            os.path.splitext(csv_path)[0]
            + f"_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )

        print(
            f"[Warning] File is locked, maybe open in Excel. "
            f"Saving as: {os.path.basename(alt_path)}"
        )

        df.to_csv(alt_path, index=False, encoding="utf-8-sig")


# =====================================================
# 9. Save lettuce visualization
# =====================================================

def save_vis(vis_img, vis_dir, filename):
    """
    Save image with detected lettuce masks and bounding boxes.
    """
    out_path = os.path.join(
        vis_dir,
        os.path.splitext(filename)[0] + "_mask_vis.jpg"
    )

    cv2.imwrite(out_path, vis_img)

    print(f"  -> Mask visualization saved: {out_path}")


# =====================================================
# 10. Main pipeline
# =====================================================

def main():
    args = parse_arguments()

    if not os.path.isdir(args.input_dir):
        raise NotADirectoryError(f"Input folder not found: {args.input_dir}")

    date_from_path, system_from_path = extract_date_system_from_input_dir(args.input_dir)

    print(f"Detected date from path: {date_from_path}")
    print(f"Detected system from path: {system_from_path}")

    print(f"Loading YOLO model from: {args.model}")
    model = YOLO(args.model)

    vis_dir = os.path.join(args.input_dir, "mask_visualizations_full_leaf")
    os.makedirs(vis_dir, exist_ok=True)

    cap_debug_dir = os.path.join(args.input_dir, "red_cap_debug_full_leaf")
    os.makedirs(cap_debug_dir, exist_ok=True)

    results_data = []

    global_plant_id = 1

    image_files = [
        f for f in os.listdir(args.input_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    image_files = sorted(image_files)

    print(f"Found {len(image_files)} images in {args.input_dir}.")

    for filename in image_files:
        print(f"\nProcessing {filename}...")

        img_path = os.path.join(args.input_dir, filename)
        img = cv2.imread(img_path)

        if img is None:
            print(f"  -> Failed to read {filename}")
            continue

        img_h, img_w = img.shape[:2]

        vis_img = img.copy()

        # =====================================================
        # 10.1 Scale calibration from red cap
        # =====================================================

        px_per_cm = get_scale_from_red_cap(
            img,
            debug_dir=cap_debug_dir,
            filename=filename
        )

        if px_per_cm is not None:
            scale_source = "Detected"
            print(f"  -> Red cap scale detected: {px_per_cm:.2f} px/cm")
        else:
            print("  -> Warning: No red cap found. Using default px/cm.")
            px_per_cm = DEFAULT_PIXELS_PER_CM
            scale_source = "Default"

        # =====================================================
        # 10.2 Run YOLO
        # =====================================================

        results = model(
            img,
            conf=args.conf,
            iou=args.iou,
            verbose=False
        )

        # =====================================================
        # 10.3 Date and system from folder path
        # =====================================================

        date_str = date_from_path
        system_id = system_from_path

        # =====================================================
        # 10.4 Process detections
        # =====================================================

        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                print("  -> No YOLO detections.")
                continue

            has_masks = r.masks is not None

            if not has_masks:
                print(
                    "  -> Detection-only model: expanding green seeds to "
                    "connected full-color lettuce tissue."
                )

            boxes = r.boxes.data.cpu().numpy()

            before_count = len(boxes)

            boxes = remove_duplicate_boxes(
                boxes,
                iou_threshold=args.duplicate_iou
            )

            after_count = len(boxes)

            if after_count < before_count:
                print(f"  -> Removed duplicate boxes: {before_count} -> {after_count}")

            masks_data = r.masks.data.cpu().numpy() if has_masks else None

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box[:4])
                conf_score = float(box[4])

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img_w, x2)
                y2 = min(img_h, y2)

                roi = img[y1:y2, x1:x2]

                if roi.size == 0:
                    continue

                # =====================================================
                # 10.5 Get plant mask
                # =====================================================

                if has_masks and masks_data is not None and i < len(masks_data):
                    mask_resized = cv2.resize(
                        masks_data[i],
                        (img_w, img_h)
                    )

                    mask_binary = (mask_resized > 0.5).astype(np.uint8)
                    roi_mask = mask_binary[y1:y2, x1:x2]
                    green_seed_roi = roi_mask.copy()
                    mask_method = "YOLO segmentation mask"

                else:
                    roi_mask, green_seed_roi = get_full_color_lettuce_mask(roi)
                    mask_method = "Connected full-color mask from green seed"

                    mask_binary = np.zeros(img.shape[:2], dtype=np.uint8)
                    mask_binary[y1:y2, x1:x2] = roi_mask

                green_seed_pixels = cv2.countNonZero(green_seed_roi)
                full_mask_pixels = cv2.countNonZero(roi_mask)

                if green_seed_pixels > 0:
                    mask_expansion_pct = (
                        (full_mask_pixels - green_seed_pixels)
                        / green_seed_pixels
                    ) * 100.0
                else:
                    mask_expansion_pct = 0.0

                pixel_area = int(np.sum(roi_mask > 0))
                area_cm2 = pixel_area / (px_per_cm ** 2)

                # Skip very small detections/noise
                if area_cm2 < args.min_area:
                    continue

                # =====================================================
                # 10.6 Visualization
                # =====================================================

                overlay = vis_img.copy()

                green_seed_binary = np.zeros(img.shape[:2], dtype=np.uint8)
                green_seed_binary[y1:y2, x1:x2] = green_seed_roi

                expanded_binary = cv2.bitwise_and(
                    mask_binary,
                    cv2.bitwise_not(green_seed_binary)
                )

                # Green = reliable original seed; orange = added non-green
                # lettuce tissue. This makes visual validation straightforward.
                overlay[green_seed_binary > 0] = (0, 200, 0)
                overlay[expanded_binary > 0] = (0, 165, 255)

                vis_img = cv2.addWeighted(
                    overlay,
                    0.35,
                    vis_img,
                    0.65,
                    0
                )

                cv2.rectangle(
                    vis_img,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 255),
                    2
                )

                label = (
                    f"#{global_plant_id} {area_cm2:.1f}cm2 "
                    f"+{mask_expansion_pct:.0f}%"
                )

                cv2.putText(
                    vis_img,
                    label,
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                # =====================================================
                # 10.7 Feature extraction
                # =====================================================

                shape_metrics = get_shape_metrics(
                    pixel_area,
                    mask_binary,
                    bbox_w=(x2 - x1),
                    bbox_h=(y2 - y1)
                )
                solidity = shape_metrics["solidity"]
                compactness = shape_metrics["compactness"]
                circularity = shape_metrics["circularity"]
                extent = shape_metrics["extent"]

                # Every color calculation, including necrosis, uses the same
                # full lettuce mask. Background inside the YOLO box is excluded.
                necrosis_pct = analyze_necrosis(roi, roi_mask)

                # RGB mean
                mean_val = cv2.mean(roi, mask=roi_mask)
                B_mean, G_mean, R_mean = mean_val[:3]

                # ExG and VARI
                roi_f = roi.astype(np.float32)
                m = roi_mask.astype(bool)

                if m.any():
                    B_px = roi_f[:, :, 0][m]
                    G_px = roi_f[:, :, 1][m]
                    R_px = roi_f[:, :, 2][m]

                    exg_value = float(np.mean(2 * G_px - R_px - B_px))

                    denom = G_px + R_px - B_px
                    denom[denom == 0] = 1e-6

                    vari_value = float(np.mean((G_px - R_px) / denom))

                    # =====================================================
                    # NEW: extra RGB vegetation indices (same masked pixels
                    # as ExG/VARI above, just different combinations of R/G/B)
                    # =====================================================

                    # GLI - Green Leaf Index
                    gli_denom = (2 * G_px + R_px + B_px)
                    gli_denom[gli_denom == 0] = 1e-6
                    gli_value = float(np.mean((2 * G_px - R_px - B_px) / gli_denom))

                    # NGRDI - Normalized Green-Red Difference Index
                    ngrdi_denom = (G_px + R_px)
                    ngrdi_denom[ngrdi_denom == 0] = 1e-6
                    ngrdi_value = float(np.mean((G_px - R_px) / ngrdi_denom))

                    # MGRVI - Modified Green-Red Vegetation Index
                    mgrvi_denom = (G_px ** 2 + R_px ** 2)
                    mgrvi_denom[mgrvi_denom == 0] = 1e-6
                    mgrvi_value = float(np.mean((G_px ** 2 - R_px ** 2) / mgrvi_denom))

                    # TGI - Triangular Greenness Index (RGB-camera approximation
                    # of Hunt et al. 2013; a visible-band proxy for chlorophyll/N)
                    tgi_value = float(np.mean(
                        -0.5 * (190 * (R_px - G_px) - 120 * (R_px - B_px))
                    ))

                else:
                    exg_value = 0.0
                    vari_value = 0.0
                    gli_value = 0.0
                    ngrdi_value = 0.0
                    mgrvi_value = 0.0
                    tgi_value = 0.0

                # HSV mean
                hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                hsv_mean = cv2.mean(hsv_roi, mask=roi_mask)
                H_mean, S_mean, V_mean = hsv_mean[:3]

                # Lab mean
                lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
                lab_mean = cv2.mean(lab_roi, mask=roi_mask)
                L_mean, a_mean, b_mean = lab_mean[:3]

                # =====================================================
                # 10.8 Save row
                # =====================================================

                results_data.append({
                    "Date": date_str,
                    "System": system_id,
                    "Image": filename,
                    "Global_Plant_ID": global_plant_id,

                    "YOLO_Confidence": conf_score,

                    "Mask_Method": mask_method,
                    "Green_Seed_Pixels": green_seed_pixels,
                    "Full_Mask_Pixels": full_mask_pixels,
                    "Mask_Expansion (%)": mask_expansion_pct,

                    "Leaf Area (cm2)": area_cm2,
                    "Solidity": solidity,
                    "Compactness": compactness,
                    "Circularity": circularity,
                    "Extent": extent,
                    "Necrosis (%)": necrosis_pct,

                    "ExG Index": exg_value,
                    "VARI": vari_value,
                    "GLI": gli_value,
                    "NGRDI": ngrdi_value,
                    "MGRVI": mgrvi_value,
                    "TGI": tgi_value,

                    "R_mean": R_mean,
                    "G_mean": G_mean,
                    "B_mean": B_mean,

                    "H_mean": H_mean,
                    "S_mean": S_mean,
                    "V_mean": V_mean,

                    "L_star": L_mean,
                    "a_star": a_mean,
                    "b_star": b_mean,

                    "Scale_Used": px_per_cm,
                    "Scale_Source": scale_source,

                    "bbox_x1": x1,
                    "bbox_y1": y1,
                    "bbox_x2": x2,
                    "bbox_y2": y2
                })

                global_plant_id += 1

        save_vis(vis_img, vis_dir, filename)

    # =====================================================
    # 10.9 Export CSV
    # =====================================================

    df = pd.DataFrame(results_data)

    output_path = get_output_csv_path(
        args.input_dir,
        args.output_csv
    )

    save_csv_robust(df, output_path)

    print(f"\nDone! Processed {global_plant_id - 1} plants.")
    print(f"CSV saved to: {output_path}")
    print(f"Mask visualizations saved to: {vis_dir}")
    print(f"Red cap debug images saved to: {cap_debug_dir}")


# =====================================================
# 11. Run
# =====================================================

if __name__ == "__main__":
    main()
