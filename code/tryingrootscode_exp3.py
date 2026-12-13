"""
Root Image Analysis Pipeline -- Experiment 3
=============================================

What this is
------------
Experiment 3's version of tryingrootscode.py's basic measurement pipeline
(YOLO detect -> crop -> color-threshold mask -> connected-component clean
-> length/area/width/color measurements), following the same pattern as
tryingrootscode_exp2.py (which this file is adapted from -- same
segmentation/measurement logic, kept in lockstep, not imported since
tryingrootscode.py is a top-level script). Folder layout is identical to
experiment 2's (roots/<date>/leftsystem|rightsystem/boardN/*.jpg,
board1-3 = left system, board4-6 = right system) -- confirmed against
the actual folder listing, no naming typos this time (unlike experiment
2's "bord1"/"rightsytem").

Calibration
-----------
Same situation as experiment 2: no fixed pixels-per-cm constant, one
ruler photo per date (roots/scale/<date>.jpeg -- a single flat file per
date here, simpler than experiment 2's per-date subfolder with 1-2
photos). The per-date table is produced by calibrate_scale_exp3.py (run
separately, beforehand) into roots/scale/calibration_table.csv, which
this script loads -- see get_pixels_per_cm() below. All 6 dates
calibrated successfully (visually verified); there is no missing-date
fallback needed here (unlike experiment 2's 2806).

Main outputs (mirrors tryingrootscode_exp2.py's naming, under <root_dir>):
1. all_root_measurements_exp3.csv   -- full measurements per image
2. summary_by_date_system_board_exp3.csv
3. summary_by_date_system_exp3.csv
4. individual_root_tracking_exp3.csv

Measured features: root length, area, mean/max width, and color
indicators (white_ratio, yellow_brown_ratio, dark_ratio, LAB values) --
identical set to tryingrootscode.py / tryingrootscode_exp2.py.

Notes
-----
- board1-board3 = pH 6 / left system, board4-board6 = pH 8 / right system
  (same convention as experiments 1 and 2).
- The roots/scale folder (ruler photos + calibration outputs) is excluded
  from the recursive image search, same as tryingrootscode_exp2.py.
- roots/1707 has an empty, oddly-named leftover folder ("תיקיה ללא שם" --
  Hebrew for "folder with no name") alongside leftsystem/rightsystem;
  confirmed empty (no image files inside), so it's naturally skipped by
  extension-based globbing and needs no special handling.

How to run
----------
cd /Users/adameisa/Desktop/PythonProject4
.venv/bin/python tryingrootscode_exp3.py "/Users/adameisa/Desktop/experiment3/roots"
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os
import pandas as pd
from pathlib import Path
import argparse
import re

from root_length_skeleton import longest_path_length_cm


# =====================================================
# 1. Fixed settings
# =====================================================

MODEL_PATH = "/Users/adameisa/Desktop/PythonProject4/runs/detect/root_detector/weights/best.pt"

CONF_THRESHOLD = 0.25

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

EXCLUDED_PATH_FRAGMENTS = [
    "scale",  # ruler photos + calibration outputs, not root photos
    "all_roots_analysis_outputs_exp3",
    "debug_images",
]


# =====================================================
# 2. Per-date calibration (loaded from calibrate_scale_exp3.py's output,
#    NOT a hardcoded dict -- see module docstring)
# =====================================================

def load_calibration_table(root_dir):
    calib_path = os.path.join(root_dir, "scale", "calibration_table.csv")
    if not os.path.isfile(calib_path):
        raise FileNotFoundError(
            f"Calibration table not found: {calib_path}\n"
            f"Run calibrate_scale_exp3.py on this root_dir first."
        )
    df = pd.read_csv(calib_path, dtype={"date": str})
    table = {}
    for _, row in df.iterrows():
        if pd.isna(row["pixels_per_cm"]):
            continue
        table[row["date"]] = float(row["pixels_per_cm"])
    return table


# =====================================================
# 3. Arguments
# =====================================================

parser = argparse.ArgumentParser(
    description="Process all experiment-3 root images recursively and save one comparison CSV"
)

parser.add_argument(
    "root_dir",
    type=str,
    help="Main roots folder containing all dates (must also contain a 'scale' subfolder with calibration_table.csv)"
)

args = parser.parse_args()

ROOT_DIR = args.root_dir

if not os.path.isdir(ROOT_DIR):
    raise NotADirectoryError(f"Root folder not found: {ROOT_DIR}")

PIXELS_PER_CM_BY_DATE = load_calibration_table(ROOT_DIR)

OUTPUT_DIR = os.path.join(ROOT_DIR, "all_roots_analysis_outputs_exp3")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEBUG_DIR = os.path.join(OUTPUT_DIR, "debug_images")
os.makedirs(DEBUG_DIR, exist_ok=True)

CSV_OUTPUT_PATH = os.path.join(ROOT_DIR, "all_root_measurements_exp3.csv")

print("SCRIPT STARTED")
print(f"Root folder: {ROOT_DIR}")
print(f"Calibration table loaded for dates: {sorted(PIXELS_PER_CM_BY_DATE.keys())}")
print(f"CSV will be saved to: {CSV_OUTPUT_PATH}")
print(f"Debug images will be saved to: {DEBUG_DIR}")


# =====================================================
# 4. Helper functions (same conventions as tryingrootscode.py)
# =====================================================

def extract_board_number(path_parts):
    for part in reversed(path_parts):
        match = re.search(r"boa?rd\s*_?(\d+)", part, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def system_from_board(board_num):
    if board_num is None:
        return "unknown"
    if 1 <= board_num <= 3:
        return "left_system"
    elif 4 <= board_num <= 6:
        return "right_system"
    else:
        return "unknown"


def extract_date_from_path(image_path, root_dir):
    rel_path = Path(image_path).relative_to(Path(root_dir))
    parts = rel_path.parts
    if len(parts) > 1:
        return parts[0]
    return "unknown"


def extract_folder_system_from_path(path_parts):
    joined = "/".join(path_parts).lower()
    if "right" in joined:
        return "rightsystem_folder"
    elif "left" in joined:
        return "leftsystem_folder"
    else:
        return "unknown"


def get_pixels_per_cm(date_str):
    """
    Unlike tryingrootscode.py, there is no DEFAULT_PIXELS_PER_CM fallback
    here: every date must be explicitly present in the calibration table.
    A date missing from the table is treated as an error rather than
    silently defaulting, since a wrong guess here would corrupt every
    cm-based measurement for that date.
    """
    if date_str not in PIXELS_PER_CM_BY_DATE:
        raise KeyError(
            f"No calibration entry for date '{date_str}'. "
            f"Known dates: {sorted(PIXELS_PER_CM_BY_DATE.keys())}"
        )
    return PIXELS_PER_CM_BY_DATE[date_str]


# =====================================================
# 5. Load YOLO model
# =====================================================

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("YOLO model loaded.")


# =====================================================
# 6. Process one image (identical segmentation/measurement logic to
#    tryingrootscode.py's process_image -- only calibration lookup differs)
# =====================================================

def process_image(image_path):
    image_path = str(image_path)

    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not read image: {image_path}")
        return None

    img_h, img_w = image.shape[:2]

    path_parts = Path(image_path).parts

    date_str = extract_date_from_path(image_path, ROOT_DIR)

    board_num = extract_board_number(path_parts)
    board_name = f"board{board_num}" if board_num is not None else "unknown"

    system_by_board = system_from_board(board_num)
    system_by_folder = extract_folder_system_from_path(path_parts)

    pixels_per_cm = get_pixels_per_cm(date_str)

    root_code = Path(image_path).stem
    root_id = f"{board_name}_{root_code}"

    results = model(image_path, conf=CONF_THRESHOLD)
    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        print(f"No root detected: {image_path}")
        return {
            "date": date_str,
            "system": system_by_board,
            "system_by_folder": system_by_folder,
            "board": board_name,
            "board_num": board_num,
            "root_code": root_code,
            "root_id": root_id,
            "image_name": os.path.basename(image_path),
            "image_path": image_path,
            "status": "no_detection",
            "pixels_per_cm": pixels_per_cm
        }

    boxes = result.boxes

    best_idx = int(np.argmax(boxes.conf.cpu().numpy()))
    best_box = boxes[best_idx]

    x1, y1, x2, y2 = best_box.xyxy[0].cpu().numpy().astype(int)
    conf = float(best_box.conf[0])
    cls_id = int(best_box.cls[0])
    cls_name = result.names[cls_id]

    margin = 5

    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(img_w, x2 + margin)
    y2 = min(img_h, y2 + margin)

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        print(f"Empty crop: {image_path}")
        return {
            "date": date_str,
            "system": system_by_board,
            "system_by_folder": system_by_folder,
            "board": board_name,
            "board_num": board_num,
            "root_code": root_code,
            "root_id": root_id,
            "image_name": os.path.basename(image_path),
            "image_path": image_path,
            "status": "empty_crop",
            "detected_class": cls_name,
            "confidence": conf,
            "pixels_per_cm": pixels_per_cm
        }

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

    _, mask_gray_bright = cv2.threshold(
        gray, 180, 255, cv2.THRESH_BINARY
    )

    mask_crop = cv2.bitwise_or(mask_body, mask_white)
    mask_crop = cv2.bitwise_or(mask_crop, mask_gray_bright)

    red_mask = (
        (((H < 10) | (H > 170)) & (S > 80) & (V > 50))
    ).astype(np.uint8) * 255

    mask_crop[red_mask > 0] = 0

    _, not_dark = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY)
    mask_crop = cv2.bitwise_and(mask_crop, not_dark)

    kernel = np.ones((2, 2), np.uint8)

    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_crop, connectivity=8)

    clean_mask_crop = np.zeros_like(mask_crop)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 8:
            continue
        clean_mask_crop[labels == i] = 255

    full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = clean_mask_crop

    ys, xs = np.where(full_mask > 0)

    if len(xs) == 0 or len(ys) == 0:
        print(f"No mask pixels: {image_path}")
        return {
            "date": date_str,
            "system": system_by_board,
            "system_by_folder": system_by_folder,
            "board": board_name,
            "board_num": board_num,
            "root_code": root_code,
            "root_id": root_id,
            "image_name": os.path.basename(image_path),
            "image_path": image_path,
            "status": "no_mask_pixels",
            "detected_class": cls_name,
            "confidence": conf,
            "pixels_per_cm": pixels_per_cm
        }

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    root_length_px = y_max - y_min

    crop_ys, crop_xs = np.where(clean_mask_crop > 0)
    crop_y_min = crop_ys.min()
    crop_base_x = int(np.median(crop_xs[crop_ys == crop_y_min]))
    root_base_yx = (int(crop_y_min), crop_base_x)
    root_length_cm = longest_path_length_cm(clean_mask_crop, pixels_per_cm, root_base_yx)

    root_max_width_px = x_max - x_min
    root_max_width_cm = root_max_width_px / pixels_per_cm

    widths_px = []

    for y in range(y_min, y_max + 1):
        x_positions = xs[ys == y]
        if len(x_positions) > 0:
            row_width = x_positions.max() - x_positions.min()
            widths_px.append(row_width)

    widths_px = np.array(widths_px)

    mean_width_px = np.mean(widths_px)
    median_width_px = np.median(widths_px)

    mean_width_cm = mean_width_px / pixels_per_cm
    median_width_cm = median_width_px / pixels_per_cm

    root_area_px = np.count_nonzero(full_mask)
    root_area_cm2 = root_area_px / (pixels_per_cm ** 2)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    root_pixels_rgb = image_rgb[full_mask > 0]
    root_pixels_hsv = image_hsv[full_mask > 0]
    root_pixels_lab = image_lab[full_mask > 0]

    avg_R = np.mean(root_pixels_rgb[:, 0])
    avg_G = np.mean(root_pixels_rgb[:, 1])
    avg_B = np.mean(root_pixels_rgb[:, 2])

    std_R = np.std(root_pixels_rgb[:, 0])
    std_G = np.std(root_pixels_rgb[:, 1])
    std_B = np.std(root_pixels_rgb[:, 2])

    avg_H = np.mean(root_pixels_hsv[:, 0])
    avg_S = np.mean(root_pixels_hsv[:, 1])
    avg_V = np.mean(root_pixels_hsv[:, 2])

    std_H = np.std(root_pixels_hsv[:, 0])
    std_S = np.std(root_pixels_hsv[:, 1])
    std_V = np.std(root_pixels_hsv[:, 2])

    avg_L = np.mean(root_pixels_lab[:, 0])
    avg_A = np.mean(root_pixels_lab[:, 1])
    avg_B_lab = np.mean(root_pixels_lab[:, 2])

    std_L = np.std(root_pixels_lab[:, 0])
    std_A = np.std(root_pixels_lab[:, 1])
    std_B_lab = np.std(root_pixels_lab[:, 2])

    H_root = root_pixels_hsv[:, 0]
    S_root = root_pixels_hsv[:, 1]
    V_root = root_pixels_hsv[:, 2]

    L_root = root_pixels_lab[:, 0]
    B_root_lab = root_pixels_lab[:, 2]

    total_root_pixels = len(root_pixels_rgb)

    white_pixels = ((V_root > 170) & (S_root < 80))
    white_ratio = np.sum(white_pixels) / total_root_pixels

    yellow_brown_pixels = (
        (H_root >= 10) &
        (H_root <= 45) &
        (S_root > 30) &
        (V_root > 80)
    )
    yellow_brown_ratio = np.sum(yellow_brown_pixels) / total_root_pixels

    dark_pixels = ((L_root < 120) & (B_root_lab > 130))
    dark_ratio = np.sum(dark_pixels) / total_root_pixels

    yellowness_index = avg_B_lab
    redness_browning_index = avg_A
    brightness_index_lab = avg_L
    brightness_index_hsv = avg_V

    image_stem = Path(image_path).stem
    debug_subfolder_name = f"{date_str}_{system_by_board}_{board_name}_{image_stem}"
    image_debug_dir = os.path.join(DEBUG_DIR, debug_subfolder_name)
    os.makedirs(image_debug_dir, exist_ok=True)

    segmented_black = np.where(
        full_mask[:, :, None] == 255,
        image,
        np.zeros_like(image)
    )

    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = full_mask

    overlay = image.copy()
    overlay[full_mask > 0] = (0, 255, 0)

    overlay_check = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)

    cv2.rectangle(overlay_check, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.rectangle(overlay_check, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)

    cv2.putText(
        overlay_check, f"L: {root_length_cm:.2f} cm",
        (x1, max(30, y1 - 70)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )
    cv2.putText(
        overlay_check, f"Mean W: {mean_width_cm:.2f} cm",
        (x1, max(60, y1 - 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )
    cv2.putText(
        overlay_check, f"LAB B: {yellowness_index:.1f}  px/cm: {pixels_per_cm:.1f}",
        (x1, max(90, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
    )

    cv2.imwrite(os.path.join(image_debug_dir, "01_crop.jpg"), crop)
    cv2.imwrite(os.path.join(image_debug_dir, "02_mask_crop.jpg"), clean_mask_crop)
    cv2.imwrite(os.path.join(image_debug_dir, "03_full_mask.jpg"), full_mask)
    cv2.imwrite(os.path.join(image_debug_dir, "04_segmented_black.jpg"), segmented_black)
    cv2.imwrite(os.path.join(image_debug_dir, "05_overlay_check.jpg"), overlay_check)
    cv2.imwrite(os.path.join(image_debug_dir, "06_transparent.png"), rgba)

    return {
        "date": date_str,
        "system": system_by_board,
        "system_by_folder": system_by_folder,
        "board": board_name,
        "board_num": board_num,
        "root_code": root_code,
        "root_id": root_id,
        "image_name": os.path.basename(image_path),
        "image_path": image_path,
        "status": "ok",

        "detected_class": cls_name,
        "confidence": conf,
        "pixels_per_cm": pixels_per_cm,

        "yolo_bbox_x1": x1,
        "yolo_bbox_y1": y1,
        "yolo_bbox_x2": x2,
        "yolo_bbox_y2": y2,

        "mask_bbox_x_min": x_min,
        "mask_bbox_y_min": y_min,
        "mask_bbox_x_max": x_max,
        "mask_bbox_y_max": y_max,

        "root_length_px": root_length_px,
        "root_length_cm": root_length_cm,

        "root_max_width_px": root_max_width_px,
        "root_max_width_cm": root_max_width_cm,

        "root_mean_width_px": mean_width_px,
        "root_mean_width_cm": mean_width_cm,

        "root_median_width_px": median_width_px,
        "root_median_width_cm": median_width_cm,

        "root_area_px": root_area_px,
        "root_area_cm2": root_area_cm2,

        "avg_R": avg_R, "avg_G": avg_G, "avg_B": avg_B,
        "std_R": std_R, "std_G": std_G, "std_B": std_B,

        "avg_H": avg_H, "avg_S": avg_S, "avg_V": avg_V,
        "std_H": std_H, "std_S": std_S, "std_V": std_V,

        "avg_L": avg_L, "avg_A": avg_A, "avg_B_lab": avg_B_lab,
        "std_L": std_L, "std_A": std_A, "std_B_lab": std_B_lab,

        "white_ratio": white_ratio,
        "yellow_brown_ratio": yellow_brown_ratio,
        "dark_ratio": dark_ratio,

        "yellowness_index_lab_B": yellowness_index,
        "redness_browning_index_lab_A": redness_browning_index,
        "brightness_index_lab_L": brightness_index_lab,
        "brightness_index_hsv_V": brightness_index_hsv
    }


# =====================================================
# 7. Find all images recursively (excluding scale/ and output folders)
# =====================================================

def is_excluded(path_str):
    parts = Path(path_str).parts
    return any(frag in parts for frag in EXCLUDED_PATH_FRAGMENTS) or "all_roots_analysis_outputs_exp3" in path_str


if __name__ == "__main__":
    all_results = []
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(Path(ROOT_DIR).rglob(f"*{ext}"))

    image_files = [p for p in image_files if not is_excluded(str(p))]
    image_files = sorted(image_files)

    print(f"\nFound {len(image_files)} root images recursively (scale/ folder excluded).")

    for image_path in image_files:
        print(f"\nProcessing: {image_path}")
        try:
            result = process_image(image_path)
            if result is not None:
                all_results.append(result)
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            date_str = extract_date_from_path(image_path, ROOT_DIR)
            board_num = extract_board_number(Path(image_path).parts)
            board_name = f"board{board_num}" if board_num is not None else "unknown"
            system_by_board = system_from_board(board_num)
            system_by_folder = extract_folder_system_from_path(Path(image_path).parts)
            try:
                pixels_per_cm = get_pixels_per_cm(date_str)
            except KeyError:
                pixels_per_cm = None

            root_code = Path(image_path).stem
            root_id = f"{board_name}_{root_code}"

            all_results.append({
                "date": date_str,
                "system": system_by_board,
                "system_by_folder": system_by_folder,
                "board": board_name,
                "board_num": board_num,
                "root_code": root_code,
                "root_id": root_id,
                "image_name": Path(image_path).name,
                "image_path": str(image_path),
                "status": f"error: {e}",
                "pixels_per_cm": pixels_per_cm
            })

    df = pd.DataFrame(all_results)
    df.to_csv(CSV_OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\nDone!")
    print(f"CSV saved to: {CSV_OUTPUT_PATH}")
    print(f"Debug images saved to: {DEBUG_DIR}")

    summary_path = os.path.join(ROOT_DIR, "summary_by_date_system_board_exp3.csv")

    if not df.empty and "status" in df.columns:
        df_ok = df[df["status"] == "ok"].copy()

        if not df_ok.empty:
            summary = (
                df_ok
                .groupby(["date", "system", "board"], dropna=False)
                .agg(
                    n_images=("image_name", "count"),
                    mean_length_cm=("root_length_cm", "mean"),
                    std_length_cm=("root_length_cm", "std"),
                    mean_max_width_cm=("root_max_width_cm", "mean"),
                    mean_mean_width_cm=("root_mean_width_cm", "mean"),
                    mean_area_cm2=("root_area_cm2", "mean"),
                    mean_avg_L=("avg_L", "mean"),
                    mean_avg_A=("avg_A", "mean"),
                    mean_avg_B_lab=("avg_B_lab", "mean"),
                    mean_white_ratio=("white_ratio", "mean"),
                    mean_yellow_brown_ratio=("yellow_brown_ratio", "mean"),
                    mean_dark_ratio=("dark_ratio", "mean")
                )
                .reset_index()
            )
            summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
            print(f"Summary CSV saved to: {summary_path}")
        else:
            print("No valid rows for summary.")

    summary_system_path = os.path.join(ROOT_DIR, "summary_by_date_system_exp3.csv")

    if not df.empty and "status" in df.columns:
        df_ok = df[df["status"] == "ok"].copy()

        if not df_ok.empty:
            summary_system = (
                df_ok
                .groupby(["date", "system"], dropna=False)
                .agg(
                    n_images=("image_name", "count"),
                    mean_length_cm=("root_length_cm", "mean"),
                    std_length_cm=("root_length_cm", "std"),
                    mean_max_width_cm=("root_max_width_cm", "mean"),
                    mean_mean_width_cm=("root_mean_width_cm", "mean"),
                    mean_area_cm2=("root_area_cm2", "mean"),
                    mean_avg_L=("avg_L", "mean"),
                    mean_avg_A=("avg_A", "mean"),
                    mean_avg_B_lab=("avg_B_lab", "mean"),
                    mean_white_ratio=("white_ratio", "mean"),
                    mean_yellow_brown_ratio=("yellow_brown_ratio", "mean"),
                    mean_dark_ratio=("dark_ratio", "mean")
                )
                .reset_index()
            )
            summary_system.to_csv(summary_system_path, index=False, encoding="utf-8-sig")
            print(f"System summary CSV saved to: {summary_system_path}")

    tracking_path = os.path.join(ROOT_DIR, "individual_root_tracking_exp3.csv")

    if not df.empty and "status" in df.columns:
        df_ok = df[df["status"] == "ok"].copy()

        if not df_ok.empty:
            tracking_cols = [
                "date", "system", "board", "root_code", "root_id",
                "root_length_cm", "root_max_width_cm", "root_mean_width_cm",
                "root_area_cm2", "avg_L", "avg_A", "avg_B_lab",
                "white_ratio", "yellow_brown_ratio", "dark_ratio",
                "image_name", "image_path"
            ]
            existing_cols = [col for col in tracking_cols if col in df_ok.columns]
            tracking = df_ok[existing_cols].copy()

            # Chronological order for experiment 3's date folders
            date_order = {
                "1707": 1,
                "2107": 2,
                "2407": 3,
                "2807": 4,
                "3107": 5,
                "0608": 6,
            }
            tracking["date_order"] = tracking["date"].map(date_order)
            tracking = tracking.sort_values(by=["system", "board", "root_code", "date_order"])

            tracking.to_csv(tracking_path, index=False, encoding="utf-8-sig")
            print(f"Individual tracking CSV saved to: {tracking_path}")
