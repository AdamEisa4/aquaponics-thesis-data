"""
Additional Root Metrics -- Experiment 3
=========================================

What this is
------------
Experiment 3's version of root_additional_metrics.py / root_additional_metrics_exp2.py
(solidity, total root network length / density, experimental branch-point/tip
counts, and CIELAB Browning Index). This is a SEPARATE script that does NOT
import or modify root_additional_metrics.py, root_additional_metrics_exp2.py,
or tryingrootscode_exp3.py -- the segmentation and metric logic below is
copied unchanged from root_additional_metrics_exp2.py, kept in lockstep with
it for the same reason that file gives for not importing tryingrootscode.py
(it's effectively a top-level script).

Differences from root_additional_metrics_exp2.py
--------------------------------------------------
1. Calibration: loaded from experiment3/roots/scale/calibration_table.csv
   (produced by calibrate_scale_exp3.py, run separately beforehand), which
   covers 6 dates instead of 5: 1707, 2107, 2407, 2807, 3107, 0608 (0608 is
   the final Aug-6 session; the leading zero matters -- it's the literal
   folder name and calibration-table key, see calibrate_scale_exp3.py).
2. Excluded-path fragments updated for experiment 3's actual output folder
   names (all_roots_analysis_outputs_exp3, additional_root_metrics_outputs_exp3,
   manual_bbox_fix_exp3) instead of experiment 2's.
3. One user-confirmed root_code correction: date 2807, board2's image is
   named "a3.jpeg" on disk, but the user confirmed this root's true position
   is "a4" (a labeling mistake at photo time, not a code bug) -- so the
   root_code (and therefore root_id) for that one row is remapped a3 -> a4
   after extraction from the filename stem. The image itself is untouched;
   only the row's root_code/root_id fields differ from the filename.

All metric logic (solidity, network length, branch/tip counts, browning
index) and the caveats around them are UNCHANGED from
root_additional_metrics.py / root_additional_metrics_exp2.py -- see those
files' module docstrings for the full reasoning (especially the branch/tip
count caveat: experimental/diagnostic-only on these dense, overlapping root
mats).

Output: additional_root_metrics_exp3.csv, one row per image, with the same
column schema as additional_root_metrics_exp2.csv's final (corrected) output:
date, system, board, root_code, root_id, image_name, image_path,
pixels_per_cm, status, root_length_cm_recomputed, root_solidity,
convex_hull_area_cm2, total_root_network_length_cm, root_length_density_per_cm,
experimental_branch_point_count, experimental_root_tip_count,
browning_index_median, browning_index_mean, browning_index_iqr,
corrected_manually, correction_reason.
The corrected_manually/correction_reason columns are written for every row
(False/"" by default) so the schema matches exactly; corrected_manually is
set True only for the 2807/board2/a3->a4 row, whose correction_reason
explains the remap.

Usage:
    .venv/bin/python root_additional_metrics_exp3.py "/path/to/experiment3/roots" \
        [--output_dir DIR] [--limit N] [--debug_images]
"""

from ultralytics import YOLO
import cv2
import numpy as np
import os
import pandas as pd
from pathlib import Path
import argparse
import re

from root_length_skeleton import (
    _clean_mask_for_skeleton,
    _prune_spurs,
    longest_path_length_cm,
)

from skimage.morphology import skeletonize


# =====================================================
# Fixed settings (kept identical to root_additional_metrics_exp2.py)
# =====================================================

MODEL_PATH = "/Users/adameisa/Desktop/PythonProject4/runs/detect/root_detector/weights/best.pt"
CONF_THRESHOLD = 0.25
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

EXCLUDED_PATH_FRAGMENTS = [
    "scale",  # ruler photos + calibration outputs, not root photos
    "all_roots_analysis_outputs_exp3",
    "additional_root_metrics_outputs_exp3",
    "manual_bbox_fix_exp3",
    "debug_images",
]

MIN_BRANCH_LEN_FOR_PRUNING = 6  # same default as root_length_skeleton._prune_spurs

# User-confirmed root_code correction: date 2807, board2's file is named
# a3.jpeg on disk, but its true root position is a4 (labeling mistake at
# photo time). Keyed on (date, board, code_from_filename) -> corrected_code.
ROOT_CODE_OVERRIDES = {
    ("2807", "board2", "a3"): "a4",
}


# =====================================================
# Per-date calibration (loaded from calibrate_scale_exp3.py's output)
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
# Path / metadata helpers (duplicated from root_additional_metrics_exp2.py)
# =====================================================

def extract_board_number(path_parts):
    """boa?rd: tolerates the "bord1" typo found in exp2 -- kept here for
    consistency even though exp3's folders are spelled correctly, in case
    the same typo shows up somewhere."""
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


def make_get_pixels_per_cm(table):
    def get_pixels_per_cm(date_str):
        if date_str not in table:
            raise KeyError(
                f"No calibration entry for date '{date_str}'. Known dates: {sorted(table.keys())}"
            )
        return table[date_str]
    return get_pixels_per_cm


def apply_root_code_override(date_str, board_name, root_code):
    key = (date_str, board_name, root_code)
    return ROOT_CODE_OVERRIDES.get(key, root_code)


# =====================================================
# Segmentation (duplicated from root_additional_metrics_exp2.py, unchanged)
# =====================================================

def segment_root(image, model):
    img_h, img_w = image.shape[:2]

    results = model(image, conf=CONF_THRESHOLD, verbose=False)
    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return None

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
        return None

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
        if stats[i, cv2.CC_STAT_AREA] < 8:
            continue
        clean_mask_crop[labels == i] = 255

    full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = clean_mask_crop

    if np.count_nonzero(full_mask) == 0:
        return None

    return {
        "full_mask": full_mask,
        "clean_mask_crop": clean_mask_crop,
        "crop": crop,
        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "conf": conf,
        "cls_name": cls_name,
    }


# =====================================================
# New metric 1: Solidity (mask area / convex hull area) -- unchanged
# =====================================================

def compute_solidity(clean_mask_crop, pixels_per_cm):
    mask_area_px = int(np.count_nonzero(clean_mask_crop))
    if mask_area_px == 0:
        return {"root_solidity": np.nan, "convex_hull_area_px": 0, "convex_hull_area_cm2": 0.0}

    contours, _ = cv2.findContours(clean_mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {"root_solidity": np.nan, "convex_hull_area_px": 0, "convex_hull_area_cm2": 0.0}

    all_points = np.vstack(contours)
    hull = cv2.convexHull(all_points)
    hull_area_px = cv2.contourArea(hull)

    if hull_area_px <= 0:
        return {"root_solidity": np.nan, "convex_hull_area_px": 0, "convex_hull_area_cm2": 0.0}

    solidity = mask_area_px / hull_area_px
    solidity = float(min(solidity, 1.0))

    return {
        "root_solidity": solidity,
        "convex_hull_area_px": float(hull_area_px),
        "convex_hull_area_cm2": hull_area_px / (pixels_per_cm ** 2),
        "convex_hull_points": hull,
    }


# =====================================================
# New metric 2: Total root network length / density -- unchanged
# =====================================================

HOLE_FILL_MAX_AREA_PX = 200


def _fill_small_holes(mask_u8, max_hole_area):
    h, w = mask_u8.shape
    inv = cv2.bitwise_not(mask_u8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

    filled = mask_u8.copy()
    for i in range(1, num_labels):
        x, y, ww, hh, area = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], \
            stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        touches_border = x == 0 or y == 0 or x + ww == w or y + hh == h
        if not touches_border and area <= max_hole_area:
            filled[labels == i] = 255
    return filled


def _skeleton_degrees(coord_set):
    degrees = {}
    for (y, x) in coord_set:
        n = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                if (y + dy, x + dx) in coord_set:
                    n += 1
        degrees[(y, x)] = n
    return degrees


def compute_structural_metrics(clean_mask_crop, pixels_per_cm, convex_hull_area_cm2):
    holes_filled = _fill_small_holes(clean_mask_crop, HOLE_FILL_MAX_AREA_PX)
    clean = _clean_mask_for_skeleton(holes_filled)
    skeleton = skeletonize(clean)
    skeleton = _prune_spurs(skeleton, min_branch_len=MIN_BRANCH_LEN_FOR_PRUNING)

    ys, xs = np.where(skeleton)
    coord_set = set(zip(ys.tolist(), xs.tolist()))

    empty_result = {
        "total_root_network_length_cm": 0.0,
        "root_length_density_per_cm": np.nan,
        "experimental_branch_point_count": 0,
        "experimental_root_tip_count": 0,
        "skeleton_coords": coord_set,
        "branch_point_coords": [],
        "tip_coords": [],
    }
    if len(coord_set) == 0:
        return empty_result

    total_len_px = 0.0
    for (y, x) in coord_set:
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            if (y + dy, x + dx) in coord_set:
                total_len_px += np.hypot(dy, dx)
    total_length_cm = total_len_px / pixels_per_cm

    density = (
        total_length_cm / convex_hull_area_cm2
        if convex_hull_area_cm2 and convex_hull_area_cm2 > 0 else np.nan
    )

    degrees = _skeleton_degrees(coord_set)
    branch_points = [p for p, d in degrees.items() if d >= 3]
    tips = [p for p, d in degrees.items() if d == 1]

    return {
        "total_root_network_length_cm": total_length_cm,
        "root_length_density_per_cm": density,
        "experimental_branch_point_count": len(branch_points),
        "experimental_root_tip_count": len(tips),
        "skeleton_coords": coord_set,
        "branch_point_coords": branch_points,
        "tip_coords": tips,
    }


# =====================================================
# New metric 3: CIELAB Browning Index -- unchanged
# =====================================================

def _opencv_lab_to_standard(L_cv, A_cv, B_cv):
    L = L_cv.astype(np.float64) * (100.0 / 255.0)
    a = A_cv.astype(np.float64) - 128.0
    b = B_cv.astype(np.float64) - 128.0
    return L, a, b


DENOM_EPSILON = 1.0


def compute_browning_index(root_pixels_lab_cv):
    L_cv = root_pixels_lab_cv[:, 0]
    A_cv = root_pixels_lab_cv[:, 1]
    B_cv = root_pixels_lab_cv[:, 2]

    L, a, b = _opencv_lab_to_standard(L_cv, A_cv, B_cv)

    denom = 5.645 * L + a - 3.012 * b
    valid = np.abs(denom) >= DENOM_EPSILON

    if not np.any(valid):
        return {"browning_index_median": np.nan, "browning_index_mean": np.nan, "browning_index_iqr": np.nan}

    x = (a[valid] + 1.75 * L[valid]) / denom[valid]
    bi = 100.0 * (x - 0.31) / 0.17

    p25, p75 = np.percentile(bi, [25, 75])

    return {
        "browning_index_median": float(np.median(bi)),
        "browning_index_mean": float(np.mean(bi)),
        "browning_index_iqr": float(p75 - p25),
    }


# =====================================================
# Debug visualization -- unchanged
# =====================================================

def save_debug_visualization(out_path, clean_mask_crop, structural, solidity_result, browning=None):
    h, w = clean_mask_crop.shape[:2]
    vis = cv2.cvtColor(clean_mask_crop, cv2.COLOR_GRAY2BGR)
    vis = (vis * 0.5).astype(np.uint8)

    for (y, x) in structural.get("skeleton_coords", []):
        vis[y, x] = (255, 255, 0)

    hull = solidity_result.get("convex_hull_points")
    if hull is not None:
        cv2.polylines(vis, [hull], isClosed=True, color=(0, 200, 0), thickness=1)

    for (y, x) in structural.get("tip_coords", []):
        cv2.circle(vis, (x, y), 3, (0, 255, 255), -1)

    for (y, x) in structural.get("branch_point_coords", []):
        cv2.circle(vis, (x, y), 4, (0, 0, 255), -1)

    label_lines = [
        f"solidity: {solidity_result.get('root_solidity', float('nan')):.3f}",
        f"convex_hull: {solidity_result.get('convex_hull_area_cm2', float('nan')):.1f} cm2",
        f"network_len: {structural.get('total_root_network_length_cm', float('nan')):.1f} cm",
        f"length_density: {structural.get('root_length_density_per_cm', float('nan')):.2f} /cm",
        f"[experimental] branch_pts: {structural.get('experimental_branch_point_count', 0)}"
        f"  tips: {structural.get('experimental_root_tip_count', 0)}",
    ]
    if browning is not None:
        label_lines.append(f"browning_index (median): {browning.get('browning_index_median', float('nan')):.1f}")

    for i, line in enumerate(label_lines):
        cv2.putText(vis, line, (5, 15 + i * 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imwrite(out_path, vis)


# =====================================================
# Per-image processing
# =====================================================

def process_image(image_path, root_dir, model, get_pixels_per_cm, debug_dir=None):
    image_path = str(image_path)
    image = cv2.imread(image_path)

    path_parts = Path(image_path).parts
    date_str = extract_date_from_path(image_path, root_dir)
    board_num = extract_board_number(path_parts)
    board_name = f"board{board_num}" if board_num is not None else "unknown"
    system_by_board = system_from_board(board_num)
    pixels_per_cm = get_pixels_per_cm(date_str)

    root_code_raw = Path(image_path).stem
    root_code = apply_root_code_override(date_str, board_name, root_code_raw)
    is_code_overridden = root_code != root_code_raw
    root_id = f"{board_name}_{root_code}"

    base_row = {
        "date": date_str,
        "system": system_by_board,
        "board": board_name,
        "root_code": root_code,
        "root_id": root_id,
        "image_name": os.path.basename(image_path),
        "image_path": image_path,
        "pixels_per_cm": pixels_per_cm,
        "corrected_manually": is_code_overridden,
        "correction_reason": (
            f"User-confirmed: this root's true code is '{root_code}', not '{root_code_raw}' "
            f"as named on disk (labeling mistake at photo time)."
            if is_code_overridden else ""
        ),
    }

    if image is None:
        return {**base_row, "status": "could_not_read_image"}

    seg = segment_root(image, model)
    if seg is None:
        return {**base_row, "status": "no_detection_or_empty_mask"}

    clean_mask_crop = seg["clean_mask_crop"]
    full_mask = seg["full_mask"]

    crop_ys, crop_xs = np.where(clean_mask_crop > 0)
    crop_y_min = crop_ys.min()
    crop_base_x = int(np.median(crop_xs[crop_ys == crop_y_min]))
    root_base_yx = (int(crop_y_min), crop_base_x)

    root_length_cm = longest_path_length_cm(clean_mask_crop, pixels_per_cm, root_base_yx)

    solidity_result = compute_solidity(clean_mask_crop, pixels_per_cm)
    structural = compute_structural_metrics(
        clean_mask_crop, pixels_per_cm, solidity_result["convex_hull_area_cm2"]
    )

    image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    root_pixels_lab = image_lab[full_mask > 0]
    browning = compute_browning_index(root_pixels_lab)

    if debug_dir is not None:
        debug_name = f"{date_str}_{system_by_board}_{board_name}_{root_code}.png"
        save_debug_visualization(
            os.path.join(debug_dir, debug_name),
            clean_mask_crop, structural, solidity_result, browning
        )

    return {
        **base_row,
        "status": "ok",
        "root_length_cm_recomputed": root_length_cm,

        "root_solidity": solidity_result["root_solidity"],
        "convex_hull_area_cm2": solidity_result["convex_hull_area_cm2"],

        "total_root_network_length_cm": structural["total_root_network_length_cm"],
        "root_length_density_per_cm": structural["root_length_density_per_cm"],
        "experimental_branch_point_count": structural["experimental_branch_point_count"],
        "experimental_root_tip_count": structural["experimental_root_tip_count"],

        "browning_index_median": browning["browning_index_median"],
        "browning_index_mean": browning["browning_index_mean"],
        "browning_index_iqr": browning["browning_index_iqr"],
    }


# =====================================================
# Main
# =====================================================

def is_excluded(path_str):
    parts = Path(path_str).parts
    return any(frag in parts for frag in EXCLUDED_PATH_FRAGMENTS)


# Column order matching additional_root_metrics_exp2.csv exactly.
OUTPUT_COLUMNS = [
    "date", "system", "board", "root_code", "root_id", "image_name", "image_path",
    "pixels_per_cm", "status", "root_length_cm_recomputed", "root_solidity",
    "convex_hull_area_cm2", "total_root_network_length_cm", "root_length_density_per_cm",
    "experimental_branch_point_count", "experimental_root_tip_count",
    "browning_index_median", "browning_index_mean", "browning_index_iqr",
    "corrected_manually", "correction_reason",
]


def main():
    parser = argparse.ArgumentParser(
        description="Compute additional root metrics (solidity, branching, browning index) for experiment 3, "
                    "joinable on root_id with tryingrootscode_exp3.py's output."
    )
    parser.add_argument("root_dir", type=str, help="experiment3/roots folder (searched recursively)")
    parser.add_argument("--output_dir", type=str, default=None,
                         help="Where to save the CSV and debug images. "
                              "Default: <root_dir>/additional_root_metrics_outputs_exp3")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only process the first N images found (useful for quick tests)")
    parser.add_argument("--debug_images", action="store_true",
                         help="Save a visual QA image per root showing skeleton/branch points/convex hull")
    args = parser.parse_args()

    root_dir = args.root_dir
    if not os.path.isdir(root_dir):
        raise NotADirectoryError(f"Root folder not found: {root_dir}")

    calibration_table = load_calibration_table(root_dir)
    get_pixels_per_cm = make_get_pixels_per_cm(calibration_table)
    print(f"Calibration table loaded for dates: {sorted(calibration_table.keys())}")

    output_dir = args.output_dir or os.path.join(root_dir, "additional_root_metrics_outputs_exp3")
    os.makedirs(output_dir, exist_ok=True)

    debug_dir = None
    if args.debug_images:
        debug_dir = os.path.join(output_dir, "debug_images")
        os.makedirs(debug_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "additional_root_metrics_exp3.csv")

    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)
    print("YOLO model loaded.")

    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(Path(root_dir).rglob(f"*{ext}"))
    image_files = [p for p in image_files if not is_excluded(str(p))]
    image_files = sorted(set(image_files))

    if args.limit is not None:
        image_files = image_files[:args.limit]

    print(f"Found {len(image_files)} images to process.")

    results = []
    for image_path in image_files:
        print(f"Processing: {image_path}")
        try:
            row = process_image(image_path, root_dir, model, get_pixels_per_cm, debug_dir=debug_dir)
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            row = {
                "date": extract_date_from_path(image_path, root_dir),
                "image_name": Path(image_path).name,
                "image_path": str(image_path),
                "status": f"error: {e}",
            }
        results.append(row)

    df = pd.DataFrame(results)
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[OUTPUT_COLUMNS]
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\nDone. {len(df)} rows written to: {csv_path}")
    if debug_dir is not None:
        print(f"Debug images saved to: {debug_dir}")


if __name__ == "__main__":
    main()
