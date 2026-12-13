"""
Manual Bounding-Box Correction -- Experiment 2 (specific known-bad detections)
================================================================================

Why this exists
----------------
tryingrootscode_exp2.py's automatic YOLO detection failed outright on 2 of
the 90 experiment-2 root images (found during a low-confidence visual QA
pass covering all rows with confidence < 0.5):

- 2306/leftsystem/board2/b1.jpg: YOLO's box landed on an empty wall/glare
  area, nowhere near the actual root. The mask it produced measured wall
  texture and glass reflection, not root.
- 2106/rightsytem/board5/b2.jpg: YOLO's box was mislocated and its mask
  was sparse/fragmented, missing most of the visible root strands and
  including a stray noise blob near the ceiling.

Unlike the other low-confidence rows (which had usable, if imprecise,
detections), these two produced NO valid automatic measurement. Since
both are real data points in the experiment (specific plant, specific
date) that the user needs kept -- not dropped -- this script manually
specifies the correct crop region for each (picked by visual inspection
with a pixel-grid overlay) and reuses the EXACT SAME mask/measurement
logic as tryingrootscode_exp2.py's process_image() (for the basic
measurements) and root_additional_metrics_exp2.py's segment_root() /
compute_solidity() / compute_structural_metrics() / compute_browning_index()
(for the additional metrics) -- only the box's *source* changes (manual
instead of YOLO), nothing about how the mask or measurements are computed.

2106/rightsytem/board5/b2.jpg needed one extra step: the wider box
required to capture a long straggler root strand also swept in a white
measuring rod (in-frame plus its glass reflection) that the same
white/bright color threshold used for root can't distinguish from root.
An explicit small exclude-box zeroes out just the rod from the mask
before measuring, rather than narrowing the crop (which would cut the
real strand -- it crosses the rod's x-range diagonally).

What this script does
----------------------
1. Computes full-schema replacement rows for both images -- matching
   all_root_measurements_exp2.csv's columns exactly (basic pipeline) and
   additional_root_metrics_exp2.csv's columns exactly (additional-metrics
   pipeline). Fields that only make sense for a YOLO detection
   (detected_class, confidence) are set to "manual_box" / NaN;
   yolo_bbox_* is set to the manual box itself since that's what stands
   in for it.
2. Backs up both CSVs (once, on first run: *_before_manual_fix.csv,
   never overwritten again) and then overwrites the 2 matching rows
   in-place in the real all_root_measurements_exp2.csv and
   additional_root_metrics_exp2.csv, adding a `corrected_manually` /
   `correction_reason` column so the fix is visible and auditable rather
   than silent.
3. Saves debug overlay images (root_length_cm_manual overlay, and the
   solidity/skeleton QA image) for both, for visual re-verification.

Usage
-----
.venv/bin/python manual_bbox_fix_exp2.py
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from root_length_skeleton import longest_path_length_cm, _clean_mask_for_skeleton, _prune_spurs
from skimage.morphology import skeletonize

ROOT_DIR = "/Users/adameisa/Desktop/experiment2/roots"
OUT_DIR = os.path.join(ROOT_DIR, "manual_bbox_fix_exp2")
os.makedirs(OUT_DIR, exist_ok=True)

BASIC_CSV = os.path.join(ROOT_DIR, "all_root_measurements_exp2.csv")
ADDITIONAL_CSV = os.path.join(ROOT_DIR, "additional_root_metrics_outputs_exp2", "additional_root_metrics_exp2.csv")

HOLE_FILL_MAX_AREA_PX = 200
MIN_BRANCH_LEN_FOR_PRUNING = 6

CASES = [
    {
        "image_path": os.path.join(ROOT_DIR, "2306/leftsystem/board2/b1.jpg"),
        "manual_box": (200, 440, 920, 1420),
        "exclude_boxes": [],
        "date": "2306", "system": "left_system", "board": "board2", "root_code": "b1",
        "reason": "YOLO box was mislocated on empty wall/glare; mask measured wall texture, not root.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "2106/rightsytem/board5/b2.jpg"),
        "manual_box": (260, 270, 1180, 950),
        "exclude_boxes": [(978, 260, 1022, 970)],  # white measuring rod + its glass reflection
        "date": "2106", "system": "right_system", "board": "board5", "root_code": "b2",
        "reason": "YOLO box mislocated; mask was sparse/fragmented and missed most visible root strands.",
    },
    {
        # YOLO's box was fine here (root correctly located) -- reusing its
        # exact box, just adding an exclude_boxes region for a bright
        # glass-edge reflection strip on the right that the mask_gray_bright
        # threshold picked up as if it were root, inflating area/width.
        "image_path": os.path.join(ROOT_DIR, "0707/rightsystem/board6/b4.jpg"),
        "manual_box": (576, 297, 1277, 1430),  # = original YOLO box, unchanged
        "exclude_boxes": [(1110, 297, 1277, 1430)],  # glass-edge reflection strip
        "date": "0707", "system": "right_system", "board": "board6", "root_code": "b4",
        "reason": "YOLO box/root detection was correct; excluded a bright glass-edge reflection strip that the mask had included, inflating area/width.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "2806/rightsystem/board6/b4.jpg"),
        "manual_box": (533, 451, 1308, 1430),  # = original YOLO box, unchanged
        "exclude_boxes": [(1110, 451, 1308, 1430)],  # glass-edge reflection strip (wider here)
        "date": "2806", "system": "right_system", "board": "board6", "root_code": "b4",
        "reason": "YOLO box/root detection was correct; excluded a bright glass-edge reflection strip that the mask had included, inflating area/width.",
    },
    {
        # YOLO's box (152,410,541,1114) was roughly right but too tight:
        # a long hooked strand curls down to y~1230, past the box's
        # bottom edge, and was excluded from the mask.
        "image_path": os.path.join(ROOT_DIR, "2806/leftsystem/bord1/c3.jpg"),
        "manual_box": (140, 390, 580, 1250),
        "exclude_boxes": [],
        "date": "2806", "system": "left_system", "board": "board1", "root_code": "c3",
        "reason": "YOLO box was too tight; extended downward to include a long hooked strand that reaches to ~y=1230, previously cut off.",
    },
    {
        # YOLO's box (407,509,955,1003) was too tight in both directions:
        # several long straggler strands extend well below (down to
        # y~1230, one with a hook) and to the left (x~75) of the box.
        "image_path": os.path.join(ROOT_DIR, "2106/leftsystem/board2/b1.jpg"),
        "manual_box": (60, 460, 750, 1250),
        "exclude_boxes": [],
        "date": "2106", "system": "left_system", "board": "board2", "root_code": "b1",
        "reason": "YOLO box was too tight; extended to include long straggler strands (left and below) that were previously cut off. Box's right edge kept at x=750 to stay clear of a white measuring rod just beyond it.",
    },
    {
        # status was "no_detection" -- YOLO found nothing at all here,
        # despite a clearly visible root in the photo. Box picked by
        # pixel-grid inspection; kept x2=1170 to stay clear of the
        # glass-edge reflection that starts around x~1220.
        "image_path": os.path.join(ROOT_DIR, "2306/rightsystem/board4/a5.jpg"),
        "manual_box": (550, 470, 1170, 1270),
        "exclude_boxes": [],
        "date": "2306", "system": "right_system", "board": "board4", "root_code": "a5",
        "reason": "YOLO produced no detection at all despite a clearly visible root; manual box added.",
    },
]


def load_calibration_table(root_dir):
    calib_path = os.path.join(root_dir, "scale", "calibration_table.csv")
    df = pd.read_csv(calib_path, dtype={"date": str})
    return {row["date"]: float(row["pixels_per_cm"]) for _, row in df.iterrows() if pd.notna(row["pixels_per_cm"])}


def build_masks(image, x1, y1, x2, y2, exclude_boxes=None):
    """Crop -> color-threshold mask -> clean, identical to
    tryingrootscode_exp2.py / root_additional_metrics_exp2.py, starting
    from a manual box. Returns (crop, clean_mask_crop, full_mask)."""
    img_h, img_w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)

    crop = image[y1:y2, x1:x2]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    H, S, V = cv2.split(hsv)
    L, A, B = cv2.split(lab)

    mask_body = ((B > 140) & (L > 90) & (A > 110) & (A < 155)).astype(np.uint8) * 255
    mask_white = ((L > 170) & (S < 100)).astype(np.uint8) * 255
    _, mask_gray_bright = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

    mask_crop = cv2.bitwise_or(mask_body, mask_white)
    mask_crop = cv2.bitwise_or(mask_crop, mask_gray_bright)

    red_mask = (((H < 10) | (H > 170)) & (S > 80) & (V > 50)).astype(np.uint8) * 255
    mask_crop[red_mask > 0] = 0

    for (ex1, ey1, ex2, ey2) in (exclude_boxes or []):
        lx1, ly1 = max(0, ex1 - x1), max(0, ey1 - y1)
        lx2, ly2 = min(crop.shape[1], ex2 - x1), min(crop.shape[0], ey2 - y1)
        if lx2 > lx1 and ly2 > ly1:
            mask_crop[ly1:ly2, lx1:lx2] = 0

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

    return crop, clean_mask_crop, full_mask, (x1, y1, x2, y2)


def compute_basic_row(image, image_path, date_str, system, board, root_code, pixels_per_cm,
                       x1, y1, x2, y2, exclude_boxes, reason):
    """Mirrors tryingrootscode_exp2.py's process_image() full column set,
    from the crop stage onward, using a manual box instead of YOLO."""
    img_h, img_w = image.shape[:2]
    crop, clean_mask_crop, full_mask, (x1, y1, x2, y2) = build_masks(image, x1, y1, x2, y2, exclude_boxes)

    ys, xs = np.where(full_mask > 0)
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
            widths_px.append(x_positions.max() - x_positions.min())
    widths_px = np.array(widths_px)
    mean_width_px = np.mean(widths_px)
    median_width_px = np.median(widths_px)

    root_area_px = np.count_nonzero(full_mask)
    root_area_cm2 = root_area_px / (pixels_per_cm ** 2)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    root_pixels_rgb = image_rgb[full_mask > 0]
    root_pixels_hsv = image_hsv[full_mask > 0]
    root_pixels_lab = image_lab[full_mask > 0]

    avg_R, avg_G, avg_B = root_pixels_rgb.mean(axis=0)
    std_R, std_G, std_B = root_pixels_rgb.std(axis=0)
    avg_H, avg_S, avg_V = root_pixels_hsv.mean(axis=0)
    std_H, std_S, std_V = root_pixels_hsv.std(axis=0)
    avg_L, avg_A, avg_B_lab = root_pixels_lab.mean(axis=0)
    std_L, std_A, std_B_lab = root_pixels_lab.std(axis=0)

    H_root, S_root, V_root = root_pixels_hsv[:, 0], root_pixels_hsv[:, 1], root_pixels_hsv[:, 2]
    L_root, B_root_lab = root_pixels_lab[:, 0], root_pixels_lab[:, 2]
    total_root_pixels = len(root_pixels_rgb)

    white_ratio = np.sum((V_root > 170) & (S_root < 80)) / total_root_pixels
    yellow_brown_ratio = np.sum((H_root >= 10) & (H_root <= 45) & (S_root > 30) & (V_root > 80)) / total_root_pixels
    dark_ratio = np.sum((L_root < 120) & (B_root_lab > 130)) / total_root_pixels

    overlay = image.copy()
    overlay[full_mask > 0] = (0, 255, 0)
    overlay_check = cv2.addWeighted(overlay, 0.35, image, 0.65, 0)
    cv2.rectangle(overlay_check, (x1, y1), (x2, y2), (0, 140, 255), 3)
    cv2.rectangle(overlay_check, (x_min, y_min), (x_max, y_max), (255, 0, 0), 2)
    for (ex1, ey1, ex2, ey2) in (exclude_boxes or []):
        cv2.rectangle(overlay_check, (ex1, ey1), (ex2, ey2), (0, 0, 255), 2)
    cv2.putText(overlay_check, f"L: {root_length_cm:.2f} cm  MANUAL BOX", (x1, max(30, y1 - 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    debug_name = f"{date_str}_{system}_{board}_{root_code}_manual.jpg"
    cv2.imwrite(os.path.join(OUT_DIR, debug_name), overlay_check)

    return {
        "date": date_str, "system": system,
        "system_by_folder": f"{'right' if system == 'right_system' else 'left'}system_folder",
        "board": board, "board_num": int(board.replace("board", "")),
        "root_code": root_code, "root_id": f"{board}_{root_code}",
        "image_name": os.path.basename(image_path), "image_path": image_path,
        "status": "ok",
        "detected_class": "manual_box", "confidence": np.nan, "pixels_per_cm": pixels_per_cm,
        "yolo_bbox_x1": x1, "yolo_bbox_y1": y1, "yolo_bbox_x2": x2, "yolo_bbox_y2": y2,
        "mask_bbox_x_min": int(x_min), "mask_bbox_y_min": int(y_min),
        "mask_bbox_x_max": int(x_max), "mask_bbox_y_max": int(y_max),
        "root_length_px": int(root_length_px), "root_length_cm": root_length_cm,
        "root_max_width_px": int(root_max_width_px), "root_max_width_cm": root_max_width_cm,
        "root_mean_width_px": mean_width_px, "root_mean_width_cm": mean_width_px / pixels_per_cm,
        "root_median_width_px": median_width_px, "root_median_width_cm": median_width_px / pixels_per_cm,
        "root_area_px": int(root_area_px), "root_area_cm2": root_area_cm2,
        "avg_R": avg_R, "avg_G": avg_G, "avg_B": avg_B,
        "std_R": std_R, "std_G": std_G, "std_B": std_B,
        "avg_H": avg_H, "avg_S": avg_S, "avg_V": avg_V,
        "std_H": std_H, "std_S": std_S, "std_V": std_V,
        "avg_L": avg_L, "avg_A": avg_A, "avg_B_lab": avg_B_lab,
        "std_L": std_L, "std_A": std_A, "std_B_lab": std_B_lab,
        "white_ratio": white_ratio, "yellow_brown_ratio": yellow_brown_ratio, "dark_ratio": dark_ratio,
        "yellowness_index_lab_B": avg_B_lab, "redness_browning_index_lab_A": avg_A,
        "brightness_index_lab_L": avg_L, "brightness_index_hsv_V": avg_V,
        "corrected_manually": True, "correction_reason": reason,
    }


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
        n = sum(1 for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                if not (dy == 0 and dx == 0) and (y + dy, x + dx) in coord_set)
        degrees[(y, x)] = n
    return degrees


def compute_additional_row(image, image_path, date_str, system, board, root_code, pixels_per_cm,
                            x1, y1, x2, y2, exclude_boxes, reason):
    """Mirrors root_additional_metrics_exp2.py's process_image() full
    column set, using a manual box instead of YOLO."""
    crop, clean_mask_crop, full_mask, _ = build_masks(image, x1, y1, x2, y2, exclude_boxes)

    crop_ys, crop_xs = np.where(clean_mask_crop > 0)
    crop_y_min = crop_ys.min()
    crop_base_x = int(np.median(crop_xs[crop_ys == crop_y_min]))
    root_base_yx = (int(crop_y_min), crop_base_x)
    root_length_cm = longest_path_length_cm(clean_mask_crop, pixels_per_cm, root_base_yx)

    # Solidity
    mask_area_px = int(np.count_nonzero(clean_mask_crop))
    contours, _ = cv2.findContours(clean_mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    all_points = np.vstack(contours)
    hull = cv2.convexHull(all_points)
    hull_area_px = cv2.contourArea(hull)
    solidity = float(min(mask_area_px / hull_area_px, 1.0)) if hull_area_px > 0 else np.nan
    convex_hull_area_cm2 = hull_area_px / (pixels_per_cm ** 2) if hull_area_px > 0 else 0.0

    # Structural (network length, branch/tip counts)
    holes_filled = _fill_small_holes(clean_mask_crop, HOLE_FILL_MAX_AREA_PX)
    clean = _clean_mask_for_skeleton(holes_filled)
    skeleton = skeletonize(clean)
    skeleton = _prune_spurs(skeleton, min_branch_len=MIN_BRANCH_LEN_FOR_PRUNING)
    ys_s, xs_s = np.where(skeleton)
    coord_set = set(zip(ys_s.tolist(), xs_s.tolist()))

    total_len_px = 0.0
    for (y, x) in coord_set:
        for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            if (y + dy, x + dx) in coord_set:
                total_len_px += np.hypot(dy, dx)
    total_length_cm = total_len_px / pixels_per_cm
    density = total_length_cm / convex_hull_area_cm2 if convex_hull_area_cm2 > 0 else np.nan
    degrees = _skeleton_degrees(coord_set)
    n_branch = sum(1 for d in degrees.values() if d >= 3)
    n_tips = sum(1 for d in degrees.values() if d == 1)

    # Browning index
    image_lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    root_pixels_lab = image_lab[full_mask > 0]
    L_cv, A_cv, B_cv = root_pixels_lab[:, 0], root_pixels_lab[:, 1], root_pixels_lab[:, 2]
    L = L_cv.astype(np.float64) * (100.0 / 255.0)
    a = A_cv.astype(np.float64) - 128.0
    b = B_cv.astype(np.float64) - 128.0
    denom = 5.645 * L + a - 3.012 * b
    valid = np.abs(denom) >= 1.0
    x_bi = (a[valid] + 1.75 * L[valid]) / denom[valid]
    bi = 100.0 * (x_bi - 0.31) / 0.17
    p25, p75 = np.percentile(bi, [25, 75])

    vis = cv2.cvtColor(clean_mask_crop, cv2.COLOR_GRAY2BGR)
    vis = (vis * 0.5).astype(np.uint8)
    for (y, x) in coord_set:
        vis[y, x] = (255, 255, 0)
    cv2.polylines(vis, [hull], isClosed=True, color=(0, 200, 0), thickness=1)
    cv2.putText(vis, f"solidity: {solidity:.3f}  MANUAL BOX", (5, 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (255, 255, 255), 1, cv2.LINE_AA)
    debug_name = f"{date_str}_{system}_{board}_{root_code}_manual_skeleton.png"
    cv2.imwrite(os.path.join(OUT_DIR, debug_name), vis)

    return {
        "date": date_str, "system": system, "board": board,
        "root_code": root_code, "root_id": f"{board}_{root_code}",
        "image_name": os.path.basename(image_path), "image_path": image_path,
        "pixels_per_cm": pixels_per_cm, "status": "ok",
        "root_length_cm_recomputed": root_length_cm,
        "root_solidity": solidity, "convex_hull_area_cm2": convex_hull_area_cm2,
        "total_root_network_length_cm": total_length_cm, "root_length_density_per_cm": density,
        "experimental_branch_point_count": n_branch, "experimental_root_tip_count": n_tips,
        "browning_index_median": float(np.median(bi)), "browning_index_mean": float(np.mean(bi)),
        "browning_index_iqr": float(p75 - p25),
        "corrected_manually": True, "correction_reason": reason,
    }


def update_csv_in_place(csv_path, new_rows, match_keys):
    backup_path = csv_path.replace(".csv", "_before_manual_fix.csv")
    if not os.path.exists(backup_path):
        pd.read_csv(csv_path, dtype={"date": str}).to_csv(backup_path, index=False, encoding="utf-8-sig")
        print(f"Backup written: {backup_path}")

    df = pd.read_csv(csv_path, dtype={"date": str})
    if "corrected_manually" not in df.columns:
        df["corrected_manually"] = False
    if "correction_reason" not in df.columns:
        df["correction_reason"] = ""

    for new_row in new_rows:
        mask = np.ones(len(df), dtype=bool)
        for k in match_keys:
            mask &= (df[k].astype(str) == str(new_row[k]))
        if mask.sum() != 1:
            raise RuntimeError(f"Expected exactly 1 matching row for {new_row['root_id']} / {new_row['date']}, found {mask.sum()}")
        idx = df[mask].index[0]
        for col, val in new_row.items():
            if col not in df.columns:
                df[col] = np.nan
            df.at[idx, col] = val

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Updated in place: {csv_path}")


def main():
    calib = load_calibration_table(ROOT_DIR)
    basic_rows = []
    additional_rows = []

    for case in CASES:
        image = cv2.imread(case["image_path"])
        pixels_per_cm = calib[case["date"]]
        x1, y1, x2, y2 = case["manual_box"]

        basic_row = compute_basic_row(
            image, case["image_path"], case["date"], case["system"], case["board"], case["root_code"],
            pixels_per_cm, x1, y1, x2, y2, case.get("exclude_boxes"), case["reason"],
        )
        basic_rows.append(basic_row)

        additional_row = compute_additional_row(
            image, case["image_path"], case["date"], case["system"], case["board"], case["root_code"],
            pixels_per_cm, x1, y1, x2, y2, case.get("exclude_boxes"), case["reason"],
        )
        additional_rows.append(additional_row)

    update_csv_in_place(BASIC_CSV, basic_rows, match_keys=["date", "system", "board", "root_code"])
    update_csv_in_place(ADDITIONAL_CSV, additional_rows, match_keys=["date", "system", "board", "root_code"])

    print("\nCorrected basic rows:")
    print(pd.DataFrame(basic_rows)[["date", "system", "board", "root_code", "root_length_cm", "root_area_cm2"]].to_string(index=False))
    print("\nCorrected additional-metrics rows:")
    print(pd.DataFrame(additional_rows)[["date", "board", "root_code", "root_solidity", "total_root_network_length_cm", "browning_index_median"]].to_string(index=False))
    print(f"\nDebug overlays saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
