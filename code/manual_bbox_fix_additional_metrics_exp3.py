"""
Manual Bounding-Box Correction -- Experiment 3, additional-metrics file
==========================================================================

Why this exists
----------------
manual_bbox_fix_exp3.py already applied 9 manual box corrections to
all_root_measurements_exp3.csv (the basic pipeline output). This mirrors
that fix into additional_root_metrics_exp3.csv (solidity, network length,
branch/tip counts, browning index) -- exactly the same pattern
manual_bbox_fix_exp2.py used for experiment 2 (it updated BOTH
all_root_measurements_exp2.csv and additional_root_metrics_exp2.csv from
the same CASES list). additional_root_metrics_exp3.csv didn't exist yet
when manual_bbox_fix_exp3.py was written, so this fills that gap now
without touching either existing script.

CASES are imported directly from manual_bbox_fix_exp3.py (same 9 manual
boxes/exclude-regions, picked once by visual pixel-grid inspection --
no reason to re-derive or re-type them here). Only the metric-computation
logic is duplicated, from root_additional_metrics_exp3.py's
compute_solidity() / compute_structural_metrics() / compute_browning_index(),
kept in lockstep with that file for the same reason it doesn't import
tryingrootscode_exp3.py.

Two of the 9 cases (2107/leftsystem/board2/a4, 2107/rightsystem/board5/c5)
were "no_detection_or_empty_mask" in additional_root_metrics_exp3.csv (YOLO
found nothing there, same as in the basic pipeline) -- this fix turns them
into real "ok" rows.

Usage
-----
.venv/bin/python manual_bbox_fix_additional_metrics_exp3.py
"""

import os

import cv2
import numpy as np
import pandas as pd

from root_length_skeleton import longest_path_length_cm, _clean_mask_for_skeleton, _prune_spurs
from skimage.morphology import skeletonize

from manual_bbox_fix_exp3 import CASES, ROOT_DIR, load_calibration_table, build_masks

ADDITIONAL_CSV = os.path.join(ROOT_DIR, "additional_root_metrics_outputs_exp3", "additional_root_metrics_exp3.csv")
OUT_DIR = os.path.join(ROOT_DIR, "additional_root_metrics_outputs_exp3", "manual_bbox_fix")
os.makedirs(OUT_DIR, exist_ok=True)

HOLE_FILL_MAX_AREA_PX = 200
MIN_BRANCH_LEN_FOR_PRUNING = 6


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
    """Mirrors root_additional_metrics_exp3.py's process_image() full
    column set, using a manual box instead of YOLO. Same logic as
    manual_bbox_fix_exp2.py's compute_additional_row()."""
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


def update_csv_in_place(csv_path, new_rows):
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
        mask = (
            (df["date"] == new_row["date"]) & (df["board"] == new_row["board"])
            & (df["root_code"] == new_row["root_code"])
        )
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
    calib = load_calibration_table()
    rows = []
    for case in CASES:
        image = cv2.imread(case["image_path"])
        pixels_per_cm = calib[case["date"]]
        x1, y1, x2, y2 = case["manual_box"]
        row = compute_additional_row(
            image, case["image_path"], case["date"], case["system"], case["board"], case["root_code"],
            pixels_per_cm, x1, y1, x2, y2, case.get("exclude_boxes"), case["reason"],
        )
        rows.append(row)

    update_csv_in_place(ADDITIONAL_CSV, rows)

    print("\nCorrected additional-metrics rows:")
    print(pd.DataFrame(rows)[["date", "board", "root_code", "root_solidity",
                               "total_root_network_length_cm", "browning_index_median"]].to_string(index=False))
    print(f"\nDebug overlays saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
