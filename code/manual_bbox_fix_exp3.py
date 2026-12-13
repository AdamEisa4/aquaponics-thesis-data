"""
Manual Bounding-Box Correction -- Experiment 3 (contamination/truncation cases)
=================================================================================

Why this exists
----------------
A confidence<0.5 visual QA pass over all 108 experiment-3 root
measurements found 7 rows where the automatic YOLO box was either too
tight (missing real root that extends well outside it -- truncation),
too loose (including the reflective glass edge, or wall/ceiling texture,
inflating area/width), or -- in one case -- positioned so that the
color-threshold mask missed the actual dense root mass entirely and
picked up a thin pale stray strand instead. Manual boxes (and, where
needed, exclude regions) were picked by visual inspection with a
pixel-grid overlay, the same procedure used for the equivalent
experiment-2 fixes (see manual_bbox_fix_exp2.py). Reuses the exact same
crop -> mask -> measure logic as tryingrootscode_exp3.py -- only the
box's source changes (manual instead of YOLO).

Usage
-----
.venv/bin/python manual_bbox_fix_exp3.py
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from root_length_skeleton import longest_path_length_cm

ROOT_DIR = "/Users/adameisa/Desktop/experiment3/roots"
OUT_DIR = os.path.join(ROOT_DIR, "manual_bbox_fix_exp3")
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(ROOT_DIR, "all_root_measurements_exp3.csv")

CASES = [
    {
        "image_path": os.path.join(ROOT_DIR, "2407/leftsystem/board2/b3.jpg"),
        "manual_box": (520, 280, 900, 1150), "exclude_boxes": [],
        "date": "2407", "system": "left_system", "board": "board2", "root_code": "b3",
        "reason": "YOLO box included the glass-edge reflection and cut off root extending further down; re-boxed tightly around the real root.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "2407/rightsystem/board4/c4.jpg"),
        "manual_box": (600, 0, 1080, 1420), "exclude_boxes": [],
        "date": "2407", "system": "right_system", "board": "board4", "root_code": "c4",
        "reason": "YOLO box included the glass-edge reflection and cut off long straggler strands below; re-boxed to include full root, exclude reflection.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "2807/leftsystem/board2/b3.jpeg"),
        "manual_box": (850, 0, 2450, 2150), "exclude_boxes": [(2100, 0, 2450, 2150)],
        "date": "2807", "system": "left_system", "board": "board2", "root_code": "b3",
        "reason": "YOLO box was badly misaligned for this large arced root (missed left portion, extended into empty background on the right including a neighboring plant's root visible through the glass); re-boxed around the actual root.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "1707/rightsystem/board5/c5.jpg"),
        "manual_box": (370, 400, 720, 660), "exclude_boxes": [],
        "date": "1707", "system": "right_system", "board": "board5", "root_code": "c5",
        "reason": "YOLO box included a wall crack/texture patch to the upper-left that the mask picked up as if it were root; re-boxed tightly around just the real root.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "2407/rightsystem/board4/a1.jpg"),
        "manual_box": (100, 250, 870, 1500), "exclude_boxes": [],
        "date": "2407", "system": "right_system", "board": "board4", "root_code": "a1",
        "reason": "YOLO box was far too tight (only the upper root mass); extended to include long straggler strands reaching down to the water surface.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "2407/rightsystem/board4/b5.jpg"),
        "manual_box": (90, 440, 983, 1370), "exclude_boxes": [],
        "date": "2407", "system": "right_system", "board": "board4", "root_code": "b5",
        "reason": "YOLO box missed the left edge of the root and extended past the water surface (risking reflection double-counting); re-boxed to the real extent, stopping just above the waterline.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "3107/leftsystem/board3/b4.jpeg"),
        "manual_box": (600, 600, 2150, 2700), "exclude_boxes": [],
        "date": "3107", "system": "left_system", "board": "board3", "root_code": "b4",
        "reason": "The automatic mask missed the actual dense root mass (visible top-right of the YOLO box) and instead picked up a thin pale stray strand elsewhere in the box; re-boxed tightly around the real dense root.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "2107/leftsystem/board2/a4.jpg"),
        "manual_box": (530, 260, 880, 1220), "exclude_boxes": [],
        "date": "2107", "system": "left_system", "board": "board2", "root_code": "a4",
        "reason": "YOLO produced no detection at all despite a clearly visible root; manual box added.",
    },
    {
        "image_path": os.path.join(ROOT_DIR, "2107/rightsystem/board5/c5.jpg"),
        "manual_box": (150, 200, 520, 1080), "exclude_boxes": [],
        "date": "2107", "system": "right_system", "board": "board5", "root_code": "c5",
        "reason": "YOLO produced no detection at all despite a clearly visible root; manual box added.",
    },
]


def load_calibration_table():
    calib_path = os.path.join(ROOT_DIR, "scale", "calibration_table.csv")
    df = pd.read_csv(calib_path, dtype={"date": str})
    return {row["date"]: float(row["pixels_per_cm"]) for _, row in df.iterrows() if pd.notna(row["pixels_per_cm"])}


def build_masks(image, x1, y1, x2, y2, exclude_boxes=None):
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


def compute_row(image, image_path, date_str, system, board, root_code, pixels_per_cm,
                 x1, y1, x2, y2, exclude_boxes, reason):
    crop, clean_mask_crop, full_mask, (x1, y1, x2, y2) = build_masks(image, x1, y1, x2, y2, exclude_boxes)

    ys, xs = np.where(full_mask > 0)
    if len(xs) == 0:
        return None

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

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
        "date": date_str, "system": system, "board": board, "root_code": root_code,
        "root_id": f"{board}_{root_code}",
        "image_name": os.path.basename(image_path), "image_path": image_path,
        "status": "ok", "detected_class": "manual_box", "confidence": np.nan,
        "pixels_per_cm": pixels_per_cm,
        "yolo_bbox_x1": x1, "yolo_bbox_y1": y1, "yolo_bbox_x2": x2, "yolo_bbox_y2": y2,
        "mask_bbox_x_min": int(x_min), "mask_bbox_y_min": int(y_min),
        "mask_bbox_x_max": int(x_max), "mask_bbox_y_max": int(y_max),
        "root_length_px": int(y_max - y_min), "root_length_cm": root_length_cm,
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
            (df["date"] == new_row["date"]) & (df["system"] == new_row["system"])
            & (df["board"] == new_row["board"]) & (df["root_code"] == new_row["root_code"])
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
        row = compute_row(
            image, case["image_path"], case["date"], case["system"], case["board"], case["root_code"],
            pixels_per_cm, x1, y1, x2, y2, case.get("exclude_boxes"), case["reason"],
        )
        if row is None:
            print(f"WARNING: no mask pixels found for {case['image_path']}")
            continue
        rows.append(row)

    update_csv_in_place(CSV_PATH, rows)

    print("\nCorrected rows:")
    print(pd.DataFrame(rows)[["date", "system", "board", "root_code", "root_length_cm", "root_area_cm2"]].to_string(index=False))
    print(f"\nDebug overlays saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
