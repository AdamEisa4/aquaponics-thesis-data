"""
Ground-truth analysis for experiment 2. Reuses the corrected core functions
from ground_truth_grid_analysis.py (crop_to_blue_mat, segment_against_blue,
measure_root, measure_leaf_area, load_image) but adapts to experiment 2's
folder structure, which nests root/leaf photos one level deeper than
experiment 1:

    GRID_DIR/
        leftsystem/ (or rightsystem)
            board1/ (or board2 , board3, ... -- note some board folders have
                     a stray trailing space in their name; harmless, handled
                     by iterating os.listdir() directly rather than hardcoding
                     names)
                a1/  (or b6, c3, ... -- the plant identifier)
                    root/
                        IMG_xxxx.jpeg   (arbitrary filename, not "root.jpg")
                    leaf /  (folder name may have a trailing space)
                        IMG_yyyy.jpeg

Classification of root vs. leaf is therefore done from the SUBFOLDER name
(root/leaf), not the image filename, since filenames here are just the
camera's default IMG_#### naming.

Also uses a more robust grid-scale detector than the original FFT-based one:
experiment 1 showed the FFT approach silently locks onto the wrong spatial
frequency (off by ~2x in either direction) on a meaningful fraction of
photos, without necessarily throwing its own reliability warning. The
robust detector below instead finds a strip of the image that is entirely
mat background (no root/leaf material, via the segmentation mask), averages
over many rows/columns to cancel noise, and finds the actual periodic
darkness peaks (grid lines) directly -- the same manual method used to
verify/correct experiment 1's numbers, now applied consistently up front.
"""
import os
import sys
import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, os.path.dirname(__file__))
from ground_truth_grid_analysis import (
    crop_to_blue_mat, segment_against_blue, measure_root, measure_leaf_area, load_image
)

GRID_DIR = "/Users/adameisa/Desktop/experiment2/lastday"
OUTPUT_CSV = "ground_truth_measurements_exp2.csv"


def _peak_spacing(profile, min_spacing=20, max_spacing=250):
    """Median spacing between the dominant periodic dark peaks in a 1D
    brightness profile (grid lines are darker than the mat)."""
    if profile.std() < 2.0:
        return None  # near-flat band -- no real signal, would just be noise
    profile = profile - profile.mean()
    inv = -profile
    peaks, _ = find_peaks(inv, prominence=max(3.0, inv.std() * 0.8), distance=min_spacing)
    if len(peaks) < 3:
        return None
    spacings = np.diff(peaks)
    spacings = spacings[(spacings >= min_spacing) & (spacings <= max_spacing)]
    if len(spacings) < 2:
        return None
    return float(np.median(spacings))


def detect_grid_scale_robust(cropped_bgr, mask, band=140, stride=60):
    """
    Finds px_per_cm by locating clean (foreground-free) horizontal and
    vertical bands via the segmentation mask, then measuring the actual
    periodic grid-line spacing within them directly (not via FFT global
    peak, which proved unreliable on ~25% of experiment 1's photos).
    Returns None if no sufficiently clean band is found.
    """
    gray = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY).astype(float)
    h, w = gray.shape
    fg = mask > 0

    candidates = []

    # horizontal bands (measure column spacing)
    for y0 in range(0, h - band, stride):
        band_fg = fg[y0:y0 + band, :]
        if band_fg.mean() > 0.02:  # skip bands touching any plant material
            continue
        profile = gray[y0:y0 + band, :].mean(axis=0)
        spacing = _peak_spacing(profile)
        if spacing:
            candidates.append(spacing)

    # vertical bands (measure row spacing)
    for x0 in range(0, w - band, stride):
        band_fg = fg[:, x0:x0 + band]
        if band_fg.mean() > 0.02:
            continue
        profile = gray[:, x0:x0 + band].mean(axis=1)
        spacing = _peak_spacing(profile)
        if spacing:
            candidates.append(spacing)

    if not candidates:
        return None

    candidates = np.array(candidates)
    med = np.median(candidates)
    # keep only candidates close to the median (drop stray outliers from
    # scratches/shadows that happened to look periodic in one band)
    good = candidates[np.abs(candidates - med) / med < 0.15]
    if len(good) == 0:
        good = candidates
    px_per_grid_square = float(np.median(good))
    return px_per_grid_square / 2.0, len(good), len(candidates)


def main():
    rows = []
    for system in sorted(os.listdir(GRID_DIR)):
        system_path = os.path.join(GRID_DIR, system)
        if not os.path.isdir(system_path):
            continue
        for board in sorted(os.listdir(system_path)):
            board_path = os.path.join(system_path, board)
            if not os.path.isdir(board_path):
                continue
            for plant_id in sorted(os.listdir(board_path)):
                plant_path = os.path.join(board_path, plant_id)
                if not os.path.isdir(plant_path):
                    continue

                row = {"system": system.strip(), "board": board.strip(), "plant_id": plant_id.strip()}

                subfolders = [d for d in os.listdir(plant_path)
                              if os.path.isdir(os.path.join(plant_path, d))]
                for sub in subfolders:
                    sub_lower = sub.strip().lower()
                    if 'root' in sub_lower:
                        kind = 'root'
                    elif 'leaf' in sub_lower:
                        kind = 'leaf'
                    else:
                        print(f"WARNING: subfolder '{sub}' in {plant_path} is neither "
                              f"root nor leaf; skipping.")
                        continue

                    sub_path = os.path.join(plant_path, sub)
                    files = [f for f in os.listdir(sub_path)
                             if f.lower().endswith(('.jpg', '.jpeg', '.heic', '.png'))]
                    if len(files) != 1:
                        print(f"WARNING: expected 1 image in {sub_path}, found {len(files)} "
                              f"({files}). Using the first one if any.")
                    if not files:
                        continue
                    f = files[0]

                    img = load_image(os.path.join(sub_path, f))
                    if img is None:
                        print(f"WARNING: failed to load {sub_path}/{f}")
                        continue
                    cropped = crop_to_blue_mat(img)
                    mask = segment_against_blue(cropped)
                    result = detect_grid_scale_robust(cropped, mask)
                    if result is None:
                        print(f"WARNING: grid scale detection failed for {sub_path}/{f}; "
                              f"verify manually.")
                        continue
                    px_per_cm, n_good, n_total = result

                    if kind == "root":
                        length_cm, area_cm2 = measure_root(mask, px_per_cm)
                        row["true_root_length_cm"] = round(length_cm, 2)
                        row["true_root_area_cm2"] = round(area_cm2, 2)
                        row["root_px_per_cm"] = round(px_per_cm, 2)
                    else:
                        area_cm2, leaf_count = measure_leaf_area(mask, px_per_cm)
                        row["true_leaf_area_cm2"] = round(area_cm2, 2)
                        row["leaf_px_per_cm"] = round(px_per_cm, 2)
                        row["leaf_count"] = leaf_count

                rows.append(row)
                print(f"Processed {system}/{board}/{plant_id}: {row}")

    df = pd.DataFrame(rows)
    cols = ["system", "board", "plant_id", "true_leaf_area_cm2", "leaf_px_per_cm",
            "leaf_count", "true_root_length_cm", "true_root_area_cm2", "root_px_per_cm"]
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
