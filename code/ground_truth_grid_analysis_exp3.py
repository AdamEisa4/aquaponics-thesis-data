"""
Ground-truth analysis for experiment 3. Reuses the corrected core functions
from ground_truth_grid_analysis.py and the robust grid-scale detector from
ground_truth_grid_analysis_exp2.py, but adapts to experiment 3's folder
structure:

    GRID_DIR/
        leftsystem/ (or rightsystem)
            board1/ (or board2, board3, ...)
                a5/   (or b4, c3, ... -- the plant identifier)
                    IMG_3068.jpeg   (root -- lower IMG number in the pair)
                    IMG_3069.jpeg   (leaf -- higher IMG number in the pair)

Neither the filename nor any subfolder says which image is root vs. leaf
here -- both are generic camera filenames directly inside the plant folder.
A first attempt assumed the photographer always shot root first (lower IMG
number), cross-checked against blob count from the segmentation mask (leaf
photos have many separate blobs, root photos look like one clump). That
heuristic under-detected reversals (a root photo can itself fragment into
many blobs, masking a reversal), so EVERY one of the 18 pairs was instead
opened and visually inspected directly. The shooting order turned out to be
inconsistent -- 11 of 18 pairs have leaf shot before root -- so the
verified mapping below (IMG number -> kind) is used as ground truth rather
than any positional or heuristic rule.
"""
import os
import re
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from ground_truth_grid_analysis import (
    crop_to_blue_mat, segment_against_blue, measure_root, measure_leaf_area, load_image
)
from ground_truth_grid_analysis_exp2 import detect_grid_scale_robust

GRID_DIR = "/Users/adameisa/Desktop/experiment3/lastday"
OUTPUT_CSV = "ground_truth_measurements_exp3.csv"

# Verified by directly viewing every one of the 36 photos.
IMG_KIND = {
    3068: "root", 3069: "leaf",
    3066: "root", 3067: "leaf",
    3064: "leaf", 3065: "root",
    3062: "root", 3063: "leaf",
    3060: "leaf", 3061: "root",
    3058: "leaf", 3059: "root",
    3056: "leaf", 3057: "root",
    3054: "root", 3055: "leaf",
    3052: "leaf", 3053: "root",
    3075: "leaf", 3076: "root",
    3073: "leaf", 3074: "root",
    3071: "root", 3072: "leaf",
    3081: "leaf", 3082: "root",
    3079: "leaf", 3080: "root",
    3077: "root", 3078: "leaf",
    3088: "leaf", 3089: "root",
    3086: "leaf", 3087: "root",
    3084: "root", 3085: "leaf",
}

# board1 and board3's plant-folder names were swapped during data collection
# (confirmed against all_root_measurements_exp3.csv / additional_root_metrics
# _exp3.csv, which already carry the correct labels). board1's folder names
# (a5, b4, c3) are correct as-is; board3's folder names need remapping to
# their true plant IDs. This only relabels plant_id -- the underlying photos
# and measurements for those rows are unchanged.
PLANT_ID_OVERRIDES = {
    "board3": {"a5": "a3", "b4": "b2", "c3": "c1"},
}

# Manually verified px_per_cm overrides. In each case the automatic detector's
# outlier filter compared candidate bands against the RAW median of ALL bands
# (including noisy/unreliable ones); when that raw median itself happened to
# coincide with an outlier band -- pure chance of the specific noise in that
# photo -- the filter kept only that single outlier and discarded the real
# (larger) consistent cluster. Confirmed by direct ruler-overlay inspection
# of multiple independent clean regions in each photo:
#   - IMG_3067 (l1/b4 leaf): reported 37.75 px/cm from 2 disagreeing candidates
#     (46.5, 104.5); a wide clean strip gave 5 consistent readings (101-104px,
#     median 102px) -> true value ~51.0 px/cm.
#   - IMG_3062 (board2/a4 root): reported 29.75 px/cm from a lone candidate
#     (59.5px) that coincided with the raw median; the real signal is a tight
#     cluster around 135-150px seen consistently across two independent wide
#     strips (31 pooled readings, median 146px) -> true value ~73.0 px/cm.
#   - IMG_3065 (board1/c3 root): reported 45.5 px/cm from a lone candidate
#     (91px); real signal is a tight cluster around 130-165px (31 pooled
#     readings, median 144px) -> true value ~72.0 px/cm.
#   - IMG_3064 (board1/c3 leaf), IMG_3073 (board4/b5 leaf): leaf material
#     covers most of each frame, leaving so little clean background that the
#     band scan found only 1-2 candidates total -- no cross-validation was
#     even possible, and that lone reading (169.5px / 167px) was wrong. A
#     wide clean strip with a larger peak min-distance (suppressing spurious
#     sub-harmonic peaks) gave 4-5 highly consistent readings in each (101-
#     104px) -> true values ~51.5 and ~51.25 px/cm. Independently confirmed
#     by the user via each plant's wet leaf weight against the weight-area
#     relationship of the other 16 plants (predicted 51.3 and 52.8 px/cm).
PX_PER_CM_OVERRIDES = {
    3067: 51.0,
    3062: 73.0,
    3065: 72.0,
    3064: 51.5,
    3073: 51.25,
}


def img_number(filename):
    m = re.search(r'(\d+)', filename)
    return int(m.group(1)) if m else 0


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

                files = [f for f in os.listdir(plant_path)
                         if f.lower().endswith(('.jpg', '.jpeg', '.heic', '.png'))]
                if len(files) != 2:
                    print(f"WARNING: expected 2 images in {plant_path}, found {len(files)} "
                          f"({files}).")

                board_clean = board.strip()
                plant_id_clean = plant_id.strip()
                plant_id_clean = PLANT_ID_OVERRIDES.get(board_clean, {}).get(plant_id_clean, plant_id_clean)
                row = {"system": system.strip(), "board": board_clean, "plant_id": plant_id_clean}

                for f in files:
                    num = img_number(f)
                    kind = IMG_KIND.get(num)
                    if kind is None:
                        print(f"WARNING: {plant_path}/{f} (IMG {num}) not in the verified "
                              f"root/leaf mapping; skipping.")
                        continue

                    img = load_image(os.path.join(plant_path, f))
                    if img is None:
                        print(f"WARNING: failed to load {plant_path}/{f}")
                        continue
                    cropped = crop_to_blue_mat(img)
                    mask = segment_against_blue(cropped)

                    if num in PX_PER_CM_OVERRIDES:
                        px_per_cm = PX_PER_CM_OVERRIDES[num]
                    else:
                        result = detect_grid_scale_robust(cropped, mask)
                        if result is None:
                            print(f"WARNING: grid scale detection failed for {plant_path}/{f}; "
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
    check_calibration_sanity(df)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_CSV}")


def check_calibration_sanity(df, threshold=0.30):
    """
    Flags any row whose px_per_cm deviates by more than `threshold` (30% by
    default) from the session median for that column (root_px_per_cm and
    leaf_px_per_cm checked separately). This exact failure mode -- a lone or
    outlier-coincident grid-scale reading slipping through with no other
    candidate to cross-check it against -- has now shown up three times in
    this dataset (twice in root_px_per_cm, once in leaf_px_per_cm), always
    on photos where clutter (root hairs, or a leaf spread wide) left too
    little clean background for the band scan to cross-validate against.
    This is a blunt automatic net for exactly that pattern, to be checked by
    hand before trusting the CSV, not a replacement for it.
    """
    for col in ("root_px_per_cm", "leaf_px_per_cm"):
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        if len(vals) < 3:
            continue
        med = vals.median()
        flagged = df[(df[col].notna()) & ((df[col] - med).abs() / med > threshold)]
        for _, row in flagged.iterrows():
            dev_pct = (row[col] - med) / med * 100
            print(f"SANITY WARNING: {row['system']}/{row['board']}/{row['plant_id']} "
                  f"{col}={row[col]} deviates {dev_pct:+.0f}% from session median {med:.2f} "
                  f"-- verify this photo's grid-scale detection manually before trusting it.")


if __name__ == "__main__":
    main()
