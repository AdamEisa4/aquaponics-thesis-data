"""
Additional Root Metrics: Branching Complexity, Solidity & Browning Index
==========================================================================

Extends the measurements produced by tryingrootscode.py with a small set of
extra metrics selected from the root system architecture (RSA) / root health
literature. This script is fully separate from tryingrootscode.py and does
NOT import or modify it: tryingrootscode.py is a top-level script (it loads
the YOLO model and runs its full pipeline as module-level code), so it can't
be imported safely. Instead, the same segmentation logic (YOLO box -> crop ->
color-threshold mask -> connected-component cleanup) is duplicated here,
kept in lockstep with tryingrootscode.py's process_image().

The skeleton cleanup used for the branching metrics (morphological closing,
largest-component keep, spur pruning) is imported from root_length_skeleton.py
-- the same module tryingrootscode.py already relies on for root_length_cm --
so the noise-fragmentation failure mode already solved there (see that file's
docstring) is reused rather than re-solved.

New metrics
-----------
Structure / density:
    root_solidity             = mask_area / convex_hull_area
                                (RhizoVision Explorer, DIRT: fraction of the
                                convex hull actually filled by root material;
                                a bushy, multi-branched root fills more of its
                                hull than a single sparse taproot. Computed
                                directly from the mask contour, no skeleton
                                needed -> essentially immune to the small-hole
                                / disconnected-root-hair noise that broke the
                                naive skeleton length approach, since a few
                                stray pixels barely move a convex hull.)
    convex_hull_area_cm2      companion measurement (RhizoVision Explorer)

Structure / network length (see IMPORTANT CAVEAT below):
    total_root_network_length_cm   sum of all cleaned + spur-pruned skeleton
                                    segment lengths (RhizoVision/DIRT/WinRHIZO
                                    "Total Root Length" -- the classic RSA
                                    trait). Unlike the existing root_length_cm
                                    in tryingrootscode.py (longest single path
                                    from the base to the farthest tip, i.e.
                                    closer to "depth"), this sums ALL branches,
                                    so it is a genuinely different, biologically
                                    complementary signal.
    root_length_density_per_cm     total_root_network_length_cm /
                                    convex_hull_area_cm2 -- how much root
                                    material per unit area explored.
    experimental_branch_point_count / experimental_root_tip_count
                                    Skeleton graph nodes with degree>=3 / ==1.
                                    Diagnostic columns only -- see caveat.

    IMPORTANT CAVEAT (found during this script's own visual QA, not just
    anticipated): these lettuce root images are dense, overlapping mats
    viewed through glass, not spread-out root crowns. Skeletonizing that
    kind of mask produces a mesh full of small loops -- from real root
    strands crossing each other in the 2D projection, not only from mask
    holes -- and mesh loops inflate topological branch/tip COUNTS combin-
    atorially. On a sample QA image, raw branch points came out at 12,130;
    even after adding small-hole filling (<=200px, on top of the existing
    closing + spur-pruning) it only dropped to ~1,400-3,600 -- still not a
    biologically plausible lateral-root count. Total skeleton LENGTH is far
    less sensitive to the same noise (a loop adds a little length, not two
    extra "branch points" each), so total_root_network_length_cm /
    root_length_density_per_cm are kept as the recommended structural-
    complexity metrics, while branch/tip counts are kept only as unreliable,
    clearly-labeled diagnostic columns -- do not use them for statistics
    without further work (e.g. overlap-aware segmentation). Both the length
    and count metrics should still be read as comparative/relative indices
    across images from this same setup, not literal absolute totals.

Color / health:
    browning_index_median/mean/iqr   CIELAB Browning Index (BI), a standard
                              produce/tissue-senescence index (BI =
                              100*(x-0.31)/0.17, x = (a*+1.75L*)/
                              (5.645L*+a*-3.012b*)). Unlike the existing
                              yellowness/browning/dark indices (single-channel
                              means or simple thresholds), BI is a validated
                              nonlinear combination of L*, a* and b* built
                              specifically to track browning purity, and needs
                              standard CIELAB units (L in 0-100, a/b centered
                              on 0) -- OpenCV's raw 0-255 Lab is rescaled here.
                              BI's denominator can approach zero for some
                              pixel colors (a known instability of the
                              formula), which was confirmed on sample images
                              (per-pixel BI values up to ~25,000 for a small
                              number of pixels) -- pixels with a near-zero
                              denominator are excluded, and the median (with
                              IQR spread) is reported as the robust headline
                              value rather than the outlier-sensitive mean.

Output: additional_root_metrics.csv, one row per image, sharing the same
root_id convention as tryingrootscode.py's all_root_measurements.csv
(board name + image stem, e.g. board1_a5) so the two CSVs can be joined
without touching the existing output.

Usage:
    python3 root_additional_metrics.py "/path/to/roots_folder" \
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
# Fixed settings (kept identical to tryingrootscode.py)
# =====================================================

MODEL_PATH = "/Users/adameisa/Desktop/PythonProject4/runs/detect/root_detector/weights/best.pt"
CONF_THRESHOLD = 0.25
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

DEFAULT_PIXELS_PER_CM = 71.0
PIXELS_PER_CM_BY_DATE = {
    "1405": 71.0,
    "1805": 71.0,
    "2005": 71.0,
    "2405": 71.0,
    "3105": 71.0,
    "0406": 56.4,
    "1006": 56.4,
}

MIN_BRANCH_LEN_FOR_PRUNING = 6  # same default as root_length_skeleton._prune_spurs


# =====================================================
# Path / metadata helpers (duplicated from tryingrootscode.py)
# =====================================================

def extract_board_number(path_parts):
    for part in reversed(path_parts):
        match = re.search(r"board\s*_?(\d+)", part, re.IGNORECASE)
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


def get_pixels_per_cm(date_str):
    return PIXELS_PER_CM_BY_DATE.get(date_str, DEFAULT_PIXELS_PER_CM)


# =====================================================
# Segmentation (duplicated from tryingrootscode.py process_image,
# stripped down to just what's needed: full_mask + clean_mask_crop)
# =====================================================

def segment_root(image, model):
    """
    Returns None if no root detected / empty crop / empty mask.
    Otherwise returns a dict with: full_mask, clean_mask_crop, crop,
    x1, y1, x2, y2 (crop bbox in full image coords), conf, cls_name.
    """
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
# New metric 1: Solidity (mask area / convex hull area)
# =====================================================

def compute_solidity(clean_mask_crop, pixels_per_cm):
    """
    Robust to small mask noise by construction: a convex hull barely
    moves when a few isolated pixels or small holes are present, unlike
    a skeleton, which can fragment or sprout spurious branches from the
    same noise (see root_length_skeleton.py docstring).
    """
    mask_area_px = int(np.count_nonzero(clean_mask_crop))
    if mask_area_px == 0:
        return {
            "root_solidity": np.nan,
            "convex_hull_area_px": 0,
            "convex_hull_area_cm2": 0.0,
        }

    contours, _ = cv2.findContours(clean_mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {
            "root_solidity": np.nan,
            "convex_hull_area_px": 0,
            "convex_hull_area_cm2": 0.0,
        }

    all_points = np.vstack(contours)
    hull = cv2.convexHull(all_points)
    hull_area_px = cv2.contourArea(hull)

    if hull_area_px <= 0:
        return {
            "root_solidity": np.nan,
            "convex_hull_area_px": 0,
            "convex_hull_area_cm2": 0.0,
        }

    solidity = mask_area_px / hull_area_px
    # Numerical edge case: contourArea under-counts thin one-pixel-wide
    # masks relative to countNonZero, which can push the ratio just above 1.
    solidity = float(min(solidity, 1.0))

    return {
        "root_solidity": solidity,
        "convex_hull_area_px": float(hull_area_px),
        "convex_hull_area_cm2": hull_area_px / (pixels_per_cm ** 2),
        "convex_hull_points": hull,
    }


# =====================================================
# New metric 2: Total root network length / density
# (+ experimental branch-point/tip counts, see module docstring caveat)
# =====================================================

# Background components (holes) at or below this pixel area are treated as
# segmentation noise and filled in before skeletonizing -- e.g. a small gap
# where thresholding missed a thin/dim bit of a root strand. This is IN
# ADDITION to root_length_skeleton.py's own closing + largest-component-keep
# (that module is used unmodified; this extra step lives only here). The
# threshold was picked by inspecting the actual hole-size distribution on a
# sample image: most holes are tiny (median ~44px) but numerous, while a
# small number of large holes are real background, not noise -- 200px sits
# below where that distribution's tail starts (90th percentile ~500px), so
# it clears out small noise without merging genuinely separate root strands.
HOLE_FILL_MAX_AREA_PX = 200


def _fill_small_holes(mask_u8, max_hole_area):
    """Fill background components that don't touch the image border and are
    below max_hole_area -- i.e. holes fully enclosed by root material."""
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
    """Neighbor count (8-connectivity) for every skeleton pixel."""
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
    """
    Total root network length = sum of all cleaned + spur-pruned skeleton
    segment lengths (the classic RSA "Total Root Length" trait, distinct
    from tryingrootscode.py's root_length_cm which is only the longest
    single path). Computed after: small-hole fill (this module) -> closing
    + largest-component-keep (root_length_skeleton._clean_mask_for_skeleton,
    imported unmodified) -> skeletonize -> spur pruning
    (root_length_skeleton._prune_spurs, imported unmodified).

    Branch-point/tip counts are also returned, but as clearly-marked
    "experimental" values: testing on sample images showed these dense,
    overlapping DWC root mats produce skeleton meshes with thousands of
    topological branch points, which is not a biologically meaningful
    lateral-root count (see module docstring). They're kept for QA/
    visualization only.
    """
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
# New metric 3: CIELAB Browning Index
# =====================================================

def _opencv_lab_to_standard(L_cv, A_cv, B_cv):
    """
    OpenCV's cv2.COLOR_BGR2LAB stores L in [0,255] and a*/b* in [0,255]
    centered at 128, not the standard CIELAB ranges (L in [0,100], a*/b*
    roughly [-128,127]) that the Browning Index formula assumes. Rescale
    before computing BI; the existing avg_L/avg_A/avg_B_lab columns in
    tryingrootscode.py intentionally keep the raw OpenCV scale (they're
    used as relative/comparative indices there, not literature BI), so
    this conversion is local to this script.
    """
    L = L_cv.astype(np.float64) * (100.0 / 255.0)
    a = A_cv.astype(np.float64) - 128.0
    b = B_cv.astype(np.float64) - 128.0
    return L, a, b


DENOM_EPSILON = 1.0  # standard-CIELAB units; see note below


def compute_browning_index(root_pixels_lab_cv):
    """
    BI = 100 * (x - 0.31) / 0.17
    x = (a* + 1.75*L*) / (5.645*L* + a* - 3.012*b*)

    Standard produce/plant-tissue browning index (see e.g. the CIELAB
    browning-index literature on postharvest senescence). Distinct from
    the existing yellowness/browning/dark measures: it's a validated
    nonlinear combination of all three Lab channels built specifically
    to track "brown purity", not a single-channel mean or hue threshold.

    The formula divides by (5.645L*+a*-3.012b*), which can come close to
    zero for some pixel colors -- confirmed on a sample image, where a
    small fraction of pixels (mostly near-white root sections/edges) blew
    up to |BI| in the thousands even though the denominator was never
    exactly zero. Pixels with |denominator| < DENOM_EPSILON are excluded
    as ill-defined for this formula, and the median (with IQR) is reported
    as the headline value since it stayed stable (~45 regardless of the
    exact epsilon used) while the mean was still pulled around by the
    remaining tail.
    """
    L_cv = root_pixels_lab_cv[:, 0]
    A_cv = root_pixels_lab_cv[:, 1]
    B_cv = root_pixels_lab_cv[:, 2]

    L, a, b = _opencv_lab_to_standard(L_cv, A_cv, B_cv)

    denom = 5.645 * L + a - 3.012 * b
    valid = np.abs(denom) >= DENOM_EPSILON

    if not np.any(valid):
        return {
            "browning_index_median": np.nan,
            "browning_index_mean": np.nan,
            "browning_index_iqr": np.nan,
        }

    x = (a[valid] + 1.75 * L[valid]) / denom[valid]
    bi = 100.0 * (x - 0.31) / 0.17

    p25, p75 = np.percentile(bi, [25, 75])

    return {
        "browning_index_median": float(np.median(bi)),
        "browning_index_mean": float(np.mean(bi)),
        "browning_index_iqr": float(p75 - p25),
    }


# =====================================================
# Debug visualization
# =====================================================

def save_debug_visualization(out_path, clean_mask_crop, structural, solidity_result, browning=None):
    """
    Visual QA image: mask dimmed gray, skeleton in cyan, experimental branch
    points as red dots, experimental root tips as yellow dots, convex hull
    outline in green. Branch/tip counts are shown but labeled "experimental"
    -- see module docstring caveat about mesh-loop inflation on these images.
    """
    h, w = clean_mask_crop.shape[:2]
    vis = cv2.cvtColor(clean_mask_crop, cv2.COLOR_GRAY2BGR)
    vis = (vis * 0.5).astype(np.uint8)  # dim the mask so overlays stand out

    for (y, x) in structural.get("skeleton_coords", []):
        vis[y, x] = (255, 255, 0)  # cyan skeleton

    hull = solidity_result.get("convex_hull_points")
    if hull is not None:
        cv2.polylines(vis, [hull], isClosed=True, color=(0, 200, 0), thickness=1)

    for (y, x) in structural.get("tip_coords", []):
        cv2.circle(vis, (x, y), 3, (0, 255, 255), -1)  # yellow tips

    for (y, x) in structural.get("branch_point_coords", []):
        cv2.circle(vis, (x, y), 4, (0, 0, 255), -1)  # red branch points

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

def process_image(image_path, root_dir, model, debug_dir=None):
    image_path = str(image_path)
    image = cv2.imread(image_path)

    path_parts = Path(image_path).parts
    date_str = extract_date_from_path(image_path, root_dir)
    board_num = extract_board_number(path_parts)
    board_name = f"board{board_num}" if board_num is not None else "unknown"
    system_by_board = system_from_board(board_num)
    pixels_per_cm = get_pixels_per_cm(date_str)
    root_code = Path(image_path).stem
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

def main():
    parser = argparse.ArgumentParser(
        description="Compute additional root metrics (solidity, branching, browning index) "
                    "into a separate CSV, joinable on root_id with tryingrootscode.py's output."
    )
    parser.add_argument("root_dir", type=str, help="Folder containing root images (searched recursively)")
    parser.add_argument("--output_dir", type=str, default=None,
                         help="Where to save the CSV and debug images. "
                              "Default: <root_dir>/additional_root_metrics_outputs")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only process the first N images found (useful for quick tests)")
    parser.add_argument("--debug_images", action="store_true",
                         help="Save a visual QA image per root showing skeleton/branch points/convex hull")
    args = parser.parse_args()

    root_dir = args.root_dir
    if not os.path.isdir(root_dir):
        raise NotADirectoryError(f"Root folder not found: {root_dir}")

    output_dir = args.output_dir or os.path.join(root_dir, "additional_root_metrics_outputs")
    os.makedirs(output_dir, exist_ok=True)

    debug_dir = None
    if args.debug_images:
        debug_dir = os.path.join(output_dir, "debug_images")
        os.makedirs(debug_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "additional_root_metrics.csv")

    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)
    print("YOLO model loaded.")

    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(Path(root_dir).rglob(f"*{ext}"))
    image_files = [
        p for p in image_files
        if "all_roots_analysis_outputs" not in str(p)
        and "additional_root_metrics_outputs" not in str(p)
        and "batch_root_outputs" not in str(p)
        and "debug_images" not in str(p)
        # root_graphs / root_statistics are downstream plotting/report outputs
        # (make_root_graphs_DAT.py, make_root_statistics_report_DAT.py) that
        # can live inside the same roots/ tree. Found by running on the real
        # experiment 1 data: without this, 18 of 24 chart PNGs in root_graphs
        # got a false-positive YOLO "root" detection and produced garbage
        # numeric rows in the output CSV.
        and "root_graphs" not in str(p)
        and "root_statistics" not in str(p)
    ]
    image_files = sorted(image_files)

    if args.limit is not None:
        image_files = image_files[:args.limit]

    print(f"Found {len(image_files)} images to process.")

    results = []
    for image_path in image_files:
        print(f"Processing: {image_path}")
        try:
            row = process_image(image_path, root_dir, model, debug_dir=debug_dir)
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
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\nDone. {len(df)} rows written to: {csv_path}")
    if debug_dir is not None:
        print(f"Debug images saved to: {debug_dir}")


if __name__ == "__main__":
    main()
