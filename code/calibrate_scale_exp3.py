"""
Per-Date Scale Calibration for Experiment 3
============================================

What this does
---------------
Same measuring-tape calibration problem as experiment 2 (no fixed
pixels-per-cm constant; a ruler photo per date must be converted to a
pixels-per-cm factor), and the SAME tape/method -- confirmed by visual
inspection, this is the identical yellow tape-measure setup used in
experiment 2's roots/scale photos. Rather than re-deriving or duplicating
that (already validated) algorithm, this script imports the core
functions directly from calibrate_scale_exp2.py: isolate_tape (find the
tape by color, rotate horizontal, crop tight), find_best_minor_ticks
(locate the mm/2mm subdivision ticks via the lowest-CV band+threshold
sweep), find_major_ticks + compute_pixels_per_cm_from_majors (measure
the numbered 1cm ticks directly -- this is what replaced an earlier,
error-prone "assume N subdivisions per cm" approach; see
calibrate_scale_exp2.py's own docstring for why).

The only real difference from experiment 2: folder structure. Experiment
2 had roots/scale/<date>/*.jpeg (a subfolder with 1-2 photos per date,
some blown out, needing per-image accept/reject logic and a same-date
median). Experiment 3's roots/scale/ holds ONE flat file per date, named
directly by date (e.g. roots/scale/1707.jpeg) -- no subfolders, no
multiple photos to reconcile. So this script is a thin loop: for each
roots/scale/<date>.jpeg file, run calibrate_one_image (imported
unmodified) once and record its result.

Output
------
<root_dir>/scale/calibration_table.csv with columns:
    date, pixels_per_cm, status, minor_tick_spacing_px, minor_tick_cv,
    n_major_diffs_used, major_diff_cv, inferred_ticks_per_cm

<root_dir>/scale/calibration_debug_images/<date>_ticks.jpg
    Tape crop with detected tick x-positions drawn -- for visual
    sanity-checking before this table is trusted by the root-measurement
    pipeline (same debug output calibrate_scale_exp2.py produces).

Usage
-----
python3 calibrate_scale_exp3.py "/Users/adameisa/Desktop/experiment3/roots"
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import calibrate_scale_exp2 as _exp2
from calibrate_scale_exp2 import (
    CV_ACCEPT_THRESHOLD,
    find_best_minor_ticks,
    find_major_ticks,
    compute_pixels_per_cm_from_majors,
    save_tick_overlay,
    _band_peaks,
)

# Two dates (0608, 3107) also needed a looser major-tick "how much taller
# than baseline counts as a numbered tick" test: 20px minimum excess (the
# default, tuned on experiment 2's photos) missed 2 of the numbered ticks
# on these lower-contrast photos, leaving too few clean inter-tick gaps
# (2, below the module's own MIN_MAJOR_DIFFS=3 floor) to trust a result.
# Lowering it to 10px recovered those 2 ticks with an excellent resulting
# consistency (major_diff_cv 0.023) and did not change the result on the
# other 4 dates (verified by re-running all 6 after this change). This
# reassigns calibrate_scale_exp2's own module-level constant for the
# lifetime of this process only -- it does not edit that file, and has no
# effect on separate runs of calibrate_scale_exp2.py itself.
_exp2.MAJOR_RUN_MIN_EXCESS = 10

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

# calibrate_scale_exp2's isolate_tape() picks the largest-AREA yellow
# connected component. On 2 of experiment 3's 6 scale photos (0608, 3107)
# that selects the wrong blob: a large, sparse, algae-stained patch on the
# tank wall happens to be connected (via a thin bridge) to the true tape
# and has a bigger bounding-box area, even though it's not tape at all.
# Confirmed by direct inspection: the true tape blob has a high fill
# ratio (area / its own minAreaRect area, ~0.8-0.9, since a tape segment
# is a solid rectangle) while the contaminating patch is sparse/scattered
# (~0.2-0.3) despite a larger raw area. Selecting by fill ratio instead
# of raw area fixes both dates without changing behavior on the other 4
# (whose true tape was already both the largest-area AND highest-fill
# component, so this is a strict improvement, not a trade-off).
MIN_COMPONENT_AREA = 2000


def isolate_tape_by_fill_ratio(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([15, 80, 80])
    upper = np.array([35, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return None

    best_idx, best_fill = None, -1.0
    for idx in range(1, num_labels):
        area = stats[idx, cv2.CC_STAT_AREA]
        if area < MIN_COMPONENT_AREA:
            continue
        comp_mask = (labels == idx).astype(np.uint8)
        ys, xs = np.where(comp_mask > 0)
        pts = np.column_stack((xs, ys)).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        rect_area = rw * rh
        fill_ratio = area / rect_area if rect_area > 0 else 0.0
        if fill_ratio > best_fill:
            best_fill = fill_ratio
            best_idx = idx

    if best_idx is None:
        return None

    tape_mask = (labels == best_idx).astype(np.uint8) * 255
    ys, xs = np.where(tape_mask > 0)
    pts = np.column_stack((xs, ys)).astype(np.float32)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
    if rw < rh:
        angle += 90

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rotated_img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
    rotated_mask = cv2.warpAffine(tape_mask, M, (img.shape[1], img.shape[0]))

    ys2, xs2 = np.where(rotated_mask > 0)
    x0, x1r = xs2.min(), xs2.max()
    y0, y1r = ys2.min(), ys2.max()
    return rotated_img[y0:y1r + 1, x0:x1r + 1], rotated_mask[y0:y1r + 1, x0:x1r + 1]


# The same 2 photos are also darker/lower-contrast overall than the other
# 4 (min grayscale value ~125, vs ticks reliably <100 elsewhere), so the
# minor-tick and major-tick darkness thresholds calibrate_scale_exp2 uses
# (up to 175/150) never trigger. Extending the threshold sweep upward
# (kept as an addition here, not a change to calibrate_scale_exp2.py)
# fixes this without affecting the other 4 dates, which already find
# their best (band, threshold) combination at a lower value.
EXTRA_DARK_THRESHOLDS = (185, 195, 205, 215)


def find_best_minor_ticks_extended(tape_crop):
    """Same band/threshold sweep as calibrate_scale_exp2.find_best_minor_ticks,
    plus the extra higher darkness thresholds needed for 0608/3107."""
    best, best_meta = find_best_minor_ticks(tape_crop)
    if best is not None and best["cv"] <= CV_ACCEPT_THRESHOLD:
        return best, best_meta  # already good enough via the base sweep

    h, w = tape_crop.shape[:2]
    band_defs = []
    for frac in (0.15, 0.20, 0.25, 0.30):
        band_defs.append((0, int(h * frac)))
        band_defs.append((int(h * (1 - frac)), h))
    for y0f, y1f in [(0.45, 0.60), (0.50, 0.65), (0.55, 0.68), (0.60, 0.72), (0.58, 0.70)]:
        y0, y1 = int(h * y0f), int(h * y1f)
        if y1 > y0:
            band_defs.append((y0, y1))

    candidates = []
    if best is not None:
        candidates.append((best, best_meta, int(best["peaks"].max() - best["peaks"].min())))
    for (y0, y1) in band_defs:
        if y1 - y0 < 4:
            continue
        band = tape_crop[y0:y1, :]
        for th in EXTRA_DARK_THRESHOLDS:
            r = _band_peaks(band, th)
            if r is None:
                continue
            span = int(r["peaks"].max() - r["peaks"].min())
            candidates.append((r, {"y0": y0, "y1": y1, "thresh": th}, span))

    if not candidates:
        return best, best_meta

    passing = [c for c in candidates if c[0]["cv"] <= CV_ACCEPT_THRESHOLD]
    if passing:
        winner, winner_meta, _ = max(passing, key=lambda c: c[2])
    else:
        winner, winner_meta, _ = min(candidates, key=lambda c: c[0]["cv"])
    return winner, winner_meta


def calibrate_one_image_extended(image_path, debug_dir=None, date_str=None):
    """Same pipeline as calibrate_scale_exp2.calibrate_one_image, but using
    the fill-ratio tape isolation and extended threshold sweep above."""
    image_name = Path(image_path).name
    result = {"image_path": str(image_path), "image_name": image_name}

    img = cv2.imread(str(image_path))
    if img is None:
        result["status"] = "could_not_read"
        return result

    tape = isolate_tape_by_fill_ratio(img)
    if tape is None:
        result["status"] = "no_tape_found"
        return result
    tape_crop, _ = tape

    minor_result, minor_meta = find_best_minor_ticks_extended(tape_crop)
    if minor_result is None:
        result["status"] = "rejected_no_periodic_signal"
        return result
    if minor_result["cv"] > CV_ACCEPT_THRESHOLD:
        result["status"] = "rejected_high_cv"
        result["cv"] = minor_result["cv"]
        return result

    major_x, _run_lengths = find_major_ticks(
        tape_crop, minor_result["peaks"], run_dark_thresh=minor_meta["thresh"]
    )
    calib = compute_pixels_per_cm_from_majors(major_x)
    if calib is None:
        result["status"] = "rejected_major_tick_detection_failed"
        result["cv"] = minor_result["cv"]
        result["n_major_candidates"] = len(major_x)
        return result

    if debug_dir is not None:
        out_path = str(Path(debug_dir) / f"{date_str}_{Path(image_path).stem}_ticks.jpg")
        save_tick_overlay(tape_crop, minor_result, minor_meta, major_x, calib, out_path)

    result.update({
        "status": "ok",
        "pixels_per_cm": calib["pixels_per_cm"],
        "minor_tick_spacing_px": minor_result["mean_spacing"],
        "minor_tick_cv": minor_result["cv"],
        "n_major_diffs_used": calib["n_major_diffs_used"],
        "major_diff_cv": calib["major_diff_cv"],
        "inferred_ticks_per_cm": round(calib["pixels_per_cm"] / minor_result["mean_spacing"]),
    })
    return result


def main():
    parser = argparse.ArgumentParser(description="Per-date scale calibration for experiment 3 root images")
    parser.add_argument("root_dir", type=str, help="experiment3/roots folder (must contain a 'scale' subfolder)")
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    scale_dir = root_dir / "scale"
    if not scale_dir.is_dir():
        raise NotADirectoryError(f"scale folder not found: {scale_dir}")

    debug_dir = scale_dir / "calibration_debug_images"
    debug_dir.mkdir(exist_ok=True)

    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(scale_dir.glob(f"*{ext}"))
    image_files = sorted(image_files)

    rows = []
    for image_path in image_files:
        date_str = image_path.stem
        result = calibrate_one_image_extended(image_path, debug_dir=str(debug_dir), date_str=date_str)
        result["date"] = date_str
        rows.append(result)
        status = result["status"]
        px_per_cm = result.get("pixels_per_cm")
        print(f"{date_str}: {status}" + (f"  px/cm={px_per_cm:.2f}" if px_per_cm is not None else ""))

    df = pd.DataFrame(rows)
    cols = ["date", "pixels_per_cm", "status", "minor_tick_spacing_px", "minor_tick_cv",
            "n_major_diffs_used", "major_diff_cv", "inferred_ticks_per_cm", "image_name"]
    existing_cols = [c for c in cols if c in df.columns]
    df = df[existing_cols].sort_values("date").reset_index(drop=True)

    out_csv = scale_dir / "calibration_table.csv"
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\nCalibration table:")
    print(df.to_string(index=False))
    print(f"\nSaved: {out_csv}")
    print(f"Debug tick-overlay images: {debug_dir}")

    n_failed = (df["status"] != "ok").sum()
    if n_failed:
        print(f"\nWARNING: {n_failed} date(s) failed calibration -- check status column before running the root pipeline.")


if __name__ == "__main__":
    main()
