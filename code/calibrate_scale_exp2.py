"""
Per-Date Scale Calibration for Experiment 2
============================================

What this does
---------------
Experiment 2, unlike experiment 1, does NOT use a fixed pixels-per-cm
constant across the whole experiment (experiment 1's tryingrootscode.py
PIXELS_PER_CM_BY_DATE). Instead a ruler ("measuring tape") photo was taken
each day, under roots/scale/<date>/*.jpeg, and the pixel-to-cm factor must
be computed separately per date from that photo.

Method
------
1. Isolate the tape: threshold for its yellow color in HSV, keep the
   largest connected component, use cv2.minAreaRect to find its rotation
   angle, rotate the full image so the tape is horizontal, then crop
   tightly to the tape's bounding box.

2. Find the tape's MINOR tick marks (in pixels) as a well-validated
   reference signal: sweep a set of candidate horizontal bands (touching
   the top edge, touching the bottom edge, and a few "floating" middle
   strips) and a few darkness thresholds, since where exactly the clean
   tick-only region sits (vs. digit glyphs) varies by photo. For each
   (band, threshold) combination: take the column-wise count of dark
   pixels, find its peaks (candidate tick x-positions), and compute the
   coefficient of variation (CV = std/mean) of the filtered inter-peak
   spacing. The combination with the lowest CV -- i.e. the most tightly,
   consistently periodic signal -- is kept. A photo is REJECTED outright
   if even its best candidate has CV above CV_ACCEPT_THRESHOLD or too few
   peaks (see "Blown-out photos" below for why this matters).

3. Compute pixels-per-cm directly from the MAJOR (1cm, numbered) ticks,
   not by assuming how many minor subdivisions make up one cm. For each
   minor-tick x-position found in step 2, measure how far the dark ink
   extends (max contiguous run length) in the full-height column at that
   x -- major/numbered ticks are printed distinctly longer than the minor
   subdivision ticks between them, regardless of whether a given tape has
   5 or 10 subdivisions per cm. Columns whose run length clearly exceeds
   the minor-tick baseline are kept as major-tick positions; consecutive
   major ticks are exactly 1 cm apart by definition, so the (robustly
   filtered, averaged) pixel distance between them IS pixels_per_cm --
   no multiplication by an assumed subdivision count anywhere.

   This replaced an earlier version of this script that assumed a fixed
   "ticks per cm" multiplier, set per-image from visual inspection. That
   approach was dropped after direct major-tick measurement showed it had
   produced a 2x calibration error on two dates (see "Two 'tapes' that
   turned out to be one" below) -- exactly the class of silent mistake
   this approach avoids, since it never needs to know the subdivision
   count at all.

What was actually found on the real 7 scale photos (0507:1, 0707:2,
2106:2, 2306:2 images; 2806 has no scale photos at all -- see below):

- Blown-out photos: three of the seven are overexposed/glare-blown with
  no readable markings (0707/IMG_2396, 2106/IMG_2120, 2306/IMG_2166). An
  early version of this script's peak-detection returned a confident-
  looking but WRONG pixels_per_cm for one of these (2306/IMG_2166, 50.0
  px/cm from spurious periodicity in JPEG noise) before the CV-based
  acceptance threshold existed. CV_ACCEPT_THRESHOLD=0.10 was picked
  because on the 4 genuinely readable photos the winning minor-tick
  candidate's CV was always <=0.043, while the blown-out photos' best
  candidate (when one was found at all) had CV >0.19 -- a wide,
  unambiguous margin.

- Two "tapes" that turned out to be one: an earlier version of this
  script visually classified 0507/2306 as a 5-ticks-per-cm (2mm) tape and
  0707/2106 as a different, 10-ticks-per-cm (1mm) tape, and multiplied
  minor-tick spacing by that assumed count. That visual read of 0707/2106
  turned out to be a miscount: computing pixels_per_cm directly from
  major-tick spacing (this version's method) gives ~107-113 px/cm for
  ALL FOUR readable photos, in tight, physically-plausible agreement --
  not the ~214-219 px/cm the 10x assumption had produced for 0707/2106.
  In other words, all four readable calibration photos are consistent
  with the same 5-ticks-per-cm tape; the major-tick method sidesteps this
  entire question rather than depending on a fragile, error-prone visual
  read of tick density.

- 2806 has no roots/scale/2806 folder at all (confirmed against the
  actual folder listing). Per explicit user decision, 2806 root images
  use 2306's calibration (the nearest available date) -- see
  FALLBACK_DATE_FOR_MISSING_SCALE below. This is recorded in the output
  calibration table with an explicit note, not silently applied.

Output
------
<root_dir>/scale/calibration_table.csv with columns:
    date, pixels_per_cm, n_images_used, n_images_rejected,
    source_images, note

<root_dir>/scale/calibration_debug_images/<date>_<image_stem>_ticks.jpg
    Tape crop with every detected minor tick as a thin red line, every
    detected major (1cm) tick as a thick green line, the winning
    minor-tick band outlined in blue, and the resulting px/cm printed on
    the image -- for visual sanity-checking before this table is trusted
    by the root-measurement pipelines.

Usage
-----
python3 calibrate_scale_exp2.py "/Users/adameisa/Desktop/experiment2/roots"
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]

CV_ACCEPT_THRESHOLD = 0.10
MIN_FILTERED_PEAKS = 20

# Major (1cm) tick classification: a column is a "major" tick if its dark
# run length exceeds this multiple of the minor-tick baseline run length.
MAJOR_RUN_RATIO = 1.6
MAJOR_RUN_MIN_EXCESS = 20  # px, absolute floor on top of the ratio test

# Minimum number of clean major-tick gaps required to trust a photo's
# calibration.
MIN_MAJOR_DIFFS = 3
MAJOR_DIFF_CV_ACCEPT = 0.15

# Known unusable photos (overexposed/no readable markings), kept here only
# so they show up in the output table as an explicit, named rejection
# rather than a silent skip. The CV-based check would reject them anyway.
KNOWN_UNUSABLE_IMAGES = {
    "IMG_2396.jpeg",  # 0707 -- blown out / glare
    "IMG_2120.jpeg",  # 2106 -- blown out / glare
    "IMG_2166.jpeg",  # 2306 -- blown out / glare
}

FALLBACK_DATE_FOR_MISSING_SCALE = {
    # 2806 has no roots/scale/2806 folder. Per explicit user decision,
    # use the nearest available date's calibration (2306) instead of
    # guessing or dropping 2806 from the analysis.
    "2806": "2306",
}


# =====================================================
# Tape isolation
# =====================================================

def isolate_tape(img):
    """Find the tape by its yellow color, rotate it horizontal, crop tight.
    Returns (tape_crop_bgr, tape_mask_crop) or None if no yellow region found.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([15, 80, 80])
    upper = np.array([35, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return None

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = 1 + int(np.argmax(areas))
    tape_mask = (labels == largest_idx).astype(np.uint8) * 255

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

    tape_crop = rotated_img[y0:y1r + 1, x0:x1r + 1]
    tape_mask_crop = rotated_mask[y0:y1r + 1, x0:x1r + 1]
    return tape_crop, tape_mask_crop


# =====================================================
# Minor-tick detection (reference signal for locating majors)
# =====================================================

def _band_peaks(band_bgr, dark_thresh):
    """Column-wise dark-pixel peak detection within one horizontal band.
    Returns None if the signal isn't usably periodic (too few peaks)."""
    gray = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray < dark_thresh).astype(np.uint8)
    col_profile = dark.sum(axis=0).astype(float)

    if col_profile.max() < 1:
        return None

    # Rough spacing estimate via autocorrelation, used only to set a
    # sensible min-distance for find_peaks (avoids merging adjacent ticks
    # or splitting one tick into two peaks).
    prof = col_profile - col_profile.mean()
    ac = np.correlate(prof, prof, mode="full")
    ac = ac[len(ac) // 2:]
    search = ac[4:60]
    if len(search) == 0 or search.max() <= 0:
        return None
    rough_lag = 4 + int(np.argmax(search))
    dist = max(4, int(rough_lag * 0.5))

    peaks, _ = find_peaks(col_profile, height=1, distance=dist)
    diffs = np.diff(peaks)
    if len(diffs) < 10:
        return None

    med = np.median(diffs)
    filt = diffs[(diffs > 0.6 * med) & (diffs < 1.4 * med)]
    if len(filt) < MIN_FILTERED_PEAKS:
        return None

    mean_spacing = float(filt.mean())
    cv_ = float(filt.std() / mean_spacing)
    return {
        "peaks": peaks,
        "n_peaks": len(peaks),
        "mean_spacing": mean_spacing,
        "cv": cv_,
        "n_filtered": len(filt),
        "dark_thresh": dark_thresh,
    }


def find_best_minor_ticks(tape_crop):
    """
    Sweep candidate horizontal bands (top-edge, bottom-edge, and a few
    floating middle strips, at several heights) and darkness thresholds.
    Different tape photos have their clean tick-only region in different
    places -- some tapes have ticks in a strip clearly separated from the
    digits (touching the top or bottom edge), others have ticks sitting
    directly under the digit row (a floating middle band).

    Selection: among all (band, threshold) candidates whose CV clears
    CV_ACCEPT_THRESHOLD, prefer the one covering the WIDEST x-span of the
    tape (most peaks spread over the most width), not simply the single
    lowest-CV candidate. A narrow, ultra-clean patch can have a lower CV
    than a slightly noisier full-width read, but the full-width read gives
    many more major-tick (1cm) gaps to average over downstream, which
    matters more for the final calibration's precision than shaving a
    couple percent off an already-well-under-threshold CV. If no
    candidate clears the threshold, the single lowest-CV one is returned
    anyway so the caller's existing CV check can reject it with a clear
    reason.
    """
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
    for (y0, y1) in band_defs:
        if y1 - y0 < 4:
            continue
        band = tape_crop[y0:y1, :]
        for th in (110, 120, 130, 145, 160, 175):
            r = _band_peaks(band, th)
            if r is None:
                continue
            span = int(r["peaks"].max() - r["peaks"].min())
            meta = {"y0": y0, "y1": y1, "thresh": th}
            candidates.append((r, meta, span))

    if not candidates:
        return None, None

    passing = [c for c in candidates if c[0]["cv"] <= CV_ACCEPT_THRESHOLD]
    if passing:
        best, best_meta, _ = max(passing, key=lambda c: c[2])
    else:
        best, best_meta, _ = min(candidates, key=lambda c: c[0]["cv"])

    return best, best_meta


# =====================================================
# Major-tick (1cm) detection -- the actual calibration signal
# =====================================================

def _max_contig_run(bool_col):
    best = 0
    cur = 0
    for v in bool_col:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def find_major_ticks(tape_crop, minor_peaks, run_dark_thresh=150):
    """
    Classify each minor-tick x-position as major (numbered, 1cm) or minor
    by how far the ink extends vertically at that column across the WHOLE
    tape height (not just the narrow band used to find minor ticks) --
    major ticks are printed distinctly longer than minor subdivision
    ticks on every ruler design seen in this dataset, regardless of how
    many minor subdivisions exist per cm. Returns the x-positions
    classified as major (deduplicated).
    """
    h, w = tape_crop.shape[:2]
    gray = cv2.cvtColor(tape_crop, cv2.COLOR_BGR2GRAY)
    dark = gray < run_dark_thresh

    run_lengths = np.array([
        max(_max_contig_run(dark[:, x]) for x in range(max(0, px - 2), min(w, px + 3)))
        for px in minor_peaks
    ])

    nonzero = run_lengths[run_lengths > 0]
    if len(nonzero) == 0:
        return np.array([]), run_lengths
    baseline = float(np.median(nonzero))
    thresh = max(MAJOR_RUN_RATIO * baseline, baseline + MAJOR_RUN_MIN_EXCESS)

    major_x = minor_peaks[run_lengths > thresh].astype(float)
    if len(major_x) < 2:
        return major_x, run_lengths

    # Merge near-duplicate detections (e.g. the +-2px search window
    # catching the same physical tick from two adjacent minor-tick
    # entries): anything closer than ~half a plausible cm gap is one tick.
    rough_minor_spacing = float(np.median(np.diff(np.sort(minor_peaks)))) if len(minor_peaks) > 1 else 20.0
    merge_dist = max(2.5 * rough_minor_spacing, 15.0)

    major_x_sorted = np.sort(major_x)
    merged = [major_x_sorted[0]]
    for x in major_x_sorted[1:]:
        if x - merged[-1] < merge_dist:
            merged[-1] = (merged[-1] + x) / 2.0
        else:
            merged.append(x)

    return np.array(merged), run_lengths


def compute_pixels_per_cm_from_majors(major_x):
    """Robust mean spacing between consecutive major (1cm) ticks == px/cm."""
    if len(major_x) < MIN_MAJOR_DIFFS + 1:
        return None
    diffs = np.diff(major_x)
    med = np.median(diffs)
    filt = diffs[(diffs > 0.7 * med) & (diffs < 1.3 * med)]
    if len(filt) < MIN_MAJOR_DIFFS:
        return None
    mean_spacing = float(filt.mean())
    cv_ = float(filt.std() / mean_spacing) if mean_spacing > 0 else 999.0
    if cv_ > MAJOR_DIFF_CV_ACCEPT:
        return None
    return {
        "pixels_per_cm": mean_spacing,
        "n_major_diffs_used": len(filt),
        "n_major_diffs_total": len(diffs),
        "major_diff_cv": cv_,
    }


# =====================================================
# Debug visualization
# =====================================================

def save_tick_overlay(tape_crop, minor_result, minor_meta, major_x, calib, out_path):
    h, w = tape_crop.shape[:2]
    vis = tape_crop.copy()
    for px in minor_result["peaks"]:
        cv2.line(vis, (int(px), 0), (int(px), h - 1), (0, 0, 255), 1)
    for px in major_x:
        cv2.line(vis, (int(px), 0), (int(px), h - 1), (0, 220, 0), 2)
    cv2.rectangle(vis, (0, minor_meta["y0"]), (w - 1, minor_meta["y1"] - 1), (255, 0, 0), 2)
    label = (f"px/cm={calib['pixels_per_cm']:.2f}  n_major_gaps={calib['n_major_diffs_used']}"
             f"/{calib['n_major_diffs_total']}  major_cv={calib['major_diff_cv']:.3f}")
    cv2.putText(vis, label, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, vis)


# =====================================================
# Per-image / per-date pipeline
# =====================================================

def calibrate_one_image(image_path, debug_dir=None, date_str=None):
    image_name = Path(image_path).name
    result = {
        "image_path": str(image_path),
        "image_name": image_name,
    }

    if image_name in KNOWN_UNUSABLE_IMAGES:
        result["status"] = "rejected_known_unusable_blown_out"
        return result

    img = cv2.imread(str(image_path))
    if img is None:
        result["status"] = "could_not_read"
        return result

    tape = isolate_tape(img)
    if tape is None:
        result["status"] = "no_tape_found"
        return result
    tape_crop, _ = tape

    minor_result, minor_meta = find_best_minor_ticks(tape_crop)
    if minor_result is None:
        result["status"] = "rejected_no_periodic_signal"
        return result
    if minor_result["cv"] > CV_ACCEPT_THRESHOLD:
        result["status"] = "rejected_high_cv"
        result["cv"] = minor_result["cv"]
        return result

    major_x, _run_lengths = find_major_ticks(tape_crop, minor_result["peaks"])
    calib = compute_pixels_per_cm_from_majors(major_x)
    if calib is None:
        result["status"] = "rejected_major_tick_detection_failed"
        result["cv"] = minor_result["cv"]
        result["n_major_candidates"] = len(major_x)
        return result

    if debug_dir is not None:
        out_path = os.path.join(debug_dir, f"{date_str}_{Path(image_path).stem}_ticks.jpg")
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


def calibrate_all_dates(scale_dir, debug_dir=None):
    scale_dir = Path(scale_dir)
    excluded_dir_names = {"calibration_debug_images"}
    date_dirs = sorted([
        d for d in scale_dir.iterdir()
        if d.is_dir() and d.name not in excluded_dir_names
    ])

    per_image_rows = []
    per_date_rows = []

    for date_dir in date_dirs:
        date_str = date_dir.name
        image_files = []
        for ext in IMAGE_EXTENSIONS:
            image_files.extend(date_dir.glob(f"*{ext}"))
        image_files = sorted(image_files)

        ok_results = []
        for img_path in image_files:
            r = calibrate_one_image(img_path, debug_dir=debug_dir, date_str=date_str)
            r["date"] = date_str
            per_image_rows.append(r)
            if r["status"] == "ok":
                ok_results.append(r)

        if ok_results:
            values = [r["pixels_per_cm"] for r in ok_results]
            pixels_per_cm = float(np.median(values))
            per_date_rows.append({
                "date": date_str,
                "pixels_per_cm": pixels_per_cm,
                "n_images_used": len(ok_results),
                "n_images_rejected": len(image_files) - len(ok_results),
                "source_images": ";".join(r["image_name"] for r in ok_results),
                "note": "",
            })
        else:
            per_date_rows.append({
                "date": date_str,
                "pixels_per_cm": np.nan,
                "n_images_used": 0,
                "n_images_rejected": len(image_files),
                "source_images": "",
                "note": "NO USABLE SCALE IMAGE FOR THIS DATE",
            })

    return pd.DataFrame(per_date_rows), pd.DataFrame(per_image_rows)


def apply_fallback_dates(date_df):
    """Add rows for dates with no scale folder at all (e.g. 2806), copying
    the calibration from FALLBACK_DATE_FOR_MISSING_SCALE per explicit user
    decision. Does not overwrite a date that already has its own row."""
    existing_dates = set(date_df["date"])
    new_rows = []
    for missing_date, source_date in FALLBACK_DATE_FOR_MISSING_SCALE.items():
        if missing_date in existing_dates:
            continue
        source_row = date_df[date_df["date"] == source_date]
        if source_row.empty or pd.isna(source_row.iloc[0]["pixels_per_cm"]):
            continue
        src = source_row.iloc[0]
        new_rows.append({
            "date": missing_date,
            "pixels_per_cm": src["pixels_per_cm"],
            "n_images_used": 0,
            "n_images_rejected": 0,
            "source_images": f"(borrowed from {source_date})",
            "note": f"NO roots/scale/{missing_date} FOLDER -- calibration copied from {source_date} per user decision",
        })
    if new_rows:
        date_df = pd.concat([date_df, pd.DataFrame(new_rows)], ignore_index=True)
    return date_df.sort_values("date").reset_index(drop=True)


# =====================================================
# Main
# =====================================================

def main():
    parser = argparse.ArgumentParser(description="Per-date scale calibration for experiment 2 root images")
    parser.add_argument("root_dir", type=str, help="experiment2/roots folder (must contain a 'scale' subfolder)")
    args = parser.parse_args()

    root_dir = Path(args.root_dir)
    scale_dir = root_dir / "scale"
    if not scale_dir.is_dir():
        raise NotADirectoryError(f"scale folder not found: {scale_dir}")

    debug_dir = scale_dir / "calibration_debug_images"
    debug_dir.mkdir(exist_ok=True)

    date_df, per_image_df = calibrate_all_dates(scale_dir, debug_dir=str(debug_dir))
    date_df = apply_fallback_dates(date_df)

    out_csv = scale_dir / "calibration_table.csv"
    date_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    per_image_csv = scale_dir / "calibration_per_image_debug.csv"
    per_image_df.to_csv(per_image_csv, index=False, encoding="utf-8-sig")

    print("Calibration table:")
    print(date_df.to_string(index=False))
    print(f"\nSaved: {out_csv}")
    print(f"Saved per-image debug: {per_image_csv}")
    print(f"Debug tick-overlay images: {debug_dir}")


if __name__ == "__main__":
    main()
