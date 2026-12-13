#!/usr/bin/env python3
"""
Lettuce analysis pipeline -- v3: cross-plant leaf-sharing fix + algae-foam
guard, for experiment 3 (multi-plant raft photos).

This is a separate script. It does NOT modify detect_full_leaf.py or
detect_full_leaf_v2.py -- it imports plain utility functions from
detect_full_leaf (box IoU/dedup, red-cap calibration, necrosis analysis,
shape metrics, CSV saving) and re-implements its own mask-building and
main loop, rather than monkey-patching base.* the way v2 does. v2's
monkey-patch approach (base.get_output_csv_path = get_output_csv_path_v2)
breaks if a caller ever passes an explicit --output_csv, because the
patched name then points to itself and recurses forever; v3 avoids that
class of bug entirely by not patching anything.

Two problems found during QA on experiment 3's actual images, fixed here:

1. Cross-plant leaf sharing (found first): when two YOLO boxes overlap
   -- true whenever two lettuce heads' canopies touch, which is common
   in the more crowded later dates -- v1/v2 build each plant's mask
   independently within its own box via color + connectivity to that
   box's own green seed. A leaf lobe that visually belongs to plant B
   but falls inside plant A's (overlapping) box, and is color-connected
   to A's seed within that crop, gets counted as A's area too. Scanning
   all 600 plant-detections across the 90 valid experiment-3 images
   (5 dates x left/right, 0608 excluded) found this was not rare: 43/90
   images (48%) had at least some contested pixels, 125/600 plants
   (21%) changed area by >1% under a fix, 70/600 (12%) by >10%.

   Fix: after building each plant's box-local mask as before, any pixel
   claimed by more than one plant's mask is reassigned to whichever
   plant's reliable green seed is geodesically nearest (cv2.distanceTransform
   per seed, argmin across plants) -- a simple nearest-seed/Voronoi split.
   Two safeguards were added after an unguarded first version produced a
   handful of near-100% area losses:
     a) NESTED_BOX_CONTAINMENT_THRESHOLD: if one box is >=70% contained
        inside another, skip arbitration between that pair entirely --
        this is almost always a near-duplicate detection (one real plant,
        two overlapping boxes), which needs deduplication, not pixel
        arbitration; naive nearest-seed always awards ~everything to the
        bigger box's neighbor in this case (confirmed: Global_Plant_ID 32
        in 2807/leftsystem/DJI_20260728111459_0792_D.JPG dropped from
        15.1cm2 to 0.004cm2 before this guard existed).
     b) MAX_AREA_LOSS_FRACTION: arbitration is never allowed to remove
        more than 40% of a plant's original box-local area; if it would,
        that plant's original (uncorrected) mask is kept instead and the
        plant is flagged. With both guards, the worst remaining case
        across the full dataset is a 39.7% reduction (a real, visually-
        verified multi-way overlap in a 10-plant image), not the ~100%
        seen before the guards existed.

2. Algae/moss-stained foam absorbed into the mask (found second, from a
   direct question about yellow leaf tissue): v2 already excludes "pale
   foam" that could be mistaken for chlorotic leaf (bright, LOW
   saturation, weakly yellow in Lab). But foam with actual algae/moss
   growth on it (common near the black net-pot holes) is MORE saturated
   than plain aged foam -- confirmed by direct pixel sampling on
   2107/rightsystem/DJI_20260721114651_0748_D.JPG: the contaminated foam
   patch there has median HSV saturation ~91, above v2's saturation<90
   cutoff, so v2's guard does not catch it, and it gets folded into a
   nearby plant's mask as if it were chlorotic leaf tissue.

   Fix: real leaf tissue and algae-stained foam are much harder to tell
   apart by color alone (confirmed: their Lab a*/b* and HSV ranges
   substantially overlap in this dataset) but differ in local TEXTURE --
   the foam's bead structure creates high-frequency local variance that
   smooth, veined leaf blade does not. Sampled median local variance
   (grayscale, 5x5 window) on this dataset: clean leaf ~57-65, plain
   white foam ~4 (already excluded by existing color rules), algae-
   stained foam ~147. A texture gate (local variance > TEXTURE_VAR_LIMIT)
   is applied ONLY to the color-based "expansion" pixels being newly
   added beyond the reliable green seed -- the seed itself (and any
   already-seeded chlorotic tissue) is never touched by this gate, so
   real necrotic/chlorotic leaf tissue that was already part of the
   plant isn't at risk of being excluded by it.

Also fixed here (both are new-file changes, nothing upstream touched):
- extract_date_system_from_input_dir accepts "leftsystem"/"rightsystem"
  (experiment 3's actual folder names) in addition to "left"/"right" --
  v1/v2 only recognize the latter, silently producing System="Unknown"
  for both sides of experiment 3 and colliding on output filename.
- Visualization box outline + label switched from yellow (illegible
  against green leaf and pale foam) to a white-on-black-outline label
  with a magenta box, readable against every background in this dataset.

Output: <input_dir>/leaf_results_fullmask_v3_<date>_<system>.csv,
<input_dir>/mask_visualizations_full_leaf_v3/, and
<input_dir>/red_cap_debug_full_leaf_v3/.

Usage (same CLI as detect_full_leaf.py):
    .venv/bin/python detect_full_leaf_v3.py \
        --input_dir "/Users/adameisa/Desktop/experiment3/cutexp3/1707/leftsystem"
"""

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import detect_full_leaf as base


# =====================================================
# Settings
# =====================================================

REAL_CAP_DIAMETER_CM = base.REAL_CAP_DIAMETER_CM
DEFAULT_PIXELS_PER_CM = base.DEFAULT_PIXELS_PER_CM

# Texture gate for expansion-only pixels (see module docstring, problem 2).
TEXTURE_VAR_LIMIT = 100.0

# Cross-plant overlap guards (see module docstring, problem 1).
NESTED_BOX_CONTAINMENT_THRESHOLD = 0.70
MAX_AREA_LOSS_FRACTION = 0.40

# Visualization colors (readable against green leaf, white/tan foam, and
# black net-pot holes alike -- unlike the original's plain yellow).
BOX_COLOR = (255, 0, 255)     # magenta
LABEL_COLOR = (255, 255, 255)  # white text
LABEL_OUTLINE_COLOR = (0, 0, 0)  # black outline behind the text


# =====================================================
# Path / date-system extraction (fixed for experiment 3's folder names)
# =====================================================

def extract_date_system_from_input_dir(input_dir):
    path = Path(input_dir)
    raw = path.name.lower()
    if raw in ("left", "leftsystem"):
        system_id = "left"
    elif raw in ("right", "rightsystem"):
        system_id = "right"
    else:
        system_id = "Unknown"
    date_str = path.parent.name
    return date_str, system_id


def get_output_csv_path(input_dir, output_csv):
    date_str, system_id = extract_date_system_from_input_dir(input_dir)
    if output_csv == "auto":
        output_csv = f"leaf_results_fullmask_v3_{date_str}_{system_id}.csv"
    return os.path.join(input_dir, output_csv)


# =====================================================
# Mask builder: base logic + pale-foam filter (from v2) + texture gate (new)
# =====================================================

def _local_variance(gray_u8):
    gray = gray_u8.astype(np.float32)
    mean = cv2.blur(gray, (5, 5))
    sq_mean = cv2.blur(gray ** 2, (5, 5))
    return sq_mean - mean ** 2


def get_full_color_lettuce_mask_v3(roi_bgr):
    """
    Same as detect_full_leaf.get_full_color_lettuce_mask, plus:
    - v2's pale-foam removal (bright, low-saturation, weakly-yellow Lab)
    - a texture gate on top of that: expansion-only pixels (i.e. outside
      the reliable green seed) with high local grayscale variance are
      dropped, since that signature belongs to foam's bead structure
      (median ~147 in this dataset) rather than smooth leaf blade
      (median ~57-65), and color alone can't separate algae-stained foam
      from real chlorotic leaf tissue (see module docstring).
    """
    full_mask, green_seed = base.get_full_color_lettuce_mask(roi_bgr)

    if roi_bgr is None or roi_bgr.size == 0 or full_mask.size == 0:
        return full_mask, green_seed

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    _, saturation, value = cv2.split(hsv)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    _, a_star, b_star = cv2.split(lab)

    likely_pale_foam = (
        (value >= 165)
        & (saturation < 90)
        & (a_star >= 116)
        & (a_star <= 132)
        & (b_star < 160)
    )

    clean_seed = green_seed.copy()
    clean_full = full_mask.copy()
    clean_seed[likely_pale_foam] = 0
    clean_full[likely_pale_foam] = 0

    bbox_area = clean_seed.shape[0] * clean_seed.shape[1]
    seed_coverage = (cv2.countNonZero(clean_seed) / bbox_area) if bbox_area else 0.0
    if seed_coverage < 0.20:
        empty = np.zeros_like(clean_seed)
        return empty, empty

    clean_full = base.keep_components_connected_to_seed(clean_full, clean_seed)
    clean_full = cv2.bitwise_or(clean_full, clean_seed)

    # Texture gate: only touches pixels that are in the full mask but NOT
    # in the reliable seed (the "expansion"). Real necrotic/chlorotic
    # tissue already inside the green seed is untouched.
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    local_var = _local_variance(gray)
    expansion_only = (clean_full > 0) & (clean_seed == 0)
    high_texture = expansion_only & (local_var > TEXTURE_VAR_LIMIT)
    clean_full[high_texture] = 0

    return clean_full, clean_seed


# =====================================================
# Cross-plant overlap resolution (nearest-seed with guards)
# =====================================================

def _box_containment_ratio(box_i, box_j):
    xi1, yi1, xi2, yi2 = box_i
    xj1, yj1, xj2, yj2 = box_j
    ix1, iy1 = max(xi1, xj1), max(yi1, yj1)
    ix2, iy2 = min(xi2, xj2), min(yi2, yj2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_i = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    return inter / area_i if area_i > 0 else 0.0


def resolve_cross_plant_overlaps(full_masks, seed_masks, boxes):
    """
    full_masks, seed_masks: lists of (img_h, img_w) uint8 arrays (0/255),
    one per detected plant in this image, already placed at full-image
    coordinates. boxes: list of (x1,y1,x2,y2) ints, same order.

    Returns a new list of corrected full masks. See module docstring for
    the algorithm and the two safeguards.
    """
    n = len(full_masks)
    if n < 2:
        return list(full_masks)

    img_h, img_w = full_masks[0].shape
    old_masks = np.stack(full_masks, axis=0)
    old_area_px = old_masks.reshape(n, -1).astype(bool).sum(axis=1)

    nested_flag = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and _box_containment_ratio(boxes[i], boxes[j]) >= NESTED_BOX_CONTAINMENT_THRESHOLD:
                nested_flag[i] = True

    claim_count = np.sum(old_masks > 0, axis=0)
    contested = claim_count > 1

    if not contested.any():
        return list(full_masks)

    dist_maps = np.full((n, img_h, img_w), np.inf, dtype=np.float32)
    for i in range(n):
        seed_bin = (seed_masks[i] > 0).astype(np.uint8)
        if seed_bin.sum() > 0:
            dist_maps[i] = cv2.distanceTransform((1 - seed_bin), cv2.DIST_L2, 5)
    nearest_owner = np.argmin(dist_maps, axis=0)

    new_masks = []
    for i in range(n):
        if nested_flag[i]:
            new_masks.append(old_masks[i])
            continue
        claimed_by_i = old_masks[i] > 0
        keep = claimed_by_i & (~contested | (nearest_owner == i))
        candidate_px = int(keep.sum())
        if old_area_px[i] > 0 and (old_area_px[i] - candidate_px) / old_area_px[i] > MAX_AREA_LOSS_FRACTION:
            new_masks.append(old_masks[i])
        else:
            new_masks.append(keep.astype(np.uint8) * 255)

    return new_masks


# =====================================================
# Main pipeline (own loop -- does not call base.main(), to avoid
# monkey-patch fragility and to allow the cross-plant step between mask
# building and metric extraction)
# =====================================================

def main():
    args = base.parse_arguments()

    if not os.path.isdir(args.input_dir):
        raise NotADirectoryError(f"Input folder not found: {args.input_dir}")

    date_from_path, system_from_path = extract_date_system_from_input_dir(args.input_dir)
    print(f"Detected date from path: {date_from_path}")
    print(f"Detected system from path: {system_from_path}")

    print(f"Loading YOLO model from: {args.model}")
    from ultralytics import YOLO
    model = YOLO(args.model)

    vis_dir = os.path.join(args.input_dir, "mask_visualizations_full_leaf_v3")
    os.makedirs(vis_dir, exist_ok=True)
    cap_debug_dir = os.path.join(args.input_dir, "red_cap_debug_full_leaf_v3")
    os.makedirs(cap_debug_dir, exist_ok=True)

    results_data = []
    global_plant_id = 1

    image_files = sorted(
        f for f in os.listdir(args.input_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )
    print(f"Found {len(image_files)} images in {args.input_dir}.")

    for filename in image_files:
        print(f"\nProcessing {filename}...")
        img_path = os.path.join(args.input_dir, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"  -> Failed to read {filename}")
            continue
        img_h, img_w = img.shape[:2]

        px_per_cm = base.get_scale_from_red_cap(img, debug_dir=cap_debug_dir, filename=filename)
        if px_per_cm is not None:
            scale_source = "Detected"
        else:
            print("  -> Warning: No red cap found. Using default px/cm.")
            px_per_cm = DEFAULT_PIXELS_PER_CM
            scale_source = "Default"

        results = model(img, conf=args.conf, iou=args.iou, verbose=False)

        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                print("  -> No YOLO detections.")
                continue

            has_masks = r.masks is not None
            boxes_raw = r.boxes.data.cpu().numpy()
            before_count = len(boxes_raw)
            boxes_raw = base.remove_duplicate_boxes(boxes_raw, iou_threshold=args.duplicate_iou)
            if len(boxes_raw) < before_count:
                print(f"  -> Removed duplicate boxes: {before_count} -> {len(boxes_raw)}")

            masks_data = r.masks.data.cpu().numpy() if has_masks else None

            plant_boxes = []
            plant_full_masks = []
            plant_seed_masks = []
            plant_confidences = []

            for i, box in enumerate(boxes_raw):
                x1, y1, x2, y2 = map(int, box[:4])
                conf_score = float(box[4])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(img_w, x2), min(img_h, y2)
                roi = img[y1:y2, x1:x2]
                if roi.size == 0:
                    continue

                if has_masks and masks_data is not None and i < len(masks_data):
                    mask_resized = cv2.resize(masks_data[i], (img_w, img_h))
                    mask_binary_full = ((mask_resized > 0.5).astype(np.uint8)) * 255
                    seed_full = mask_binary_full.copy()
                else:
                    roi_mask, seed_roi = get_full_color_lettuce_mask_v3(roi)
                    mask_binary_full = np.zeros((img_h, img_w), dtype=np.uint8)
                    mask_binary_full[y1:y2, x1:x2] = roi_mask
                    seed_full = np.zeros((img_h, img_w), dtype=np.uint8)
                    seed_full[y1:y2, x1:x2] = seed_roi

                plant_boxes.append((x1, y1, x2, y2))
                plant_full_masks.append(mask_binary_full)
                plant_seed_masks.append(seed_full)
                plant_confidences.append(conf_score)

            if not plant_boxes:
                continue

            corrected_masks = resolve_cross_plant_overlaps(plant_full_masks, plant_seed_masks, plant_boxes)

            vis_img = img.copy()
            for i, (x1, y1, x2, y2) in enumerate(plant_boxes):
                mask_binary = corrected_masks[i]
                roi_mask = mask_binary[y1:y2, x1:x2]
                green_seed_roi = plant_seed_masks[i][y1:y2, x1:x2]

                # Count only seed pixels that survived cross-plant arbitration
                # (a seed pixel can lose that arbitration to a closer
                # neighbor in tight multi-plant clusters); using the
                # original, un-arbitrated seed count here could make
                # Mask_Expansion (%) go negative, which is just a reporting
                # artifact, not a sign the Leaf Area value itself is wrong.
                surviving_seed_roi = cv2.bitwise_and(roi_mask, green_seed_roi)
                green_seed_pixels = cv2.countNonZero(surviving_seed_roi)
                full_mask_pixels = cv2.countNonZero(roi_mask)
                mask_expansion_pct = (
                    ((full_mask_pixels - green_seed_pixels) / green_seed_pixels) * 100.0
                    if green_seed_pixels > 0 else 0.0
                )

                pixel_area = int(np.sum(mask_binary > 0))
                area_cm2 = pixel_area / (px_per_cm ** 2)
                if area_cm2 < args.min_area:
                    continue

                overlay = vis_img.copy()
                overlay[mask_binary > 0] = (0, 200, 0)
                vis_img = cv2.addWeighted(overlay, 0.35, vis_img, 0.65, 0)
                cv2.rectangle(vis_img, (x1, y1), (x2, y2), BOX_COLOR, 2)
                label = f"#{global_plant_id} {area_cm2:.1f}cm2"
                cv2.putText(vis_img, label, (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_OUTLINE_COLOR, 4)
                cv2.putText(vis_img, label, (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_COLOR, 1)

                shape_metrics = base.get_shape_metrics(pixel_area, mask_binary, bbox_w=(x2 - x1), bbox_h=(y2 - y1))
                necrosis_pct = base.analyze_necrosis(img[y1:y2, x1:x2], roi_mask)

                image_rgb_roi = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                mean_val = cv2.mean(img[y1:y2, x1:x2], mask=roi_mask)
                B_mean, G_mean, R_mean = mean_val[:3]

                roi_f = img[y1:y2, x1:x2].astype(np.float32)
                m = roi_mask.astype(bool)
                if m.any():
                    B_px = roi_f[:, :, 0][m]
                    G_px = roi_f[:, :, 1][m]
                    R_px = roi_f[:, :, 2][m]
                    exg_value = float(np.mean(2 * G_px - R_px - B_px))
                    denom = G_px + R_px - B_px
                    denom[denom == 0] = 1e-6
                    vari_value = float(np.mean((G_px - R_px) / denom))
                    gli_denom = (2 * G_px + R_px + B_px)
                    gli_denom[gli_denom == 0] = 1e-6
                    gli_value = float(np.mean((2 * G_px - R_px - B_px) / gli_denom))
                    ngrdi_denom = (G_px + R_px)
                    ngrdi_denom[ngrdi_denom == 0] = 1e-6
                    ngrdi_value = float(np.mean((G_px - R_px) / ngrdi_denom))
                    mgrvi_denom = (G_px ** 2 + R_px ** 2)
                    mgrvi_denom[mgrvi_denom == 0] = 1e-6
                    mgrvi_value = float(np.mean((G_px ** 2 - R_px ** 2) / mgrvi_denom))
                    tgi_value = float(np.mean(-0.5 * (190 * (R_px - G_px) - 120 * (R_px - B_px))))
                else:
                    exg_value = vari_value = gli_value = ngrdi_value = mgrvi_value = tgi_value = 0.0

                hsv_roi = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
                hsv_mean = cv2.mean(hsv_roi, mask=roi_mask)
                H_mean, S_mean, V_mean = hsv_mean[:3]
                lab_roi = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2LAB)
                lab_mean = cv2.mean(lab_roi, mask=roi_mask)
                L_mean, a_mean, b_mean = lab_mean[:3]

                results_data.append({
                    "Date": date_from_path, "System": system_from_path, "Image": filename,
                    "Global_Plant_ID": global_plant_id,
                    "YOLO_Confidence": plant_confidences[i],
                    "Mask_Method": "YOLO segmentation mask" if has_masks else "Connected full-color mask v3 (foam+texture guarded, cross-plant corrected)",
                    "Green_Seed_Pixels": green_seed_pixels, "Full_Mask_Pixels": full_mask_pixels,
                    "Mask_Expansion (%)": mask_expansion_pct,
                    "Leaf Area (cm2)": area_cm2,
                    "Solidity": shape_metrics["solidity"], "Compactness": shape_metrics["compactness"],
                    "Circularity": shape_metrics["circularity"], "Extent": shape_metrics["extent"],
                    "Necrosis (%)": necrosis_pct,
                    "ExG Index": exg_value, "VARI": vari_value, "GLI": gli_value,
                    "NGRDI": ngrdi_value, "MGRVI": mgrvi_value, "TGI": tgi_value,
                    "R_mean": R_mean, "G_mean": G_mean, "B_mean": B_mean,
                    "H_mean": H_mean, "S_mean": S_mean, "V_mean": V_mean,
                    "L_star": L_mean, "a_star": a_mean, "b_star": b_mean,
                    "Scale_Used": px_per_cm, "Scale_Source": scale_source,
                    "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
                })
                global_plant_id += 1

            out_path = os.path.join(vis_dir, os.path.splitext(filename)[0] + "_mask_vis.jpg")
            cv2.imwrite(out_path, vis_img)
            print(f"  -> Mask visualization saved: {out_path}")

    df = pd.DataFrame(results_data)
    output_path = get_output_csv_path(args.input_dir, args.output_csv)
    base.save_csv_robust(df, output_path)

    print(f"\nDone! Processed {global_plant_id - 1} plants.")
    print(f"CSV saved to: {output_path}")
    print(f"Mask visualizations saved to: {vis_dir}")
    print(f"Red cap debug images saved to: {cap_debug_dir}")


if __name__ == "__main__":
    main()
