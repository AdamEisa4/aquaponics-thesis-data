#!/usr/bin/env python3
"""
Lettuce analysis wrapper with stricter background rejection.

This is a separate version. It imports detect_full_leaf.py without modifying it
and replaces only the fallback mask builder and output routing.

Changes from detect_full_leaf.py:
1. Removes pale yellow/green foam pixels that can resemble chlorotic lettuce.
2. Re-checks connectivity after removing foam pixels.
3. Rejects a YOLO box when reliable green tissue covers less than 20% of it.
   This guard removes background-only detections found during full-dataset QA.
4. Writes separate v2 CSV and visualization/debug folders.
"""

from pathlib import Path

import cv2
import numpy as np

import detect_full_leaf as base


MIN_RELIABLE_GREEN_COVERAGE = 0.20


_original_mask_builder = base.get_full_color_lettuce_mask
_original_save_vis = base.save_vis
_original_scale_detector = base.get_scale_from_red_cap


def get_full_color_lettuce_mask_v2(roi_bgr):
    """Return the full leaf mask after removing pale foam look-alikes."""
    full_mask, green_seed = _original_mask_builder(roi_bgr)

    if roi_bgr is None or roi_bgr.size == 0:
        return full_mask, green_seed

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    _, saturation, value = cv2.split(hsv)

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    _, a_star, b_star = cv2.split(lab)

    # Aged/wet foam in this experiment is bright, mildly saturated, and only
    # weakly yellow in Lab. Genuine yellow/brown leaf tissue is normally more
    # saturated, darker, or farther along the Lab yellow axis.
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
    seed_pixels = cv2.countNonZero(clean_seed)
    seed_coverage = (seed_pixels / bbox_area) if bbox_area else 0.0

    # In dataset-wide validation, all real lettuces were above this coverage;
    # the only two boxes below it were foam-only false detections.
    if seed_coverage < MIN_RELIABLE_GREEN_COVERAGE:
        empty = np.zeros_like(clean_seed)
        return empty, empty

    # Removing foam can split a former candidate component. Keep only pieces
    # that are still connected to reliable green lettuce tissue.
    clean_full = base.keep_components_connected_to_seed(
        clean_full,
        clean_seed,
    )
    clean_full = cv2.bitwise_or(clean_full, clean_seed)

    return clean_full, clean_seed


def get_output_csv_path_v2(input_dir, output_csv):
    """Use a separate automatic CSV filename so previous results remain intact."""
    if output_csv != "auto":
        return base.get_output_csv_path(input_dir, output_csv)

    date_str, system_id = base.extract_date_system_from_input_dir(input_dir)
    return str(
        Path(input_dir)
        / f"leaf_results_fullmask_v2_{date_str}_{system_id}.csv"
    )


def save_vis_v2(vis_img, vis_dir, filename):
    """Route visualizations to a separate v2 directory."""
    v2_dir = Path(vis_dir).parent / "mask_visualizations_full_leaf_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)
    return _original_save_vis(vis_img, str(v2_dir), filename)


def get_scale_from_red_cap_v2(image, debug_dir=None, filename="image"):
    """Route red-cap diagnostics to a separate v2 directory."""
    if debug_dir is None:
        v2_debug_dir = None
    else:
        v2_debug_dir = Path(debug_dir).parent / "red_cap_debug_full_leaf_v2"
        v2_debug_dir.mkdir(parents=True, exist_ok=True)

    return _original_scale_detector(
        image,
        debug_dir=None if v2_debug_dir is None else str(v2_debug_dir),
        filename=filename,
    )


def main():
    args = base.parse_arguments()

    base.get_full_color_lettuce_mask = get_full_color_lettuce_mask_v2
    base.get_output_csv_path = get_output_csv_path_v2
    base.save_vis = save_vis_v2
    base.get_scale_from_red_cap = get_scale_from_red_cap_v2

    base.main()

    input_dir = Path(args.input_dir)
    print("\nV2 output locations:")
    print(f"  CSV: {get_output_csv_path_v2(args.input_dir, args.output_csv)}")
    print(f"  Masks: {input_dir / 'mask_visualizations_full_leaf_v2'}")
    print(f"  Red-cap debug: {input_dir / 'red_cap_debug_full_leaf_v2'}")


if __name__ == "__main__":
    main()
