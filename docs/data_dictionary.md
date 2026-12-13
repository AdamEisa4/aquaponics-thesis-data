# Data dictionary

Column definitions for the tables in `data/`. Written from the actual files in this
repository, not from an idealised schema.

---

## 1. Per-plant canopy tables

Files named `leaf_results_fullmask*_<ddmm>_<side>.csv`. One row per detected plant per image.

| Column | Unit | Description |
|---|---|---|
| `Date` | ddmm | imaging date |
| `System` | text | `left` or `right`; which of the two systems |
| `Image` | text | source image file name |
| `Global_Plant_ID` | text | plant identifier, stable across sessions |
| `YOLO_Confidence` | 0-1 | detector confidence for this plant |
| `Mask_Method` | text | which segmentation path produced the mask |
| `Green_Seed_Pixels` | px | pixels passing the initial green threshold |
| `Full_Mask_Pixels` | px | pixels in the final mask |
| `Mask_Expansion (%)` | % | growth from seed to full mask |
| `Leaf Area (cm2)` | cm2 | projected canopy area, scale applied |
| `Solidity` | 0-1 | mask area / convex hull area; 1 is fully convex |
| `Compactness`, `Circularity`, `Extent` | - | shape descriptors of the mask |
| `Necrosis (%)` | % | share of mask pixels classed as necrotic |
| `ExG Index` | - | excess green, 2G-R-B on normalised channels |
| `VARI` | - | (G-R)/(G+R-B), designed to resist illumination change |
| `GLI`, `NGRDI`, `MGRVI`, `TGI` | - | further visible-band vegetation indices |
| `R_mean`, `G_mean`, `B_mean` | 0-255 | mean RGB of mask pixels |
| `H_mean`, `S_mean`, `V_mean` | - | mean HSV of mask pixels |
| `L_star`, `a_star`, `b_star` | - | mean CIE L\*a\*b\* of mask pixels |
| `Scale_Used` | px/cm | conversion factor applied |
| `Scale_Source` | text | how that factor was obtained (red cap detection) |
| `bbox_x1` … `bbox_y2` | px | detection bounding box |

## 2. Per-root tables

Files named `all_root_measurements_exp*.csv` and `individual_root_tracking_exp*.csv`.
One row per imaged root mass per session.

| Column | Unit | Description |
|---|---|---|
| `date` | ddmm | imaging date |
| `system`, `system_by_folder` | text | system label, and the label implied by the folder |
| `board`, `board_num` | - | growing bed |
| `root_code`, `root_id` | text | plant identifier within the tracked sub-sample |
| `image_name`, `image_path` | text | source image |
| `status` | text | `ok`, or why the measurement failed |
| `detected_class`, `confidence` | - | detector output |
| `pixels_per_cm` | px/cm | session scale factor, from the submerged tape |
| `yolo_bbox_*`, `mask_bbox_*` | px | detection and mask bounding boxes |
| `root_length_px` / `_cm` | px / cm | length along the mask skeleton |
| `root_max_width_*`, `root_mean_width_*`, `root_median_width_*` | px / cm | horizontal extent statistics |
| `root_area_px` / `_cm2` | px / cm2 | projected root area |
| `avg_R/G/B`, `std_R/G/B` | 0-255 | RGB of root pixels |
| `avg_H/S/V`, `std_H/S/V` | - | HSV of root pixels |
| `avg_L`, `avg_A`, `avg_B_lab` (+ `std_*`) | - | CIE L\*a\*b\* of root pixels |
| `white_ratio` | 0-1 | share of pixels classed as bright white root |
| `yellow_brown_ratio` | 0-1 | share classed as yellow or brown |
| `dark_ratio` | 0-1 | share classed as dark |
| `yellowness_index_lab_B` | - | mean b\*; higher is yellower |
| `redness_browning_index_lab_A` | - | mean a\*; higher is redder or browner |
| `brightness_index_lab_L`, `brightness_index_hsv_V` | - | two brightness measures |
| `corrected_manually` | bool | whether the bounding box was fixed by hand |
| `correction_reason` | text | why |

Files ending `_before_manual_fix.csv` are the same tables prior to the manual correction
pass, kept so the effect of the correction can be audited.

## 3. Additional root architecture metrics

Files named `additional_root_metrics_exp*.csv`.

| Column | Unit | Description |
|---|---|---|
| `root_length_cm_recomputed` | cm | length recomputed from the cleaned skeleton |
| `root_solidity` | 0-1 | root area / convex hull area |
| `convex_hull_area_cm2` | cm2 | area of the convex hull around the root mass |
| `total_root_network_length_cm` | cm | summed length of all skeleton branches |
| `root_length_density_per_cm` | 1/cm | network length per unit hull area |
| `experimental_branch_point_count` | count | skeleton branch points. **Experimental** - sensitive to segmentation noise; reported in the thesis with that caveat |

## 4. Session summaries

`summary_by_date_system_exp*.csv` and `summary_by_date_system_board_exp*.csv`: means and
standard deviations of the root metrics, aggregated by date and system (and by bed in the
second form). `n_images` is the number of root images contributing to each row.

## 5. Scale calibration

`calibration_table.csv` - one row per session: `pixels_per_cm`, how many images were used and
rejected, and a note. `calibration_per_image_debug.csv` - the per-image detection behind it,
including tick spacing and its coefficient of variation, kept so a failed calibration can be
traced to the image that caused it.

## 6. Ground truth

`ground_truth_measurements*.csv`, one file per experiment. Destructive measurements taken at
the final harvest.

| Column | Unit | Description |
|---|---|---|
| `system`, `board`, `plant_id` | - | which plant |
| `true_leaf_area_cm2` | cm2 | leaf area measured on the detached leaves |
| `leaf_px_per_cm` | px/cm | scale of the harvest leaf photograph |
| `leaf_count` | count | number of leaves |
| `true_root_length_cm` | cm | root length measured by hand |
| `true_root_area_cm2` | cm2 | root area measured on the flattened root mass |
| `root_px_per_cm` | px/cm | scale of the harvest root photograph |

## 7. Statistical outputs

Under `results_chapter_outputs/stat_tables/`:

- `descriptive_overall.csv` - `metric`, `system`, `n`, `mean`, `sd`, `se`, `min`, `max`
- `mixed_effects_tests.csv` - per metric: `system_coef` / `system_p`, `DAT_coef` / `DAT_p`,
  `interaction_coef` / `interaction_p`, with `n_obs` and `n_boards`
- `pca_loadings.csv` - loadings on PC1-PC3 and the variance each explains

## Conventions

Dates are `ddmm` within a single year. `System` appears as `left` / `right` in the canopy
tables and as a number in some root tables; `system_by_folder` is kept alongside `system` so
any mismatch between the two is visible rather than silently resolved.

An empty cell means the value was not measured, not zero. A row whose `status` is not `ok`
carries no valid measurement.
