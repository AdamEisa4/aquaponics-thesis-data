# Non-Destructive Computer-Vision Monitoring of Lettuce in Aquaponic DWC Systems

Data, code and trained models accompanying the M.Sc. thesis of **Adam Eisa**, Department of
Industrial Engineering and Management, Ben-Gurion University of the Negev.

Advisors: **Prof. Yael Edan** (Ben-Gurion University of the Negev) and
**Prof. E. D. Aflalo** (Achva Academic College). The greenhouse is at Achva Academic College.

---

## The experiments

Three greenhouse experiments were run in two parallel deep-water-culture (DWC) aquaponic
systems. In each experiment one water-quality parameter was held at a different level in each
of the two systems, and lettuce growth was followed with two imaging pipelines - a drone flown
above the beds for the canopy, and an aquarium-based station for the roots - until a
destructive harvest at the end of the trial.

| Experiment | Parameter | System 1 | System 2 | Dates | Duration |
|---|---|---|---|---|---|
| 1 | pH | 6.0 +/- 0.2 | 8.0 +/- 0.2 | 14 May - 10 Jun 2026 | 27 days |
| 2 | Dissolved oxygen | aerated, ~5-6 mg/L | non-aerated, ~2-3 mg/L | 16 Jun - 7 Jul 2026 | 21 days |
| 3 | Electrical conductivity | ~300 uS/cm | ~700 uS/cm | 13 Jul - 6 Aug 2026 | 24 days |

Each system held **three growing beds x 17 planting holes = 51 plants**. All 51 plants per
system were imaged from above at every session. A fixed subset of **9 plants per system
(18 in total)** was selected at the start of each experiment and imaged for roots at every
session, by lifting each plant into an aquarium imaging station and returning it to its hole.

---

## What is in this repository

```
code/      38 Python scripts: detection, segmentation, scale calibration,
           metric extraction, statistics and figures
models/    the three YOLOv8 detectors trained for this work
data/      171 result tables (.csv / .xlsx), organised by experiment
docs/      data dictionary
```

### code/

| Group | Files |
|---|---|
| Canopy detection and metrics | `detect_full_leaf*.py`, `lettucedetect.py`, `combine_leaf_results_DAT.py`, `leaf_pipeline_stage_images.py` |
| Root detection and metrics | `tryingrootscode*.py`, `root_additional_metrics*.py`, `root_length_skeleton*.py`, `root_pipeline_stage_images.py`, `debug_root_detection.py` |
| Scale calibration | `calibrate_scale_exp2.py`, `calibrate_scale_exp3.py` |
| Manual correction passes | `manual_bbox_fix*.py`, `manual_leaf_fix_exp3.py`, `fix_board1_board3_swap_exp3.py` |
| Model training | `train.py`, `train_lettuce_detector.py`, `train_yolo_root.py` |
| Ground truth and statistics | `ground_truth_grid_analysis*.py`, `make_root_statistics_report_DAT.py`, `results_chapter_analysis.py` |
| Figures | `make_leaf_graphs_DAT.py`, `make_root_graphs_DAT.py`, `boxplots_from_excel.py`, `someplots.py` |

The scripts were written and run on a single machine and contain absolute paths to that
machine's folders. They are published as they were run, for transparency; to re-run them
elsewhere the paths at the top of each script need to be changed.

### models/

| File | Trained to detect |
|---|---|
| `lettuce_detector_v2_best.pt` | individual lettuce canopies in top-down drone images |
| `root_detector_best.pt` | the visible root mass in aquarium images |
| `train2_best.pt` | earlier canopy detector, kept for reproducibility |

YOLOv8 weights, roughly 6 MB each. The pretrained SAM checkpoint (`sam_b.pt`) used during
development is not included here - it is Meta's public model and can be downloaded from the
Segment Anything repository.

### data/

```
data/experiment_1_pH/        per-session and per-plant tables for Experiment 1
data/experiment_2_DO/        Experiment 2
data/experiment_3_EC/        Experiment 3
data/experiment_1_pH/repeated roots_organized/   the root repeatability test (run during Experiment 1)
data/analysis_outputs/       cross-experiment analysis tables
data/ground_truth_measurements*.csv   destructive harvest measurements, one file per experiment
```

Column definitions are in `docs/data_dictionary.md`.

### Which file produced which number

The tables below were checked against the thesis by recomputing the reported statistic from
the file in this repository. Five values across all three experiments reproduce exactly.

| Thesis value | Reported as | File | Column |
|---|---|---|---|
| Exp 1, root length by system | 22.127 +/- 10.736 and 23.941 +/- 9.352 | `experiment_1_pH/roots/additional_root_metrics_outputs/additional_root_metrics.csv` | `root_length_cm_recomputed` |
| Exp 1, root area by system | 73.070 +/- 54.806 and 79.743 +/- 44.255 | `experiment_1_pH/roots/results_chapter_outputs/stat_tables/descriptive_overall.csv` | `mean`, `sd` |
| Exp 1, root length, bounding-box definition | +2.08 cm, p = 0.015 | `experiment_1_pH/roots/results_chapter_outputs/stat_tables/mixed_effects_tests.csv` | `system_coef`, `system_p` |
| Exp 2, total root network length | lower by 43.7 cm, a 36% reduction | `experiment_2_DO/roots/additional_root_metrics_outputs_exp2/additional_root_metrics_exp2.csv` | `total_root_network_length_cm` |
| Exp 3, total root network length | +115.41 cm, a 60% increase | `experiment_3_EC/roots/additional_root_metrics_outputs_exp3/additional_root_metrics_exp3.csv` | `total_root_network_length_cm` |

### Two definitions of root length

Experiment 1 carries two different root length values, and the difference is deliberate:

- `roots/all_root_measurements.csv`, column `root_length_cm` - the vertical extent of the
  detection bounding box. This is the earlier definition.
- `roots/additional_root_metrics_outputs/additional_root_metrics.csv`, column
  `root_length_cm_recomputed` - measured along the root skeleton, following the curved path of
  the root mass. **This is the definition reported throughout the thesis**, and the one used in
  Experiments 2 and 3.

The thesis reports both and explains why they differ: under the bounding-box definition the pH
treatment effect reaches significance (+2.08 cm, p = 0.015); under the skeleton definition it
does not (+1.81 cm, p = 0.166). Both files are kept here so that comparison can be checked.

### Which file is the final one

Where several versions of a table exist, the final one is the file with no suffix:

| Pattern | Status |
|---|---|
| `*_before_manual_fix.csv` | before the manual bounding-box correction pass |
| `*_before_board1_board3_swap.csv` | before a bed labelling error was corrected (Exp 3) |
| `*_before_board3_1707_fix.csv` | before a single-session correction (Exp 3) |
| `*_before_manual_leaf_fix.csv` | before the manual leaf correction pass (Exp 3) |
| `leaf_results_fullmask_<date>.csv` | first masking version |
| `leaf_results_fullmask_v2_<date>.csv` | second masking version |
| `leaf_results_fullmask_v3_<date>.csv` | final masking version (Exp 3) |
| `manual_removals_log.csv` | which detections were removed by hand, and why |

The intermediate files are kept on purpose: the thesis reports manual correction passes, and
these files are what allows a reader to see exactly what each pass changed.

### A note on row counts

`additional_root_metrics.csv` for Experiment 1 holds 177 rows, of which 68 carry
`system = unknown`. The analysis in the thesis uses the 108 labelled rows (54 per system).

---

## Raw images

The raw images are not in this repository. There are about **6,400 of them and roughly 15 GB**,
which is well beyond what GitHub is built for:

| Set | Images |
|---|---|
| Experiment 1 | 3,156 |
| Experiment 2 | 1,492 |
| Experiment 3 | 1,630 |
| Repeatability test | 98 |

They are available on request from the author.

---

## How to cite

> Eisa, A. (2026). *Non-destructive computer-vision monitoring of lettuce growth in aquaponic
> deep-water-culture systems.* M.Sc. thesis, Ben-Gurion University of the Negev.

---

## Licence

Code and models: MIT (see `LICENSE`). Data: CC BY 4.0 - free to use and redistribute with
attribution.
