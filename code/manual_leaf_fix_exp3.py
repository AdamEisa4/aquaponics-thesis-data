"""
Manual Leaf-Count Correction -- Experiment 3 (v3 output)
===========================================================

Why this exists
----------------
The user is manually cross-checking each leaf-detection CSV (v3 output)
against the actual raft photos, using a known ground truth: each raft has
6 net-pot positions, but one photographed raft-visit shows the drainage
PIPE occupying one of those positions instead of a plant -- so a raft
image WITH a visible pipe should show exactly 5 real plants, and one
WITHOUT a pipe should show exactly 6. Comparing this to detect_full_leaf_v3.py's
raw per-image plant counts turned up two kinds of over-detection this
script fixes:

1. MERGE cases: one real plant's stray leaf lobe (extending away from its
   own net-pot, sometimes toward a neighbor) gets its own separate YOLO
   box with no net-pot of its own beneath it. Confirmed by visual
   inspection (grid overlay + zoom) for each case below. Fix: recompute
   a single merged mask/metrics from the union of the constituent boxes,
   using the exact same mask-building and metric logic as
   detect_full_leaf_v3.py (imported, not duplicated by hand) -- this
   matches the user's explicit request to "remerge the masks and
   recompute from the original images" rather than just summing the
   already-computed area values.

2. DELETE cases: a detection that isn't a real, complete plant at all --
   either a partial/cut-off plant whose whole body isn't in this frame
   (confirmed cut against the image edge, per the user's own review), or
   algae/pipe-area contamination mistaken for a tiny plant. These are
   just removed, not merged into a neighbor.

This is a separate script; it does not modify detect_full_leaf_v3.py.

Usage
-----
.venv/bin/python manual_leaf_fix_exp3.py
"""

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import detect_full_leaf as base
from detect_full_leaf_v3 import (
    get_full_color_lettuce_mask_v3,
    resolve_cross_plant_overlaps,
    BOX_COLOR, LABEL_COLOR, LABEL_OUTLINE_COLOR,
)

RAFT_DIR = "/Users/adameisa/Desktop/experiment3/cutexp3"
OUT_DIR = os.path.join(RAFT_DIR, "manual_leaf_fix_exp3")
os.makedirs(OUT_DIR, exist_ok=True)


# Each entry: (date, system_folder, csv_system_key, image_name,
#              merges=[[id,id,...], ...],  deletes=[id, id, ...])
# system_folder is "leftsystem"/"rightsystem" (actual folder name);
# csv_system_key is "left"/"right" (matches detect_full_leaf_v3.py's CSV
# naming, e.g. leaf_results_fullmask_v3_2807_right.csv).
FIXES = [
    {
        "date": "2807", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260728111631_0798_D.JPG",
        "merges": [[6, 2]],
        "deletes": [],
        "reason": "Plant #6 is a stray leaf lobe of #2 with no net-pot of its own (image has a visible drain pipe -> expect 5 real plants; 6 boxes -> merging gives 5).",
    },
    {
        "date": "2807", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260728111715_0802_D.JPG",
        "merges": [[30, 27]],
        "deletes": [],
        "reason": "Plant #30 is a stray leaf lobe of #27 with no net-pot of its own (no pipe in this image -> expect 6; 7 boxes -> merging gives 6).",
    },
    {
        "date": "2807", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260728111722_0803_D.JPG",
        "merges": [[37, 35]],
        "deletes": [],
        "reason": "Plant #37 is a thin sliver with no net-pot/rosette of its own, sandwiched between #35 and #36 (overlaps #35 far more); merged into #35 (no pipe -> expect 6; 7 boxes -> merging gives 6).",
    },
    {
        "date": "2807", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260728111736_0804_D.JPG",
        "merges": [[43, 44], [45, 40]],
        "deletes": [],
        "reason": "#43 is a stray leaf lobe of #44, #45 is a stray leaf lobe of #40 -- both with no net-pot of their own (no pipe -> expect 6; 8 boxes -> merging gives 6).",
    },
    {
        "date": "2807", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260728111745_0806_D.JPG",
        "merges": [],
        "deletes": [56, 58, 63],
        "reason": "User-confirmed: #58 and #56 are cut off at the frame edge (not complete plants in this raft), #63 is algae/pipe-area contamination -- not real distinct plants. Pipe visible -> expect 5; removing these 3 from 8 gives 5.",
    },
    {
        "date": "2807", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260728111741_0805_D.JPG",
        "merges": [[53, 55]],
        "deletes": [48, 49, 54],
        "reason": "User-confirmed: #48 (middle, cut off at top edge) and #49, #54 (cut off at bottom edge) are incomplete plants, not real distinct ones -- deleted. #55 is a stray leaf of the complete plant #53 (visually confirmed: single leaf box sitting entirely within #53's rosette) -- merged. 10 boxes -> 3 deleted, 1 merged -> 6, matching the system-wide total of 51.",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103147_0824_D.JPG",
        "merges": [],
        "deletes": [3, 7, 8],
        "reason": "User-confirmed: raft's wooden frame runs continuously up the left edge past y=0 (no horizontal frame border), so the top row of plants (#3, #7) is cut off at the top of the frame -- not complete plants captured in this raft image -- deleted. #8 is a duplicate box over the same central plant already captured by #4 -- deleted. Pipe visible (bottom-right) -> expect 5; removing these 3 from 8 gives 5 (#1, #2, #4, #5, #6).",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103151_0825_D.JPG",
        "merges": [],
        "deletes": [10, 16],
        "reason": "User-confirmed: #10 (top-left) is cut off at the top of the frame -- its leaves converge upward with no visible growth-point/whorl inside the frame, unlike #9/#11/#12 which show a clear rosette center in-frame -- deleted. #16 is a duplicate box over the same plant already captured by #14 (no growth point of its own) -- deleted. No pipe visible -> expect 6; removing these 2 from 8 gives 6 (#9, #11, #12, #13, #14, #15).",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103158_0826_D.JPG",
        "merges": [[21, 24]],
        "deletes": [22],
        "reason": "User-confirmed: #22 is not a real distinct plant -- deleted. #21 and #24 are actually one single plant that got split into two boxes -- merged (kept as #21). Full wooden frame visible on all sides (no edge cut-off), no pipe visible -> expect 6; removing #22 and merging #21+#24 from 8 gives 6 (#17, #18, #19, #20, #21, #23).",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103215_0827_D.JPG",
        "merges": [[25, 31]],
        "deletes": [29, 30],
        "reason": "User-confirmed: #29 (top-left) and #30 (top-right) are cut off at the top of the frame with no visible growth-point in-frame -- deleted. #31 is a single narrow leaf lobe poking out of #25 through the wood frame gap, no growth point of its own -- merged into #25. Pipe visible (bottom-center) -> expect 5; removing #29/#30 and merging #31 into #25 from 8 gives 5 (#25, #26, #27, #28, #32).",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103220_0828_D.JPG",
        "merges": [],
        "deletes": [35, 40, 41, 42],
        "reason": "User-confirmed: #40 and #41 (top-left/top-right) are cut off at the top of the frame (raft continues past the top edge, no horizontal frame border visible), #35 and #42 are not real distinct plants -- all deleted. No pipe visible -> expect 6; removing 4 from 10 gives 6 (#33, #34, #36, #37, #38, #39).",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103228_0829_D.JPG",
        "merges": [[45, 50]],
        "deletes": [49],
        "reason": "User-confirmed: #50 is a single leaf lobe poking up through the wood-frame gap with no growth point of its own -- merged into #45. #49 is not a real distinct plant -- deleted. No pipe visible -> expect 6; removing #49 and merging #50 into #45 from 8 gives 6 (#43, #44, #45, #46, #47, #48).",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103255_0830_D.JPG",
        "merges": [],
        "deletes": [56],
        "reason": "User-confirmed: #56 is not a real distinct plant -- deleted. No pipe visible -> expect 6; removing #56 from 7 gives 6 (#51, #52, #53, #54, #55, #57).",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103300_0831_D.JPG",
        "merges": [],
        "deletes": [59, 63, 65, 66],
        "adds": [{"id": 75, "box": (880, 590, 1080, 790)}],
        "reason": "User-confirmed: #59, #63, #65, #66 are not real distinct plants -- deleted (#63 was just the left lobe of #64's same plant, #66 a top-edge sliver, #65 cut off at the bottom with no frame border/growth-point in-frame). User also flagged one real small plant the detector missed entirely, growing in a small round net-cup near the center -- added as #75 (manual box, grid-verified). No pipe visible -> expect 6; 9 - 4 deletes + 1 add = 6 (#58, #60, #61, #62, #64, #75).",
    },
    {
        "date": "3107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260731103305_0832_D.JPG",
        "merges": [[73, 74]],
        "deletes": [69, 71],
        "reason": "User-confirmed: #73 and #74 are the same narrow, tall plant split into a top box and bottom box (identical area 85.7cm2 each) -- merged (kept as #73). #69 and #71 are not real distinct plants -- deleted. Pipe visible (top-right) -> expect 5; merging #74 into #73 and removing #69/#71 from 8 gives 5 (#67, #68, #70, #72, #73).",
    },
    {
        "date": "2107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260721114431_0736_D.JPG",
        "merges": [[5, 6]],
        "deletes": [],
        "reason": "User-confirmed (this is the original example the user gave at the start of the leaf-count reconciliation task): #5 and #6 are one single small plant in one net-cup -- a single rosette split into two boxes (main leaves + one leaf tip) -- merged (kept as #5).",
    },
    {
        "date": "1707", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260717100310_0720_D.JPG",
        "merges": [[11, 12]],
        "deletes": [],
        "reason": "#11 and #12 are two overlapping boxes over the exact same single net-cup/seedling (only one plant growing there) -- merged (kept as #11). No pipe visible -> expect 6; merging #12 into #11 from 7 gives 6 (#6, #7, #8, #9, #10, #11).",
    },
    {
        "date": "2107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260721114437_0737_D.JPG",
        "merges": [],
        "deletes": [11],
        "reason": "#11's box is a loose duplicate that fully contains #13's tighter, accurate box -- zoomed in, the upper portion of #11's box (beyond #13) is empty foam/algae with no second plant -- deleted. No pipe visible -> expect 6; removing #11 from 7 gives 6 (#7, #8, #9, #10, #12, #13).",
    },
    {
        "date": "2107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260721114443_0738_D.JPG",
        "merges": [[17, 20]],
        "deletes": [],
        "reason": "#17 and #20 are one single plant in one net-cup, split into a main box and a right-side leaf lobe box -- merged (kept as #17). No pipe visible -> expect 6; merging #20 into #17 from 7 gives 6 (#14, #15, #16, #17, #18, #19).",
    },
    {
        "date": "2107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260721114534_0742_D.JPG",
        "merges": [[43, 44]],
        "deletes": [],
        "reason": "#43 and #44 are one single plant in one net-cup, split into a main box and a small bottom-left leaf lobe box -- merged (kept as #43). No pipe visible -> expect 6; merging #44 into #43 from 7 gives 6 (#38, #39, #40, #41, #42, #43).",
    },
    {
        "date": "2107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260721114542_0743_D.JPG",
        "merges": [[50, 51]],
        "deletes": [],
        "reason": "#50 and #51 are one single plant in one net-cup, split into a main box and a small bottom leaf lobe box -- merged (kept as #50). No pipe visible -> expect 6; merging #51 into #50 from 7 gives 6 (#45, #46, #47, #48, #49, #50).",
    },
    {
        "date": "2107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260721114651_0748_D.JPG",
        "merges": [],
        "deletes": [22, 24],
        "reason": "#22 and #24 are algae-stained foam around the drain-pipe hole, not real plants -- zoomed in, that whole area is just green/brown algae patches with no second or third plant, only #23's single real plant on the left -- both deleted. Pipe visible -> expect 5; removing #22/#24 from 7 gives 5 (#18, #19, #20, #21, #23).",
    },
    {
        "date": "2107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260721114656_0749_D.JPG",
        "merges": [],
        "deletes": [32],
        "reason": "#32 is a single leaf tip cut off at the top-left corner of the frame, no growth-point/whorl visible in-frame (its own net-cup is above the image edge, outside this photo) -- deleted. No pipe visible -> expect 6; removing #32 from 7 gives 6 (#26, #27, #28, #29, #30, #31).",
    },
    {
        "date": "2107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260721114700_0750_D.JPG",
        "merges": [],
        "deletes": [39],
        "reason": "#39 is a single small leaf tip cut off at the bottom edge of the frame (box touches y=1451, the image's exact bottom edge), no growth-point visible in-frame -- deleted. No pipe visible -> expect 6; removing #39 from 7 gives 6 (#33, #34, #35, #36, #37, #38).",
    },
    {
        "date": "2107", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260721114721_0751_D.JPG",
        "merges": [],
        "deletes": [46],
        "reason": "#46 is algae-stained foam directly above the drain hole, not a real plant -- deleted. No pipe visible -> expect 6; removing #46 from 7 gives 6 (#40, #41, #42, #43, #44, #45).",
    },
    {
        "date": "2407", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260724101845_0764_D.JPG",
        "merges": [[17, 18]],
        "deletes": [],
        "reason": "#17 and #18 are one single plant in one net-cup (bottom-right), split into a main box and a bottom leaf lobe box -- merged (kept as #17). No pipe visible -> expect 6; merging #18 into #17 from 7 gives 6 (#12, #13, #14, #15, #16, #17).",
    },
    {
        "date": "2407", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260724101936_0770_D.JPG",
        "merges": [],
        "deletes": [56, 57],
        "reason": "#56 and #57 are both cut off at the exact bottom edge of the frame (bbox y2=1732, the image's full height), no growth-point visible in-frame for either -- both deleted. Pipe visible (top-right) -> expect 5; removing #56/#57 from 7 gives 5 (#51, #52, #53, #54, #55).",
    },
    {
        "date": "2407", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260724101858_0765_D.JPG",
        "merges": [],
        "deletes": [24],
        "reason": "#24 is a small leaf tip cut off at the top edge of the frame (bbox y1=0), no growth-point visible in-frame -- deleted. Pipe visible (bottom-right) -> expect 5; removing #24 from 6 gives 5 (#19, #20, #21, #22, #23).",
    },
    {
        "date": "2407", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260724101906_0766_D.JPG",
        "merges": [], "deletes": [],
        "box_fixes": [{"id": 32, "box": (55, 1090, 415, 1455)}],
        "reason": "#32's original box (12.1cm2) only captured a small fragment of its plant -- grid-verified the real plant's full leaf spread and widened the box to capture it entirely. Count unaffected (6 -> 6), this is a box-accuracy fix, not a merge/delete.",
    },
    {
        "date": "2407", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260724102022_0771_D.JPG",
        "merges": [], "deletes": [6, 7],
        "reason": "#6 and #7 are both cut off at the top edge of the frame (bbox y1=0), no growth-point visible in-frame for either -- both deleted. Pipe visible (bottom-right) -> expect 5; removing #6/#7 from 7 gives 5 (#1, #2, #3, #4, #5).",
    },
    {
        "date": "2407", "system_folder": "rightsystem", "csv_key": "right",
        "image": "DJI_20260724102100_0774_D.JPG",
        "merges": [], "deletes": [27, 24],
        "reason": "#27 is cut off at the top edge of the frame (no growth-point in-frame) -- deleted. #24 is algae-stained foam around the drain-pipe hole, not a real plant -- deleted. Pipe visible (bottom-right) -> expect 5; removing #24/#27 from 7 gives 5 (#20, #21, #22, #23, #25).",
    },
    {
        "date": "2807", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260728111454_0791_D.JPG",
        "merges": [], "deletes": [22],
        "reason": "#22's box is mostly empty algae-stained foam plus a small leaf-tip cut off at the top edge -- the one real plant here is already fully captured by #23 -- deleted. Pipe visible (bottom-right) -> expect 5; removing #22 from 6 gives 5 (#19, #20, #21, #23, #24).",
    },
    {
        "date": "2807", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260728111459_0792_D.JPG",
        "merges": [[29, 33], [31, 32]],
        "deletes": [],
        "reason": "#29 and #33 are one single plant (single net-cup) -- #33 is the plant's tall upper leaf blade that #29's box didn't reach, #29 has the rest of the rosette -- merged (kept as #29). #31 and #32 are one single plant -- #32 is a lower leaf lobe of #31 -- merged (kept as #31). No pipe visible -> expect 6; merging 2 pairs from 8 gives 6 (#25, #26, #27, #28, #29, #31).",
    },
    {
        "date": "2807", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260728111523_0794_D.JPG",
        "merges": [[42, 46]],
        "deletes": [],
        "reason": "#42 and #46 are one single plant (single net-cup), split into a main box and a small top leaf-tip box -- merged (kept as #42). No pipe visible -> expect 6; merging #46 into #42 from 7 gives 6 (#40, #41, #42, #43, #44, #45).",
    },
    {
        "date": "2807", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260728111531_0796_D.JPG",
        "merges": [[55, 60], [57, 59]],
        "deletes": [58],
        "reason": "#55 and #60 are one single plant, split into a main box and a top leaf box -- merged (kept as #55). #58 is algae-stained foam around the drain-pipe hole, no real plant -- deleted. #57 and #59 are one single plant -- #59 is a right-side leaf lobe of #57 -- merged (kept as #57). Pipe visible (top-right) -> expect 5; from 8, merging 2 pairs and deleting #58 gives 5 (#53, #54, #55, #56, #57).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103009_0815_D.JPG",
        "merges": [], "deletes": [6, 7],
        "reason": "Same raft type as 3107/rightsystem: wooden frame runs up both left and right edges past y=0 with no horizontal top border, so the raft continues above the frame -- #6 and #7 (top row, bbox y1=0) are cut off with no growth-point in-frame -- both deleted. Pipe visible (bottom-right) -> expect 5; removing #6/#7 from 7 gives 5 (#1, #2, #3, #4, #5).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103014_0816_D.JPG",
        "merges": [], "deletes": [14, 16, 15],
        "reason": "#14 and #16 (top row, bbox y1=0) are cut off at the top of the frame, no growth-point in-frame -- both deleted. #15's box (y2=1643) touches the exact bottom edge of the frame (image height 1643) -- cut off, no growth-point in-frame -- deleted. No pipe visible -> expect 6; removing 3 from 9 gives 6 (#8, #9, #10, #11, #12, #13).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103017_0817_D.JPG",
        "merges": [], "deletes": [22],
        "reason": "User-confirmed: #22 is not a real distinct plant -- deleted. Removing #22 from 7 gives 6 (#17, #18, #19, #20, #21, #23).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103024_0818_D.JPG",
        "merges": [], "deletes": [30, 28],
        "reason": "User-confirmed: #30 (top-left, cut off at top edge, frame continues above) and #28 are not real distinct plants -- both deleted. Removing #30/#28 from 7 gives 5 (#24, #25, #26, #27, #29).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103028_0819_D.JPG",
        "merges": [], "deletes": [35, 36, 37],
        "reason": "User-confirmed: #35, #36 (top-right, cut off at top edge), #37 (top-left, cut off at top edge) are not real distinct plants -- all deleted. Removing 3 from 9 gives 6 (#31, #32, #33, #34, #38, #39).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103032_0820_D.JPG",
        "merges": [], "deletes": [46],
        "reason": "User-confirmed: #46 is a water-surface reflection distortion, not a real plant -- deleted. Removing #46 from 7 gives 6 (#40, #41, #42, #43, #44, #45).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103049_0821_D.JPG",
        "merges": [[52, 54]],
        "deletes": [],
        "reason": "User-confirmed: #52 and #54 are one single plant, split into a main box and a small top leaf-tip box -- merged (kept as #52). Merging #54 into #52 from 7 gives 6 (#47, #48, #49, #50, #51, #52).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103055_0822_D.JPG",
        "merges": [], "deletes": [60],
        "reason": "User-confirmed: #60 is a long box sitting almost directly behind #61's box (label was hidden underneath #61's) that doesn't actually cover a distinct real plant -- deleted. Removing #60 from 7 gives 6 (#55, #56, #57, #58, #59, #61).",
    },
    {
        "date": "3107", "system_folder": "leftsystem", "csv_key": "left",
        "image": "DJI_20260731103059_0823_D.JPG",
        "merges": [[69, 67]],
        "deletes": [70, 68, 64],
        "reason": "#67 is a single stray leaf with no growth-point of its own, connected to #69 -- merged (kept as #69). #70 is cut off at the exact bottom edge of the frame (y2=1674=image height), no growth-point in-frame -- deleted. User-confirmed: #68 and #64 are not real distinct plants -- deleted. Pipe visible (top-right) -> from 9, merging #67 into #69 and removing #70/#68/#64 gives 5 (#62, #63, #65, #66, #69).",
    },
]


def load_csv(date, csv_key):
    path = f"{RAFT_DIR}/{date}/{'leftsystem' if csv_key == 'left' else 'rightsystem'}/leaf_results_fullmask_v3_{date}_{csv_key}.csv"
    return path, pd.read_csv(path)


def compute_plant_metrics(image, full_mask, box, global_id):
    x1, y1, x2, y2 = box
    roi_mask = full_mask[y1:y2, x1:x2]
    roi = image[y1:y2, x1:x2]

    pixel_area = int(np.sum(full_mask > 0))
    shape_metrics = base.get_shape_metrics(pixel_area, full_mask, bbox_w=(x2 - x1), bbox_h=(y2 - y1))
    necrosis_pct = base.analyze_necrosis(roi, roi_mask)

    mean_val = cv2.mean(roi, mask=roi_mask)
    B_mean, G_mean, R_mean = mean_val[:3]

    roi_f = roi.astype(np.float32)
    m = roi_mask.astype(bool)
    if m.any():
        B_px, G_px, R_px = roi_f[:, :, 0][m], roi_f[:, :, 1][m], roi_f[:, :, 2][m]
        exg_value = float(np.mean(2 * G_px - R_px - B_px))
        denom = G_px + R_px - B_px; denom[denom == 0] = 1e-6
        vari_value = float(np.mean((G_px - R_px) / denom))
        gli_denom = (2 * G_px + R_px + B_px); gli_denom[gli_denom == 0] = 1e-6
        gli_value = float(np.mean((2 * G_px - R_px - B_px) / gli_denom))
        ngrdi_denom = (G_px + R_px); ngrdi_denom[ngrdi_denom == 0] = 1e-6
        ngrdi_value = float(np.mean((G_px - R_px) / ngrdi_denom))
        mgrvi_denom = (G_px ** 2 + R_px ** 2); mgrvi_denom[mgrvi_denom == 0] = 1e-6
        mgrvi_value = float(np.mean((G_px ** 2 - R_px ** 2) / mgrvi_denom))
        tgi_value = float(np.mean(-0.5 * (190 * (R_px - G_px) - 120 * (R_px - B_px))))
    else:
        exg_value = vari_value = gli_value = ngrdi_value = mgrvi_value = tgi_value = 0.0

    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hsv_mean = cv2.mean(hsv_roi, mask=roi_mask)
    H_mean, S_mean, V_mean = hsv_mean[:3]
    lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    lab_mean = cv2.mean(lab_roi, mask=roi_mask)
    L_mean, a_mean, b_mean = lab_mean[:3]

    return {
        "Global_Plant_ID": global_id,
        "Mask_Method": "Connected full-color mask v3, manually merged/recomputed",
        "Solidity": shape_metrics["solidity"], "Compactness": shape_metrics["compactness"],
        "Circularity": shape_metrics["circularity"], "Extent": shape_metrics["extent"],
        "Necrosis (%)": necrosis_pct,
        "ExG Index": exg_value, "VARI": vari_value, "GLI": gli_value,
        "NGRDI": ngrdi_value, "MGRVI": mgrvi_value, "TGI": tgi_value,
        "R_mean": R_mean, "G_mean": G_mean, "B_mean": B_mean,
        "H_mean": H_mean, "S_mean": S_mean, "V_mean": V_mean,
        "L_star": L_mean, "a_star": a_mean, "b_star": b_mean,
        "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
        "pixel_area": pixel_area,
    }


def process_fix(fix):
    csv_path, df = load_csv(fix["date"], fix["csv_key"])
    img_path = f"{RAFT_DIR}/{fix['date']}/{fix['system_folder']}/{fix['image']}"
    image = cv2.imread(img_path)
    img_h, img_w = image.shape[:2]

    image_rows = df[df["Image"] == fix["image"]].copy()
    px_per_cm = float(image_rows.iloc[0]["Scale_Used"])

    ids_to_remove = set(fix["deletes"])
    merge_groups = fix["merges"]
    for g in merge_groups:
        ids_to_remove.update(g)
    adds = fix.get("adds", [])
    added_ids = {a["id"] for a in adds}
    box_fixes = fix.get("box_fixes", [])
    box_fix_map = {bf["id"]: bf["box"] for bf in box_fixes}

    # Build masks for every plant currently in this image (needed to
    # properly resolve cross-plant pixel ownership including the merged
    # box competing against its real, untouched neighbors).
    plant_ids, plant_boxes, plant_masks, plant_seeds = [], [], [], []
    for _, row in image_rows.iterrows():
        pid = int(row["Global_Plant_ID"])
        if pid in added_ids:
            continue  # this id is owned entirely by the "adds" block below (idempotent re-run: it may already exist in the CSV from a prior run)
        if pid in ids_to_remove and not any(pid == g[0] for g in merge_groups):
            continue  # dropped entirely (delete, or a merge-source we'll replace)
        x1, y1, x2, y2 = int(row.bbox_x1), int(row.bbox_y1), int(row.bbox_x2), int(row.bbox_y2)
        # For a merge group, use the UNION box of all its members as this
        # plant's box (first member's id represents the merged plant).
        for g in merge_groups:
            if pid == g[0]:
                member_rows = image_rows[image_rows["Global_Plant_ID"].isin(g)]
                x1 = int(member_rows["bbox_x1"].min())
                y1 = int(member_rows["bbox_y1"].min())
                x2 = int(member_rows["bbox_x2"].max())
                y2 = int(member_rows["bbox_y2"].max())
                break
        # A standalone bounding-box correction (bad/undersized original box,
        # same plant, no merge partner) -- use the corrected box instead.
        if pid in box_fix_map:
            x1, y1, x2, y2 = box_fix_map[pid]
        roi = image[y1:y2, x1:x2]
        roi_mask, seed_roi = get_full_color_lettuce_mask_v3(roi)
        full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        full_mask[y1:y2, x1:x2] = roi_mask
        seed_full = np.zeros((img_h, img_w), dtype=np.uint8)
        seed_full[y1:y2, x1:x2] = seed_roi

        plant_ids.append(pid)
        plant_boxes.append((x1, y1, x2, y2))
        plant_masks.append(full_mask)
        plant_seeds.append(seed_full)

    # Manually-added plants (a real plant the detector missed entirely) --
    # built the same way, so cross-plant overlap resolution accounts for
    # them against their real neighbors too.
    for a in adds:
        x1, y1, x2, y2 = a["box"]
        roi = image[y1:y2, x1:x2]
        roi_mask, seed_roi = get_full_color_lettuce_mask_v3(roi)
        full_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        full_mask[y1:y2, x1:x2] = roi_mask
        seed_full = np.zeros((img_h, img_w), dtype=np.uint8)
        seed_full[y1:y2, x1:x2] = seed_roi

        plant_ids.append(a["id"])
        plant_boxes.append((x1, y1, x2, y2))
        plant_masks.append(full_mask)
        plant_seeds.append(seed_full)

    corrected_masks = resolve_cross_plant_overlaps(plant_masks, plant_seeds, plant_boxes)

    # Build the new dataframe for this image: keep untouched rows as-is,
    # replace merge-group rows with one recomputed row, drop deletes.
    keep_untouched_ids = set(plant_ids) - {g[0] for g in merge_groups} - added_ids - set(box_fix_map)
    new_rows = []
    for _, row in image_rows.iterrows():
        pid = int(row["Global_Plant_ID"])
        if pid in keep_untouched_ids:
            new_rows.append(row.to_dict())

    vis = image.copy()
    for pid, box, mask in zip(plant_ids, plant_boxes, corrected_masks):
        is_merged = any(pid == g[0] for g in merge_groups)
        is_added = pid in added_ids
        is_box_fixed = pid in box_fix_map
        x1, y1, x2, y2 = box
        area_cm2 = int(np.sum(mask > 0)) / (px_per_cm ** 2)

        overlay = vis.copy()
        overlay[mask > 0] = (0, 200, 0)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), BOX_COLOR, 2)
        tag = " (MERGED)" if is_merged else (" (ADDED)" if is_added else (" (BOX FIXED)" if is_box_fixed else ""))
        label = f"#{pid} {area_cm2:.1f}cm2" + tag
        cv2.putText(vis, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_OUTLINE_COLOR, 4)
        cv2.putText(vis, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, LABEL_COLOR, 1)

        if not is_merged and not is_added and not is_box_fixed:
            continue

        metrics = compute_plant_metrics(image, mask, box, pid)
        if is_added:
            # No existing row to build on -- copy the shared per-image
            # fields (Date/System/Image/Scale_Used/... ) from any row of
            # this image, then overwrite everything plant-specific.
            base_row = image_rows.iloc[0].to_dict()
            base_row["YOLO_Confidence"] = None
            base_row["Mask_Method"] = "Connected full-color mask v3, manually added (missed detection)"
        else:
            base_row = image_rows[image_rows["Global_Plant_ID"] == pid].iloc[0].to_dict()
        base_row.update(metrics)
        base_row["Leaf Area (cm2)"] = area_cm2
        green_seed_pixels = int(np.sum((plant_seeds[plant_ids.index(pid)] > 0) & (mask > 0)))
        full_mask_pixels = int(np.sum(mask > 0))
        base_row["Green_Seed_Pixels"] = green_seed_pixels
        base_row["Full_Mask_Pixels"] = full_mask_pixels
        base_row["Mask_Expansion (%)"] = ((full_mask_pixels - green_seed_pixels) / green_seed_pixels * 100.0) if green_seed_pixels > 0 else 0.0
        new_rows.append(base_row)

    out_img_name = fix["image"].replace(".JPG", "_manual_merge.jpg")
    cv2.imwrite(os.path.join(OUT_DIR, out_img_name), vis)

    other_images = df[df["Image"] != fix["image"]]
    new_df = pd.concat([other_images, pd.DataFrame(new_rows)], ignore_index=True)
    new_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    n_before = len(image_rows)
    n_after = len([r for r in new_rows])
    print(f"{fix['image']}: {n_before} -> {n_after} plants. Reason: {fix['reason']}")


def main():
    for fix in FIXES:
        csv_path, df = load_csv(fix["date"], fix["csv_key"])
        backup_path = csv_path.replace(".csv", "_before_manual_leaf_fix.csv")
        if not os.path.exists(backup_path):
            df.to_csv(backup_path, index=False, encoding="utf-8-sig")
            print(f"Backup written: {backup_path}")
        process_fix(fix)
    print(f"\nDebug overlays saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
