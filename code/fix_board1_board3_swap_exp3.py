"""
Fix board1/board3 label swap -- Experiment 3
===============================================

Why this exists
----------------
User-confirmed: the board1/board3 labels were swapped by mistake across
ALL experiment-3 root images/folders, for every date. The correct mapping
is:
    board1 = a5, b4, c3   (currently mislabeled as board3)
    board3 = a3, b2, c1   (currently mislabeled as board1)

I.e. every row currently labeled "board1" is actually board3, and every
row currently labeled "board3" is actually board1. This is a pure label
correction -- root_code stays attached to its original row, and per the
user's explicit choice, image_path/image_name are left untouched (still
pointing at the original board1/board3 folders on disk); only the
data columns (board, board_num where present, root_id) are corrected to
reflect the true board.

This script does NOT touch the on-disk folder structure, and does NOT
modify tryingrootscode_exp3.py, root_additional_metrics_exp3.py, or any
other pipeline script -- it's a one-time, targeted correction applied
directly (and only) to the two CSVs the user named:
  - all_root_measurements_exp3.csv
  - additional_root_metrics_exp3.csv

Usage
-----
.venv/bin/python fix_board1_board3_swap_exp3.py
"""

import os

import numpy as np
import pandas as pd

BOARD_SWAP = {"board1": "board3", "board3": "board1"}

REASON = (
    "User-confirmed: board1/board3 labels were swapped by mistake across all "
    "experiment-3 root images (every date). Corrected board/board_num/root_id "
    "to the true board (board1 = a5,b4,c3; board3 = a3,b2,c1). root_code is "
    "unchanged; image_path/image_name intentionally left pointing at the "
    "original board1/board3 folders on disk."
)

FILES = [
    "/Users/adameisa/Desktop/experiment3/roots/all_root_measurements_exp3.csv",
    "/Users/adameisa/Desktop/experiment3/roots/additional_root_metrics_outputs_exp3/additional_root_metrics_exp3.csv",
]


def fix_file(csv_path):
    backup_path = csv_path.replace(".csv", "_before_board1_board3_swap.csv")
    if not os.path.exists(backup_path):
        pd.read_csv(csv_path, dtype={"date": str}).to_csv(backup_path, index=False, encoding="utf-8-sig")
        print(f"Backup written: {backup_path}")

    df = pd.read_csv(csv_path, dtype={"date": str})
    if "corrected_manually" not in df.columns:
        df["corrected_manually"] = False
    if "correction_reason" not in df.columns:
        df["correction_reason"] = ""

    mask = df["board"].isin(BOARD_SWAP.keys())
    n_affected = int(mask.sum())

    new_board = df.loc[mask, "board"].map(BOARD_SWAP)
    df.loc[mask, "board"] = new_board
    if "board_num" in df.columns:
        df.loc[mask, "board_num"] = new_board.str.replace("board", "", regex=False).astype(int)
    df.loc[mask, "root_id"] = new_board + "_" + df.loc[mask, "root_code"].astype(str)

    # Preserve any pre-existing manual-fix reason by appending, rather than
    # overwriting, for rows that already had one (e.g. the 9 manual-box
    # fixes -- some of those are on board2/board4/board5, so no overlap in
    # practice, but keep this safe in case of future overlap).
    existing_reason = df.loc[mask, "correction_reason"].fillna("")
    df.loc[mask, "correction_reason"] = existing_reason.where(
        existing_reason.eq(""), existing_reason + " | " + REASON
    ).where(~existing_reason.eq(""), REASON)
    df.loc[mask, "corrected_manually"] = True

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Updated in place: {csv_path} ({n_affected} rows swapped board1<->board3)")
    return n_affected


def main():
    total = 0
    for path in FILES:
        total += fix_file(path)
    print(f"\nDone. {total} total rows corrected across {len(FILES)} files.")


if __name__ == "__main__":
    main()
