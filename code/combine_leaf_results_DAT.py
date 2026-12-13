#!/usr/bin/env python3
"""
combine_leaf_results_DAT.py
===========================

This script combines existing leaf analysis CSV/XLSX files into one master file.

It does NOT analyze images again.

Expected folder structure:
--------------------------
/Users/adameisa/Desktop/experiment 1/cutted_exp1/
    1405/
        left/
            leaf results file
        right/
            leaf results file
    2005/
        left/
        right/
    2405/
        left/
        right/
    3105/
        left/
        right/
    0406/
        left/
        right/
    1006/
        left/
        right/

System definition:
------------------
left  = pH 6
right = pH 8

DAT mapping:
------------
1405 -> DAT 0
1805 -> DAT 4
2005 -> DAT 6
2405 -> DAT 10
3105 -> DAT 17
0406 -> DAT 21
1006 -> DAT 27

Input:
------
Existing .csv / .xlsx files inside each date/system folder.

Output:
-------
<leaf_root_dir>/all_leaf_measurements.csv
<leaf_root_dir>/summary_leaf_by_DAT_system.csv
<leaf_root_dir>/combine_leaf_log.txt

How to run:
-----------
cd /Users/adameisa/Desktop/PythonProject4

/Users/adameisa/Desktop/PythonProject4/.venv/bin/python \
  combine_leaf_results_DAT.py \
  "/Users/adameisa/Desktop/experiment 1/cutted_exp1"
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np


# =====================================================
# 1. Settings
# =====================================================

DEFAULT_LEAF_ROOT_DIR = "/Users/adameisa/Desktop/experiment 1/cutted_exp1"

DATE_TO_DAT = {
    "1405": 0,
    "1805": 4,
    "2005": 6,
    "2405": 10,
    "3105": 17,
    "0406": 21,
    "1006": 27,
}

SYSTEM_FOLDER_TO_PH = {
    "left": "pH 6",
    "right": "pH 8",
}

VALID_FILE_EXTENSIONS = [".csv", ".xlsx", ".xls"]

# Files/folders to ignore
IGNORE_NAME_PARTS = [
    "~$",
    "summary",
    "combined",
    "all_leaf_measurements",
    "cleaned",
    "statistics",
    "graphs",
    "log",
]

IGNORE_FOLDERS = [
    "mask_visualizations",
    "red_cap_debug",
    "leaf_graphs",
    "leaf_statistics",
    "__macosx",
]


# =====================================================
# 2. Arguments
# =====================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Combine leaf result CSV/XLSX files into one master file with DAT."
    )

    parser.add_argument(
        "leaf_root_dir",
        nargs="?",
        default=DEFAULT_LEAF_ROOT_DIR,
        help="Main leaf experiment folder, e.g. cutted_exp1"
    )

    return parser.parse_args()


# =====================================================
# 3. Helpers
# =====================================================

def normalize_date(value):
    """
    Convert date values to 4-character DDMM code.

    Examples:
    406   -> 0406
    406.0 -> 0406
    0406  -> 0406
    """
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    value = value.replace("/", "").replace("-", "").replace(" ", "")

    if value.isdigit():
        value = value.zfill(4)

    return value


def should_ignore_file(path):
    """
    Ignore temporary/generated files.
    """
    name = path.name.lower()

    for part in IGNORE_NAME_PARTS:
        if part in name:
            return True

    return False


def should_ignore_folder(path):
    """
    Ignore debug/output folders.
    """
    parts_lower = [p.lower() for p in path.parts]

    for folder in IGNORE_FOLDERS:
        if folder.lower() in parts_lower:
            return True

    return False


def read_table_file(file_path):
    """
    Read CSV or Excel file into pandas DataFrame.
    """
    suffix = file_path.suffix.lower()

    if suffix == ".csv":
        try:
            return pd.read_csv(file_path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(file_path)

    if suffix in [".xlsx", ".xls"]:
        try:
            return pd.read_excel(file_path)
        except ImportError as e:
            raise ImportError(
                "Reading Excel files requires openpyxl. Install it with:\n"
                "/Users/adameisa/Desktop/PythonProject4/.venv/bin/pip install openpyxl"
            ) from e

    raise ValueError(f"Unsupported file type: {file_path}")


def clean_column_name(col):
    """
    Standardize column names.
    """
    col = str(col).strip()

    replacements = {
        "Leaf Area (cm2)": "leaf_area_cm2",
        "Leaf Area (cm²)": "leaf_area_cm2",
        "Leaf_Area_cm2": "leaf_area_cm2",
        "Solidity": "solidity",
        "Necrosis (%)": "necrosis_pct",
        "Necrosis": "necrosis_pct",
        "ExG Index": "exg_index",
        "ExG": "exg_index",
        "VARI": "vari",
        "YOLO_Confidence": "yolo_confidence",
        "Scale_Used": "scale_used",
        "Scale_Source": "scale_source",
        "Global_Plant_ID": "plant_id",
        "Image": "image_name",
        "Date": "date_original",
        "System": "system_original",
        "L_star": "lab_L",
        "a_star": "lab_a",
        "b_star": "lab_b",
    }

    if col in replacements:
        return replacements[col]

    # Generic cleaning
    col = col.replace(" ", "_")
    col = col.replace("(", "")
    col = col.replace(")", "")
    col = col.replace("%", "pct")
    col = col.replace("/", "_")
    col = col.replace("-", "_")
    col = col.replace("__", "_")
    col = col.strip("_")

    return col


def standardize_columns(df):
    """
    Rename columns to cleaner names while keeping values.
    """
    df = df.copy()
    df.columns = [clean_column_name(c) for c in df.columns]
    return df


def find_result_files_for_folder(system_folder):
    """
    Find candidate result files inside one date/system folder.

    If several files exist, prefer files containing:
    leaf_results / final_experiment / yolo / results
    Otherwise choose the newest file.
    """
    candidate_files = []

    for file_path in system_folder.iterdir():
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in VALID_FILE_EXTENSIONS:
            continue

        if should_ignore_file(file_path):
            continue

        candidate_files.append(file_path)

    if not candidate_files:
        return []

    # Prefer likely result file names
    preferred_keywords = [
        "leaf_results",
        "final_experiment",
        "results_yolo",
        "yolo",
        "results",
    ]

    preferred = []

    for file_path in candidate_files:
        name = file_path.name.lower()

        if any(keyword in name for keyword in preferred_keywords):
            preferred.append(file_path)

    if preferred:
        candidate_files = preferred

    # If there are multiple files, choose newest only to avoid duplicates
    candidate_files = sorted(
        candidate_files,
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )

    return [candidate_files[0]]


def add_metadata(df, file_path, date_code, system_folder_name):
    """
    Add metadata from path:
    - date_code
    - DAT
    - system_folder
    - system = pH 6 / pH 8
    - source file/folder
    """
    df = df.copy()

    date_code = normalize_date(date_code)
    dat = DATE_TO_DAT.get(date_code, np.nan)

    system_folder_name = str(system_folder_name).lower()
    display_system = SYSTEM_FOLDER_TO_PH.get(system_folder_name, None)

    df["date_code"] = date_code
    df["DAT"] = dat
    df["system_folder"] = system_folder_name
    df["system"] = display_system

    df["source_file"] = file_path.name
    df["source_file_path"] = str(file_path)
    df["source_folder"] = str(file_path.parent)

    return df


def make_row_id(df):
    """
    Create a unique row ID.
    """
    df = df.copy()

    image_col = "image_name" if "image_name" in df.columns else None
    plant_col = "plant_id" if "plant_id" in df.columns else None

    row_ids = []

    for idx, row in df.iterrows():
        date_code = str(row.get("date_code", "unknown"))
        system = str(row.get("system_folder", "unknown"))

        image_name = str(row.get(image_col, "image_unknown")) if image_col else "image_unknown"
        plant_id = str(row.get(plant_col, idx)) if plant_col else str(idx)

        row_id = f"{date_code}_{system}_{image_name}_{plant_id}"
        row_ids.append(row_id)

    df["leaf_row_id"] = row_ids

    return df


def convert_numeric_columns(df):
    """
    Convert measurement columns to numeric when they exist.
    """
    df = df.copy()

    numeric_cols = [
        "DAT",
        "plant_id",
        "yolo_confidence",
        "leaf_area_cm2",
        "solidity",
        "necrosis_pct",
        "exg_index",
        "vari",
        "R_mean",
        "G_mean",
        "B_mean",
        "H_mean",
        "S_mean",
        "V_mean",
        "lab_L",
        "lab_a",
        "lab_b",
        "scale_used",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def create_summary(df):
    """
    Create summary by DAT and system.
    """
    metrics = [
        "leaf_area_cm2",
        "solidity",
        "necrosis_pct",
        "exg_index",
        "vari",
        "R_mean",
        "G_mean",
        "B_mean",
        "H_mean",
        "S_mean",
        "V_mean",
        "lab_L",
        "lab_a",
        "lab_b",
    ]

    existing_metrics = [m for m in metrics if m in df.columns]

    if not existing_metrics:
        return pd.DataFrame()

    agg_dict = {}

    for metric in existing_metrics:
        agg_dict[f"mean_{metric}"] = (metric, "mean")
        agg_dict[f"std_{metric}"] = (metric, "std")
        agg_dict[f"median_{metric}"] = (metric, "median")

    summary = (
        df
        .groupby(["DAT", "date_code", "system"], dropna=False)
        .agg(
            n_plants=("leaf_row_id", "count"),
            **agg_dict
        )
        .reset_index()
        .sort_values(["DAT", "system"])
    )

    return summary


# =====================================================
# 4. Main
# =====================================================

def main():
    args = parse_arguments()

    leaf_root_dir = Path(args.leaf_root_dir).expanduser()

    if not leaf_root_dir.exists():
        raise NotADirectoryError(f"Leaf root folder not found: {leaf_root_dir}")

    all_tables = []
    log_lines = []

    log_lines.append("Combine Leaf Results Log")
    log_lines.append("========================")
    log_lines.append(f"Leaf root folder: {leaf_root_dir}")
    log_lines.append("System mapping: left = pH 6, right = pH 8")
    log_lines.append("")

    print(f"Leaf root folder: {leaf_root_dir}")
    print("Searching for leaf result files...")

    # Loop through date folders
    for date_folder in sorted(leaf_root_dir.iterdir()):
        if not date_folder.is_dir():
            continue

        if should_ignore_folder(date_folder):
            continue

        date_code = normalize_date(date_folder.name)

        if date_code not in DATE_TO_DAT:
            log_lines.append(f"Skipping folder not recognized as experiment date: {date_folder.name}")
            continue

        # Loop through left/right folders
        for system_name in ["left", "right"]:
            system_folder = date_folder / system_name

            if not system_folder.exists() or not system_folder.is_dir():
                log_lines.append(f"Missing folder: {system_folder}")
                continue

            result_files = find_result_files_for_folder(system_folder)

            if not result_files:
                log_lines.append(f"No result file found in: {system_folder}")
                continue

            for file_path in result_files:
                try:
                    print(f"Reading: {file_path}")

                    df = read_table_file(file_path)

                    if df.empty:
                        log_lines.append(f"Empty file skipped: {file_path}")
                        continue

                    df = standardize_columns(df)
                    df = add_metadata(
                        df=df,
                        file_path=file_path,
                        date_code=date_code,
                        system_folder_name=system_name
                    )

                    df = make_row_id(df)
                    df = convert_numeric_columns(df)

                    all_tables.append(df)

                    log_lines.append(
                        f"Loaded {len(df)} rows | date={date_code} | system={system_name} | file={file_path.name}"
                    )

                except Exception as e:
                    message = f"ERROR reading {file_path}: {e}"
                    print(message)
                    log_lines.append(message)

    if not all_tables:
        raise ValueError(
            "No valid leaf result files were found. "
            "Check folder structure and file names."
        )

    combined = pd.concat(all_tables, ignore_index=True)

    # Sort output
    sort_cols = []
    for col in ["DAT", "system", "date_code", "system_folder", "image_name", "plant_id"]:
        if col in combined.columns:
            sort_cols.append(col)

    if sort_cols:
        combined = combined.sort_values(sort_cols)

    # Save master CSV
    output_csv = leaf_root_dir / "all_leaf_measurements.csv"
    combined.to_csv(output_csv, index=False, encoding="utf-8-sig")

    # Save Excel also
    output_xlsx = leaf_root_dir / "all_leaf_measurements.xlsx"
    try:
        combined.to_excel(output_xlsx, index=False)
        excel_saved = True
    except Exception as e:
        excel_saved = False
        log_lines.append(f"Could not save Excel file: {e}")

    # Save summary
    summary = create_summary(combined)
    summary_csv = leaf_root_dir / "summary_leaf_by_DAT_system.csv"

    if not summary.empty:
        summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    # Save log
    log_path = leaf_root_dir / "combine_leaf_log.txt"
    log_lines.append("")
    log_lines.append("Final output")
    log_lines.append("------------")
    log_lines.append(f"Total combined rows: {len(combined)}")
    log_lines.append(f"Master CSV: {output_csv}")

    if excel_saved:
        log_lines.append(f"Master Excel: {output_xlsx}")

    if not summary.empty:
        log_lines.append(f"Summary CSV: {summary_csv}")

    log_lines.append("")
    log_lines.append("DAT values found:")
    log_lines.append(str(sorted(combined["DAT"].dropna().astype(int).unique().tolist())))

    log_lines.append("")
    log_lines.append("Systems found:")
    log_lines.append(str(sorted(combined["system"].dropna().unique().tolist())))

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print("")
    print("Done.")
    print(f"Total combined rows: {len(combined)}")
    print(f"Master CSV saved to: {output_csv}")

    if excel_saved:
        print(f"Master Excel saved to: {output_xlsx}")

    if not summary.empty:
        print(f"Summary CSV saved to: {summary_csv}")

    print(f"Log saved to: {log_path}")
    print("DAT values found:", sorted(combined["DAT"].dropna().astype(int).unique().tolist()))
    print("Systems found:", sorted(combined["system"].dropna().unique().tolist()))


# =====================================================
# 5. Run
# =====================================================

if __name__ == "__main__":
    main()