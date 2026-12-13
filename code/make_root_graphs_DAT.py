#!/usr/bin/env python3
"""
make_root_graphs_DAT.py

Create root graphs using numeric DAT (Days After Transplanting) on the X axis.

Input:
    <root_dir>/all_root_measurements.csv

Output:
    <root_dir>/root_graphs/

DAT mapping:
    1405 -> DAT 0
    1805 -> DAT 4
    2005 -> DAT 6
    2405 -> DAT 10
    3105 -> DAT 17
    0406 -> DAT 21
    1006 -> DAT 27

Important:
    The X axis is numeric DAT, not categorical text.
    The x-axis starts exactly at DAT 0 and ends exactly at DAT 27.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# =====================================================
# 1. Settings
# =====================================================

DEFAULT_ROOT_DIR = "/Users/adameisa/Desktop/experiment 1/roots"

TRIAL_START_DAT = 0
TRIAL_END_DAT = 27

DATE_TO_DAT = {
    "1405": 0,
    "1805": 4,
    "2005": 6,
    "2405": 10,
    "3105": 17,
    "0406": 21,
    "1006": 27,
}

SYSTEM_LABELS = {
    "left_system": "pH 6",
    "right_system": "pH 8",
    "leftsystem_folder": "pH 6",
    "rightsystem_folder": "pH 8",
    "left": "pH 6",
    "right": "pH 8",
}

TIME_SERIES_GRAPHS = [
    # Size metrics
    (
        "root_length_cm",
        "Root Length Over Time by System",
        "Root length (cm)",
        "01_root_length_over_time_by_system.png",
        1.0,
    ),
    (
        "root_area_cm2",
        "Root Area Over Time by System",
        "Root area (cm²)",
        "02_root_area_over_time_by_system.png",
        1.0,
    ),
    (
        "root_mean_width_cm",
        "Root Mean Width Over Time by System",
        "Root mean width (cm)",
        "03_root_mean_width_over_time_by_system.png",
        1.0,
    ),
    (
        "root_max_width_cm",
        "Root Max Width Over Time by System",
        "Root max width (cm)",
        "04_root_max_width_over_time_by_system.png",
        1.0,
    ),

    # Structure metrics
    (
        "root_solidity",
        "Root Solidity Over Time by System",
        "Root solidity",
        "05_root_solidity_over_time_by_system.png",
        1.0,
    ),
    (
        "root_width_to_length_ratio",
        "Root Width-to-Length Ratio Over Time by System",
        "Width-to-length ratio",
        "06_root_width_to_length_ratio_over_time_by_system.png",
        1.0,
    ),
    (
        "root_hull_area_cm2",
        "Root Hull Area Over Time by System",
        "Root hull area (cm²)",
        "07_root_hull_area_over_time_by_system.png",
        1.0,
    ),

    # Color metrics
    (
        "white_ratio",
        "Root White Ratio Over Time by System",
        "White ratio (%)",
        "08_root_white_ratio_over_time_by_system.png",
        100.0,
    ),
    (
        "yellow_brown_ratio",
        "Root Yellow-Brown Ratio Over Time by System",
        "Yellow-brown ratio (%)",
        "09_root_yellow_brown_ratio_over_time_by_system.png",
        100.0,
    ),
    (
        "dark_ratio",
        "Root Dark Ratio Over Time by System",
        "Dark ratio (%)",
        "10_root_dark_ratio_over_time_by_system.png",
        100.0,
    ),
    (
        "avg_L",
        "Root Brightness LAB L Over Time by System",
        "LAB L brightness",
        "11_root_brightness_lab_L_over_time_by_system.png",
        1.0,
    ),
    (
        "avg_A",
        "Root LAB A Over Time by System",
        "LAB A value",
        "12_root_lab_A_over_time_by_system.png",
        1.0,
    ),
    (
        "avg_B_lab",
        "Root LAB B Over Time by System",
        "LAB B / yellowness",
        "13_root_lab_B_yellowness_over_time_by_system.png",
        1.0,
    ),
]

BOXPLOTS = [
    (
        "root_length_cm",
        "Root Length Distribution by System",
        "Root length (cm)",
        "14_boxplot_root_length_by_system.png",
        1.0,
    ),
    (
        "root_area_cm2",
        "Root Area Distribution by System",
        "Root area (cm²)",
        "15_boxplot_root_area_by_system.png",
        1.0,
    ),
    (
        "root_mean_width_cm",
        "Root Mean Width Distribution by System",
        "Root mean width (cm)",
        "16_boxplot_root_mean_width_by_system.png",
        1.0,
    ),
    (
        "white_ratio",
        "Root White Ratio Distribution by System",
        "White ratio (%)",
        "17_boxplot_root_white_ratio_by_system.png",
        100.0,
    ),
    (
        "yellow_brown_ratio",
        "Root Yellow-Brown Ratio Distribution by System",
        "Yellow-brown ratio (%)",
        "18_boxplot_root_yellow_brown_ratio_by_system.png",
        100.0,
    ),
    (
        "dark_ratio",
        "Root Dark Ratio Distribution by System",
        "Dark ratio (%)",
        "19_boxplot_root_dark_ratio_by_system.png",
        100.0,
    ),
]


# =====================================================
# 2. Arguments
# =====================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Create root graphs with numeric DAT axis."
    )

    parser.add_argument(
        "root_dir",
        nargs="?",
        default=DEFAULT_ROOT_DIR,
        help="Main roots folder containing all_root_measurements.csv",
    )

    return parser.parse_args()


# =====================================================
# 3. Data helpers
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


def infer_system(row):
    """
    Convert system names to pH labels.
    """
    system = str(row.get("system", "")).strip().lower()
    folder_system = str(row.get("system_by_folder", "")).strip().lower()

    if system in SYSTEM_LABELS:
        return SYSTEM_LABELS[system]

    if folder_system in SYSTEM_LABELS:
        return SYSTEM_LABELS[folder_system]

    joined = f"{system} {folder_system}"

    if "left" in joined:
        return "pH 6"

    if "right" in joined:
        return "pH 8"

    return None


def load_and_prepare(root_dir):
    input_csv = root_dir / "all_root_measurements.csv"

    if not input_csv.exists():
        raise FileNotFoundError(f"CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)

    if "date" not in df.columns:
        raise ValueError("The CSV must contain a column named: date")

    if "system" not in df.columns and "system_by_folder" not in df.columns:
        raise ValueError("The CSV must contain a system column: system or system_by_folder")

    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower() == "ok"].copy()

    df["date_code"] = df["date"].apply(normalize_date)
    df["DAT"] = df["date_code"].map(DATE_TO_DAT)

    df["display_system"] = df.apply(infer_system, axis=1)

    df = df[df["display_system"].isin(["pH 6", "pH 8"])].copy()
    df = df.dropna(subset=["DAT"]).copy()
    df["DAT"] = df["DAT"].astype(int)

    numeric_columns = set()

    for item in TIME_SERIES_GRAPHS + BOXPLOTS:
        numeric_columns.add(item[0])

    numeric_columns.update(["root_length_cm", "root_area_cm2"])

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    sort_cols = [
        c for c in ["DAT", "display_system", "board", "root_code", "root_id"]
        if c in df.columns
    ]

    if sort_cols:
        df = df.sort_values(sort_cols)

    return df


# =====================================================
# 4. Plot helpers
# =====================================================

def save_figure(fig, output_dir, filename):
    output_path = output_dir / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def set_dat_axis(ax):
    """
    Set numeric DAT ticks.

    The plot itself uses numeric DAT values, so spacing between points is real.

    This function forces the X axis to start exactly at DAT 0
    and end exactly at DAT 27.
    """
    dat_ticks = sorted(DATE_TO_DAT.values())

    ax.set_xticks(dat_ticks)
    ax.set_xticklabels([f"DAT {d}" for d in dat_ticks])

    # This removes the automatic left/right padding.
    ax.set_xlim(TRIAL_START_DAT, TRIAL_END_DAT)

    ax.set_xlabel("Days after transplanting (DAT)")


def plot_metric_over_dat(
    df,
    metric,
    title,
    ylabel,
    output_dir,
    filename,
    multiplier=1.0
):
    """
    Plot mean ± SD over numeric DAT.

    Important:
    X axis uses group["DAT"], not date labels.
    Therefore, the graph keeps real time spacing.
    """
    if metric not in df.columns:
        print(f"Skipping {metric}: column not found")
        return

    temp = df[["DAT", "display_system", metric]].dropna(subset=[metric]).copy()

    if temp.empty:
        print(f"Skipping {metric}: no valid data")
        return

    summary = (
        temp
        .groupby(["DAT", "display_system"], as_index=False)
        .agg(
            n=(metric, "count"),
            mean=(metric, "mean"),
            std=(metric, "std"),
        )
        .sort_values(["DAT", "display_system"])
    )

    summary["mean"] = summary["mean"] * multiplier
    summary["std"] = summary["std"].fillna(0) * multiplier

    fig, ax = plt.subplots(figsize=(9, 6))

    for system_name in ["pH 6", "pH 8"]:
        group = summary[summary["display_system"] == system_name].sort_values("DAT")

        if group.empty:
            continue

        ax.errorbar(
            group["DAT"],
            group["mean"],
            yerr=group["std"],
            marker="o",
            linewidth=2,
            capsize=4,
            label=system_name,
        )

    set_dat_axis(ax)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(fig, output_dir, filename)


def plot_boxplot(
    df,
    metric,
    title,
    ylabel,
    output_dir,
    filename,
    multiplier=1.0
):
    """
    Boxplot comparing pH 6 and pH 8 across all DAT values.
    """
    if metric not in df.columns:
        print(f"Skipping boxplot {metric}: column not found")
        return

    data = []
    labels = []

    for system_name in ["pH 6", "pH 8"]:
        values = df.loc[df["display_system"] == system_name, metric].dropna()
        values = values * multiplier

        if len(values) > 0:
            data.append(values)
            labels.append(system_name)

    if not data:
        print(f"Skipping boxplot {metric}: no valid data")
        return

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)

    ax.set_title(title)
    ax.set_xlabel("System")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)

    save_figure(fig, output_dir, filename)


def plot_scatter_length_vs_area(df, output_dir):
    """
    Scatter plot: root length vs root area.
    """
    required = ["root_length_cm", "root_area_cm2", "display_system"]

    for col in required:
        if col not in df.columns:
            print(f"Skipping scatter: missing {col}")
            return

    temp = df[required].dropna().copy()

    if temp.empty:
        print("Skipping scatter: no valid data")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    for system_name in ["pH 6", "pH 8"]:
        group = temp[temp["display_system"] == system_name]

        if group.empty:
            continue

        ax.scatter(
            group["root_length_cm"],
            group["root_area_cm2"],
            alpha=0.75,
            label=system_name,
        )

    ax.set_title("Root Length vs Root Area")
    ax.set_xlabel("Root length (cm)")
    ax.set_ylabel("Root area (cm²)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(fig, output_dir, "20_scatter_root_length_vs_area_by_system.png")


def plot_individual_tracking(
    df,
    metric,
    system_name,
    title,
    ylabel,
    output_dir,
    filename
):
    """
    Plot individual root trajectories over numeric DAT.
    """
    required = ["DAT", "display_system", "root_id", metric]

    for col in required:
        if col not in df.columns:
            print(f"Skipping individual tracking: missing {col}")
            return

    temp = df[
        df["display_system"] == system_name
    ].dropna(subset=["DAT", "root_id", metric]).copy()

    if temp.empty:
        print(f"Skipping individual tracking for {system_name}: no valid data")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for root_id, group in temp.groupby("root_id"):
        group = group.sort_values("DAT")

        ax.plot(
            group["DAT"],
            group[metric],
            marker="o",
            linewidth=1.5,
            alpha=0.8,
            label=root_id,
        )

    set_dat_axis(ax)

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)

    if temp["root_id"].nunique() <= 15:
        ax.legend(fontsize=8, bbox_to_anchor=(1.05, 1), loc="upper left")

    save_figure(fig, output_dir, filename)


# =====================================================
# 5. Main
# =====================================================

def main():
    args = parse_arguments()

    root_dir = Path(args.root_dir).expanduser()
    output_dir = root_dir / "root_graphs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Root folder: {root_dir}")
    print(f"Output folder: {output_dir}")

    df = load_and_prepare(root_dir)

    if df.empty:
        raise ValueError("No valid rows found after filtering.")

    print("DAT values found:", sorted(df["DAT"].unique().tolist()))
    print("Systems found:", sorted(df["display_system"].unique().tolist()))

    cleaned_csv = output_dir / "cleaned_data_used_for_graphs.csv"
    df.to_csv(cleaned_csv, index=False, encoding="utf-8-sig")
    print(f"Cleaned data saved: {cleaned_csv}")

    for metric, title, ylabel, filename, multiplier in TIME_SERIES_GRAPHS:
        plot_metric_over_dat(
            df=df,
            metric=metric,
            title=title,
            ylabel=ylabel,
            output_dir=output_dir,
            filename=filename,
            multiplier=multiplier,
        )

    for metric, title, ylabel, filename, multiplier in BOXPLOTS:
        plot_boxplot(
            df=df,
            metric=metric,
            title=title,
            ylabel=ylabel,
            output_dir=output_dir,
            filename=filename,
            multiplier=multiplier,
        )

    plot_scatter_length_vs_area(df, output_dir)

    plot_individual_tracking(
        df=df,
        metric="root_length_cm",
        system_name="pH 6",
        title="Individual Root Length Tracking - pH 6",
        ylabel="Root length (cm)",
        output_dir=output_dir,
        filename="21_individual_root_length_tracking_pH_6.png",
    )

    plot_individual_tracking(
        df=df,
        metric="root_length_cm",
        system_name="pH 8",
        title="Individual Root Length Tracking - pH 8",
        ylabel="Root length (cm)",
        output_dir=output_dir,
        filename="22_individual_root_length_tracking_pH_8.png",
    )

    plot_individual_tracking(
        df=df,
        metric="root_area_cm2",
        system_name="pH 6",
        title="Individual Root Area Tracking - pH 6",
        ylabel="Root area (cm²)",
        output_dir=output_dir,
        filename="23_individual_root_area_tracking_pH_6.png",
    )

    plot_individual_tracking(
        df=df,
        metric="root_area_cm2",
        system_name="pH 8",
        title="Individual Root Area Tracking - pH 8",
        ylabel="Root area (cm²)",
        output_dir=output_dir,
        filename="24_individual_root_area_tracking_pH_8.png",
    )

    print()
    print("Done.")
    print(f"All graphs saved to: {output_dir}")


# =====================================================
# 6. Run
# =====================================================

if __name__ == "__main__":
    main()