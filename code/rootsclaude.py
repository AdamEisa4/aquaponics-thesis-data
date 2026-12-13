#!/usr/bin/env python3
"""
Root Graphs Generator - DAT version
===================================

This script creates graphs from the root image analysis results.

Input:
------
<root_dir>/all_root_measurements.csv

Output:
-------
<root_dir>/root_graphs/

Time axis:
----------
All graphs are shown by DAT = Days After Transplanting.
Trial start date: 14 May 2026 = DAT 0
Trial end date:   10 June 2026 = DAT 27

How to run:
-----------
cd /Users/adameisa/Desktop/PythonProject4

/Users/adameisa/Desktop/PythonProject4/.venv/bin/python \
  /Users/adameisa/Desktop/PythonProject4/make_root_graphs_DAT.py \
  "/Users/adameisa/Desktop/experiment 1/roots"
"""

import argparse
from pathlib import Path
from datetime import date
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# 1. Settings
# =====================================================

DEFAULT_ROOT_DIR = "/Users/adameisa/Desktop/experiment 1/roots"

TRIAL_START_DATE = date(2026, 5, 14)  # DAT 0

SYSTEM_LABELS = {
    "left_system": "pH 6",
    "right_system": "pH 8",
    "leftsystem_folder": "pH 6",
    "rightsystem_folder": "pH 8",
}

METRICS_NEEDED = [
    "root_length_cm",
    "root_area_cm2",
    "root_mean_width_cm",
    "root_max_width_cm",
    "root_median_width_cm",
    "root_hull_area_cm2",
    "root_solidity",
    "root_width_to_length_ratio",
    "white_ratio",
    "yellow_brown_ratio",
    "dark_ratio",
    "avg_L",
    "avg_A",
    "avg_B_lab",
    "brightness_index_lab_L",
    "brightness_index_hsv_V",
    "yellowness_index_lab_B",
    "redness_browning_index_lab_A",
]


# =====================================================
# 2. Arguments
# =====================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Create root graphs from all_root_measurements.csv using DAT axis."
    )

    parser.add_argument(
        "root_dir",
        nargs="?",
        default=DEFAULT_ROOT_DIR,
        help="Main roots folder containing all_root_measurements.csv"
    )

    return parser.parse_args()


# =====================================================
# 3. Helper functions
# =====================================================

def normalize_date(value):
    """
    Fix dates that Excel may convert:
    0406 -> 406
    406  -> 0406
    406.0 -> 0406
    """
    if pd.isna(value):
        return "unknown"

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    if value.isdigit():
        value = value.zfill(4)

    return value


def date_code_to_dat(date_code):
    """
    Convert date folder code to DAT.

    Example:
    1405 -> 14/05/2026 -> DAT 0
    0406 -> 04/06/2026 -> DAT 21
    """
    date_code = normalize_date(date_code)

    if not date_code.isdigit() or len(date_code) != 4:
        return None

    day = int(date_code[:2])
    month = int(date_code[2:])

    try:
        current_date = date(2026, month, day)
    except ValueError:
        return None

    return (current_date - TRIAL_START_DATE).days


def dat_label(dat):
    if pd.isna(dat):
        return "unknown"
    return f"DAT {int(dat)}"


def prepare_dataframe(df):
    """
    Clean dataframe:
    - keep only valid detections
    - normalize dates
    - calculate DAT
    - map systems to pH 6 / pH 8
    """
    df = df.copy()

    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()

    df["date"] = df["date"].apply(normalize_date)
    df["DAT"] = df["date"].apply(date_code_to_dat)
    df["DAT_label"] = df["DAT"].apply(dat_label)

    df["display_system"] = df["system"].map(SYSTEM_LABELS)
    df = df[df["display_system"].isin(["pH 6", "pH 8"])].copy()

    df = df.dropna(subset=["DAT"])
    df["DAT"] = df["DAT"].astype(int)

    df = df.sort_values(["DAT", "display_system", "board", "root_code"])

    return df


def ensure_numeric(df, columns):
    df = df.copy()

    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def save_figure(fig, output_dir, filename):
    output_path = output_dir / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# =====================================================
# 4. Graph functions
# =====================================================

def plot_metric_over_time(df, metric, title, ylabel, output_dir, filename, multiplier=1.0):
    """
    Plot mean ± SD over DAT for pH 6 and pH 8.
    """
    if metric not in df.columns:
        print(f"Skipping {metric}: column not found.")
        return

    temp = df[["date", "DAT", "DAT_label", "display_system", metric]].copy()
    temp = temp.dropna(subset=[metric])

    if temp.empty:
        print(f"Skipping {metric}: no valid data.")
        return

    summary = (
        temp
        .groupby(["date", "DAT", "DAT_label", "display_system"], dropna=False)
        .agg(
            n=(metric, "count"),
            mean=(metric, "mean"),
            std=(metric, "std")
        )
        .reset_index()
        .sort_values(["DAT", "display_system"])
    )

    summary["mean"] = summary["mean"] * multiplier
    summary["std"] = summary["std"].fillna(0) * multiplier

    fig, ax = plt.subplots(figsize=(9, 6))

    for system_name, group in summary.groupby("display_system"):
        group = group.sort_values("DAT")

        ax.errorbar(
            group["DAT"],
            group["mean"],
            yerr=group["std"],
            marker="o",
            capsize=4,
            linewidth=2,
            label=system_name
        )

    all_dat = sorted(summary["DAT"].dropna().unique())
    ax.set_xticks(all_dat)
    ax.set_xticklabels([f"DAT {int(x)}" for x in all_dat], rotation=0)

    ax.set_title(title)
    ax.set_xlabel("Days after transplanting (DAT)")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(fig, output_dir, filename)


def plot_boxplot_by_system(df, metric, title, ylabel, output_dir, filename, multiplier=1.0):
    """
    Boxplot comparing pH 6 and pH 8 across all DAT values.
    """
    if metric not in df.columns:
        print(f"Skipping boxplot {metric}: column not found.")
        return

    temp = df[["display_system", metric]].copy()
    temp = temp.dropna(subset=[metric])

    if temp.empty:
        print(f"Skipping boxplot {metric}: no valid data.")
        return

    systems = ["pH 6", "pH 8"]
    data = []

    for system_name in systems:
        values = temp[temp["display_system"] == system_name][metric].dropna() * multiplier
        data.append(values)

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.boxplot(data, tick_labels=systems, showmeans=True)

    ax.set_title(title)
    ax.set_xlabel("System")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)

    save_figure(fig, output_dir, filename)


def plot_scatter_length_vs_area(df, output_dir):
    """
    Scatter plot: root length vs root area.
    """
    required_cols = ["root_length_cm", "root_area_cm2", "display_system"]

    for col in required_cols:
        if col not in df.columns:
            print(f"Skipping scatter: missing {col}")
            return

    temp = df[required_cols].dropna()

    if temp.empty:
        print("Skipping scatter: no valid data.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    for system_name, group in temp.groupby("display_system"):
        ax.scatter(
            group["root_length_cm"],
            group["root_area_cm2"],
            label=system_name,
            alpha=0.75
        )

    ax.set_title("Root Length vs Root Area")
    ax.set_xlabel("Root length (cm)")
    ax.set_ylabel("Root area (cm²)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(
        fig,
        output_dir,
        "20_scatter_root_length_vs_area_by_system.png"
    )


def plot_individual_tracking(df, metric, system_name, title, ylabel, output_dir, filename):
    """
    Plot individual root trajectories over DAT for one system.
    """
    required_cols = ["root_id", "DAT", "display_system", metric]

    for col in required_cols:
        if col not in df.columns:
            print(f"Skipping individual tracking: missing {col}")
            return

    temp = df[df["display_system"] == system_name].copy()
    temp = temp.dropna(subset=[metric, "root_id", "DAT"])

    if temp.empty:
        print(f"Skipping individual tracking for {system_name}: no valid data.")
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
            label=root_id
        )

    all_dat = sorted(temp["DAT"].dropna().unique())
    ax.set_xticks(all_dat)
    ax.set_xticklabels([f"DAT {int(x)}" for x in all_dat], rotation=0)

    ax.set_title(title)
    ax.set_xlabel("Days after transplanting (DAT)")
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

    root_dir = Path(args.root_dir)

    if not root_dir.exists():
        raise NotADirectoryError(f"Root folder not found: {root_dir}")

    input_csv = root_dir / "all_root_measurements.csv"

    if not input_csv.exists():
        raise FileNotFoundError(f"CSV not found: {input_csv}")

    output_dir = root_dir / "root_graphs"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading: {input_csv}")
    print(f"Graphs will be saved to: {output_dir}")

    df = pd.read_csv(input_csv)

    df = prepare_dataframe(df)
    df = ensure_numeric(df, METRICS_NEEDED)

    if df.empty:
        raise ValueError("No valid rows after filtering. Check status/system/date columns.")

    cleaned_csv = output_dir / "cleaned_data_used_for_graphs.csv"
    df.to_csv(cleaned_csv, index=False, encoding="utf-8-sig")
    print(f"Cleaned graph data saved to: {cleaned_csv}")

    # =====================================================
    # 5.1 Size graphs
    # =====================================================

    plot_metric_over_time(
        df,
        metric="root_length_cm",
        title="Root Length Over Time by System",
        ylabel="Root length (cm)",
        output_dir=output_dir,
        filename="01_root_length_over_time_by_system.png"
    )

    plot_metric_over_time(
        df,
        metric="root_area_cm2",
        title="Root Area Over Time by System",
        ylabel="Root area (cm²)",
        output_dir=output_dir,
        filename="02_root_area_over_time_by_system.png"
    )

    plot_metric_over_time(
        df,
        metric="root_mean_width_cm",
        title="Root Mean Width Over Time by System",
        ylabel="Root mean width (cm)",
        output_dir=output_dir,
        filename="03_root_mean_width_over_time_by_system.png"
    )

    plot_metric_over_time(
        df,
        metric="root_max_width_cm",
        title="Root Max Width Over Time by System",
        ylabel="Root max width (cm)",
        output_dir=output_dir,
        filename="04_root_max_width_over_time_by_system.png"
    )

    # =====================================================
    # 5.2 Structure graphs
    # =====================================================

    plot_metric_over_time(
        df,
        metric="root_solidity",
        title="Root Solidity Over Time by System",
        ylabel="Root solidity",
        output_dir=output_dir,
        filename="05_root_solidity_over_time_by_system.png"
    )

    plot_metric_over_time(
        df,
        metric="root_width_to_length_ratio",
        title="Root Width-to-Length Ratio Over Time by System",
        ylabel="Width-to-length ratio",
        output_dir=output_dir,
        filename="06_root_width_to_length_ratio_over_time_by_system.png"
    )

    plot_metric_over_time(
        df,
        metric="root_hull_area_cm2",
        title="Root Hull Area Over Time by System",
        ylabel="Root hull area (cm²)",
        output_dir=output_dir,
        filename="07_root_hull_area_over_time_by_system.png"
    )

    # =====================================================
    # 5.3 Color graphs
    # =====================================================

    plot_metric_over_time(
        df,
        metric="white_ratio",
        title="Root White Ratio Over Time by System",
        ylabel="White ratio (%)",
        output_dir=output_dir,
        filename="08_root_white_ratio_over_time_by_system.png",
        multiplier=100.0
    )

    plot_metric_over_time(
        df,
        metric="yellow_brown_ratio",
        title="Root Yellow-Brown Ratio Over Time by System",
        ylabel="Yellow-brown ratio (%)",
        output_dir=output_dir,
        filename="09_root_yellow_brown_ratio_over_time_by_system.png",
        multiplier=100.0
    )

    plot_metric_over_time(
        df,
        metric="dark_ratio",
        title="Root Dark Ratio Over Time by System",
        ylabel="Dark ratio (%)",
        output_dir=output_dir,
        filename="10_root_dark_ratio_over_time_by_system.png",
        multiplier=100.0
    )

    plot_metric_over_time(
        df,
        metric="avg_L",
        title="Root Brightness LAB L Over Time by System",
        ylabel="LAB L brightness",
        output_dir=output_dir,
        filename="11_root_brightness_lab_L_over_time_by_system.png"
    )

    plot_metric_over_time(
        df,
        metric="avg_A",
        title="Root LAB A Over Time by System",
        ylabel="LAB A value",
        output_dir=output_dir,
        filename="12_root_lab_A_over_time_by_system.png"
    )

    plot_metric_over_time(
        df,
        metric="avg_B_lab",
        title="Root LAB B Over Time by System",
        ylabel="LAB B / yellowness",
        output_dir=output_dir,
        filename="13_root_lab_B_yellowness_over_time_by_system.png"
    )

    # =====================================================
    # 5.4 Boxplots
    # =====================================================

    plot_boxplot_by_system(
        df,
        metric="root_length_cm",
        title="Root Length Distribution by System",
        ylabel="Root length (cm)",
        output_dir=output_dir,
        filename="14_boxplot_root_length_by_system.png"
    )

    plot_boxplot_by_system(
        df,
        metric="root_area_cm2",
        title="Root Area Distribution by System",
        ylabel="Root area (cm²)",
        output_dir=output_dir,
        filename="15_boxplot_root_area_by_system.png"
    )

    plot_boxplot_by_system(
        df,
        metric="root_mean_width_cm",
        title="Root Mean Width Distribution by System",
        ylabel="Root mean width (cm)",
        output_dir=output_dir,
        filename="16_boxplot_root_mean_width_by_system.png"
    )

    plot_boxplot_by_system(
        df,
        metric="white_ratio",
        title="Root White Ratio Distribution by System",
        ylabel="White ratio (%)",
        output_dir=output_dir,
        filename="17_boxplot_root_white_ratio_by_system.png",
        multiplier=100.0
    )

    plot_boxplot_by_system(
        df,
        metric="yellow_brown_ratio",
        title="Root Yellow-Brown Ratio Distribution by System",
        ylabel="Yellow-brown ratio (%)",
        output_dir=output_dir,
        filename="18_boxplot_root_yellow_brown_ratio_by_system.png",
        multiplier=100.0
    )

    plot_boxplot_by_system(
        df,
        metric="dark_ratio",
        title="Root Dark Ratio Distribution by System",
        ylabel="Dark ratio (%)",
        output_dir=output_dir,
        filename="19_boxplot_root_dark_ratio_by_system.png",
        multiplier=100.0
    )

    # =====================================================
    # 5.5 Scatter plot
    # =====================================================

    plot_scatter_length_vs_area(df, output_dir)

    # =====================================================
    # 5.6 Individual tracking
    # =====================================================

    plot_individual_tracking(
        df,
        metric="root_length_cm",
        system_name="pH 6",
        title="Individual Root Length Tracking - pH 6",
        ylabel="Root length (cm)",
        output_dir=output_dir,
        filename="21_individual_root_length_tracking_pH_6.png"
    )

    plot_individual_tracking(
        df,
        metric="root_length_cm",
        system_name="pH 8",
        title="Individual Root Length Tracking - pH 8",
        ylabel="Root length (cm)",
        output_dir=output_dir,
        filename="22_individual_root_length_tracking_pH_8.png"
    )

    plot_individual_tracking(
        df,
        metric="root_area_cm2",
        system_name="pH 6",
        title="Individual Root Area Tracking - pH 6",
        ylabel="Root area (cm²)",
        output_dir=output_dir,
        filename="23_individual_root_area_tracking_pH_6.png"
    )

    plot_individual_tracking(
        df,
        metric="root_area_cm2",
        system_name="pH 8",
        title="Individual Root Area Tracking - pH 8",
        ylabel="Root area (cm²)",
        output_dir=output_dir,
        filename="24_individual_root_area_tracking_pH_8.png"
    )

    print("\nDone!")
    print(f"All graphs saved to: {output_dir}")


# =====================================================
# 6. Run
# =====================================================

if __name__ == "__main__":
    main()