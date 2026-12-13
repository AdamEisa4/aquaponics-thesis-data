#!/usr/bin/env python3
"""
make_leaf_graphs_DAT.py

Create thesis-style leaf graphs using numeric DAT.

Input:
    <leaf_root_dir>/all_leaf_measurements.csv

Output:
    <leaf_root_dir>/leaf_graphs/main_figures
    <leaf_root_dir>/leaf_graphs/supplementary_figures

System definition:
    pH 6 = left
    pH 8 = right

DAT mapping:
    1405 -> DAT 0
    1805 -> DAT 4
    2005 -> DAT 6
    2405 -> DAT 10
    3105 -> DAT 17
    0406 -> DAT 21
    1006 -> DAT 27
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# =====================================================
# Settings
# =====================================================

DEFAULT_LEAF_ROOT_DIR = "/Users/adameisa/Desktop/experiment 1/cutted_exp1"

TRIAL_START_DAT = 0
TRIAL_END_DAT = 27

DAT_TICKS = [0, 4, 6, 10, 17, 21, 27]

SYSTEM_ORDER = ["pH 6", "pH 8"]

MAIN_TIME_SERIES = [
    (
        "leaf_area_cm2",
        "Leaf Area Over Time by System",
        "Leaf area (cm²)",
        "01_leaf_area_over_DAT_by_system.png",
        1.0,
    ),
    (
        "necrosis_pct",
        "Leaf Necrosis Over Time by System",
        "Necrosis (%)",
        "02_leaf_necrosis_over_DAT_by_system.png",
        1.0,
    ),
    (
        "exg_index",
        "ExG Index Over Time by System",
        "ExG index",
        "03_leaf_exg_over_DAT_by_system.png",
        1.0,
    ),
    (
        "vari",
        "VARI Over Time by System",
        "VARI",
        "04_leaf_vari_over_DAT_by_system.png",
        1.0,
    ),
    (
        "lab_L",
        "Leaf Brightness LAB L Over Time by System",
        "LAB L brightness",
        "05_leaf_lab_L_over_DAT_by_system.png",
        1.0,
    ),
]

SUPPLEMENTARY_TIME_SERIES = [
    (
        "solidity",
        "Leaf Solidity Over Time by System",
        "Solidity",
        "S01_leaf_solidity_over_DAT_by_system.png",
        1.0,
    ),
    (
        "R_mean",
        "Mean Red Channel Over Time by System",
        "Mean R value",
        "S02_leaf_R_mean_over_DAT_by_system.png",
        1.0,
    ),
    (
        "G_mean",
        "Mean Green Channel Over Time by System",
        "Mean G value",
        "S03_leaf_G_mean_over_DAT_by_system.png",
        1.0,
    ),
    (
        "B_mean",
        "Mean Blue Channel Over Time by System",
        "Mean B value",
        "S04_leaf_B_mean_over_DAT_by_system.png",
        1.0,
    ),
    (
        "H_mean",
        "Mean Hue Over Time by System",
        "Mean H value",
        "S05_leaf_H_mean_over_DAT_by_system.png",
        1.0,
    ),
    (
        "S_mean",
        "Mean Saturation Over Time by System",
        "Mean S value",
        "S06_leaf_S_mean_over_DAT_by_system.png",
        1.0,
    ),
    (
        "V_mean",
        "Mean Brightness HSV V Over Time by System",
        "Mean V value",
        "S07_leaf_V_mean_over_DAT_by_system.png",
        1.0,
    ),
    (
        "lab_a",
        "Leaf LAB a Over Time by System",
        "LAB a value",
        "S08_leaf_lab_a_over_DAT_by_system.png",
        1.0,
    ),
    (
        "lab_b",
        "Leaf LAB b Over Time by System",
        "LAB b value",
        "S09_leaf_lab_b_over_DAT_by_system.png",
        1.0,
    ),
]

MAIN_BOXPLOTS_FINAL_DAT = [
    (
        "leaf_area_cm2",
        "Final Leaf Area Distribution by System",
        "Leaf area (cm²)",
        "06_boxplot_final_DAT_leaf_area_by_system.png",
        1.0,
    ),
    (
        "necrosis_pct",
        "Final Leaf Necrosis Distribution by System",
        "Necrosis (%)",
        "07_boxplot_final_DAT_leaf_necrosis_by_system.png",
        1.0,
    ),
    (
        "exg_index",
        "Final ExG Distribution by System",
        "ExG index",
        "08_boxplot_final_DAT_leaf_exg_by_system.png",
        1.0,
    ),
]

SUPPLEMENTARY_BOXPLOTS_ALL_DATA = [
    (
        "leaf_area_cm2",
        "Leaf Area Distribution by System",
        "Leaf area (cm²)",
        "S10_boxplot_all_leaf_area_by_system.png",
        1.0,
    ),
    (
        "solidity",
        "Leaf Solidity Distribution by System",
        "Solidity",
        "S11_boxplot_all_leaf_solidity_by_system.png",
        1.0,
    ),
    (
        "necrosis_pct",
        "Leaf Necrosis Distribution by System",
        "Necrosis (%)",
        "S12_boxplot_all_leaf_necrosis_by_system.png",
        1.0,
    ),
    (
        "exg_index",
        "ExG Distribution by System",
        "ExG index",
        "S13_boxplot_all_leaf_exg_by_system.png",
        1.0,
    ),
    (
        "vari",
        "VARI Distribution by System",
        "VARI",
        "S14_boxplot_all_leaf_vari_by_system.png",
        1.0,
    ),
    (
        "lab_L",
        "LAB L Distribution by System",
        "LAB L brightness",
        "S15_boxplot_all_leaf_lab_L_by_system.png",
        1.0,
    ),
    (
        "lab_a",
        "LAB a Distribution by System",
        "LAB a value",
        "S16_boxplot_all_leaf_lab_a_by_system.png",
        1.0,
    ),
    (
        "lab_b",
        "LAB b Distribution by System",
        "LAB b value",
        "S17_boxplot_all_leaf_lab_b_by_system.png",
        1.0,
    ),
]


# =====================================================
# Arguments
# =====================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Create thesis-style leaf graphs using DAT."
    )

    parser.add_argument(
        "leaf_root_dir",
        nargs="?",
        default=DEFAULT_LEAF_ROOT_DIR,
        help="Main leaf experiment folder containing all_leaf_measurements.csv",
    )

    return parser.parse_args()


# =====================================================
# Data preparation
# =====================================================

def load_and_prepare(leaf_root_dir):
    input_csv = leaf_root_dir / "all_leaf_measurements.csv"

    if not input_csv.exists():
        raise FileNotFoundError(f"CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)

    required_cols = ["DAT", "system"]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df["DAT"] = pd.to_numeric(df["DAT"], errors="coerce")
    df = df.dropna(subset=["DAT"]).copy()
    df["DAT"] = df["DAT"].astype(int)

    df["system"] = df["system"].astype(str).str.strip()
    df = df[df["system"].isin(SYSTEM_ORDER)].copy()

    numeric_cols = set()

    for item in (
        MAIN_TIME_SERIES
        + SUPPLEMENTARY_TIME_SERIES
        + MAIN_BOXPLOTS_FINAL_DAT
        + SUPPLEMENTARY_BOXPLOTS_ALL_DATA
    ):
        numeric_cols.add(item[0])

    numeric_cols.update([
        "plant_id",
        "scale_used",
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
    ])

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    sort_cols = [
        c for c in ["DAT", "system", "date_code", "image_name", "plant_id"]
        if c in df.columns
    ]

    if sort_cols:
        df = df.sort_values(sort_cols)

    return df


# =====================================================
# Plot helpers
# =====================================================

def save_figure(fig, output_dir, filename):
    output_path = output_dir / filename
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def set_dat_axis(ax):
    ax.set_xticks(DAT_TICKS)
    ax.set_xticklabels([f"DAT {d}" for d in DAT_TICKS])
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
    if metric not in df.columns:
        print(f"Skipping {metric}: column not found")
        return

    temp = df[["DAT", "system", metric]].dropna(subset=[metric]).copy()

    if temp.empty:
        print(f"Skipping {metric}: no valid data")
        return

    summary = (
        temp
        .groupby(["DAT", "system"], as_index=False)
        .agg(
            n=(metric, "count"),
            mean=(metric, "mean"),
            std=(metric, "std"),
        )
        .sort_values(["DAT", "system"])
    )

    summary["mean"] = summary["mean"] * multiplier
    summary["std"] = summary["std"].fillna(0) * multiplier

    fig, ax = plt.subplots(figsize=(9, 6))

    for system_name in SYSTEM_ORDER:
        group = summary[summary["system"] == system_name].sort_values("DAT")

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
    if metric not in df.columns:
        print(f"Skipping boxplot {metric}: column not found")
        return

    data = []
    labels = []

    for system_name in SYSTEM_ORDER:
        values = df.loc[df["system"] == system_name, metric].dropna()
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


def plot_scatter(
    df,
    x_col,
    y_col,
    title,
    xlabel,
    ylabel,
    output_dir,
    filename
):
    required = [x_col, y_col, "system"]

    for col in required:
        if col not in df.columns:
            print(f"Skipping scatter: missing {col}")
            return

    temp = df[required].dropna().copy()

    if temp.empty:
        print(f"Skipping scatter {x_col} vs {y_col}: no valid data")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    for system_name in SYSTEM_ORDER:
        group = temp[temp["system"] == system_name]

        if group.empty:
            continue

        ax.scatter(
            group[x_col],
            group[y_col],
            alpha=0.75,
            label=system_name,
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(fig, output_dir, filename)


def save_summary_table_for_figures(df, output_dir):
    """
    Save mean, SD and n for the main figure metrics.
    This makes writing figure descriptions easier.
    """
    metrics = [item[0] for item in MAIN_TIME_SERIES]

    existing_metrics = [m for m in metrics if m in df.columns]

    rows = []

    for metric in existing_metrics:
        temp = df[["DAT", "system", metric]].dropna(subset=[metric]).copy()

        summary = (
            temp
            .groupby(["DAT", "system"], as_index=False)
            .agg(
                n=(metric, "count"),
                mean=(metric, "mean"),
                std=(metric, "std"),
                median=(metric, "median"),
                min=(metric, "min"),
                max=(metric, "max"),
            )
        )

        summary.insert(0, "metric", metric)
        rows.append(summary)

    if rows:
        out = pd.concat(rows, ignore_index=True)
        out_path = output_dir / "main_figures_summary_values.csv"
        out.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"Saved: {out_path}")


# =====================================================
# Main
# =====================================================

def main():
    args = parse_arguments()

    leaf_root_dir = Path(args.leaf_root_dir).expanduser()

    output_root = leaf_root_dir / "leaf_graphs"
    main_dir = output_root / "main_figures"
    supplementary_dir = output_root / "supplementary_figures"

    main_dir.mkdir(parents=True, exist_ok=True)
    supplementary_dir.mkdir(parents=True, exist_ok=True)

    print(f"Leaf folder: {leaf_root_dir}")
    print(f"Main figures folder: {main_dir}")
    print(f"Supplementary figures folder: {supplementary_dir}")

    df = load_and_prepare(leaf_root_dir)

    if df.empty:
        raise ValueError("No valid rows found after filtering.")

    print("DAT values found:", sorted(df["DAT"].unique().tolist()))
    print("Systems found:", sorted(df["system"].unique().tolist()))
    print("Total rows:", len(df))

    cleaned_csv = output_root / "cleaned_data_used_for_leaf_graphs.csv"
    df.to_csv(cleaned_csv, index=False, encoding="utf-8-sig")
    print(f"Cleaned data saved: {cleaned_csv}")

    # ----------------------------
    # Main figures
    # ----------------------------
    for metric, title, ylabel, filename, multiplier in MAIN_TIME_SERIES:
        plot_metric_over_dat(
            df=df,
            metric=metric,
            title=title,
            ylabel=ylabel,
            output_dir=main_dir,
            filename=filename,
            multiplier=multiplier,
        )

    final_dat = df[df["DAT"] == TRIAL_END_DAT].copy()

    for metric, title, ylabel, filename, multiplier in MAIN_BOXPLOTS_FINAL_DAT:
        plot_boxplot(
            df=final_dat,
            metric=metric,
            title=title,
            ylabel=ylabel,
            output_dir=main_dir,
            filename=filename,
            multiplier=multiplier,
        )

    plot_scatter(
        df=df,
        x_col="exg_index",
        y_col="leaf_area_cm2",
        title="ExG Index vs Leaf Area",
        xlabel="ExG index",
        ylabel="Leaf area (cm²)",
        output_dir=main_dir,
        filename="09_scatter_exg_vs_leaf_area_by_system.png",
    )

    plot_scatter(
        df=df,
        x_col="leaf_area_cm2",
        y_col="necrosis_pct",
        title="Leaf Area vs Necrosis",
        xlabel="Leaf area (cm²)",
        ylabel="Necrosis (%)",
        output_dir=main_dir,
        filename="10_scatter_leaf_area_vs_necrosis_by_system.png",
    )

    save_summary_table_for_figures(df, main_dir)

    # ----------------------------
    # Supplementary figures
    # ----------------------------
    for metric, title, ylabel, filename, multiplier in SUPPLEMENTARY_TIME_SERIES:
        plot_metric_over_dat(
            df=df,
            metric=metric,
            title=title,
            ylabel=ylabel,
            output_dir=supplementary_dir,
            filename=filename,
            multiplier=multiplier,
        )

    for metric, title, ylabel, filename, multiplier in SUPPLEMENTARY_BOXPLOTS_ALL_DATA:
        plot_boxplot(
            df=df,
            metric=metric,
            title=title,
            ylabel=ylabel,
            output_dir=supplementary_dir,
            filename=filename,
            multiplier=multiplier,
        )

    print()
    print("Done.")
    print(f"All leaf graphs saved to: {output_root}")


if __name__ == "__main__":
    main()