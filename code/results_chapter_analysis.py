"""
Results Chapter Analysis
=========================

Builds the figures and statistical tables for the thesis Results chapter,
combining the existing measurements (all_root_measurements.csv, produced by
tryingrootscode.py) with the new structural/color metrics
(additional_root_metrics.csv, produced by root_additional_metrics.py).

Does not modify either source pipeline. Reuses statistical helper functions
from make_root_statistics_report_DAT.py (safely importable: it only executes
via `if __name__ == "__main__"`), including normalize_date(), which already
handles the "0406 vs 406" Excel leading-zero issue found earlier.

Structural metrics (root_solidity, convex_hull_area_cm2) use the NEW
implementation from additional_root_metrics.csv throughout -- the old
root_solidity/root_hull_area_cm2 columns in all_root_measurements.csv come
from now-deleted code and use a different definition (see the metrics
documentation for details), so they are intentionally not used here.

Output: <root_dir>/results_chapter_outputs/
    figures/*.png
    stat_tables/*.csv
"""

import os
import sys
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_root_statistics_report_DAT import (
    normalize_date, date_code_to_dat, TRIAL_START_DATE,
    safe_mean, safe_std, standard_error, ci95,
    cohen_d, welch_ttest, mann_whitney_test, interpret_p_value,
)

import statsmodels.api as sm
import statsmodels.formula.api as smf

ROOT_DIR = "/Users/adameisa/Desktop/experiment 1/roots"
OLD_CSV = os.path.join(ROOT_DIR, "all_root_measurements.csv")
NEW_CSV = os.path.join(ROOT_DIR, "additional_root_metrics_outputs", "additional_root_metrics.csv")
OUT_DIR = os.path.join(ROOT_DIR, "results_chapter_outputs")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TABLE_DIR = os.path.join(OUT_DIR, "stat_tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

SYSTEM_LABELS = {"left_system": "pH 6", "right_system": "pH 8"}
SYSTEM_COLORS = {"pH 6": "#2E74B5", "pH 8": "#C0392B"}

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


# =====================================================
# 1. Load + merge
# =====================================================

def load_merged():
    old = pd.read_csv(OLD_CSV)
    new = pd.read_csv(NEW_CSV)

    old = old[old["status"] == "ok"].copy()
    new = new[new["status"] == "ok"].copy()

    old["date"] = old["date"].apply(normalize_date)
    new["date"] = new["date"].apply(normalize_date)

    new_cols = [
        "image_path", "root_solidity", "convex_hull_area_cm2",
        "total_root_network_length_cm", "root_length_density_per_cm",
        "browning_index_median", "browning_index_mean", "browning_index_iqr",
    ]
    merged = pd.merge(old, new[new_cols], on="image_path", how="inner", suffixes=("", "_new"))

    merged["DAT"] = merged["date"].apply(date_code_to_dat)
    merged = merged.dropna(subset=["DAT"]).copy()
    merged["DAT"] = merged["DAT"].astype(int)

    merged["display_system"] = merged["system"].map(SYSTEM_LABELS)
    merged = merged[merged["display_system"].isin(["pH 6", "pH 8"])].copy()

    numeric_cols = [
        "root_length_cm", "root_area_cm2", "root_mean_width_cm", "root_max_width_cm",
        "root_width_to_length_ratio", "white_ratio", "yellow_brown_ratio", "dark_ratio",
        "avg_L", "avg_A", "avg_B_lab",
        "root_solidity", "convex_hull_area_cm2", "total_root_network_length_cm",
        "root_length_density_per_cm", "browning_index_median", "browning_index_iqr",
    ]
    for c in numeric_cols:
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors="coerce")

    return merged.sort_values(["DAT", "display_system", "board", "root_code"])


# =====================================================
# 2. Time-course figure helper
# =====================================================

def plot_timecourse(df, metrics, labels, filename, title, ncols=2, figsize_per=(5, 3.6)):
    n = len(metrics)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows))
    axes = np.atleast_1d(axes).flatten()

    for i, metric in enumerate(metrics):
        ax = axes[i]
        for system in ["pH 6", "pH 8"]:
            sub = df[df["display_system"] == system]
            grp = sub.groupby("DAT")[metric].agg(["mean", "std", "count"]).reset_index()
            grp["se"] = grp["std"] / grp["count"].clip(lower=1).pow(0.5)
            ax.plot(grp["DAT"], grp["mean"], marker="o", color=SYSTEM_COLORS[system],
                     label=system, linewidth=2)
            ax.fill_between(grp["DAT"], grp["mean"] - grp["se"], grp["mean"] + grp["se"],
                             color=SYSTEM_COLORS[system], alpha=0.18)
        ax.set_xlabel("DAT (Days After Transplanting)")
        ax.set_ylabel(labels.get(metric, metric))
        ax.set_title(labels.get(metric, metric), fontsize=11)
        ax.legend(fontsize=9, frameon=False)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, filename)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved figure:", path)
    return path


# =====================================================
# 3. PCA (manual, numpy-only) + correlation heatmap
# =====================================================

def run_pca(df, metrics):
    sub = df[metrics + ["display_system", "DAT"]].dropna()
    X = sub[metrics].values.astype(float)
    Xz = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)

    cov = np.cov(Xz, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    scores = Xz @ eigvecs
    explained = eigvals / eigvals.sum()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for system in ["pH 6", "pH 8"]:
        mask = sub["display_system"].values == system
        axes[0].scatter(scores[mask, 0], scores[mask, 1], s=28, alpha=0.7,
                         color=SYSTEM_COLORS[system], label=system, edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel(f"PC1 ({explained[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
    axes[0].set_title("PCA colored by treatment (system)")
    axes[0].legend(frameon=False)

    sc = axes[1].scatter(scores[:, 0], scores[:, 1], s=28, alpha=0.8, c=sub["DAT"].values, cmap="viridis")
    axes[1].set_xlabel(f"PC1 ({explained[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
    axes[1].set_title("PCA colored by time (DAT)")
    plt.colorbar(sc, ax=axes[1], label="DAT")

    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig_pca.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved figure:", path)

    loadings = pd.DataFrame(eigvecs[:, :3], index=metrics, columns=["PC1", "PC2", "PC3"])
    loadings["explained_var_pct"] = [explained[0] * 100, explained[1] * 100, explained[2] * 100] + [np.nan] * (len(metrics) - 3) if len(metrics) > 3 else None
    loadings.to_csv(os.path.join(TABLE_DIR, "pca_loadings.csv"))
    print("n used in PCA:", len(sub))
    return path, loadings, explained


def correlation_heatmap(df, metrics, labels):
    corr = df[metrics].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([labels.get(m, m) for m in metrics], rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([labels.get(m, m) for m in metrics], fontsize=9)
    for i in range(len(metrics)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center",
                     fontsize=7, color="white" if abs(corr.values[i, j]) > 0.6 else "black")
    plt.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title("Correlation between all metrics (pooled)")
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "fig_correlation_heatmap.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved figure:", path)
    corr.to_csv(os.path.join(TABLE_DIR, "correlation_matrix.csv"))
    return path, corr


# =====================================================
# 4. Statistical tables: per-DAT tests + effect size
# =====================================================

def per_dat_tests(df, metrics, labels):
    rows = []
    for metric in metrics:
        for dat in sorted(df["DAT"].unique()):
            sub = df[df["DAT"] == dat]
            g6 = sub[sub["display_system"] == "pH 6"][metric].dropna()
            g8 = sub[sub["display_system"] == "pH 8"][metric].dropna()
            if len(g6) < 2 or len(g8) < 2:
                continue
            t_stat, t_p = welch_ttest(g6, g8)
            u_stat, u_p = mann_whitney_test(g6, g8)
            d = cohen_d(g6, g8)
            rows.append({
                "metric": metric,
                "metric_label": labels.get(metric, metric),
                "DAT": dat,
                "n_pH6": len(g6), "n_pH8": len(g8),
                "mean_pH6": safe_mean(g6), "mean_pH8": safe_mean(g8),
                "se_pH6": standard_error(g6), "se_pH8": standard_error(g8),
                "welch_t": t_stat, "welch_p": t_p, "welch_sig": interpret_p_value(t_p),
                "mannwhitney_u": u_stat, "mannwhitney_p": u_p,
                "cohen_d": d,
            })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TABLE_DIR, "per_dat_tests.csv"), index=False, encoding="utf-8-sig")
    print("saved table: per_dat_tests.csv", len(out), "rows")
    return out


def mixed_effects_tests(df, metrics, labels):
    rows = []
    for metric in metrics:
        sub = df[["board", "DAT", "display_system", metric]].dropna().copy()
        if sub["board"].nunique() < 2 or len(sub) < 10:
            continue
        sub["system_bin"] = (sub["display_system"] == "pH 8").astype(int)
        sub["DAT_c"] = sub["DAT"] - sub["DAT"].mean()
        try:
            model = smf.mixedlm(f"{metric} ~ system_bin * DAT_c", sub, groups=sub["board"])
            fit = model.fit(reml=True)
            rows.append({
                "metric": metric,
                "metric_label": labels.get(metric, metric),
                "n_obs": len(sub),
                "n_boards": sub["board"].nunique(),
                "system_coef": fit.params.get("system_bin", np.nan),
                "system_p": fit.pvalues.get("system_bin", np.nan),
                "DAT_coef": fit.params.get("DAT_c", np.nan),
                "DAT_p": fit.pvalues.get("DAT_c", np.nan),
                "interaction_coef": fit.params.get("system_bin:DAT_c", np.nan),
                "interaction_p": fit.pvalues.get("system_bin:DAT_c", np.nan),
            })
        except Exception as e:
            print(f"mixed model failed for {metric}: {e}")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TABLE_DIR, "mixed_effects_tests.csv"), index=False, encoding="utf-8-sig")
    print("saved table: mixed_effects_tests.csv", len(out), "rows")
    return out


def descriptive_overall(df, metrics, labels):
    rows = []
    for metric in metrics:
        for system in ["pH 6", "pH 8"]:
            vals = df[df["display_system"] == system][metric].dropna()
            rows.append({
                "metric": metric, "metric_label": labels.get(metric, metric),
                "system": system, "n": len(vals),
                "mean": safe_mean(vals), "sd": safe_std(vals), "se": standard_error(vals),
                "min": vals.min() if len(vals) else np.nan, "max": vals.max() if len(vals) else np.nan,
            })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TABLE_DIR, "descriptive_overall.csv"), index=False, encoding="utf-8-sig")
    print("saved table: descriptive_overall.csv")
    return out


# =====================================================
# Main
# =====================================================

LABELS = {
    "root_length_cm": "Root length (cm)",
    "root_area_cm2": "Root area (cm²)",
    "root_mean_width_cm": "Mean width (cm)",
    "root_max_width_cm": "Max width (cm)",
    "root_width_to_length_ratio": "Width-to-length ratio",
    "root_solidity": "Root solidity",
    "convex_hull_area_cm2": "Convex hull area (cm²)",
    "total_root_network_length_cm": "Total root network length (cm)",
    "root_length_density_per_cm": "Root length density (1/cm)",
    "white_ratio": "White ratio",
    "yellow_brown_ratio": "Yellow-brown ratio",
    "dark_ratio": "Dark ratio",
    "avg_L": "LAB L (brightness)",
    "avg_A": "LAB A",
    "avg_B_lab": "LAB B (yellowness)",
    "browning_index_median": "Browning Index (median)",
    "browning_index_iqr": "Browning Index (IQR)",
}

GROWTH_METRICS = ["root_length_cm", "root_area_cm2"]
SHAPE_METRICS = ["root_mean_width_cm", "root_max_width_cm", "root_width_to_length_ratio"]
STRUCTURE_METRICS = ["root_solidity", "convex_hull_area_cm2", "total_root_network_length_cm", "root_length_density_per_cm"]
COLOR_METRICS = ["yellow_brown_ratio", "dark_ratio", "browning_index_median"]
ALL_METRICS_FOR_PCA = GROWTH_METRICS + SHAPE_METRICS + STRUCTURE_METRICS + ["white_ratio", "yellow_brown_ratio", "dark_ratio", "avg_L", "avg_A", "avg_B_lab", "browning_index_median"]

if __name__ == "__main__":
    df = load_merged()
    print(f"Merged analysis dataset: {len(df)} rows, {df['board'].nunique()} boards, "
          f"DAT range {df['DAT'].min()}-{df['DAT'].max()}, systems: {df['display_system'].value_counts().to_dict()}")
    df.to_csv(os.path.join(OUT_DIR, "merged_analysis_dataset.csv"), index=False, encoding="utf-8-sig")

    plot_timecourse(df, GROWTH_METRICS, LABELS, "fig_growth.png", "Root Growth Over Time", ncols=2)
    plot_timecourse(df, SHAPE_METRICS, LABELS, "fig_shape.png", "Root Shape Over Time", ncols=3, figsize_per=(4.3, 3.6))
    plot_timecourse(df, STRUCTURE_METRICS, LABELS, "fig_structure.png", "Root Structural Complexity Over Time (New Metrics)", ncols=2)
    plot_timecourse(df, COLOR_METRICS, LABELS, "fig_color.png", "Root Color / Health Over Time", ncols=3, figsize_per=(4.3, 3.6))
    run_pca(df, ALL_METRICS_FOR_PCA)
    correlation_heatmap(df, ALL_METRICS_FOR_PCA, LABELS)

    per_dat_tests(df, GROWTH_METRICS + SHAPE_METRICS + STRUCTURE_METRICS + COLOR_METRICS, LABELS)
    mixed_effects_tests(df, GROWTH_METRICS + SHAPE_METRICS + STRUCTURE_METRICS + COLOR_METRICS, LABELS)
    descriptive_overall(df, GROWTH_METRICS + SHAPE_METRICS + STRUCTURE_METRICS + COLOR_METRICS, LABELS)

    print("\nDone. Outputs in:", OUT_DIR)
