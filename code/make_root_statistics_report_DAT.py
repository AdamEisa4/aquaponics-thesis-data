#!/usr/bin/env python3
"""
Root Statistics Report - DAT version
====================================

This script creates descriptive statistics, statistical tests,
change-from-baseline analysis, and a written summary from root measurements.

Input:
------
<root_dir>/all_root_measurements.csv

Output:
-------
<root_dir>/root_statistics/

Generated files:
----------------
1. 01_descriptive_statistics_by_DAT_system.csv
2. 02_statistical_tests_by_DAT.csv
3. 03_change_from_baseline.csv
4. 04_statistical_tests_change_from_baseline.csv
5. 05_written_summary.txt
6. 06_cleaned_data_used_for_statistics.csv

Time axis:
----------
DAT = Days After Transplanting

Trial start date:
14 May 2026 = DAT 0

Trial end date:
10 June 2026 = DAT 27

How to run:
-----------
cd /Users/adameisa/Desktop/PythonProject4

/Users/adameisa/Desktop/PythonProject4/.venv/bin/python \
  /Users/adameisa/Desktop/PythonProject4/make_root_statistics_report_DAT.py \
  "/Users/adameisa/Desktop/experiment 1/roots"
"""

import argparse
from pathlib import Path
from datetime import date
import math

import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:
    stats = None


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

METRICS_TO_ANALYZE = [
    # Size metrics
    "root_length_cm",
    "root_area_cm2",
    "root_mean_width_cm",
    "root_max_width_cm",

    # Structure metrics
    "root_hull_area_cm2",
    "root_solidity",
    "root_width_to_length_ratio",

    # Color metrics
    "white_ratio",
    "yellow_brown_ratio",
    "dark_ratio",
    "avg_L",
    "avg_A",
    "avg_B_lab",
]

METRIC_LABELS = {
    "root_length_cm": "root length (cm)",
    "root_area_cm2": "root area (cm²)",
    "root_mean_width_cm": "root mean width (cm)",
    "root_max_width_cm": "root max width (cm)",
    "root_hull_area_cm2": "root hull area (cm²)",
    "root_solidity": "root solidity",
    "root_width_to_length_ratio": "root width-to-length ratio",
    "white_ratio": "white ratio",
    "yellow_brown_ratio": "yellow-brown ratio",
    "dark_ratio": "dark ratio",
    "avg_L": "LAB L brightness",
    "avg_A": "LAB A",
    "avg_B_lab": "LAB B yellowness",
}


# =====================================================
# 2. Arguments
# =====================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Create root statistics report from all_root_measurements.csv using DAT."
    )

    parser.add_argument(
        "root_dir",
        nargs="?",
        default=DEFAULT_ROOT_DIR,
        help="Main roots folder containing all_root_measurements.csv"
    )

    return parser.parse_args()


# =====================================================
# 3. Date / DAT helpers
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


# =====================================================
# 4. Data preparation
# =====================================================

def prepare_dataframe(df):
    """
    Clean dataframe:
    - keep only valid detections
    - normalize date
    - calculate DAT
    - map systems to pH 6 / pH 8
    - convert metrics to numeric
    """
    df = df.copy()

    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()

    df["date"] = df["date"].apply(normalize_date)
    df["DAT"] = df["date"].apply(date_code_to_dat)

    df["display_system"] = df["system"].map(SYSTEM_LABELS)
    df = df[df["display_system"].isin(["pH 6", "pH 8"])].copy()

    df = df.dropna(subset=["DAT"])
    df["DAT"] = df["DAT"].astype(int)

    for metric in METRICS_TO_ANALYZE:
        if metric in df.columns:
            df[metric] = pd.to_numeric(df[metric], errors="coerce")

    sort_cols = []
    for col in ["DAT", "display_system", "board", "root_code", "root_id"]:
        if col in df.columns:
            sort_cols.append(col)

    if sort_cols:
        df = df.sort_values(sort_cols)

    return df


def get_available_metrics(df):
    """
    Keep only metrics that exist in the CSV.
    """
    available = []

    for metric in METRICS_TO_ANALYZE:
        if metric in df.columns:
            available.append(metric)
        else:
            print(f"Warning: metric not found and will be skipped: {metric}")

    return available


# =====================================================
# 5. Statistical helper functions
# =====================================================

def safe_mean(values):
    values = pd.Series(values).dropna()

    if len(values) == 0:
        return np.nan

    return float(values.mean())


def safe_std(values):
    values = pd.Series(values).dropna()

    if len(values) <= 1:
        return np.nan

    return float(values.std(ddof=1))


def standard_error(values):
    values = pd.Series(values).dropna()

    if len(values) <= 1:
        return np.nan

    return float(values.std(ddof=1) / math.sqrt(len(values)))


def ci95(values):
    """
    95% confidence interval using t distribution.
    Returns lower and upper values.
    """
    values = pd.Series(values).dropna()
    n = len(values)

    if n <= 1:
        return np.nan, np.nan

    mean = values.mean()
    se = values.std(ddof=1) / math.sqrt(n)

    if stats is not None:
        t_crit = stats.t.ppf(0.975, df=n - 1)
    else:
        t_crit = 1.96

    lower = mean - t_crit * se
    upper = mean + t_crit * se

    return float(lower), float(upper)


def cohen_d(group1, group2):
    """
    Cohen's d for two independent groups.

    Positive value means pH 6 is higher than pH 8
    if group1 = pH 6 and group2 = pH 8.
    """
    group1 = pd.Series(group1).dropna()
    group2 = pd.Series(group2).dropna()

    n1 = len(group1)
    n2 = len(group2)

    if n1 <= 1 or n2 <= 1:
        return np.nan

    mean1 = group1.mean()
    mean2 = group2.mean()

    sd1 = group1.std(ddof=1)
    sd2 = group2.std(ddof=1)

    pooled_sd = math.sqrt(
        ((n1 - 1) * sd1 ** 2 + (n2 - 1) * sd2 ** 2) / (n1 + n2 - 2)
    )

    if pooled_sd == 0:
        return np.nan

    return float((mean1 - mean2) / pooled_sd)


def interpret_p_value(p_value):
    """
    Simple significance interpretation.
    """
    if pd.isna(p_value):
        return "not available"

    if p_value < 0.001:
        return "p < 0.001"
    elif p_value < 0.01:
        return "p < 0.01"
    elif p_value < 0.05:
        return "p < 0.05"
    else:
        return "not significant"


def interpret_effect_size(d):
    """
    Cohen's d interpretation.
    """
    if pd.isna(d):
        return "not available"

    abs_d = abs(d)

    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"


def welch_ttest(group1, group2):
    """
    Welch's t-test.
    """
    group1 = pd.Series(group1).dropna()
    group2 = pd.Series(group2).dropna()

    if stats is None:
        return np.nan, np.nan

    if len(group1) < 2 or len(group2) < 2:
        return np.nan, np.nan

    try:
        test = stats.ttest_ind(group1, group2, equal_var=False, nan_policy="omit")
        return float(test.statistic), float(test.pvalue)
    except Exception:
        return np.nan, np.nan


def mann_whitney_test(group1, group2):
    """
    Mann-Whitney U test.
    """
    group1 = pd.Series(group1).dropna()
    group2 = pd.Series(group2).dropna()

    if stats is None:
        return np.nan, np.nan

    if len(group1) < 2 or len(group2) < 2:
        return np.nan, np.nan

    try:
        test = stats.mannwhitneyu(group1, group2, alternative="two-sided")
        return float(test.statistic), float(test.pvalue)
    except Exception:
        return np.nan, np.nan


# =====================================================
# 6. Descriptive statistics
# =====================================================

def create_descriptive_statistics(df, metrics):
    """
    Create descriptive statistics by DAT, system, and metric.
    """
    rows = []

    for dat_value in sorted(df["DAT"].dropna().unique()):
        for system_name in ["pH 6", "pH 8"]:
            subset = df[
                (df["DAT"] == dat_value) &
                (df["display_system"] == system_name)
            ]

            for metric in metrics:
                values = subset[metric].dropna()

                if len(values) == 0:
                    continue

                ci_lower, ci_upper = ci95(values)

                rows.append({
                    "DAT": int(dat_value),
                    "system": system_name,
                    "metric": metric,
                    "metric_label": METRIC_LABELS.get(metric, metric),
                    "n": int(len(values)),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                    "median": float(values.median()),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "standard_error": standard_error(values),
                    "ci95_lower": ci_lower,
                    "ci95_upper": ci_upper,
                })

    return pd.DataFrame(rows)


# =====================================================
# 7. Statistical tests by DAT
# =====================================================

def create_statistical_tests_by_dat(df, metrics):
    """
    Compare pH 6 vs pH 8 for each DAT and each metric.
    """
    rows = []

    for dat_value in sorted(df["DAT"].dropna().unique()):
        subset = df[df["DAT"] == dat_value]

        for metric in metrics:
            group_ph6 = subset[subset["display_system"] == "pH 6"][metric].dropna()
            group_ph8 = subset[subset["display_system"] == "pH 8"][metric].dropna()

            if len(group_ph6) == 0 or len(group_ph8) == 0:
                continue

            mean_ph6 = group_ph6.mean()
            mean_ph8 = group_ph8.mean()

            difference = mean_ph6 - mean_ph8

            if mean_ph8 != 0:
                percent_difference = (difference / mean_ph8) * 100.0
            else:
                percent_difference = np.nan

            t_stat, t_p = welch_ttest(group_ph6, group_ph8)
            u_stat, u_p = mann_whitney_test(group_ph6, group_ph8)
            d_value = cohen_d(group_ph6, group_ph8)

            rows.append({
                "DAT": int(dat_value),
                "metric": metric,
                "metric_label": METRIC_LABELS.get(metric, metric),

                "n_pH6": int(len(group_ph6)),
                "n_pH8": int(len(group_ph8)),

                "mean_pH6": float(mean_ph6),
                "std_pH6": safe_std(group_ph6),

                "mean_pH8": float(mean_ph8),
                "std_pH8": safe_std(group_ph8),

                "difference_pH6_minus_pH8": float(difference),
                "percent_difference_vs_pH8": float(percent_difference) if not pd.isna(percent_difference) else np.nan,

                "welch_t_statistic": t_stat,
                "welch_p_value": t_p,
                "welch_significance": interpret_p_value(t_p),

                "mannwhitney_u_statistic": u_stat,
                "mannwhitney_p_value": u_p,
                "mannwhitney_significance": interpret_p_value(u_p),

                "cohens_d": d_value,
                "effect_size": interpret_effect_size(d_value),
            })

    return pd.DataFrame(rows)


# =====================================================
# 8. Change from baseline
# =====================================================

def create_change_from_baseline(df, metrics):
    """
    Create long-format table of change from baseline for each root_id.

    Baseline is defined as the first available DAT for each root_id and metric.
    """
    if "root_id" not in df.columns:
        print("Warning: root_id column not found. Skipping change-from-baseline.")
        return pd.DataFrame()

    rows = []

    id_cols = [
        "root_id",
        "root_code",
        "board",
        "display_system",
        "DAT",
        "date",
        "image_name",
        "image_path",
    ]

    existing_id_cols = [col for col in id_cols if col in df.columns]

    for metric in metrics:
        temp = df[existing_id_cols + [metric]].copy()
        temp = temp.dropna(subset=[metric, "root_id", "DAT"])

        if temp.empty:
            continue

        temp = temp.sort_values(["root_id", "DAT"])

        for root_id, group in temp.groupby("root_id"):
            group = group.sort_values("DAT")

            baseline_row = group.iloc[0]
            baseline_value = baseline_row[metric]
            baseline_dat = baseline_row["DAT"]

            for _, row in group.iterrows():
                value = row[metric]
                change = value - baseline_value

                if baseline_value != 0:
                    percent_change = (change / baseline_value) * 100.0
                else:
                    percent_change = np.nan

                out = {
                    "root_id": root_id,
                    "metric": metric,
                    "metric_label": METRIC_LABELS.get(metric, metric),
                    "system": row["display_system"],
                    "DAT": int(row["DAT"]),
                    "baseline_DAT": int(baseline_dat),
                    "value": float(value),
                    "baseline_value": float(baseline_value),
                    "change_from_baseline": float(change),
                    "percent_change_from_baseline": float(percent_change) if not pd.isna(percent_change) else np.nan,
                }

                for col in ["root_code", "board", "date", "image_name", "image_path"]:
                    if col in row.index:
                        out[col] = row[col]

                rows.append(out)

    return pd.DataFrame(rows)


def create_statistical_tests_change_from_baseline(change_df):
    """
    Compare pH 6 vs pH 8 for change-from-baseline values
    at each DAT and metric.

    Baseline DAT is skipped because change is usually zero.
    """
    if change_df.empty:
        return pd.DataFrame()

    rows = []

    min_dat = change_df["DAT"].min()

    for dat_value in sorted(change_df["DAT"].dropna().unique()):
        if dat_value == min_dat:
            continue

        subset = change_df[change_df["DAT"] == dat_value]

        for metric in sorted(subset["metric"].dropna().unique()):
            metric_subset = subset[subset["metric"] == metric]

            group_ph6 = metric_subset[metric_subset["system"] == "pH 6"]["change_from_baseline"].dropna()
            group_ph8 = metric_subset[metric_subset["system"] == "pH 8"]["change_from_baseline"].dropna()

            if len(group_ph6) == 0 or len(group_ph8) == 0:
                continue

            mean_ph6 = group_ph6.mean()
            mean_ph8 = group_ph8.mean()
            difference = mean_ph6 - mean_ph8

            if mean_ph8 != 0:
                percent_difference = (difference / abs(mean_ph8)) * 100.0
            else:
                percent_difference = np.nan

            t_stat, t_p = welch_ttest(group_ph6, group_ph8)
            u_stat, u_p = mann_whitney_test(group_ph6, group_ph8)
            d_value = cohen_d(group_ph6, group_ph8)

            rows.append({
                "DAT": int(dat_value),
                "metric": metric,
                "metric_label": METRIC_LABELS.get(metric, metric),

                "n_pH6": int(len(group_ph6)),
                "n_pH8": int(len(group_ph8)),

                "mean_change_pH6": float(mean_ph6),
                "std_change_pH6": safe_std(group_ph6),

                "mean_change_pH8": float(mean_ph8),
                "std_change_pH8": safe_std(group_ph8),

                "difference_change_pH6_minus_pH8": float(difference),
                "percent_difference_change_vs_pH8": float(percent_difference) if not pd.isna(percent_difference) else np.nan,

                "welch_t_statistic": t_stat,
                "welch_p_value": t_p,
                "welch_significance": interpret_p_value(t_p),

                "mannwhitney_u_statistic": u_stat,
                "mannwhitney_p_value": u_p,
                "mannwhitney_significance": interpret_p_value(u_p),

                "cohens_d": d_value,
                "effect_size": interpret_effect_size(d_value),
            })

    return pd.DataFrame(rows)


# =====================================================
# 9. Written summary
# =====================================================

def format_value(value, digits=3):
    if pd.isna(value):
        return "NA"

    return f"{value:.{digits}f}"


def format_p_value(p):
    if pd.isna(p):
        return "NA"

    if p < 0.001:
        return "<0.001"

    return f"{p:.3f}"


def create_written_summary(df, desc_df, tests_df, change_tests_df, output_path):
    """
    Create a written English summary that can be used in a report.
    """
    lines = []

    lines.append("Root Image-Based Analysis: Statistical Summary")
    lines.append("================================================")
    lines.append("")
    lines.append("Experimental timeline")
    lines.append("---------------------")
    lines.append("The experiment is described using Days After Transplanting (DAT).")
    lines.append("The first imaging date, 14 May 2026, was defined as DAT 0.")
    lines.append("The final imaging date, 10 June 2026, corresponded to DAT 27.")
    lines.append("")

    lines.append("Dataset overview")
    lines.append("----------------")
    lines.append(f"Number of valid root image measurements: {len(df)}")
    lines.append(f"DAT values included: {sorted(df['DAT'].dropna().unique().astype(int).tolist())}")
    lines.append(f"Systems included: {sorted(df['display_system'].dropna().unique().tolist())}")
    lines.append("")

    if stats is None:
        lines.append("Important note")
        lines.append("--------------")
        lines.append("SciPy was not available, so Welch t-tests and Mann-Whitney U tests were not calculated.")
        lines.append("Install SciPy if statistical p-values are required.")
        lines.append("")

    lines.append("Interpretation note")
    lines.append("-------------------")
    lines.append(
        "The statistical analyses should be interpreted as exploratory, "
        "because the sample size per system and DAT is relatively small. "
        "Therefore, the results should be considered together with the temporal graphs "
        "and the biological interpretation of the root traits."
    )
    lines.append("")

    final_dat = int(df["DAT"].max())

    key_metrics = [
        "root_length_cm",
        "root_area_cm2",
        "root_mean_width_cm",
        "root_solidity",
        "white_ratio",
        "yellow_brown_ratio",
        "dark_ratio",
        "avg_L",
        "avg_B_lab",
    ]

    lines.append(f"Final time point summary: DAT {final_dat}")
    lines.append("----------------------------------------")

    final_tests = tests_df[tests_df["DAT"] == final_dat].copy()

    for metric in key_metrics:
        row = final_tests[final_tests["metric"] == metric]

        if row.empty:
            continue

        row = row.iloc[0]

        label = row["metric_label"]
        mean_pH6 = row["mean_pH6"]
        std_pH6 = row["std_pH6"]
        mean_pH8 = row["mean_pH8"]
        std_pH8 = row["std_pH8"]
        diff = row["difference_pH6_minus_pH8"]
        p_value = row["welch_p_value"]
        d_value = row["cohens_d"]
        effect = row["effect_size"]

        lines.append(
            f"At DAT {final_dat}, {label} was "
            f"{format_value(mean_pH6)} ± {format_value(std_pH6)} in pH 6 "
            f"and {format_value(mean_pH8)} ± {format_value(std_pH8)} in pH 8. "
            f"The mean difference (pH 6 - pH 8) was {format_value(diff)}, "
            f"with Welch's t-test p = {format_p_value(p_value)} "
            f"and Cohen's d = {format_value(d_value)} ({effect} effect size)."
        )

    lines.append("")

    lines.append("Largest effects across DAT")
    lines.append("--------------------------")

    if not tests_df.empty and "cohens_d" in tests_df.columns:
        temp = tests_df.dropna(subset=["cohens_d"]).copy()
        temp["abs_d"] = temp["cohens_d"].abs()
        temp = temp.sort_values("abs_d", ascending=False).head(10)

        for _, row in temp.iterrows():
            lines.append(
                f"DAT {int(row['DAT'])}: {row['metric_label']} showed a "
                f"{row['effect_size']} difference between systems "
                f"(Cohen's d = {format_value(row['cohens_d'])}, "
                f"Welch p = {format_p_value(row['welch_p_value'])})."
            )

    lines.append("")

    lines.append("Change-from-baseline summary")
    lines.append("----------------------------")

    if change_tests_df.empty:
        lines.append("Change-from-baseline analysis was not available.")
    else:
        final_change = change_tests_df[change_tests_df["DAT"] == final_dat].copy()

        if final_change.empty:
            lines.append(f"No change-from-baseline tests were available for DAT {final_dat}.")
        else:
            for metric in ["root_length_cm", "root_area_cm2", "white_ratio", "yellow_brown_ratio"]:
                row = final_change[final_change["metric"] == metric]

                if row.empty:
                    continue

                row = row.iloc[0]

                lines.append(
                    f"From baseline to DAT {final_dat}, the change in {row['metric_label']} was "
                    f"{format_value(row['mean_change_pH6'])} in pH 6 and "
                    f"{format_value(row['mean_change_pH8'])} in pH 8. "
                    f"The difference in change was {format_value(row['difference_change_pH6_minus_pH8'])}, "
                    f"with Welch's t-test p = {format_p_value(row['welch_p_value'])} "
                    f"and Cohen's d = {format_value(row['cohens_d'])}."
                )

    lines.append("")

    lines.append("Suggested reporting style")
    lines.append("-------------------------")
    lines.append(
        "For the thesis/report, present the descriptive statistics together with the graphs. "
        "Use the statistical tests as supportive exploratory evidence, especially when the same trend "
        "is visible across multiple DAT points."
    )

    text = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Written summary saved to: {output_path}")


# =====================================================
# 10. Main
# =====================================================

def main():
    args = parse_arguments()

    root_dir = Path(args.root_dir)

    if not root_dir.exists():
        raise NotADirectoryError(f"Root folder not found: {root_dir}")

    input_csv = root_dir / "all_root_measurements.csv"

    if not input_csv.exists():
        raise FileNotFoundError(f"CSV not found: {input_csv}")

    output_dir = root_dir / "root_statistics"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading: {input_csv}")
    print(f"Statistics outputs will be saved to: {output_dir}")

    if stats is None:
        print("")
        print("Warning: scipy is not installed.")
        print("Welch t-test and Mann-Whitney U test will not be calculated.")
        print("To install scipy, run:")
        print("/Users/adameisa/Desktop/PythonProject4/.venv/bin/pip install scipy")
        print("")

    df = pd.read_csv(input_csv)

    df = prepare_dataframe(df)
    metrics = get_available_metrics(df)

    if df.empty:
        raise ValueError("No valid rows after filtering. Check status/system/date columns.")

    if not metrics:
        raise ValueError("No analyzable metrics were found in the CSV.")

    cleaned_path = output_dir / "06_cleaned_data_used_for_statistics.csv"
    df.to_csv(cleaned_path, index=False, encoding="utf-8-sig")
    print(f"Cleaned data saved to: {cleaned_path}")

    # =====================================================
    # 10.1 Descriptive statistics
    # =====================================================

    descriptive_df = create_descriptive_statistics(df, metrics)

    descriptive_path = output_dir / "01_descriptive_statistics_by_DAT_system.csv"
    descriptive_df.to_csv(descriptive_path, index=False, encoding="utf-8-sig")
    print(f"Descriptive statistics saved to: {descriptive_path}")

    # =====================================================
    # 10.2 Statistical tests by DAT
    # =====================================================

    tests_df = create_statistical_tests_by_dat(df, metrics)

    tests_path = output_dir / "02_statistical_tests_by_DAT.csv"
    tests_df.to_csv(tests_path, index=False, encoding="utf-8-sig")
    print(f"Statistical tests saved to: {tests_path}")

    # =====================================================
    # 10.3 Change from baseline
    # =====================================================

    change_df = create_change_from_baseline(df, metrics)

    change_path = output_dir / "03_change_from_baseline.csv"
    change_df.to_csv(change_path, index=False, encoding="utf-8-sig")
    print(f"Change from baseline saved to: {change_path}")

    # =====================================================
    # 10.4 Statistical tests for change from baseline
    # =====================================================

    change_tests_df = create_statistical_tests_change_from_baseline(change_df)

    change_tests_path = output_dir / "04_statistical_tests_change_from_baseline.csv"
    change_tests_df.to_csv(change_tests_path, index=False, encoding="utf-8-sig")
    print(f"Change-from-baseline tests saved to: {change_tests_path}")

    # =====================================================
    # 10.5 Written summary
    # =====================================================

    summary_path = output_dir / "05_written_summary.txt"

    create_written_summary(
        df=df,
        desc_df=descriptive_df,
        tests_df=tests_df,
        change_tests_df=change_tests_df,
        output_path=summary_path
    )

    print("")
    print("Done!")
    print(f"All statistics outputs saved to: {output_dir}")


# =====================================================
# 11. Run
# =====================================================

if __name__ == "__main__":
    main()