# four_plots_compare.py
# -------------------------------------------------------
# יוצר 4 גרפים להשוואה בין שתי מערכות:
# 1) Leaf Area over time
# 2) Color over time (ExG / a*_centered / avg_S)
# 3) %Δ Leaf Area (System2 vs System1)
# 4) %Δ Color (System2 vs System1)
# קלט: CSV מאוחד עם 'system' ו-'date' (ברירת מחדל: analysis_outputs/daily_per_system.csv)
# פלט: קבצי PNG בתיקייה analysis_outputs/plots
# -------------------------------------------------------
import pandas as pd, numpy as np, argparse
from pathlib import Path
import matplotlib.pyplot as plt

def pretty(name: str) -> str:
    MAP = {
        "leaf_area_cm2": "Leaf Area (cm²)",
        "leaf_area_px":  "Leaf Area (px)",
        "ExG": "Excess Green (ExG)",
        "a_star_centered": "a* (Lab, centered)",
        "avg_S": "Saturation (S)",
    }
    return MAP.get(name, name)

def norm_date(s: pd.Series) -> pd.Series:
    # נסיון לפענח תאריכים גם במבני יום-חודש וגם חודש-יום
    s = s.astype(str).str.strip()
    d1 = pd.to_datetime(s, errors="coerce", dayfirst=False)
    d2 = pd.to_datetime(s, errors="coerce", dayfirst=True)
    dt = d2 if d2.notna().sum() > d1.notna().sum() else d1
    return dt.dt.date

def load_combined(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "system" not in df.columns or "date" not in df.columns:
        raise ValueError("CSV must include 'system' and 'date' columns.")
    df["system"] = df["system"].astype(str).str.strip()
    df["date"] = norm_date(df["date"])
    # אם t_days חסר – נחשב ביחס ליום הראשון בכל מערכת
    if "t_days" not in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
        df["t_days"] = (d - d.groupby(df["system"]).transform("min")).dt.days
    return df

def daily_mean(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    keep = [c for c in cols if c in df.columns]
    out = (df[["date","t_days"]+keep]
           .groupby("date", as_index=False)
           .agg({**{c:"mean" for c in keep}, "t_days":"mean"}))
    return out.sort_values("date")

def smooth(df: pd.DataFrame, cols: list, w: int=2) -> pd.DataFrame:
    if w <= 1: return df
    out = df.copy().sort_values("date")
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").rolling(w, min_periods=1).mean()
    return out

def plot_ts(df1, df2, col, name1, name2, out_dir, roll):
    plt.figure()
    plt.plot(df1["date"], df1[col], marker="o", label=name1)
    plt.plot(df2["date"], df2[col], marker="o", label=name2)
    ttl = f"{pretty(col)} — {name1} vs {name2} Over Time"
    if roll and roll > 1: ttl += f" (Rolling={roll})"
    plt.title(ttl)
    plt.xlabel("Date"); plt.ylabel(pretty(col))
    plt.xticks(rotation=45); plt.legend(); plt.tight_layout()
    fp = out_dir / f"time_series_{col}.png"
    plt.savefig(fp, dpi=150); plt.close()
    print("Saved:", fp)

def plot_pct_diff(df1, df2, col, name1, name2, out_dir):
    paired = (df1.merge(df2, on="date", suffixes=("_s1","_s2"), how="inner")
              .sort_values("date").reset_index(drop=True))
    if paired.empty or f"{col}_s1" not in paired.columns or f"{col}_s2" not in paired.columns:
        print(f"[warn] No common dates or column missing for {col} — skip %Δ plot.")
        return
    base = pd.to_numeric(paired[f"{col}_s1"], errors="coerce")
    comp = pd.to_numeric(paired[f"{col}_s2"], errors="coerce")
    pct  = np.where((base!=0) & base.notna() & comp.notna(), 100.0*(comp-base)/base, np.nan)

    plt.figure()
    plt.bar(paired["date"].astype(str), pct)
    plt.title(f"%Δ {pretty(col)} — {name2} vs {name1} (Common Dates)")
    plt.xlabel("Date"); plt.ylabel(f"%Δ vs {name1}")
    plt.xticks(rotation=45); plt.tight_layout()
    fp = out_dir / f"pct_diff_{col}.png"
    plt.savefig(fp, dpi=150); plt.close()
    print("Saved:", fp)

def main(in_csv: Path, out_dir: Path, rolling: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_combined(in_csv)

    # בוחרים שתי מערכות (אם יש יותר – שתיים הנפוצות ביותר)
    systems = [s for s in df["system"].dropna().unique().tolist() if str(s).strip()]
    if len(systems) < 2:
        raise ValueError(f"Need at least two systems. Found: {systems}")
    if len(systems) > 2:
        systems = df["system"].value_counts().index.tolist()[:2]
    s1_name, s2_name = systems[0], systems[1]

    sys1 = df[df["system"]==s1_name].copy()
    sys2 = df[df["system"]==s2_name].copy()

    # בחירת מדדי שטח/צבע משותפים
    area_metric = "leaf_area_cm2" if ("leaf_area_cm2" in sys1.columns and "leaf_area_cm2" in sys2.columns) else "leaf_area_px"
    if area_metric not in sys1.columns or area_metric not in sys2.columns:
        raise ValueError("No common area metric (leaf_area_cm2 / leaf_area_px) in both systems.")

    color_candidates = [c for c in ["ExG","a_star_centered","avg_S"] if (c in sys1.columns and c in sys2.columns)]
    if not color_candidates:
        raise ValueError("No shared color metrics (need one of: ExG, a_star_centered, avg_S).")
    color_metric = "ExG" if "ExG" in color_candidates else color_candidates[0]

    # ממוצע יומי (אם יש כמה שורות לאותו יום)
    s1 = daily_mean(sys1, [area_metric, color_metric])
    s2 = daily_mean(sys2, [area_metric, color_metric])

    # החלקה קלה (rolling=2 כברירת מחדל)
    s1s = smooth(s1, [area_metric, color_metric], rolling)
    s2s = smooth(s2, [area_metric, color_metric], rolling)

    # 4 הגרפים:
    plot_ts(s1s, s2s, area_metric, s1_name, s2_name, out_dir, rolling)   # 1) Area over time
    plot_ts(s1s, s2s, color_metric, s1_name, s2_name, out_dir, rolling)  # 2) Color over time
    plot_pct_diff(s1s, s2s, area_metric, s1_name, s2_name, out_dir)      # 3) %Δ Area
    plot_pct_diff(s1s, s2s, color_metric, s1_name, s2_name, out_dir)     # 4) %Δ Color

    print("\nDone. Plots folder:", out_dir.resolve())
    print("Area metric:", pretty(area_metric), "| Color metric:", pretty(color_metric))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Create 4 comparative plots (Area & Color) for two systems.")
    ap.add_argument("--in",  dest="in_csv", type=Path, default=Path("analysis_outputs/daily_per_system1.csv"),
                    help="combined daily CSV with columns: system, date, metrics")
    ap.add_argument("--out", dest="out_dir", type=Path, default=Path("analysis_outputs/plots"),
                    help="output folder for PNG plots")
    ap.add_argument("--roll", dest="rolling", type=int, default=2,
                    help="rolling window for smoothing (set 1 to disable)")
    args = ap.parse_args()
    main(args.in_csv, args.out_dir, args.rolling)
