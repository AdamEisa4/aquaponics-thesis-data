# boxplots_from_weights.py
# יוצר שני Boxplots: Roots / Leaves Weight by System
# קורא CSV או Excel, מתקן רווחים בשמות עמודות, ושומר גרפים + CSV מנורמל.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ===== ערכים לעדכן =====
IN_FILE = r"C:\Users\Adam\Desktop\PythonProject4\analysis_outputs\weights.csv"  # יכול להיות גם .xlsx/.xls
SHEET   = None  # אם Excel ורוצים גיליון ספציפי: שם הגיליון; אחרת None
OUT_DIR = Path(r"C:\Users\Adam\Desktop\PythonProject4\analysis_outputs\plots_weights")
Y_LABEL = "Weight (g)"

# שמות עמודות אחרי ניקוי רווחים (הכנס כאן את השמות כמו שאתה רואה באקסל, בלי רווחים בסוף)
SYSTEM_COL = "system"
ROOTS_COL  = "roots weight (gr)"
LEAVES_COL = "leaves weight (gr)"   # אם אין—השאר שם שלא קיים, והקוד ידלג על תרשים העלים

# ===== עזרי קלט =====
def load_table(path: str, sheet=None) -> pd.DataFrame:
    p = Path(path); assert p.exists(), f"File not found: {p}"
    suf = p.suffix.lower()
    if suf in (".csv", ".tsv"):
        return pd.read_csv(p, encoding="utf-8-sig")
    elif suf in (".xlsx", ".xlsm", ".xltx", ".xltm"):
        return pd.read_excel(p, sheet_name=(sheet or 0), engine="openpyxl")
    elif suf == ".xls":
        return pd.read_excel(p, sheet_name=(sheet or 0), engine="xlrd")
    else:
        # ניסיון פתיחה כ-Excel מודרני
        return pd.read_excel(p, sheet_name=(sheet or 0), engine="openpyxl")

def make_long(df: pd.DataFrame, system_col: str, roots_col: str, leaves_col: str) -> pd.DataFrame:
    # נרמל שמות עמודות: הסרת רווחים תחילה/סוף
    df = df.rename(columns=lambda c: str(c).strip()).copy()

    pieces = []

    if system_col not in df.columns:
        raise ValueError(f"עמודת מערכת '{system_col}' לא נמצאה בעמודות: {list(df.columns)}")

    if roots_col in df.columns:
        tmp = df[[system_col, roots_col]].copy()
        tmp.columns = ["system", "weight"]; tmp["organ"] = "roots"
        pieces.append(tmp)

    if leaves_col in df.columns:
        tmp = df[[system_col, leaves_col]].copy()
        tmp.columns = ["system", "weight"]; tmp["organ"] = "leaves"
        pieces.append(tmp)

    if not pieces:
        raise ValueError("לא נמצאו עמודות לשורשים/עלים. עדכן ROOTS_COL/LEAVES_COL למעלה.")

    long = pd.concat(pieces, ignore_index=True)
    long["system"] = long["system"].astype(str).str.strip()
    long["weight"] = pd.to_numeric(long["weight"], errors="coerce")
    return long.dropna(subset=["weight"])

def boxplot_by_system(long: pd.DataFrame, organ: str, out_path: Path, y_label: str):
    sub = long[long["organ"] == organ].copy()
    if sub.empty:
        print(f"[אזהרה] אין נתונים עבור {organ}, מדלג.")
        return
    systems = sorted(sub["system"].dropna().unique())
    groups = [sub.loc[sub["system"] == s, "weight"].dropna().values for s in systems]
    if not any(len(g) for g in groups):
        print(f"[אזהרה] אין ערכי משקל תקינים עבור {organ}, מדלג.")
        return
    plt.figure()
    plt.boxplot(groups, labels=systems, showmeans=True)
    plt.title(f"{organ.capitalize()} Weight by System")
    plt.xlabel("System"); plt.ylabel(y_label)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Saved:", out_path)

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_table(IN_FILE, SHEET)
    long = make_long(df, SYSTEM_COL, ROOTS_COL, LEAVES_COL)

    # שמירת CSV מנורמל וסטטיסטיקות
    (OUT_DIR / "weights_long.csv").write_text(
        long.to_csv(index=False, encoding="utf-8-sig"),
        encoding="utf-8-sig"
    )
    stats = (long.groupby(["organ", "system"])["weight"]
             .agg(count="count", mean="mean", median="median", std="std", min="min", max="max")
             .reset_index())
    stats.to_csv(OUT_DIR / "weights_stats.csv", index=False, encoding="utf-8-sig")

    # שני ה-Boxplots
    boxplot_by_system(long, "roots",  OUT_DIR / "box_roots_by_system.png",  y_label=Y_LABEL)
    boxplot_by_system(long, "leaves", OUT_DIR / "box_leaves_by_system.png", y_label=Y_LABEL)

    print("Done. Output folder:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()
