"""
=============================================================================
  BOSTON HOUSING PRICES – COMPLETE STATISTICAL ANALYSIS
=============================================================================
  Dataset  : Boston Housing Prices (506 rows × 14 columns)
  Columns  : CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD,
             TAX, PTRATIO, B, LSTAT, MEDV
  Author   : Statistical Analysis Project
  Purpose  : Covers file handling, data exploration, missing-value
             treatment, feature engineering, search, neighbourhood stats,
             weighted averages, manual + pandas statistics, and a final
             written report.
=============================================================================
"""

import os
import sys
from functools import reduce

import pandas as pd


# =============================================================================
# SECTION 1 – FILE HANDLING WITH EXCEPTION
# =============================================================================

def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Read the Boston Housing CSV into a DataFrame.

    The file has no header row and uses whitespace as the delimiter,
    so we supply column names manually and use sep='\\s+' (raw string).

    Raises
    ------
    FileNotFoundError  – if the path doesn't exist
    PermissionError    – if the process can't read the file
    Exception          – catch-all for any other I/O problem
    """
    COLUMN_NAMES = [
        "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM",
        "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV"
    ]
    try:
        df = pd.read_csv(
            filepath,
            sep=r"\s+",       
            header=None,
            names=COLUMN_NAMES,
            dtype=float      
        )
        print(f"[OK] Dataset loaded successfully: {df.shape[0]} rows × {df.shape[1]} columns")
        return df

    except FileNotFoundError:
        print(f"[ERROR] File not found: '{filepath}'. "
              "Please check the path and try again.")
        sys.exit(1)

    except PermissionError:
        print(f"[ERROR] Permission denied reading '{filepath}'. "
              "Check your file permissions.")
        sys.exit(1)

    except Exception as exc:
        print(f"[ERROR] An unexpected I/O error occurred: {exc}")
        sys.exit(1)


# =============================================================================
# SECTION 2 – DATA EXPLORATION
# =============================================================================

def explore_data(df: pd.DataFrame) -> None:
    """
    Print first 10 rows, last 5 rows, DataFrame info, and selected rows
    where RM > 7 OR MEDV > 25 (using a Python for-loop with relational
    operators – no boolean indexing).
    """
    separator = "-" * 70

    print("\n" + separator)
    print("SECTION 2 – DATA EXPLORATION")
    print(separator)

    
    print("\n► First 10 rows:")
    print(df.head(10).to_string())

    print("\n► Last 5 rows:")
    print(df.tail(5).to_string())


    print("\n► DataFrame info:")
    df.info()

    print("\n► Houses where RM > 7 OR MEDV > 25 (via for-loop):")
    print(f"  {'Index':>6}  {'CRIM':>8}  {'RM':>6}  {'MEDV':>6}")
    print(f"  {'-----':>6}  {'--------':>8}  {'------':>6}  {'------':>6}")

    count = 0
    for idx in range(len(df)):           
        rm_val   = df.at[idx, "RM"]
        medv_val = df.at[idx, "MEDV"]
        if rm_val > 7 or medv_val > 25:  
            print(f"  {idx:>6}  {df.at[idx, 'CRIM']:>8.5f}  {rm_val:>6.3f}  {medv_val:>6.1f}")
            count += 1

    print(f"\n  Total matching rows: {count}")


# =============================================================================
# SECTION 3 – HANDLE MISSING VALUES
# =============================================================================

def compute_column_mean_manual(values: list) -> float:
    """
    User-defined function: compute the arithmetic mean of a list of
    numeric values using a plain Python loop (no library calls).

    Parameters
    ----------
    values : list of floats (NaN values are excluded)

    Returns
    -------
    float – the mean, or 0.0 if the list is empty
    """
    total = 0.0
    count = 0
    for v in values:              
        if v == v:                
            total += v
            count += 1
    return total / count if count > 0 else 0.0


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Detect missing (NaN) values and near-zero sentinel values (== 0)
       in key numeric columns.
    2. Fill any NaN with the column mean computed by our manual function.

    Returns a cleaned copy of the DataFrame.
    """
    separator = "-" * 70
    print("\n" + separator)
    print("SECTION 3 – MISSING VALUE HANDLING")
    print(separator)

    key_cols = ["CRIM", "RM", "AGE", "MEDV", "TAX", "NOX", "LSTAT"]

    print("\n► NaN count per column:")
    nan_counts = df.isnull().sum()
    for col in df.columns:
        print(f"  {col:>8}: {nan_counts[col]} NaN(s)")

    print("\n► Zero-value counts in key columns (potential sentinels):")
    for col in key_cols:
        zero_count = sum(1 for v in df[col] if v == 0) 
        print(f"  {col:>8}: {zero_count} zero(s)")

   
    df_clean = df.copy()
    filled_summary = []

    for col in df_clean.columns:
        col_list = df_clean[col].tolist()         
        col_mean = compute_column_mean_manual(col_list)

        nan_before = df_clean[col].isnull().sum()
        if nan_before > 0:
            df_clean[col] = df_clean[col].fillna(col_mean)
            filled_summary.append((col, nan_before, round(col_mean, 4)))

    if filled_summary:
        print("\n► Columns where NaN was filled:")
        for col, n, m in filled_summary:
            print(f"  {col}: {n} NaN(s) filled with manual mean = {m}")
    else:
        print("\n► No NaN values found – no filling required.")

    print("\n  [OK] Missing-value handling complete.")
    return df_clean


# =============================================================================
# SECTION 4 – CREATE NEW COLUMNS
# =============================================================================

def create_new_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add three derived columns:

    i)  PricePerRoom      = MEDV / RM  (safe division → 0 when RM == 0)
    ii) TaxAdjustedPrice  = MEDV − (TAX × 0.01 × MEDV)
                          = MEDV × (1 − TAX/100)
    iii) HouseAgeCategory : 'New' (AGE < 30), 'Old' (30 ≤ AGE ≤ 70),
                            'VeryOld' (AGE > 70)
    """
    separator = "-" * 70
    print("\n" + separator)
    print("SECTION 4 – FEATURE ENGINEERING (NEW COLUMNS)")
    print(separator)

    df = df.copy()

    price_per_room = []
    for i in range(len(df)):
        rm   = df.at[i, "RM"]
        medv = df.at[i, "MEDV"]
        price_per_room.append(medv / rm if rm != 0 else 0.0)  

    df["PricePerRoom"] = price_per_room
    print("\n► PricePerRoom created (MEDV / RM, safe-div).")

    df["TaxAdjustedPrice"] = df["MEDV"] - (df["TAX"] * 0.01 * df["MEDV"])
    print("► TaxAdjustedPrice created (MEDV × (1 − TAX/100)).")

 
    age_categories = []
    for i in range(len(df)):
        age = df.at[i, "AGE"]
        if age < 30:             # New
            age_categories.append("New")
        elif age <= 70:          # Old  (30 ≤ age ≤ 70)
            age_categories.append("Old")
        else:                    # VeryOld (> 70)
            age_categories.append("VeryOld")

    df["HouseAgeCategory"] = age_categories
    print("► HouseAgeCategory created (New / Old / VeryOld).")

    print("\n► Sample of new columns (first 5 rows):")
    print(df[["RM", "MEDV", "TAX", "AGE",
              "PricePerRoom", "TaxAdjustedPrice",
              "HouseAgeCategory"]].head(5).to_string())

    return df


# =============================================================================
# SECTION 5 – PRICE-RANGE SEARCH  (while + break + continue)
# =============================================================================

def price_range_search(df: pd.DataFrame,
                       min_price: float = None,
                       max_price: float = None,
                       max_results: int = 10) -> None:
    """
    Search and display houses within [min_price, max_price] using a
    while loop with break (stop after max_results found) and continue
    (skip rows outside range).

    If min_price / max_price are None the function prompts the user via
    input(); otherwise the supplied values are used directly (handy for
    non-interactive / automated runs).
    """
    separator = "-" * 70
    print("\n" + separator)
    print("SECTION 5 – PRICE-RANGE SEARCH")
    print(separator)


    if min_price is None or max_price is None:
        try:
            min_price = float(input("\n  Enter minimum MEDV price (e.g. 20): "))
            max_price = float(input("  Enter maximum MEDV price (e.g. 30): "))
        except ValueError:
            print("  [WARN] Invalid input – using defaults: min=20, max=30")
            min_price, max_price = 20.0, 30.0

    print(f"\n► Searching for houses with MEDV between {min_price} and {max_price} "
          f"(showing up to {max_results} results)…\n")

    print(f"  {'Index':>6}  {'CRIM':>8}  {'RM':>6}  {'MEDV':>6}  {'HouseAgeCategory'}")
    print(f"  {'-----':>6}  {'--------':>8}  {'------':>6}  {'------':>6}  {'----------------'}")

    idx      = 0         
    found    = 0          
    total_rows = len(df)

    while idx < total_rows:             
        medv = df.at[idx, "MEDV"]

        if medv < min_price or medv > max_price:   
            idx += 1
            continue                              

        cat = df.at[idx, "HouseAgeCategory"] if "HouseAgeCategory" in df.columns else "N/A"
        print(f"  {idx:>6}  {df.at[idx, 'CRIM']:>8.5f}  "
              f"{df.at[idx, 'RM']:>6.3f}  {medv:>6.1f}  {cat}")
        found += 1
        idx   += 1

        if found >= max_results:  
            print(f"\n  [BREAK] Reached {max_results} results – stopping search.")
            break

    print(f"\n  Total displayed: {found}  (out of {total_rows} rows searched)")


# =============================================================================
# SECTION 6 – NEIGHBOURHOOD STATISTICS DICTIONARY
# =============================================================================

def neighbourhood_stats(df: pd.DataFrame) -> dict:
    """
    Categorise each house by its RAD (accessibility to radial highways)
    index into Low / Medium / High access groups.

    Build a nested dictionary:
        { group_name: { 'avg_MEDV': …, 'avg_CRIM': …, 'avg_RM': … } }

    All aggregation is done with for-loops, not pandas groupby.
    """
    separator = "-" * 70
    print("\n" + separator)
    print("SECTION 6 – NEIGHBOURHOOD STATISTICS")
    print(separator)

  
    accum: dict = {}   # { group: {'medv': [], 'crim': [], 'rm': []} }

    for i in range(len(df)):
        rad = df.at[i, "RAD"]
        if rad <= 4:
            group = "Low_Access"
        elif rad <= 8:
            group = "Medium_Access"
        else:
            group = "High_Access"

 
        if group not in accum:
            accum[group] = {"medv": [], "crim": [], "rm": []}

        accum[group]["medv"].append(df.at[i, "MEDV"])
        accum[group]["crim"].append(df.at[i, "CRIM"])
        accum[group]["rm"].append(df.at[i, "RM"])

    
    neighbourhood_dict: dict = {}

    for group, vals in accum.items():
        avg_medv = compute_column_mean_manual(vals["medv"])
        avg_crim = compute_column_mean_manual(vals["crim"])
        avg_rm   = compute_column_mean_manual(vals["rm"])
        neighbourhood_dict[group] = {
            "avg_MEDV": round(avg_medv, 4),
            "avg_CRIM": round(avg_crim, 4),
            "avg_RM":   round(avg_rm,   4),
            "count":    len(vals["medv"])
        }

   
    print("\n► Neighbourhood statistics (grouped by RAD level):")
    for group, stats in sorted(neighbourhood_dict.items()):
        print(f"\n  [{group}]  (n = {stats['count']})")
        print(f"    avg_MEDV : {stats['avg_MEDV']}")
        print(f"    avg_CRIM : {stats['avg_CRIM']}")
        print(f"    avg_RM   : {stats['avg_RM']}")

    return neighbourhood_dict


# =============================================================================
# SECTION 7 – WEIGHTED AVERAGE PRICE
# =============================================================================

def _safe_weight(crim_val: float) -> float:
    """
    Return the inverse-CRIM weight, guarding against division by zero.
    Minimum CRIM is clamped to 0.001 so weight stays finite.
    """
    return 1.0 / max(crim_val, 0.001)


def weighted_average_price(df: pd.DataFrame) -> dict:
    """
    Compute the weighted average of MEDV using two approaches:

    A) Manual for-loop approach.
    B) functools.reduce() approach.

    Weight for each house = 1 / CRIM  (inverse crime rate: safer
    neighbourhoods contribute more to the average).

    Returns a dict with both results for comparison.
    """
    separator = "-" * 70
    print("\n" + separator)
    print("SECTION 7 – WEIGHTED AVERAGE PRICE")
    print(separator)

    medv_list = df["MEDV"].tolist()
    crim_list = df["CRIM"].tolist()

  
    total_weighted = 0.0
    total_weight   = 0.0

    for i in range(len(medv_list)):
        w              = _safe_weight(crim_list[i])
        total_weighted += w * medv_list[i]
        total_weight   += w

    manual_wavg = total_weighted / total_weight if total_weight != 0 else 0.0

   
    pairs = [(medv_list[i], _safe_weight(crim_list[i])) for i in range(len(medv_list))]

    weighted_sum, weight_sum = reduce(
        lambda acc, pair: (acc[0] + pair[1] * pair[0],   
                           acc[1] + pair[1]),            
        pairs,
        (0.0, 0.0)   
    )

    reduce_wavg = weighted_sum / weight_sum if weight_sum != 0 else 0.0

    print(f"\n► Weighted average MEDV (1/CRIM weights):")
    print(f"  Manual for-loop : {manual_wavg:.4f}")
    print(f"  reduce()        : {reduce_wavg:.4f}")
    print(f"  Difference      : {abs(manual_wavg - reduce_wavg):.10f}  "
          "(should be ≈ 0)")

    return {"manual": round(manual_wavg, 4), "reduce": round(reduce_wavg, 4)}


# =============================================================================
# SECTION 8 – STATISTICS CALCULATION
# =============================================================================



def _recursive_sum(lst: list, index: int = 0) -> float:
    """
    Recursively sum a list of numbers.
    Base case  : index == len(lst) → return 0
    Recursive  : lst[index] + _recursive_sum(lst, index + 1)
    """
    if index == len(lst):
        return 0.0
    return lst[index] + _recursive_sum(lst, index + 1)


def _manual_stats(values: list) -> dict:
    """
    Compute mean, median, mode, min, max for a Python list using
    only loops, lists, tuples, and the recursive sum helper.

    Returns a dict with keys: mean, median, mode, min, max.
    """
    n = len(values)
    if n == 0:
        return {"mean": None, "median": None, "mode": None,
                "min": None, "max": None}

   
    total = _recursive_sum(values)
    mean_val = total / n

   
    min_val = values[0]
    max_val = values[0]
    for v in values:
        if v < min_val:
            min_val = v
        if v > max_val:
            max_val = v

    
    sorted_vals = sorted(values)          
    mid = n // 2
    if n % 2 == 1:
        median_val = sorted_vals[mid]
    else:
        median_val = (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0

   
    freq: dict = {}
    for v in values:
        rounded = round(v, 2)             
        freq[rounded] = freq.get(rounded, 0) + 1

    max_freq = 0
    for f in freq.values():
        if f > max_freq:
            max_freq = f

    
    modes = tuple(k for k, f in freq.items() if f == max_freq)
    mode_val = modes[0] if len(modes) == 1 else modes   

    return {
        "mean":   round(mean_val,  4),
        "median": round(median_val, 4),
        "mode":   mode_val,
        "min":    round(min_val,   4),
        "max":    round(max_val,   4)
    }


def statistics_calculation(df: pd.DataFrame) -> dict:
    """
    Compute statistics for key columns both manually (loops, tuples,
    recursion) and via pandas, then compare.

    Also groups statistics by HouseAgeCategory and CHAS using dicts
    and sets.
    """
    separator = "-" * 70
    print("\n" + separator)
    print("SECTION 8 – STATISTICS CALCULATION")
    print(separator)

    target_cols = ["CRIM", "RM", "AGE", "MEDV", "PricePerRoom"]

    all_stats: dict = {}   

   
    print("\n► A) Manual vs Pandas statistics for key columns:\n")
    print(f"  {'Column':>14}  {'Stat':>8}  {'Manual':>12}  {'Pandas':>12}")
    print(f"  {'------':>14}  {'----':>8}  {'------':>12}  {'------':>12}")

    for col in target_cols:
        vals       = df[col].tolist()
        manual     = _manual_stats(vals)
        pds_series = df[col]

        pd_stats = {
            "mean":   round(pds_series.mean(),   4),
            "median": round(pds_series.median(), 4),
            "mode":   round(pds_series.mode()[0], 4),
            "min":    round(pds_series.min(),    4),
            "max":    round(pds_series.max(),    4)
        }

        all_stats[col] = {"manual": manual, "pandas": pd_stats}

        for stat in ["mean", "median", "mode", "min", "max"]:
            m_val = manual[stat]
            p_val = pd_stats[stat]
            # mode may be a tuple for multi-modal columns
            m_str = str(m_val) if isinstance(m_val, tuple) else f"{m_val:>12}"
            print(f"  {col:>14}  {stat:>8}  {m_str:>12}  {p_val:>12}")

        print()  

  
    print("\n► B) MEDV grouped by HouseAgeCategory (dict + set):\n")

   
    unique_categories = set(df["HouseAgeCategory"].tolist())
    print(f"  Unique HouseAgeCategories (set): {sorted(unique_categories)}\n")

    cat_stats: dict = {}
    for cat in sorted(unique_categories):
        subset = [df.at[i, "MEDV"]
                  for i in range(len(df))
                  if df.at[i, "HouseAgeCategory"] == cat]
        cat_stats[cat] = _manual_stats(subset)
        cat_stats[cat]["count"] = len(subset)

    for cat, stats in sorted(cat_stats.items()):
        print(f"  [{cat}]  n={stats['count']}")
        for k in ["mean", "median", "min", "max"]:
            print(f"    {k:>8}: {stats[k]}")

    all_stats["by_HouseAgeCategory"] = cat_stats

   
    print("\n► C) MEDV grouped by CHAS (Charles River dummy):\n")

    unique_chas = set(int(v) for v in df["CHAS"].tolist())
    print(f"  Unique CHAS values (set): {sorted(unique_chas)}")
    print("  (0 = not bounding Charles River, 1 = bounds it)\n")

    chas_stats: dict = {}
    for cval in sorted(unique_chas):
        subset = [df.at[i, "MEDV"]
                  for i in range(len(df))
                  if int(df.at[i, "CHAS"]) == cval]
        chas_stats[cval] = _manual_stats(subset)
        chas_stats[cval]["count"] = len(subset)

    for cval, stats in sorted(chas_stats.items()):
        label = "Bounds river" if cval == 1 else "Not bounding river"
        print(f"  CHAS={cval} ({label})  n={stats['count']}")
        for k in ["mean", "median", "min", "max"]:
            print(f"    {k:>8}: {stats[k]}")

    all_stats["by_CHAS"] = chas_stats

    return all_stats


# =============================================================================
# SECTION 9 – FINAL REPORT
# =============================================================================

def generate_report(df: pd.DataFrame,
                    neighbourhood_dict: dict,
                    wavg_results: dict,
                    all_stats: dict,
                    output_path: str = "boston_housing_analysis_report.txt") -> None:
    """
    Write a detailed analysis report to a .txt file using file I/O
    inside a try-except block.

    The report covers every analytical section and writes human-readable
    summaries of all computed statistics.
    """
    separator = "-" * 70
    print("\n" + separator)
    print("SECTION 9 – GENERATING FINAL REPORT")
    print(separator)

    lines = []

    def ln(text: str = "") -> None:
        """Append a line to the report buffer."""
        lines.append(text + "\n")

    ln("=" * 72)
    ln("  BOSTON HOUSING PRICES – FULL STATISTICAL ANALYSIS REPORT")
    ln("=" * 72)
    ln(f"  Dataset shape : {df.shape[0]} rows × {df.shape[1]} columns")
    ln(f"  Report covers : Sections 1-9 as per project requirements")
    ln()

   
    ln("─" * 72)
    ln("  1. DATASET OVERVIEW")
    ln("─" * 72)
    ln(f"  Columns  : {', '.join(df.columns.tolist())}")
    ln(f"  Rows     : {df.shape[0]}")
    ln(f"  NaN vals : {df.isnull().sum().sum()} (total across all columns)")
    ln()

    ln("─" * 72)
    ln("  2. KEY VARIABLE SUMMARIES (PANDAS describe())")
    ln("─" * 72)
    summary_cols = ["CRIM", "RM", "AGE", "MEDV", "TAX", "LSTAT"]
    ln(df[summary_cols].describe().round(4).to_string())
    ln()

    ln("─" * 72)
    ln("  3. DERIVED COLUMNS (sample – first 10 rows)")
    ln("─" * 72)
    derived = df[["MEDV", "RM", "TAX", "AGE",
                  "PricePerRoom", "TaxAdjustedPrice",
                  "HouseAgeCategory"]].head(10)
    ln(derived.to_string())
    ln()

   
    ln("─" * 72)
    ln("  4. HOUSE AGE CATEGORY DISTRIBUTION")
    ln("─" * 72)
    cat_counts = df["HouseAgeCategory"].value_counts()
    for cat, cnt in cat_counts.items():
        ln(f"  {cat:<12}: {cnt:>4} houses  ({100*cnt/len(df):5.1f}%)")
    ln()

    ln("─" * 72)
    ln("  5. NEIGHBOURHOOD STATISTICS (grouped by RAD access level)")
    ln("─" * 72)
    for group, stats in sorted(neighbourhood_dict.items()):
        ln(f"  [{group}]  n = {stats['count']}")
        ln(f"    avg MEDV : {stats['avg_MEDV']}")
        ln(f"    avg CRIM : {stats['avg_CRIM']}")
        ln(f"    avg RM   : {stats['avg_RM']}")
        ln()

    ln("─" * 72)
    ln("  6. WEIGHTED AVERAGE MEDV  (weight = 1 / CRIM)")
    ln("─" * 72)
    ln(f"  Manual for-loop : {wavg_results['manual']}")
    ln(f"  reduce()        : {wavg_results['reduce']}")
    ln(f"  Unweighted mean : {round(df['MEDV'].mean(), 4)}")
    ln()

  
    ln("─" * 72)
    ln("  7. MANUAL vs PANDAS STATISTICS")
    ln("─" * 72)
    for col in ["CRIM", "RM", "AGE", "MEDV", "PricePerRoom"]:
        if col not in all_stats:
            continue
        ln(f"  Column: {col}")
        manual = all_stats[col]["manual"]
        pandas = all_stats[col]["pandas"]
        for stat in ["mean", "median", "min", "max"]:
            ln(f"    {stat:>8}: manual={manual[stat]}  pandas={pandas[stat]}")
        ln()

    ln("─" * 72)
    ln("  8. MEDV STATS BY HOUSE AGE CATEGORY")
    ln("─" * 72)
    if "by_HouseAgeCategory" in all_stats:
        for cat, stats in sorted(all_stats["by_HouseAgeCategory"].items()):
            ln(f"  {cat:<12}: n={stats['count']:>4}  "
               f"mean={stats['mean']:>7}  median={stats['median']:>7}  "
               f"min={stats['min']:>6}  max={stats['max']:>6}")
    ln()

   
    ln("─" * 72)
    ln("  9. MEDV STATS BY CHARLES RIVER PROXIMITY (CHAS)")
    ln("─" * 72)
    if "by_CHAS" in all_stats:
        for cval, stats in sorted(all_stats["by_CHAS"].items()):
            label = "Bounds river" if cval == 1 else "Not bounding river"
            ln(f"  CHAS={cval} ({label}): n={stats['count']:>4}  "
               f"mean={stats['mean']:>7}  median={stats['median']:>7}")
    ln()

   
    ln("─" * 72)
    ln("  10. KEY FINDINGS")
    ln("─" * 72)

    avg_medv   = round(df["MEDV"].mean(),  2)
    avg_crim   = round(df["CRIM"].mean(),  4)
    avg_rm     = round(df["RM"].mean(),    3)
    high_rm    = int((df["RM"] > 7).sum())
    high_medv  = int((df["MEDV"] > 25).sum())
    chas_pct   = round(100 * int((df["CHAS"] == 1).sum()) / len(df), 1)
    very_old   = int((df["HouseAgeCategory"] == "VeryOld").sum())

    ln(f"  • Mean house price (MEDV)          : ${avg_medv}k")
    ln(f"  • Mean crime rate (CRIM)           : {avg_crim}")
    ln(f"  • Mean rooms per dwelling (RM)     : {avg_rm}")
    ln(f"  • Houses with RM > 7               : {high_rm}  ({100*high_rm//len(df)}%)")
    ln(f"  • Houses with MEDV > $25k          : {high_medv}  ({100*high_medv//len(df)}%)")
    ln(f"  • Houses bounding Charles River    : {chas_pct}%")
    ln(f"  • VeryOld houses (AGE > 70)        : {very_old}  ({100*very_old//len(df)}%)")
    ln(f"  • Weighted avg MEDV (1/CRIM wt)    : ${wavg_results['manual']}k")
    ln()
    ln("=" * 72)
    ln("  END OF REPORT")
    ln("=" * 72)

   
    try:
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.writelines(lines)
        print(f"\n  [OK] Report saved → '{output_path}'")

    except PermissionError:
        print(f"  [ERROR] Cannot write to '{output_path}' – permission denied.")

    except OSError as exc:
        print(f"  [ERROR] OS error while writing report: {exc}")


# =============================================================================
# MAIN  – orchestrates all sections in order
# =============================================================================

def main() -> None:
    """
    Entry point – runs every analytical section in sequence and
    ties the outputs together for the final report.
    """
  
    DATA_PATH   = r"C:\Users\laksh\PycharmProjects\PythonProject\Boston_housing.csv"
    REPORT_PATH = r"C:\Users\laksh\PycharmProjects\PythonProject\boston_housing_analysis_report.txt"

    print("=" * 70)
    print("  BOSTON HOUSING PRICES – STATISTICAL ANALYSIS")
    print("=" * 70)

 
    df = load_dataset(DATA_PATH)

   
    explore_data(df)

    
    df = handle_missing_values(df)

  
    df = create_new_columns(df)


    price_range_search(df, min_price=20.0, max_price=30.0, max_results=10)

   
    neighbourhood_dict = neighbourhood_stats(df)

  
    wavg_results = weighted_average_price(df)

   
    all_stats = statistics_calculation(df)

    
    generate_report(df, neighbourhood_dict, wavg_results, all_stats, REPORT_PATH)

    print("\n" + "=" * 70)
    print("  ANALYSIS COMPLETE")
    print("=" * 70)



if __name__ == "__main__":
    main()