# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 10:13:54 2026

@author: LarkinLab

Compares replicate-level rheological quantities (wide format) for:
  1. each mutant vs WT at the same timepoint (24 hpi, 72 hpi)
  2. 24 hpi vs 72 hpi within each strain (e.g. WT 24 vs WT 72)

Outputs:
  * one Excel file per comparison, in its own folder (as before)
  * one combined Excel file with every comparison stacked in a single table
"""

import os
import pandas as pd
import numpy as np
from scipy import stats

# =========================
# USER SETTINGS
# =========================
path = 'H:/Analysis/In process/Strain sweep'

TIMEPOINTS = ["24", "72"]

strain_dictionary = {
    '1233': 'WT',
    '1234': 'ΔPs',
    '1250': 'ΔpgsB',
    '1480': 'ΔepsA-O',
}
REFERENCE_CODE = '1233'   # strain every mutant is compared against

ALPHA = 0.05

COMBINED_FILE = f"{path}/all_comparisons_rheology_stats.xlsx"


def summary_file(code, time):
    return f"{path}/{code}_{time}hpi_analysis_summary.xlsx"


# =========================
# HELPERS
# =========================
def cliffs_delta(x, y):
    """
    Nonparametric effect size.
    Positive when values in x tend to be larger than values in y.
    """
    x = np.asarray(x)
    y = np.asarray(y)

    greater = sum(i > j for i in x for j in y)
    less = sum(i < j for i in x for j in y)

    return (greater - less) / (len(x) * len(y))


def mean_ci(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)

    if n == 0:
        return np.nan, np.nan
    if n == 1:
        return float(np.mean(x)), float(np.mean(x))

    mean = np.mean(x)
    sem = stats.sem(x, nan_policy="omit")
    ci = sem * stats.t.ppf(1 - alpha/2, n - 1)
    ci_low = mean - ci
    ci_high = mean + ci
    return float(ci_low), float(ci_high)


def ci_nonoverlap(ci1_low, ci1_high, ci2_low, ci2_high):
    """
    Returns True if confidence intervals do NOT overlap.
    """
    return (ci1_high < ci2_low) or (ci2_high < ci1_low)


def safe_welch_p(x1, x2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    x1 = x1[~np.isnan(x1)]
    x2 = x2[~np.isnan(x2)]

    if len(x1) < 2 or len(x2) < 2:
        return np.nan
    return stats.ttest_ind(x1, x2, equal_var=False).pvalue


def compare_mutants_wide(
    file_A,
    file_B,
    label_A="Mutant_A",
    label_B="Mutant_B",
    alpha=0.05
):
    """
    Compare replicate-level rheological quantities
    from two groups (wide format).
    """
    dfA = pd.read_excel(file_A)
    dfB = pd.read_excel(file_B)

    # Identify quantity columns (exclude replicate ID)
    exclude = {'replicate'}
    quantities = sorted(
        set(dfA.columns).intersection(dfB.columns) - exclude
    )

    results = []

    for q in quantities:
        valsA = dfA[q].dropna().values
        valsB = dfB[q].dropna().values

        if len(valsA) < 2 or len(valsB) < 2:
            continue

        ci_lowA, ci_highA = mean_ci(valsA, alpha)
        ci_lowB, ci_highB = mean_ci(valsB, alpha)

        not_overlap = ci_nonoverlap(ci_lowA, ci_highA, ci_lowB, ci_highB)

        p = safe_welch_p(valsA, valsB)

        delta = cliffs_delta(valsA, valsB)

        meanA, meanB = np.mean(valsA), np.mean(valsB)

        results.append({
            "quantity": q,
            f"{label_A}_mean": meanA,
            f"{label_A}_sd": np.std(valsA, ddof=1),
            f"{label_B}_mean": meanB,
            f"{label_B}_sd": np.std(valsB, ddof=1),
            "mean_difference": meanB - meanA,
            "fold_change": meanB / meanA if meanA != 0 else np.nan,
            "p_value": p,
            "statistically_significant": p < alpha,
            "cliffs_delta": delta,
            f"{label_A}_ci_low": ci_lowA,
            f"{label_A}_ci_high": ci_highA,
            f"{label_B}_ci_low": ci_lowB,
            f"{label_B}_ci_high": ci_highB,
            "CI non-overlap": not_overlap
        })

    res_df = pd.DataFrame(results).set_index("quantity")

    # Sort: significant first, then largest effect size (either direction)
    res_df = (
        res_df.assign(_abs_delta=res_df["cliffs_delta"].abs())
        .sort_values(by=["statistically_significant", "_abs_delta"],
                     ascending=[False, False])
        .drop(columns="_abs_delta")
    )

    return res_df


# =========================
# BUILD LIST OF COMPARISONS
# =========================
# Each entry: (comparison type, code_A, time_A, code_B, time_B)
comparisons = []

# 1. each mutant vs WT at the same timepoint
for time in TIMEPOINTS:
    for code in strain_dictionary:
        if code == REFERENCE_CODE:
            continue
        comparisons.append(("vs WT, same timepoint",
                            REFERENCE_CODE, time, code, time))

# 2. 24 hpi vs 72 hpi within each strain
t_a, t_b = TIMEPOINTS[0], TIMEPOINTS[1]
for code in strain_dictionary:
    comparisons.append(("between timepoints", code, t_a, code, t_b))

# =========================
# RUN COMPARISONS
# =========================
combined_rows = []

for comp_type, code_A, time_A, code_B, time_B in comparisons:
    file_A = summary_file(code_A, time_A)
    file_B = summary_file(code_B, time_B)

    missing = [f for f in (file_A, file_B) if not os.path.exists(f)]
    if missing:
        print(f"Skipping {code_A}_{time_A} vs {code_B}_{time_B}: missing {missing}")
        continue

    label_A = f"{strain_dictionary[code_A]}_{time_A}hpi"
    label_B = f"{strain_dictionary[code_B]}_{time_B}hpi"

    comparison = compare_mutants_wide(
        file_A,
        file_B,
        label_A=label_A,
        label_B=label_B,
        alpha=ALPHA
    )

    print(f"\n===== {label_A} vs {label_B} ({comp_type}) =====")
    print(comparison)

    # per-comparison file (same layout as the original script)
    out_dir = f"{path}/{label_A}_vs_{label_B}"
    os.makedirs(out_dir, exist_ok=True)
    comparison.to_excel(f"{out_dir}/{label_A}_vs_{label_B}_rheology_stats.xlsx")

    # long-format copy for the combined table (generic column names)
    long_df = comparison.reset_index()
    long_df.columns = [
        c.replace(f"{label_A}_", "A_").replace(f"{label_B}_", "B_")
        for c in long_df.columns
    ]
    long_df.insert(0, "comparison", comp_type)
    long_df.insert(1, "group_A", label_A)
    long_df.insert(2, "group_B", label_B)
    combined_rows.append(long_df)

if combined_rows:
    combined = pd.concat(combined_rows, ignore_index=True)
    combined.to_excel(COMBINED_FILE, index=False)
    print(f"\nCombined table written to {COMBINED_FILE}")