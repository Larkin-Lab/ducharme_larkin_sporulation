# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 10:10:20 2026

@author: LarkinLab

Modified from RecoveryAnalysis.py
Plots 24 hpi and 72 hpi recovery metrics side by side on the same subplot
with slight horizontal offset.

Significance annotations (Welch's t-test):
  * ABOVE the data: each mutant vs WT at the same timepoint, shown as brackets
    (solid = 24 hpi, dashed = 72 hpi), stacked so they don't overlap.
  * BELOW the data: 24 hpi vs 72 hpi within each strain, shown as a short
    bracket under that strain's pair of points (in the strain's color).
All p-values are also written to an Excel file.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.lines import Line2D

# =========================
# USER SETTINGS
# =========================
DIR_PATH = 'H:/Analysis/In Process/Recovery'

SAVE_FIGS = True
SAVE_FORMAT = "svg"   # "svg", "png", "pdf", etc.
SAVE_DPI = 300

TIMEPOINTS = ["24", "72"]

FILES_BY_TIME = {
    "24": {
        "WT": f"{DIR_PATH}/WT_recovery24.xlsx",
        "ΔPs": f"{DIR_PATH}/dPs_recovery24.xlsx",
        "ΔpgsB": f"{DIR_PATH}/dpgsB_recovery24.xlsx",
        "ΔepsA-O": f"{DIR_PATH}/deps_recovery24.xlsx",
    },
    "72": {
        "WT": f"{DIR_PATH}/WT_recovery72.xlsx",
        "ΔPs": f"{DIR_PATH}/dPs_recovery72.xlsx",
        "ΔpgsB": f"{DIR_PATH}/dpgsB_recovery72.xlsx",
        "ΔepsA-O": f"{DIR_PATH}/deps_recovery72.xlsx",
    }
}

STRAIN_COLORS = {
    "WT": "#000000",
    "ΔPs": "#1f77b4",
    "ΔpgsB": "#ff7f0e",
    "ΔepsA-O": "#2ca02c",
}

strain_order = ["WT", "ΔPs", "ΔpgsB", "ΔepsA-O"]

phase_order = ["low_1", "high_1", "low_2", "high_2", "low_3"]
baseline_pts = 5

# subplot layout
NROWS = 1
NCOLS = 3

# slight horizontal offset for timepoints
TIME_OFFSETS = {
    "24": -0.14,
    "72":  0.14,
}

# marker shapes for timepoints so the two times are visually distinct
TIME_MARKERS = {
    "24": "o",
    "72": "s",
}

# --- significance bracket settings ---
SHOW_NS = False              # True: draw brackets labelled "ns" for non-significant comparisons
BRACKET_LINESTYLES = {       # line style of the strain-vs-WT brackets (above) for each timepoint
    "24": "-",
    "72": "--",
}
BRACKET_LW = 1.2
BRACKET_GAP_FRAC = 0.06      # gap between data (mean ± CI) and nearest bracket, as fraction of data range
BRACKET_STEP_FRAC = 0.19     # vertical spacing between stacked brackets above the data
BRACKET_TICK_FRAC = 0.025    # length of the bracket end ticks
TEXT_HEIGHT_FRAC = 0.10      # approx. height reserved for star text when setting y-limits
STAR_FONTSIZE = 13

PVALUE_FILE = f"{DIR_PATH}/recovery_pvalues.xlsx"

metric_names = [
    "Initial_Damage", "Recovery_Fraction", "Memory_Index"
]

# =========================
# HELPERS
# =========================
def mean_ci(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)

    if n == 0:
        return np.nan, np.nan
    if n == 1:
        return float(np.mean(x)), 0.0

    mean = np.mean(x)
    sem = stats.sem(x, nan_policy="omit")
    ci = sem * stats.t.ppf(1 - alpha/2, n - 1)
    return float(mean), float(ci)

def phase_mean(df, col, n=3):
    num_points = len(df[col])
    return df[col].iloc[num_points-n:].mean()

def phase_slope(df, col):
    return np.polyfit(df["time_s"], df[col], 1)[0]

def star(p):
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

def sig_label(p):
    """Star string, or 'ns' if SHOW_NS is on and the test could be run."""
    s = star(p)
    if not s and SHOW_NS and np.isfinite(p):
        s = "ns"
    return s

def safe_welch_p(x1, x2):
    x1 = np.asarray(x1, dtype=float)
    x2 = np.asarray(x2, dtype=float)
    x1 = x1[~np.isnan(x1)]
    x2 = x2[~np.isnan(x2)]

    if len(x1) < 2 or len(x2) < 2:
        return np.nan
    return stats.ttest_ind(x1, x2, equal_var=False).pvalue

def get_vals(metric, time, strain):
    return metrics_df.loc[
        (metrics_df["time"] == time) & (metrics_df["strain"] == strain),
        metric
    ].to_numpy(dtype=float)

def draw_bracket(ax, x1, x2, y, tick, label, above=True,
                 linestyle="-", color="black"):
    """
    Draw a bracket from x1 to x2 at height y.
    above=True : ticks point down toward the data, label sits above the bracket.
    above=False: ticks point up toward the data, label sits below the bracket.
    """
    sign = -1 if above else 1
    ax.plot(
        [x1, x1, x2, x2],
        [y + sign*tick, y, y, y + sign*tick],
        color=color, lw=BRACKET_LW, linestyle=linestyle,
        solid_capstyle="butt", clip_on=False
    )
    if label:
        ax.text(
            (x1 + x2) / 2,
            y + (0.2*tick if above else -0.2*tick),
            label,
            ha="center",
            va="bottom" if above else "top",
            fontsize=STAR_FONTSIZE,
            color=color
        )

# =========================
# LOAD DATA
# =========================
# strain_data[time][strain] = list of replicate phase dicts
strain_data = {}

for time in TIMEPOINTS:
    strain_data[time] = {}
    for strain, file in FILES_BY_TIME[time].items():
        xls = pd.ExcelFile(file)
        reps = []
        for sheet in xls.sheet_names:
            df = xls.parse(sheet)
            phases = {
                p: df[df["strain_state"] == p].reset_index(drop=True)
                for p in phase_order
            }
            reps.append(phases)
        strain_data[time][strain] = reps

# =========================
# METRIC CALCULATION
# =========================
metrics = []

for time in TIMEPOINTS:
    for strain, reps in strain_data[time].items():
        for r, phases in enumerate(reps):
            low1, high1, low2, high2, low3 = [phases[p] for p in phase_order]

            Gp_l1 = phase_mean(low1, "Gp", baseline_pts)
            Gp_h1 = phase_mean(high1, "Gp", baseline_pts)
            Gp_l2 = phase_mean(low2, "Gp", baseline_pts)
            Gp_h2 = phase_mean(high2, "Gp", baseline_pts)
            Gp_l3 = phase_mean(low3, "Gp", baseline_pts)

            Gpp_h1 = phase_mean(high1, "Gpp", baseline_pts)
            Gpp_l2 = phase_mean(low2, "Gpp", baseline_pts)

            metrics.append({
                "time": time,
                "strain": strain,
                "rep": r,
                "Initial_Damage": 1 - (Gp_h1 / Gp_l1),
                "Recovery_Fraction": (Gp_l2 - Gp_h1) / (Gp_l1 - Gp_h1),
                "Memory_Index": Gp_l3 / Gp_l1
            })

metrics_df = pd.DataFrame(metrics)

# =========================
# SAVE METRIC MEAN + CI TO EXCEL
# =========================
for time in TIMEPOINTS:
    for strain in strain_order:
        metric_summary_rows = []

        for metric in metric_names:
            vals = get_vals(metric, time, strain)
            m, ci = mean_ci(vals)

            metric_summary_rows.append({
                "metric": metric,
                "mean": m,
                "ci": ci,
                "n": len(vals)
            })

        metric_summary_df = pd.DataFrame(metric_summary_rows)
        out_file = f"{DIR_PATH}/{strain}_{time}_mean_ci.xlsx"
        metric_summary_df.to_excel(out_file, index=False)

# =========================
# PLOTTING
# =========================
fig, axs = plt.subplots(NROWS, NCOLS, figsize=(5*NCOLS, 4*NROWS))
axs = np.atleast_1d(axs).flatten()

pvalue_rows = []   # every comparison, for export

for i, metric in enumerate(metric_names):
    ax = axs[i]

    # ---- summary stats for every (strain, time) point ----
    pts = {}
    for j, strain in enumerate(strain_order):
        for time in TIMEPOINTS:
            vals = get_vals(metric, time, strain)
            m, ci = mean_ci(vals)
            pts[(strain, time)] = {
                "vals": vals,
                "m": m,
                "ci": ci if np.isfinite(ci) else 0.0,
                "x": j + TIME_OFFSETS[time],
            }

    # ---- data extent (mean ± CI) ----
    tops = [p["m"] + p["ci"] for p in pts.values() if np.isfinite(p["m"])]
    bots = [p["m"] - p["ci"] for p in pts.values() if np.isfinite(p["m"])]
    data_top = max(tops) if tops else 1.0
    data_bot = min(bots) if bots else 0.0
    span = data_top - data_bot
    if span == 0:
        span = 0.1 if data_top == 0 else abs(data_top) * 0.1

    gap = BRACKET_GAP_FRAC * span
    step = BRACKET_STEP_FRAC * span
    tick = BRACKET_TICK_FRAC * span
    text_h = TEXT_HEIGHT_FRAC * span

    # ---- points, error bars, dotted 24→72 connector ----
    for strain in strain_order:
        xs, ys = [], []
        for time in TIMEPOINTS:
            p = pts[(strain, time)]
            ax.errorbar(
                p["x"], p["m"], yerr=p["ci"],
                fmt=TIME_MARKERS[time],
                color=STRAIN_COLORS[strain],
                capsize=5,
                markersize=7,
                linestyle=""
            )
            xs.append(p["x"])
            ys.append(p["m"])

        if np.all(np.isfinite(ys)):
            ax.plot(xs, ys, linestyle=":", linewidth=1.5,
                    color=STRAIN_COLORS[strain], alpha=0.8)

    # ---- BELOW: 24 vs 72 hpi within each strain ----
    y_lowest = data_bot
    t_a, t_b = TIMEPOINTS[0], TIMEPOINTS[1]
    for strain in strain_order:
        a, b = pts[(strain, t_a)], pts[(strain, t_b)]
        p = safe_welch_p(a["vals"], b["vals"])
        lab = sig_label(p)

        pvalue_rows.append({
            "metric": metric,
            "comparison": "between timepoints",
            "group_A": f"{strain} {t_a} hpi",
            "group_B": f"{strain} {t_b} hpi",
            "n_A": int(np.sum(np.isfinite(a["vals"]))),
            "n_B": int(np.sum(np.isfinite(b["vals"]))),
            "p_welch": p,
            "stars": star(p),
        })

        if not lab or not (np.isfinite(a["m"]) and np.isfinite(b["m"])):
            continue

        y = min(a["m"] - a["ci"], b["m"] - b["ci"]) - gap
        draw_bracket(ax, a["x"], b["x"], y, tick, lab, above=False,
                     color=STRAIN_COLORS[strain])
        y_lowest = min(y_lowest, y - text_h)

    # ---- ABOVE: each mutant vs WT at the same timepoint (stacked) ----
    y_highest = data_top
    level = 0
    for time in TIMEPOINTS:
        wt = pts[("WT", time)]
        for strain in strain_order:
            if strain == "WT":
                continue
            s = pts[(strain, time)]
            p = safe_welch_p(s["vals"], wt["vals"])
            lab = sig_label(p)

            pvalue_rows.append({
                "metric": metric,
                "comparison": "vs WT, same timepoint",
                "group_A": f"{strain} {time} hpi",
                "group_B": f"WT {time} hpi",
                "n_A": int(np.sum(np.isfinite(s["vals"]))),
                "n_B": int(np.sum(np.isfinite(wt["vals"]))),
                "p_welch": p,
                "stars": star(p),
            })

            if not lab or not (np.isfinite(s["m"]) and np.isfinite(wt["m"])):
                continue

            y = data_top + gap + tick + level * step
            draw_bracket(ax, wt["x"], s["x"], y, tick, lab, above=True,
                         linestyle=BRACKET_LINESTYLES[time])
            y_highest = max(y_highest, y + text_h)
            level += 1

    # ---- y-limits leave room for all brackets ----
    pad = 0.05 * span
    ax.set_ylim(y_lowest - pad, y_highest + pad)

    ax.set_title(metric.replace("_", " "), fontsize=18)
    ax.set_xticks(np.arange(len(strain_order)))
    ax.set_xticklabels(strain_order, rotation=0, fontsize=16)
    ax.tick_params(axis='y', labelsize=16)

    for label, strain in zip(ax.get_xticklabels(), strain_order):
        label.set_color(STRAIN_COLORS[strain])

# remove unused axes if any
for k in range(len(metric_names), len(axs)):
    fig.delaxes(axs[k])

# -----------------------------
# Save p-values
# -----------------------------
pvalue_df = pd.DataFrame(pvalue_rows)
pvalue_df.to_excel(PVALUE_FILE, index=False)

# -----------------------------
# Legend
# -----------------------------
# Each handle shows the timepoint marker plus the line style of that
# timepoint's strain-vs-WT bracket.
time_handles = [
    Line2D([0], [0], marker=TIME_MARKERS[t], linestyle=BRACKET_LINESTYLES[t],
           color="black", label=f"{t} hpi")
    for t in TIMEPOINTS
]

fig.legend(
    handles=time_handles,
    loc="center left",
    bbox_to_anchor=(0.83, 0.50),
    frameon=False,
    fontsize=16,
    handlelength=2.5,
)

plt.tight_layout(rect=[0, 0, 0.86, 1])

if SAVE_FIGS:
    out_path = f"{DIR_PATH}/recovery_metrics_24_72_side_by_side.{SAVE_FORMAT}"
    fig.savefig(out_path, bbox_inches="tight", dpi=SAVE_DPI)

plt.show()
plt.close(fig)