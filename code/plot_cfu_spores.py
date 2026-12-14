"""
Total CFUs and spore percentages for WT and matrix mutants at 24 h and 72 h,
with significance stars from Welch's t-tests.

Usage:
    Set XLSX_PATH (and font sizes in FONT) below, then run
        python plot_cfu_spores.py
    or override the path from the command line:
        python plot_cfu_spores.py path/to/CFU_counts.xlsx -o my_figure

Statistics
----------
* Brackets : 24 h vs 72 h within each strain.
* Stars above a marker : that mutant vs WT at the same time point.
* Test: Welch's two-sided t-test (n = 3 replicates per group).
  CFUs are tested on log10 values (they are plotted on a log axis and
  are roughly log-normal); spore fractions are tested on the raw values.
* Stars: * p<0.05, ** p<0.01, *** p<0.001. Non-significant results are
  hidden by default (set SHOW_NS = True to print "ns").
* With n = 3 per group, these p-values are uncorrected for multiple
  comparisons. Set CORRECTION = "holm" to apply Holm-Bonferroni within
  each panel.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

# --------------------------------------------------------------------------
# Input / output  (edit these)
# --------------------------------------------------------------------------
XLSX_PATH = r"H:/Data/CFU_counts.xlsx"        # path to the Excel file
OUT_NAME = r"H:/Analysis/In process/Spores/figure_cfu_spores"       # output name, without extension

# --------------------------------------------------------------------------
# Font sizes (points)  (edit these)
# --------------------------------------------------------------------------
FONT = {
    "axis_label":   16,   # y-axis titles
    "tick_x":       15,   # strain names under the x-axis
    "tick_y":       15,   # numbers on the y-axis
    "legend":       15,   # "24 hours" / "72 hours"
    "stars":        13,   # significance stars
    "panel_letter": 26,   # "A", "B"
    "caption":      0,   # note under the figure (set to 0 to hide it)
}

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
# sheet prefix -> (axis label, colour). Order = x-axis order.
STRAINS = {
    "WT":      ("WT",            "black"),
    "Spore-":  (r"$\Delta$Ps",    "#3a75c4"),
    "PGA-":    (r"$\Delta$pgsB",  "#ef7c1a"),
    "EPS-":    (r"$\Delta$epsA-O", "#3aa13a"),
}
# Strains left out of the spore-percentage panel (sporulation-deficient)
EXCLUDE_FROM_SPORES = {"Spore-"}

TIMES = [24, 72]
MARKERS = {24: "o", 72: "s"}
OFFSET = {24: -0.15, 72: 0.15}   # horizontal offset of each time point

SHOW_REPLICATES = True   # faint individual replicate points
SHOW_NS = False          # print "ns" for non-significant comparisons
CORRECTION = None        # None or "holm"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.linewidth": 1.0,
    "xtick.major.size": 5, "ytick.major.size": 5,
    "ytick.minor.size": 3,
    "pdf.fonttype": 42, "svg.fonttype": "none",   # editable text
})


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load(path):
    """Return {(strain, time): DataFrame of replicate rows}."""
    sheets = pd.read_excel(path, sheet_name=None)
    data = {}
    for strain in STRAINS:
        for t in TIMES:
            df = sheets[f"{strain}_{t}"]
            reps = df[pd.to_numeric(df["Replicate"], errors="coerce").notna()]
            data[(strain, t)] = pd.DataFrame({
                "cfu": reps["N_CFU all"].astype(float).values,
                "spore_pct": 100 * reps["% spores"].astype(float).values,
            })
    return data


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def welch_p(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a.var(), 0) and np.allclose(b.var(), 0):
        return 1.0 if np.allclose(a.mean(), b.mean()) else 0.0
    return stats.ttest_ind(a, b, equal_var=False).pvalue


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns" if SHOW_NS else ""


def run_tests(data, key, strains, transform):
    """Returns (within, vs_wt) dicts of p-values, optionally Holm-corrected."""
    tests = []
    for s in strains:  # 24 h vs 72 h within strain
        tests.append((("time", s),
                      welch_p(transform(data[(s, 24)][key]),
                              transform(data[(s, 72)][key]))))
    for s in strains:  # mutant vs WT at same time
        if s == "WT":
            continue
        for t in TIMES:
            tests.append((("wt", s, t),
                          welch_p(transform(data[(s, t)][key]),
                                  transform(data[("WT", t)][key]))))
    pvals = [p for _, p in tests]
    if CORRECTION == "holm":
        pvals = holm(pvals)
    within, vs_wt = {}, {}
    for (label, _), p in zip(tests, pvals):
        if label[0] == "time":
            within[label[1]] = p
        else:
            vs_wt[(label[1], label[2])] = p
    return within, vs_wt


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def draw_panel(ax, data, key, strains, log=False):
    transform = np.log10 if log else (lambda x: np.asarray(x, float))
    within, vs_wt = run_tests(data, key, strains, transform)

    # helpers to move "up" by a fixed visual distance on lin or log axes
    def up(y, frac):
        if log:
            return y * 10 ** (frac * np.log10(ax.get_ylim()[1] / ax.get_ylim()[0]))
        return y + frac * (ax.get_ylim()[1] - ax.get_ylim()[0])

    tops = {}
    for i, s in enumerate(strains):
        _, color = STRAINS[s]
        for t in TIMES:
            v = data[(s, t)][key].values
            x = i + OFFSET[t]
            mean, sd = v.mean(), v.std(ddof=1)
            if SHOW_REPLICATES:
                # replicates sit just outside the mean marker
                ax.scatter(np.full(len(v), x + 0.09 * np.sign(OFFSET[t])), v,
                           s=14, marker=MARKERS[t], facecolor="none",
                           edgecolor=color, alpha=0.45, lw=0.9, zorder=2)
            ax.errorbar(x, mean, yerr=sd, fmt=MARKERS[t], color=color,
                        ms=8, capsize=4, elinewidth=1.4, capthick=1.4,
                        zorder=3)
            tops[(s, t)] = max(mean + sd, v.max())

    ax.set_xticks(range(len(strains)))
    ax.set_xticklabels([STRAINS[s][0] for s in strains])
    ax.tick_params(axis="x", which="both", labelsize=FONT["tick_x"])
    ax.tick_params(axis="y", which="both", labelsize=FONT["tick_y"])
    for lbl, s in zip(ax.get_xticklabels(), strains):
        lbl.set_color(STRAINS[s][1])
    ax.set_xlim(-0.6, len(strains) - 0.4)

    # --- stars vs WT, directly above the error bar ----------------------
    star_tops = dict(tops)
    for (s, t), p in vs_wt.items():
        txt = stars(p)
        if not txt:
            continue
        y = up(tops[(s, t)], 0.015)
        ax.text(OFFSET[t] + strains.index(s), y, txt, ha="center",
                va="bottom", fontsize=FONT["stars"], color="0.15")
        star_tops[(s, t)] = up(y, 0.05)

    # --- brackets 24 h vs 72 h -------------------------------------------
    for s, p in within.items():
        txt = stars(p)
        if not txt:
            continue
        i = strains.index(s)
        y = up(max(star_tops[(s, 24)], star_tops[(s, 72)]), 0.04)
        h = up(y, 0.02)
        x1, x2 = i + OFFSET[24], i + OFFSET[72]
        ax.plot([x1, x1, x2, x2], [y, h, h, y], color="0.15", lw=1.1)
        ax.text((x1 + x2) / 2, up(h, 0.005), txt, ha="center", va="bottom",
                fontsize=FONT["stars"], color="0.15")

    return within, vs_wt


def report(name, within, vs_wt):
    print(f"\n{name}  (Welch t-test{', Holm-corrected' if CORRECTION else ''})")
    for s, p in within.items():
        print(f"  {s:7s} 24h vs 72h : p = {p:.3g} {stars(p) or 'ns'}")
    for (s, t), p in vs_wt.items():
        print(f"  {s:7s} vs WT @{t}h : p = {p:.3g} {stars(p) or 'ns'}")


def main():
    # Paths come from XLSX_PATH / OUT_NAME above; command-line values,
    # if given, override them.
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", nargs="?", default=XLSX_PATH)
    ap.add_argument("-o", "--out", default=OUT_NAME)
    args = ap.parse_args()

    data = load(args.xlsx)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 5.6),
                                   gridspec_kw={"wspace": 0.28})

    # Panel A: total CFUs
    axA.set_yscale("log")
    axA.set_ylim(1e9, 1.5e11)
    axA.set_ylabel("Total CFUs (a.u.)", fontsize=FONT["axis_label"])
    a = draw_panel(axA, data, "cfu", list(STRAINS), log=True)
    axA.legend(handles=[Line2D([], [], marker=MARKERS[t], ls="none",
                               color="black", ms=7, label=f"{t} hours")
                        for t in TIMES],
               loc="lower right", frameon=True, handletextpad=0.4,
               fontsize=FONT["legend"])

    # Panel B: spore percentage
    axB.set_ylim(0, 115)
    axB.set_yticks(range(0, 101, 20))
    axB.set_ylabel("Spore percentage (%)", fontsize=FONT["axis_label"])
    spore_strains = [s for s in STRAINS if s not in EXCLUDE_FROM_SPORES]
    b = draw_panel(axB, data, "spore_pct", spore_strains, log=False)
    axB.spines["top"].set_visible(True)

    for ax, letter in [(axA, "A"), (axB, "B")]:
        ax.text(-0.14, 1.02, letter, transform=ax.transAxes,
                fontsize=FONT["panel_letter"], va="bottom", ha="left")

    if FONT["caption"] > 0:
        fig.text(0.5, -0.03,
                 "Mean ± SD, n = 3. Brackets: 24 h vs 72 h; stars above a point: "
                 "vs WT at the same time (Welch's t-test; CFUs on log10). "
                 "* p<0.05, ** p<0.01, *** p<0.001",
                 ha="center", fontsize=FONT["caption"], color="0.35")

    report("Total CFUs", *a)
    report("Spore %", *b)

    for ext in ("pdf", "svg"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight")
    print(f"\nSaved {args.out}.pdf / .svg")


if __name__ == "__main__":
    main()
