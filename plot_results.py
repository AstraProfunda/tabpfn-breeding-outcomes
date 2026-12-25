"""Rebuild the two documentation figures from the published aggregate CSV.

No model inference, private records, or network access is required.
Run: python plot_results.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
with (ROOT / "aggregate_metrics.csv").open(newline="", encoding="utf-8") as f:
    rows = {(r["model"], r["feature_set"]): r for r in csv.DictReader(f)}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.edgecolor": "#8995a1",
    "axes.labelcolor": "#263744",
    "xtick.color": "#526372",
    "ytick.color": "#263744",
    "svg.fonttype": "none",
    "svg.hashsalt": "tabpfn-breeding-outcomes-v1",
    "savefig.facecolor": "white",
})
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)
MODELS = [("regularized", "Regularized", "#8797a4"),
          ("forest", "Random forest", "#d17c29"),
          ("tabpfn", "TabPFN-v2", "#187994")]

def bars(ax, values, names, colors, limit, title, unit, panel):
    y = range(len(values))
    ax.barh(y, values, color=colors, height=0.55)
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.set_xlim(0, limit)
    ax.set_title(f"{panel}   {title}", loc="left", fontweight="bold",
                 fontsize=12, pad=10, color="#172f3f")
    ax.set_xlabel(unit, fontsize=10)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(axis="y", length=0)
    for j, v in enumerate(values):
        ax.text(v + limit * 0.025, j, f"{v:.3f}", va="center",
                color="#172f3f", fontsize=10, fontweight="bold")

def save(fig, name):
    fig.savefig(FIGURES / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)

names = [m[1] for m in MODELS]
colors = [m[2] for m in MODELS]
panels = [
    ("brier", 0.055, "Nest success", "Brier score", "A"),
    ("conditional_mae", 0.70, "Successful nests", "Count MAE (fledglings)", "B"),
    ("joint_mae", 0.80, "All nests", "Count MAE (fledglings)", "C"),
    ("macro_group_conditional_mae", 0.60, "Successful nests, group-weighted",
     "Mean group MAE (fledglings)", "D"),
]
fig, axes = plt.subplots(2, 2, figsize=(11, 6.25))
fig.subplots_adjust(left=.16, right=.97, top=.81, bottom=.20, wspace=.52, hspace=.75)
fig.text(.045, .95, "Prediction under spatial holdout", fontsize=20,
         fontweight="bold", color="#172f3f")
fig.text(.045, .895, "84 nests · 10 spatial groups · full feature set · lower is better",
         fontsize=11, color="#526372")
for ax, (key, limit, title, unit, panel) in zip(axes.flat, panels):
    values = [float(rows[m[0], "full"][key]) for m in MODELS]
    bars(ax, values, names, colors, limit, title, unit, panel)
fig.text(.045, .045,
         "A–C: pooled out-of-fold predictions (B: 63 successful nests). D: equal weight to groups with successful nests.\n"
         "Source: aggregate_metrics.csv. Point estimates only; no uncertainty intervals were calculated here.",
         fontsize=9, color="#526372", linespacing=1.45)
save(fig, "spatial-holdout")

features = [("environment", "Environment"),
            ("structure", "+ Nest structure"),
            ("full", "+ Concealment"),
            ("concealment_only", "Concealment only")]
fnames = [f[1] for f in features]
fcolors = ["#9aa9b4", "#7c9db0", "#187994", "#5b7e75"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
fig.subplots_adjust(left=.17, right=.97, top=.75, bottom=.25, wspace=.52)
fig.text(.045, .93, "Which inputs matter for TabPFN-v2?", fontsize=20,
         fontweight="bold", color="#172f3f")
fig.text(.045, .845, "Same 10 held-out spatial groups · lower is better",
         fontsize=11, color="#526372")
for ax, key, limit, title, unit, panel in [
    (axes[0], "brier", .26, "Nest success", "Brier score", "A"),
    (axes[1], "conditional_mae", .94, "Successful nests", "Count MAE (fledglings)", "B"),
]:
    values = [float(rows["tabpfn", f[0]][key]) for f in features]
    bars(ax, values, fnames, fcolors, limit, title, unit, panel)
fig.text(.045, .065,
         "Environment: year, laying date and vegetation/productivity indicators. Structure adds nest and habitat type.\n"
         "Feature comparisons are observational. Source: aggregate_metrics.csv.",
         fontsize=9, color="#526372", linespacing=1.45)
save(fig, "tabpfn-feature-comparison")

