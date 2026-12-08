"""Delstudie A: träffsäkerhet (top-k) och reproducerbarhet per modell.

Figur 1 (topk_accuracy.png/.pdf): andel körningar där slutdiagnosen fanns bland
         modellens k första förslag, k = 1..10. En panel per modell; övriga
         modeller i grått som jämförelse. Skuggat band = 95 % KI, bootstrap
         över fall (fallets tre körningar följer med som en enhet).
Figur 2 (reproducibility.png/.pdf): hur modellens tre körningar av samma fall
         stämde överens, fördelat på de 30 fallen.
Figur 3 (accuracy_vs_reproducibility.png/.pdf): träffsäkerhet mot
         reproducerbarhet, en punkt per modell, med 95 % KI på båda axlarna.

Kör: python make_accuracy_reproducibility.py
"""

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from model_data import LOCAL_MODELS, load_combined, model_order, model_runs

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ACCENT, CONTEXT = "#0f4a96", "#c9c9c9"
N_BOOT, SEED = 5000, 20261208
KS = np.arange(1, 11)

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

combined, models_order, _ = load_combined(True)
order = model_order(combined, models_order)
n_cases = len(combined)


def kind(m):
    return "local, open weights" if m in LOCAL_MODELS else "cloud API"


def topk_curve(v):
    """% av körningar med diagnosen på plats <= k (miss = 0 räknas aldrig)."""
    found = v > 0
    return np.array([100 * (found & (v <= k)).mean() for k in KS])


# --- Top-k med bootstrap-KI över fall ------------------------------------
rng = np.random.default_rng(SEED)
boot_idx = rng.integers(0, n_cases, size=(N_BOOT, n_cases))
curves, lo, hi = {}, {}, {}
for m in order:
    v = model_runs(combined, m)
    curves[m] = topk_curve(v)
    # Andel per fall och k, sedan medel över de dragna fallen.
    per_case = np.stack([((v > 0) & (v <= k)).mean(axis=1) for k in KS], axis=1)  # fall x k
    boots = 100 * per_case[boot_idx].mean(axis=1)  # N_BOOT x k
    lo[m], hi[m] = np.percentile(boots, [2.5, 97.5], axis=0)

fig, axes = plt.subplots(2, 4, figsize=(15, 8), dpi=300, sharex=True, sharey=True)
fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.11, wspace=0.12, hspace=0.38)
for ax, m in zip(axes.flat, order):
    for other in order:
        if other != m:
            ax.plot(KS, curves[other], color=CONTEXT, linewidth=1.2, zorder=1)
    ax.fill_between(KS, lo[m], hi[m], color=ACCENT, alpha=0.13, linewidth=0, zorder=2)
    ax.plot(KS, curves[m], color=ACCENT, linewidth=2.2, zorder=3)
    ax.plot(KS, curves[m], "o", color=ACCENT, markersize=5, markeredgecolor="white",
            markeredgewidth=1.2, zorder=4)
    halo = [pe.withStroke(linewidth=3, foreground="white")]
    for k, ha, va, off in ((1, "left", "top", (7, -6)), (3, "left", "top", (6, -6)),
                           (10, "center", "bottom", (0, 7))):
        val = curves[m][k - 1]
        ax.annotate(f"{val:.1f}%", (k, val), textcoords="offset points", xytext=off,
                    ha=ha, va=va, fontsize=9, fontweight="bold", color=INK,
                    path_effects=halo, zorder=5)
    ax.set_title(f"{m}\n", loc="left", fontsize=11, fontweight="bold", pad=2)
    ax.text(0, 1.02, kind(m), transform=ax.transAxes, fontsize=8.8, color=INK2)
    ax.set_ylim(20, 105)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels([f"{t}%" for t in (20, 40, 60, 80, 100)], fontsize=8.5)
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS], fontsize=8.5)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(length=0)
for ax in axes[-1, :]:
    ax.set_xlabel("k (diagnosis within the first k suggestions)", fontsize=9)
for ax in axes[:, 0]:
    ax.set_ylabel("% of 90 runs", fontsize=9.5)

# Sista rutan: läsanvisning.
key = axes.flat[-1]
key.cla()
key.axis("off")
key.text(0, 0.95, "How to read", fontsize=10.5, fontweight="bold", va="top",
         transform=key.transAxes)
key.text(0, 0.82,
         "Each point: % of the model's 90 runs\n"
         "(30 cases × 3) where the final diagnosis\n"
         "was among its first k suggestions.\n\n"
         "k = 1: ranked first.\n"
         "k = 10: included at all.\n\n"
         "Blue band: 95% confidence interval,\n"
         f"bootstrap over cases ({N_BOOT:,} resamples;\n"
         "a case's 3 runs stay together).\n\n"
         "Grey lines: the other six models.",
         fontsize=9, color=INK2, va="top", linespacing=1.35, transform=key.transAxes)

fig.suptitle("Top-k accuracy per model: diagnosis among the first k suggestions",
             x=0.07, ha="left", fontsize=13, fontweight="bold")
fig.text(0.07, 0.915, "Panels ordered by number of missed runs (fewest first). "
         "Y-axis starts at 20%.", fontsize=9, color=INK2)
fig.savefig("topk_accuracy.png", dpi=300, bbox_inches="tight")
fig.savefig("topk_accuracy.pdf", bbox_inches="tight")
plt.close(fig)

# --- Reproducerbarhet ------------------------------------------------------
REPRO = [
    ("Same rank in all 3 runs", "#0f4a96", "white"),
    ("Found in all 3 runs, rank varied", "#84b9f3", INK),
    ("Found in some runs, missed in others", "#f2a600", "#0b0b0b"),
    ("Missed in all 3 runs", "#ec4647", "white"),
]


def repro_class(row):
    found = row > 0
    if found.all():
        return 0 if (row == row[0]).all() else 1
    return 2 if found.any() else 3


counts = {}
for m in order:
    cls = np.array([repro_class(r) for r in model_runs(combined, m)])
    counts[m] = [int((cls == c).sum()) for c in range(len(REPRO))]

fig, ax = plt.subplots(figsize=(13, 5.6), dpi=300)
fig.subplots_adjust(left=0.17, right=0.97, top=0.8, bottom=0.23)
y = np.arange(len(order))
for yi, m in enumerate(order):
    left = 0.0
    for c, (_, col, txt) in enumerate(REPRO):
        n = counts[m][c]
        if n == 0:
            continue
        w = 100 * n / n_cases
        ax.barh(yi, w, left=left, height=0.62, color=col, edgecolor="white", linewidth=1.5)
        ax.text(left + w / 2, yi, f"{w:.1f}", ha="center", va="center", fontsize=9.5,
                color=txt, fontweight="bold")
        left += w
ax.set_xlim(0, 100)
ax.set_xticks(range(0, 101, 10))
ax.set_xticklabels([f"{t}%" for t in range(0, 101, 10)], fontsize=9)
ax.set_xlabel(f"% of cases (100% = all {n_cases} cases; one case = {100 / n_cases:.1f}%)",
              fontsize=9.5)
ax.set_yticks(y)
ax.set_yticklabels([f"{m}\n{kind(m)}" for m in order], fontsize=10, color=INK)
for t in ax.get_yticklabels():
    t.set_fontweight("bold")
ax.invert_yaxis()
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.tick_params(axis="y", length=0)
ax.set_title("Reproducibility: how each model's 3 runs of the same case agreed",
             loc="left", fontsize=12.5, fontweight="bold", pad=34)
ax.legend(handles=[Patch(color=c, label=l) for l, c, _ in REPRO], ncol=4, frameon=False,
          loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9.2, handlelength=1.4)
fig.text(0.17, 0.02,
         "Dark blue = final diagnosis at the same rank in every run. "
         "Light blue = always found, at different ranks.\n"
         "Amber = rerunning the same case decided whether the diagnosis appeared at all. "
         "Red = reproducible but wrong.\n"
         "Bar labels are % of the model's 30 cases. "
         "Models in the same order as the other figures (fewest missed runs first).",
         fontsize=8.8, color=INK2)
fig.savefig("reproducibility.png", dpi=300, bbox_inches="tight")
fig.savefig("reproducibility.pdf", bbox_inches="tight")
plt.close(fig)

# --- Träffsäkerhet mot reproducerbarhet -----------------------------------
# Reproducerbarhet = andel fall där alla tre körningarna gav exakt samma utfall
# (samma rank, eller missad alla tre gångerna). Korrekthet mäts på x-axeln,
# så ett konsekvent fel räknas här som reproducerbart.
CLOUD_C, LOCAL_C = "#257de0", "#f47230"
repro, r_lo, r_hi = {}, {}, {}
for m in order:
    v = model_runs(combined, m)
    same = ((v[:, 0] == v[:, 1]) & (v[:, 1] == v[:, 2])).astype(float)
    repro[m] = 100 * same.mean()
    boots = 100 * same[boot_idx].mean(axis=1)
    r_lo[m], r_hi[m] = np.percentile(boots, [2.5, 97.5])

# Etikettplacering (punkter, offset) per panel, satt för hand mot överlapp.
LABEL_OFFSETS = {
    0: {"GPT-5-nano": (9, -3), "GPT-5.4": (-9, -12), "GPT-4.1": (9, 6),
        "MedGemma-2-26B": (-9, 6), "MedGemma-2-E4B": (-9, 0), "GPT-OSS-20B": (-9, 0),
        "o3-mini": (9, -8)},
    9: {"GPT-5-nano": (-9, 0), "GPT-5.4": (9, -10), "GPT-4.1": (-9, 6),
        "MedGemma-2-26B": (-9, 6), "MedGemma-2-E4B": (-9, 0), "GPT-OSS-20B": (9, 0),
        "o3-mini": (9, 0)},
}
PANELS = [(0, "Ranked first (top-1)", (25, 85)), (9, "Included at all (top-10)", (70, 101))]

fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), dpi=300, sharey=True)
fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.2, wspace=0.08)
halo = [pe.withStroke(linewidth=3, foreground="white")]
for ax, (ki, xlabel, xlim) in zip(axes, PANELS):
    for m in order:
        x, yv = curves[m][ki], repro[m]
        col = LOCAL_C if m in LOCAL_MODELS else CLOUD_C
        ax.plot([lo[m][ki], hi[m][ki]], [yv, yv], color=col, alpha=0.28, linewidth=1.3,
                zorder=1, solid_capstyle="butt")
        ax.plot([x, x], [r_lo[m], r_hi[m]], color=col, alpha=0.28, linewidth=1.3, zorder=1,
                solid_capstyle="butt")
        ax.plot(x, yv, "s" if m in LOCAL_MODELS else "o", color=col, markersize=10,
                markeredgecolor="white", markeredgewidth=2, zorder=3)
        dx, dy = LABEL_OFFSETS[ki][m]
        ax.annotate(m, (x, yv), textcoords="offset points", xytext=(dx, dy),
                    ha="left" if dx > 0 else "right", va="center", fontsize=9.5,
                    fontweight="bold", color=INK, path_effects=halo, zorder=4)
    ax.set_xlim(*xlim)
    ax.set_ylim(15, 100)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda t, _: f"{t:.0f}%"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda t, _: f"{t:.0f}%"))
    ax.tick_params(length=0, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.set_xlabel(f"Accuracy: % of 90 runs, final diagnosis {xlabel.split(' (')[0].lower()}",
                  fontsize=9.5)
    ax.set_title(xlabel, loc="left", fontsize=11.5, fontweight="bold", pad=8)
    ax.text(0.98, 0.98, "more accurate →\nmore reproducible ↑", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.8, color=INK2, linespacing=1.4)
axes[0].set_ylabel("Reproducibility: % of 30 cases with the\nsame outcome in all 3 runs",
                   fontsize=9.5)
fig.suptitle("Accuracy vs reproducibility, per model", x=0.07, ha="left",
             fontsize=13, fontweight="bold")
fig.legend(handles=[
    plt.Line2D([], [], marker="o", linestyle="", color=CLOUD_C, markersize=9, label="Cloud API"),
    plt.Line2D([], [], marker="s", linestyle="", color=LOCAL_C, markersize=9,
               label="Local, open weights")],
    ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.065, 0.925), fontsize=9.5)
fig.text(0.07, 0.03,
         "Lines through each point: 95% confidence intervals, bootstrap over cases "
         f"({N_BOOT:,} resamples; a case's 3 runs stay together). The x-axes do not start at 0.\n"
         "Same outcome = same rank in all 3 runs, or missed in all 3; correctness is on the x-axis, "
         "so a consistent miss counts as reproducible here.",
         fontsize=8.8, color=INK2)
fig.savefig("accuracy_vs_reproducibility.png", dpi=300, bbox_inches="tight")
fig.savefig("accuracy_vs_reproducibility.pdf", bbox_inches="tight")
plt.close(fig)

print("Saved topk_accuracy, reproducibility and accuracy_vs_reproducibility (.png/.pdf)")
for m in order:
    print(f"  {m:15} top1 {curves[m][0]:5.1f} [{lo[m][0]:5.1f}-{hi[m][0]:5.1f}]  "
          f"top3 {curves[m][2]:5.1f}  top10 {curves[m][9]:5.1f} [{lo[m][9]:5.1f}-{hi[m][9]:5.1f}]  "
          f"repro {counts[m]}  same outcome {repro[m]:.1f} [{r_lo[m]:.1f}-{r_hi[m]:.1f}]")
