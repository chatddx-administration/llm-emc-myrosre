import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd

from model_data import load_combined

# Växla till True om du vill ha med MedGemma-2-26B (21 körningar), eller False för 6 modeller (18 körningar)
INCLUDE_MEDGEMMA_26B = True

combined, models_order, run_cols = load_combined(INCLUDE_MEDGEMMA_26B)
n_runs = len(run_cols)

# 5. Sortera från lättaste till svåraste fall
combined["misses"] = (combined[run_cols] == 0).sum(axis=1)
combined["hit_mean"] = combined[run_cols].apply(
    lambda row: row[row > 0].mean() if (row > 0).any() else 99.0, axis=1
)

sorted_df = combined.sort_values(
    by=["misses", "hit_mean", "Case"], ascending=[True, True, True]
).reset_index(drop=True)

# 6. Färgskala (0 = mörkgrå, 1 = mörkgrön ... 10 = röd)
colors = [
    "#374151",  # 0: Saknas
    "#15803D",  # 1: 1:a förslag
    "#22C55E",  # 2
    "#86EFAC",  # 3
    "#BEF264",  # 4
    "#FEF08A",  # 5
    "#FDE047",  # 6
    "#FDBA74",  # 7
    "#FB923C",  # 8
    "#F87171",  # 9
    "#DC2626",  # 10: 10:e förslag
]
cmap = ListedColormap(colors)
bounds = np.arange(-0.5, 11.5, 1)
norm = BoundaryNorm(bounds, cmap.N)

# 7. Rita heatmap
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
matrix = sorted_df[run_cols].values
y_labels = [
    f"Fall {row['Case']:02d}: {row['Diagnosis']}  [snitt: {row['hit_mean']:.2f}, miss: {row['misses']}/{n_runs}]"
    for _, row in sorted_df.iterrows()
]
x_labels = [f"R{r}" for _ in models_order for r in [1, 2, 3]]

fig_width = 18 if INCLUDE_MEDGEMMA_26B else 16
fig, ax = plt.subplots(figsize=(fig_width, 13), dpi=300)
im = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")

for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        val = int(matrix[i, j])
        text_color = "white" if val in [0, 1, 9, 10] else "#111827"
        font_weight = "bold" if val in [0, 1] else "normal"
        ax.text(
            j,
            i,
            str(val),
            ha="center",
            va="center",
            color=text_color,
            fontsize=8.3,
            fontweight=font_weight,
        )

ax.set_yticks(np.arange(len(y_labels)))
ax.set_yticklabels(y_labels, fontsize=8.8)
ax.set_xticks(np.arange(len(x_labels)))
ax.set_xticklabels(x_labels, fontsize=8.5)

for idx, m in enumerate(models_order):
    center_x = idx * 3 + 1
    ax.text(
        center_x,
        -1.15,
        m,
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#111827",
    )
    if idx > 0:
        ax.axvline(idx * 3 - 0.5, color="#111827", linewidth=2.0)

tier1_end = (sorted_df["misses"] == 0) & (sorted_df["hit_mean"] <= 1.25)
tier2_end = (sorted_df["misses"] == 0) & (sorted_df["hit_mean"] > 1.25)
n_t1 = tier1_end.sum()
n_t2 = tier2_end.sum()

ax.axhline(n_t1 - 0.5, color="#111827", linestyle="--", linewidth=1.3)
ax.axhline(n_t1 + n_t2 - 0.5, color="#111827", linestyle="-", linewidth=1.8)

ax.set_xticks(np.arange(-0.5, len(x_labels), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(y_labels), 1), minor=True)
ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
ax.tick_params(which="minor", bottom=False, left=False)

cbar = plt.colorbar(im, ax=ax, fraction=0.024, pad=0.02, ticks=range(0, 11))
cbar.ax.set_yticklabels(
    [
        "0 (Saknas)",
        "1 (1:a förslag)",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "10 (10:e förslag)",
    ],
    fontsize=8.5,
)
cbar.set_label(
    "Diagnosrankning (1 = bäst, 10 = sämst i topp 10, 0 = saknas)",
    fontsize=9.5,
    fontweight="bold",
)

plt.title(
    "Diagnosrankning per fall och körning (R1–R3) – sorterat från lättaste till svåraste fall",
    fontsize=13.5,
    fontweight="bold",
    pad=28,
)
plt.tight_layout()

plt.savefig("heatmap_artikel.png", dpi=300, bbox_inches="tight")
plt.savefig("heatmap_artikel.pdf", bbox_inches="tight")
plt.close()
print("Klart! Sparade heatmap_artikel.png och heatmap_artikel.pdf")