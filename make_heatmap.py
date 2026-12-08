import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np
import pandas as pd

# Växla till True om du vill ha med MedGemma-2-26B (21 körningar), eller False för 6 modeller (18 körningar)
INCLUDE_MEDGEMMA_26B = True

# 1. Läs in molnmodellernas färdiga rankningar (0 = saknas, 1..10 = placering)
df_cloud = pd.read_excel("ai-modeller all runs dutch for paper.xlsx", sheet_name="Blad1")
cloud_cases = df_cloud.iloc[1:31].copy()
cloud_cases.columns = [
    "Case",
    "o3-mini_r1",
    "o3-mini_r2",
    "o3-mini_r3",
    "GPT-4.1_r1",
    "GPT-4.1_r2",
    "GPT-4.1_r3",
    "GPT-5-nano_r1",
    "GPT-5-nano_r2",
    "GPT-5-nano_r3",
    "GPT-5.4_r1",
    "GPT-5.4_r2",
    "GPT-5.4_r3",
]
for col in cloud_cases.columns[1:]:
    cloud_cases[col] = (
        pd.to_numeric(cloud_cases[col], errors="coerce").fillna(0).astype(int)
    )
cloud_cases["Case"] = cloud_cases["Case"].astype(int)

# 2. Läs in fallnamn och fallnummer säkert oavsett antal kolumner i Excel-filen
df_local = pd.read_excel("Lokala modeller med dutch.xlsx", sheet_name="Blad1")
local_cases = df_local.iloc[1:31].copy()

diag_series = local_cases.iloc[:, 0].astype(str).str.strip()
case_series = pd.to_numeric(local_cases.iloc[:, 2], errors="coerce")
if case_series.isna().any():
    case_series = pd.Series(range(1, len(local_cases) + 1), index=local_cases.index)
case_series = case_series.astype(int)

# 3. Poäng för lokala modeller per fall (1..10 = rank, 0 = saknas i topp 10)
gpt_oss_scores = {
    1: [3, 3, 4],
    2: [1, 1, 1],
    3: [2, 1, 1],
    4: [1, 1, 1],
    5: [1, 1, 1],
    6: [1, 2, 2],
    7: [1, 2, 1],
    8: [1, 1, 1],
    9: [3, 2, 3],
    10: [4, 0, 0],
    11: [0, 0, 0],
    12: [1, 1, 1],
    13: [2, 3, 3],
    14: [1, 1, 1],
    15: [0, 0, 0],
    16: [1, 3, 4],
    17: [4, 7, 7],
    18: [1, 1, 1],
    19: [2, 1, 1],
    20: [7, 2, 2],
    21: [1, 1, 3],
    22: [6, 0, 10],
    23: [1, 2, 3],
    24: [1, 1, 1],
    25: [1, 1, 1],
    26: [5, 3, 1],
    27: [1, 1, 1],
    28: [3, 2, 2],
    29: [1, 3, 1],
    30: [2, 1, 2],
}

medgemma_e4b_scores = {
    1: [0, 3, 0],
    2: [0, 2, 1],
    3: [1, 1, 1],
    4: [1, 1, 1],
    5: [1, 1, 1],
    6: [1, 1, 1],
    7: [6, 2, 1],
    8: [1, 1, 1],
    9: [1, 1, 1],
    10: [2, 2, 3],
    11: [0, 0, 0],
    12: [1, 1, 1],
    13: [2, 5, 5],
    14: [1, 1, 1],
    15: [3, 0, 10],
    16: [1, 1, 1],
    17: [3, 2, 4],
    18: [1, 1, 1],
    19: [1, 1, 1],
    20: [3, 1, 1],
    21: [1, 1, 1],
    22: [5, 5, 3],
    23: [2, 2, 2],
    24: [1, 1, 1],
    25: [1, 1, 1],
    26: [3, 0, 6],
    27: [1, 1, 1],
    28: [3, 3, 3],
    29: [2, 3, 2],
    30: [2, 2, 2],
}

medgemma_26b_scores = {
    1: [2, 2, 2],
    2: [1, 1, 1],
    3: [1, 1, 1],
    4: [1, 1, 1],
    5: [1, 1, 1],
    6: [1, 1, 1],
    7: [2, 3, 3],
    8: [1, 2, 1],
    9: [2, 2, 2],
    10: [3, 8, 9],
    11: [0, 0, 0],
    12: [1, 1, 1],
    13: [2, 2, 2],
    14: [1, 1, 1],
    15: [3, 0, 3],
    16: [2, 2, 2],
    17: [0, 2, 2],
    18: [1, 1, 1],
    19: [1, 1, 1],
    20: [1, 1, 1],
    21: [1, 1, 1],
    22: [0, 0, 0],
    23: [4, 4, 4],
    24: [1, 1, 1],
    25: [1, 1, 1],
    26: [4, 2, 2],
    27: [1, 1, 1],
    28: [4, 3, 3],
    29: [2, 1, 1],
    30: [1, 1, 1],
}

# 4. Bygg kombinerad tabell
if INCLUDE_MEDGEMMA_26B:
    models_order = [
        "GPT-5.4",
        "GPT-5-nano",
        "GPT-4.1",
        "o3-mini",
        "MedGemma-2-E4B",
        "MedGemma-2-26B",
        "GPT-OSS-20B",
    ]
else:
    models_order = [
        "GPT-5.4",
        "GPT-5-nano",
        "GPT-4.1",
        "o3-mini",
        "MedGemma-2-E4B",
        "GPT-OSS-20B",
    ]

combined = pd.DataFrame(
    {"Case": case_series.values, "Diagnosis": diag_series.values}
)

for m in ["GPT-5.4", "GPT-5-nano", "GPT-4.1", "o3-mini"]:
    for r in [1, 2, 3]:
        combined[f"{m}_R{r}"] = cloud_cases[f"{m}_r{r}"].values

for r in [1, 2, 3]:
    combined[f"MedGemma-2-E4B_R{r}"] = [
        medgemma_e4b_scores[c][r - 1] for c in combined["Case"]
    ]
    if INCLUDE_MEDGEMMA_26B:
        combined[f"MedGemma-2-26B_R{r}"] = [
            medgemma_26b_scores[c][r - 1] for c in combined["Case"]
        ]
    combined[f"GPT-OSS-20B_R{r}"] = [
        gpt_oss_scores[c][r - 1] for c in combined["Case"]
    ]

run_cols = [f"{m}_R{r}" for m in models_order for r in [1, 2, 3]]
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