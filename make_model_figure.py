"""Figur per modell: hur ofta varje modell hittar, rangordnar och missar slutdiagnosen.

Panel A: utfallet för modellens alla 90 körningar (30 fall x 3 körningar).
         Missar ritas till vänster om nollinjen, träffar till höger.
Panel B: varje modells tre körningar på de fall där minst en körning missade
         eller placerade diagnosen på plats 4 eller sämre.

Kör: python make_model_figure.py  ->  model_figure.png, model_figure.pdf
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

from model_data import load_combined

INCLUDE_MEDGEMMA_26B = True
LOCAL_MODELS = {"MedGemma-2-E4B", "MedGemma-2-26B", "GPT-OSS-20B"}

# Utfallsklasser (ordnade). Blå ordinal skala för träffar, röd för miss.
CLASSES = [
    ("Missed", "#ec4647"),
    ("Ranked 1st", "#0f4a96"),
    ("Ranked 2nd–3rd", "#338ced"),
    ("Ranked 4th–10th", "#84b9f3"),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def outcome_class(rank):
    if rank == 0:
        return 0
    if rank == 1:
        return 1
    if rank <= 3:
        return 2
    return 3


combined, models_order, _ = load_combined(INCLUDE_MEDGEMMA_26B)
n_cases = len(combined)


def runs(model):
    return combined[[f"{model}_R{r}" for r in (1, 2, 3)]].values


# --- Sammanfattning per modell -------------------------------------------
stats = {}
for m in models_order:
    v = runs(m)
    found = v > 0
    stats[m] = {
        "missed": int((v == 0).sum()),
        "first": int((v == 1).sum()),
        "top3": int(((v >= 2) & (v <= 3)).sum()),
        "low": int((v >= 4).sum()),
        # Hittad i någon körning men inte i alla: samma fall, olika svar.
        "flip": int((found.any(axis=1) & ~found.all(axis=1)).sum()),
        "identical": int(((v[:, 0] == v[:, 1]) & (v[:, 1] == v[:, 2])).sum()),
        "penalised": float(np.where(v == 0, 11, v).mean()),
    }

# Ordning: färst missar överst; lika antal avgörs av snittrank där miss = 11.
order = sorted(models_order, key=lambda m: (stats[m]["missed"], stats[m]["penalised"]))

# --- Fall för panel B ------------------------------------------------------
all_runs = np.stack([runs(m) for m in models_order], axis=1)  # fall x modell x körning
flat = all_runs.reshape(n_cases, -1)
hard = ((flat == 0) | (flat >= 4)).any(axis=1)
hard_idx = np.where(hard)[0]
hard_idx = sorted(
    hard_idx,
    key=lambda i: (-(flat[i] == 0).sum(), -np.where(flat[i] == 0, 11, flat[i]).mean()),
)
n_easy = int((~hard).sum())
n_all_first = int((flat == 1).all(axis=1).sum())

# --- Rita -----------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})

fig = plt.figure(figsize=(15, 10.5), dpi=300)
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1, 0.42],
                      hspace=0.42, wspace=0.02, left=0.13, right=0.98, top=0.9, bottom=0.2)
ax_a = fig.add_subplot(gs[0, 0])
ax_t = fig.add_subplot(gs[0, 1], sharey=ax_a)
ax_b = fig.add_subplot(gs[1, :])

y = np.arange(len(order))
bar_h = 0.56
n_runs_model = n_cases * 3


def label(m):
    return f"{m}\n{'local, open weights' if m in LOCAL_MODELS else 'cloud API'}"


# Panel A: divergerande staplar
for yi, m in enumerate(order):
    s = stats[m]
    ax_a.barh(yi, -s["missed"], height=bar_h, color=CLASSES[0][1], edgecolor="white", linewidth=1.5)
    left = 0
    for key, (_, col) in zip(("first", "top3", "low"), CLASSES[1:]):
        ax_a.barh(yi, s[key], left=left, height=bar_h, color=col, edgecolor="white", linewidth=1.5)
        left += s[key]
    ax_a.text(-s["missed"] - 0.8, yi, str(s["missed"]), ha="right", va="center",
              fontsize=10, fontweight="bold", color=INK)
    ax_a.text(s["first"] / 2, yi, str(s["first"]), ha="center", va="center",
              fontsize=9.5, color="white", fontweight="bold")

ax_a.axvline(0, color=INK, linewidth=1.2)
ax_a.set_xlim(-16, n_runs_model)
ax_a.set_xticks([-15, -10, -5, 0, 15, 30, 45, 60, 75, 90])
ax_a.set_xticklabels(["15", "10", "5", "0", "15", "30", "45", "60", "75", "90"], fontsize=9)
ax_a.set_xlabel("← runs that missed the final diagnosis      |      runs that included it →   (of 90)",
                fontsize=9.5)
ax_a.set_yticks(y)
ax_a.set_yticklabels([label(m) for m in order], fontsize=10)
for t, m in zip(ax_a.get_yticklabels(), order):
    t.set_fontweight("bold")
ax_a.invert_yaxis()
ax_a.grid(axis="x", color=GRID, linewidth=0.8)
ax_a.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax_a.spines[side].set_visible(False)
ax_a.spines["bottom"].set_color(AXIS)
ax_a.tick_params(axis="y", length=0)
ax_a.set_title("A   Outcome of every run, per model (30 cases × 3 runs = 90)",
               loc="left", fontsize=12.5, fontweight="bold", pad=34)
ax_a.legend(handles=[Patch(color=c, label=l) for l, c in CLASSES], ncol=4, frameon=False,
            loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9.5, handlelength=1.4)

# Tabell bredvid panel A
cols = [("Missed\n(of 90)", "missed", 90), ("Ranked 1st\n(of 90)", "first", 90),
        ("Found in some\nruns, not others\n(cases of 30)", "flip", 30),
        ("Same result\nin all 3 runs\n(cases of 30)", "identical", 30)]
ax_t.set_xlim(0, len(cols))
for ci, (head, key, _) in enumerate(cols):
    ax_t.text(ci + 0.5, -0.62, head, ha="center", va="bottom", fontsize=8.8, color=INK2)
    for yi, m in enumerate(order):
        ax_t.text(ci + 0.5, yi, str(stats[m][key]), ha="center", va="center", fontsize=10.5,
                  fontweight="bold" if key in ("missed", "flip") else "normal")
for yi in range(len(order) - 1):
    ax_t.axhline(yi + 0.5, color=GRID, linewidth=0.8)
ax_t.axis("off")

# Panel B: modell x fall, tre celler per fall
gap = 0.6
x0 = 0.0
xticks, xlabels = [], []
for ci in hard_idx:
    for ri in range(3):
        for yi, m in enumerate(order):
            rank = int(runs(m)[ci, ri])
            cls = outcome_class(rank)
            ax_b.add_patch(Rectangle((x0 + ri, yi - 0.42), 0.9, 0.84,
                                     color=CLASSES[cls][1], linewidth=0))
            if cls == 0:
                ax_b.text(x0 + ri + 0.45, yi, "×", ha="center", va="center",
                          fontsize=10, color="white", fontweight="bold")
            elif cls == 3:
                ax_b.text(x0 + ri + 0.45, yi, str(rank), ha="center", va="center",
                          fontsize=7.5, color=INK)
    xticks.append(x0 + 1.45)
    diag = combined.Diagnosis.iloc[ci].replace("Decompensated liver cirrhosis", "Liver cirrhosis")
    xlabels.append(f"{int(combined.Case.iloc[ci]):02d} {diag}")
    x0 += 3 + gap

ax_b.set_xlim(-0.3, x0 - gap + 0.2)
ax_b.set_ylim(len(order) - 0.5, -0.5)
ax_b.set_yticks(y)
ax_b.set_yticklabels(order, fontsize=10, fontweight="bold")
ax_b.set_xticks(xticks)
ax_b.set_xticklabels(xlabels, rotation=40, ha="right", rotation_mode="anchor", fontsize=9)
ax_b.tick_params(length=0)
for side in ax_b.spines.values():
    side.set_visible(False)
ax_b.set_title(f"B   Each run on the {len(hard_idx)} cases where any run missed the diagnosis "
               "or ranked it 4th or lower (numbers = rank)",
               loc="left", fontsize=12.5, fontweight="bold", pad=10)
fig.text(0.13, 0.065,
         f"Not shown in B: {n_easy} cases where every run of every model ranked the final diagnosis "
         f"in the top 3 ({n_all_first} of them 1st in all {flat.shape[1]} runs). × = missed.\n"
         "Models sorted by number of misses; ties broken by mean rank with a miss counted as 11. "
         "Cases sorted by number of missed runs.",
         fontsize=8.8, color=INK2)

fig.savefig("model_figure.png", dpi=300, bbox_inches="tight")
fig.savefig("model_figure.pdf", bbox_inches="tight")
print("Saved model_figure.png and model_figure.pdf")
