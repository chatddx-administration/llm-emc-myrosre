"""Figurer per modell: hur ofta varje modell hittar, rangordnar och missar slutdiagnosen.

Figur A (model_outcomes.png/.pdf): utfallet för modellens alla 90 körningar
         (30 fall x 3 körningar) i procent. Missar till vänster om nollinjen,
         träffar till höger.
Figur B (model_runs_by_case.png/.pdf): varje modells tre körningar på de fall
         där minst en körning missade eller placerade diagnosen på plats 4
         eller sämre.

Kör: python make_model_figure.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np

from model_data import load_combined

INCLUDE_MEDGEMMA_26B = True
LOCAL_MODELS = {"MedGemma-2-E4B", "MedGemma-2-26B", "GPT-OSS-20B"}

# Utfallsklasser (ordnade). Blå ordinal skala för träffar, röd för miss.
# Textfärg i varje fält vald för kontrast mot fältet.
CLASSES = [
    ("Missed", "#ec4647", "white"),
    ("Ranked 1st", "#0f4a96", "white"),
    ("Ranked 2nd–3rd", "#338ced", "#191919"),
    ("Ranked 4th–10th", "#84b9f3", "#191919"),
]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})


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
n_runs = n_cases * 3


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
        "found": int(found.sum()),
        # Hittad i någon körning men inte i alla: samma fall, olika svar.
        "flip": int((found.any(axis=1) & ~found.all(axis=1)).sum()),
        "identical": int(((v[:, 0] == v[:, 1]) & (v[:, 1] == v[:, 2])).sum()),
        "penalised": float(np.where(v == 0, 11, v).mean()),
    }

# Ordning: färst missar överst; lika antal avgörs av snittrank där miss = 11.
order = sorted(models_order, key=lambda m: (stats[m]["missed"], stats[m]["penalised"]))
y = np.arange(len(order))


def pct(n):
    return 100 * n / n_runs


def fmt(n):
    return f"{pct(n):.1f}"


# =========================================================================
# Figur A: utfall per modell, i procent av 90 körningar
# =========================================================================
fig = plt.figure(figsize=(15, 6.4), dpi=300)
gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.42], wspace=0.02,
                      left=0.13, right=0.98, top=0.8, bottom=0.17)
ax = fig.add_subplot(gs[0, 0])
ax_t = fig.add_subplot(gs[0, 1], sharey=ax)
bar_h = 0.62

for yi, m in enumerate(order):
    s = stats[m]
    # Miss: till vänster. Etikett utanför stapeln (stapeln är ofta för smal).
    ax.barh(yi, -pct(s["missed"]), height=bar_h, color=CLASSES[0][1],
            edgecolor="white", linewidth=1.5)
    ax.text(-pct(s["missed"]) - 0.6, yi, fmt(s["missed"]), ha="right", va="center",
            fontsize=9.5, fontweight="bold", color=INK)
    # Träffar: till höger, en etikett per segment.
    left = 0.0
    for key, (_, col, txt) in zip(("first", "top3", "low"), CLASSES[1:]):
        w = pct(s[key])
        ax.barh(yi, w, left=left, height=bar_h, color=col, edgecolor="white", linewidth=1.5)
        ax.text(left + w / 2, yi, fmt(s[key]), ha="center", va="center", fontsize=9,
                color=txt, fontweight="bold" if key == "first" else "normal")
        left += w
    ax.text(left + 0.8, yi, f"{fmt(s['found'])}% found", ha="left", va="center",
            fontsize=9.5, fontweight="bold", color=INK)

ax.axvline(0, color=INK, linewidth=1.2)
ax.set_xlim(-21, 113)
ticks = [-15, -10, -5, 0, 20, 40, 60, 80, 100]
ax.set_xticks(ticks)
ax.set_xticklabels([f"{abs(t)}%" for t in ticks], fontsize=9)
ax.set_xlabel("← % of runs that missed the final diagnosis      |      "
              "% of runs that included it →        (100% = 30 cases × 3 runs = 90 runs)",
              fontsize=9.5)
ax.set_yticks(y)
ax.set_yticklabels(
    [f"{m}\n{'local, open weights' if m in LOCAL_MODELS else 'cloud API'}" for m in order],
    fontsize=10)
for t in ax.get_yticklabels():
    t.set_fontweight("bold")
ax.invert_yaxis()
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.tick_params(axis="y", length=0)
ax.set_title("Outcome of every run, per model (% of 90 runs)",
             loc="left", fontsize=12.5, fontweight="bold", pad=34)
ax.legend(handles=[Patch(color=c, label=l) for l, c, _ in CLASSES], ncol=4, frameon=False,
          loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9.5, handlelength=1.4)

# Tabell bredvid: antal, så procenten kan räknas tillbaka.
cols = [("Missed\n(runs of 90)", "missed"), ("Ranked 1st\n(runs of 90)", "first"),
        ("Found in some\nruns, not others\n(cases of 30)", "flip"),
        ("Same result\nin all 3 runs\n(cases of 30)", "identical")]
ax_t.set_xlim(0, len(cols))
for ci, (head, key) in enumerate(cols):
    ax_t.text(ci + 0.5, -0.62, head, ha="center", va="bottom", fontsize=8.8, color=INK2)
    for yi, m in enumerate(order):
        ax_t.text(ci + 0.5, yi, str(stats[m][key]), ha="center", va="center", fontsize=10.5,
                  fontweight="bold" if key in ("missed", "flip") else "normal")
for yi in range(len(order) - 1):
    ax_t.axhline(yi + 0.5, color=GRID, linewidth=0.8)
ax_t.axis("off")

fig.text(0.13, 0.02,
         "Bar labels are % of 90 runs; segments may not sum exactly to the \"found\" total "
         "because of rounding. Models sorted by number of misses; ties broken by mean rank "
         "with a miss counted as 11.",
         fontsize=8.8, color=INK2)
fig.savefig("model_outcomes.png", dpi=300, bbox_inches="tight")
fig.savefig("model_outcomes.pdf", bbox_inches="tight")
plt.close(fig)

# =========================================================================
# Figur B: varje körning på fallen där modellerna skiljer sig
# =========================================================================
all_runs = np.stack([runs(m) for m in models_order], axis=1)  # fall x modell x körning
flat = all_runs.reshape(n_cases, -1)
hard = ((flat == 0) | (flat >= 4)).any(axis=1)
hard_idx = sorted(
    np.where(hard)[0],
    key=lambda i: (-(flat[i] == 0).sum(), -np.where(flat[i] == 0, 11, flat[i]).mean()),
)
n_easy = int((~hard).sum())
n_all_first = int((flat == 1).all(axis=1).sum())

fig, ax = plt.subplots(figsize=(15, 5.6), dpi=300)
fig.subplots_adjust(left=0.13, right=0.98, top=0.86, bottom=0.3)
gap = 0.6
x0 = 0.0
xticks, xlabels = [], []
for ci in hard_idx:
    for ri in range(3):
        for yi, m in enumerate(order):
            rank = int(runs(m)[ci, ri])
            _, col, txt = CLASSES[outcome_class(rank)]
            ax.add_patch(Rectangle((x0 + ri, yi - 0.42), 0.9, 0.84, color=col, linewidth=0))
            ax.text(x0 + ri + 0.45, yi, "×" if rank == 0 else str(rank),
                    ha="center", va="center", color=txt,
                    fontsize=10 if rank == 0 else 8, fontweight="bold" if rank <= 1 else "normal")
    xticks.append(x0 + 1.45)
    diag = combined.Diagnosis.iloc[ci].replace("Decompensated liver cirrhosis", "Liver cirrhosis")
    xlabels.append(f"{int(combined.Case.iloc[ci]):02d} {diag}")
    x0 += 3 + gap

ax.set_xlim(-0.3, x0 - gap + 0.2)
ax.set_ylim(len(order) - 0.5, -0.5)
ax.set_yticks(y)
ax.set_yticklabels(order, fontsize=10, fontweight="bold")
ax.set_xticks(xticks)
ax.set_xticklabels(xlabels, rotation=40, ha="right", rotation_mode="anchor", fontsize=9)
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_title(f"Rank of the final diagnosis in each run, on the {len(hard_idx)} cases where any "
             "run missed it or ranked it 4th or lower", loc="left", fontsize=12.5,
             fontweight="bold", pad=34)
ax.legend(handles=[Patch(color=c, label=l) for l, c, _ in CLASSES], ncol=4, frameon=False,
          loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9.5, handlelength=1.4)
fig.text(0.13, 0.02,
         f"Three cells per case = runs 1–3. Number = rank of the final diagnosis; × = missed. "
         f"Not shown: {n_easy} cases where every run of every model ranked it in the top 3 "
         f"({n_all_first} of them 1st in all {flat.shape[1]} runs).\n"
         "Models sorted as in the outcome figure. Cases sorted by number of missed runs.",
         fontsize=8.8, color=INK2)
fig.savefig("model_runs_by_case.png", dpi=300, bbox_inches="tight")
fig.savefig("model_runs_by_case.pdf", bbox_inches="tight")
plt.close(fig)

print("Saved model_outcomes.png/.pdf and model_runs_by_case.png/.pdf")
