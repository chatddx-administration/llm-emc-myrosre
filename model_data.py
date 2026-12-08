"""Gemensam data för figurerna: rankning per fall, modell och körning.

0 = korrekt diagnos saknas, 1..10 = placering i differentialdiagnoslistan.
Molnmodellerna läses från Excel; de lokala modellernas rankningar är
handkodade från råsvaren i "Lokala modeller med dutch.xlsx".
"""

import pandas as pd


def load_combined(include_medgemma_26b=True):
    """Returnerar (combined, models_order, run_cols)."""
    INCLUDE_MEDGEMMA_26B = include_medgemma_26b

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
    return combined, models_order, run_cols


LOCAL_MODELS = {"MedGemma-2-E4B", "MedGemma-2-26B", "GPT-OSS-20B"}


def model_runs(combined, model):
    """Rankningar för en modell: matris fall x 3 körningar."""
    return combined[[f"{model}_R{r}" for r in (1, 2, 3)]].values


def model_order(combined, models_order):
    """Gemensam modellordning för alla figurer.

    Färst missar först; lika antal avgörs av snittrank där miss = 11.
    """

    def key(m):
        v = model_runs(combined, m)
        return ((v == 0).sum(), (v + 11 * (v == 0)).mean())

    return sorted(models_order, key=key)
