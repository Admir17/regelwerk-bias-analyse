"""Regelbasiertes Auswahlverfahren ("Regelwerk") und dessen Wirkungsanalyse.

Ein Fall wird markiert, wenn mindestens eine Regel greift. Jede Regel ist eine
benannte Funktion, damit sich ihr Beitrag einzeln auswerten lässt.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.features import occupation_group

Rule = Callable[[pd.DataFrame], pd.Series]

# SCHL >= 21: Bachelor oder höher; WKHP: Arbeitsstunden pro Woche
RULES: dict[str, Rule] = {
    "R1_Hochschule_Vollzeit": lambda d: (d["SCHL"] >= 21) & (d["WKHP"] >= 40),
    "R2_Management_Vollzeit": lambda d: (occupation_group(d["OCCP"]) == "Management")
    & (d["WKHP"] >= 40),
    "R3_Selbstaendig_AG": lambda d: d["COW"] == 7,  # selbständig, inkorporiert
    "R4_Erfahren_Ueberzeit": lambda d: d["AGEP"].between(35, 60) & (d["WKHP"] >= 50),
}


def rule_hits(df: pd.DataFrame, rules: dict[str, Rule] = RULES) -> pd.DataFrame:
    """Boolesche Matrix: eine Spalte pro Regel, True wenn die Regel greift."""
    return pd.DataFrame({name: rule(df).astype(bool) for name, rule in rules.items()},
                        index=df.index)


def apply_rules(df: pd.DataFrame, rules: dict[str, Rule] = RULES) -> pd.Series:
    """True, wenn mindestens eine Regel greift."""
    return rule_hits(df, rules).any(axis=1)


def _precision_recall(y_true: np.ndarray, flagged: np.ndarray) -> tuple[float, float]:
    tp = np.sum(flagged & (y_true == 1))
    precision = tp / flagged.sum() if flagged.sum() else np.nan
    recall = tp / (y_true == 1).sum()
    return precision, recall


def rule_impact(df: pd.DataFrame, y_true: pd.Series,
                rules: dict[str, Rule] = RULES) -> pd.DataFrame:
    """Wirkungsanalyse pro Regel.

    - markiert / precision: wie viele Fälle die Regel allein markiert und wie treffsicher
    - exklusiv: Fälle, die NUR diese Regel markiert
    - delta_*: Veränderung des Gesamtsystems, wenn man die Regel weglässt (leave-one-out)
    """
    hits = rule_hits(df, rules)
    y = y_true.to_numpy()
    all_flag = hits.any(axis=1).to_numpy()
    p_all, r_all = _precision_recall(y, all_flag)

    rows = []
    for name in hits.columns:
        h = hits[name].to_numpy()
        p, r = _precision_recall(y, h)
        others = hits.drop(columns=name).any(axis=1).to_numpy()
        p_wo, r_wo = _precision_recall(y, others)
        rows.append({
            "regel": name,
            "markiert": int(h.sum()),
            "precision": p,
            "recall": r,
            "exklusiv": int((h & ~others).sum()),
            "delta_precision_ohne": p_wo - p_all,
            "delta_recall_ohne": r_wo - r_all,
        })
    out = pd.DataFrame(rows).set_index("regel")
    out.loc["GESAMT"] = [int(all_flag.sum()), p_all, r_all, np.nan, np.nan, np.nan]
    return out
