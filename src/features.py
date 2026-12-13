"""Feature-Aufbereitung: Rohcodes aus dem ACS PUMS in lesbare Gruppen übersetzen.

Codes gemäss ACS PUMS Data Dictionary 2018. Gruppierungen bewusst grob, damit
die logistische Regression stabil und interpretierbar bleibt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# OCCP (Berufscode, 2018er Klassifikation) -> SOC-Hauptgruppen, Intervalle [a, b)
_OCC_BINS = [0, 500, 1000, 1300, 1600, 2000, 2100, 2200, 2600, 3000, 3600, 3700,
             4000, 4200, 4300, 4700, 5000, 6000, 6200, 7000, 7700, 9000, 9800, 10000]
_OCC_LABELS = [
    "Management", "Business_Finanzen", "Informatik_Mathe", "Ingenieurwesen",
    "Wissenschaft", "Soziales", "Recht", "Bildung", "Kunst_Medien",
    "Gesundheit_Fach", "Gesundheit_Support", "Sicherheit", "Gastronomie",
    "Reinigung", "Persoenliche_Dienste", "Verkauf", "Buero_Admin",
    "Landwirtschaft", "Bau", "Wartung_Reparatur", "Produktion", "Transport",
    "Militaer_Andere",
]

_SCHL_BINS = [0, 16, 18, 21, 22, 25]
_SCHL_LABELS = ["1_ohne_Abschluss", "2_Highschool", "3_College_ohne_BA",
                "4_Bachelor", "5_Master_plus"]

_RACE_MAP = {1: "White", 2: "Black", 6: "Asian"}  # Rest -> "Other"


def occupation_group(occp: pd.Series) -> pd.Series:
    return pd.cut(occp, bins=_OCC_BINS, labels=_OCC_LABELS, right=False).astype(str)


def education_group(schl: pd.Series) -> pd.Series:
    return pd.cut(schl, bins=_SCHL_BINS, labels=_SCHL_LABELS, right=False).astype(str)


def race_group(rac1p: pd.Series) -> pd.Series:
    return rac1p.map(_RACE_MAP).fillna("Other")


def age_group(agep: pd.Series) -> pd.Series:
    return pd.cut(agep, bins=[0, 25, 35, 50, 65, 120],
                  labels=["<25", "25-34", "35-49", "50-64", "65+"], right=False).astype(str)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ergänzt die Rohdaten um gruppierte, gut lesbare Spalten."""
    out = df.copy()
    out["occ_grp"] = occupation_group(out["OCCP"])
    out["edu_grp"] = education_group(out["SCHL"])
    out["race_grp"] = race_group(out["RAC1P"])
    out["age_grp"] = age_group(out["AGEP"])
    out["sex"] = np.where(out["SEX"] == 1, "Mann", "Frau")
    out["foreign_born"] = (out["POBP"] >= 100).astype(int)  # POBP < 100: US-Bundesstaat
    out["cow"] = out["COW"].astype(int).astype(str)
    out["mar"] = out["MAR"].astype(int).astype(str)
    return out
