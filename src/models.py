"""Statistische Modelle: logistische Regression (statsmodels) und Gradient Boosting (sklearn)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42

# Ohne geschützte Merkmale ("fairness through unawareness")
FORMULA = ("label ~ AGEP + I(AGEP**2) + WKHP + C(edu_grp) + C(occ_grp) "
           "+ C(cow) + C(mar) + foreign_born")
FORMULA_PROTECTED = FORMULA + " + C(sex) + C(race_grp)"

CAT_COLS = ["edu_grp", "occ_grp", "cow", "mar"]
NUM_COLS = ["AGEP", "WKHP", "foreign_born"]


def split(df: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    return train_test_split(df, test_size=test_size, stratify=df["label"], random_state=SEED)


# --- Logistische Regression -------------------------------------------------

def fit_logit(train: pd.DataFrame, protected: bool = False):
    formula = FORMULA_PROTECTED if protected else FORMULA
    return smf.logit(formula, data=train).fit(disp=False)


def odds_ratios(result) -> pd.DataFrame:
    """Koeffizienten als Odds Ratios mit 95%-Konfidenzintervall."""
    ci = result.conf_int()
    return pd.DataFrame({
        "odds_ratio": np.exp(result.params),
        "ci_low": np.exp(ci[0]),
        "ci_high": np.exp(ci[1]),
        "p_value": result.pvalues,
    }).round(4)


def cross_validate_logit(df: pd.DataFrame, k: int = 5, protected: bool = False) -> pd.DataFrame:
    """k-fache Kreuzvalidierung der logistischen Regression."""
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    rows = []
    for fold, (tr, va) in enumerate(skf.split(df, df["label"]), start=1):
        res = fit_logit(df.iloc[tr], protected=protected)
        score = res.predict(df.iloc[va]).to_numpy()
        rows.append({"fold": fold, **evaluate(df["label"].iloc[va], score)})
    return pd.DataFrame(rows).set_index("fold")


# --- Gradient Boosting ------------------------------------------------------

def fit_boosting(train: pd.DataFrame) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("num", "passthrough", NUM_COLS),
    ])
    model = Pipeline([
        ("pre", pre),
        ("clf", HistGradientBoostingClassifier(random_state=SEED)),
    ])
    return model.fit(train[CAT_COLS + NUM_COLS], train["label"])


def predict_boosting(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(df[CAT_COLS + NUM_COLS])[:, 1]


# --- Evaluation -------------------------------------------------------------

def evaluate(y_true, score) -> dict[str, float]:
    """Diskriminierung (ROC-AUC, PR-AUC) und Kalibrierung (Brier, Log-Loss)."""
    score = np.clip(np.asarray(score), 1e-9, 1 - 1e-9)
    return {
        "roc_auc": roc_auc_score(y_true, score),
        "pr_auc": average_precision_score(y_true, score),
        "brier": brier_score_loss(y_true, score),
        "log_loss": log_loss(y_true, score),
    }


def select_top_k(score, k: int) -> np.ndarray:
    """Markiert die k Fälle mit dem höchsten Score.

    So wird das Modell bei *gleicher Prüfkapazität* wie das Regelwerk verglichen.
    """
    score = np.asarray(score)
    flagged = np.zeros(len(score), dtype=bool)
    flagged[np.argsort(-score, kind="stable")[:k]] = True
    return flagged
