"""Bias-Analyse: Fehlerraten und Selektionsraten pro Gruppe, mit Bootstrap-Konfidenzintervallen."""
from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ["selection_rate", "tpr", "fpr", "precision"]


def _rates(y: np.ndarray, f: np.ndarray, g: np.ndarray, n_groups: int) -> np.ndarray:
    """Berechnet alle Metriken für alle Gruppen auf einmal. Shape: (n_groups, 4)."""
    cnt = lambda mask: np.bincount(g[mask], minlength=n_groups).astype(float)
    n, pos, neg = cnt(np.ones_like(y, bool)), cnt(y == 1), cnt(y == 0)
    flagged, tp, fp = cnt(f), cnt(f & (y == 1)), cnt(f & (y == 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.column_stack([flagged / n, tp / pos, fp / neg, tp / flagged])


def group_metrics(y_true, flagged, groups, n_boot: int = 500, seed: int = 42,
                  alpha: float = 0.05) -> pd.DataFrame:
    """Metriken pro Gruppe mit Perzentil-Bootstrap-KI.

    selection_rate: Anteil markierter Fälle
    tpr:            Anteil der echten Positiven, die gefunden werden (Recall)
    fpr:            Anteil der Negativen, die fälschlich markiert werden
    precision:      Anteil der Markierten, die tatsächlich positiv sind
    """
    y = np.asarray(y_true).astype(int)
    f = np.asarray(flagged).astype(bool)
    codes, labels = pd.factorize(pd.Series(groups), sort=True)
    k = len(labels)

    point = _rates(y, f, codes, k)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, k, len(METRICS)))
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        boot[b] = _rates(y[idx], f[idx], codes[idx], k)
    lo = np.nanpercentile(boot, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(boot, 100 * (1 - alpha / 2), axis=0)

    rows = []
    for i, lab in enumerate(labels):
        row = {"gruppe": lab, "n": int((codes == i).sum()), "basisrate": y[codes == i].mean()}
        for j, m in enumerate(METRICS):
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = point[i, j], lo[i, j], hi[i, j]
        rows.append(row)
    return pd.DataFrame(rows).set_index("gruppe")


def disparities(gm: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Unterschiede relativ zu einer Referenzgruppe.

    selection_ratio:  Selektionsrate / Referenz (Faustregel: < 0.8 auffällig)
    tpr_diff:         Equal-Opportunity-Differenz
    fpr_diff:         Differenz der Fehlalarmquote
    """
    ref = gm.loc[reference]
    return pd.DataFrame({
        "selection_ratio": gm["selection_rate"] / ref["selection_rate"],
        "tpr_diff": gm["tpr"] - ref["tpr"],
        "fpr_diff": gm["fpr"] - ref["fpr"],
    }).round(4)
