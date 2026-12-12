"""Laden und Aufbereiten der ACSIncome-Daten (folktables)."""
from pathlib import Path

import pandas as pd
from folktables import ACSDataSource, ACSIncome

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "acs_income.parquet"


def download_acs_income(state: str = "CA", year: str = "2018") -> pd.DataFrame:
    """Lädt die ACS-Personendaten und wendet die ACSIncome-Aufgabe an."""
    source = ACSDataSource(
        survey_year=year, horizon="1-Year", survey="person", root_dir=str(RAW_DIR)
    )
    acs = source.get_data(states=[state], download=True)
    features, label, _ = ACSIncome.df_to_pandas(acs)
    df = features.copy()
    df["label"] = label.squeeze().astype(int)  # 1 = Einkommen > 50'000 USD
    return df


def load_data(state: str = "CA", year: str = "2018", refresh: bool = False) -> pd.DataFrame:
    """Gibt den aufbereiteten Datensatz zurück (mit lokalem Cache)."""
    if PROCESSED.exists() and not refresh:
        return pd.read_parquet(PROCESSED)
    df = download_acs_income(state, year)
    PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED, index=False)
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df.head())
    print(f"Anteil label=1: {df['label'].mean():.1%}")