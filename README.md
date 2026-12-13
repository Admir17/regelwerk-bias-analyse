# Regelwerk vs. statistisches Modell. Wirkungs- und Bias-Analyse

Wie gut trifft ein einfaches, regelbasiertes Auswahlverfahren die richtigen Fälle? Und kann
ein statistisches Modell bei **gleicher Prüfkapazität** mehr leisten, ohne einzelne Gruppen
zu benachteiligen?

Als Fallbeispiel dient die Auswahl von Personen mit einem Einkommen über 50'000 USD
(US-Zensusdaten, Kalifornien 2018, rund 195'000 Personen).

## Wichtigste Ergebnisse

| System (je 15'115 markierte Fälle) | Precision | Recall | ROC-AUC |
|---|---|---|---|
| Regelwerk (4 Regeln) | 70.4% | 66.3% | n/a |
| Logistische Regression | 77.2% | 72.6% | 0.878 |
| Logistische Regression ohne Herkunftsmerkmal | 77.0% | 72.4% | 0.876 |

*Die Basisrate liegt bei 41.1%, das Test-Set umfasst 39'133 Personen.*

- **Das Modell findet bei gleichem Prüfaufwand rund 1'000 zusätzliche Treffer** als das Regelwerk.
- **Wirkungsanalyse des Regelwerks.** Eine Regel (Hochschulabschluss und Vollzeit) trägt den
  Grossteil der Treffer. Die Regel «Selbständig (AG)» ist mit 59% Precision deutlich
  schwächer als der Schnitt und ein Kandidat zum Streichen.
- **Bias nach Herkunft.** Das volle Modell findet im Ausland Geborene deutlich seltener
  (Trefferquote 67.6% vs. 74.7%), obwohl das Regelwerk diese Lücke nicht hatte. Ohne das
  Merkmal `foreign_born` verschwindet die Lücke (73.5% vs. 72.0%), und die Treffsicherheit
  bleibt praktisch unverändert.
- **Bias nach Geschlecht.** Die Trefferquote ist in allen Systemen ausgeglichen.
- **Offener Punkt.** Die Gruppe «Other» liegt in allen Systemen rund 18 Prozentpunkte
  hinter «White» (siehe Limitationen).

![Trefferquote pro Gruppe](reports/tpr_by_group.png)

**Empfehlung.** Die logistische Regression ohne Herkunftsmerkmal ist deutlich
treffsicherer als das Regelwerk, benachteiligt im Ausland Geborene nicht und bleibt über
ihre Odds Ratios nachvollziehbar. Gradient Boosting erreicht eine leicht höhere
Trennschärfe (ROC-AUC 0.893), wurde aber wegen der schlechteren Erklärbarkeit nicht als
Hauptmodell gewählt.

## Vorgehen

1. **Datenaufbereitung** (`src/data.py`, `src/features.py`). Laden via `folktables`,
   Gruppierung der Rohcodes (Beruf, Bildung, Herkunft) in interpretierbare Kategorien.
2. **Regelwerk** (`src/rules.py`). 4 benannte Regeln mit Wirkungsanalyse pro Regel,
   inklusive exklusiver Treffer und Leave-one-out-Effekt auf das Gesamtsystem.
3. **Modelle** (`src/models.py`). Logistische Regression (statsmodels) mit Odds Ratios und
   Konfidenzintervallen, 5-fache Kreuzvalidierung und Gradient Boosting als Vergleich.
4. **Vergleich bei gleicher Kapazität.** Das Modell markiert genau so viele Fälle wie das
   Regelwerk (Top-k nach Score).
5. **Bias-Analyse** (`src/fairness.py`). Selektionsrate, Trefferquote (TPR), Fehlalarmquote
   (FPR) und Precision pro Gruppe mit 95%-Bootstrap-Konfidenzintervallen (500 Stichproben),
   dazu eine Sensitivitätsanalyse ohne Herkunftsmerkmal.

Die vollständige Analyse mit allen Tabellen steht in
[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Projektstruktur

```
├── src/
│   ├── data.py        Laden und Zwischenspeichern der Daten
│   ├── features.py    Feature-Aufbereitung
│   ├── rules.py       Regelwerk und Wirkungsanalyse
│   ├── models.py      Logit, Boosting, Kreuzvalidierung, Evaluation
│   └── fairness.py    Gruppenmetriken mit Bootstrap-Intervallen
├── notebooks/analysis.ipynb
├── reports/           Grafiken
└── tests/             Unit-Tests für die Kennzahlen
```

## Reproduktion

```bash
python -m venv .venv
.venv\Scripts\activate          # unter macOS/Linux source .venv/bin/activate
pip install -r requirements.txt
python -m src.data              # lädt die Daten (ca. 1 bis 2 Minuten)
python -m pytest                # Tests
```

Danach `notebooks/analysis.ipynb` ausführen. Alle Zufallsprozesse verwenden `random_state=42`.

## Limitationen

- **Stellvertreter-Fragestellung.** Es handelt sich um US-Zensusdaten, nicht um
  Steuerdaten. «Einkommen über 50'000 USD» dient als Stellvertreter für einen
  «prüfwürdigen Fall», und das Regelwerk ist illustrativ selbst definiert.
- **Ein Bundesstaat, ein Jahr.** Die Daten stammen aus Kalifornien 2018. Ob die Ergebnisse
  auf andere Regionen oder Jahre übertragbar sind, wurde nicht geprüft.
- **Keine Kausalaussagen.** Odds Ratios beschreiben Zusammenhänge bei sonst gleichen
  Merkmalen, keine Ursachen.
- **Gruppe «Other».** Sie ist eine heterogene Sammelkategorie mehrerer Herkunftsgruppen.
  Ihre Lücke entsteht über andere Merkmale (z. B. Beruf, Bildung) und erfordert eine
  vertiefte Analyse. Das Entfernen eines einzelnen Merkmals löst Proxy-Effekte nicht
  grundsätzlich.
- **Fairness-Mass.** Im Zentrum steht die Trefferquote. Bei unterschiedlichen Basisraten
  lassen sich nicht alle Fairness-Masse gleichzeitig angleichen.

## Daten

Verwendet wird die ACSIncome-Aufgabe aus dem Paket
[`folktables`](https://github.com/zykls/folktables) (Ding, Hardt, Miller und Schmidt, 2021,
«Retiring Adult»). Sie basiert auf dem American Community Survey (ACS) PUMS 2018 des
US Census Bureau. Die Daten werden beim ersten Ausführen heruntergeladen und nicht im
Repository gespeichert.
