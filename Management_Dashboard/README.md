# Management-Dashboard: Mitarbeiterfluktuation (AIBIS Exercise 2, LIME-Team)

Aufbau in zwei Teilen:

**Für das Management**
| Seite | Inhalt |
|---|---|
| Überblick | 1 · Woran liegt der Abgang? (Risikogruppen vs. übrige) · 2 · Welche Variablen sind verantwortlich, welche beeinflussbar? · 3 · Was können wir tun? (Wirkung jedes Hebels auf alle gefährdeten Mitarbeitenden) |
| Mitarbeiter prüfen | Daten eingeben oder Beispiel laden → Prognose (geht/bleibt), Gründe (LIME, live), Wirkung jedes Hebels (z. B. Gehalt +1.000 € → Risiko und Wahrscheinlichkeit zu bleiben), beste Kombination |
| Maßnahmen & Fazit | Empfehlungen, Einsatz als Frühwarnsystem, Grenzen, nächste Schritte, „What can we learn from the PoC?“ |

**Details zur Methode** (Aufgaben 1.1–1.3): Belegschaft (EDA), Vorhersage (ML), Treiber (globale Erklärung), Drei Personen (LIME lokal).

Hebel (`levers.py`): Überstunden abbauen, Gehalt +500/+1.000/+2.000 €, Aktienoptionen Stufe 1, Beförderung (Job Level +1, Gehalt auf Median der neuen Stufe), Arbeitsumfeld / Jobzufriedenheit / Work-Life-Balance auf mind. 3, weniger Dienstreisen. Alter, Familienstand und Geschlecht werden nie als Hebel vorgeschlagen.

## Starten
```bash
pip install -r requirements.txt
streamlit run app.py
```
Die Daten in `dashboard_data/` sind bereits berechnet. Neu berechnen (z. B. nach einem neuen Lauf des Pipeline-Notebooks):
```bash
python prepare_data.py      # ca. 1–2 Minuten
```

## Woher die Daten kommen
- `WA_Fn-UseC_-HR-Employee-Attrition.csv`: Rohdaten (für Seite 1)
- `xai_handover/`: Ausgabe von `Ex2_ML_Pipeline_komplett.ipynb`, Abschnitt 13 (Modell, Train/Test, Schwelle 0,22, Feature Importance, Personen A/B/C)
- `prepare_data.py` berechnet daraus: EDA-Tabellen, Segmente (k-Means, k = 4), Schwellenkurve auf dem Testsatz, Baselines (CV), Themenblöcke (gruppierte Permutation Importance), Partial Dependence, LIME für A/B/C (5 Läufe, gemittelt) und LIME über 100 Testpersonen.

## Hinweise für die Präsentation
- Navigation links oder mit „Weiter →“ unten auf jeder Seite.
- Seite 2: Schwellenregler zeigt den Zielkonflikt „gefundene Abgänge vs. Gespräche“.
- Mitarbeiter prüfen: Beispiel „19 Jahre, 2.000 €, Vertrieb, Überstunden“ → geht (79 %); Gehalt +1.000 € → 66 %; beste Kombination → 39 %.
- Seite 4: Was-wäre-wenn bei Person B – Zufriedenheit Arbeitsumfeld 1 → 4 senkt das Risiko von 22 % auf 14 % (unter die Schwelle); Überstunden einschalten → 27 %.
- Das Modell wurde mit scikit-learn 1.9.1 gespeichert; mit anderer Version kann das Laden scheitern.
