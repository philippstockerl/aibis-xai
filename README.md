# Passau MedCo: Attrition (Exercise 2, Gruppe 1, XAI-Framework: LIME)

**Modellfokus (Teambeschluss):** Random Forest (Hauptmodell) + LIME, ein einzelner Entscheidungsbaum als Vergleichsbasis. Keine weiteren Modelle (KISS).

**Abgestimmt mit der Präsentation und dem Teamprojekt `aibis-xai`:** gleiche Eingabespalten, gleicher Split, gleiche Modelleinstellungen, gleiche Schwelle, gleiche LIME-/PFI-Einstellungen, gleiche Segmentierung. Alle Zahlen der Folien 5 bis 15 werden in der letzten Notebook-Zelle automatisch geprüft.

## Dateien
| Datei | Zweck |
|---|---|
| `common.py` | Einzige Quelle für Daten, Modelle, Schwelle, LIME, Segmente, Statistik (Seeds und Einstellungen stehen nur hier) |
| `prepare.py` | Rechnet alles einmal (ca. 1,5 Minuten) und speichert es in `artifacts/` |
| `app.py` | Streamlit-Dashboard mit zwei Ansichten (siehe unten) |
| `Exercise2_Gruppe1_Attrition_LIME.ipynb` / `.html` | Notebook (nutzt `common.py`), HTML-Export |
| `emp_attrition.csv` | Daten (inhaltlich identisch mit `data/attrition_dataset.csv` des Teamprojekts) |
| `.streamlit/config.toml` | Design |

## Start
```
pip install -r requirements.txt
python prepare.py          # einmalig, nach jeder Änderung an Daten oder Code erneut
streamlit run app.py
```
Das Dashboard warnt, wenn `artifacts/` nicht mehr zu Daten und Code passt (Hash-Vergleich).

## Einstellungen (identisch zum Teamprojekt)
| Punkt | Wert |
|---|---|
| Eingaben | 27 Spalten. Ausgeschlossen: Ziel, `EmployeeNumber`, die sensiblen Spalten `Age`, `Gender`, `MaritalStatus` und 3 konstante Spalten |
| Kodierung | Text-Spalten als Zahlencodes (alphabetisch), Spaltenreihenfolge unverändert |
| Split | 75 % / 25 %, stratifiziert, Seed 42 (Training 1.102 mit 178 Kündigungen, Test 368 mit 59) |
| Random Forest | 300 Bäume, `min_samples_leaf=10`, `class_weight="balanced"`, `max_features` Standard (5 von 27), Seed 42, kein Tuning |
| Einzelbaum | Tiefe 4, mind. 20 Personen je Blatt, `class_weight="balanced"` |
| Schwelle | fest 0,5 (Warnung = Score über 0,5), keine Optimierung |
| LIME | 8 Faktoren, 5.000 Stichproben, Standard-Kernel, Seed 42. Die drei Fälle werden nacheinander mit einem gemeinsamen Explainer gerechnet |
| Fälle | höchster Score, Score am nächsten an 0,5, niedrigster Score (Testset) |
| PFI | ROC-AUC auf dem Testset, 30 Mischungen je Spalte |
| Segmente | k-Means, k = 3, auf Alter, Einkommen, Betriebszugehörigkeit, Pendelweg (skaliert) |
| Robustheit | dieselben Einstellungen auf 6 anderen Splits (Seed 0 bis 5) |

## Dashboard: zwei Ansichten (Seitenleiste)
- **Dashboard (1 Seite):** für das Management, ohne Scrollen. Kennzahlen, Risiko je Faktor, Treiber des Modells (PFI), Erklärung einer Person mit LIME (3 Fälle zum Anklicken), 3 Handlungsempfehlungen.
- **Advanced (Details & Tuning):** 7 Tabs mit Daten, EDA, Modell (Schwellen-Regler mit Standard 0,5, Parameter-Tuning mit Neutraining, Kalibrierung, Robustheit, Kosten-Nutzen), LIME-Einzelfall (auch beliebige Person live), Global (PFI, LIME, Gini, PDP/ICE), Was-wäre-wenn, Empfehlungen.
- Sprache EN/DE in der Seitenleiste.

## Konsistenz Notebook ↔ Dashboard ↔ Präsentation
Die letzte Notebook-Zelle vergleicht Schwelle, Konfusionsmatrix, AUC, Fälle, LIME-Gewichte, Stabilität, PFI, Gini, aggregiertes LIME, Einzelbaum, Bootstrap, Kalibrierung und Splits mit `artifacts/` und prüft zusätzlich die Kennzahlen der Folien 5 bis 15. Bei Abweichung bricht sie ab.

## Kernzahlen (Random Forest, Test: 368 Personen, 59 Kündigungen)
- Accuracy 0,818, Recall 0,610, Precision 0,450, F1 0,518, ROC-AUC 0,757 (95-%-Intervall 0,68 bis 0,83); Einzelbaum: 0,707 / 0,627 / 0,301 / 0,407 / 0,710; „immer bleibt“: Accuracy 0,840
- Konfusionsmatrix: 265 richtig bleibt, 44 Fehlalarme, 23 übersehen, 36 gefunden
- Sechs andere Splits: Recall 0,54 bis 0,71, ROC-AUC 0,75 bis 0,81
- Fälle (Zeilen): 688 (Score 0,95, Fit 0,64), 16 (0,50; 0,42), 1111 (0,08; 0,44); je k-Means-Segment: 1302, 1047, 1080
- PFI: Überstunden 0,087 (rund 4× Aktienoptionen auf Platz 2); Aktienoptionen verraten den Familienstand (alle Singles haben Stufe 0)
- Kalibrierung (Platt): Brier 0,163 → 0,117; Kosten-Nutzen mit **Platzhalter-Annahmen** (500 € / 25.000 € / 30 %), Zusatzanalyse
