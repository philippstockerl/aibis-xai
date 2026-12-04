"""
Additional data for the management view (called by prepare_data.py, can also run on its own).
- Drivers in plain language: attrition rate of the risk group vs. the rest, actionable yes/no
- Effect of the levers on all at-risk employees in the test set
- Default values for the input form
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from levers import lever_effects_on_group

HERE = Path(__file__).parent
XAI, OUT = HERE / "xai_handover", HERE / "dashboard_data"


def main():
    info = json.loads((XAI / "model_info.json").read_text(encoding="utf-8"))
    feats, thr = info["features"], float(info["threshold"])
    model = joblib.load(XAI / info["model_file"])
    train, test = pd.read_csv(XAI / "train.csv"), pd.read_csv(XAI / "test.csv")
    raw = pd.read_csv(HERE / "WA_Fn-UseC_-HR-Employee-Attrition.csv")
    raw["Left"] = (raw["Attrition"] == "Yes").astype(int)
    imp = pd.read_csv(XAI / "feature_importance.csv", index_col=0)

    # ---- Drivers in plain language (risk group vs. everyone else, from the raw data)
    R = raw
    defs = [
        ("OverTime", "Überstunden", "macht Überstunden", R.OverTime == "Yes", "ja",
         "Überstunden abbauen, Personal aufstocken"),
        ("Age", "Alter", "unter 30 Jahre", R.Age < 30, "nein", "Einstieg begleiten (Mentoring)"),
        ("StockOptionLevel", "Aktienoptionen", "keine Aktienoptionen", R.StockOptionLevel == 0, "ja",
         "Aktienoptionen ab Stufe 1 anbieten"),
        ("NumCompaniesWorked", "frühere Arbeitgeber", "5 oder mehr frühere Arbeitgeber", R.NumCompaniesWorked >= 5,
         "nein", "bei Einstellung beachten, früh binden"),
        ("MonthlyIncome", "Monatseinkommen", "unter 3.000 € im Monat", R.MonthlyIncome < 3000, "ja",
         "Einstiegsgehälter prüfen"),
        ("JobRole", "Rolle", "Sales Representative", R.JobRole == "Sales Representative", "teilweise",
         "Arbeitsbedingungen im Vertrieb prüfen"),
        ("DistanceFromHome", "Arbeitsweg", "mehr als 10 Meilen Arbeitsweg", R.DistanceFromHome > 10, "teilweise",
         "Homeoffice-Tage ermöglichen"),
        ("Department", "Abteilung", "Abteilung Vertrieb", R.Department == "Sales", "teilweise",
         "Führung und Belastung im Vertrieb prüfen"),
        ("WorkLifeBalance", "Work-Life-Balance", "Work-Life-Balance 1 von 4", R.WorkLifeBalance == 1, "ja",
         "Arbeitszeiten flexibilisieren"),
        ("EnvironmentSatisfaction", "Zufriedenheit Arbeitsumfeld", "Zufriedenheit Arbeitsumfeld 1 von 4",
         R.EnvironmentSatisfaction == 1, "ja", "Pulsbefragung, Gespräch bei niedrigen Werten"),
        ("TotalWorkingYears", "Berufsjahre", "höchstens 2 Berufsjahre", R.TotalWorkingYears <= 2, "nein",
         "Berufseinsteiger gezielt begleiten"),
        ("JobSatisfaction", "Jobzufriedenheit", "Jobzufriedenheit 1 von 4", R.JobSatisfaction == 1, "ja",
         "Aufgaben und Entwicklung besprechen"),
    ]
    rows = []
    for var, label, group, mask, ctrl, action in defs:
        rows.append({"Variable": var, "Merkmal": label, "Risikogruppe": group,
                     "Abgang Risikogruppe": R.loc[mask, "Left"].mean(), "Abgang übrige": R.loc[~mask, "Left"].mean(),
                     "Anteil Belegschaft": mask.mean(), "n": int(mask.sum()),
                     "Wichtigkeit": float(imp.loc[var, "AUC-Verlust"]) if var in imp.index else np.nan,
                     "Rang": int(imp.loc[var, "Rang"]) if var in imp.index else 99,
                     "beeinflussbar": ctrl, "Maßnahme": action})
    drivers = pd.DataFrame(rows).sort_values("Rang")
    drivers.to_csv(OUT / "mgmt_drivers.csv", index=False)

    # ---- Levers applied to all at-risk employees in the test set
    p = model.predict_proba(test[feats])[:, 1]
    at_risk = test.loc[p >= thr, feats].reset_index(drop=True)
    eff = lever_effects_on_group(model, at_risk, feats, thr)
    eff.to_csv(OUT / "mgmt_lever_effects.csv", index=False)

    # ---- Default values for the input form (median / most frequent value in the training set)
    defaults = {c: (float(train[c].median()) if train[c].nunique() > 2 else int(train[c].mode()[0])) for c in feats}
    groups = info["onehot_groups"]
    cat_defaults = {g: train[cols].idxmax(axis=1).mode()[0].split("_", 1)[1] for g, cols in groups.items()}
    ranges = {c: [float(raw[c].min()), float(raw[c].max())] for c in raw.columns if c in feats and pd.api.types.is_numeric_dtype(raw[c])}
    (OUT / "mgmt_form.json").write_text(json.dumps({"defaults": defaults, "cat_defaults": cat_defaults,
                                                     "ranges": ranges, "n_at_risk": int(len(at_risk)),
                                                     "n_test": int(len(test))}, indent=2))
    print("Management-Daten:", len(drivers), "Treiber,", len(eff), "Hebel,", len(at_risk), "gefährdete Personen")


if __name__ == "__main__":
    main()
