"""
Prepares the dashboard data (run once, approx. 3-5 minutes).

Reads:  WA_Fn-UseC_-HR-Employee-Attrition.csv   (raw data, for the EDA)
        xai_handover/                           (from the pipeline notebook, section 13)
Writes: dashboard_data/*.csv / *.json          (everything the dashboard displays)

Start:  python prepare_data.py
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
                             confusion_matrix)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
RAW = HERE / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
XAI = HERE / "xai_handover"
OUT = HERE / "dashboard_data"
OUT.mkdir(exist_ok=True)

info = json.loads((XAI / "model_info.json").read_text(encoding="utf-8"))
SEED, THR, FEATS = info["seed"], float(info["threshold"]), info["features"]
model = joblib.load(XAI / info["model_file"])
train, test = pd.read_csv(XAI / "train.csv"), pd.read_csv(XAI / "test.csv")
X_train, y_train = train[FEATS], train[info["target"]]
X_test, y_test = test[FEATS], test[info["target"]]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
GROUPS = info["onehot_groups"]
in_group = {c for cols in GROUPS.values() for c in cols}
VAR_COLS = {**{c: [c] for c in FEATS if c not in in_group}, **GROUPS}


def save(df, name):
    df.to_csv(OUT / name, index=True)
    print("  ->", name)


# =========================================================== 1. EDA (raw data)
print("1. EDA")
raw = pd.read_csv(RAW)
raw["Left"] = (raw["Attrition"] == "Yes").astype(int)
base_rate = raw["Left"].mean()

DE = {
    "OverTime": ("Überstunden", {"Yes": "ja", "No": "nein"}),
    "MaritalStatus": ("Familienstand", {"Single": "ledig", "Married": "verheiratet", "Divorced": "geschieden"}),
    "JobLevel": ("Job Level", None),
    "StockOptionLevel": ("Aktienoptionen", {0: "keine", 1: "Stufe 1", 2: "Stufe 2", 3: "Stufe 3"}),
    "BusinessTravel": ("Reisetätigkeit", {"Non-Travel": "keine", "Travel_Rarely": "selten", "Travel_Frequently": "häufig"}),
    "Department": ("Abteilung", {"Research & Development": "Forschung & Entwicklung", "Sales": "Vertrieb",
                                 "Human Resources": "Personal"}),
    "JobRole": ("Rolle", None),
    "AgeBand": ("Alter", None),
    "IncomeBand": ("Monatseinkommen", None),
    "TenureBand": ("Jahre im Unternehmen", None),
    "EnvironmentSatisfaction": ("Zufriedenheit Arbeitsumfeld", {1: "1 niedrig", 2: "2", 3: "3", 4: "4 hoch"}),
    "WorkLifeBalance": ("Work-Life-Balance", {1: "1 schlecht", 2: "2", 3: "3", 4: "4 sehr gut"}),
}
raw["AgeBand"] = pd.cut(raw["Age"], [17, 25, 30, 35, 45, 60], labels=["18–25", "26–30", "31–35", "36–45", "46–60"])
raw["IncomeBand"] = pd.cut(raw["MonthlyIncome"], [0, 2500, 5000, 10000, 20000],
                           labels=["unter 2.500", "2.500–5.000", "5.000–10.000", "über 10.000"])
raw["TenureBand"] = pd.cut(raw["YearsAtCompany"], [-1, 1, 3, 5, 10, 40], labels=["0–1", "2–3", "4–5", "6–10", "über 10"])
rows = []
for col, (label, mapping) in DE.items():
    g = raw.groupby(col, observed=True)["Left"].agg(["mean", "size", "sum"])
    for lvl, r in g.iterrows():
        rows.append({"Merkmal": label, "Ausprägung": (mapping or {}).get(lvl, str(lvl)), "order": str(lvl),
                     "Abgangsquote": r["mean"], "n": int(r["size"]), "Abgänge": int(r["sum"])})
groups_df = pd.DataFrame(rows)
spread = groups_df[groups_df.n >= 30].groupby("Merkmal")["Abgangsquote"].agg(lambda s: s.max() - s.min())
groups_df["Spanne"] = groups_df["Merkmal"].map(spread)
save(groups_df, "eda_groups.csv")

heat = []
for a, rows_order in [("JobLevel", [1, 2, 3, 4, 5]), ("MaritalStatus", ["Single", "Married", "Divorced"])]:
    pt = raw.pivot_table(index=a, columns="OverTime", values="Left", aggfunc=["mean", "size"])
    for r in rows_order:
        for o in ["No", "Yes"]:
            heat.append({"Zeile": DE[a][0], "Ausprägung": (DE[a][1] or {}).get(r, str(r)), "Überstunden": DE["OverTime"][1][o],
                         "Abgangsquote": pt[("mean", o)][r], "n": int(pt[("size", o)][r])})
save(pd.DataFrame(heat), "eda_heat.csv")

# Segments: same clustering as in the EDA notebook (k-means, k = 4, standardised)
feat = ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "YearsSinceLastPromotion", "NumCompaniesWorked",
        "DistanceFromHome", "JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "JobInvolvement",
        "StockOptionLevel"]
Xc = raw[feat].copy()
Xc["OverTime"] = (raw.OverTime == "Yes").astype(int)
Xc["Single"] = (raw.MaritalStatus == "Single").astype(int)
km = KMeans(4, n_init=20, random_state=42).fit(StandardScaler().fit_transform(Xc))
raw["Cluster"] = km.labels_
prof = raw.groupby("Cluster").agg(n=("Left", "size"), Abgangsquote=("Left", "mean"), Abgänge=("Left", "sum"),
                                  Alter=("Age", "median"), Einkommen=("MonthlyIncome", "median"),
                                  Berufsjahre=("TotalWorkingYears", "median"),
                                  Überstunden=("OverTime", lambda s: (s == "Yes").mean()),
                                  Ledig=("MaritalStatus", lambda s: (s == "Single").mean()),
                                  Aktienoptionen=("StockOptionLevel", "mean"))


def seg_name(r):
    if r.Einkommen > 10000:
        return "Erfahrene Führungskräfte"
    if r.Ledig > .8:
        return "Ledige ohne Aktienoptionen"
    if r.Überstunden > .8:
        return "Verheiratete mit Überstunden"
    return "Verheiratete ohne Überstunden"


prof["Segment"] = prof.apply(seg_name, axis=1)
prof["Anteil an allen Abgängen"] = prof["Abgänge"] / prof["Abgänge"].sum()
prof = prof.set_index("Segment").sort_values("Abgangsquote", ascending=False)
save(prof, "eda_segments.csv")

eda_kpi = {"n": int(len(raw)), "left": int(raw.Left.sum()), "rate": float(base_rate),
           "rate_ot": float(raw.loc[raw.OverTime == "Yes", "Left"].mean()),
           "rate_no_ot": float(raw.loc[raw.OverTime == "No", "Left"].mean()),
           "share_ot": float((raw.OverTime == "Yes").mean()),
           "rate_l1_ot": float(raw.loc[(raw.JobLevel == 1) & (raw.OverTime == "Yes"), "Left"].mean()),
           "n_l1_ot": int(((raw.JobLevel == 1) & (raw.OverTime == "Yes")).sum()),
           "singles_all_stock0": bool((raw.loc[raw.MaritalStatus == "Single", "StockOptionLevel"] == 0).all())}
(OUT / "eda_kpi.json").write_text(json.dumps(eda_kpi, indent=2))

# =========================================================== 2. Model
print("2. Modell")
p_test = model.predict_proba(X_test)[:, 1]
grid = np.round(np.arange(0.05, 0.905, 0.01), 2)
curve = []
for t in grid:
    pred = (p_test >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    curve.append({"Schwelle": t, "TP": tp, "FN": fn, "FP": fp, "TN": tn, "Recall": recall_score(y_test, pred),
                  "Precision": precision_score(y_test, pred, zero_division=0), "F1": f1_score(y_test, pred)})
save(pd.DataFrame(curve).set_index("Schwelle"), "model_threshold_curve_test.csv")
pd.DataFrame({"P(geht)": p_test, "Left": y_test.values}).to_csv(OUT / "model_test_predictions.csv", index=False)

scoring = {"ROC-AUC": "roc_auc", "Avg. Precision": "average_precision", "Accuracy": "accuracy"}
base = {
    "Niemand geht (Vergleich)": DummyClassifier(strategy="most_frequent"),
    "Logistische Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "Random Forest (gewählt)": clone(model),
}
bres = {n: {k: cross_validate(m, X_train, y_train, cv=cv, scoring=scoring)[f"test_{k}"].mean() for k in scoring}
        for n, m in base.items()}
save(pd.DataFrame(bres).T, "model_baselines.csv")

# =========================================================== 3. Global explanation
print("3. Globale Erklärung")
imp = pd.read_csv(XAI / "feature_importance.csv", index_col=0)
save(imp, "global_importance.csv")


def perm_importance_cv(groups, n_repeats=20):
    rng = np.random.default_rng(SEED)
    out = {g: [] for g in groups}
    for tr, va in cv.split(X_train, y_train):
        m = clone(model).fit(X_train.iloc[tr], y_train.iloc[tr])
        Xv, yv = X_train.iloc[va], y_train.iloc[va]
        b = roc_auc_score(yv, m.predict_proba(Xv)[:, 1])
        for g, cols in groups.items():
            losses = []
            for _ in range(n_repeats):
                Xp = Xv.copy()
                Xp[cols] = Xv[cols].to_numpy()[rng.permutation(len(Xv))]
                losses.append(b - roc_auc_score(yv, m.predict_proba(Xp)[:, 1]))
            out[g].append(np.mean(losses))
    return pd.DataFrame({g: {"Verlust": np.mean(v), "Std": np.std(v)} for g, v in out.items()}).T


blocks = {"Karrierestufe (Alter, Einkommen, Berufsjahre, Job Level)": ["Age", "JobLevel", "MonthlyIncome", "TotalWorkingYears"],
          "Überstunden": ["OverTime"],
          "Familienstand + Aktienoptionen": ["MaritalStatus", "StockOptionLevel"],
          "Betriebszugehörigkeit (4 Jahresangaben)": ["YearsAtCompany", "YearsInCurrentRole", "YearsWithCurrManager",
                                                      "YearsSinceLastPromotion"],
          "Zufriedenheit (Umfeld, Job, Work-Life, Beziehungen)": ["EnvironmentSatisfaction", "JobSatisfaction",
                                                                  "WorkLifeBalance", "RelationshipSatisfaction"],
          "Rolle + Abteilung": ["JobRole", "Department"]}
blk = perm_importance_cv({g: [c for v in vs for c in VAR_COLS[v]] for g, vs in blocks.items()})
save(blk.sort_values("Verlust", ascending=False), "global_blocks.csv")


def partial_dependence(cols, n_grid=10):
    X = X_train
    if len(cols) > 1:
        settings = [(c.split("_", 1)[1], {cc: int(cc == c) for cc in cols}) for c in cols]
    else:
        c = cols[0]
        g = (np.unique(X[c]) if X[c].nunique() <= n_grid
             else np.unique(np.quantile(X[c], np.linspace(.05, .95, n_grid)).round()))
        settings = [(v, {c: v}) for v in g]
    p = model.predict_proba(pd.concat([X.assign(**vals) for _, vals in settings]))[:, 1]
    return [(s, float(v)) for (s, _), v in zip(settings, p.reshape(len(settings), len(X)).mean(axis=1))]


pdp_rows = []
for v in imp.index[:8]:
    for val, p in partial_dependence(VAR_COLS[v]):
        pdp_rows.append({"Variable": v, "Wert": val, "P(geht)": p})
save(pd.DataFrame(pdp_rows), "global_pdp.csv")

# =========================================================== 4. LIME
print("4. LIME (dauert am längsten)")
explainer_args = dict(feature_names=FEATS, class_names=info["class_names"],
                      categorical_features=info["categorical_feature_indices"], mode="classification")
predict_fn = lambda a: model.predict_proba(pd.DataFrame(a, columns=FEATS))
SEEDS = [0, 1, 2, 3, 4]
explainers = {s: LimeTabularExplainer(X_train.values, random_state=s, **explainer_args) for s in SEEDS}

lime_rows, lime_meta = [], []
for inst in info["three_instances"]:
    row = X_test.iloc[inst["Zeile im Testsatz"]].values.astype(float)
    tops, scores = [], []
    for s in SEEDS:
        exp = explainers[s].explain_instance(row, predict_fn, num_features=10, num_samples=5000)
        scores.append(exp.score)
        tops.append({c for c, _ in exp.as_list()[:5]})
        for c, w in exp.as_list():
            lime_rows.append({"Person": inst["Person"], "seed": s, "Bedingung": c, "Gewicht": w})
    jac = np.mean([len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]])
    lime_meta.append({"Person": inst["Person"], "R2": float(np.mean(scores)), "Stabilitaet_Top5": float(jac)})
lime = pd.DataFrame(lime_rows)
lime = (lime.groupby(["Person", "Bedingung"])["Gewicht"].agg(Gewicht="mean", Std="std", n="size").reset_index())
lime = lime[lime["n"] >= 3]  # keep only conditions that appear in at least 3 of 5 runs
save(lime, "lime_three_persons.csv")
(OUT / "lime_meta.json").write_text(json.dumps(lime_meta, indent=2))

# Global LIME view: mean |weight| over 100 test persons (for comparison with the permutation importance)
rng = np.random.default_rng(SEED)
sample = rng.choice(len(X_test), 100, replace=False)
agg = []
ex = explainers[0]


def var_of(cond):
    for g in GROUPS:
        if cond.startswith(g + "_"):
            return g
    for f in sorted(FEATS, key=len, reverse=True):
        if re.search(rf"\b{f}\b", cond):
            return f
    return cond


for i in sample:
    exp = ex.explain_instance(X_test.iloc[i].values.astype(float), predict_fn, num_features=10, num_samples=1500)
    for c, w in exp.as_list():
        agg.append({"Variable": var_of(c), "abs": abs(w)})
lime_global = (pd.DataFrame(agg).groupby("Variable")["abs"].sum() / len(sample)).sort_values(ascending=False)
save(lime_global.rename("mittleres |LIME-Gewicht|").to_frame(), "lime_global.csv")

# =========================================================== 5. Persons A/B/C
three = pd.read_csv(XAI / "three_instances.csv", index_col=0)
save(three, "three_instances.csv")
meta = {"threshold": THR, "test_metrics": info["test_metrics"], "three_instances": info["three_instances"],
        "params": {k: info["params"][k] for k in ["n_estimators", "max_depth", "max_features", "max_samples",
                                                  "min_samples_leaf", "min_samples_split", "class_weight"]},
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "test_roc_auc": float(roc_auc_score(y_test, p_test)), "test_ap": float(average_precision_score(y_test, p_test))}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
import prepare_management
prepare_management.main()
print("Fertig.")
