"""
Actionable levers and counter-proposals ("Under which circumstances would the person have stayed?").

A lever only changes features the company can influence. The model then recomputes the risk.
The result is an association in the model, not a guaranteed effect.
"""
import numpy as np
import pandas as pd

TRAVEL = ["BusinessTravel_Non-Travel", "BusinessTravel_Travel_Rarely", "BusinessTravel_Travel_Frequently"]

# median monthly income per job level (from the raw data), for the "promotion" lever
MEDIAN_INCOME_BY_LEVEL = {1: 2670, 2: 5340, 3: 9980, 4: 16154, 5: 19232}


def _raise(amount):
    def f(x):
        x = x.copy(); x["MonthlyIncome"] = x["MonthlyIncome"] + amount
        x["PercentSalaryHike"] = np.minimum(25, x["PercentSalaryHike"] + 0)  # leave unchanged
        return x
    return f


def _set_min(col, value):
    def f(x):
        x = x.copy(); x[col] = np.maximum(x[col], value); return x
    return f


def _no_overtime(x):
    x = x.copy(); x["OverTime"] = 0; return x


def _less_travel(x):
    x = x.copy()
    freq = x["BusinessTravel_Travel_Frequently"] == 1
    x.loc[freq, "BusinessTravel_Travel_Frequently"] = 0
    x.loc[freq, "BusinessTravel_Travel_Rarely"] = 1
    return x


def _promotion(x):
    x = x.copy()
    lvl = np.minimum(5, x["JobLevel"] + 1)
    x["MonthlyIncome"] = np.maximum(x["MonthlyIncome"], lvl.map(MEDIAN_INCOME_BY_LEVEL))
    x["JobLevel"] = lvl
    x["YearsSinceLastPromotion"] = 0
    x["YearsInCurrentRole"] = 0
    return x


# name, description, function, applies to (condition on the row)
LEVERS = [
    ("Überstunden abbauen", "keine Überstunden mehr", _no_overtime, lambda r: r["OverTime"] == 1),
    ("Gehalt +500 €", "500 € mehr im Monat", _raise(500), lambda r: True),
    ("Gehalt +1.000 €", "1.000 € mehr im Monat", _raise(1000), lambda r: True),
    ("Gehalt +2.000 €", "2.000 € mehr im Monat", _raise(2000), lambda r: True),
    ("Aktienoptionen (Stufe 1)", "Aktienoptionen mindestens Stufe 1", _set_min("StockOptionLevel", 1),
     lambda r: r["StockOptionLevel"] < 1),
    ("Beförderung", "eine Stufe höher, Gehalt auf Median der neuen Stufe", _promotion, lambda r: r["JobLevel"] < 5),
    ("Arbeitsumfeld verbessern", "Zufriedenheit mit dem Arbeitsumfeld auf mindestens 3 von 4",
     _set_min("EnvironmentSatisfaction", 3), lambda r: r["EnvironmentSatisfaction"] < 3),
    ("Jobzufriedenheit steigern", "Jobzufriedenheit auf mindestens 3 von 4", _set_min("JobSatisfaction", 3),
     lambda r: r["JobSatisfaction"] < 3),
    ("Work-Life-Balance verbessern", "Work-Life-Balance auf mindestens 3 von 4", _set_min("WorkLifeBalance", 3),
     lambda r: r["WorkLifeBalance"] < 3),
    ("Weniger Dienstreisen", "Reisetätigkeit von häufig auf selten", _less_travel,
     lambda r: r["BusinessTravel_Travel_Frequently"] == 1),
]
# salary steps are alternatives: at most one of them is used in a combination
SALARY = {"Gehalt +500 €", "Gehalt +1.000 €", "Gehalt +2.000 €"}


def predict(model, X, feats):
    return model.predict_proba(X[feats])[:, 1]


def single_levers(model, row: pd.DataFrame, feats, thr):
    """Effect of each individual lever on one person (row = DataFrame with one row)."""
    p0 = float(predict(model, row, feats)[0])
    out = []
    r = row.iloc[0]
    for name, desc, f, applies in LEVERS:
        if not applies(r):
            continue
        p1 = float(predict(model, f(row), feats)[0])
        out.append({"Hebel": name, "Beschreibung": desc, "vorher": p0, "nachher": p1, "Änderung": p1 - p0,
                    "unter Schwelle": p1 < thr})
    return p0, pd.DataFrame(out).sort_values("nachher") if out else pd.DataFrame()


def best_combination(model, row: pd.DataFrame, feats, thr, max_steps=3):
    """Greedy search: keep adding the lever with the largest reduction until the risk is below the threshold."""
    current, chosen = row.copy(), []
    p = float(predict(model, current, feats)[0])
    path = [("Ausgangslage", p)]
    available = [l for l in LEVERS if l[3](row.iloc[0])]
    for _ in range(max_steps):
        if p < thr:
            break
        best = None
        for name, desc, f, _ in available:
            if name in chosen or (name in SALARY and any(c in SALARY for c in chosen)):
                continue
            cand = f(current)
            pc = float(predict(model, cand, feats)[0])
            if best is None or pc < best[2]:
                best = (name, cand, pc)
        if best is None or best[2] >= p - 0.005:   # no lever helps any more
            break
        chosen.append(best[0]); current = best[1]; p = best[2]
        path.append((best[0], p))
    return chosen, p, path


def lever_effects_on_group(model, X, feats, thr):
    """How does each lever affect a group (e.g. all at-risk employees)?"""
    p0 = predict(model, X, feats)
    rows = []
    for name, desc, f, applies in LEVERS:
        mask = X.apply(applies, axis=1).to_numpy()
        if mask.sum() == 0:
            continue
        p1 = predict(model, f(X[mask]), feats)
        rows.append({"Hebel": name, "Beschreibung": desc, "betroffen": int(mask.sum()), "von": int(len(X)),
                     "Risiko vorher": float(p0[mask].mean()), "Risiko nachher": float(p1.mean()),
                     "Senkung (Punkte)": float(100 * (p0[mask] - p1).mean()),
                     "unter Schwelle": int((p1 < thr).sum())})
    return pd.DataFrame(rows).sort_values("unter Schwelle", ascending=False)


def apply_policy(X: pd.DataFrame, *, overtime_share=0.0, overtime_mask=None, raise_eur=0, stock_min=0, env_min=1,
                 job_min=1, wlb_min=1, less_travel=False, promotion=False, share=1.0, seed=42) -> pd.DataFrame:
    """Apply a global package of measures to a workforce (for the what-if calculator).

    `share` is the share of the workforce for which the package is implemented; the selection is random but fixed
    (same seed → larger shares always contain the smaller ones). Each measure only acts where it changes something
    (e.g. reducing overtime only for people who work overtime).

    Overtime is controlled separately: `overtime_share` is the share of people with overtime for whom it is
    reduced; `overtime_mask` (bool per row) optionally restricts this, e.g. to the at-risk employees."""
    n = len(X)
    rank = np.random.default_rng(seed).permutation(n)
    out = X.copy()
    ot = (X["OverTime"] == 1).to_numpy()
    if overtime_mask is not None:
        ot = ot & np.asarray(overtime_mask, dtype=bool)
    if overtime_share > 0 and ot.any():
        idx = np.flatnonzero(ot)[np.argsort(rank[ot])]          # fixed random order among the affected employees
        out.iloc[idx[:int(round(overtime_share * len(idx)))], out.columns.get_loc("OverTime")] = 0
    mask = rank < int(round(share * n))
    if not mask.any():
        return out
    sub = out[mask].copy()
    if promotion:
        sub = _promotion(sub)
    if raise_eur:
        sub = _raise(raise_eur)(sub)
    if stock_min:
        sub = _set_min("StockOptionLevel", stock_min)(sub)
    if env_min > 1:
        sub = _set_min("EnvironmentSatisfaction", env_min)(sub)
    if job_min > 1:
        sub = _set_min("JobSatisfaction", job_min)(sub)
    if wlb_min > 1:
        sub = _set_min("WorkLifeBalance", wlb_min)(sub)
    if less_travel:
        sub = _less_travel(sub)
    out.loc[mask, :] = sub.to_numpy()
    return out
