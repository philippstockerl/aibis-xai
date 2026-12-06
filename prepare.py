"""prepare.py: rechnet alles einmal (ca. 2 Minuten) und speichert es in artifacts/.
Das Dashboard (app.py) liest nur diese Dateien. Start: python prepare.py"""
import json, time, warnings
warnings.filterwarnings("ignore")
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.metrics import roc_curve
from sklearn.inspection import permutation_importance, partial_dependence
import common as C

t0 = time.time()
def log(m): print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)

D = C.load_data(); df, X, y, cat, num, cats = D["df"], D["X"], D["y"], D["cat"], D["num"], D["cats"]; cols = list(X.columns)
Xtr, Xte, ytr, yte = C.split(X, y)
log("Hauptmodell Random Forest (feste Einstellungen) und Out-of-Fold-Scores")
model, p_cv = C.train_main(Xtr, ytr)
T = C.THRESHOLD; p_te = model.predict_proba(Xte)[:, 1]
cal = C.fit_calibrator(p_cv, ytr); p_cal = C.calibrate(cal, p_te)
CAL = dict(rel_raw=C.reliability(yte, p_te), rel_cal=C.reliability(yte, p_cal), brier_raw=C.brier(yte, p_te), brier_cal=C.brier(yte, p_cal),
           brier_base=C.brier(yte, np.full(len(yte), ytr.mean())), T_cal=float(C.calibrate(cal, [T])[0]), mean_cal=float(p_cal.mean()), mean_raw=float(p_te.mean()))
METR = C.metrics(yte, p_te, T); res, cases = C.select_cases(yte, p_te)
log(f"T={T:.2f}, AUC={METR['auc']:.3f}, erkannt={METR['tp']}/{METR['tp'] + METR['fn']}, Fehlalarme={METR['fp']}, Fälle={cases}")

log("Vergleich Entscheidungsbaum vs. Random Forest (3x5-fach-CV)")
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=C.SEED); rows = []
for name, m in C.candidates().items():
    r = cross_validate(m, X, y, cv=rcv, scoring=["roc_auc", "average_precision"], n_jobs=1)
    rows.append({"Modell": name, "ROC-AUC": r["test_roc_auc"].mean(), "± ": r["test_roc_auc"].std(), "PR-AUC": r["test_average_precision"].mean()})
cmp_df = pd.DataFrame(rows).set_index("Modell").round(3)
tree_m = C.tree_model().fit(Xtr, ytr); p_tree = tree_m.predict_proba(Xte)[:, 1]
base = dict(Accuracy=float(1 - yte.mean()), Recall=0., Precision=np.nan, F1=0., ROC_AUC=np.nan, PR_AUC=np.nan, Schwelle=np.nan, Fehlalarme=0, erkannt=0)
TREECMP = pd.DataFrame({"Immer „bleibt“": base, "Entscheidungsbaum (Tiefe 4)": C.test_row(yte, p_tree), "Random Forest": C.test_row(yte, p_te)}).T.round(3)
fpr, tpr, _ = roc_curve(yte, p_te); fpr_t, tpr_t, _ = roc_curve(yte, p_tree)

log("Wichtigkeit (PFI mit 30 Mischungen, Gini) und PDP/ICE")
pfi = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=C.PFI_REPEATS, random_state=C.SEED)
imp = pd.DataFrame({"mean": pfi.importances_mean, "std": pfi.importances_std, "n_pos": (pfi.importances > 0).sum(axis=1)}, index=Xte.columns).sort_values("mean", ascending=False)
gini = C.gini_importance(model, cols)
pdp = {}; Xf = Xte.astype(float); sub = Xf.sample(60, random_state=C.SEED)   # PDP verlangt Float-Spalten
for f in num:
    a_ = partial_dependence(model, Xf, [f], kind="average", grid_resolution=20, method="brute")
    i_ = partial_dependence(model, sub, [f], kind="individual", grid_resolution=20, method="brute")
    pdp[f] = dict(grid=np.asarray(a_["grid_values"][0]), avg=np.asarray(a_["average"][0]), ice=np.asarray(i_["individual"][0]))

log("Segmente, Baum, Statistik, Bootstrap")
seg = C.kmeans_segments(df, y); ccases = C.cluster_cases(seg, Xte.index)
ci = C.bootstrap_ci(yte, p_te, T); stats = C.stat_tables(df, X, y, cat, num); tree = C.tree_text(D["raw"], y, cat)

log("LIME (drei Fälle nacheinander, Segment-Fälle, 120 Personen für die globale Sicht)")
lb = C.LimeBundle(model, Xtr, Xte, cats)
lime = lb.explain_sequence([cases["c1"], cases["c2"], cases["c3"]])       # ein gemeinsamer Explainer, wie im Projekt aibis-xai
all_cases = {**cases, **{f"s{j}": v for j, v in ccases.items()}}
agg_ids = C.agg_sample(Xte.index)
for i in sorted(set(agg_ids) | set(all_cases.values())):
    if i not in lime: lime[i] = lb.explain(i)
log("LIME-Stabilität (6 Fälle x 10 Seeds)")
stab = {}
for k, i in all_cases.items():
    tops = [[f for f, _ in lb.explain(i, seed=s)[0][:5]] for s in range(10)]
    stab[k] = pd.Series([f for t in tops for f in t]).value_counts().to_dict()
lime_global = C.lime_aggregate(lime, agg_ids, cols)

log("Robustheit über 6 andere Splits")
splits = C.split_robustness(X, y)

out = dict(meta=dict(hash=C.code_hash(), created=time.strftime("%Y-%m-%d %H:%M"), seed=C.SEED, n_trees=C.N_TREES, min_leaf=C.MIN_LEAF_RF, threshold=T),
           T=T, metr=METR, cases=cases, ccases=ccases, yte=yte, ytr=ytr, p_te=p_te, p_cv=p_cv, p_tree=p_tree, res=res,
           cmp=cmp_df, treecmp=TREECMP, roc=dict(fpr=fpr, tpr=tpr, fpr_t=fpr_t, tpr_t=tpr_t), ci=ci, cal=cal, calib=CAL, splits=splits,
           imp=imp, gini=gini, pdp=pdp, lime=lime, stab=stab, lime_global=lime_global, agg_ids=agg_ids,
           seg=seg, stats=stats, tree=tree, cat=cat, num=num, const=D["const"], cols=cols)
C.ART.mkdir(exist_ok=True); [p.unlink() for p in C.ART.glob("*") if p.is_file()]
joblib.dump(out, C.ART / "results.joblib"); joblib.dump(model, C.ART / "model.joblib")
json.dump(dict(**out["meta"], auc=METR["auc"], cases=cases), open(C.ART / "meta.json", "w"), indent=1)
log("fertig: artifacts/results.joblib, model.joblib, meta.json")
