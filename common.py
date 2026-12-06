"""common.py: gemeinsame Logik für Notebook, prepare.py und app.py.

Daten laden, Modelle, LIME-Hilfen, Segmente und Statistik stehen nur hier.
Seeds und Hyperparameter gibt es damit genau einmal.

Abgestimmt auf die Präsentation und das Projekt aibis-xai (gleiche Eingabespalten, gleiche Modelleinstellungen,
gleicher Split, feste Schwelle 0,5, gleiche LIME- und PFI-Einstellungen, gleiche Segmentierung).
"""
import re, hashlib, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
from scipy.special import logit
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, silhouette_score, f1_score
from lime.lime_tabular import LimeTabularExplainer

SEED = 42
HERE = Path(__file__).resolve().parent
CSV = HERE / "emp_attrition.csv"
ART = HERE / "artifacts"
ORANGE, GREY, BLUE = "#F29400", "#9B9F9E", "#5E6465"   # Uni-Passau-Palette: Orange, Grau, Dunkelgrau
THS = np.linspace(.05, .9, 86)                      # Kandidaten für Schwellen-Regler und Kostenkurve
EXCLUDE = ["Attrition", "Left", "EmployeeNumber", "Gender", "Age", "MaritalStatus"]   # Ziel, ID und sensible Spalten: nie Modell-Eingabe
KM_NUM = ["Age", "MonthlyIncome", "YearsAtCompany", "DistanceFromHome"]               # Merkmale der Segmentierung (k-Means)
K_SEG = 3
TEST_SHARE = .25
N_TREES, MIN_LEAF_RF = 300, 10                      # Random Forest
TREE_DEPTH, MIN_LEAF_TREE = 4, 20                   # Vergleichsbasis: Entscheidungsbaum
THRESHOLD = .5                                      # feste Entscheidungsschwelle (kein Tuning)
LIME_N, LIME_SAMPLES = 8, 5000                      # LIME: 8 Faktoren, 5.000 Stichproben
PFI_REPEATS = 30                                    # Permutation Importance: 30 Mischungen je Spalte
SPLIT_SEEDS = range(6)                              # Robustheitscheck: sechs andere Splits
LIME_AGG_N = 120                                    # Personen für das aggregierte LIME
BANDS = dict(                                       # gleiche Gruppen wie in der EDA der Präsentation
    age=([17, 25, 35, 45, 60], ["18-25", "26-35", "36-45", "46-60"]),
    tenure=([-1, 2, 5, 10, 40], ["0-2", "3-5", "6-10", "over 10"]))


def code_hash():
    """Hash über Daten und Code: damit erkennt die App veraltete Artefakte."""
    h = hashlib.sha256()
    for p in [CSV, HERE / "common.py", HERE / "prepare.py"]:
        h.update(p.read_bytes() if p.exists() else b"")
    return h.hexdigest()[:16]


# ---------- Daten ----------
def encode(raw, cats):
    """Text-Spalten in Zahlencodes (Reihenfolge = alphabetisch, wie pandas-Kategorien). Spaltenreihenfolge bleibt erhalten."""
    X = raw.copy()
    for c, levels in cats.items():
        X[c] = pd.Categorical(X[c], categories=levels).codes
    return X


def load_data(path=CSV):
    df = pd.read_csv(path, encoding="utf-8-sig")
    y = df["Attrition"].map({"Yes": 1, "No": 0, 1: 1, 2: 0}); assert y.notna().all()
    const = [c for c in df.columns if df[c].nunique() == 1]
    raw = df.drop(columns=[c for c in EXCLUDE if c in df.columns] + const)
    cat = raw.select_dtypes(exclude="number").columns.tolist()
    num = [c for c in raw.columns if c not in cat]
    cats = {c: sorted(raw[c].unique()) for c in cat}
    return dict(df=df, X=encode(raw, cats), raw=raw, y=y, cat=cat, num=num, cats=cats, const=const)


def split(X, y):
    return train_test_split(X, y, test_size=TEST_SHARE, stratify=y, random_state=SEED)


# ---------- Modelle ----------
def rf_model(**params):
    """Random Forest (Hauptmodell): 300 Bäume, mind. 10 Personen je Blatt, balancierte Klassengewichte."""
    kw = dict(n_estimators=N_TREES, min_samples_leaf=MIN_LEAF_RF, class_weight="balanced", random_state=SEED, n_jobs=-1); kw.update(params)
    return RandomForestClassifier(**kw)


def tree_model():
    """Einzelner Entscheidungsbaum als Vergleichsbasis: Tiefe 4, mind. 20 Personen je Blatt."""
    return DecisionTreeClassifier(max_depth=TREE_DEPTH, min_samples_leaf=MIN_LEAF_TREE, class_weight="balanced", random_state=SEED)


def candidates():
    return {"Entscheidungsbaum (Tiefe 4)": tree_model(), "Random Forest": rf_model()}


def cv5():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def cv_proba(model, X, y):
    """Out-of-Fold-Scores auf den Trainingsdaten (für Kalibrierung und Kostenkurve)."""
    return cross_val_predict(model, X, y, cv=cv5(), method="predict_proba")[:, 1]


def train_main(Xtr, ytr):
    model = rf_model().fit(Xtr, ytr)
    return model, cv_proba(rf_model(), Xtr, ytr)


def gini_importance(model, cols):
    """Eingebaute Wichtigkeit des Random Forest."""
    return pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)


def flag(p, t=THRESHOLD):
    """Warnung = Score über der Schwelle (wie model.predict bei 0,5)."""
    return np.asarray(p) > t


def test_row(yte, p, t=THRESHOLD):
    pred = flag(p, t); tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    rec, prec = tp / (tp + fn), (tp / (tp + fp) if tp + fp else 0.)
    return dict(Accuracy=(tp + tn) / len(pred), Recall=rec, Precision=prec, F1=(2 * prec * rec / (prec + rec) if prec + rec else 0.),
                ROC_AUC=roc_auc_score(yte, p), PR_AUC=average_precision_score(yte, p), Schwelle=t, Fehlalarme=int(fp), erkannt=int(tp))


def metrics(yte, p, T=THRESHOLD):
    tn, fp, fn, tp = confusion_matrix(yte, flag(p, T)).ravel()
    return dict(tp=int(tp), fn=int(fn), fp=int(fp), tn=int(tn), recall=tp / (tp + fn), precision=tp / (tp + fp),
                accuracy=(tp + tn) / len(yte), auc=roc_auc_score(yte, p), pr=average_precision_score(yte, p), T=T, n_te=len(yte), pos_te=int(yte.sum()))


def select_cases(yte, p_te):
    """Drei Testpersonen nach Risikoscore: höchster (c1), am nächsten an 0,5 (c2), niedrigster (c3)."""
    res = pd.DataFrame({"y": yte.values, "p": p_te}, index=yte.index)
    return res, {"c1": int(res.p.idxmax()), "c2": int((res.p - .5).abs().idxmin()), "c3": int(res.p.idxmin())}


# ---------- LIME ----------
class LimeBundle:
    """LIME für das Hauptmodell (8 Faktoren, 5.000 Stichproben, Standard-Kernel).
    explain(): frisch geseedeter Explainer je Person, das Ergebnis hängt nicht von der Aufrufreihenfolge ab.
    explain_sequence(): ein gemeinsamer Explainer für mehrere Personen nacheinander (so rechnet das Projekt aibis-xai die drei Fälle)."""
    def __init__(self, model, Xtr, Xte, cats):
        self.model, self.Xtr, self.Xte, self.cols = model, Xtr, Xte, list(Xtr.columns)
        self.cat_idx = [self.cols.index(c) for c in cats]
        self.cat_names = {self.cols.index(c): list(v) for c, v in cats.items()}

    def predict_fn(self, a):
        return self.model.predict_proba(pd.DataFrame(a, columns=self.cols))

    def explainer(self, seed=SEED):
        return LimeTabularExplainer(self.Xtr.to_numpy(), feature_names=self.cols, class_names=["Stayed", "Left"],
                                    categorical_features=self.cat_idx, categorical_names=self.cat_names, random_state=seed)

    def _run(self, expl, idx):
        e = expl.explain_instance(self.Xte.loc[idx].to_numpy(), self.predict_fn, num_features=LIME_N, num_samples=LIME_SAMPLES)
        return [(f, float(w)) for f, w in e.as_list()], float(e.score)

    def explain(self, idx, seed=SEED):
        return self._run(self.explainer(seed), idx)

    def explain_sequence(self, idxs, seed=SEED):
        expl = self.explainer(seed)
        return {int(i): self._run(expl, i) for i in idxs}


def feat_of(cond, cols):
    for c in sorted(cols, key=len, reverse=True):
        if re.search(r"(?<![A-Za-z])" + re.escape(c) + r"(?![A-Za-z])", cond):
            return c
    return cond


def lime_aggregate(lime_by_idx, ids, cols):
    """Mittleres |Gewicht| je Merkmal über die Personen ids (fehlend = 0)."""
    agg = {}
    for i in ids:
        for cond, w in lime_by_idx[i][0]:
            agg.setdefault(feat_of(cond, cols), []).append(abs(w))
    return pd.Series({f: np.sum(v) / len(ids) for f, v in agg.items()}).sort_values(ascending=False)


def agg_sample(index, n=LIME_AGG_N):
    return [int(i) for i in np.random.RandomState(SEED).choice(index, n, replace=False)]


# ---------- Segmente und Statistik ----------
def kmeans_segments(df, y, k=K_SEG):
    """k-Means auf Alter, Einkommen, Betriebszugehörigkeit und Pendelweg (nur Beschreibung der Belegschaft, kein Modell-Input)."""
    Z = StandardScaler().fit_transform(df[KM_NUM])
    ks = list(range(1, 9)); inertia = [float(KMeans(kk, n_init=10, random_state=SEED).fit(Z).inertia_) for kk in ks]
    sil = [np.nan] + [float(silhouette_score(Z, KMeans(kk, n_init=10, random_state=SEED).fit(Z).labels_)) for kk in ks[1:]]
    km = KMeans(k, n_init=10, random_state=SEED).fit(Z); seg = pd.Series(km.labels_, index=df.index, name="Segment")
    prof = df.groupby(seg).agg(n=("Age", "size"), Alter=("Age", "mean"), Einkommen=("MonthlyIncome", "mean"),
                               Zugehörigkeit=("YearsAtCompany", "mean"), Entfernung=("DistanceFromHome", "mean")).round(1)
    prof["Kündigungen"] = y.groupby(seg).sum().astype(int); prof["Kündigungsquote %"] = (y.groupby(seg).mean() * 100).round(1)
    prof["Name"] = "Younger, living close"
    prof.loc[prof["Entfernung"].idxmax(), "Name"] = "Younger, long commute"
    prof.loc[prof["Einkommen"].idxmax(), "Name"] = "Senior, high earners"
    return dict(ks=ks, inertia=inertia, sil=sil, seg=seg, prof=prof, Z=Z, centers=km.cluster_centers_)


def stat_tables(df, X, y, cat, num):
    def cramers_v(a, b):
        t = pd.crosstab(a, b); return np.sqrt(chi2_contingency(t)[0] / (t.values.sum() * (min(t.shape) - 1)))
    cv = pd.Series({c: cramers_v(df[c], y) for c in cat}).sort_values(ascending=False)
    mw = {}
    for c in num:
        a, b = X.loc[y == 1, c], X.loc[y == 0, c]; u = mannwhitneyu(a, b).statistic / (len(a) * len(b)); mw[c] = u - .5   # AUC-Effekt minus 0,5
    mw = pd.Series(mw); mw = mw.reindex(mw.abs().sort_values(ascending=False).index)
    c = X[num].corr(method="spearman")
    pairs = c.where(np.triu(np.ones(c.shape), 1).astype(bool)).stack().sort_values(key=abs, ascending=False).head(8)
    return dict(cramers=cv, mw=mw, pairs=pairs)


def tree_text(raw, y, cat):
    """Lesbarer Baum für die EDA (Text-Spalten als Dummies, gleiche Einstellungen wie die Vergleichsbasis)."""
    from sklearn.tree import export_text
    Xd = pd.get_dummies(raw, columns=cat, dtype=float)
    return export_text(tree_model().fit(Xd, y), feature_names=list(Xd.columns), show_weights=False)


def cluster_cases(segd, test_index):
    """Ein Fall je k-Means-Segment: die Testperson, die dem Segment-Mittelpunkt am nächsten liegt (repräsentativ, nicht zufällig)."""
    out = {}
    for s_ in range(len(segd["centers"])):
        idx = [int(i) for i in test_index if segd["seg"].loc[i] == s_]
        d = [np.linalg.norm(segd["Z"][i] - segd["centers"][s_]) for i in idx]
        out[s_] = idx[int(np.argmin(d))]
    return out


def bootstrap_ci(yte, p, T=THRESHOLD, n=2000):
    """95-%-Bootstrap-Intervalle (Perzentile) für ROC-AUC, Recall und Precision auf dem Testset."""
    rng = np.random.RandomState(SEED); yv = np.asarray(yte); pv = np.asarray(p); a, r, pr = [], [], []
    for _ in range(n):
        i = rng.randint(0, len(yv), len(yv)); yb, pb = yv[i], pv[i]
        if yb.sum() == 0 or yb.sum() == len(yb): continue
        pred = pb > T; tp = (pred & (yb == 1)).sum()
        a.append(roc_auc_score(yb, pb)); r.append(tp / yb.sum()); pr.append(tp / max(pred.sum(), 1))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return dict(auc=q(a), recall=q(r), precision=q(pr))


# ---------- Kalibrierung, Robustheit, Kosten-Nutzen ----------
def fit_calibrator(p_cv, ytr):
    """Platt-Skalierung: logistische Regression auf dem logit der Out-of-Fold-Scores des Trainingssets.
    Rangfolge (AUC) bleibt unberührt, nur die Skala wird zur Wahrscheinlichkeit."""
    z = logit(np.clip(np.asarray(p_cv), 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return LogisticRegression(C=1e6, max_iter=1000).fit(z, ytr)


def calibrate(cal, p):
    z = logit(np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return cal.predict_proba(z)[:, 1]


def reliability(y, p, bins=5):
    """Zuverlässigkeitstabelle: je Quantil-Bin mittlere Vorhersage vs. tatsächlicher Anteil Kündigungen."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}); d["bin"] = pd.qcut(d.p, bins, duplicates="drop")
    return d.groupby("bin", observed=True).agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index(drop=True)


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def split_robustness(X, y, seeds=SPLIT_SEEDS):
    """Dieselben Einstellungen auf mehreren anderen stratifizierten 75/25-Splits (Schwelle fest 0,5)."""
    rows = []
    for s_ in seeds:
        a, b, ya, yb = train_test_split(X, y, test_size=TEST_SHARE, stratify=y, random_state=s_)
        r = test_row(yb, rf_model().fit(a, ya).predict_proba(b)[:, 1])
        rows.append(dict(seed=s_, ROC_AUC=r["ROC_AUC"], PR_AUC=r["PR_AUC"], Recall=r["Recall"], Precision=r["Precision"], Fehlalarme=r["Fehlalarme"]))
    return pd.DataFrame(rows).set_index("seed")


def cost_curve(y, p, c_conv, c_loss, r, ths=THS):
    """Erwartete Gesamtkosten je Schwelle. Jede Warnung kostet ein Gespräch (c_conv). Ein verpasster Abgang kostet c_loss,
    ein gewarnter Abgang wird mit Wahrscheinlichkeit r gehalten (Kosten dann (1 - r) * c_loss)."""
    yv, pv = np.asarray(y), np.asarray(p); out = []
    for t in ths:
        pred = pv > t; tp = int((pred & (yv == 1)).sum()); fp = int((pred & (yv == 0)).sum()); fn = int((~pred & (yv == 1)).sum())
        out.append(dict(T=float(t), warnungen=tp + fp, erkannt=tp, kosten=c_conv * (tp + fp) + c_loss * (fn + (1 - r) * tp)))
    return pd.DataFrame(out)


COST_DEFAULT = dict(c_conv=500.0, c_loss=25000.0, r=0.30)   # Platzhalter-Annahmen, mit HR/Finance klären
