"""Passau MedCo: Attrition-Dashboard (AIBIS Exercise 2, Gruppe 1, XAI-Framework: LIME)
Start: python prepare.py (einmalig), danach: streamlit run app.py
Das Dashboard liest nur artifacts/ und startet sofort. Nur der Tab "Was wäre wenn?" rechnet live."""
import re, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import joblib, numpy as np, pandas as pd, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import common as C

ORANGE, BLUE, GREY, RED = C.ORANGE, C.BLUE, C.GREY, "#B35C00"
st.set_page_config(page_title="Passau MedCo: Attrition", layout="wide", initial_sidebar_state="expanded")
EN = st.session_state.get("lang", "EN") == "EN"
def L(de, en): return en if EN else de

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family:'Inter',Arial,system-ui,-apple-system,'Segoe UI',sans-serif}
.block-container{max-width:min(96vw,1900px);padding:1.4rem 2.6rem 3rem 2.6rem}
header[data-testid="stHeader"]{background:transparent}
.hero{background:linear-gradient(120deg,#F2F2F2 0%,#F2F2F2 60%,#FDE8CC 100%);border:none;border-bottom:3px solid #F29400;border-radius:12px;padding:26px 32px;margin-bottom:14px}
.hero h1{margin:0;font-size:2.0rem;font-weight:800;letter-spacing:-.02em;color:#6D6E70;padding:0}
.hero p{margin:6px 0 0 0;color:#6D6E70;font-size:.95rem}
.hero .tag{display:inline-block;background:#F2940022;color:#B86E00;border:1px solid #F2940066;border-radius:999px;padding:2px 12px;font-size:.78rem;font-weight:600;margin-bottom:10px}
.kpi{background:#F2F2F2;border:none;border-radius:8px;padding:14px 18px;height:100%;margin-bottom:12px}
.kpi .v{font-size:1.65rem;font-weight:800;color:#F29400;line-height:1.15;white-space:nowrap}
.kpi .l{font-size:.7rem;color:#6D6E70;text-transform:uppercase;letter-spacing:.03em;margin-top:2px;white-space:nowrap}
[role="tablist"]{gap:8px;border-bottom:none;flex-wrap:wrap}
[role="tab"]{background:#F2F2F2;border:1px solid #F2F2F2;border-radius:999px;padding:8px 18px;height:auto;color:#4D4D4D;font-weight:600}
[role="tab"][aria-selected="true"]{background:#F29400;border-color:#F29400;color:#fff}
[role="tab"] p{color:inherit;font-weight:600;font-size:.95rem}
.react-aria-SelectionIndicator,[data-baseweb="tab-highlight"],[data-baseweb="tab-border"]{display:none!important}
h1,h2,h3{color:#6D6E70}
h2,h3{border-left:5px solid #F29400;padding-left:12px}
[data-testid="stMetric"]{background:#F2F2F2;border:none;border-radius:8px;padding:10px 14px}
[data-testid="stMetricValue"]{color:#F29400;white-space:nowrap}
.rec{background:#F2F2F2;border:none;border-left:5px solid #F29400;border-radius:8px;padding:10px 16px;height:100%;margin-bottom:12px}
.rec b{color:#C77A00}.rec span{color:#4D4D4D;font-size:.88rem}
.note{background:#FDE8CC;border-left:5px solid #F29400;border-radius:8px;padding:10px 14px;color:#4D4D4D;font-size:.92rem;margin:6px 0}
</style>""", unsafe_allow_html=True)

# ---------- Daten und Artefakte (nur lesen) ----------
@st.cache_data
def load_df(): return C.load_data()
@st.cache_resource
def load_art():
    p = C.ART / "results.joblib"
    return joblib.load(p) if p.exists() else None
@st.cache_resource
def load_model(): return joblib.load(C.ART / "model.joblib")

A = load_art()
if A is None:
    st.error(L("Keine Artefakte gefunden. Bitte zuerst `python prepare.py` ausführen (ca. 2 Minuten), dann die App neu starten.",
               "No artifacts found. Please run `python prepare.py` first (about 2 minutes), then restart the app.")); st.stop()
D = load_df(); df, X, y, cat, num, cats = D["df"], D["X"], D["y"], D["cat"], D["num"], D["cats"]
model = load_model()
T0, METR, cases, res = A["T"], A["metr"], A["cases"], A["res"]
yte, p_te = A["yte"], A["p_te"]
cases_all = {**cases, **{f"s{j}": v for j, v in A["ccases"].items()}}; ALL_KEYS = list(cases_all) + ["own"]

def plot(fig, h=380, **kw):
    fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h, colorway=[ORANGE, GREY, BLUE, "#FAC57A", "#C9CCCB"],
                      margin=dict(l=10, r=10, t=40, b=10), font=dict(family="Inter, Arial, sans-serif", size=13, color="#4D4D4D"), **kw)
    fig.update_xaxes(gridcolor="#E3E3E3"); fig.update_yaxes(gridcolor="#E3E3E3")
    st.plotly_chart(fig, width="stretch")
def kpi(col, v, l): col.markdown(f"<div class='kpi'><div class='v'>{v}</div><div class='l'>{l}</div></div>", unsafe_allow_html=True)
def note(t):
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    st.markdown(f"<div class='note'>{t}</div>", unsafe_allow_html=True)
cnt = lambda n: f"{n:,}" if EN else f"{n:,}".replace(",", ".")
def case_label(k):
    if k.startswith("s"):
        pr_ = A["seg"]["prof"].loc[int(k[1:])]
        return L(f"Segment {k[1:]} (k-Means): repräsentative Person · n={int(pr_['n'])}, Quote {pr_['Kündigungsquote %']:.0f} %", f"Segment {k[1:]} (k-means): representative person · n={int(pr_['n'])}, rate {pr_['Kündigungsquote %']:.0f} %")
    return {"c1": L("Fall 1: höchstes Risiko", "Case 1: highest risk"), "c2": L("Fall 2: Grenzfall (Score nahe 0,5)", "Case 2: borderline (score near 0.5)"),
            "c3": L("Fall 3: niedrigstes Risiko", "Case 3: lowest risk"), "own": L("Eigene Auswahl (Zeilenindex im Testset)", "Custom selection (test-set row index)")}[k]
def hbar(s, color, xtitle, h=380, signed=False):
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=[ORANGE if v > 0 else BLUE for v in s.values] if signed else color))
    fig.update_layout(xaxis_title=xtitle, yaxis=dict(autorange="reversed")); plot(fig, h)

FRIENDLY = {"OverTime": ("Überstunden", "Overtime"), "StockOptionLevel": ("Aktienoptionen", "Stock options"), "JobSatisfaction": ("Arbeitszufriedenheit", "Job satisfaction"),
    "EnvironmentSatisfaction": ("Zufriedenheit mit Umfeld", "Environment satisfaction"), "MaritalStatus": ("Familienstand", "Marital status"), "BusinessTravel": ("Dienstreisen", "Business travel"),
    "MonthlyIncome": ("Einkommen", "Income"), "Age": ("Alter", "Age"), "YearsAtCompany": ("Betriebszugehörigkeit", "Tenure"), "Department": ("Abteilung", "Department"),
    "WorkLifeBalance": ("Work-Life-Balance", "Work-life balance"), "JobLevel": ("Job-Level", "Job level"), "NumCompaniesWorked": ("Frühere Arbeitgeber", "Previous employers"),
    "TotalWorkingYears": ("Berufserfahrung", "Total experience"), "DistanceFromHome": ("Pendelweg", "Commute"), "YearsWithCurrManager": ("Jahre beim Vorgesetzten", "Years with manager"),
    "YearsInCurrentRole": ("Jahre in aktueller Rolle", "Years in role"), "YearsSinceLastPromotion": ("Jahre seit Beförderung", "Years since promotion"), "JobInvolvement": ("Engagement", "Job involvement"),
    "RelationshipSatisfaction": ("Zufriedenheit Kollegen", "Relationship satisfaction"), "TrainingTimesLastYear": ("Schulungen", "Trainings"), "JobRole": ("Position", "Job role"),
    "EducationField": ("Studienfeld", "Education field"), "Education": ("Bildung", "Education"), "Gender": ("Geschlecht", "Gender"), "PercentSalaryHike": ("Gehaltserhöhung %", "Salary hike %"),
    "PerformanceRating": ("Leistungsbewertung", "Performance rating")}
def fr(f): return FRIENDLY[f][0 if not EN else 1] if f in FRIENDLY else f
def nice(cond):
    f = C.feat_of(cond, A["cols"]); o = cond.replace(f, fr(f), 1).replace("<=", "≤")
    o = re.sub(r"(\d+)\.00\b", r"\1", o); o = re.sub(r"=Yes$", L(": Ja", ": Yes"), o); return re.sub(r"=No$", L(": Nein", ": No"), o)
@st.cache_resource
def lime_bundle():
    Xtr_, Xte_, _, _ = C.split(X, y); return C.LimeBundle(model, Xtr_, Xte_, cats)
@st.cache_data
def live_lime(i): return lime_bundle().explain(int(i))
def get_lime(i): return A["lime"][int(i)] if int(i) in A["lime"] else live_lime(int(i))

# ---------- Sidebar ----------
stale = A["meta"]["hash"] != C.code_hash()
with st.sidebar:
    st.image(str(Path(__file__).parent / "assets" / "uni_passau_logo.png"), width=200)
    st.markdown("<div style='font-size:1.05rem;font-weight:700;color:#6D6E70;margin:2px 0 10px 0'>Passau MedCo</div>", unsafe_allow_html=True)
    st.radio("Sprache / Language", ["EN", "DE"], horizontal=True, key="lang")
    view = st.radio("Ansicht / View", ["dash", "adv"], key="view", format_func=lambda v: {"dash": L("Dashboard (1 Seite)", "Dashboard (1 page)"), "adv": L("Advanced (Details & Tuning)", "Advanced (details & tuning)")}[v])
    st.caption(L("**Dashboard:** kompakte Übersicht für das Management.  \n**Advanced:** Daten, Analysen, Parameter und Was-wäre-wenn.", "**Dashboard:** compact overview for management.  \n**Advanced:** data, analyses, parameters and what-if."))
    if stale:
        st.warning(L("Artefakte sind älter als Daten oder Code. Bitte `python prepare.py` erneut ausführen.", "Artifacts are older than data or code. Please re-run `python prepare.py`."))

# ---------- 1-Seiten-Dashboard (nicht scrollbar, für das Management) ----------
if view == "dash":
    st.markdown("<style>.block-container{padding-top:3rem!important;padding-bottom:1rem!important;max-width:min(98vw,1900px)!important}[data-testid='stVerticalBlock']{gap:.85rem}h4{margin:0 0 .35rem 0!important;padding:0!important;font-size:1.02rem!important;font-weight:700!important}.rec{padding:14px 20px!important;margin-top:.5rem}.stRadio label{font-size:.85rem}</style>", unsafe_allow_html=True)
    tc, *kc = st.columns([3.1, 1, 1, 1, 1, 1])
    tc.markdown(f"<div style='line-height:1.15'><span style='font-size:1.4rem;font-weight:800;color:#6D6E70;white-space:nowrap'>{L('Mitarbeiter-Fluktuation verstehen', 'Understanding employee attrition')}</span><br><span style='color:#6D6E70;font-size:.85rem'>Passau MedCo · Random Forest + LIME</span></div>", unsafe_allow_html=True)
    kpi(kc[0], cnt(len(df)), L("Mitarbeitende", "Employees")); kpi(kc[1], f"{y.mean()*100:.0f} %", L("Fluktuation", "Attrition rate"))
    kpi(kc[2], f"{METR['auc']:.2f}", L("Güte (AUC)", "AUC (test)")); kpi(kc[3], f"{METR['tp']} / {METR['tp'] + METR['fn']}", L("Abgänge erkannt", "Leavers detected")); kpi(kc[4], f"{METR['fp']}", L("Fehlalarme", "False alarms"))
    p1, p2, p3 = st.columns([1.25, 1, 1.3])
    with p1:
        st.markdown("#### " + L("① Wo steckt das Risiko?", "① Where is the risk?"))
        fac = [(L("Überstunden", "Overtime"), df.OverTime == "Yes"), (L("Keine Aktienoptionen", "No stock options"), df.StockOptionLevel == 0), (L("Häufige Dienstreisen", "Frequent travel"), df.BusinessTravel == "Travel_Frequently"),
               (L("Einkommen ≤ 3.000 €", "Income ≤ €3,000"), df.MonthlyIncome <= 3000), (L("Erstes Jahr im Betrieb", "First year at company"), df.YearsAtCompany <= 1)]
        ri, ro = [y[m].mean() * 100 for _, m in fac], [y[~m].mean() * 100 for _, m in fac]; lbl = [n for n, _ in fac]
        fig = go.Figure([go.Bar(y=lbl, x=ri, orientation="h", name=L("Risikogruppe", "Risk group"), marker_color=ORANGE, text=[f"{v:.0f} %" for v in ri], textposition="outside"),
                         go.Bar(y=lbl, x=ro, orientation="h", name=L("übrige Belegschaft", "rest of workforce"), marker_color=GREY, text=[f"{v:.0f} %" for v in ro], textposition="outside")])
        fig.add_vline(x=y.mean() * 100, line_dash="dash", line_color="#4D4D4D", opacity=.6)
        fig.update_layout(barmode="group", yaxis_autorange="reversed", xaxis_range=[0, max(ri) * 1.22], legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), xaxis_title=L("Quote in % (gestrichelt: Ø)", "Rate in % (dashed: avg)")); plot(fig, 365)
    with p2:
        st.markdown("#### " + L("② Was treibt das Modell?", "② What drives the model?"))
        im = A["imp"]["mean"].head(6); im = im / im.max() * 100
        fig = go.Figure(go.Bar(x=im.values, y=[fr(f) for f in im.index], orientation="h", marker_color=ORANGE, text=[f"{v:.0f}" for v in im.values], textposition="outside"))
        fig.update_layout(yaxis_autorange="reversed", xaxis_range=[0, 135], xaxis_title=L("relativer Einfluss", "relative influence")); plot(fig, 365)
    with p3:
        st.markdown("#### " + L("③ Warum wird diese Person markiert?", "③ Why is this person flagged?"))
        short = {"c1": L("Hohes Risiko", "High risk"), "c2": L("Grenzfall", "Borderline"), "c3": L("Niedriges Risiko", "Low risk")}
        ck = st.radio("case", ["c1", "c2", "c3"], horizontal=True, format_func=short.get, label_visibility="collapsed", key="dash_case"); ci_ = cases[ck]
        sc = float(res.loc[ci_, "p"]); flag = sc > T0; pr_ = df.loc[ci_]
        st.markdown(f"<div style='font-size:.9rem;color:#4D4D4D'><b style='color:{ORANGE if flag else BLUE}'>{L('Risikoscore', 'Risk score')} {sc:.2f}</b> · {L('Schwelle', 'threshold')} {T0:.2f} → <b>{L('Warnung', 'flagged') if flag else L('keine Warnung', 'not flagged')}</b> · {L('tatsächlich', 'actual')}: <b>{L('gekündigt', 'left') if res.loc[ci_, 'y'] == 1 else L('geblieben', 'stayed')}</b><br><span style='color:#6D6E70'>{pr_.Age} {L('J.', 'y')} · {pr_.JobRole} · {pr_.MonthlyIncome:,} € · {L('Überstunden', 'overtime')}: {L('Ja', 'yes') if pr_.OverTime == 'Yes' else L('Nein', 'no')}</span></div>", unsafe_allow_html=True)
        lst, _r2 = get_lime(ci_); lst = lst[:5][::-1]
        fig = go.Figure(go.Bar(x=[w for _, w in lst], y=[nice(f) for f, _ in lst], orientation="h", marker_color=[ORANGE if w > 0 else BLUE for _, w in lst]))
        fig.update_layout(xaxis_title=L("← bleibt   |   kündigt →", "← stays   |   leaves →")); fig.add_vline(x=0, line_color="#4D4D4D", opacity=.5); plot(fig, 277)
    rr = [(L("Überstunden abbauen", "Reduce overtime"), L(f"Quote mit Überstunden {ri[0]:.0f} %, ohne {ro[0]:.0f} %. Last in Risikogruppen prüfen, Kapazität anpassen.", f"Rate with overtime {ri[0]:.0f} %, without {ro[0]:.0f} %. Review load in risk groups, adjust capacity.")),
          (L("Beteiligung ausbauen", "Extend equity"), L(f"Ohne Aktienoptionen {ri[1]:.0f} %, mit {ro[1]:.0f} %. Modelle auch für untere Stufen anbieten.", f"Without stock options {ri[1]:.0f} %, with {ro[1]:.0f} %. Offer schemes to lower levels too.")),
          (L("Einstieg stärken", "Strengthen onboarding"), L(f"Erstes Jahr {ri[4]:.0f} %, Einkommen ≤ 3.000 € {ri[3]:.0f} %. Onboarding und Einstiegsgehälter prüfen.", f"First year {ri[4]:.0f} %, income ≤ €3,000 {ri[3]:.0f} %. Review onboarding and entry-level pay."))]
    for col_, (h_, t_) in zip(st.columns(3), rr): col_.markdown(f"<div class='rec'><b>{h_}</b><br><span>{t_}</span></div>", unsafe_allow_html=True)
    st.caption(L("Maßnahmen sind Hypothesen: Das Modell und LIME zeigen Einflüsse, keine Ursachen. Mehr Details, Parameter und Was-wäre-wenn unter „Advanced“ in der Seitenleiste.", "Measures are hypotheses: the model and LIME show influences, not causes. More detail, parameters and what-if under “Advanced” in the sidebar."))
    st.stop()

# ---------- Advanced: Kopf ----------
st.markdown(f"""<div class='hero'><span class='tag'>Advanced · AIBIS · Exercise 2 · Gruppe 1 · LIME</span>
<h1>{L("Passau MedCo: Details, Analysen und Parameter", "Passau MedCo: details, analyses and parameters")}</h1>
<p>{L("Entscheidungsunterstützung, keine Entscheidung über Personen. Erklärungen zeigen Einflüsse im Modell, keine Ursachen. Datensatz: IBM HR Analytics (fiktiv).",
     "Decision support, not decisions about individuals. Explanations show influences within the model, not causes. Dataset: IBM HR Analytics (fictional).")}</p></div>""", unsafe_allow_html=True)
k = st.columns(5)
kpi(k[0], cnt(len(df)), L("Mitarbeitende", "Employees")); kpi(k[1], f"{y.mean()*100:.1f} %", L("Kündigungsquote", "Attrition rate"))
kpi(k[2], f"{METR['auc']:.2f}", L("ROC-AUC (Test)", "ROC-AUC (test)")); kpi(k[3], f"{T0:.2f}", L("Schwelle", "Threshold"))
kpi(k[4], "Random Forest", L("Modell", "Model"))
st.write("")
tabs = st.tabs([L("0 Daten & Bereinigung", "0 Data & cleaning"), L("1 Belegschaft (EDA)", "1 Workforce (EDA)"), L("2 Modell", "2 Model"), L("3 Einzelfall (LIME)", "3 Single case (LIME)"),
                L("4 Global", "4 Global"), L("5 Was wäre wenn?", "5 What if?"), L("6 Empfehlungen", "6 Recommendations")])
t0, t1, t2, t3, t4, t5, t6 = tabs

# ---------- 0 Daten ----------
with t0:
    st.subheader(L("Wie sauber sind die Daten, und was haben wir bereinigt?", "How clean is the data, and what did we clean?"))
    c = st.columns(4); c[0].metric(L("Zeilen", "Rows"), cnt(len(df))); c[1].metric(L("Spalten (roh)", "Columns (raw)"), df.shape[1])
    c[2].metric(L("Fehlende Werte", "Missing values"), int(df.isna().sum().sum())); c[3].metric(L("Duplikate", "Duplicates"), int(df.duplicated().sum()))
    pr = f"{y.mean()*100:.1f} %"
    a, b = st.columns([1.6, 1])
    with a:
        st.table(pd.DataFrame([[L("Fehlende Werte / Duplikate", "Missing values / duplicates"), L("keine gefunden, nichts zu bereinigen", "none found, nothing to clean")],
            [L("Konstante Spalten", "Constant columns"), L("entfernt: ", "removed: ") + ", ".join(A["const"])],
            [L("ID-Spalte", "ID column"), L("entfernt: EmployeeNumber", "removed: EmployeeNumber")],
            [L("Zielvariable", "Target variable"), L("Attrition als 1 (Yes) / 0 (No)", "Attrition coded as 1 (Yes) / 0 (No)")],
            [L("Merkmale", "Features"), L(f"{X.shape[1]} verwendet ({len(cat)} kategorial). Nicht verwendet: Alter, Geschlecht, Familienstand (sensibel, nur beschrieben)", f"{X.shape[1]} used ({len(cat)} categorical). Not used: age, gender, marital status (sensitive, described only)")],
            [L("Klassenverteilung", "Class balance"), L(f"{pr} Kündigungen, daher ROC-AUC statt Accuracy", f"{pr} leavers, so ROC-AUC instead of accuracy")],
            [L("Split", "Split"), L("75 % Training (1.102) / 25 % Test (368), stratifiziert, Seed 42", "75 % train (1,102) / 25 % test (368), stratified, seed 42")]],
            columns=[L("Schritt", "Step"), L("Ergebnis", "Result")]).set_index(L("Schritt", "Step")))
    with b:
        v = y.value_counts().sort_index()
        fig = go.Figure(go.Bar(x=[L("bleibt", "stays"), L("kündigt", "leaves")], y=v.values, marker_color=[GREY, ORANGE], text=v.values, textposition="outside"))
        fig.update_layout(yaxis_title=L("Anzahl", "Count"), title=L("Klassenverteilung", "Class balance")); plot(fig, 320)
    with st.expander(L("Rohdaten ansehen", "View raw data")): st.dataframe(df, height=300)

# ---------- 1 EDA ----------
with t1:
    st.subheader(L("Welche Merkmale beschreiben unsere Belegschaft, welche Muster gibt es?", "Which characteristics describe our workforce, and which patterns appear?"))
    nm = ["Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears", "DistanceFromHome"]
    ds = df[nm].agg(["mean", "median", "std", "min", "max"]).T.round(1)
    ds.columns = [L("Mittelwert", "Mean"), "Median", L("Std.abw.", "Std. dev."), "Min", "Max"]
    ds[L("Ø bleibt", "Mean stays")] = df.loc[y == 0, nm].mean().round(1); ds[L("Ø kündigt", "Mean leaves")] = df.loc[y == 1, nm].mean().round(1)
    d1, d2 = st.columns([3, 2])
    d1.markdown(L("**Kennzahlen der Belegschaft (numerisch)**", "**Workforce profile (numeric)**")); d1.dataframe(ds)
    sh = pd.DataFrame([(c, k_, f"{v:.0f} %") for c in ["Gender", "Department", "MaritalStatus", "OverTime"] for k_, v in (df[c].value_counts(normalize=True) * 100).items()],
                      columns=[L("Merkmal", "Feature"), L("Ausprägung", "Value"), L("Anteil", "Share")])
    d2.markdown(L("**Zusammensetzung (kategorial)**", "**Composition (categorical)**")); d2.dataframe(sh, hide_index=True, height=245)
    opts = {L("Überstunden", "Overtime"): "OverTime", L("Position", "Job role"): "JobRole", L("Dienstreisen", "Business travel"): "BusinessTravel", L("Abteilung", "Department"): "Department",
            L("Aktienoptionen (Stufe)", "Stock options (level)"): "StockOptionLevel", L("Job-Level", "Job level"): "JobLevel",
            L("Work-Life-Balance (1 = niedrig)", "Work-life balance (1 = low)"): "WorkLifeBalance", L("Monatseinkommen (Viertel)", "Monthly income (quarters)"): "_inc",
            L("Betriebszugehörigkeit (Band)", "Tenure (band)"): "_ten", L("Entfernung (Band)", "Distance from home (band)"): "_dist", L("Alter (Band, nur beschreiben)", "Age (band, descriptive only)"): "_age"}
    col = opts[st.selectbox(L("Merkmal", "Feature"), list(opts))]
    yr = L("J.", "yr")
    s = {"_inc": lambda: pd.qcut(df.MonthlyIncome, 4, labels=[L("niedrigstes Viertel", "lowest quarter"), L("zweites Viertel", "second quarter"), L("drittes Viertel", "third quarter"), L("höchstes Viertel", "highest quarter")]),
         "_ten": lambda: pd.cut(df.YearsAtCompany, C.BANDS["tenure"][0], labels=[f"{b} {yr}" for b in C.BANDS["tenure"][1]]),
         "_dist": lambda: pd.cut(df.DistanceFromHome, [0, 5, 10, 20, 30], labels=["0–5 km", "6–10 km", "11–20 km", "21–30 km"]),
         "_age": lambda: pd.cut(df.Age, C.BANDS["age"][0], labels=C.BANDS["age"][1])}.get(col, lambda: df[col])()
    g = y.groupby(s, observed=True).agg(["mean", "size"]); g["mean"] *= 100
    if col == "JobRole": g = g.sort_values("mean", ascending=False)
    avg = y.mean() * 100
    a, b = st.columns([3, 2])
    with a:
        fig = go.Figure(go.Bar(x=[str(i) for i in g.index], y=g["mean"], marker_color=[ORANGE if v > avg else GREY for v in g["mean"]],
                               text=[f"{v:.0f} %<br>n={n}" for v, n in zip(g["mean"], g["size"])], textposition="outside"))
        fig.add_hline(y=avg, line_dash="dash", line_color="#4D4D4D", annotation_text=L(f"Ø {avg:.1f} %", f"avg {avg:.1f} %"))
        fig.update_layout(yaxis_title=L("Kündigungsquote in %", "Attrition rate in %"), yaxis_range=[0, g["mean"].max() * 1.3]); plot(fig, 400)
        st.caption(L("Orange = über dem Durchschnitt. Kleine Gruppen (n < 50) nicht als Beleg lesen. Korrelation ≠ Kausalität.", "Orange = above average. Do not read small groups (n < 50) as evidence. Correlation ≠ causation."))
    with b:
        piv = y.groupby([df.OverTime, df.JobLevel]).mean().unstack() * 100; npv = y.groupby([df.OverTime, df.JobLevel]).size().unstack()
        fig = go.Figure(go.Heatmap(z=piv.values, x=[str(c) for c in piv.columns], y=[str(i) for i in piv.index], colorscale="Oranges", zmin=0, zmax=60, showscale=False,
                                   text=[[f"{piv.iloc[i, j]:.0f} %<br>n={npv.iloc[i, j]}" for j in range(piv.shape[1])] for i in range(piv.shape[0])], texttemplate="%{text}"))
        fig.update_layout(title=L("Überstunden × Job-Level (Quote)", "Overtime × job level (rate)"), xaxis_title=L("Job-Level (1 = niedrigste Stufe)", "Job level (1 = lowest)")); plot(fig, 400)
    S = A["stats"]; c1, c2, c3 = st.columns(3)
    c1.markdown(L("**Stärkste Merkmalspaare (Spearman)**", "**Strongest feature pairs (Spearman)**"))
    c1.dataframe(pd.DataFrame({L("Merkmal A", "Feature A"): [i[0] for i in S["pairs"].index], L("Merkmal B", "Feature B"): [i[1] for i in S["pairs"].index], "ρ": S["pairs"].round(2).values}), hide_index=True)
    c2.markdown(L("**Kategorial vs. Kündigung (Cramér's V)**", "**Categorical vs. attrition (Cramér's V)**")); c2.dataframe(S["cramers"].head(8).round(3).rename("V"))
    c3.markdown(L("**Numerisch: Effektstärke (AUC − 0,5, Mann-Whitney)**", "**Numeric: effect size (AUC − 0.5, Mann-Whitney)**")); c3.dataframe(S["mw"].head(8).round(3).rename("Effekt" if not EN else "Effect"))
    sg = A["seg"]
    st.markdown(L("**k-Means-Segmente (k = 3 auf Alter, Einkommen, Betriebszugehörigkeit, Pendelweg)**", "**k-means segments (k = 3 on age, income, tenure, commute)**"))
    e1, e2 = st.columns([2, 1.4])
    prof = sg["prof"].set_index("Name")
    if EN: prof = prof.rename(columns={"Alter": "Age", "Einkommen": "Income €", "Entfernung": "Distance", "Zugehörigkeit": "Tenure (yrs)", "Kündigungen": "Leavers", "Kündigungsquote %": "Attrition rate %"})
    e1.dataframe(prof)
    fig = make_subplots(rows=1, cols=2, subplot_titles=(L("Ellbogen (WCSS)", "Elbow (WCSS)"), "Silhouette"))
    fig.add_trace(go.Scatter(x=sg["ks"], y=sg["inertia"], mode="lines+markers", marker_color=ORANGE), 1, 1)
    fig.add_trace(go.Scatter(x=sg["ks"], y=sg["sil"], mode="lines+markers", marker_color=BLUE), 1, 2); fig.update_layout(showlegend=False); plot(fig, 260)
    with st.expander(L("Entscheidungsbaum (Tiefe 4) als Text", "Decision tree (depth 4) as text")): st.code(A["tree"])

# ---------- 2 Modell ----------
with t2:
    st.subheader(L("Können wir Attrition verlässlich vorhersagen?", "Can we reliably predict attrition?"))
    T = st.slider(L("Entscheidungsschwelle (über diesem Risikoscore wird gewarnt; Standard 0,5 wie in der Präsentation)", "Decision threshold (warn above this risk score; default 0.5 as in the presentation)"), 0.05, 0.90, round(T0, 2), 0.01)
    pred = p_te > T; tn, fp, fn, tp = (int(v) for v in __import__("sklearn.metrics", fromlist=["x"]).confusion_matrix(yte, pred).ravel())
    rc, pc = tp / max(tp + fn, 1), tp / max(tp + fp, 1); acc = (pred == yte.values).mean(); f1 = 2 * pc * rc / max(pc + rc, 1e-9)
    a, b, c = st.columns([1.1, 1.3, 1.3])
    with a:
        lb = [L("bleibt", "stays"), L("kündigt", "leaves")]
        fig = go.Figure(go.Heatmap(z=[[tn, fp], [fn, tp]], x=lb, y=lb, colorscale=[[0, "#F2F2F2"], [1, "#F29400"]], showscale=False, text=[[tn, fp], [fn, tp]], texttemplate="%{text}", textfont=dict(size=24, color="#4D4D4D")))
        fig.update_layout(title=L("Konfusionsmatrix", "Confusion matrix"), xaxis_title=L("Vorhersage", "Predicted"), yaxis_title=L("Tatsächlich", "Actual"), yaxis_autorange="reversed"); plot(fig, 340)
    with b:
        r = A["roc"]; fig = go.Figure()
        fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], name="Random Forest", line=dict(color=ORANGE, width=3)))
        fig.add_trace(go.Scatter(x=r["fpr_t"], y=r["tpr_t"], name=L("Entscheidungsbaum (Tiefe 4)", "Decision tree (depth 4)"), line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name=L("Zufall", "Chance"), line=dict(color=GREY, dash="dash")))
        fig.add_trace(go.Scatter(x=[fp / max(fp + tn, 1)], y=[rc], mode="markers", marker=dict(size=14, color="#fff", line=dict(color=ORANGE, width=3)), name=L("aktuelle Schwelle", "current threshold")))
        fig.update_layout(title=f"ROC (AUC {METR['auc']:.2f})", xaxis_title=L("Falsch-Positiv-Rate", "False positive rate"), yaxis_title="Recall", legend=dict(orientation="h", y=-0.25)); plot(fig, 340)
    with c:
        fig = go.Figure()
        for v_, nm_, col_ in ((0, L("bleibt", "stays"), GREY), (1, L("kündigt", "leaves"), ORANGE)):
            fig.add_trace(go.Histogram(x=p_te[yte.values == v_], name=nm_, marker_color=col_, opacity=.75, xbins=dict(start=0, end=1, size=.05)))
        fig.add_vline(x=T, line_dash="dash", line_color="#4D4D4D", annotation_text=f"T = {T:.2f}")
        fig.update_layout(barmode="overlay", title=L("Verteilung des Risikoscores (Test)", "Risk score distribution (test)"), xaxis_title=L("Risikoscore", "Risk score"), yaxis_title=L("Personen", "People"), legend=dict(orientation="h", y=-0.25)); plot(fig, 340)
    q = st.columns(6)
    q[0].metric(L("Recall (erkannt)", "Recall (detected)"), f"{rc:.2f}"); q[1].metric(L("Precision (berechtigt)", "Precision (justified)"), f"{pc:.2f}"); q[2].metric(L("Fehlalarme", "False alarms"), fp)
    q[3].metric("Accuracy", f"{acc:.2f}", help=L("Allein nicht aussagekräftig.", "Not meaningful on its own.")); q[4].metric(L("Baseline „alle bleiben“", "Baseline “everyone stays”"), f"{1 - yte.mean():.2f}"); q[5].metric("F1", f"{f1:.2f}")
    note(L(f"**Fazit zur Eignung:** Bei ROC-AUC {METR['auc']:.2f} und Schwelle {T:.2f} erkennt das Modell {rc*100:.0f} % der Kündigungen ({tp} von {tp+fn}), aber nur {pc*100:.0f} % der Warnungen sind berechtigt ({fp} Fehlalarme). "
                 "Das reicht, um Risikogruppen und Handlungsfelder zu finden (Screening). Für Entscheidungen über einzelne Personen ist es nicht verlässlich genug.",
                 f"**Suitability:** With ROC-AUC {METR['auc']:.2f} and threshold {T:.2f}, the model detects {rc*100:.0f} % of leavers ({tp} of {tp+fn}), but only {pc*100:.0f} % of warnings are justified ({fp} false alarms). "
                 "That is enough to identify risk groups and fields of action (screening). It is not reliable enough for decisions about individuals."))
    ci = A["ci"]; f2 = lambda t: f"{t[0]:.2f}–{t[1]:.2f}"
    note(L(f"**Unsicherheit (95-%-Bootstrap, Testset, Schwelle {T0:.2f}):** ROC-AUC {f2(ci['auc'])}, Recall {f2(ci['recall'])}, Precision {f2(ci['precision'])}. Bei nur {int(yte.sum())} Kündigungen sind die Kennzahlen entsprechend unsicher: einzelne Nachkommastellen nicht überbewerten.",
           f"**Uncertainty (95 % bootstrap, test set, threshold {T0:.2f}):** ROC-AUC {f2(ci['auc'])}, recall {f2(ci['recall'])}, precision {f2(ci['precision'])}. With only {int(yte.sum())} leavers the metrics are correspondingly uncertain: do not over-read single decimals."))
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(L("**Modellvergleich (3×5-fach-CV, ganzer Datensatz)**", "**Model comparison (3×5-fold CV, full data)**")); st.dataframe(A["cmp"])
        st.caption(L("Der Random Forest ist deutlich besser als ein einzelner Entscheidungsbaum (Vergleichsbasis). Mehr Modelle bewusst nicht: einfach halten.", "The random forest is clearly better than a single decision tree (baseline). We deliberately avoid more models: keep it simple."))
    with m2:
        st.markdown(L("**Testset: Vergleich mit der Baseline „immer bleibt“ und dem Einzelbaum (Schwelle 0,5)**", "**Test set: comparison with the “always stays” baseline and the single tree (threshold 0.5)**")); st.dataframe(A["treecmp"])
        st.markdown(L("**Einstellungen des Random Forest (fest, kein Tuning)**", "**Random forest settings (fixed, no tuning)**"))
        st.table(pd.DataFrame([["n_estimators", f"{A['meta']['n_trees']}", L("Stabiler Durchschnitt", "stable average")], ["min_samples_leaf", f"{A['meta']['min_leaf']}", L("nicht einzelne Personen auswendig lernen", "no memorising individuals")],
                               ["class_weight", "balanced", L(f"nur {y.mean()*100:.0f} % Kündigungen", f"only {y.mean()*100:.0f} % leavers")], ["max_features", L("5 von 27 (Standard √27)", "5 of 27 (default √27)"), L("macht die Bäume verschieden", "makes the trees differ")],
                               ["random_state", "42", L("gleiches Ergebnis bei jedem Lauf", "same result on every run")], [L("Schwelle", "Threshold"), f"{T0:.2f}", L("fest, Score über 0,5 = Warnung", "fixed, score above 0.5 = flagged")]],
                              columns=[L("Parameter", "Parameter"), L("Wert", "Value"), L("Grund", "Reason")]).set_index(L("Parameter", "Parameter")))
    note(L(f"Testset: {len(yte)} Personen, davon {int(yte.sum())} Kündigungen, daher schwanken die Metriken stark. Der Risikoscore ist wegen class_weight nicht kalibriert und keine echte Kündigungswahrscheinlichkeit. Sechs andere Splits: Recall 0,54 bis 0,71 (siehe unten).",
           f"Test set: {len(yte)} people, {int(yte.sum())} of them leavers, so the metrics fluctuate strongly. The risk score is not calibrated (class_weight) and is not a true probability of leaving."))

    # ----- Parameter-Tuning -----
    st.markdown("#### " + L("Parameter-Tuning: Random Forest mit eigenen Einstellungen neu trainieren", "Parameter tuning: retrain the random forest with your own settings"))
    pc = st.columns(4)
    n_t = pc[0].slider(L("Anzahl Bäume", "Number of trees"), 50, 500, C.N_TREES, 50); dp = pc[1].select_slider(L("Max. Tiefe", "Max depth"), [4, 6, 8, 12, 16, None], None, format_func=lambda v: L("unbegrenzt", "unlimited") if v is None else str(v))
    ml = pc[2].slider(L("Min. Personen je Blatt", "Min samples per leaf"), 1, 30, C.MIN_LEAF_RF)
    if pc[3].button(L("Trainieren & vergleichen", "Train & compare"), width="stretch"):
        with st.spinner(L("Training läuft (einige Sekunden)…", "Training (a few seconds)…")):
            Xtr_, Xte_, ytr_, yte_ = C.split(X, y); m_ = C.rf_model(n_estimators=n_t, max_depth=dp, min_samples_leaf=ml).fit(Xtr_, ytr_)
            st.session_state["tune"] = ((n_t, dp, ml), C.test_row(yte_, m_.predict_proba(Xte_)[:, 1]))
    if "tune" in st.session_state:
        (a_, b_, c_), row_ = st.session_state["tune"]
        st.dataframe(pd.DataFrame({L("aktuell (final)", "current (final)"): C.test_row(yte, p_te, T0), L(f"neu ({a_} Bäume, Tiefe {b_ or 'unbegrenzt'}, Blatt {c_})", f"new ({a_} trees, depth {b_ or 'unlimited'}, leaf {c_})"): row_}).T.round(3))
    st.caption(L("Das Dashboard nutzt weiter das gespeicherte Modell. Zum Übernehmen die Werte in `common.py` (`N_TREES`, `MIN_LEAF_RF`) eintragen und `python prepare.py` neu ausführen. Achtung: Dann stimmen die Zahlen nicht mehr mit der Präsentation überein.", "The dashboard keeps using the stored model. To adopt the values, set them in `common.py` (`N_TREES`, `MIN_LEAF_RF`) and re-run `python prepare.py`. Note: the numbers will then no longer match the presentation."))
    # ----- Kalibrierung -----
    st.markdown("#### " + L("Ist der Risikoscore eine Wahrscheinlichkeit? Kalibrierung", "Is the risk score a probability? Calibration"))
    cb = A["calib"]; ka, kb = st.columns([1.3, 1])
    with ka:
        fig = go.Figure(); fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name=L("ideal", "ideal"), line=dict(color=GREY, dash="dash")))
        fig.add_trace(go.Scatter(x=cb["rel_raw"].pred, y=cb["rel_raw"].obs, mode="lines+markers", name=L("Rohscore", "raw score"), line=dict(color=ORANGE, width=3), marker_size=9))
        fig.add_trace(go.Scatter(x=cb["rel_cal"].pred, y=cb["rel_cal"].obs, mode="lines+markers", name=L("kalibriert (Platt)", "calibrated (Platt)"), line=dict(color=BLUE, width=3), marker_size=9))
        fig.update_layout(xaxis=dict(title=L("mittlere Vorhersage (5 Gruppen)", "mean prediction (5 bins)"), range=[0, 1]), yaxis=dict(title=L("tatsächlicher Anteil Kündigungen", "observed share of leavers"), range=[0, 1]), legend=dict(orientation="h", y=-0.25)); plot(fig, 340)
    with kb:
        z1, z2 = st.columns(2); z1.metric(L("Brier Rohscore", "Brier raw score"), f"{cb['brier_raw']:.3f}"); z2.metric(L("Brier kalibriert", "Brier calibrated"), f"{cb['brier_cal']:.3f}", f"{cb['brier_cal'] - cb['brier_raw']:+.3f}", delta_color="inverse")
        z1.metric(L("Ø Rohscore", "mean raw score"), f"{cb['mean_raw']:.2f}"); z2.metric(L("Ø kalibriert (Quote 0,16)", "mean calibrated (rate 0.16)"), f"{cb['mean_cal']:.2f}")
        st.caption(L(f"Der Rohscore liegt im Mittel über der tatsächlichen Quote (class_weight). Platt-Skalierung, gelernt nur auf Trainingsdaten, gleicht das an. Die Schwelle {T0:.2f} entspricht kalibriert etwa {cb['T_cal']*100:.0f} %. Rangfolge und AUC bleiben unverändert. Mit 59 Kündigungen ist die Kurve grob. Brier-Baseline („immer Quote“): {cb['brier_base']:.3f}.",
                     f"On average the raw score is above the actual rate (class_weight). Platt scaling, learned on training data only, adjusts this. Threshold {T0:.2f} corresponds to about {cb['T_cal']*100:.0f} % calibrated. Ranking and AUC are unchanged. With 59 leavers the curve is rough. Brier baseline (“always the base rate”): {cb['brier_base']:.3f}."))
    # ----- Robustheit über Splits -----
    st.markdown("#### " + L("Robustheit: dieselben Einstellungen auf 6 anderen Splits", "Robustness: the same settings on 6 other splits"))
    sp = A["splits"]; ref = dict(ROC_AUC=METR["auc"], Recall=METR["recall"], Precision=METR["precision"])
    fig = make_subplots(rows=1, cols=3, subplot_titles=("ROC-AUC", "Recall", "Precision"))
    for j, (col_, rv) in enumerate([("ROC_AUC", ref["ROC_AUC"]), ("Recall", ref["Recall"]), ("Precision", ref["Precision"])], 1):
        fig.add_trace(go.Box(y=sp[col_], name=col_.replace("_", "-"), boxpoints="all", jitter=.5, pointpos=0, marker_color=ORANGE, line_color=GREY, showlegend=False), 1, j)
        fig.add_hline(y=rv, line_dash="dash", line_color="#4D4D4D", row=1, col=j)
    plot(fig, 320)
    st.caption(L(f"Gestrichelte Linie = der Split dieses Dashboards (seed 42). Sechs andere Splits (seed 0 bis 5): ROC-AUC {sp.ROC_AUC.min():.2f} bis {sp.ROC_AUC.max():.2f}, Recall {sp.Recall.min():.2f} bis {sp.Recall.max():.2f}, Precision {sp.Precision.min():.2f} bis {sp.Precision.max():.2f}. Schon ein Treffer mehr oder weniger bewegt den Recall um 1,7 Punkte (59 Kündigungen im Testset), deshalb Zahlen als Bandbreite nennen.",
                 f"Dashed line = the split used in this dashboard (seed 42). Six other splits (seed 0 to 5): ROC-AUC {sp.ROC_AUC.min():.2f} to {sp.ROC_AUC.max():.2f}, recall {sp.Recall.min():.2f} to {sp.Recall.max():.2f}, precision {sp.Precision.min():.2f} to {sp.Precision.max():.2f}. One hit more or less moves recall by 1.7 points (59 leavers in the test set), so quote ranges."))
    # ----- Kosten-Nutzen -----
    st.markdown("#### " + L("Kosten-Nutzen-Schwelle (Platzhalter-Annahmen, mit HR/Finance klären)", "Cost-benefit threshold (placeholder assumptions, to be confirmed with HR/Finance)"))
    cd_ = C.COST_DEFAULT; cc = st.columns(3)
    c_conv = cc[0].number_input(L("Kosten je Gespräch (€)", "Cost per conversation (€)"), 0, 20000, int(cd_["c_conv"]), 100)
    c_loss = cc[1].number_input(L("Kosten einer Kündigung (€)", "Cost of one resignation (€)"), 0, 500000, int(cd_["c_loss"]), 1000)
    r_ = cc[2].slider(L("Erfolgsquote des Gesprächs (Person bleibt)", "Conversation success rate (person stays)"), 0, 100, int(cd_["r"] * 100), 5) / 100
    ct_tr = C.cost_curve(A["ytr"], A["p_cv"], c_conv, c_loss, r_); T_cost = float(ct_tr.loc[ct_tr.kosten.idxmin(), "T"])   # Wahl nur auf Trainings-CV
    ct_te = C.cost_curve(yte, p_te, c_conv, c_loss, r_); at = lambda t: ct_te.iloc[(ct_te["T"] - t).abs().argmin()]
    none_ = c_loss * int(yte.sum()); a1, a2 = at(T0), at(T_cost); fmt = lambda v: f"{v:,.0f} €".replace(",", "." if not EN else ",")
    fig = go.Figure(go.Scatter(x=ct_te["T"], y=ct_te.kosten, mode="lines", line=dict(color=ORANGE, width=3), name=L("Gesamtkosten", "total cost")))
    fig.add_hline(y=none_, line_dash="dot", line_color=GREY, annotation_text=L("kein Modell", "no model"))
    fig.add_vline(x=T0, line_dash="dash", line_color="#4D4D4D", annotation_text=L("Schwelle 0,5", "threshold 0.5")); fig.add_vline(x=T_cost, line_dash="dash", line_color=BLUE, annotation_text=L("kostenoptimal", "cost-optimal"), annotation_position="bottom right")
    fig.update_layout(xaxis_title=L("Schwelle", "Threshold"), yaxis_title=L("Gesamtkosten im Testset (€)", "Total cost in test set (€)")); plot(fig, 320)
    k3 = st.columns(3)
    k3[0].metric(L("Kein Modell", "No model"), fmt(none_)); k3[1].metric(L(f"Schwelle {T0:.2f} (aktuell)", f"Threshold {T0:.2f} (current)"), fmt(a1.kosten), f"{(a1.kosten - none_) / none_ * 100:+.0f} %", delta_color="inverse", help=L(f"{int(a1.warnungen)} Warnungen, {int(a1.erkannt)} Abgänge erkannt", f"{int(a1.warnungen)} warnings, {int(a1.erkannt)} leavers detected"))
    k3[2].metric(L(f"Kostenoptimal {T_cost:.2f}", f"Cost-optimal {T_cost:.2f}"), fmt(a2.kosten), f"{(a2.kosten - none_) / none_ * 100:+.0f} %", delta_color="inverse", help=L(f"{int(a2.warnungen)} Warnungen, {int(a2.erkannt)} Abgänge erkannt", f"{int(a2.warnungen)} warnings, {int(a2.erkannt)} leavers detected"))
    st.caption(L("Modell: Jede Warnung kostet ein Gespräch. Ein verpasster Abgang kostet die Kündigungskosten, ein gewarnter Abgang wird mit der Erfolgsquote gehalten. Die kostenoptimale Schwelle wird nur auf den Trainingsdaten gewählt (Cross-Validation) und im Testset bewertet. Die Voreinstellungen sind **keine echten Zahlen**, das Ergebnis hängt stark an ihnen.",
                 "Model: each warning costs one conversation. A missed leaver costs the resignation cost, a warned leaver is retained with the success rate. The cost-optimal threshold is chosen on training data only (cross-validation) and evaluated on the test set. The defaults are **not real figures**, the result depends strongly on them."))

# ---------- 3 LIME ----------
with t3:
    st.subheader(L("Auf welchen Angaben basiert die Prognose für eine Person? (LIME, lokal)", "Which inputs drive the prediction for one person? (LIME, local)"))
    sel = st.selectbox(L("Person wählen", "Select person"), ALL_KEYS, format_func=case_label)
    idx = cases_all[sel] if sel in cases_all else st.selectbox(L("Zeilenindex", "Row index"), [int(i) for i in res.index])
    n_feat = st.slider(L("Anzahl Faktoren", "Number of factors"), 3, C.LIME_N, C.LIME_N)
    full, r2 = get_lime(idx); lst = full[:n_feat]
    a, b = st.columns([1, 1.7])
    with a:
        st.dataframe(df.loc[idx, ["Age", "JobRole", "MonthlyIncome", "OverTime", "YearsAtCompany", "JobLevel", "StockOptionLevel", "MaritalStatus", "BusinessTravel", "DistanceFromHome"]].astype(str).rename(L("Wert", "Value")))
        sc = float(res.loc[idx, "p"])
        fig = go.Figure(go.Indicator(mode="gauge+number", value=sc, number=dict(valueformat=".2f"), title=dict(text=L("Risikoscore", "Risk score")),
                                     gauge=dict(axis=dict(range=[0, 1]), bar=dict(color=ORANGE), threshold=dict(line=dict(color="#4D4D4D", width=3), value=T0),
                                                steps=[dict(range=[0, T0], color="#E6E6E6"), dict(range=[T0, 1], color="#FDE8CC")])))
        plot(fig, 230); st.caption(L(f"Linie = Schwelle {T0:.2f}. Tatsächlich: ", f"Line = threshold {T0:.2f}. Actual: ") + (L("gekündigt", "left") if res.loc[idx, "y"] == 1 else L("geblieben", "stayed")))
        st.caption(L(f"Kalibriert ≈ {float(C.calibrate(A['cal'], [sc])[0])*100:.0f} % geschätzte Kündigungswahrscheinlichkeit (grobe Näherung).", f"Calibrated ≈ {float(C.calibrate(A['cal'], [sc])[0])*100:.0f} % estimated probability of leaving (rough approximation)."))
    with b:
        s_ = pd.Series({f: w for f, w in lst}); hbar(s_, None, L("← Richtung Verbleib   |   Richtung Kündigung →", "← towards staying   |   towards leaving →"), 80 * 0 + 60 * len(lst) + 120, signed=True)
        st.caption(L(f"Lokales R² des Ersatzmodells (8 Faktoren): {r2:.2f}. Niedrig = lineare Näherung passt schlecht. Gewichte sind keine Prozentpunkte und keine Ursachen.",
                     f"Local R² of the surrogate (8 factors): {r2:.2f}. Low = the linear approximation fits poorly. Weights are not percentage points and not causes."))
    d1, d2 = st.columns(2)
    d1.markdown(L("**Spricht für Kündigung**", "**Points towards leaving**")); d1.markdown("\n".join(f"- {f}" for f, w in lst if w > 0) or L("_keine_", "_none_"))
    d2.markdown(L("**Spricht für Verbleib**", "**Points towards staying**")); d2.markdown("\n".join(f"- {f}" for f, w in lst if w <= 0) or L("_keine_", "_none_"))
    with st.expander(L("LIME in drei Sätzen (für das Management)", "LIME in three sentences (for management)")):
        st.write(L("LIME verändert die Angaben einer Person tausendfach leicht, fragt das Modell jedes Mal nach der Prognose und legt daraus eine einfache Faustregel um genau diese Person. Die Balken zeigen, welche Angaben die Prognose für diese eine Person nach oben oder unten schieben. Das ist eine Momentaufnahme des Modells, keine Ursachenanalyse.",
                   "LIME slightly alters one person's inputs thousands of times, asks the model for its prediction each time, and fits a simple rule of thumb around exactly this person. The bars show which inputs push the prediction for this one person up or down. It is a snapshot of the model, not a root-cause analysis."))
    st.markdown(L("**Stabilitätstest (10 Seeds, Top-5-Faktoren)**", "**Stability test (10 seeds, top-5 factors)**"))
    if sel in A["stab"]:
        sb = pd.Series(A["stab"][sel]).sort_values(ascending=True)
        fig = go.Figure(go.Bar(x=sb.values, y=sb.index, orientation="h", marker_color=[ORANGE if v == 10 else GREY for v in sb.values], text=[f"{v}/10" for v in sb.values], textposition="outside"))
        fig.update_layout(xaxis_range=[0, 11.5], xaxis_title=L("in x von 10 Läufen", "in x of 10 runs")); plot(fig, 60 * len(sb) + 100)
        st.caption(L("10/10 = belastbar. Faktoren mit wenigen Treffern vertreten sich gegenseitig (korrelierte Merkmale).", "10/10 = robust. Factors with few hits substitute each other (correlated features)."))
    elif st.button(L("Stabilitätstest für diese Person rechnen (ca. 2 Sekunden)", "Run stability test for this person (about 2 seconds)")):
        from collections import Counter
        Xtr_, Xte_, ytr_, _ = C.split(X, y); lbx = C.LimeBundle(model, Xtr_, Xte_, cats)
        tops = [[f for f, _ in lbx.explain(idx, seed=s_)[0][:5]] for s_ in range(10)]
        st.table(pd.DataFrame(Counter(f for t in tops for f in t).most_common(), columns=[L("Faktor", "Factor"), L("in x von 10 Läufen", "in x of 10 runs")]))

# ---------- 4 Global ----------
with t4:
    st.subheader(L("Auf welchen Merkmalen basiert das Modell insgesamt?", "Which features does the model rely on overall?"))
    a, b = st.columns(2)
    with a:
        imp = A["imp"].head(10); fig = go.Figure(go.Bar(x=imp["mean"], y=imp.index, orientation="h", error_x=dict(array=imp["std"]), marker_color=ORANGE))
        fig.update_layout(title=L("Permutation Feature Importance (PFI, Test)", "Permutation feature importance (PFI, test)"), yaxis_autorange="reversed", xaxis_title=L("Abfall der ROC-AUC beim Mischen", "Drop in ROC-AUC when shuffled")); plot(fig, 400)
        st.caption(L("Zeigt die Rangfolge, keine Richtung. Bei korrelierten Merkmalen verteilt sich die Wichtigkeit.", "Shows ranking, not direction. With correlated features, importance is spread across them."))
    with b:
        lg = A["lime_global"].head(10); fig = go.Figure(go.Bar(x=lg.values, y=lg.index, orientation="h", marker_color=BLUE))
        fig.update_layout(title=L(f"Aggregiertes LIME ({len(A['agg_ids'])} Personen)", f"Aggregated LIME ({len(A['agg_ids'])} people)"), yaxis_autorange="reversed", xaxis_title=L("mittleres |LIME-Gewicht|", "mean |LIME weight|")); plot(fig, 400)
        st.caption(L("Mittel der LIME-Gewichte über viele Personen: Brücke von der lokalen zur globalen Sicht.", "Mean of LIME weights over many people: bridge from the local to the global view."))
    gi = A["gini"].head(10)
    st.markdown(L("**Eingebaute Wichtigkeit des Random Forest (Gini, Top 10)**", "**Built-in random forest importance (Gini, top 10)**")); hbar(gi, BLUE, L("Gini-Wichtigkeit", "Gini importance"), 360)
    st.caption(L("Gini bevorzugt Merkmale mit vielen Ausprägungen (Einkommen, Alter, Tagessatz) und gilt als weniger verlässlich als PFI.", "Gini favours features with many distinct values (income, age, daily rate) and is considered less reliable than PFI."))
    n5 = 5; tops = {L("RF-Wichtigkeit (Gini)", "RF importance (Gini)"): list(A["gini"].index[:n5]), "PFI": list(A["imp"].index[:n5]), L("Aggregiertes LIME", "Aggregated LIME"): list(A["lime_global"].index[:n5])}
    common_ = set.intersection(*[set(v) for v in tops.values()])
    st.markdown(L("**Konsistenz: Top-5 je Methode**", "**Consistency: top 5 per method**"))
    st.dataframe(pd.DataFrame({m: [("✓ " if f in common_ else "") + f for f in v] for m, v in tops.items()}, index=[f"#{i+1}" for i in range(n5)]), width="stretch")
    pf_ = A["imp"]["mean"]; lg_ = A["lime_global"]
    st.caption(L(f"✓ = in allen drei Methoden unter den Top 5: {', '.join(fr(f) for f in sorted(common_, key=list(A['imp'].index).index))}. Überstunden stehen bei PFI klar auf Platz 1 (Abfall {pf_.iloc[0]:.3f}, rund {pf_.iloc[0] / pf_.iloc[1]:.0f}× so viel wie Platz 2) und beim aggregierten LIME ebenfalls klar vorn ({lg_.iloc[0]:.3f} gegenüber {lg_.iloc[1]:.3f} auf Platz 2), bei Gini nur knapp vor {fr(A['gini'].index[1])} ({A['gini'].iloc[0]:.3f} gegenüber {A['gini'].iloc[1]:.3f}). Die übrigen Plätze unterscheiden sich, weil die Methoden Verschiedenes messen und Merkmale korreliert sind. Aktienoptionen stehen bei PFI auf Platz 2. Alle Singles haben Stufe 0, der (nicht verwendete) Familienstand fließt also über diese Spalte zurück ins Modell.",
                 f"✓ = in the top 5 of all three methods: {', '.join(fr(f) for f in sorted(common_, key=list(A['imp'].index).index))}. Overtime is clearly #1 for PFI (drop {pf_.iloc[0]:.3f}, about {pf_.iloc[0] / pf_.iloc[1]:.0f}× place 2) and also clearly first for aggregated LIME ({lg_.iloc[0]:.3f} vs {lg_.iloc[1]:.3f} for place 2), but only narrowly ahead of {fr(A['gini'].index[1])} for Gini ({A['gini'].iloc[0]:.3f} vs {A['gini'].iloc[1]:.3f}). The other places differ because the methods measure different things and features are correlated. Stock options rank #2 in PFI. All singles have level 0, so the (unused) marital status leaks back into the model through this column."))
    st.markdown(L("**PDP/ICE: Form des Effekts**", "**PDP/ICE: shape of the effect**"))
    feat = st.multiselect(L("Merkmale", "Features"), num, default=["MonthlyIncome", "YearsAtCompany", "TotalWorkingYears"])
    if feat:
        fig = make_subplots(rows=1, cols=len(feat), subplot_titles=feat, shared_yaxes=True)
        for j, f in enumerate(feat, 1):
            P = A["pdp"][f]
            for ln in P["ice"]: fig.add_trace(go.Scatter(x=P["grid"], y=ln, mode="lines", line=dict(color="rgba(110,115,116,.18)", width=1), hoverinfo="skip", showlegend=False), 1, j)
            fig.add_trace(go.Scatter(x=P["grid"], y=P["avg"], mode="lines", line=dict(color=ORANGE, width=4), name="PDP", showlegend=(j == 1)), 1, j)
        fig.update_yaxes(title_text=L("Risikoscore", "Risk score"), col=1); plot(fig, 360)

# ---------- 5 Was wäre wenn ----------
with t5:
    st.subheader(L("Was wäre wenn? Wie ändert sich der Risikoscore bei veränderten Angaben?", "What if? How does the risk score change when inputs change?"))
    st.caption(L("Zeigt, wie das **Modell** reagiert. Kein Beleg, dass die Maßnahme real wirkt (keine Kausalität), sondern ein Anlass, sie zu prüfen.", "Shows how the **model** reacts. Not proof that a measure works in reality (no causality), but a reason to test it."))
    Xte = D["raw"].loc[res.index]   # Rohwerte (Text), vor dem Vorhersagen werden sie wie im Training in Codes umgewandelt
    sel = st.selectbox(L("Ausgangsperson", "Starting person"), ALL_KEYS, format_func=case_label, key="wi")
    idx = cases_all[sel] if sel in cases_all else st.selectbox(L("Zeilenindex", "Row index"), [int(i) for i in res.index], key="wi2")
    base = Xte.loc[[idx]].copy(); new = base.copy(); r = base.iloc[0]; c1, c2, c3 = st.columns(3)
    new["OverTime"] = c1.selectbox(L("Überstunden", "Overtime"), ["No", "Yes"], index=["No", "Yes"].index(r.OverTime), key=f"ot{idx}")
    new["StockOptionLevel"] = float(c1.slider(L("Aktienoptionen (Stufe)", "Stock options (level)"), 0, 3, int(r.StockOptionLevel), key=f"so{idx}"))
    new["MonthlyIncome"] = float(c2.slider(L("Monatseinkommen (€)", "Monthly income (€)"), 1000, 20000, int(r.MonthlyIncome), 100, key=f"mi{idx}"))
    bt = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]; new["BusinessTravel"] = c2.selectbox(L("Dienstreisen", "Business travel"), bt, index=bt.index(r.BusinessTravel), key=f"bt{idx}")
    new["WorkLifeBalance"] = float(c3.slider(L("Work-Life-Balance (1–4)", "Work-life balance (1–4)"), 1, 4, int(r.WorkLifeBalance), key=f"wl{idx}"))
    new["JobSatisfaction"] = float(c3.slider(L("Arbeitszufriedenheit (1–4)", "Job satisfaction (1–4)"), 1, 4, int(r.JobSatisfaction), key=f"js{idx}"))
    p0, p1 = (float(model.predict_proba(C.encode(v_, cats))[0, 1]) for v_ in (base, new))
    m1, m2, m3, m4 = st.columns(4); m1.metric(L("Risikoscore vorher", "Risk score before"), f"{p0:.2f}"); m2.metric(L("Risikoscore nachher", "Risk score after"), f"{p1:.2f}", f"{p1 - p0:+.2f}", delta_color="inverse")
    m3.metric(L("Schwelle", "Threshold"), f"{T0:.2f}"); m4.metric(L("Einordnung", "Assessment"), L("über Schwelle", "above threshold") if p1 > T0 else L("unter Schwelle", "below threshold"))
    cp0, cp1 = (float(C.calibrate(A["cal"], [v])[0]) for v in (p0, p1))
    st.caption(L(f"Kalibriert: geschätzte Kündigungswahrscheinlichkeit {cp0:.0%} → {cp1:.0%} (grobe Näherung, nur {int(yte.sum())} Kündigungen im Testset).", f"Calibrated: estimated probability of leaving {cp0:.0%} → {cp1:.0%} (rough approximation, only {int(yte.sum())} leavers in the test set)."))
    fig = go.Figure(go.Bar(x=[p0, p1], y=[L("vorher", "before"), L("nachher", "after")], orientation="h", marker_color=[GREY, ORANGE if p1 > T0 else BLUE], text=[f"{p0:.2f}", f"{p1:.2f}"], textposition="outside"))
    fig.add_vline(x=T0, line_dash="dash", line_color="#4D4D4D", annotation_text=f"T = {T0:.2f}"); fig.update_layout(xaxis_range=[0, 1.05], yaxis_autorange="reversed"); plot(fig, 200)

# ---------- 6 Empfehlungen ----------
with t6:
    st.subheader(L("Was lernen wir, und was empfehlen wir?", "What do we learn, and what do we recommend?"))
    def rate(mask): return f"{y[mask].mean()*100:.0f} % (n={int(mask.sum())})"
    rows = [[L("Überstunden", "Overtime"), rate(df.OverTime == "Yes"), rate(df.OverTime == "No"), L("Überstunden-Last in Risikogruppen abbauen, Kapazität prüfen", "Reduce overtime load in risk groups, review capacity")],
            [L("Aktienoptionen", "Stock options"), rate(df.StockOptionLevel == 0), rate(df.StockOptionLevel >= 1), L("Beteiligungsmodelle auch unteren Stufen anbieten", "Offer equity schemes to lower levels as well")],
            [L("Einkommen", "Income"), rate(df.MonthlyIncome <= 3000), rate(df.MonthlyIncome > 3000), L("Vergütung im Einstiegsbereich überprüfen", "Review pay at entry level")],
            [L("Dienstreisen", "Business travel"), rate(df.BusinessTravel == "Travel_Frequently"), rate(df.BusinessTravel != "Travel_Frequently"), L("Reiselast fair verteilen", "Distribute travel load fairly")],
            [L("Betriebszugehörigkeit", "Tenure"), rate(df.YearsAtCompany <= 1), rate(df.YearsAtCompany > 1), L("Onboarding und erstes Jahr gezielt begleiten", "Support onboarding and the first year")],
            [L("Work-Life-Balance", "Work-life balance"), rate(df.WorkLifeBalance == 1), rate(df.WorkLifeBalance > 1), L("Flexible Arbeitsmodelle, Rückmeldung einholen", "Flexible work models, collect feedback")]]
    fk = L("Faktor", "Factor")
    st.table(pd.DataFrame(rows, columns=[fk, L("Risikogruppe: Quote", "Risk group: rate"), L("Vergleichsgruppe: Quote", "Comparison group: rate"), L("Empfehlung (Hypothese)", "Recommendation (hypothesis)")]).set_index(fk))
    note(L("**Grenzen:** nur 59 Kündigungen im Testset; Score nicht kalibriert; lokales R² nur mittelgut und LIME instabil bei korrelierten Merkmalen; Erklärungen zeigen Modell-Einflüsse, keine Ursachen; kein Einsatz zur Entscheidung über einzelne Personen; Datenschutz (DSGVO) und Betriebsrat vor einem Echteinsatz einbinden.",
           "**Limitations:** only 59 leavers in the test set; score not calibrated; local R² only moderate and LIME unstable for correlated features; explanations show model influences, not causes; not to be used for decisions about individuals; involve data protection (GDPR) and the works council before real-world use."))
