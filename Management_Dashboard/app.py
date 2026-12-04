"""
Management dashboard: employee attrition at Passau MedCo (AIBIS, Exercise 2, LIME team)

Start:   pip install -r requirements.txt
         python prepare_data.py      (once, approx. 1-2 minutes)
         streamlit run app.py
"""
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
D = HERE / "dashboard_data"
XAI = HERE / "xai_handover"

ORANGE, ORANGE_L, BLUE, BLUE_L = "#f47230", "#f9b48f", "#257de0", "#a9cdf5"
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#b4b4b4"

st.set_page_config(page_title="Fluktuation – PoC Passau MedCo", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
.qchip {display:inline-block; font-size:.78rem; color:#444; background:#f1f1f1; border-radius:999px;
        padding:.2rem .7rem; margin-bottom:.4rem;}
.headline {font-size:1.9rem; font-weight:700; line-height:1.2; margin:.1rem 0 .3rem 0; color:#191919;}
.sub {color:#555; font-size:1.02rem; margin-bottom:1.1rem;}
.card {border:1px solid #e6e6e6; border-radius:12px; padding:1rem 1.1rem; height:100%; background:#fff;}
.card .num {font-size:2.1rem; font-weight:700; color:#191919; line-height:1.1;}
.card .lbl {font-size:.95rem; color:#333; margin-top:.25rem;}
.card .note {font-size:.82rem; color:#666; margin-top:.45rem;}
.card h4 {margin:0 0 .35rem 0; font-size:1.05rem;}
.tag-risk {color:#c4511a; font-weight:600;} .tag-ok {color:#1d63b3; font-weight:600;}
.small {font-size:.85rem; color:#666;}
.legend-dot {display:inline-block; width:.8rem; height:.8rem; border-radius:3px; margin-right:.35rem; vertical-align:-1px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ Data
@st.cache_resource
def load():
    meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
    info = json.loads((XAI / "model_info.json").read_text(encoding="utf-8"))
    data = {
        "meta": meta, "info": info,
        "kpi": json.loads((D / "eda_kpi.json").read_text()),
        "groups": pd.read_csv(D / "eda_groups.csv", index_col=0),
        "heat": pd.read_csv(D / "eda_heat.csv", index_col=0),
        "segments": pd.read_csv(D / "eda_segments.csv"),
        "curve": pd.read_csv(D / "model_threshold_curve_test.csv"),
        "baselines": pd.read_csv(D / "model_baselines.csv", index_col=0),
        "imp": pd.read_csv(D / "global_importance.csv", index_col=0),
        "blocks": pd.read_csv(D / "global_blocks.csv", index_col=0),
        "pdp": pd.read_csv(D / "global_pdp.csv", index_col=0),
        "lime": pd.read_csv(D / "lime_three_persons.csv", index_col=0),
        "lime_meta": {m["Person"]: m for m in json.loads((D / "lime_meta.json").read_text())},
        "lime_global": pd.read_csv(D / "lime_global.csv", index_col=0),
        "preds": pd.read_csv(D / "model_test_predictions.csv"),
        "test": pd.read_csv(XAI / "test.csv"),
        "model": joblib.load(XAI / info["model_file"]),
        "drivers": pd.read_csv(D / "mgmt_drivers.csv"),
        "lever_effects": pd.read_csv(D / "mgmt_lever_effects.csv"),
        "form": json.loads((D / "mgmt_form.json").read_text()),
    }
    from lime.lime_tabular import LimeTabularExplainer
    train = pd.read_csv(XAI / "train.csv")
    data["explainer"] = LimeTabularExplainer(
        train[info["features"]].values, feature_names=info["features"], class_names=info["class_names"],
        categorical_features=info["categorical_feature_indices"], mode="classification", random_state=info["seed"])
    return data


DATA = load()
META, INFO, KPI = DATA["meta"], DATA["info"], DATA["kpi"]
THR = float(META["threshold"])
FEATS = INFO["features"]
TM = META["test_metrics"]
N_TEST = TM["TP"] + TM["FN"] + TM["FP"] + TM["TN"]
RECALL = TM["TP"] / (TM["TP"] + TM["FN"])
PRECISION = TM["TP"] / (TM["TP"] + TM["FP"])
PERSONS = {p["Person"]: p for p in META["three_instances"]}


def de(x, nd=0):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, nd=0):
    return de(100 * x, nd) + " %"


DE_AXIS = "replace(replace(replace(datum.label, ',', 'X'), '.', ','), 'X', '.')"

LABELS = {
    "Age": "Alter", "MonthlyIncome": "Monatseinkommen", "OverTime": "Überstunden", "StockOptionLevel": "Aktienoptionen",
    "NumCompaniesWorked": "frühere Arbeitgeber", "JobRole": "Rolle", "DistanceFromHome": "Arbeitsweg (Meilen)",
    "Department": "Abteilung", "WorkLifeBalance": "Work-Life-Balance", "EnvironmentSatisfaction": "Zufriedenheit Arbeitsumfeld",
    "TotalWorkingYears": "Berufsjahre", "BusinessTravel": "Reisetätigkeit", "JobSatisfaction": "Jobzufriedenheit",
    "JobInvolvement": "Engagement", "YearsSinceLastPromotion": "Jahre seit Beförderung",
    "RelationshipSatisfaction": "Zufriedenheit Beziehungen", "JobLevel": "Job Level", "MaritalStatus": "Familienstand",
    "YearsAtCompany": "Jahre im Unternehmen", "YearsInCurrentRole": "Jahre in der Rolle",
    "YearsWithCurrManager": "Jahre beim Vorgesetzten", "TrainingTimesLastYear": "Trainings im Vorjahr",
    "EducationField": "Studienfach", "Education": "Bildungsstufe", "Gender": "Geschlecht",
    "PercentSalaryHike": "letzte Gehaltserhöhung", "PerformanceRating": "Leistungsbewertung",
    "HourlyRate": "Stundensatz", "DailyRate": "Tagessatz", "MonthlyRate": "Monatssatz",
}
VALUE_DE = {
    "Sales": "Vertrieb", "Research & Development": "Forschung & Entwicklung", "Human Resources": "Personal",
    "Travel_Rarely": "selten", "Travel_Frequently": "häufig", "Non-Travel": "keine",
    "Single": "ledig", "Married": "verheiratet", "Divorced": "geschieden",
}
GROUP_DE = {"BusinessTravel": "Reisetätigkeit", "Department": "Abteilung", "EducationField": "Studienfach",
            "JobRole": "Rolle", "MaritalStatus": "Familienstand"}


def num(x):
    x = float(x)
    if abs(x) >= 100:
        return de(round(x))
    return de(x) if abs(x - round(x)) < 1e-9 else de(x, 1)


def plain(cond: str) -> str:
    """Translate a LIME condition into plain language."""
    for g, gl in GROUP_DE.items():
        m = re.fullmatch(rf"{g}_(.+)=([01])", cond)
        if m:
            v = VALUE_DE.get(m.group(1), m.group(1))
            if g == "BusinessTravel":
                return f"Reisetätigkeit {v}" if m.group(2) == "1" else f"Reisetätigkeit nicht {v}"
            return f"{gl}: {v}" if m.group(2) == "1" else f"{gl} nicht {v}"
    if cond in ("OverTime=1", "OverTime=0"):
        return "macht Überstunden" if cond.endswith("1") else "keine Überstunden"
    if cond in ("Gender=1", "Gender=0"):
        return "männlich" if cond.endswith("1") else "weiblich"
    if cond == "StockOptionLevel <= 0.00":
        return "keine Aktienoptionen"
    m = re.fullmatch(r"([\d.\-]+) < (\w+) <= ([\d.\-]+)", cond)
    if m:
        return f"{LABELS.get(m.group(2), m.group(2))} {num(m.group(1))}–{num(m.group(3))}"
    m = re.fullmatch(r"(\w+) (<=|>|<|>=) ([\d.\-]+)", cond)
    if m:
        op = {"<=": "≤", ">": ">", "<": "<", ">=": "≥"}[m.group(2)]
        return f"{LABELS.get(m.group(1), m.group(1))} {op} {num(m.group(3))}"
    return cond


def card(num_, label, note="", color=INK):
    st.markdown(f'<div class="card"><div class="num" style="color:{color}">{num_}</div>'
                f'<div class="lbl">{label}</div><div class="note">{note}</div></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ Navigation
PAGES = ["Überblick", "Mitarbeiter prüfen"]
if "page" not in st.session_state or st.session_state.page not in PAGES:
    st.session_state.page = PAGES[0]


def go(p):
    st.session_state.page = p


with st.sidebar:
    st.markdown("### Fluktuation bei Passau MedCo")
    st.caption("Proof of Concept · Random Forest + LIME")
    for p in PAGES:
        st.button(p, key=f"nav_{p}", on_click=go, args=(p,), width="stretch",
                  type="primary" if st.session_state.page == p else "secondary")
    st.divider()
    st.caption(f"Fiktiver IBM-HR-Datensatz, {KPI['n']} Mitarbeitende; Einkommen als € dargestellt. Modell geprüft an "
               f"{N_TEST} Personen, die es beim Training nicht gesehen hat. Das Modell zeigt Zusammenhänge, keine Ursachen.")


def how_to_read(text):
    st.markdown(f'<div class="small" style="border-left:3px solid #d0d0d0;padding-left:.6rem;margin:.2rem 0 .8rem 0">'
                f'<b>So lesen Sie das:</b> {text}</div>', unsafe_allow_html=True)


CTRL_STYLE = {"ja": ("beeinflussbar", "#1d63b3", "#e3effc"), "teilweise": ("teilweise", "#8a5a00", "#fff1cc"),
              "nein": ("nicht beeinflussbar", "#555", "#ececec")}


# ================================================================== Overview
def page_overview():
    drivers, levers_ = DATA["drivers"], DATA["lever_effects"]
    n_risk = DATA["form"]["n_at_risk"]
    st.markdown('<span class="qchip">Antwort auf die Frage der Geschäftsführung: „What can we learn from the PoC?“</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="headline">Mitarbeitende gehen vor allem wegen Überstunden und in der frühen '
                'Karrierephase – beides lässt sich beeinflussen.</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        card(pct(KPI["rate"]), "der Mitarbeitenden sind gegangen", f"{de(KPI['left'])} von {de(KPI['n'])}")
    with k2:
        card(f"{round(RECALL * 3)} von 3", "Abgängen erkennt das Modell vorab",
             f"etwa {round(PRECISION * 10)} von 10 Warnungen treffen", ORANGE)
    with k3:
        card(f"{n_risk} von {N_TEST}", "Mitarbeitende aktuell mit erhöhtem Risiko",
             f"{pct(n_risk / N_TEST)} der geprüften Belegschaft", ORANGE)
    with k4:
        top = levers_.iloc[0]
        card(f"{top['unter Schwelle']} von {n_risk}", f"Gefährdete wären mit „{top['Hebel']}“ unter der Alarmschwelle",
             "stärkster einzelner Hebel", BLUE)

    # ---------------- Who left?
    st.markdown(f"### Wer ist gegangen? ({de(KPI['left'])} Abgänge)")
    leaver_donuts()

    # ---------------- 1 What is driving it?
    st.markdown("### 1 · Woran liegt der Abgang?")
    how_to_read("Jede Zeile vergleicht eine Risikogruppe (orange) mit allen übrigen Mitarbeitenden (grau). Je weiter die "
                "Punkte auseinander liegen, desto stärker der Zusammenhang. Sortiert danach, wie stark das Modell das "
                "Merkmal für seine Vorhersage nutzt.")
    d = drivers.copy()
    d["Faktor"] = (d["Abgang Risikogruppe"] / d["Abgang übrige"]).round(1)
    d["Zeile"] = d["Rang"].astype(str).str.zfill(2) + " " + d["Risikogruppe"]
    order = list(d.sort_values("Rang")["Zeile"])
    lab = alt.Axis(labelExpr="slice(datum.label, 3)", labelLimit=300, labelFontSize=13)
    base = alt.Chart(d).encode(y=alt.Y("Zeile:N", sort=order, title=None, axis=lab))
    rule = base.mark_rule(color="#cfcfcf", strokeWidth=3).encode(x="Abgang übrige:Q", x2="Abgang Risikogruppe:Q")
    p_rest = base.mark_circle(size=170, color=GRAY, opacity=1).encode(
        x=alt.X("Abgang übrige:Q", title="Abgangsquote", axis=alt.Axis(format=".0%", gridColor=GRID),
                scale=alt.Scale(domain=[0, .5])),
        tooltip=[alt.Tooltip("Risikogruppe:N"), alt.Tooltip("Abgang übrige:Q", format=".0%", title="Abgang übrige")])
    p_risk = base.mark_circle(size=230, color=ORANGE, opacity=1).encode(
        x="Abgang Risikogruppe:Q",
        tooltip=[alt.Tooltip("Risikogruppe:N"), alt.Tooltip("Abgang Risikogruppe:Q", format=".0%"),
                 alt.Tooltip("n:Q", title="Mitarbeitende"), alt.Tooltip("Faktor:Q", title="x-mal so oft")])
    txt = base.mark_text(align="left", dx=12, fontSize=12, color=INK).encode(
        x="Abgang Risikogruppe:Q",
        text=alt.Text("label:N")).transform_calculate(
        label="format(datum['Abgang Risikogruppe'], '.0%') + '  (' + replace(format(datum.Faktor, '.1f'), '.', ',') + '× so oft)'")
    left, right = st.columns([1.5, 1])
    with left:
        st.altair_chart((rule + p_rest + p_risk + txt).properties(height=34 * len(d)), width="stretch")
        st.markdown('<span class="legend-dot" style="background:#f47230;border-radius:50%"></span>Risikogruppe &nbsp; '
                    '<span class="legend-dot" style="background:#b4b4b4;border-radius:50%"></span>alle übrigen',
                    unsafe_allow_html=True)
    # ---------------- 2 Which variables
    with right:
        st.markdown("#### 2 · Welche Variablen sind verantwortlich?")
        how_to_read("Rang = wie stark das Modell ohne dieses Merkmal schlechter würde. Blau markiert, was das "
                    "Unternehmen beeinflussen kann.")
        rows = []
        for _, r in d.sort_values("Rang").iterrows():
            lbl, fg, bg = CTRL_STYLE[r["beeinflussbar"]]
            rows.append(f'<tr><td style="padding:.25rem .4rem;color:#666">{r["Rang"]}.</td>'
                        f'<td style="padding:.25rem .4rem"><b>{r["Merkmal"]}</b></td>'
                        f'<td style="padding:.25rem .4rem"><span style="background:{bg};color:{fg};border-radius:999px;'
                        f'padding:.08rem .5rem;font-size:.8rem;white-space:nowrap">{lbl}</span></td>'
                        f'<td style="padding:.25rem .4rem;font-size:.85rem;color:#444">{r["Maßnahme"] if r["beeinflussbar"] != "nein" else "–"}</td></tr>')
        st.markdown('<table style="width:100%;border-collapse:collapse;font-size:.92rem">' + "".join(rows) + "</table>",
                    unsafe_allow_html=True)
        st.caption("Alter, frühere Arbeitgeber und Berufsjahre sind nicht beeinflussbar und dürfen nicht Grundlage "
                   "von Entscheidungen sein. Sie zeigen, wen man besonders begleiten sollte.")

    # ---------------- 3 What to do?
    st.markdown("### 3 · Was können wir tun?")
    how_to_read(f"Wir haben jeden Hebel im Modell bei allen {n_risk} aktuell gefährdeten Mitarbeitenden angewendet. "
                "Der Balken zeigt, wie viele danach unter der Alarmschwelle lägen; daneben, um wie viele Prozentpunkte "
                "ihr Risiko im Mittel sinkt. Ein Hebel wirkt nur bei denen, für die er zutrifft (z. B. Überstunden "
                "abbauen nur bei denen mit Überstunden).")
    L = levers_.copy()
    L["Text"] = L.apply(lambda r: f"{r['unter Schwelle']} von {n_risk} · Risiko −{de(r['Senkung (Punkte)'])} Punkte"
                        f" (betrifft {r['betroffen']})", axis=1)
    bars = alt.Chart(L).mark_bar(cornerRadiusEnd=4, height=22, color=BLUE).encode(
        x=alt.X("unter Schwelle:Q", title=f"Gefährdete Mitarbeitende, die danach unter der Schwelle lägen (von {n_risk})",
                scale=alt.Scale(domain=[0, n_risk]), axis=alt.Axis(gridColor=GRID)),
        y=alt.Y("Hebel:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelFontSize=13)),
        tooltip=["Hebel:N", "Beschreibung:N", "betroffen:Q", "unter Schwelle:Q",
                 alt.Tooltip("Senkung (Punkte):Q", format=".1f")])
    t = bars.mark_text(align="left", dx=6, fontSize=12, color=INK).encode(text="Text:N")
    st.altair_chart((bars + t).properties(height=36 * len(L)), width="stretch")

    # ---------------- 4 What if?
    st.markdown("### 4 · Was wäre, wenn wir …?")
    whatif_section()
    st.button("Einzelnen Mitarbeiter prüfen →", on_click=go, args=("Mitarbeiter prüfen",), type="primary")


# ------------------------------------------------------------------ Who left? (donuts)
CAT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # fixed order, never cyclic


@st.cache_data(show_spinner=False)
def leaver_groups():
    raw = pd.read_csv(HERE / "WA_Fn-UseC_-HR-Employee-Attrition.csv", encoding="utf-8-sig")
    left = raw["Attrition"] == "Yes"
    age = pd.cut(raw["Age"], [0, 24, 34, 44, 200], labels=["unter 25", "25–34", "35–44", "45 und älter"])
    lvl = raw["JobLevel"].map({1: "Level 1 (Einstieg)", 2: "Level 2", 3: "Level 3", 4: "Level 4–5", 5: "Level 4–5"})
    dims = {
        "Abteilung": (raw["Department"].map(lambda v: VALUE_DE.get(v, v)), ["Forschung & Entwicklung", "Vertrieb", "Personal"]),
        "Alter": (age.astype(str), ["unter 25", "25–34", "35–44", "45 und älter"]),
        "Karrierestufe": (lvl, ["Level 1 (Einstieg)", "Level 2", "Level 3", "Level 4–5"]),
        "Überstunden": (np.where(raw["OverTime"] == "Yes", "mit Überstunden", "ohne Überstunden"),
                        ["mit Überstunden", "ohne Überstunden"]),
    }
    out = {}
    for name, (col, order) in dims.items():
        g = pd.DataFrame({"Gruppe": col, "left": left}).groupby("Gruppe")["left"].agg(["sum", "count"]).reindex(order)
        g = g.reset_index().rename(columns={"sum": "Abgänge", "count": "Mitarbeitende"})
        g["Anteil"] = g["Abgänge"] / g["Abgänge"].sum()
        g["Quote"] = g["Abgänge"] / g["Mitarbeitende"]
        g["Legende"] = g["Gruppe"]
        g["Label"] = g["Anteil"].map(lambda v: pct(v))
        g["Rang"] = range(len(g))
        out[name] = g
    return out


def donut(g, colors):
    base = alt.Chart(g).encode(
        theta=alt.Theta("Abgänge:Q", stack=True),
        order=alt.Order("Rang:Q"),
        color=alt.Color("Legende:N", sort=list(g["Legende"]), scale=alt.Scale(domain=list(g["Legende"]), range=colors),
                        legend=alt.Legend(orient="bottom", direction="vertical", title=None, labelLimit=260,
                                          labelFontSize=12, symbolType="circle")),
        tooltip=[alt.Tooltip("Gruppe:N"), alt.Tooltip("Abgänge:Q"),
                 alt.Tooltip("Anteil:Q", format=".0%", title="Anteil an Abgängen")])
    arc = base.mark_arc(innerRadius=48, outerRadius=82, stroke="#ffffff", strokeWidth=2, cornerRadius=3)
    lbl = base.mark_text(radius=100, fontSize=12, fontWeight="bold").encode(text="Label:N", color=alt.value(INK))
    return (arc + lbl).properties(height=215).configure_view(stroke=None)


def leaver_donuts():
    groups = leaver_groups()
    cols = st.columns(len(groups))
    for col, (name, g) in zip(cols, groups.items()):
        colors = [ORANGE, GRAY] if name == "Überstunden" else CAT_COLORS[:len(g)]
        with col:
            st.markdown(f"**Nach {name}**")
            st.altair_chart(donut(g, colors), width="stretch")
    st.caption(f"Anteil an allen {de(KPI['left'])} Abgängen.")


# ------------------------------------------------------------------ What-if for the entire workforce
WHATIF_DEFAULT = {"g_ot_share": 0, "g_ot_risk": False, "g_ot_hours": 4, "g_raise": 0, "g_stock": 0, "g_env": 1, "g_job": 1, "g_wlb": 1,
                  "g_travel": False, "g_promo": False, "g_share": 100}
WHATIF_PACKAGE = {**WHATIF_DEFAULT, "g_ot_share": 100, "g_ot_risk": True, "g_travel": True}


def set_whatif(values):
    for k, v in values.items():
        st.session_state[k] = v


@st.cache_data(show_spinner=False)
def simulate_policy(ot_only_risk: bool, params: tuple):
    from levers import apply_policy
    keys = ("overtime_share", "raise_eur", "stock_min", "env_min", "job_min", "wlb_min", "less_travel", "promotion",
            "share")
    model = DATA["model"]
    X = DATA["test"][FEATS].copy()
    p0 = model.predict_proba(X)[:, 1]
    X1 = apply_policy(X, overtime_mask=(p0 >= THR) if ot_only_risk else None, **dict(zip(keys, params)))
    return p0, model.predict_proba(X1)[:, 1], X, X1


@st.fragment
def whatif_section():
    for k, v in WHATIF_DEFAULT.items():
        st.session_state.setdefault(k, v)
    ctl, out = st.columns([1, 1.7], gap="large")
    with ctl:
        with st.container(border=True):
            st.markdown("**Maßnahmen für die Belegschaft**")
            st.slider("Überstunden abbauen bei … % der Betroffenen", 0, 100, step=10, key="g_ot_share", format="%d %%")
            st.toggle("Nur bei gefährdeten Mitarbeitenden (über der Alarmschwelle)", key="g_ot_risk")
            st.select_slider("Überstunden je Person (Stunden pro Woche)", [2, 4, 6, 8, 10], key="g_ot_hours",
                             help="Für die Kosten: Die abgebaute Arbeitszeit muss durch zusätzliches Personal zum "
                                  "gleichen Stundenlohn ersetzt werden.")
            ot_info = st.empty()
            st.select_slider("Gehaltserhöhung für alle (€ pro Monat)", [0, 250, 500, 1000, 1500, 2000, 3000], key="g_raise")
            a, b = st.columns(2)
            a.toggle("Weniger Dienstreisen", key="g_travel")
            b.toggle("Beförderung (eine Stufe)", key="g_promo")
        a, b = st.columns(2)
        a.button("Zurücksetzen", on_click=set_whatif, args=(WHATIF_DEFAULT,), width="stretch")
        b.button("Beispielpaket", on_click=set_whatif, args=(WHATIF_PACKAGE,), width="stretch")

    s = st.session_state
    p0, p1, X0, X1 = simulate_policy(bool(s.g_ot_risk), (s.g_ot_share / 100, int(s.g_raise), int(s.g_stock),
                                                         int(s.g_env), int(s.g_job), int(s.g_wlb), bool(s.g_travel),
                                                         bool(s.g_promo), s.g_share / 100))
    n0, n1 = int((p0 >= THR).sum()), int((p1 >= THR).sum())
    has_ot = X0["OverTime"].to_numpy() == 1
    n_ot = int((has_ot & (p0 >= THR)).sum()) if s.g_ot_risk else int(has_ot.sum())
    n_cut = int((has_ot & (X1["OverTime"].to_numpy() == 0)).sum())
    ot_info.caption(f"Betroffen: {n_ot} gefährdete von {int(has_ot.sum())} Mitarbeitenden mit Überstunden"
                    if s.g_ot_risk else f"Betroffen: {n_ot} Mitarbeitende mit Überstunden")
    if s.g_ot_share:
        ot_info.caption(f"{n_cut} von {n_ot} {'gefährdeten ' if s.g_ot_risk else ''}Mitarbeitenden mit Überstunden "
                        "bauen sie ab")
    with out:
        k1, k2, k3 = st.columns(3)
        with k1:
            card(f"{n0} → {n1}", f"Mitarbeitende über der Alarmschwelle (von {N_TEST})",
                 ("unverändert" if n1 == n0 else f"{'−' if n1 < n0 else '+'}{abs(n0 - n1)} Personen"), BLUE if n1 < n0 else (ORANGE if n1 > n0 else INK))
        with k2:
            d = 100 * (p1.mean() - p0.mean())
            card(f"{pct(p0.mean(), 1)} → {pct(p1.mean(), 1)}", "mittleres Abgangsrisiko",
                 ("unverändert" if abs(d) < .05 else f"{'−' if d < 0 else '+'}{de(abs(d), 1)} Prozentpunkte"), BLUE if d < 0 else (ORANGE if d > 0 else INK))
        with k3:
            inc0, inc1 = X0["MonthlyIncome"].to_numpy(float), X1["MonthlyIncome"].to_numpy(float)
            cut = has_ot & (X1["OverTime"].to_numpy() == 0)
            c_sal = float((inc1 - inc0).sum() * 12)                                  # salary increase + promotion
            c_ot = float((inc0[cut] * 12 * s.g_ot_hours / 40).sum())                 # cost of replacing the overtime hours
            cost = c_sal + c_ot
            card(f"{de(cost)} €" if cost else "–", f"Mehrkosten pro Jahr ({N_TEST} Personen)",
                 f"Gehalt {de(c_sal)} € · Ersatz Überstunden {de(c_ot)} €<br>"
                 f"hochgerechnet auf {de(KPI['n'])} Mitarbeitende: <b>{de(cost * KPI['n'] / N_TEST)} €</b>")

        SC = alt.Scale(domain=["Heute", "Mit Maßnahmen"], range=[GRAY, BLUE])
        t = round(THR * 100)

        # ---- Risk levels: how many employees per level?
        st.markdown("#### Wie viele Mitarbeitende liegen in welcher Risikostufe?")
        edges = [0, .10, THR, .40, 1.01]
        bands = ["niedrig|unter 10 %", f"mittel|10–{t} %", f"erhöht|{t}–40 %", "hoch|über 40 %"]
        rows = [{"Stufe": b, "Szenario": sc, "Mitarbeitende": int(((p >= lo) & (p < hi)).sum())}
                for sc, p in (("Heute", p0), ("Mit Maßnahmen", p1))
                for b, lo, hi in zip(bands, edges[:-1], edges[1:])]
        bd = pd.DataFrame(rows)
        base1 = alt.Chart(bd).encode(
            x=alt.X("Stufe:N", sort=bands, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12, labelExpr="split(datum.label, '|')")),
            xOffset=alt.XOffset("Szenario:N", sort=["Heute", "Mit Maßnahmen"]),
            y=alt.Y("Mitarbeitende:Q", title="Mitarbeitende", axis=alt.Axis(gridColor=GRID, tickMinStep=1)),
            color=alt.Color("Szenario:N", scale=SC, legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("Stufe:N"), "Szenario:N", "Mitarbeitende:Q"])
        bars1 = base1.mark_bar(cornerRadiusEnd=3)
        lbl1 = base1.mark_text(dy=-7, fontSize=12, fontWeight="bold").encode(text="Mitarbeitende:Q", color=alt.value(INK))
        st.altair_chart((bars1 + lbl1).properties(height=230), width="stretch")
        st.caption(f"Ab {t} % (Alarmschwelle, Stufen „erhöht“ und „hoch“) gilt eine Person als gefährdet. "
                   f"Alle {N_TEST} Personen des Testsatzes, die das Modell beim Training nicht gesehen hat.")

        # ---- Departments: share of at-risk employees
        st.markdown("#### In welcher Abteilung sinkt der Anteil der Gefährdeten?")
        dep = X0[[c for c in FEATS if c.startswith("Department_")]].idxmax(axis=1).str.split("_", n=1).str[1]
        g = (pd.DataFrame({"Abteilung": dep.map(lambda v: VALUE_DE.get(v, v)).to_numpy(), "h": p0 >= THR,
                           "m": p1 >= THR, "n": 1}).groupby("Abteilung").sum().reset_index())
        g["Heute"], g["Mit Maßnahmen"] = g["h"] / g["n"], g["m"] / g["n"]
        g["xmax"] = g[["Heute", "Mit Maßnahmen"]].max(axis=1)
        g["Text"] = g.apply(lambda r: f"{int(r['h'])} → {int(r['m'])} von {int(r['n'])}", axis=1)
        order = list(g.sort_values("Heute", ascending=False)["Abteilung"])
        top = max(.4, float(g["xmax"].max()) * 1.6)
        b2 = alt.Chart(g).encode(y=alt.Y("Abteilung:N", sort=order, title=None,
                                         axis=alt.Axis(labelLimit=240, labelFontSize=13)))
        r2 = b2.mark_rule(color="#cfcfcf", strokeWidth=3).encode(x="Heute:Q", x2="Mit Maßnahmen:Q")
        d_h = b2.mark_circle(size=190, color=GRAY, opacity=1).encode(
            x=alt.X("Heute:Q", title="Anteil der Abteilung über der Alarmschwelle",
                    axis=alt.Axis(format=".0%", gridColor=GRID), scale=alt.Scale(domain=[0, top])),
            tooltip=["Abteilung:N", alt.Tooltip("Heute:Q", format=".0%"), alt.Tooltip("Mit Maßnahmen:Q", format=".0%"),
                     alt.Tooltip("n:Q", title="Mitarbeitende")])
        d_m = b2.mark_circle(size=190, color=BLUE, opacity=1).encode(x="Mit Maßnahmen:Q")
        tx = b2.mark_text(align="left", dx=14, fontSize=12, color=INK).encode(x="xmax:Q", text="Text:N")
        st.altair_chart((r2 + d_h + d_m + tx).properties(height=52 * len(g) + 40), width="stretch")
        st.markdown('<span class="legend-dot" style="background:#b4b4b4;border-radius:50%"></span>Heute &nbsp; '
                    '<span class="legend-dot" style="background:#257de0;border-radius:50%"></span>Mit Maßnahmen &nbsp; '
                    '<span class="small">Beschriftung: Gefährdete heute → mit Maßnahmen, von allen in der Abteilung</span>',
                    unsafe_allow_html=True)
        st.caption("Zusammenhänge im Modell, keine garantierten Wirkungen; Wahrscheinlichkeiten sind nur grob kalibriert.")


# ================================================================== Check employee
FORM_NUM = {  # column: (label, min, max, step)
    "Age": ("Alter", 18, 65, 1), "MonthlyIncome": ("Monatseinkommen (€)", 1000, 20000, 100),
    "JobLevel": ("Job Level (1 = Einstieg, 5 = Direktor)", 1, 5, 1),
    "TotalWorkingYears": ("Berufsjahre insgesamt", 0, 40, 1), "YearsAtCompany": ("Jahre im Unternehmen", 0, 40, 1),
    "YearsInCurrentRole": ("Jahre in der aktuellen Rolle", 0, 20, 1),
    "YearsWithCurrManager": ("Jahre beim aktuellen Vorgesetzten", 0, 20, 1),
    "YearsSinceLastPromotion": ("Jahre seit der letzten Beförderung", 0, 15, 1),
    "NumCompaniesWorked": ("Anzahl früherer Arbeitgeber", 0, 9, 1),
    "DistanceFromHome": ("Arbeitsweg (Meilen)", 1, 29, 1),
}
FORM_SCALE = {"EnvironmentSatisfaction": "Zufriedenheit Arbeitsumfeld", "JobSatisfaction": "Jobzufriedenheit",
              "WorkLifeBalance": "Work-Life-Balance", "RelationshipSatisfaction": "Zufriedenheit Beziehungen",
              "JobInvolvement": "Engagement"}
FORM_MINOR = {"Education": ("Bildungsstufe (1–5)", 1, 5, 1), "PerformanceRating": ("Leistungsbewertung (3–4)", 3, 4, 1),
              "PercentSalaryHike": ("letzte Gehaltserhöhung (%)", 11, 25, 1),
              "TrainingTimesLastYear": ("Trainings im Vorjahr", 0, 6, 1),
              "DailyRate": ("Tagessatz", 100, 1500, 1), "HourlyRate": ("Stundensatz", 30, 100, 1),
              "MonthlyRate": ("Monatssatz", 2000, 27000, 1)}
CATS = {"Department": "Abteilung", "JobRole": "Rolle", "MaritalStatus": "Familienstand",
        "BusinessTravel": "Reisetätigkeit", "EducationField": "Studienfach"}


def cat_options(g):
    return [c.split("_", 1)[1] for c in INFO["onehot_groups"][g]]


def row_to_form(row):
    """Translate the values of an encoded row into form values."""
    vals = {}
    for c in list(FORM_NUM) + list(FORM_SCALE) + list(FORM_MINOR) + ["StockOptionLevel"]:
        vals[c] = int(round(float(row[c])))
    vals["OverTime"] = bool(row["OverTime"])
    vals["Gender"] = "männlich" if row["Gender"] == 1 else "weiblich"
    for g in CATS:
        vals[g] = row[INFO["onehot_groups"][g]].astype(float).idxmax().split("_", 1)[1]
    return vals


def example_rows():
    test = DATA["test"]
    ex = {}
    young = {**{c: v for c, v in DATA["form"]["defaults"].items()}}
    young = pd.Series(young)
    for g, cols in INFO["onehot_groups"].items():
        for c in cols:
            young[c] = 0
    for c in ["BusinessTravel_Travel_Rarely", "Department_Sales", "EducationField_Marketing",
              "JobRole_Sales Representative", "MaritalStatus_Single"]:
        young[c] = 1
    young.update({"Age": 19, "MonthlyIncome": 2000, "JobLevel": 1, "TotalWorkingYears": 1, "YearsAtCompany": 1,
                  "YearsInCurrentRole": 0, "YearsWithCurrManager": 0, "YearsSinceLastPromotion": 0, "OverTime": 1,
                  "StockOptionLevel": 0, "NumCompaniesWorked": 1, "Gender": 1})
    ex["Beispiel: 19 Jahre, 2.000 €, Vertrieb, Überstunden"] = young
    for k, p in PERSONS.items():
        ex[f"Person {k} aus dem Testsatz ({p['Beschreibung']})"] = test.iloc[p["Zeile im Testsatz"]]
    med = pd.Series(DATA["form"]["defaults"])
    for g, cols in INFO["onehot_groups"].items():
        for c in cols:
            med[c] = int(c == f"{g}_{DATA['form']['cat_defaults'][g]}")
    ex["Typischer Mitarbeiter (Median)"] = med
    return ex


def load_example(name):
    vals = row_to_form(example_rows()[name])
    for k, v in vals.items():
        st.session_state[f"f_{k}"] = v
    st.session_state.loaded_emp = None


# ------------------------------------------------------------------ all employees in the dataset
@st.cache_data(show_spinner=False)
def employee_table():
    """All 1,470 employees from the raw data: encoded like the model, with prediction and origin (training/test)."""
    raw = pd.read_csv(HERE / "WA_Fn-UseC_-HR-Employee-Attrition.csv", encoding="utf-8-sig")
    X = raw.copy()
    X["OverTime"] = (raw["OverTime"] == "Yes").astype(int)
    X["Gender"] = (raw["Gender"] == "Male").astype(int)
    for g, cols in INFO["onehot_groups"].items():
        for c in cols:
            X[c] = (raw[g] == c.split("_", 1)[1]).astype(int)
    X = X[FEATS].set_axis(raw["EmployeeNumber"].to_numpy())
    test_keys = set(DATA["test"][FEATS].astype(int).astype(str).agg("|".join, axis=1))
    in_test = X.astype(int).astype(str).agg("|".join, axis=1).isin(test_keys).to_numpy()
    p = DATA["model"].predict_proba(X)[:, 1]
    view = pd.DataFrame({
        "Nr.": raw["EmployeeNumber"].to_numpy(),
        "Alter": raw["Age"].to_numpy(),
        "Abteilung": raw["Department"].map(lambda v: VALUE_DE.get(v, v)).to_numpy(),
        "Rolle": raw["JobRole"].to_numpy(),
        "Level": raw["JobLevel"].to_numpy(),
        "Einkommen": raw["MonthlyIncome"].to_numpy(),
        "Überstunden": np.where(X["OverTime"] == 1, "ja", "nein"),
        "Risiko": p,
        "Prognose": np.where(p >= THR, "gefährdet", "unauffällig"),
        "Tatsächlich": np.where(raw["Attrition"] == "Yes", "gegangen", "geblieben"),
        "Daten": np.where(in_test, "Test", "Training"),
    })
    return view, X


def load_employee(ids):
    click = st.session_state.emp_click
    if click is None:
        return
    nr = int(ids[click["row"]])
    _, X = employee_table()
    for k, v in row_to_form(X.loc[nr]).items():
        st.session_state[f"f_{k}"] = v
    st.session_state.loaded_emp = nr


def employee_picker():
    view, _ = employee_table()
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([2.2, 1.6, 1.4, 1.1], vertical_alignment="bottom")
        q = c1.text_input("Suche", key="emp_q", type="search", placeholder="Personalnummer, Rolle oder Abteilung")
        deps = c2.multiselect("Abteilung", sorted(view["Abteilung"].unique()), key="emp_dep", placeholder="alle")
        risk = c3.segmented_control("Prognose", ["gefährdet", "unauffällig"], key="emp_risk")
        ot = c4.toggle("Nur mit Überstunden", key="emp_ot")
        c5, c6, _ = st.columns([2.2, 1.6, 2.5], vertical_alignment="bottom")
        actual = c5.segmented_control("Tatsächlich", ["gegangen", "geblieben"], key="emp_act")
        data = c6.segmented_control("Daten", ["Test", "Training"], key="emp_data",
                                    help="Testpersonen hat das Modell beim Training nicht gesehen: nur dort ist die "
                                         "Prognose eine echte Vorhersage.")
        v = view
        if q:
            ql = q.strip().lower()
            v = v[v["Nr."].astype(str).str.startswith(ql) | v["Rolle"].str.lower().str.contains(ql, regex=False)
                  | v["Abteilung"].str.lower().str.contains(ql, regex=False)]
        if deps:
            v = v[v["Abteilung"].isin(deps)]
        if risk:
            v = v[v["Prognose"] == risk]
        if ot:
            v = v[v["Überstunden"] == "ja"]
        if actual:
            v = v[v["Tatsächlich"] == actual]
        if data:
            v = v[v["Daten"] == data]
        v = v.sort_values("Risiko", ascending=False).assign(Aktion=":material/person_search: Prüfen")
        st.caption(f"{de(len(v))} von {de(len(view))} Mitarbeitenden · sortiert nach Risiko · "
                   "Klick auf „Prüfen“ übernimmt die Person in das Formular")
        st.dataframe(
            v, hide_index=True, height=300, key="emp_table",
            column_order=["Aktion", "Nr.", "Alter", "Abteilung", "Rolle", "Level", "Einkommen", "Überstunden", "Risiko",
                          "Prognose", "Tatsächlich", "Daten"],
            column_config={
                "Aktion": st.column_config.ButtonColumn("", type="tertiary", on_click=load_employee,
                                                        args=(v["Nr."].tolist(),), key="emp_click", pinned=True),
                "Nr.": st.column_config.NumberColumn("Nr.", format="%d", pinned=True),
                "Einkommen": st.column_config.NumberColumn("Einkommen", format="%d €"),
                "Risiko": st.column_config.ProgressColumn("Risiko", min_value=0, max_value=1, format="percent"),
            },
            alt="Alle Mitarbeitenden des Datensatzes mit Abgangsrisiko laut Modell")


def form_to_row():
    s = st.session_state
    row = {c: 0.0 for c in FEATS}
    for c in list(FORM_NUM) + list(FORM_SCALE) + list(FORM_MINOR) + ["StockOptionLevel"]:
        row[c] = float(s[f"f_{c}"])
    row["OverTime"] = float(s["f_OverTime"])
    row["Gender"] = 1.0 if s["f_Gender"] == "männlich" else 0.0
    for g in CATS:
        row[f"{g}_{s[f'f_{g}']}"] = 1.0
    return pd.DataFrame([row])[FEATS]


@st.cache_data(show_spinner=False)
def lime_for(values: tuple):
    from lime.lime_tabular import LimeTabularExplainer
    exp = DATA["explainer"].explain_instance(np.array(values, dtype=float), predict_array, num_features=8,
                                             num_samples=3000)
    return exp.as_list(), float(exp.score)


def predict_array(a):
    return DATA["model"].predict_proba(pd.DataFrame(a, columns=FEATS))


def page_check():
    st.markdown('<span class="qchip">Prognose für eine einzelne Person · Gründe (LIME) · konkrete Gegenmaßnahmen</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="headline">Mitarbeiter prüfen: Geht die Person – und was würde sie halten?</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="sub">Person aus dem Datensatz wählen, ein Beispiel laden oder Angaben selbst eingeben. Das Modell schätzt die Wahrscheinlichkeit, '
                'dass die Person geht, nennt die Gründe und rechnet durch, welche Maßnahmen das Risiko senken.</div>',
                unsafe_allow_html=True)
    examples = example_rows()
    if "f_Age" not in st.session_state:
        load_example(list(examples)[0])
    src = st.segmented_control("Person wählen", ["Aus dem Datensatz", "Beispiel"], default="Aus dem Datensatz",
                               required=True, key="check_src")
    if src == "Beispiel":
        c_ex, c_btn = st.columns([3, 1], vertical_alignment="bottom")
        choice = c_ex.selectbox("Beispiel laden", list(examples), index=0, key="example_choice")
        c_btn.button("Beispiel übernehmen", on_click=load_example, args=(choice,), width="stretch")
    else:
        employee_picker()

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("#### Angaben zur Person")
        with st.container(border=True):
            a, b = st.columns(2)
            a.number_input(FORM_NUM["Age"][0], min_value=FORM_NUM["Age"][1], max_value=FORM_NUM["Age"][2], step=FORM_NUM["Age"][3], key="f_Age")
            b.number_input(FORM_NUM["MonthlyIncome"][0], min_value=FORM_NUM["MonthlyIncome"][1], max_value=FORM_NUM["MonthlyIncome"][2], step=FORM_NUM["MonthlyIncome"][3], key="f_MonthlyIncome")
            a.selectbox("Abteilung", cat_options("Department"), key="f_Department",
                        format_func=lambda v: VALUE_DE.get(v, v))
            b.selectbox("Rolle", cat_options("JobRole"), key="f_JobRole")
            a.number_input(FORM_NUM["JobLevel"][0], min_value=FORM_NUM["JobLevel"][1], max_value=FORM_NUM["JobLevel"][2], step=FORM_NUM["JobLevel"][3], key="f_JobLevel")
            b.select_slider("Aktienoptionen (Stufe)", [0, 1, 2, 3], key="f_StockOptionLevel")
            a.toggle("Macht Überstunden", key="f_OverTime")
            b.selectbox("Reisetätigkeit", cat_options("BusinessTravel"), key="f_BusinessTravel",
                        format_func=lambda v: VALUE_DE.get(v, v))
        with st.container(border=True):
            st.markdown("**Werdegang**")
            a, b = st.columns(2)
            for i, c in enumerate(["TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole", "YearsWithCurrManager",
                                   "YearsSinceLastPromotion", "NumCompaniesWorked"]):
                (a if i % 2 == 0 else b).number_input(FORM_NUM[c][0], min_value=FORM_NUM[c][1], max_value=FORM_NUM[c][2], step=FORM_NUM[c][3], key=f"f_{c}")
        with st.container(border=True):
            st.markdown("**Zufriedenheit** (1 = niedrig, 4 = hoch)")
            a, b = st.columns(2)
            for i, (c, lbl) in enumerate(FORM_SCALE.items()):
                (a if i % 2 == 0 else b).select_slider(lbl, [1, 2, 3, 4], key=f"f_{c}")
        with st.expander("Persönliches und weitere Angaben (wenig Einfluss auf die Prognose)"):
            a, b = st.columns(2)
            a.selectbox("Familienstand", cat_options("MaritalStatus"), key="f_MaritalStatus",
                        format_func=lambda v: VALUE_DE.get(v, v))
            b.selectbox("Geschlecht", ["weiblich", "männlich"], key="f_Gender")
            a.number_input(FORM_NUM["DistanceFromHome"][0], min_value=FORM_NUM["DistanceFromHome"][1], max_value=FORM_NUM["DistanceFromHome"][2], step=FORM_NUM["DistanceFromHome"][3], key="f_DistanceFromHome")
            b.selectbox("Studienfach", cat_options("EducationField"), key="f_EducationField")
            for i, (c, (lbl, lo, hi, stp)) in enumerate(FORM_MINOR.items()):
                (a if i % 2 == 0 else b).number_input(lbl, min_value=lo, max_value=hi, step=stp, key=f"f_{c}")

    s = st.session_state
    warnings = []
    if s.f_YearsAtCompany > s.f_TotalWorkingYears:
        warnings.append("Jahre im Unternehmen sind größer als die Berufsjahre insgesamt.")
    if s.f_Age - s.f_TotalWorkingYears < 14:
        warnings.append("Alter und Berufsjahre passen nicht zusammen (Berufsstart vor 14 Jahren).")
    if max(s.f_YearsInCurrentRole, s.f_YearsWithCurrManager, s.f_YearsSinceLastPromotion) > s.f_YearsAtCompany:
        warnings.append("Jahre in der Rolle, beim Vorgesetzten oder seit der Beförderung sind größer als die Jahre im Unternehmen.")
    from levers import MEDIAN_INCOME_BY_LEVEL
    med = MEDIAN_INCOME_BY_LEVEL[int(s.f_JobLevel)]
    if not (0.5 * med <= s.f_MonthlyIncome <= 2 * med):
        warnings.append(f"Das Einkommen ist für Job Level {s.f_JobLevel} ungewöhnlich (Median {de(med)} €). "
                        "Die Prognose ist bei untypischen Kombinationen unsicherer.")

    row = form_to_row()
    model = DATA["model"]
    p = float(model.predict_proba(row)[0, 1])
    goes = p >= THR
    share_lower = float((DATA["preds"]["P(geht)"] < p).mean())
    with right:
        st.markdown("#### Prognose")
        nr = st.session_state.get("loaded_emp")
        if nr is not None:
            view, X = employee_table()
            e = view.set_index("Nr.").loc[nr]
            changed = not np.allclose(X.loc[nr].to_numpy(dtype=float), row.iloc[0].to_numpy(dtype=float))
            st.markdown(f"**Mitarbeiter Nr. {nr}** · {e['Rolle']}, {e['Abteilung']} · tatsächlich **{e['Tatsächlich']}**"
                        + (" · *Angaben verändert*" if changed else ""))
            if e["Daten"] == "Training":
                st.warning("Diese Person gehört zu den Trainingsdaten: Das Modell kennt ihren Ausgang, die Prognose ist "
                           "deshalb zu sicher. Echte Vorhersagen nur für Testpersonen (Filter „Daten: Test“).",
                           icon=":material/info:")
        color = ORANGE if goes else BLUE
        verdict = "GEHT voraussichtlich" if goes else "BLEIBT voraussichtlich"
        st.markdown(f'<div class="card" style="border:2px solid {color}"><div style="font-size:2rem;font-weight:800;'
                    f'color:{color}">{verdict}</div>'
                    f'<div class="lbl">Wahrscheinlichkeit zu gehen: <b>{pct(p)}</b> · zu bleiben: <b>{pct(1 - p)}</b></div>'
                    f'<div class="note">Alarm ab {pct(THR)}. Risiko höher als bei {pct(share_lower)} der geprüften '
                    f'Belegschaft.</div></div>', unsafe_allow_html=True)
        st.markdown(risk_strip_html(p), unsafe_allow_html=True)
        for w in warnings:
            st.warning(w, icon="⚠️")

        st.markdown("#### Warum? Die wichtigsten Gründe (LIME)")
        with st.spinner("Berechne Erklärung …"):
            pairs, score = lime_for(tuple(row.iloc[0].tolist()))
        ld = pd.DataFrame(pairs, columns=["Bedingung", "Gewicht"])
        ld["Grund"] = ld["Bedingung"].map(plain)
        ld["abs"] = ld["Gewicht"].abs()
        ld["Richtung"] = np.where(ld["Gewicht"] > 0, "erhöht Risiko", "senkt Risiko")
        ch = alt.Chart(ld).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Gewicht:Q", title="Einfluss auf das Risiko", scale=alt.Scale(domain=[-.12, .12]),
                    axis=alt.Axis(gridColor=GRID, labelExpr=DE_AXIS, tickCount=5)),
            y=alt.Y("Grund:N", sort=alt.EncodingSortField("abs", order="descending"), title=None,
                    axis=alt.Axis(labelLimit=260, labelOverlap=False, labelFontSize=12),
                    scale=alt.Scale(paddingInner=.3)),
            color=alt.Color("Richtung:N", scale=alt.Scale(domain=["erhöht Risiko", "senkt Risiko"], range=[ORANGE, BLUE]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Grund:N", alt.Tooltip("Gewicht:Q", format="+.3f")])
        st.altair_chart(ch.properties(height=36 * len(ld) + 30), width="stretch")
        st.caption(f"Orange Balken treiben das Risiko nach oben, blaue senken es. Güte der Näherung R² = {de(score, 2)}.")

    # ---------------- Countermeasures
    from levers import single_levers, best_combination
    st.markdown("### Was würde die Person halten?")
    p0, sl = single_levers(model, row, FEATS, THR)
    if sl.empty:
        st.info("Für diese Person greift keiner der hinterlegten Hebel (z. B. keine Überstunden, Zufriedenheit bereits hoch).")
        return
    if not goes:
        st.success(f"Die Person liegt bereits unter der Alarmschwelle ({pct(p0)}). Die Hebel würden das Risiko weiter senken.")
    scale = min(1.0, max(0.5, np.ceil((p0 + 0.05) * 10) / 10))       # scale up to just above the current risk
    thr_x = THR / scale * 100
    st.markdown(
        f"<div class='small' style='margin:.2rem 0 .6rem 0'>"
        f"<span class='legend-dot' style='background:#d6d6d6'></span>heute ({pct(p0)}) &nbsp;&nbsp;"
        f"<span class='legend-dot' style='background:{ORANGE}'></span>nach der Maßnahme: weiterhin gefährdet &nbsp;&nbsp;"
        f"<span class='legend-dot' style='background:{BLUE}'></span>nach der Maßnahme: bleibt &nbsp;&nbsp;"
        f"<span style='display:inline-block;width:0;height:.9rem;border-left:2px dashed #191919;margin:0 .35rem -2px .2rem'></span>"
        f"Alarmschwelle {pct(THR)} – endet der Balken links davon, bleibt die Person laut Modell</div>",
        unsafe_allow_html=True)
    th = "padding:.3rem .5rem;text-align:left;font-weight:600;font-size:.8rem;color:#666;border-bottom:2px solid #e6e6e6"
    head = (f"<tr><th style='{th}'>Maßnahme</th>"
            f"<th style='{th};width:38%'><div style='position:relative;height:1.1rem'>"
            f"<span style='position:absolute;left:0'>0 %</span>"
            f"<span style='position:absolute;left:{thr_x:.1f}%;transform:translateX(-50%);color:#191919;white-space:nowrap'>"
            f"Schwelle {pct(THR)} ▾</span>"
            f"<span style='position:absolute;right:0'>{pct(scale)}</span></div></th>"
            f"<th style='{th}'>Risiko zu gehen</th><th style='{th}'>Chance zu bleiben</th><th style='{th}'>Ergebnis</th></tr>")
    rows = []
    for _, r in sl.iterrows():
        diff = 100 * (r["nachher"] - r["vorher"])
        stays = r["nachher"] < THR
        status = ("<span class='tag-ok'>bleibt</span>" if stays else "<span class='tag-risk'>weiterhin gefährdet</span>")
        w0, w1 = min(r["vorher"], scale) / scale * 100, min(r["nachher"], scale) / scale * 100
        rows.append(
            f"<tr><td style='padding:.35rem .5rem'><b>{r['Hebel']}</b><br><span class='small'>{r['Beschreibung']}</span></td>"
            f"<td style='padding:.35rem .5rem;width:38%'><div style='position:relative;height:18px;background:#f4f4f4;border-radius:4px'>"
            f"<div style='position:absolute;left:0;top:0;width:{w0:.1f}%;height:100%;background:#d6d6d6;border-radius:4px'></div>"
            f"<div style='position:absolute;left:0;top:3px;width:{w1:.1f}%;height:12px;background:{BLUE if stays else ORANGE};border-radius:3px'></div>"
            f"<div style='position:absolute;left:{thr_x:.1f}%;top:-4px;bottom:-4px;border-left:2px dashed #191919'></div></div></td>"
            f"<td style='padding:.35rem .5rem;white-space:nowrap'>{pct(r['vorher'])} → <b>{pct(r['nachher'])}</b>"
            f"<br><span class='small'>{'−' if diff < 0 else '+'}{de(abs(diff))} Prozentpunkte</span></td>"
            f"<td style='padding:.35rem .5rem;white-space:nowrap'>{pct(1 - r['vorher'])} → <b>{pct(1 - r['nachher'])}</b></td>"
            f"<td style='padding:.35rem .5rem;white-space:nowrap'>{status}</td></tr>")
    st.markdown("<table style='width:100%;border-collapse:collapse;font-size:.93rem'><thead>" + head + "</thead><tbody>"
                + "".join(rows) + "</tbody></table>", unsafe_allow_html=True)

    chosen, p_end, path = best_combination(model, row, FEATS, THR, max_steps=4)
    if goes and chosen:
        steps = " → ".join(f"{n} ({pct(v)})" for n, v in path)
        if p_end < THR:
            st.success(f"**Beste Kombination:** {' + '.join(chosen)}. Das Risiko sinkt von {pct(p0)} auf {pct(p_end)} – "
                       f"die Person bliebe laut Modell mit **{pct(1 - p_end)}** Wahrscheinlichkeit (vorher {pct(1 - p0)}).  \n"
                       f"Schritte: {steps}")
        else:
            st.warning(f"**Idee** ({' + '.join(chosen)}) senkt das Risiko nur von {pct(p0)} auf "
                       f"{pct(p_end)}. Die Person bliebe mit {pct(1 - p_end)} statt {pct(1 - p0)} Wahrscheinlichkeit. ")


def risk_strip_html(p):
    return (f'<div style="position:relative;height:18px;margin:.8rem 0 .2rem 0;border-radius:9px;'
            f'background:linear-gradient(90deg,#a9cdf5 0%,#a9cdf5 {THR * 100:.0f}%,#f9b48f {THR * 100:.0f}%,#f47230 100%)">'
            f'<div style="position:absolute;left:calc({p * 100:.1f}% - 9px);top:-5px;width:18px;height:28px;'
            f'background:#191919;border-radius:4px;border:2px solid white"></div></div>'
            f'<div class="small" style="display:flex;justify-content:space-between"><span>0 %</span>'
            f'<span>Schwelle {pct(THR)}</span><span>100 %</span></div>')


# ------------------------------------------------------------------ Routing
{"Überblick": page_overview, "Mitarbeiter prüfen": page_check}[st.session_state.page]()
