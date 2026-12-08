"""Page 1: the one-slide dashboard for the management board (design: docs/dashboard_mockup.html)."""
import altair                       as alt
import pandas                       as pd
import streamlit                    as st

import ui

from model                          import asProbability
from settings                       import DECISION_THRESHOLD

results, models, _  =   ui.loadOrStop()
keyFigures          =   results["keyFigures"]
forestTest          =   results["testTable"].loc["Random forest"]
found, warnings     =   int(forestTest["found"]), int(forestTest["warnings"])   # one table row turns counts into floats
riskGroups          =   results["riskGroupTable"]
standout            =   results["standout"]
importance          =   results["importance"]
testLeavers         =   int(results["yTest"].sum())
companyRate         =   keyFigures["attritionRate"]
# The three charts grow into the height the window has left (ui.show(grow=...)), so the page fills large screens; in
# small windows they keep their base height (265 px, 205 px), as before.

# ----- Title and key figures -----
title, *cards       =   st.columns([2.4, 1, 1, 1, 1, 1])
title.markdown("<div style='line-height:1.25;padding-top:6px'><div style='font-size:1.3rem;font-weight:800;color:#6D6E70'>"
               "Understanding employee attrition</div><div style='font-size:.85rem;color:#6D6E70'>"
               "Passau MedCo · random forest + LIME · one snapshot</div></div>", unsafe_allow_html=True)
ui.kpiRow([
    (f"{keyFigures['employees']:,}",                    "Employees",                "one snapshot, no dates"),
    (f"{companyRate:.1f}%",                             "Attrition rate",           f"{keyFigures['leavers']} left"),
    (f"{found} / {testLeavers}",                        "Leavers found",            f"{forestTest['recall']:.0%} of test-set leavers"),
    (f"{forestTest['precision']:.0%}",                  "Warnings that are right",  f"{found} of {warnings} warnings"),
    (f"{forestTest['ROC-AUC']:.2f}",                    "ROC-AUC (test)",           "range {:.2f}–{:.2f}".format(*results["bootstrap"]["ROC-AUC"])),
], cards)
st.write("")

WIDTHS              =   [1.25, 1, 1.3]
risk, drivers, case =   st.columns(WIDTHS, gap="large")

# ----- ① Where is the risk? (notebook 4.3) -----
with risk:
    st.markdown("#### ① Where is the risk?")
    ui.legend([("box", ui.ORANGE, "Group"), ("box", ui.GREY, "Rest of workforce"), ("dash", ui.TEXT, f"Company average {companyRate:.1f}%")])
    rows                =   [{"group": f"{name} (n = {int(row['employees'])})", "who": who, "rate": row[column], "label": f"{row[column]:.1f}%"}
                             for name, row in riskGroups.iterrows()
                             for who, column in [("Group", "attrition % group"), ("Rest of workforce", "attrition % rest")]]
    base                =   alt.Chart(pd.DataFrame(rows)).encode(
        y               =   alt.Y("group:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        yOffset         =   alt.YOffset("who:N", sort=["Group", "Rest of workforce"]),
        x               =   alt.X("rate:Q", title="Left (%)", scale=alt.Scale(domain=[0, 42])),
        tooltip         =   [alt.Tooltip("group:N", title="Group"), alt.Tooltip("who:N", title=" "), alt.Tooltip("label:N", title="Left")],
    )
    bars                =   base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("who:N", scale=alt.Scale(domain=["Group", "Rest of workforce"], range=[ui.ORANGE, ui.GREY]), legend=None))
    labels              =   base.mark_text(align="left", dx=4, color=ui.TEXT, fontSize=11).encode(text="label:N")
    average             =   alt.Chart(pd.DataFrame({"rate": [companyRate]})).mark_rule(color=ui.TEXT, strokeDash=[4, 3], opacity=.7).encode(x="rate:Q")
    ui.show(bars + labels + average, height=265, room=36, grow="growRisk")

# ----- ② What drives the model? (notebook 3.5-3.7) -----
with drivers:
    st.markdown("#### ② What drives the model?")
    ui.legend([("box", ui.ORANGE, "Relative influence (overtime = 100), permutation importance")])
    top                 =   importance.head(6)
    relative            =   top["mean drop"] / top["mean drop"].iloc[0] * 100
    data                =   pd.DataFrame({"column": [ui.friendly(column) for column in top.index], "relative": relative.to_numpy(),
                                          "drop": top["mean drop"].to_numpy(), "text": relative.round().astype(int).astype(str).to_numpy()})
    base                =   alt.Chart(data).encode(
        y               =   alt.Y("column:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        x               =   alt.X("relative:Q", title="Relative influence", scale=alt.Scale(domain=[0, 115])),
        tooltip         =   [alt.Tooltip("column:N", title="Column"), alt.Tooltip("drop:Q", title="ROC-AUC drop", format=".4f")],
    )
    ui.show(base.mark_bar(cornerRadiusEnd=4, color=ui.ORANGE, height={"band": .6})
            + base.mark_text(align="left", dx=4, color=ui.TEXT, fontSize=11).encode(text="text:N"), height=265, room=28,
            grow="growDrivers")

# ----- ③ Why is this person flagged? (notebook 3.1-3.4) -----
with case:
    st.markdown("#### ③ Why is this person flagged?")
    chosen              =   results["chosenEmployees"]
    label               =   st.segmented_control("Employee", list(chosen), default=list(chosen)[0], required=True,
                                                 label_visibility="collapsed", key="dashboardCase")
    index               =   chosen[label]
    score               =   results["riskById"][index]
    probability         =   asProbability(models["calibrator"], score)[0]
    person              =   results["employees"].loc[index]
    warned              =   score > DECISION_THRESHOLD
    justBelow           =   " (just below)" if not warned and score > DECISION_THRESHOLD - 0.02 else ""
    years               =   person["YearsAtCompany"]
    ui.html(f"<div class='info'><b>Risk score {score:.2f}</b> ({ui.chance(probability)} real chance) · line {DECISION_THRESHOLD:.2f} → "
            f"<b>{'warning' if warned else 'no warning'}</b>{justBelow} · actually: <b>{'left' if results['yTest'][index] else 'stayed'}</b><br>"
            f"<span class='sub'>{person['JobRole']} · job level {person['JobLevel']} · "
            f"{'overtime' if person['OverTime'] == 'Yes' else 'no overtime'} · income {person['MonthlyIncome']:,} · "
            f"{years} year{'' if years == 1 else 's'} at company</span></div>")
    ui.legend([("box", ui.ORANGE, "Pushes towards leaving"), ("box", ui.GREY_DARK, "Pushes towards staying")])
    factors, fit        =   results["explanations"][label]
    ui.limeChart(factors, height=205, limit=5, grow="growCase")

# ----- Notes under the charts: their own row, so the three charts end on one line -----
riskNote, driversNote, caseNote = st.columns(WIDTHS, gap="large")
riskNote.markdown(f"<div class='callout'><div class='big'>{standout['attrition %']}%</div><div class='txt'>left among "
                  f"<b>job level 1 with overtime</b>: {int(standout['employees'])} employees, {int(standout['leavers'])} "
                  f"of all {keyFigures['leavers']} leavers</div></div>", unsafe_allow_html=True)
auc                 =   forestTest["ROC-AUC"]
agreed              =   [ui.friendly(column).lower() for column in results["consistency"]["permutation importance"]
                         if column in set(results["consistency"]["averaged LIME"])]
with driversNote:
    ui.caption(f"Shuffling overtime drops ROC-AUC from {auc:.2f} to {auc - importance.loc['OverTime', 'mean drop']:.2f}. "
               f"{results['nearZero']} of {len(importance)} columns have about no effect. LIME averaged over 120 employees "
               f"agrees on {', '.join(agreed[:-1])} and {agreed[-1]}. Stock options partly reflect marital status.")
with caseNote:
    ui.caption(f"The 5 strongest of 8 LIME factors · LIME fit R² {fit:.2f}")

# ----- Recommendations (notebook 4.4) -----
overtime, noStock   =   riskGroups.loc["Overtime"], riskGroups.loc["No stock options"]
firstYear, lowPay   =   riskGroups.loc["First year"], riskGroups.loc["Income 3,000 or less"]
recommendations     =   [
    ("Reduce overtime, start at job level 1",
     f"{overtime['attrition % group']}% left with overtime vs {overtime['attrition % rest']}% without. "
     "Pilot in one department and compare attrition after 6–12 months."),
    ("Strengthen entry roles",
     f"First year {firstYear['attrition % group']}%, income ≤ 3,000 {lowPay['attrition % group']}%. "
     "Career plans and a review of entry-level pay."),
    ("Rethink incentives",
     f"No stock options {noStock['attrition % group']}% vs {noStock['attrition % rest']}%. "
     "Partly reflects marital status, so a fairness check comes first."),
    ("Use the model as an early-warning list",
     f"Warns above a risk score of {DECISION_THRESHOLD} (≈ {results['thresholdAsProbability']:.1%} real chance). "
     "HR sets this line: see **Threshold & costs**."),
]
for column, (heading, text) in zip(st.columns(4), recommendations):
    column.markdown(ui.rec(heading, text), unsafe_allow_html=True)

missed              =   results["missedByOvertime"]
st.write("")
ui.caption(f"Patterns in one snapshot of fictional IBM data, not proven causes. The model finds most leavers with overtime "
           f"({missed.loc['Yes', 'found']} of {missed.loc['Yes', 'leavers']}) but few without ({missed.loc['No', 'found']} of "
           f"{missed.loc['No', 'leavers']}). Decision support for HR conversations, never for decisions about one person.")
