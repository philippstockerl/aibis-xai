"""Page 1: the one-page overview for the management board, in plain words (design: docs/dashboard_mockup.html).

Every chart has a one-line "How to read" note; model jargon (ROC-AUC, permutation importance) stays in tooltips and on
the detail pages.
"""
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
levers              =   results["leverEffects"]
testLeavers         =   int(results["yTest"].sum())
companyRate         =   keyFigures["attritionRate"]
warnedTotal         =   int(levers["of"].iloc[0])

# What management can change (notebook 4.4; age, gender and marital status are never inputs)
CAN_ACT             =   {"OverTime": "can act", "StockOptionLevel": "can act", "MonthlyIncome": "can act",
                         "BusinessTravel": "can act", "JobLevel": "partly", "JobSatisfaction": "partly",
                         "EnvironmentSatisfaction": "partly", "WorkLifeBalance": "partly", "JobInvolvement": "partly",
                         "YearsSinceLastPromotion": "partly", "TrainingTimesLastYear": "can act"}


def inTen(share):
    """
    A share as 'about N in 10', the way managers say it.
    """
    return f"about {round(share * 10)} in 10"


def howToRead(text):
    ui.caption(f"**How to read:** {text}")


# ----- Title and key figures -----
title, *cards       =   st.columns([2.4, 1, 1, 1, 1, 1])
title.markdown("<div style='line-height:1.25;padding-top:6px'><div style='font-size:1.3rem;font-weight:800;color:#6D6E70'>"
               "Why do employees leave, and what can we do?</div><div style='font-size:.85rem;color:#6D6E70'>"
               "Passau MedCo · one snapshot of 1,470 employees · random forest explained with LIME</div></div>",
               unsafe_allow_html=True)
topLever            =   levers.iloc[0]
ui.kpiRow([
    (f"{keyFigures['employees']:,}",                    "Employees",                    "one snapshot, no dates"),
    (f"{companyRate:.1f}%",                             "Have left",                    f"{keyFigures['leavers']} employees"),
    (inTen(forestTest["recall"]),                       "Leavers warned in advance",    f"{found} of {testLeavers} in the test"),
    (inTen(forestTest["precision"]),                    "Warnings that are right",      f"{found} of {warnings} warnings"),
    (f"{int(topLever['below threshold'])} of {warnedTotal}", "Lever: no overtime",   "warnings that would disappear"),
], cards)
st.write("")

risk, drivers, case =   st.columns([1.25, 1, 1.3], gap="large")

# ----- ① Who leaves? (notebook 4.3) -----
with risk:
    st.markdown("#### ① Who leaves?")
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
    ui.show(bars + labels + average, height=330, room=36)
    howToRead("each pair compares a group (orange) with everyone else (grey). The further apart, the stronger the link.")
    ui.html(f"<div class='callout'><div class='big'>{standout['attrition %']}%</div><div class='txt'>left among "
            f"<b>job level 1 with overtime</b>: {int(standout['employees'])} employees, {int(standout['leavers'])} of all "
            f"{keyFigures['leavers']} leavers</div></div>")

# ----- ② What drives the warnings? (notebook 3.5-3.7) -----
with drivers:
    st.markdown("#### ② What drives the warnings?")
    ui.legend([("box", ui.ORANGE, "We can act on it"), ("box", ui.GREY, "Partly / not")])
    top                 =   importance.head(6)
    relative            =   top["mean drop"] / top["mean drop"].iloc[0] * 100
    tags                =   [CAN_ACT.get(column, "cannot") for column in top.index]
    data                =   pd.DataFrame({"column": [f"{ui.friendly(column)} · {tag}" for column, tag in zip(top.index, tags)],
                                          "relative": relative.to_numpy(), "tag": tags,
                                          "drop": top["mean drop"].to_numpy(), "text": relative.round().astype(int).astype(str).to_numpy()})
    base                =   alt.Chart(data).encode(
        y               =   alt.Y("column:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        x               =   alt.X("relative:Q", title="Influence on the warnings (overtime = 100)", scale=alt.Scale(domain=[0, 115])),
        tooltip         =   [alt.Tooltip("column:N", title="Column"), alt.Tooltip("drop:Q", title="ROC-AUC drop when shuffled", format=".4f")],
    )
    colours             =   alt.Color("tag:N", scale=alt.Scale(domain=["can act", "partly", "cannot"], range=[ui.ORANGE, ui.GREY, ui.GREY]), legend=None)
    ui.show(base.mark_bar(cornerRadiusEnd=4, height={"band": .6}).encode(color=colours)
            + base.mark_text(align="left", dx=4, color=ui.TEXT, fontSize=11).encode(text="text:N"), height=330, room=28)
    howToRead(f"overtime counts most, about {importance['mean drop'].iloc[0] / importance['mean drop'].iloc[1]:.0f}× the next "
              "column. Influence is not cause: stock options partly reflect marital status.")
    ui.caption(f"{results['nearZero']} of {len(importance)} columns have about no influence. Measured by shuffling one "
               "column at a time (details: Model & global XAI).")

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
    justBelow           =   " (just below the line)" if not warned and score > DECISION_THRESHOLD - 0.02 else ""
    years               =   person["YearsAtCompany"]
    ui.html(f"<div class='info'><b>{'Warning' if warned else 'No warning'}</b>{justBelow} · real chance of leaving "
            f"{ui.chance(probability)} · actually <b>{'left' if results['yTest'][index] else 'stayed'}</b><br>"
            f"<span class='sub'>{person['JobRole']} · job level {person['JobLevel']} · "
            f"{'overtime' if person['OverTime'] == 'Yes' else 'no overtime'} · income {person['MonthlyIncome']:,} · "
            f"{years} year{'' if years == 1 else 's'} at company</span></div>")
    ui.legend([("box", ui.ORANGE, "Pushes towards leaving"), ("box", ui.GREY_DARK, "Pushes towards staying")])
    factors, fit        =   results["explanations"][label]
    ui.limeChart(factors, height=270, limit=5)
    howToRead(f"the 5 strongest reasons for this one prediction (LIME). LIME's simple model matches the forest here to "
              f"{fit:.0%} (R² {fit:.2f}).")

# ----- ④ What can we do? Levers on the warned employees (Manu's app, whatif.leverEffectsOnGroup) -----
st.write("")
leverColumn, recColumn  =   st.columns([1, 1.6], gap="large")
with leverColumn:
    st.markdown("#### ④ What can we do?")
    shown               =   levers[levers["below threshold"] > 0].head(6)
    data                =   shown.assign(text=[f"{int(row['below threshold'])} of {warnedTotal}" for _, row in shown.iterrows()])
    base                =   alt.Chart(data).encode(
        y               =   alt.Y("lever:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        x               =   alt.X("below threshold:Q", title=f"Warned employees without a warning afterwards (of {warnedTotal})",
                                  scale=alt.Scale(domain=[0, warnedTotal])),
        tooltip         =   [alt.Tooltip("lever:N", title="Lever"), alt.Tooltip("description:N", title="Change"),
                             alt.Tooltip("affected:Q", title="Employees it applies to"),
                             alt.Tooltip("below threshold:Q", title="No warning afterwards")],
    )
    ui.show(base.mark_bar(cornerRadiusEnd=4, color=ui.ORANGE, height={"band": .6})
            + base.mark_text(align="left", dx=4, color=ui.TEXT, fontSize=11).encode(text="text:N"), height=200, room=50)
    howToRead(f"we applied each lever in the model to the {warnedTotal} warned test employees. The bar shows how many "
              "would no longer be warned. This is the model's reaction, not a proven effect.")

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
     f"It warns ahead of {inTen(forestTest['recall'])} leavers, but {inTen(1 - forestTest['precision'])} warnings are "
     "false alarms. "
     "A list for HR talks, never a decision about one person."),
]
with recColumn:
    st.markdown("#### Recommendations")
    for row in (recommendations[:2], recommendations[2:]):
        for column, (heading, text) in zip(st.columns(2), row):
            column.markdown(ui.rec(heading, text), unsafe_allow_html=True)
        st.write("")

missed              =   results["missedByOvertime"]
ui.caption(f"Patterns in one snapshot of fictional IBM data, not proven causes. The model finds most leavers with overtime "
           f"({missed.loc['Yes', 'found']} of {missed.loc['Yes', 'leavers']}) but few without ({missed.loc['No', 'found']} of "
           f"{missed.loc['No', 'leavers']}). Where the warning line sits is HR's decision: see **Threshold & costs**.")
