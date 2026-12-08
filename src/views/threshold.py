"""Page 2: where HR draws the warning line, the threshold as a business decision (notebook 2.7, 2.11, 2.16).

Design: docs/dashboard_mockup.html. Every number comes from the notebook's functions on the saved scores; at the
default costs the table equals notebook 2.16.
"""
import altair                       as alt
import numpy                        as np
import pandas                       as pd
import streamlit                    as st

import ui

from model                          import asProbability, costByThreshold, totalCost, warningCounts
from settings                       import (COST_PER_LEAVER, COST_PER_TALK, DECISION_THRESHOLD, SHARE_KEPT_AFTER_TALK,
                                            THRESHOLD_GRID)

results, models, _  =   ui.loadOrStop()
actual              =   results["yTest"].to_numpy()
testRisk            =   results["testRisk"]
testSize            =   len(actual)
testLeavers         =   int(actual.sum())

for key, value in {"threshold": DECISION_THRESHOLD, "capacity": 100, "costTalk": COST_PER_TALK,
                   "costLeaver": COST_PER_LEAVER, "keptPercent": round(SHARE_KEPT_AFTER_TALK * 100)}.items():
    st.session_state.setdefault(key, value)


def currentCosts():
    return {"costPerTalk": st.session_state.costTalk, "costPerLeaver": st.session_state.costLeaver,
            "shareKept": st.session_state.keptPercent / 100}


def cheapestLine(costs):
    """
    Lowest total cost on the out-of-fold training scores (notebook 2.16), so the test set stays untouched.
    """
    return float(costByThreshold(results["yTrain"].to_numpy(), results["outOfFoldScores"], **costs).idxmin())


def capacityLine(capacity):
    """
    The lowest line whose number of talks on the test set stays within HR's capacity.
    """
    for threshold in THRESHOLD_GRID:
        if warningCounts(actual, testRisk, threshold)["talks"] <= capacity:
            return float(threshold)
    return float(THRESHOLD_GRID[-1])


def setLine(value):
    st.session_state.threshold = round(float(value), 2)


ui.hero("Threshold & costs · AIBIS · Exercise 2 · Group 1 · LIME", "Where should HR draw the line?",
        "The model ranks employees by risk. Where the warning starts is a business decision: a lower line finds more "
        "leavers but means more talks. Pick a policy or move the line and see what it means. Numbers: test set, "
        f"{testSize} employees, {testLeavers} of them leavers.")

controls, outputs   =   st.columns([1, 3.2], gap="large")
costs               =   currentCosts()
cheapest            =   cheapestLine(costs)

# ----- Controls -----
with controls:
    presets             =   {
        "Ours (best F1)":   (DECISION_THRESHOLD, "Our line in the presentation and notebook: the best balance of found leavers "
                                                 "and right warnings on the training folds (a false alarm and a missed leaver count the same)."),
        "Standard"      :   (0.5, "The usual cut-off for a risk score, for comparison."),
        "Cheapest"      :   (cheapest, "Lowest total cost on the training folds under the cost assumptions below."),
        "Fit capacity"  :   (capacityLine(st.session_state.capacity), "Lowest line that keeps the talks within HR's capacity."),
    }
    st.markdown("**1 · Pick a policy**")
    buttons             =   st.columns(2)
    for position, (name, (value, hint)) in enumerate(presets.items()):
        active          =   abs(value - round(st.session_state.threshold, 2)) < 1e-9
        buttons[position % 2].button(f"{name} {value:.2f}", help=hint, on_click=setLine, args=(value,),
                                     type="primary" if active else "secondary", width="stretch")

    st.markdown("**2 · Or move the line**")
    st.slider("Warn above risk score", 0.05, 0.90, step=0.01, key="threshold")
    line                =   round(st.session_state.threshold, 2)
    probability         =   asProbability(models["calibrator"], line)[0]
    ui.caption(f"A risk score of {line:.2f} means about a **{probability:.1%}** real chance of leaving (calibrated).")

    st.markdown("**3 · Capacity**")
    st.number_input(f"Talks HR can hold (per {testSize} employees)", min_value=0, max_value=testSize, step=5, key="capacity")
    ui.caption("*Fit capacity* picks the lowest line within this number, so it finds the most leavers HR can handle.")

    st.markdown("**4 · Cost assumptions**")
    st.number_input("Cost per talk (€)", min_value=0, step=100, key="costTalk")
    st.number_input("Cost per leaver (€)", min_value=0, step=1000, key="costLeaver")
    st.number_input("Warned leavers who stay after a talk (%)", min_value=0, max_value=100, step=5, key="keptPercent")
    ui.caption("Placeholders from the notebook, to be confirmed with HR and finance. The cheapest line moves with them.")

# ----- Results at the chosen line -----
counts              =   warningCounts(actual, testRisk, line)
talks, found        =   counts["talks"], counts["leavers found"]
noModel             =   totalCost(actual, testRisk, 1.0, **costs)                   # nobody warned: every leaver is lost
lineCost            =   totalCost(actual, testRisk, line, **costs)
cheapestCost        =   totalCost(actual, testRisk, cheapest, **costs)
versusNone          =   lambda cost: (cost - noModel) / noModel * 100 if noModel else 0.0
signed              =   lambda percent, digits: f"{percent:+.{digits}f}%".replace("-", "−")   # +1% costs more, −16% saves

with outputs:
    ui.kpiRow([
        (talks,                                 "Talks (warnings)",         f"{talks / testSize:.0%} of employees"),
        (f"{found} / {testLeavers}",            "Leavers found",            f"{found / testLeavers:.0%} of leavers"),
        (counts["leavers missed"],              "Leavers missed",           "no warning, still left"),
        (f"{found / talks:.0%}" if talks else "–", "Warnings that are right", f"{found} of {talks}; {counts['false alarms']} false alarms"),
        (f"≈ {probability:.1%}",                "Real chance at the line",  "calibrated (Platt)"),
    ])
    st.write("")
    ui.kpiRow([
        (ui.euro(noModel),                      "Total cost: no model",                 "every leaver is lost"),
        (ui.euro(lineCost),                     "Total cost: your line",                f"{signed(versusNone(lineCost), 0)} vs no model · line {line:.2f}"),
        (ui.euro(cheapestCost),                 f"Total cost: cheapest on training ({cheapest:.2f})",
                                                f"{signed(versusNone(cheapestCost), 0)} vs no model · {warningCounts(actual, testRisk, cheapest)['talks']} talks"),
    ])
    st.write("")
    histogram, costCurve    =   st.columns(2, gap="large")

    # ----- Who gets a warning? -----
    with histogram:
        st.markdown("#### Who gets a warning?")
        ui.legend([("box", ui.GREY, "Stayed"), ("box", ui.ORANGE, "Left"), ("dash", ui.TEXT, "Your line")])
        edges           =   np.linspace(0, 1, 21)
        stayed, _       =   np.histogram(testRisk[actual == 0], edges)
        left, _         =   np.histogram(testRisk[actual == 1], edges)
        rows            =   []
        for i in range(len(stayed)):                            # stacked by hand: stayed from 0, left on top
            common          =   {"start": edges[i] + .003, "end": edges[i + 1] - .003, "scores": f"{edges[i]:.2f}–{edges[i + 1]:.2f}",
                                 "stayed": int(stayed[i]), "left": int(left[i])}
            rows           +=   [{**common, "who": "Stayed", "bottom": 0, "top": int(stayed[i])},
                                 {**common, "who": "Left", "bottom": int(stayed[i]), "top": int(stayed[i] + left[i])}]
        shade           =   alt.Chart(pd.DataFrame({"start": [line], "end": [1.0]})).mark_rect(color=ui.ORANGE_LIGHT, opacity=.7).encode(
            x="start:Q", x2="end:Q")
        bars            =   alt.Chart(pd.DataFrame(rows)).transform_filter("datum.top > datum.bottom").mark_rect().encode(
            x           =   alt.X("start:Q", title="Risk score", scale=alt.Scale(domain=[0, 1])),
            x2          =   "end:Q",
            y           =   alt.Y("bottom:Q", title="Employees"),
            y2          =   "top:Q",
            color       =   alt.Color("who:N", scale=alt.Scale(domain=["Stayed", "Left"], range=[ui.GREY, ui.ORANGE]), legend=None),
            tooltip     =   [alt.Tooltip("scores:N", title="Score"), alt.Tooltip("stayed:Q", title="Stayed"), alt.Tooltip("left:Q", title="Left")],
        )
        rule            =   alt.Chart(pd.DataFrame({"x": [line], "text": [f"line {line:.2f} → warning"]}))
        marker          =   (rule.mark_rule(color=ui.TEXT, strokeDash=[5, 3], strokeWidth=1.5).encode(x="x:Q")
                             + rule.mark_text(align="left", dx=5, y=8, color=ui.TEXT, fontSize=11).encode(x="x:Q", text="text:N"))
        ui.show(shade + bars + marker, height=250)
        ui.caption(f"Risk scores of the {testSize} test employees. Everyone right of the line gets a warning. Leavers sit "
                   "further right, but the groups overlap: no line catches all leavers without false alarms.")

    # ----- Total cost by line -----
    with costCurve:
        st.markdown("#### Total cost by line")
        ui.legend([("box", ui.ORANGE, "Total cost (test set)"), ("dash", ui.GREY, "No model"), ("dot", ui.TEXT, "Policies")])
        curve           =   pd.DataFrame([{"line": float(threshold), "cost": totalCost(actual, testRisk, threshold, **costs),
                                           **warningCounts(actual, testRisk, threshold)} for threshold in THRESHOLD_GRID])
        axis            =   alt.Axis(labelExpr="format(datum.value / 1000, ',.0f') + 'k'")
        costLine        =   alt.Chart(curve).mark_line(color=ui.ORANGE, strokeWidth=2, point=alt.OverlayMarkDef(size=40, opacity=0)).encode(
            x           =   alt.X("line:Q", title="Line (risk score)", scale=alt.Scale(domain=[0.05, 0.9])),
            y           =   alt.Y("cost:Q", title="Total cost (€)", scale=alt.Scale(zero=False), axis=axis),
            tooltip     =   [alt.Tooltip("line:Q", title="Line", format=".2f"), alt.Tooltip("cost:Q", title="Total cost", format=",.0f"),
                             alt.Tooltip("talks:Q", title="Talks"), alt.Tooltip("leavers found:Q", title="Leavers found")],
        )
        none            =   alt.Chart(pd.DataFrame({"cost": [noModel], "text": ["no model"]}))
        noneRule        =   (none.mark_rule(color=ui.GREY, strokeDash=[2, 3], strokeWidth=1.8).encode(y="cost:Q")
                             + none.mark_text(align="right", dy=-6, x="width", color=ui.HEADING, fontSize=11).encode(y="cost:Q", text="text:N"))
        policies        =   pd.DataFrame([{"line": value, "cost": totalCost(actual, testRisk, value, **costs), "name": name}
                                          for name, value in [("standard", 0.5), ("ours", DECISION_THRESHOLD), ("cheapest", cheapest)]])
        points          =   alt.Chart(policies)
        policyMarks     =   points.mark_point(filled=True, fill="white", stroke=ui.TEXT, strokeWidth=2, size=70).encode(
                                x="line:Q", y="cost:Q", tooltip=[alt.Tooltip("name:N", title="Policy"), alt.Tooltip("line:Q", format=".2f")])
        for name, offsets in {"standard": dict(align="right", dx=-8, dy=-10), "ours": dict(align="left", dx=8, dy=14),
                              "cheapest": dict(align="center", dy=18)}.items():   # own offset per label, so they do not overlap
            policyMarks    +=   points.transform_filter(alt.datum.name == name).mark_text(color=ui.TEXT, fontSize=11, **offsets).encode(
                                    x="line:Q", y="cost:Q", text="name:N")
        current         =   alt.Chart(pd.DataFrame({"x": [line]})).mark_rule(color=ui.TEXT, strokeDash=[5, 3], strokeWidth=1.5).encode(x="x:Q")
        ui.show(costLine + noneRule + current + policyMarks, height=250)
        ui.caption(f"On the test set: line {line:.2f} costs {ui.euro(lineCost)}, the cheapest line on training ({cheapest:.2f}) "
                   f"{ui.euro(cheapestCost)}. The curve is flat near its minimum, so small moves of the line change little in "
                   "money but a lot in talks.")

    # ----- The options side by side (notebook 2.16) -----
    options         =   [("No model (nobody warned)", None), ("Standard", 0.5), ("Ours = best F1 (training)", DECISION_THRESHOLD),
                         ("Cheapest (training)", cheapest), ("Your line", line)]
    header          =   ("<tr><th>Option</th><th>Line</th><th>Talks</th><th>Leavers found</th><th>Missed</th>"
                         "<th>Warnings right</th><th>Total cost</th><th>vs no model</th></tr>")
    body            =   ""
    for name, value in options:
        optionCounts    =   warningCounts(actual, testRisk, 1.0 if value is None else value)
        optionCost      =   totalCost(actual, testRisk, 1.0 if value is None else value, **costs)
        optionTalks     =   optionCounts["talks"]
        right           =   f"{optionCounts['leavers found'] / optionTalks:.0%}" if optionTalks else "–"
        body           +=   (f"<tr class='{'cur' if name == 'Your line' else ''}'><td>{name}</td>"
                             f"<td>{'–' if value is None else f'{value:.2f}'}</td><td>{optionTalks}</td>"
                             f"<td>{optionCounts['leavers found']}</td><td>{optionCounts['leavers missed']}</td><td>{right}</td>"
                             f"<td>{ui.euro(optionCost)}</td><td>{'–' if value is None else signed(versusNone(optionCost), 1)}</td></tr>")
    ui.html(f"<table class='opts'>{header}{body}</table>")
