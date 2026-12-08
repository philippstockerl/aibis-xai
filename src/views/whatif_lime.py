"""Page 3: what-if and LIME. One employee (David's six inputs, a fresh LIME explanation and Manu's levers), the levers
for all warned employees (Manu's lever table, with notebook 4.2) and a package of measures for the company (Manu's
policy what-if).

Everything shows how the model reacts, not that a measure works in reality (no causality).
"""
import altair                       as alt
import numpy                        as np
import pandas                       as pd
import streamlit                    as st

import ui

from explain                        import explainRow, makeExplainer
from model                          import asProbability
from settings                       import DECISION_THRESHOLD, OVERTIME_HOURS, WHATIF_COLUMNS
from whatif                         import (applyPolicy, bestCombination, dataPartOf, employeeWhatIf, leverCatalogue,
                                            plausibilityWarnings, policyCosts, policyEffect, readableEmployees,
                                            singleLevers)

results, models, _  =   ui.loadOrStop()
forest, calibrator  =   models["forest"], models["calibrator"]
employees           =   results["employees"]
categoryNames       =   results["categoryNames"]
XTrain, XTest       =   results["XTrain"], results["XTest"]
riskById            =   results["riskById"]
medianIncome        =   results["medianIncomeByLevel"]
levers              =   leverCatalogue(medianIncome)
line                =   DECISION_THRESHOLD
chanceAtLine        =   float(results["thresholdAsProbability"])
companySize         =   results["keyFigures"]["employees"]
testReadable        =   readableEmployees(employees, list(XTest.index), forest)
testWarned          =   results["testRisk"] > line
exampleOf           =   {int(index): name for name, index in results["chosenEmployees"].items()}

TRAVEL              =   ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]
POLICY_DEFAULT      =   {"policyOvertimeShare": 0, "policyOnlyWarned": False, "policyOvertimeHours": OVERTIME_HOURS,
                         "policyRaise": 0, "policyTravel": False, "policyPromotion": False, "policyStock": 0,
                         "policyEnvironment": 1, "policyJob": 1, "policyWorkLife": 1, "policyShare": 100}
POLICY_EXAMPLE      =   {**POLICY_DEFAULT, "policyOvertimeShare": 100, "policyOnlyWarned": True, "policyTravel": True}


# ----- Cached calculations -----
@st.cache_data(show_spinner=False)
def allScores(_forest, _XTrain, _XTest):
    """
    Risk scores of all employees, training and test, highest first (for the picker).
    """
    inputs          =   pd.concat([_XTrain, _XTest])
    return pd.Series(_forest.predict_proba(inputs)[:, 1], index=inputs.index).sort_values(ascending=False)


@st.cache_data(show_spinner="LIME explains this employee (a few seconds) ...")
def liveLime(values, _forest, _XTrain, _categoryNames):
    """
    LIME for one employee given as model inputs (also an edited one) with a fresh explainer (seed 42), as for each
    employee of the notebook's averaged LIME. Cached by the input values.
    """
    return explainRow(makeExplainer(_XTrain, _categoryNames), _forest, pd.Series(values, index=list(_XTrain.columns)))


@st.cache_data(show_spinner="Trying the levers ...")
def leverResults(values, _forest, _categoryNames, _levers):
    """
    Every lever on its own and the best combination for one readable employee. Cached by the input values.
    """
    row                 =   pd.DataFrame([values], columns=list(_forest.feature_names_in_))
    before, table       =   singleLevers(_forest, row, _categoryNames, _levers)
    chosen, risk, path  =   bestCombination(_forest, row, _categoryNames, _levers)
    return before, table, chosen, risk, path


@st.cache_data(show_spinner=False)
def simulatePolicy(settings, _forest, _readable, _warned, _medianIncome, _categoryNames):
    """
    Risk of the test employees before and after a package of measures; `settings` holds applyPolicy's arguments.
    """
    options         =   dict(settings)
    onlyWarned      =   options.pop("onlyWarned")
    after           =   applyPolicy(_readable, _medianIncome, overtimeMask=_warned if onlyWarned else None, **options)
    return policyEffect(_forest, _readable, after, _categoryNames), after


# ----- Small helpers -----
def plain(row):
    """
    A row as a tuple of plain Python values (a cache key).
    """
    return tuple(value.item() if hasattr(value, "item") else value for value in row.tolist())


def shortChance(probability):
    return "<1%" if probability < 0.01 else f"{probability:.0%}"


def personLabel(index, scores):
    person          =   employees.loc[index]
    part            =   "" if dataPartOf(index, XTest) == "test" else " · training data"
    return f"Row {index} · score {scores[index]:.2f} · {person['JobRole']}, level {person['JobLevel']}{part}"


def resetInputs(keys):
    for key in keys:
        st.session_state.pop(key, None)


def setPolicy(values):
    for key, value in values.items():
        st.session_state[key] = value


ui.hero("What-if & LIME · AIBIS · Exercise 2 · Group 1 · LIME", "What would change the risk?",
        "Change one employee's inputs and see how the risk score and its LIME explanation react, which levers would bring "
        "warned employees below the line, and what a package of measures would do for the company. Everything shows how "
        "the **model** reacts, not that a measure works in reality: a reason to test a measure, not proof that it works.")


# ----- Tab 1: one employee (David's what-if, LIME, Manu's levers) -----
@st.fragment
def oneEmployee():
    pick, choose        =   st.columns([1.1, 2.4], vertical_alignment="bottom")
    source              =   pick.segmented_control("Choose from", ["Examples", "Test employees", "All employees"],
                                                   default="Examples", required=True, key="whatIfSource")
    if source == "Examples":
        scores              =   riskById
        options             =   list(exampleOf)
        label               =   lambda index: f"{exampleOf[index]} · row {index} · score {scores[index]:.2f}"
    else:
        scores              =   riskById.sort_values(ascending=False) if source == "Test employees" else allScores(forest, XTrain, XTest)
        options             =   [int(index) for index in scores.index]
        label               =   lambda index: personLabel(index, scores)
    index               =   choose.selectbox("Employee", options, format_func=label, key=f"whatIfPerson{source}")

    person              =   employees.loc[index]
    if dataPartOf(index, XTest) == "training":
        st.warning("The model was trained on this employee and knows whether they left, so its score is too confident. "
                   "Test employees give honest scores.", icon=":material/warning:")

    keys                =   {column: f"whatIf{column}{index}" for column in WHATIF_COLUMNS}
    inputs, output      =   st.columns([1, 1.7], gap="large")

    with inputs:
        with st.container(border=True):
            st.markdown("**Change the inputs**")
            a, b                =   st.columns(2)
            changes             =   {
                "OverTime"          :   a.segmented_control("Overtime", ["No", "Yes"], default=person["OverTime"],
                                                            required=True, key=keys["OverTime"]),
                "StockOptionLevel"  :   b.select_slider("Stock options (level)", [0, 1, 2, 3],
                                                        value=int(person["StockOptionLevel"]), key=keys["StockOptionLevel"]),
                "MonthlyIncome"     :   st.slider("Monthly income", 1000, 20000, int(person["MonthlyIncome"]), 100,
                                                  key=keys["MonthlyIncome"]),
                "BusinessTravel"    :   st.selectbox("Business travel", TRAVEL, index=TRAVEL.index(person["BusinessTravel"]),
                                                     format_func=ui.TRAVEL_NAMES.get, key=keys["BusinessTravel"]),
            }
            a, b                =   st.columns(2)
            changes["WorkLifeBalance"]  =   a.select_slider("Work-life balance (1–4)", [1, 2, 3, 4],
                                                            value=int(person["WorkLifeBalance"]), key=keys["WorkLifeBalance"])
            changes["JobSatisfaction"]  =   b.select_slider("Job satisfaction (1–4)", [1, 2, 3, 4],
                                                            value=int(person["JobSatisfaction"]), key=keys["JobSatisfaction"])
        st.button("Back to the real values", on_click=resetInputs, args=(list(keys.values()),), width="stretch",
                  icon=":material/undo:")

    changed             =   any(changes[column] != person[column] for column in WHATIF_COLUMNS)
    result, edited      =   employeeWhatIf(forest, calibrator, employees, index, changes, categoryNames)
    readable            =   readableEmployees(employees, [index], forest).assign(**changes)
    before, after       =   result["score before"], result["score after"]

    with output:
        years               =   person["YearsAtCompany"]
        ui.html(f"<div class='info'><b>{person['JobRole']}</b> · {person['Department']} · job level {person['JobLevel']} · "
                f"{years} year{'' if years == 1 else 's'} at company · actually: <b>{'left' if person['Left'] else 'stayed'}</b>"
                f"<br><span class='sub'>Real values: overtime {person['OverTime'].lower()} · stock options "
                f"{person['StockOptionLevel']} · income {person['MonthlyIncome']:,} · "
                f"{ui.TRAVEL_NAMES[person['BusinessTravel']].lower()} · work-life balance {person['WorkLifeBalance']} · "
                f"job satisfaction {person['JobSatisfaction']}</span></div>")
        ui.kpiRow([
            (f"{before:.2f} → {after:.2f}",     "Risk score",                       f"{after - before:+.2f} · line {line:.2f}"),
            (f"{shortChance(result['chance before'])} → {shortChance(result['chance after'])}",
                                                "Real chance of leaving",           "calibrated (Platt)"),
            (f"{'yes' if result['warned before'] else 'no'} → {'yes' if result['warned after'] else 'no'}",
                                                "Warning",                          f"above {line:.2f} (≈ {chanceAtLine:.1%} real chance)"),
        ])
        bars                =   pd.DataFrame({"when": ["Real values", "Your inputs"], "score": [before, after],
                                              "text": [f"{before:.2f}", f"{after:.2f}"]})
        base                =   alt.Chart(bars).encode(
            y               =   alt.Y("when:N", sort=None, title=None),
            x               =   alt.X("score:Q", title="Risk score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=10)),
            tooltip         =   [alt.Tooltip("when:N", title=" "), alt.Tooltip("score:Q", title="Risk score", format=".3f")],
        )
        afterColour         =   ui.ORANGE if result["warned after"] else ui.GREY_DARK
        chart               =   (base.mark_bar(cornerRadiusEnd=4, height={"band": .6}).encode(color=alt.Color(
                                    "when:N", scale=alt.Scale(domain=["Real values", "Your inputs"], range=[ui.GREY, afterColour]), legend=None))
                                 + base.mark_text(align="left", dx=4, color=ui.TEXT).encode(text="text:N")
                                 + alt.Chart(pd.DataFrame({"x": [line]})).mark_rule(color=ui.TEXT, strokeDash=[4, 3]).encode(x="x:Q"))
        ui.legend([("box", ui.ORANGE, "Warned"), ("box", ui.GREY_DARK, "Not warned"), ("dash", ui.TEXT, f"Line {line:.2f}")])
        ui.show(chart, height=120)
        if changed:
            for text in plausibilityWarnings(readable.iloc[0], medianIncome):
                st.warning(text, icon=":material/info:")

    st.write("")
    explanation, leverColumn    =   st.columns(2, gap="large")

    with explanation:
        st.markdown("#### Why this score? (LIME)")
        if not changed and index in exampleOf:
            factors, fit        =   results["explanations"][exampleOf[index]]
            origin              =   "the notebook's explanation (3.4)"
        else:
            factors, fit        =   liveLime(plain(edited), forest, XTrain, categoryNames)
            origin              =   "a fresh explanation of " + ("your inputs" if changed else "this employee")
        ui.legend([("box", ui.ORANGE, "Pushes towards leaving"), ("box", ui.GREY_DARK, "Pushes towards staying")])
        ui.limeChart(factors, height=270)
        ui.caption(f"The 8 strongest LIME factors, {origin}. LIME fit R² {fit:.2f}: how well its simple local model matches "
                   "the forest around this employee. Weights are not percentage points and not causes.")

    with leverColumn:
        st.markdown("#### Which lever would help? (Manu's levers)")
        start, table, chosen, risk, path    =   leverResults(plain(readable.iloc[0]), forest, categoryNames, levers)
        if start <= line:
            ui.note(f"Not warned with these inputs (score {start:.2f}). The levers would lower the score further.")
        elif chosen:
            steps               =   " → ".join(f"{name} **{score:.2f}**" for name, score in path[1:])
            verdict             =   "at or below the line" if risk <= line else f"still above the line after {len(chosen)} levers"
            ui.note(f"Best combination from **{start:.2f}**: {steps}: {verdict}.")
        else:
            ui.note(f"No lever lowers the score by at least half a point (score {start:.2f}).")

        data                =   table.assign(name=table["lever"],
                                             text=table["risk after"].map(lambda score: f"{score:.2f}"),
                                             state=np.where(table["below threshold"], "At or below the line", "Still above the line"))
        base                =   alt.Chart(data).encode(
            y               =   alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
            x               =   alt.X("risk after:Q", title="Risk score after the lever", scale=alt.Scale(domain=[0, 1])),
            tooltip         =   [alt.Tooltip("lever:N", title="Lever"), alt.Tooltip("description:N", title="Change"),
                                 alt.Tooltip("risk after:Q", title="Score after", format=".3f"),
                                 alt.Tooltip("change:Q", title="Change", format="+.3f")],
        )
        bars                =   base.mark_bar(cornerRadiusEnd=4, height={"band": .6}).encode(color=alt.Color(
            "state:N", scale=alt.Scale(domain=["Still above the line", "At or below the line"], range=[ui.ORANGE, ui.GREY_DARK]), legend=None))
        rules               =   alt.Chart(pd.DataFrame({"x": [line, start], "kind": ["line", "now"]})).mark_rule().encode(
            x="x:Q", strokeDash=alt.StrokeDash("kind:N", scale=alt.Scale(domain=["line", "now"], range=[[4, 3], [1, 0]]), legend=None),
            color=alt.Color("kind:N", scale=alt.Scale(domain=["line", "now"], range=[ui.TEXT, ui.GREY]), legend=None))
        ui.legend([("box", ui.ORANGE, "Still warned"), ("box", ui.GREY_DARK, "At or below the line"),
                   ("dash", ui.TEXT, f"Line {line:.2f}"), ("box", ui.GREY, f"Score now {start:.2f}")])
        ui.show(bars + base.mark_text(align="left", dx=4, color=ui.TEXT).encode(text="text:N") + rules,
                height=max(120, 27 * len(data)))
        ui.caption("Each lever starts from your inputs; levers that change nothing for this employee are left out. The best "
                   "combination adds the strongest lever step by step (at most 4, one salary raise).")


# ----- Tab 2: levers for all warned test employees (Manu's lever table, notebook 4.2) -----
def warnedLevers():
    effects             =   results["leverEffects"]
    warned              =   int(effects["of"].iloc[0])
    overtime            =   results["overtimeWhatIf"]
    st.markdown(f"#### How many of the {warned} warned test employees would fall to or below the line?")
    data                =   effects.assign(text=[f"{below} of {affected}" for below, affected in zip(effects["below threshold"], effects["affected"])])
    base                =   alt.Chart(data).encode(
        y               =   alt.Y("lever:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        tooltip         =   [alt.Tooltip("lever:N", title="Lever"), alt.Tooltip("description:N", title="Change"),
                             alt.Tooltip("affected:Q", title="Warned employees it applies to"),
                             alt.Tooltip("below threshold:Q", title="Then at or below the line")],
    )
    chart               =   (base.mark_bar(cornerRadiusEnd=4, height={"band": .6}, color=ui.GREY).encode(
                                x=alt.X("affected:Q", title="Warned employees", scale=alt.Scale(domain=[0, warned * 1.08]), axis=alt.Axis(tickCount=8)))
                             + base.mark_bar(cornerRadiusEnd=4, height={"band": .6}, color=ui.GREY_DARK).encode(x="below threshold:Q")
                             + base.mark_text(align="left", dx=4, color=ui.TEXT).encode(x="affected:Q", text="text:N"))
    left, right         =   st.columns([1.3, 1], gap="large")
    with left:
        ui.legend([("box", ui.GREY_DARK, "Then at or below the line"), ("box", ui.GREY, "Still warned"),
                   ("text", ui.HEADING, "bar length: warned employees the lever applies to")])
        ui.show(chart, height=330)
    with right:
        rows                =   "".join(f"<tr><td>{row['lever']}</td><td>{row['affected']}</td>"
                                        f"<td>{row['risk before']:.2f} → {row['risk after']:.2f}</td>"
                                        f"<td>{row['drop (points)']:.1f}</td><td>{row['below threshold']}</td></tr>"
                                        for _, row in effects.iterrows())
        ui.html("<table class='opts'><tr><th>Lever</th><th>Applies to</th><th>Mean score</th><th>Drop (points)</th>"
                f"<th>At or below</th></tr>{rows}</table>")
        st.write("")
        ui.note(f"Notebook 4.2 gives the same overtime result: of the {overtime['warned with overtime']} warned employees "
                f"with overtime, **{overtime['below threshold without overtime']}** fall to or below the line without it "
                f"(mean score {overtime['mean risk before']:.2f} → {overtime['mean risk after']:.2f}).")
    ui.caption("Each lever on its own, applied only where it changes something (e.g. stock options only for level 0). "
               "Salary raises and promotions act on every warned employee. The model reacts most to overtime, so overtime "
               "is the lever to test first, in a pilot with a control group.")


# ----- Tab 3: a package of measures for the company (Manu's policy what-if) -----
@st.fragment
def companyPolicy():
    for key, value in POLICY_DEFAULT.items():
        st.session_state.setdefault(key, value)
    state               =   st.session_state
    controls, output    =   st.columns([1, 1.9], gap="large")

    with controls:
        with st.container(border=True):
            st.markdown("**Measures for the workforce**")
            st.slider("Stop overtime for this share of employees with overtime", 0, 100, step=10, key="policyOvertimeShare", format="%d%%")
            st.toggle("Only for warned employees (above the line)", key="policyOnlyWarned")
            st.select_slider("Overtime per person (hours per week)", [2, 4, 6, 8, 10], key="policyOvertimeHours",
                             help="For the costs: the hours that stop are covered by new staff at the same hourly pay.")
            overtimeInfo        =   st.empty()
            st.select_slider("Raise for everyone (€ per month)", [0, 250, 500, 1000, 1500, 2000, 3000], key="policyRaise")
            a, b                =   st.columns(2)
            a.toggle("Less business travel", key="policyTravel")
            b.toggle("Promotion (one level)", key="policyPromotion")
            with st.expander("More measures"):
                st.select_slider("Stock options at least (level)", [0, 1, 2, 3], key="policyStock")
                st.select_slider("Environment satisfaction at least", [1, 2, 3, 4], key="policyEnvironment")
                st.select_slider("Job satisfaction at least", [1, 2, 3, 4], key="policyJob")
                st.select_slider("Work-life balance at least", [1, 2, 3, 4], key="policyWorkLife")
                st.slider("Share of the workforce that gets the measures", 0, 100, step=10, key="policyShare", format="%d%%",
                          help="All measures except overtime go to a random but fixed share of the employees.")
        a, b                =   st.columns(2)
        a.button("Reset", on_click=setPolicy, args=(POLICY_DEFAULT,), width="stretch", icon=":material/undo:")
        b.button("Example package", on_click=setPolicy, args=(POLICY_EXAMPLE,), width="stretch")

    settings            =   (("overtimeShare", state.policyOvertimeShare / 100), ("onlyWarned", bool(state.policyOnlyWarned)),
                             ("raiseAmount", int(state.policyRaise)), ("stockMin", int(state.policyStock)),
                             ("environmentMin", int(state.policyEnvironment)), ("jobMin", int(state.policyJob)),
                             ("workLifeMin", int(state.policyWorkLife)), ("reduceTravel", bool(state.policyTravel)),
                             ("promotion", bool(state.policyPromotion)), ("share", state.policyShare / 100))
    effect, after       =   simulatePolicy(settings, forest, testReadable, testWarned, medianIncome, categoryNames)

    hasOvertime         =   (testReadable["OverTime"] == "Yes").to_numpy()
    affected            =   hasOvertime & testWarned if state.policyOnlyWarned else hasOvertime
    stopped             =   hasOvertime & (after["OverTime"] == "No").to_numpy()
    who                 =   "warned employees" if state.policyOnlyWarned else "employees"
    overtimeInfo.caption(f"{stopped.sum()} of {affected.sum()} {who} with overtime stop it." if state.policyOvertimeShare
                         else f"Applies to {affected.sum()} {who} with overtime.")

    with output:
        warnedBefore        =   int(effect["warned before"].sum())
        warnedAfter         =   int(effect["warned after"].sum())
        chanceBefore        =   asProbability(calibrator, effect["risk before"].to_numpy())
        chanceAfter         =   asProbability(calibrator, effect["risk after"].to_numpy())
        points              =   100 * (chanceAfter.mean() - chanceBefore.mean())
        costs               =   policyCosts(testReadable, after, companySize, state.policyOvertimeHours)
        ui.kpiRow([
            (f"{warnedBefore} → {warnedAfter}",     f"Warned (of {len(effect)} test employees)",
                                                    "unchanged" if warnedAfter == warnedBefore else f"{warnedAfter - warnedBefore:+d} employees"),
            (f"{chanceBefore.mean():.1%} → {chanceAfter.mean():.1%}",
                                                    "Mean real chance of leaving",
                                                    "unchanged" if abs(points) < 0.05 else f"{points:+.1f} points · calibrated"),
            (ui.euro(costs["company"]) if costs["total"] else "–",
                                                    f"Extra cost per year ({companySize:,} employees)",
                                                    f"test group: salary {ui.euro(costs['salary'])} · overtime cover {ui.euro(costs['overtime'])}"),
        ])
        st.write("")

        scenarios           =   alt.Scale(domain=["Today", "With measures"], range=[ui.GREY, ui.GREY_DARK])
        cut                 =   f"{chanceAtLine * 100:.1f}"
        names               =   ["Low|under 10%", f"Medium|10–{cut}%", f"Elevated|{cut}–40%", "High|over 40%"]

        def levels(scores, chances):
            """Risk level on the calibrated scale; elevated and high are exactly the warned employees (score above the line)."""
            return np.where(scores > line, np.where(chances > 0.40, 3, 2), np.where(chances < 0.10, 0, 1))

        counts              =   [{"level": names[level], "scenario": scenario, "employees": int((found == level).sum())}
                                 for scenario, found in [("Today", levels(effect["risk before"].to_numpy(), chanceBefore)),
                                                         ("With measures", levels(effect["risk after"].to_numpy(), chanceAfter))]
                                 for level in range(4)]
        st.markdown("#### How many employees are at which risk level?")
        ui.legend([("box", ui.GREY, "Today"), ("box", ui.GREY_DARK, "With measures")])
        base                =   alt.Chart(pd.DataFrame(counts)).encode(
            x               =   alt.X("level:N", sort=names, title=None, axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, '|')")),
            xOffset         =   alt.XOffset("scenario:N", sort=["Today", "With measures"]),
            y               =   alt.Y("employees:Q", title="Employees", axis=alt.Axis(tickMinStep=1)),
            tooltip         =   [alt.Tooltip("level:N", title="Level"), alt.Tooltip("scenario:N", title=" "),
                                 alt.Tooltip("employees:Q", title="Employees")],
        )
        ui.show(base.mark_bar(cornerRadiusEnd=4).encode(color=alt.Color("scenario:N", scale=scenarios, legend=None))
                + base.mark_text(dy=-7, color=ui.TEXT).encode(text="employees:Q"), height=230)
        ui.caption(f"Elevated and high are the warned employees: a score above {line:.2f}, about {chanceAtLine:.1%} real chance "
                   f"(calibrated). All {len(effect)} test employees, which the model did not see in training.")

        st.markdown("#### In which department does the share of warned employees fall?")
        departments         =   effect.groupby("Department").agg(employees=("warned before", "size"), today=("warned before", "sum"),
                                                                 measures=("warned after", "sum")).reset_index()
        departments["Today"]            =   departments["today"] / departments["employees"]
        departments["With measures"]    =   departments["measures"] / departments["employees"]
        departments["right"]            =   departments[["Today", "With measures"]].max(axis=1)
        departments["text"]             =   [f"{today} → {measures} of {count}" for today, measures, count
                                             in zip(departments["today"], departments["measures"], departments["employees"])]
        order               =   list(departments.sort_values("Today", ascending=False)["Department"])
        reach               =   max(0.4, float(departments["right"].max()) * 1.6)
        base                =   alt.Chart(departments).encode(y=alt.Y("Department:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)))
        tooltip             =   [alt.Tooltip("Department:N"), alt.Tooltip("Today:Q", format=".0%"),
                                 alt.Tooltip("With measures:Q", format=".0%"), alt.Tooltip("employees:Q", title="Employees")]
        dumbbell            =   (base.mark_rule(color=ui.LINE, strokeWidth=3).encode(x="Today:Q", x2="With measures:Q")
                                 + base.mark_circle(size=170, color=ui.GREY, opacity=1).encode(
                                     x=alt.X("Today:Q", title="Share of the department that is warned",
                                             axis=alt.Axis(format=".0%", tickCount=8), scale=alt.Scale(domain=[0, reach])), tooltip=tooltip)
                                 + base.mark_circle(size=170, color=ui.GREY_DARK, opacity=1).encode(x="With measures:Q", tooltip=tooltip)
                                 + base.mark_text(align="left", dx=14, color=ui.TEXT).encode(x="right:Q", text="text:N"))
        ui.legend([("dot", ui.GREY, "Today"), ("dot", ui.GREY_DARK, "With measures"),
                   ("text", ui.HEADING, "label: warned today → with measures, of all in the department")])
        ui.show(dumbbell, height=52 * len(departments) + 40)
        ui.caption("Model reactions, not guaranteed effects. Costs are Manu's rough estimate: higher salaries plus new staff at "
                   "the same hourly pay for the overtime hours that stop, scaled from the test group to the company.")


one, warnedTab, company =   st.tabs(["One employee", "Levers for warned employees", "Company policy"])
with one:
    oneEmployee()
with warnedTab:
    warnedLevers()
with company:
    companyPolicy()
