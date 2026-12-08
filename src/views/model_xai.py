"""Page 4: the model and its global explanations, the checks behind the dashboard's numbers (notebook parts 2 and 3).

Every number is the notebook's, read from the saved results; only the ROC and precision-recall curves are drawn here
from the saved test scores.
"""
import altair                       as alt
import numpy                        as np
import pandas                       as pd
import streamlit                    as st

from sklearn.metrics                import precision_recall_curve, roc_curve

import ui

from settings                       import (AVERAGED_LIME_EMPLOYEES, BOOTSTRAP_RESAMPLES, COLUMNS_PER_SPLIT,
                                            DECISION_THRESHOLD, GRID_COLUMNS_PER_SPLIT, GRID_LEAF_SIZES,
                                            IMPORTANCE_REPEATS, LIME_FACTORS, LIME_SAMPLES, MIN_EMPLOYEES_PER_LEAF,
                                            NUMBER_OF_TREES, SEARCH_DRAWS, STABILITY_SEEDS, TOP_FACTORS)

results, models, meta   =   ui.loadOrStop()
comparison          =   results["comparison"]
spreadColumn        =   comparison.columns[1]                       # "± spread"
testTable           =   results["testTable"]
forestTest          =   testTable.loc["Random forest"]
actual              =   results["yTest"].to_numpy()
testRisk            =   results["testRisk"]
importance          =   results["importance"]
line                =   DECISION_THRESHOLD
columnCount         =   len(results["XTest"].columns)


def table(header, rows, highlight=None):
    """
    An HTML table in the dashboard's style; the row whose first cell equals `highlight` is marked.
    """
    head            =   "".join(f"<th>{name}</th>" for name in header)
    marked          =   " class='cur'"
    body            =   "".join(f"<tr{marked if row[0] == highlight else ''}>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
                                for row in rows)
    ui.html(f"<table class='opts'><tr>{head}</tr>{body}</table>")


def rangeChart(data, label, domain, height):
    """
    Dots with a range: `data` has the columns name, value, lower, upper.
    """
    base            =   alt.Chart(data).encode(y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)))
    tooltip         =   [alt.Tooltip("name:N", title=" "), alt.Tooltip("value:Q", title=label, format=".3f"),
                         alt.Tooltip("lower:Q", title="from", format=".3f"), alt.Tooltip("upper:Q", title="to", format=".3f")]
    ranges          =   base.mark_rule(color=ui.GREY, strokeWidth=3).encode(
        x=alt.X("lower:Q", title=label, scale=alt.Scale(domain=domain)), x2="upper:Q", tooltip=tooltip)
    dots            =   base.mark_circle(size=140, color=ui.ORANGE, opacity=1).encode(x="value:Q", tooltip=tooltip)
    text            =   base.mark_text(align="left", dx=10, dy=-10, color=ui.TEXT).encode(x="value:Q", text=alt.Text("value:Q", format=".2f"))
    ui.show(ranges + dots + text, height)


ui.hero("Model & global XAI · AIBIS · Exercise 2 · Group 1 · LIME", "Can we trust the model and its explanations?",
        "The checks behind the dashboard: why a random forest, how well it does on employees it never saw, how much the "
        "numbers could move, what a risk score means, and which columns the model relies on overall. All numbers come "
        "from the notebook (parts 2 and 3).")
choice, test, uncertainty, calibration, globalXai, limeChecks   =   st.tabs(
    ["Model choice", "Test set", "Uncertainty", "Calibration", "Global XAI", "LIME stability & PDP"])


# ----- Model choice (notebook 2.3-2.5) -----
with choice:
    left, right         =   st.columns([1.15, 1], gap="large")
    with left:
        st.markdown("#### Which algorithm? Cross-validation on the training data")
        data                =   pd.DataFrame({"name": comparison.index, "value": comparison["ROC-AUC"].to_numpy(),
                                              "lower": (comparison["ROC-AUC"] - comparison[spreadColumn]).to_numpy(),
                                              "upper": (comparison["ROC-AUC"] + comparison[spreadColumn]).to_numpy()})
        ui.legend([("dot", ui.ORANGE, "Mean ROC-AUC over 5 folds"), ("box", ui.GREY, "± one spread (standard deviation)")])
        rangeChart(data, "ROC-AUC (0.5 = guessing, 1 = perfect)", [0.45, 0.95], 200)
        rows                =   [[name, f"{row['ROC-AUC']:.3f}", f"± {row[spreadColumn]:.3f}", f"{row['avg precision']:.3f}",
                                  f"{testTable.loc[name, 'precision']:.2f}", f"{testTable.loc[name, 'F1']:.2f}"]
                                 for name, row in comparison.iterrows()]
        table(["Model", "CV ROC-AUC", "Spread", "CV avg precision", "Test precision", "Test F1"], rows, highlight="Random forest")
        ui.caption(f"Test precision and F1 at the line {line:.2f} (notebook 2.8). Accuracy is left out on purpose: "
                   f"\"always stays\" is already {testTable.loc['Always stays', 'accuracy']:.0%} accurate and finds nobody.")
    with right:
        st.markdown("#### Why we keep the random forest")
        forest, logistic    =   comparison.loc["Random forest", "ROC-AUC"], comparison.loc["Logistic regression", "ROC-AUC"]
        ui.html(ui.rec("Reading (notebook 2.4)",
                       f"The forest clearly beats the single tree ({forest:.2f} vs {comparison.loc['Decision tree', 'ROC-AUC']:.2f}). "
                       f"Logistic regression ranks about as well or slightly better ({logistic:.2f}); the gap is about one spread. "
                       "We keep the forest because it finds combinations such as overtime × job level by itself, needs no "
                       "scaling or one-hot coding (so LIME keeps readable categories), and gives better precision and F1 at "
                       f"our line ({forestTest['precision']:.2f} and {forestTest['F1']:.2f} vs "
                       f"{testTable.loc['Logistic regression', 'precision']:.2f} and {testTable.loc['Logistic regression', 'F1']:.2f}). "
                       "Honest summary: the signal is mostly simple, so the algorithm is not where the accuracy comes from."))
        st.write("")
        ui.html(ui.rec("Settings (fixed, notebook 2.0)",
                       f"{NUMBER_OF_TREES} trees · at least {MIN_EMPLOYEES_PER_LEAF} employees per leaf · "
                       f"{int(np.sqrt(columnCount))} of {columnCount} columns per split · balanced class weights (a leaver "
                       f"counts about 5× a stayer) · warning above {line:.2f} · seed 42. Age, gender and marital status are "
                       "never inputs."))
        st.write("")
        searchText          =   (f"Manu's random search over {SEARCH_DRAWS} combinations of 7 settings (also depth, class weights "
                                 "and sample share) gains only about 0.014 CV ROC-AUC, less than the spread between folds (about "
                                 f"{comparison.loc['Random forest', spreadColumn]:.2f}): noise. Nothing in a wider space is clearly better.")
        if results["search"] is None:
            searchText          +=  " (Saved results without the search; run <code>python src/prepare.py --search</code> to repeat it, about 4 minutes.)"
        else:
            search              =   results["search"]
            searchText          +=  f" This run: best {search['bestScore']:.3f} ± {search['bestSpread']:.3f}, settings {search['bestSettings']}."
        ui.html(ui.rec("Wider check: Manu's random search (notebook 2.5)", searchText))

    # ----- Which settings? The small grid (notebook 2.5) -----
    grid                =   results["settingsGrid"]
    trees               =   results["treeCurve"]
    summary             =   results["gridSummary"]
    best, ours          =   summary["best"], summary["ours"]
    columnOrder         =   [str(columns) for columns in GRID_COLUMNS_PER_SPLIT]
    byLeaf              =   grid[grid["columns per split"] == COLUMNS_PER_SPLIT]
    st.write("")
    st.markdown("#### Which settings? A small grid (notebook 2.5)")
    heatColumn, leafColumn, treeColumn  =   st.columns(3, gap="large")
    with heatColumn:
        ui.legend([("box", ui.ORANGE, f"CV ROC-AUC with {NUMBER_OF_TREES} trees"), ("box", ui.TEXT, "box = ours")])
        base                =   alt.Chart(grid).encode(
            x               =   alt.X("columns per split:O", sort=columnOrder, title="Columns per split",
                                      axis=alt.Axis(labelAngle=0, orient="top")),
            y               =   alt.Y("employees per leaf:O", sort=GRID_LEAF_SIZES, title="Employees per leaf"),
            tooltip         =   [alt.Tooltip("employees per leaf:O", title="Employees per leaf"),
                                 alt.Tooltip("columns per split:N", title="Columns per split"),
                                 alt.Tooltip("ROC-AUC:Q", title="CV ROC-AUC", format=".3f"),
                                 alt.Tooltip("standard error:Q", format=".3f"),
                                 alt.Tooltip("training ROC-AUC:Q", title="Training ROC-AUC", format=".3f")],
        )
        cells               =   base.mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(color=alt.Color(
            "ROC-AUC:Q", scale=alt.Scale(domain=[0.70, 0.85], range=[ui.ORANGE_LIGHT, ui.ORANGE]), legend=None))
        values              =   base.mark_text(color=ui.TEXT, fontSize=11).encode(text=alt.Text("ROC-AUC:Q", format=".3f"))
        ourCell             =   base.transform_filter(f"datum['employees per leaf'] == {MIN_EMPLOYEES_PER_LEAF} && "
                                                      f"datum['columns per split'] == '{COLUMNS_PER_SPLIT}'").mark_rect(
            fill=None, stroke=ui.TEXT, strokeWidth=3)
        ui.show(cells + values + ourCell, height=250)
    with leafColumn:
        ui.legend([("dot", ui.GREY, "Training folds (seen)"), ("dot", ui.ORANGE, "Cross-validation (unseen)"),
                   ("dash", ui.TEXT, f"Ours ({MIN_EMPLOYEES_PER_LEAF})")])
        lines               =   byLeaf.melt(id_vars=["employees per leaf"], value_vars=["training ROC-AUC", "ROC-AUC"],
                                            var_name="measure", value_name="score")
        lines["measure"]    =   lines["measure"].map({"training ROC-AUC": "Training folds (seen)", "ROC-AUC": "Cross-validation (unseen)"})
        chart               =   alt.Chart(lines).encode(
            x               =   alt.X("employees per leaf:O", sort=GRID_LEAF_SIZES, title=f"Employees per leaf ({COLUMNS_PER_SPLIT})",
                                      axis=alt.Axis(labelAngle=0)),
            y               =   alt.Y("score:Q", title="ROC-AUC", scale=alt.Scale(domain=[0.75, 1.0])),
            color           =   alt.Color("measure:N", scale=alt.Scale(domain=["Training folds (seen)", "Cross-validation (unseen)"],
                                                                       range=[ui.GREY, ui.ORANGE]), legend=None),
            tooltip         =   [alt.Tooltip("employees per leaf:O", title="Employees per leaf"), alt.Tooltip("measure:N", title=" "),
                                 alt.Tooltip("score:Q", title="ROC-AUC", format=".3f")],
        )
        rule                =   alt.Chart(pd.DataFrame({"x": [MIN_EMPLOYEES_PER_LEAF]})).mark_rule(color=ui.TEXT, strokeDash=[4, 3]).encode(
            x=alt.X("x:O", sort=GRID_LEAF_SIZES))
        ui.show(chart.mark_line(strokeWidth=2) + chart.mark_circle(size=60, opacity=1) + rule, height=250)
    with treeColumn:
        ui.legend([("box", ui.ORANGE, "CV ROC-AUC ± one standard error"), ("dash", ui.TEXT, f"Ours ({NUMBER_OF_TREES})")])
        curve               =   trees.reset_index().assign(lower=lambda table: table["ROC-AUC"] - table["standard error"],
                                                           upper=lambda table: table["ROC-AUC"] + table["standard error"])
        order               =   list(curve["trees"])
        base                =   alt.Chart(curve).encode(x=alt.X("trees:O", sort=order, title="Trees, our other settings",
                                                                axis=alt.Axis(labelAngle=0)))
        band                =   base.mark_area(color=ui.ORANGE, opacity=0.15).encode(
            y=alt.Y("lower:Q", title="CV ROC-AUC", scale=alt.Scale(domain=[0.74, 0.82])), y2="upper:Q")
        line_               =   base.encode(y="ROC-AUC:Q", tooltip=[alt.Tooltip("trees:O", title="Trees"),
                                                                    alt.Tooltip("ROC-AUC:Q", title="CV ROC-AUC", format=".3f"),
                                                                    alt.Tooltip("standard error:Q", format=".3f")])
        rule                =   alt.Chart(pd.DataFrame({"x": [NUMBER_OF_TREES]})).mark_rule(color=ui.TEXT, strokeDash=[4, 3]).encode(
            x=alt.X("x:O", sort=order))
        ui.show(band + line_.mark_line(color=ui.ORANGE, strokeWidth=2) + line_.mark_circle(color=ui.ORANGE, size=60, opacity=1)
                + rule, height=250)
    leaf                =   byLeaf.set_index("employees per leaf")
    small               =   leaf.loc[[size for size in GRID_LEAF_SIZES if size < MIN_EMPLOYEES_PER_LEAF], "training ROC-AUC"]
    ui.note(f"**Plateau:** {summary['within one error']} of {len(grid)} settings lie within one standard error "
            f"({best['standard error']:.3f}) of the best ({best['employees per leaf']} per leaf, {best['columns per split']}: "
            f"{best['ROC-AUC']:.3f}); ours scores {ours['ROC-AUC']:.3f}. The settings are not where the accuracy comes from. "
            f"**Employees per leaf:** below {MIN_EMPLOYEES_PER_LEAF} the forest fits its training folds almost perfectly "
            f"(training ROC-AUC {small.min():.3f}–{small.max():.3f}): it memorises single employees. {MIN_EMPLOYEES_PER_LEAF} is "
            f"the smallest leaf size where that stops ({leaf.loc[MIN_EMPLOYEES_PER_LEAF, 'training ROC-AUC']:.3f}) while the unseen "
            f"score stays on the plateau; at {GRID_LEAF_SIZES[-1]} the unseen score and average precision start to fall "
            f"({leaf.loc[GRID_LEAF_SIZES[-1], 'ROC-AUC']:.3f}, {leaf.loc[GRID_LEAF_SIZES[-1], 'avg precision']:.3f}). "
            f"**Columns per split:** 13 of 27 (0.5) is the lowest at every leaf size. **Trees:** no gain after about 100 "
            f"({trees.loc[100, 'ROC-AUC']:.3f}, {trees.loc[800, 'ROC-AUC']:.3f} with 800).")


# ----- Test set (notebook 2.8, 2.12-2.14) -----
with test:
    found, warnings     =   int(forestTest["found"]), int(forestTest["warnings"])
    falseAlarms, missed =   int(forestTest["false alarms"]), int(forestTest["missed"])
    stayers, leavers    =   int((actual == 0).sum()), int(actual.sum())
    ui.kpiRow([
        (f"{forestTest['accuracy']:.2f}",           "Accuracy",                 f"\"always stays\": {testTable.loc['Always stays', 'accuracy']:.2f}"),
        (f"{forestTest['recall']:.2f}",             "Recall",                   f"{found} of {leavers} leavers found"),
        (f"{forestTest['precision']:.2f}",          "Precision",                f"{found} of {warnings} warnings right"),
        (f"{forestTest['F1']:.2f}",                 "F1",                       "balance of recall and precision"),
        (f"{forestTest['ROC-AUC']:.2f}",            "ROC-AUC",                  "ranking, independent of the line"),
    ])
    st.write("")
    matrix, curves      =   st.columns([1, 2.2], gap="large")
    with matrix:
        st.markdown(f"#### Who gets a warning? (line {line:.2f})")
        cells               =   pd.DataFrame({
            "actual"        :   ["Stayed", "Stayed", "Left", "Left"],
            "warning"       :   ["No warning", "Warning", "No warning", "Warning"],
            "employees"     :   [stayers - falseAlarms, falseAlarms, missed, found],
            "meaning"       :   ["correctly left alone", "false alarm", "missed leaver", "leaver found"],
        })
        base                =   alt.Chart(cells).encode(
            x               =   alt.X("warning:N", sort=["No warning", "Warning"], title="Model", axis=alt.Axis(labelAngle=0, orient="top")),
            y               =   alt.Y("actual:N", sort=["Stayed", "Left"], title="Actually"),
            tooltip         =   [alt.Tooltip("actual:N", title="Actually"), alt.Tooltip("warning:N", title="Model"),
                                 alt.Tooltip("meaning:N", title=" "), alt.Tooltip("employees:Q", title="Employees")],
        )
        heat                =   base.mark_rect(stroke="#FFFFFF", strokeWidth=3, cornerRadius=6).encode(
            color=alt.Color("employees:Q", scale=alt.Scale(range=[ui.ORANGE_LIGHT, ui.ORANGE]), legend=None))
        numbers             =   base.mark_text(fontSize=20, fontWeight="bold", color=ui.TEXT, dy=-7).encode(text="employees:Q")
        meanings            =   base.mark_text(fontSize=11, color=ui.TEXT, dy=13).encode(text="meaning:N")
        ui.show(heat + numbers + meanings, height=230)
        stages              =   results["rocAucStages"]
        ui.caption("Overfitting check (notebook 2.13), ROC-AUC: " + " · ".join(f"{name} {value:.3f}" for name, value in stages.items())
                   + ". A forest always scores high on data it has seen; the test result lies inside the cross-validation range.")
    with curves:
        rocColumn, prColumn =   st.columns(2)
        falseRate, trueRate, _  =   roc_curve(actual, testRisk)
        precision, recall, _    =   precision_recall_curve(actual, testRisk)
        point               =   pd.DataFrame({"x": [falseAlarms / stayers], "y": [forestTest["recall"]],
                                              "recall": [forestTest["recall"]], "precision": [forestTest["precision"]]})
        with rocColumn:
            st.markdown("#### ROC curve")
            ui.legend([("box", ui.ORANGE, "Random forest"), ("dot", ui.ORANGE, f"Line {line:.2f}"), ("dash", ui.GREY, "Guessing")])
            curve               =   alt.Chart(pd.DataFrame({"x": falseRate, "y": trueRate, "order": range(len(trueRate))})).mark_line(
                color=ui.ORANGE, strokeWidth=2, interpolate="step-after").encode(
                x=alt.X("x:Q", title="False alarms (share of stayers)"), y=alt.Y("y:Q", title="Leavers found (recall)"), order="order:Q")
            guess               =   alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=ui.GREY, strokeDash=[4, 3]).encode(x="x:Q", y="y:Q")
            mark                =   alt.Chart(point).mark_circle(size=130, color=ui.ORANGE, opacity=1, stroke="#FFFFFF", strokeWidth=2).encode(
                x="x:Q", y="y:Q", tooltip=[alt.Tooltip("x:Q", title="False alarm rate", format=".2f"), alt.Tooltip("y:Q", title="Recall", format=".2f")])
            ui.show(guess + curve + mark, height=260)
        with prColumn:
            st.markdown("#### Precision-recall curve")
            ui.legend([("box", ui.ORANGE, "Random forest"), ("dot", ui.ORANGE, f"Line {line:.2f}"), ("dash", ui.GREY, "Share of leavers")])
            curve               =   alt.Chart(pd.DataFrame({"recall": recall, "precision": precision, "order": range(len(recall))})).mark_line(
                color=ui.ORANGE, strokeWidth=2).encode(
                x=alt.X("recall:Q", title="Leavers found (recall)"), y=alt.Y("precision:Q", title="Warnings that are right (precision)",
                                                                          scale=alt.Scale(domain=[0, 1])), order="order:Q")
            share               =   alt.Chart(pd.DataFrame({"y": [actual.mean()]})).mark_rule(color=ui.GREY, strokeDash=[4, 3]).encode(y="y:Q")
            mark                =   alt.Chart(point).mark_circle(size=130, color=ui.ORANGE, opacity=1, stroke="#FFFFFF", strokeWidth=2).encode(
                x="recall:Q", y="precision:Q", tooltip=[alt.Tooltip("recall:Q", format=".2f"), alt.Tooltip("precision:Q", format=".2f")])
            ui.show(share + curve + mark, height=260)
        ui.caption("Moving the line slides the dot along the curves: more leavers found means more false alarms. The line "
                   "is not chosen on these test-set curves (see **Threshold & costs**).")

    st.markdown("#### Who does the model miss? (notebook 2.12)")
    missedTable         =   results["missedByOvertime"]
    rows                =   [[{"Yes": "With overtime", "No": "Without overtime"}[name], int(row["leavers"]), int(row["found"]),
                              int(row["leavers"] - row["found"]), f"{row['found %']:.0f}%"] for name, row in missedTable.iloc[::-1].iterrows()]
    left, right         =   st.columns([1, 1.3], gap="large")
    with left:
        table(["Leavers in the test set", "Leavers", "Found", "Missed", "Found %"], rows)
    with right:
        ui.note(f"The model finds most leavers with overtime ({missedTable.loc['Yes', 'found']} of {missedTable.loc['Yes', 'leavers']}) "
                f"but few without ({missedTable.loc['No', 'found']} of {missedTable.loc['No', 'leavers']}). Leavers without "
                "overtime leave for reasons the data hardly shows: a core limitation of the proof of concept.")


# ----- Uncertainty (notebook 2.9, 2.10, 2.15) -----
with uncertainty:
    bootstrap           =   results["bootstrap"]
    robustness          =   results["robustness"]
    drop                =   results["dropCheck"]
    left, right         =   st.columns(2, gap="large")
    with left:
        st.markdown(f"#### A small test set: {BOOTSTRAP_RESAMPLES:,} redraws (bootstrap)")
        data                =   pd.DataFrame({"name": list(bootstrap.columns),
                                              "value": [forestTest[name] for name in bootstrap.columns],
                                              "lower": bootstrap.iloc[0].to_numpy(), "upper": bootstrap.iloc[1].to_numpy()})
        ui.legend([("dot", ui.ORANGE, "Our test result"), ("box", ui.GREY, "Middle 95% of the redraws")])
        rangeChart(data, "Value on the test set", [0, 1], 170)
        ui.caption(f"Only {leavers} leavers in the test set: one leaver more or less moves recall by {100 / leavers:.1f} points. "
                   "The model is not retrained for each redraw; this is the uncertainty of the test result.")
    with right:
        st.markdown("#### Results depend on the split: six other splits")
        data                =   robustness.reset_index().rename(columns={"index": "seed"})
        data["split"]       =   [f"seed {seed}" for seed in data["seed"]]
        long                =   data.melt(id_vars=["split"], value_vars=["ROC-AUC", "recall", "precision"], var_name="measure")
        ours                =   pd.DataFrame({"measure": ["ROC-AUC", "recall", "precision"],
                                              "value": [forestTest["ROC-AUC"], forestTest["recall"], forestTest["precision"]]})
        dots                =   alt.Chart(long).mark_circle(size=90, color=ui.GREY, opacity=.9).encode(
            y=alt.Y("measure:N", sort=["ROC-AUC", "recall", "precision"], title=None),
            x=alt.X("value:Q", title="Value on the split's test set", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("split:N", title="Split"), alt.Tooltip("measure:N", title=" "), alt.Tooltip("value:Q", format=".3f")])
        ourDots             =   alt.Chart(ours).mark_circle(size=140, color=ui.ORANGE, opacity=1).encode(
            y=alt.Y("measure:N", sort=["ROC-AUC", "recall", "precision"]), x="value:Q",
            tooltip=[alt.Tooltip("measure:N", title="Our split (seed 42)"), alt.Tooltip("value:Q", format=".3f")])
        ui.legend([("dot", ui.GREY, "Six other splits (seeds 0–5)"), ("dot", ui.ORANGE, "Our split (seed 42)")])
        ui.show(dots + ourDots, height=170)
        ui.caption(f"ROC-AUC {robustness['ROC-AUC'].min():.3f}–{robustness['ROC-AUC'].max():.3f}, recall "
                   f"{robustness['recall'].min():.3f}–{robustness['recall'].max():.3f}, precision "
                   f"{robustness['precision'].min():.3f}–{robustness['precision'].max():.3f}. We report our split and the range, "
                   "not the best split.")

    st.markdown("#### Is it only overtime? Leave one column out (notebook 2.15, cross-validation)")
    left, right         =   st.columns([1, 1.3], gap="large")
    with left:
        rows                =   [[ui.readableFactor(name), f"{row['ROC-AUC']:.3f}", f"{row['F1']:.3f}",
                                  "–" if index == 0 else f"{row['ROC-AUC'] - drop['ROC-AUC'].iloc[0]:+.3f}"]
                                 for index, (name, row) in enumerate(drop.iterrows())]
        table(["Inputs", "CV ROC-AUC", "CV F1", "Change"], rows, highlight=rows[0][0])
    with right:
        ui.note("Without overtime or stock options the forest still ranks well: other columns carry part of the same "
                "signal (job level, income, marital status behind stock options). The final model keeps all 27 inputs; "
                "this only shows how much it leans on them.")


# ----- Calibration (notebook 2.7, 2.11) -----
with calibration:
    brier               =   results["brier"]
    ui.kpiRow([
        (f"{line:.2f} → {results['thresholdAsProbability']:.1%}",   "Our line as a real chance",        "balanced class weights"),
        (f"{results['unweightedThreshold']:.2f} → {results['unweightedAsProbability']:.1%}",
                                                                    "Without class weights",            "best-F1 line of Manu's route"),
        (f"{brier['raw']:.3f}",                                     "Brier score: raw score",           "lower is better"),
        (f"{brier['calibrated']:.3f}",                              "Brier score: calibrated",          "Platt scaling on training scores"),
        (f"{brier['base rate']:.3f}",                               "Brier score: base rate",           "everyone gets 16%"),
    ])
    st.write("")
    left, right         =   st.columns(2, gap="large")
    with left:
        st.markdown("#### Does a score mean what it says? (test set, 5 equal groups)")
        groups              =   pd.concat([results["calibrationRaw"].assign(scale="Raw risk score"),
                                           results["calibrationCalibrated"].assign(scale="Calibrated chance")]).reset_index(drop=True)
        scales              =   alt.Scale(domain=["Raw risk score", "Calibrated chance"], range=[ui.ORANGE, ui.GREY_DARK])
        perfect             =   alt.Chart(pd.DataFrame({"x": [0, 0.7], "y": [0, 0.7]})).mark_line(color=ui.GREY, strokeDash=[4, 3]).encode(x="x:Q", y="y:Q")
        base                =   alt.Chart(groups).encode(
            x               =   alt.X("meanScore:Q", title="Mean predicted value in the group", scale=alt.Scale(domain=[0, 0.7])),
            y               =   alt.Y("shareLeft:Q", title="Share that really left", scale=alt.Scale(domain=[0, 0.7])),
            color           =   alt.Color("scale:N", scale=scales, legend=None),
            tooltip         =   [alt.Tooltip("scale:N", title=" "), alt.Tooltip("meanScore:Q", title="Mean predicted", format=".3f"),
                                 alt.Tooltip("shareLeft:Q", title="Really left", format=".3f"), alt.Tooltip("employees:Q", title="Employees")],
        )
        ui.legend([("dot", ui.ORANGE, "Raw risk score"), ("dot", ui.GREY_DARK, "Calibrated chance"), ("dash", ui.GREY, "Perfect calibration")])
        ui.show(perfect + base.mark_line(strokeWidth=2) + base.mark_circle(size=90, opacity=1), height=280)
        ui.caption("Balanced class weights push the raw scores up, so a score is not a probability. Platt scaling (a "
                   "logistic regression on the out-of-fold training scores) translates it; the ranking and ROC-AUC stay the same.")
    with right:
        st.markdown("#### Which line? F1 on out-of-fold training scores (notebook 2.7)")
        f1                  =   pd.concat([results["f1ByThreshold"].rename("F1").to_frame().assign(model="With class weights (ours)"),
                                           results["unweightedF1"].rename("F1").to_frame().assign(model="Without class weights")])
        f1                  =   f1.rename_axis("line").reset_index()
        best                =   pd.DataFrame({"line": [float(results["bestThreshold"]), float(results["unweightedThreshold"])],
                                              "model": ["With class weights (ours)", "Without class weights"]})
        best["F1"]          =   [results["f1ByThreshold"][best["line"][0]], results["unweightedF1"][best["line"][1]]]
        models_             =   alt.Scale(domain=["With class weights (ours)", "Without class weights"], range=[ui.ORANGE, ui.GREY_DARK])
        lines               =   alt.Chart(f1).mark_line(strokeWidth=2).encode(
            x=alt.X("line:Q", title="Line (risk score)"), y=alt.Y("F1:Q", title="F1 (out-of-fold, training)"),
            color=alt.Color("model:N", scale=models_, legend=None),
            tooltip=[alt.Tooltip("model:N", title=" "), alt.Tooltip("line:Q", format=".2f"), alt.Tooltip("F1:Q", format=".3f")])
        bestDots            =   alt.Chart(best).mark_circle(size=120, opacity=1).encode(
            x="line:Q", y="F1:Q", color=alt.Color("model:N", scale=models_, legend=None))
        bestText            =   alt.Chart(best).mark_text(dy=-14, color=ui.TEXT).encode(
            x="line:Q", y="F1:Q", text=alt.Text("line:Q", format=".2f"))
        default             =   alt.Chart(pd.DataFrame({"x": [line]})).mark_rule(color=ui.TEXT, strokeDash=[4, 3]).encode(x="x:Q")
        ui.legend([("box", ui.ORANGE, "With class weights (ours)"), ("box", ui.GREY_DARK, "Without class weights (Manu's route)"),
                   ("dash", ui.TEXT, f"Our line {line:.2f}")])
        ui.show(default + lines + bestDots + bestText, height=280)
        ui.caption(f"With class weights the best line is {results['bestThreshold']:.2f}, close to {line:.2f}; without them it is "
                   f"{results['unweightedThreshold']:.2f}. Both flag people at about the same real chance "
                   f"({results['thresholdAsProbability']:.1%} vs {results['unweightedAsProbability']:.1%}), so weights vs line is a "
                   "technical detail. Where to draw the line is a business decision: **Threshold & costs**.")


# ----- Global XAI (notebook 3.5-3.7) -----
with globalXai:
    left, right         =   st.columns(2, gap="large")
    with left:
        st.markdown(f"#### Permutation importance: {IMPORTANCE_REPEATS} shuffles per column (test set)")
        top                 =   importance.head(10)
        data                =   pd.DataFrame({"name": [ui.friendly(column) for column in top.index], "value": top["mean drop"].to_numpy(),
                                              "lower": (top["mean drop"] - top["spread"]).to_numpy(),
                                              "upper": (top["mean drop"] + top["spread"]).to_numpy(),
                                              "hurt": top["shuffles that hurt"].to_numpy()})
        base                =   alt.Chart(data).encode(y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)))
        tooltip             =   [alt.Tooltip("name:N", title="Column"), alt.Tooltip("value:Q", title="Mean ROC-AUC drop", format=".4f"),
                                 alt.Tooltip("hurt:Q", title=f"Shuffles that hurt (of {IMPORTANCE_REPEATS})")]
        ui.legend([("box", ui.ORANGE, "Mean drop in ROC-AUC"), ("box", ui.GREY_DARK, "± one spread")])
        ui.show(base.mark_bar(cornerRadiusEnd=4, height={"band": .6}, color=ui.ORANGE).encode(
                    x=alt.X("value:Q", title="Drop in ROC-AUC when the column is shuffled"), tooltip=tooltip)
                + base.mark_rule(color=ui.GREY_DARK).encode(x="lower:Q", x2="upper:Q"), height=300)
        auc                 =   forestTest["ROC-AUC"]
        ui.caption(f"Shuffling overtime drops ROC-AUC from {auc:.2f} to {auc - importance.loc['OverTime', 'mean drop']:.2f}, about "
                   f"{importance['mean drop'].iloc[0] / importance['mean drop'].iloc[1]:.0f}× the next column. Below the top five the "
                   f"drops are within noise: {results['nearZero']} of {columnCount} columns have about no effect. Importance shows "
                   "what the model uses, not why people leave.")
    with right:
        st.markdown(f"#### LIME averaged over {AVERAGED_LIME_EMPLOYEES} test employees")
        averaged            =   results["averagedLime"].head(10)
        data                =   pd.DataFrame({"name": [ui.friendly(column) for column in averaged.index], "value": averaged.to_numpy()})
        base                =   alt.Chart(data).encode(
            y=alt.Y("name:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
            x=alt.X("value:Q", title="Mean size of the LIME weight"),
            tooltip=[alt.Tooltip("name:N", title="Column"), alt.Tooltip("value:Q", title="Mean |weight|", format=".4f")])
        ui.legend([("box", ui.GREY_DARK, "Mean |LIME weight| (0 where a column is not in someone's top 8)")])
        ui.show(base.mark_bar(cornerRadiusEnd=4, height={"band": .6}, color=ui.GREY_DARK)
                + base.mark_text(align="left", dx=4, color=ui.TEXT).encode(text=alt.Text("value:Q", format=".3f")), height=300)
        ui.caption("A second global view built from local explanations, a fresh explainer for each employee. The size counts, "
                   "not the sign: a column can push up for one person and down for another.")

    st.markdown(f"#### Do the methods agree? Top {TOP_FACTORS} columns")
    consistency         =   results["consistency"]
    bothGlobal          =   set(consistency["permutation importance"]) & set(consistency["averaged LIME"])
    rows                =   [[f"#{rank}"] + [("✓ " if column in bothGlobal else "") + ui.friendly(column) for column in row]
                             for rank, row in consistency.iterrows()]
    left, right         =   st.columns([1.6, 1], gap="large")
    with left:
        table(["Rank"] + [name[0].upper() + name[1:] for name in consistency.columns], rows)
        ui.caption("✓ = in the top 5 of both global views. Middle ranks differ because correlated columns (job level, income, "
                   "working years) share importance differently in each method.")
    with right:
        table(["", "Permutation importance", "LIME"], [
            ["Question", "Which columns does the model rely on overall?", "Why did this employee get this score?"],
            ["What changes", "One column, shuffled across real employees", f"All columns, {LIME_SAMPLES:,} made-up neighbours"],
            ["Measured", "Drop in ROC-AUC", "Change of the risk score"],
            ["Needs who left?", "Yes", "No"],
            ["Scope", "Global", "Local (global when averaged)"],
        ])


# ----- LIME stability and partial dependence (notebook 3.1, 3.8, 3.9) -----
with limeChecks:
    ui.html("<div class='legend' style='gap:22px;margin-bottom:8px'>"
            "<span><b>How LIME works:</b></span><span>① make 5,000 similar made-up employees</span>"
            "<span>② ask the forest for their risk scores</span><span>③ weight them by similarity</span>"
            f"<span>④ fit a simple linear model: its {LIME_FACTORS} strongest weights are the explanation</span></div>")
    left, right         =   st.columns([1, 1.25], gap="large")
    with left:
        st.markdown(f"#### Is LIME stable? {len(STABILITY_SEEDS)} runs with different seeds")
        stability           =   results["stability"]
        label               =   st.segmented_control("Employee", list(stability), default=list(stability)[0], required=True,
                                                     label_visibility="collapsed", key="stabilityCase")
        counts              =   stability[label]
        runs                =   len(STABILITY_SEEDS)
        data                =   pd.DataFrame({"factor": [ui.readableFactor(name) for name in counts.index], "runs": counts.to_numpy(),
                                              "state": np.where(counts.to_numpy() == runs, "In every run", "Not in every run"),
                                              "text": [f"{value}/{runs}" for value in counts]})
        base                =   alt.Chart(data).encode(
            y=alt.Y("factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)),
            x=alt.X("runs:Q", title=f"In the top 5 in … of {runs} runs", scale=alt.Scale(domain=[0, runs + 1.2]),
                    axis=alt.Axis(values=list(range(0, runs + 1, 2)))),
            tooltip=[alt.Tooltip("factor:N", title="Factor"), alt.Tooltip("runs:Q", title="Runs in the top 5")])
        ui.legend([("box", ui.ORANGE, f"{runs}/{runs}: reliable"), ("box", ui.GREY, "fewer: don't stress it")])
        ui.show(base.mark_bar(cornerRadiusEnd=4, height={"band": .6}).encode(color=alt.Color(
                    "state:N", scale=alt.Scale(domain=["In every run", "Not in every run"], range=[ui.ORANGE, ui.GREY]), legend=None))
                + base.mark_text(align="left", dx=4, color=ui.TEXT).encode(text="text:N"), height=240)
        ui.caption("LIME makes up random neighbours, so each run differs a little. Factors with few hits stand in for each "
                   "other (correlated columns). The dashboard shows the seed-42 run.")
    with right:
        st.markdown("#### In which direction do the numbers act? Partial dependence")
        curves              =   results["pdpCurves"]
        cells               =   st.columns(2)
        for number, (column, curve) in enumerate(curves.items()):
            with cells[number % 2]:
                chart               =   alt.Chart(curve).encode(
                    x=alt.X("value:Q", title=ui.friendly(column), axis=alt.Axis(tickCount=5, format="~s" if column == "MonthlyIncome" else "d")),
                    y=alt.Y("average risk:Q", title="Mean risk score", scale=alt.Scale(zero=False)),
                    tooltip=[alt.Tooltip("value:Q", title=ui.friendly(column), format=",.0f"),
                             alt.Tooltip("average risk:Q", title="Mean risk score", format=".3f")])
                ui.show(chart.mark_line(color=ui.ORANGE, strokeWidth=2) + chart.mark_circle(color=ui.ORANGE, size=35, opacity=1), height=150)
        ui.caption("Every test employee is set to the same value, step by step, and the forest's risk scores are averaged. "
                   "This shows the model's average response with the other columns as they are, not what happens if pay rises.")
