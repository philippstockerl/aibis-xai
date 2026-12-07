import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot    as plt
import pandas               as pd
import streamlit            as st

from PIL                    import Image
from pathlib                import Path
from eda                    import (getAttritionPatterns, getCleanData, getDatasetMetadata, getElbowValues, getEmployeeSegments, getHeadlineFinding, getWorkforceProfile, plotAttrition, plotElbow, plotHeadline)
from explain                import getExplanations, plotExplanation, plotImportance
from model                  import getModelResults, plotConfusionMatrix

LOGO_PATH       =   Path(__file__).resolve().parent.parent / "assets" / "Logo_Uni-Passau.png"
SMALL_GROUP     =   70
FACTOR_LABELS   =   {
    "JobRole"           :   "Job role",
    "OverTime"          :   "Overtime",
    "Department"        :   "Department",
    "BusinessTravel"    :   "Business Travel",
    "StockOptionLevel"  :   "Stock option level",
    "TenureBand"        :   "Years at company",
    "IncomeBand"        :   "Income quarter",
    "AgeBand"           :   "Age band",
    "Gender"            :   "Gender",
    "MaritalStatus"     :   "Marital status",
}   

COMPARISONS    =   [
    ("OverTime", "Yes", "No"),
    ("BusinessTravel", "Travel_Frequently", "Non-Travel"),
    ("StockOptionLevel", 0, 1),
]


# ----- Cached Data -----
@st.cache_data
def loadEmployees():
    return getCleanData()

@st.cache_resource(show_spinner="Tuning and training the models. This takes about two minutes... Please stand by!")
def loadModelResults():
    return getModelResults(loadEmployees())

@st.cache_resource(show_spinner="Explaining the model. This takes about half a minute... Please stand by!")
def loadExplanations():
    return getExplanations(loadModelResults())

@st.cache_resource
def loadLogo():
    """
    
    """
    logo        =   Image.open(LOGO_PATH).convert("RGBA")
    logo.thumbnail((600, 600))
    return logo

# ----- Helpers -----
def showFigure(figure):
    """
    
    """
    st.pyplot(figure)
    plt.close(figure)


def showAttrition(table, title, average):
    """
    
    """
    labelled        =   table.copy()
    labelled.index  =   [f"{group} (n={count}){' *' if count < SMALL_GROUP else ''}" for group, count in zip(table.index, table["employees"])]

    figure          =   plotAttrition(labelled.iloc[::-1], title, average)
    figure.axes[0].set_xlim(0, 50)
    showFigure(figure)



# ----- Pages -----
def showWorkforce():
    df          =   loadEmployees()
    profile     =   getWorkforceProfile(df)
    figures     =   profile["keyFigures"]
    finding     =   getHeadlineFinding(df)
    standout    =   finding["standout"]

    st.title("Workforce")
    st.write("Who works here and who has left. One snapshot, so no trends over time.")

    cards       =   [
        ("Employees", f"{figures['employees']:,}"),
        ("Left", f"{figures['left']:,}"),
        ("Attrition rate", f"{figures['attritionRate']}%"),
        ("Median age", f"{figures['medianAge']:.0f}"),
        ("Median income", f"{figures['medianIncome']:,.0f}"),
        ("Median years here", f"{figures['medianYears']:.0f}"),
    ]
    for column, (label, value) in zip(st.columns(len(cards)), cards):
        column.metric(label, value, border=True)

    chartColumn, sideColumn     =   st.columns([3, 1])

    with chartColumn.container(border=True):
        st.subheader("Overtime goes with leaving, most of all at job level 1")
        showFigure(plotHeadline(finding, figures["attritionRate"]))
        st.caption(f"Some bars rest on fewer than {SMALL_GROUP} people. Read those with caution.")

    with sideColumn.container(border=True):
        st.metric("Job level 1 with overtime", f"{standout['attritionRate']}% left")
        st.caption(f"of {standout['employees']} people")
        st.metric("Job level 1 without overtime", f"{standout['withoutOvertime']}% left")
        st.caption(f"{standout['leavers']} of all {figures['left']} leavers are in the first group.")

    with st.container(border=True):
        st.subheader("Attrition by factor")
        factor                      =   st.selectbox("Factor", list(FACTOR_LABELS), format_func=FACTOR_LABELS.get)
        table                       =   getAttritionPatterns(df)[factor]
        chartColumn, tableColumn    =   st.columns([1, 1])

        with chartColumn:
            showAttrition(table, f"Attrition by {FACTOR_LABELS[factor].lower()}", figures["attritionRate"])
        tableColumn.dataframe(table)
        st.caption(rf"\* under {SMALL_GROUP} employees. These are patterns, not proven causes.")

    leftColumn, rightColumn     =   st.columns([2, 3])

    with leftColumn.container(border=True):
        st.subheader("Who works here")
        category    =   st.selectbox("Category", list(profile["categories"]), format_func=FACTOR_LABELS.get)
        st.dataframe(profile["categories"][category])

    with rightColumn.container(border=True):
        st.subheader("Spread of values")
        st.dataframe(profile["numbers"].T)

    metadata    =   getDatasetMetadata()
    with st.expander("About the data"):
        st.write(f"{metadata['rows']:,} rows and {metadata['columns']} columns. "
                 f"Missing values: {metadata['missingValues']}. Duplicate rows: {metadata['duplicateRows']}. "
                 f"Removed: {', '.join(metadata['removedColumns'][:-1])} (they never change) "
                 f"and {metadata['removedColumns'][-1]} (an ID that says nothing about leaving).")


def showPrediction():
    results     =   loadModelResults()
    scores      =   results["scores"]["Random forest"]
    stayedRight, falseAlarms, missed, caught    =   scores["matrix"].ravel()

    st.title("Prediction")
    st.write("How well can the model spot who leaves? Tested on employees it has not seen.")

    first, second, third    =   st.columns(3)
    first.metric("Leavers found", f"{caught} of {caught + missed}", border=True)
    second.metric("False alarms", f"{falseAlarms}", border=True)
    third.metric("Flagged who really left", f"{scores['precision']:.0%}", border=True)

    st.warning(f"Not for decisions about individuals: {falseAlarms} of the "
               f"{caught + falseAlarms} flagged employees did not leave.")
    st.caption(f"The random forest flags an employee from a risk score of {scores['threshold']:.2f}. "
               "Its settings come from a randomized search, the threshold from a grid search for the best F1 score. "
               "Both were chosen with 5-fold cross-validation on the training data only.")

    chartColumn, tableColumn    =   st.columns([2, 3])

    with chartColumn.container(border=True):
        showFigure(plotConfusionMatrix(scores["matrix"], "Random forest"))

    with tableColumn.container(border=True):
        st.subheader("Model comparison")
        comparison  =   pd.DataFrame(results["scores"]).T.drop(columns="matrix")
        st.dataframe(comparison.astype(float))
        st.caption(f"Always guessing 'stayed' would be right {1 - results['yTest'].mean():.0%} "
                   "of the time, but would find nobody who leaves.")


def showWhy():
    explanations    =   loadExplanations()

    st.title("Why")
    st.write("What the model relies on. This shows how the model decides, not why people leave.")

    with st.container(border=True):
        st.subheader("Across all employees")
        chartColumn, textColumn     =   st.columns([3, 2])
        with chartColumn:
            showFigure(plotImportance(explanations["importance"]))
        textColumn.write("Each column is shuffled in turn. The more the model suffers, "
                         "the more it relies on that column.")

    with st.container(border=True):
        st.subheader("Three example employees")
        label       =   st.radio("Employee", list(explanations["employees"]), horizontal=True)
        employee    =   explanations["employees"][label]

        first, second, third    =   st.columns(3)
        first.metric("Risk score", f"{employee['risk']:.2f}",
                     help=f"From 0 to 1. Flagged as leaving from {loadModelResults()['thresholds']['Random forest']:.2f}. "
                          "Not an exact probability of leaving.")
        second.metric("What happened", "Left" if employee["left"] else "Stayed")
        third.metric("Explanation fit", f"{employee['fit']:.2f}",
                     help="How well LIME's simple model matches the random forest, from 0 to 1.")

        chartColumn, textColumn     =   st.columns([3, 2])
        with chartColumn:
            showFigure(plotExplanation(employee["factors"], f"{label}: what drives this prediction"))
        textColumn.write("Orange pushes the score towards leaving, grey towards staying.")


def showActions():
    df          =   loadEmployees()
    patterns    =   getAttritionPatterns(df)
    standout    =   getHeadlineFinding(df)["standout"]
    average     =   getWorkforceProfile(df)["keyFigures"]["attritionRate"]

    st.title("Actions")
    st.write("Where to look first. These are patterns in one snapshot, not proven causes.")

    st.subheader("Look first: job level 1 employees who work overtime")
    first, second, third    =   st.columns(3)
    first.metric("Employees", standout["employees"], border=True)
    second.metric("Attrition rate", f"{standout['attritionRate']}%", border=True)
    third.metric("Share of all leavers", f"{standout['shareOfLeavers']}%", border=True)

    with st.container(border=True):
        st.subheader("Other work factors to look at")
        rows    =   []
        for column, group, reference in COMPARISONS:
            table   =   patterns[column]
            rows.append({
                "Factor"        :   FACTOR_LABELS[column],
                "Group"         :   f"{group}: {table.loc[group, 'attrition %']}% of {table.loc[group, 'employees']}",
                "Compared with" :   f"{reference}: {table.loc[reference, 'attrition %']}% of {table.loc[reference, 'employees']}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Groups overlap, so do not add them up. Stock option level is mixed up with "
                   "marital status: all single employees have level 0.")

    with st.container(border=True):
        st.subheader("Employee segments")
        segments            =   getEmployeeSegments(df)
        chartColumn, _      =   st.columns([2, 1])

        with chartColumn:
            showAttrition(segments.sort_values("attrition %", ascending=False), "Attrition by segment", average)
        st.dataframe(segments)
        st.caption("A grouping aid, not types of people. The segment names are our own.")

        with st.expander("How the segments were built"):
            st.write("K-means on age, income, years at company and distance from home. "
                     "The curve has no sharp bend, so three segments is our choice.")
            leftColumn, _   =   st.columns([2, 1])
            with leftColumn:
                showFigure(plotElbow(getElbowValues(df)))

    st.subheader("Recommendations")
    st.info("Add your group's recommendations here.")


# ----- Page frame -----
st.set_page_config(page_title="Passau MedCo attrition", layout="wide")

navigation  =   st.navigation([
    st.Page(showWorkforce, title="Workforce", icon=":material/groups:", default=True),
    st.Page(showPrediction, title="Prediction", icon=":material/trending_up:"),
    st.Page(showWhy, title="Why", icon=":material/help:"),
    st.Page(showActions, title="Actions", icon=":material/checklist:"),
])

st.sidebar.markdown("**Passau MedCo**  \nEmployee attrition")
st.sidebar.caption("Analysis done on publicly available training data set")

if LOGO_PATH.exists():
    st.logo(loadLogo(), size=56)

navigation.run()
