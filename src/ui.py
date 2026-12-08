"""Shared pieces of the dashboard: colours, style, loading the saved results, small HTML blocks and chart helpers.

Style and colours follow David's app (University of Passau orange and greys).
"""
import re
import altair                       as alt
import pandas                       as pd
import streamlit                    as st

import prepare

# ----- Colours -----
ORANGE          =   "#F29400"   # leaving / risk
ORANGE_TEXT     =   "#B86E00"   # orange that is readable as text
ORANGE_LIGHT    =   "#FDE8CC"   # notes, highlighted rows
GREY            =   "#9B9F9E"   # staying / comparison
GREY_DARK       =   "#5E6465"   # pushes towards staying (LIME), "with measures"
HEADING         =   "#6D6E70"
TEXT            =   "#4D4D4D"
PANEL           =   "#F2F2F2"
LINE            =   "#E3E3E3"

CSS             =   """<style>
html, body, [class*="css"], .stApp {font-family: Inter, Arial, system-ui, -apple-system, 'Segoe UI', sans-serif}
.block-container {max-width: min(96vw, 1900px); padding: 2.2rem 2.4rem 2.4rem 2.4rem}
header[data-testid="stHeader"] {background: transparent}
h1, h2, h3 {color: #6D6E70}
h2, h3 {border-left: 5px solid #F29400; padding-left: 12px}
h4 {color: #6D6E70; margin: 0 0 .35rem 0 !important; padding: 0 !important; font-size: 1.02rem !important; font-weight: 700 !important}
.hero {background: linear-gradient(120deg, #F2F2F2 0%, #F2F2F2 60%, #FDE8CC 100%); border-bottom: 3px solid #F29400;
       border-radius: 12px; padding: 20px 28px; margin-bottom: 10px}
.hero .tag {display: inline-block; background: #F2940022; color: #B86E00; border: 1px solid #F2940066; border-radius: 999px;
            padding: 2px 12px; font-size: .76rem; font-weight: 600; margin-bottom: 8px}
.hero h1 {margin: 0; font-size: 1.75rem; font-weight: 800; letter-spacing: -.02em; color: #6D6E70; padding: 0}
.hero p {margin: 6px 0 0 0; font-size: .92rem; color: #6D6E70; max-width: 1050px; line-height: 1.45}
.kpi {background: #F2F2F2; border-radius: 8px; padding: 12px 16px; height: 100%}
.kpi .v {font-size: 1.55rem; font-weight: 800; color: #F29400; line-height: 1.15; white-space: nowrap}
.kpi .l {font-size: .68rem; color: #6D6E70; text-transform: uppercase; letter-spacing: .03em; margin-top: 3px}
.kpi .s {font-size: .76rem; color: #4D4D4D; margin-top: 3px}
.rec {background: #F2F2F2; border-left: 5px solid #F29400; border-radius: 8px; padding: 12px 16px; height: 100%}
.rec b {color: #C77A00}
.rec span {display: block; font-size: .86rem; color: #4D4D4D; margin-top: 3px; line-height: 1.4}
.note {background: #FDE8CC; border-left: 5px solid #F29400; border-radius: 8px; padding: 10px 14px; font-size: .9rem;
       line-height: 1.45; color: #4D4D4D; margin: 6px 0}
.caption {font-size: .8rem; color: #6D6E70; line-height: 1.45}
.callout {display: flex; gap: 12px; align-items: center; background: #F2F2F2; border-radius: 8px; padding: 9px 14px}
.callout .big {font-size: 1.5rem; font-weight: 800; color: #F29400; white-space: nowrap}
.callout .txt {font-size: .82rem; line-height: 1.35}
.info {font-size: .88rem; line-height: 1.5; margin: 2px 0 4px 0}
.info .sub {color: #6D6E70}
.legend {display: flex; gap: 14px; font-size: .78rem; color: #4D4D4D; margin: 0 0 2px 0; flex-wrap: wrap}
.legend i {display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 5px; vertical-align: -1px}
.legend i.dash {width: 16px; height: 0; border-top: 2px dashed #4D4D4D; border-radius: 0; vertical-align: 3px}
.legend i.dot {border-radius: 50%}
.tval {font-size: 1.6rem; font-weight: 800; color: #F29400}
table.opts {width: 100%; border-collapse: collapse; font-size: .85rem; margin-top: 8px}
table.opts th {text-align: right; font-weight: 600; color: #6D6E70; font-size: .72rem; text-transform: uppercase;
               letter-spacing: .03em; padding: 6px 8px; border-bottom: 1px solid #E3E3E3}
table.opts th:first-child, table.opts td:first-child {text-align: left}
table.opts td {text-align: right; padding: 6px 8px; border-bottom: 1px solid #E3E3E3; font-variant-numeric: tabular-nums}
table.opts tr.cur td {background: #FDE8CC; font-weight: 600}
[role="tablist"] {gap: 8px; border-bottom: none; flex-wrap: wrap}
[role="tab"] {background: #F2F2F2; border: 1px solid #F2F2F2; border-radius: 999px; padding: 8px 18px; height: auto;
              color: #4D4D4D; font-weight: 600}
[role="tab"][aria-selected="true"] {background: #F29400; border-color: #F29400; color: #fff}
[role="tab"] p {color: inherit; font-weight: 600; font-size: .93rem}
.react-aria-SelectionIndicator, [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {display: none !important}
[data-testid="stMetric"] {background: #F2F2F2; border-radius: 8px; padding: 10px 14px}
[data-testid="stMetricValue"] {color: #F29400}
/* A page with growing charts (show(grow=...)) fills the window: their row takes the height left over and the columns
   pass it on to the charts. Does nothing on pages without such charts. */
[data-testid="stMainBlockContainer"]:has([class*="st-key-grow"]) {min-height: 100vh; display: flex; flex-direction: column}
[data-testid="stLayoutWrapper"]:has(> [data-testid="stHorizontalBlock"] [class*="st-key-grow"]) {flex: 1 1 auto}
[data-testid="stHorizontalBlock"]:has([class*="st-key-grow"]) > [data-testid="stColumn"] {display: flex; flex-direction: column}
</style>"""

# ----- Readable names for the model's columns -----
FRIENDLY        =   {
    "OverTime": "Overtime", "StockOptionLevel": "Stock options", "MonthlyIncome": "Monthly income",
    "JobSatisfaction": "Job satisfaction", "JobLevel": "Job level", "EnvironmentSatisfaction": "Environment satisfaction",
    "YearsSinceLastPromotion": "Years since promotion", "JobInvolvement": "Job involvement",
    "TrainingTimesLastYear": "Trainings last year", "BusinessTravel": "Business travel",
    "PercentSalaryHike": "Last salary hike %", "PerformanceRating": "Performance rating", "EducationField": "Education field",
    "WorkLifeBalance": "Work-life balance", "DistanceFromHome": "Distance from home", "Education": "Education",
    "JobRole": "Job role", "YearsInCurrentRole": "Years in role", "DailyRate": "Daily rate", "MonthlyRate": "Monthly rate",
    "RelationshipSatisfaction": "Relationship satisfaction", "Department": "Department",
    "NumCompaniesWorked": "Previous employers", "HourlyRate": "Hourly rate", "TotalWorkingYears": "Working years",
    "YearsAtCompany": "Years at company", "YearsWithCurrManager": "Years with manager",
}
TRAVEL_NAMES    =   {"Non-Travel": "No travel", "Travel_Rarely": "Travels rarely", "Travel_Frequently": "Travels frequently"}


def friendly(column):
    return FRIENDLY.get(column, column)


def readableNumber(match):
    value           =   float(match.group())
    if value == round(value):
        return f"{round(value):,}"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:,.1f}"


def readableFactor(condition):
    """
    LIME's condition in plain words: 'MonthlyIncome <= 2944.00' -> 'Monthly income ≤ 2,944', 'OverTime=Yes' -> 'Overtime: Yes'.
    """
    text            =   condition
    for column in sorted(FRIENDLY, key=len, reverse=True):
        text            =   re.sub(rf"(?<![A-Za-z]){column}(?![A-Za-z])", FRIENDLY[column], text)
    text            =   text.replace("<=", "≤").replace(">=", "≥").replace("=", ": ")
    for code, name in TRAVEL_NAMES.items():
        text            =   text.replace(code, name)
    return re.sub(r"-?\d+\.\d+", readableNumber, text)


# ----- Loading the saved results -----
@st.cache_resource(show_spinner="Loading the saved results ...")
def artifacts():
    return prepare.loadArtifacts()


def loadOrStop():
    """
    The saved results, models and meta data; stops the page with a hint when prepare.py has not run yet.
    """
    try:
        return artifacts()
    except FileNotFoundError:
        st.error("No saved results yet. Run `python src/prepare.py` once (about 3 minutes), then reload this page.")
        st.stop()


# ----- Small HTML blocks -----
def html(text):
    st.markdown(text, unsafe_allow_html=True)


def bold(text):
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def kpi(value, label, sub=""):
    subLine         =   f"<div class='s'>{sub}</div>" if sub else ""
    return f"<div class='kpi'><div class='v'>{value}</div><div class='l'>{label}</div>{subLine}</div>"


def kpiRow(items, columns=None):
    """
    One KPI card per (value, label, sub line) in a row of columns.
    """
    for column, item in zip(columns or st.columns(len(items)), items):
        column.markdown(kpi(*item), unsafe_allow_html=True)


def rec(title, text):
    return f"<div class='rec'><b>{title}</b><span>{bold(text)}</span></div>"


def note(text):
    html(f"<div class='note'>{bold(text)}</div>")


def caption(text):
    html(f"<div class='caption'>{bold(text)}</div>")


def hero(tag, title, text):
    html(f"<div class='hero'><span class='tag'>{tag}</span><h1>{title}</h1><p>{bold(text)}</p></div>")


def legend(items):
    """
    A small legend: items are (kind, colour, label) with kind 'box', 'dot', 'dash' or 'text' (a note without a mark).
    """
    marks           =   {"box": "<i style='background:{}'></i>", "dot": "<i class='dot' style='background:{}'></i>",
                         "dash": "<i class='dash' style='border-top-color:{}'></i>", "text": "<span style='color:{}'></span>"}
    html("<div class='legend'>" + "".join(f"<span>{marks[kind].format(colour)}{label}</span>" for kind, colour, label in items) + "</div>")


def percent(share, decimals=0):
    return f"{share * 100:.{decimals}f}%"


def euro(value):
    return f"{value:,.0f} €"


def chance(probability):
    """
    A calibrated chance of leaving as text ('under 1%' for tiny values).
    """
    return "under 1%" if probability < 0.01 else f"≈ {probability:.0%}"


# ----- Charts -----
GROW_LIMIT          =   380                 # pixels a growing chart may add to its base height (see show)


def show(chart, height=300, room=0, grow=None):
    """
    Draw an Altair chart in the dashboard's style. `room`: extra pixels kept free on the right for value labels behind
    the longest bar, so they are not cut off in narrow columns. `grow`: a key starting with "grow" lets the chart grow
    with the window: it takes the height left over in its column (rules at the end of CSS), at least `height` and at most
    `height` + GROW_LIMIT, so very tall windows do not get oversized bars.
    """
    fixedHeight     =   {} if grow else {"height": height}              # a growing chart takes the height of its box
    styled          =   (chart.properties(padding={"left": 5, "top": 5, "bottom": 5, "right": 5 + room}, **fixedHeight)
                         .configure_view(stroke=None)
                         .configure_axis(labelColor=TEXT, titleColor=HEADING, gridColor=LINE, domainColor=LINE,
                                         tickColor=LINE, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
                         .configure_legend(labelColor=TEXT, titleColor=HEADING, labelFontSize=12, orient="top", title=None))
    if grow is None:
        st.altair_chart(styled, width="stretch")
        return

    # A fixed-height box that CSS lets grow into the free height of its column (Streamlit sizes the box's wrapper with
    # flex-basis); the chart stretches to fill it and redraws when the window changes. A style-only st.html takes no
    # space on the page.
    st.html(f"<style>[data-testid='stLayoutWrapper']:has(> .st-key-{grow}) {{flex: 1 1 0 !important; height: auto "
            f"!important; min-height: {height}px; max-height: {height + GROW_LIMIT}px}} .st-key-{grow} {{height: 100% "
            f"!important; overflow: hidden !important}}</style>")
    with st.container(height=height, border=False, key=grow):
        st.altair_chart(styled, width="stretch", height="stretch")


def limeChart(factors, height=230, limit=None, grow=None):
    """
    LIME factors as signed bars: orange pushes towards leaving, dark grey towards staying. `grow`: see show().
    """
    data            =   factors.head(limit) if limit else factors.copy()
    data            =   data.assign(label=data["factor"].map(readableFactor),
                                    text=data["weight"].map(lambda weight: f"{weight:+.2f}".replace("-", "−")),
                                    side=data["weight"].map(lambda weight: "towards leaving" if weight > 0 else "towards staying"))
    reach           =   max(0.05, data["weight"].abs().max() * 1.4)      # headroom for the value labels on both sides
    base            =   alt.Chart(data).encode(
        y           =   alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=240)),
        x           =   alt.X("weight:Q", title="← stays   |   leaves →", scale=alt.Scale(domain=[-reach, reach])),
        tooltip     =   [alt.Tooltip("factor:N", title="LIME condition"), alt.Tooltip("weight:Q", title="weight", format="+.3f")],
    )
    bars            =   base.mark_bar(cornerRadiusEnd=4, height={"band": 0.62}).encode(
        color=alt.Color("side:N", scale=alt.Scale(domain=["towards leaving", "towards staying"], range=[ORANGE, GREY_DARK]), legend=None))
    right           =   base.transform_filter("datum.weight > 0").mark_text(align="left", dx=4, color=TEXT).encode(text="text:N")
    left            =   base.transform_filter("datum.weight <= 0").mark_text(align="right", dx=-4, color=TEXT).encode(text="text:N")
    zero            =   alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=TEXT, opacity=.5).encode(x="x:Q")
    show(bars + right + left + zero, height, room=14, grow=grow)
