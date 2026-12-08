"""Passau MedCo attrition dashboard (AIBIS Exercise 2, group 1, explainable AI with LIME).

    python src/prepare.py           once, and again after changes in src/ or the data (about 3 minutes)
    streamlit run src/app.py        starts the dashboard; it only reads artifacts/ and starts at once

Two pages for management (the overview and checking one employee) and two method pages (the threshold as a business
decision, and the model with its global explanations).
"""
import streamlit                    as st

import prepare
import ui

from settings                       import LOGO_PATH

st.set_page_config(page_title="Passau MedCo: attrition", page_icon=":material/groups:", layout="wide",
                   initial_sidebar_state="expanded")
ui.html(ui.CSS)

pages           =   [
    st.Page("views/dashboard.py",       title="Overview",               icon=":material/dashboard:",    default=True,
            help="One page for the management board: who leaves, what drives the warnings, one explained case and what we can do."),
    st.Page("views/whatif_lime.py",     title="Check an employee",      icon=":material/person_search:",
            help="Change one employee's overtime, pay or stock options and see the warning and its reasons (LIME); levers and company policies."),
    st.Page("views/threshold.py",       title="Threshold & costs",      icon=":material/tune:",
            help="Where HR draws the warning line: talks, leavers found and costs for each line."),
    st.Page("views/model_xai.py",       title="Model & global XAI",     icon=":material/insights:",
            help="The checks behind the numbers: model choice, settings, test results, uncertainty and global explanations."),
]
current         =   st.navigation(pages, position="hidden")    # drawn below the logo with page links

with st.sidebar:
    st.image(str(LOGO_PATH), width=200)
    ui.html("<div style='font-size:1.05rem;font-weight:700;color:#6D6E70;margin:4px 0 12px 0'>Passau MedCo</div>")
    st.markdown("**For management**")
    for page in pages[:2]:
        st.page_link(page)
    st.markdown("**Method details**")
    for page in pages[2:]:
        st.page_link(page)
    st.caption("Start with **Overview**. The method pages answer questions about the model and let HR set the warning line.")

    _, _, meta      =   ui.loadOrStop()
    reasons         =   prepare.outOfDateReasons(meta)
    if reasons:
        st.warning("The saved results may be out of date (" + "; ".join(reasons) + "). Run `python src/prepare.py` again.")
    st.caption(f"Results from {meta['created'].replace('T', ' ')} · check against the notebook: {meta['notebookCheck']}")

current.run()
