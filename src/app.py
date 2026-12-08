"""Passau MedCo attrition dashboard (AIBIS Exercise 2, group 1, explainable AI with LIME).

    python src/prepare.py           once, and again after changes in src/ or the data (about 1.5 minutes)
    streamlit run src/app.py        starts the dashboard; it only reads artifacts/ and starts at once

Four pages: the one-slide dashboard for the management board, the threshold as a business decision, what-if and
LIME for single employees and the company, and the model with its global explanations.
"""
import streamlit                    as st

import prepare
import ui

from settings                       import LOGO_PATH

st.set_page_config(page_title="Passau MedCo: attrition", page_icon=":material/groups:", layout="wide",
                   initial_sidebar_state="expanded")
ui.html(ui.CSS)

pages           =   [
    st.Page("views/dashboard.py",       title="Dashboard",              icon=":material/dashboard:",    default=True),
    st.Page("views/threshold.py",       title="Threshold & costs",      icon=":material/tune:"),
    st.Page("views/whatif_lime.py",     title="What-if & LIME",         icon=":material/person_search:"),
    st.Page("views/model_xai.py",       title="Model & global XAI",     icon=":material/insights:"),
]
current         =   st.navigation(pages, position="hidden")    # drawn below the logo with page links

with st.sidebar:
    st.image(str(LOGO_PATH), width=200)
    ui.html("<div style='font-size:1.05rem;font-weight:700;color:#6D6E70;margin:4px 0 12px 0'>Passau MedCo</div>")
    for page in pages:
        st.page_link(page)
    st.caption("**Dashboard:** one slide for the management board.  \n"
               "**Threshold & costs:** where HR draws the warning line.  \n"
               "**What-if & LIME:** single employees, levers and company policies.  \n"
               "**Model & global XAI:** checks behind the numbers.")

    _, _, meta      =   ui.loadOrStop()
    reasons         =   prepare.outOfDateReasons(meta)
    if reasons:
        st.warning("The saved results may be out of date (" + "; ".join(reasons) + "). Run `python src/prepare.py` again.")
    st.caption(f"Results from {meta['created'].replace('T', ' ')} · check against the notebook: {meta['notebookCheck']}")

current.run()
