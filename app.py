"""Signaling games simulator. Run with:  streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="Signaling games", page_icon="📨", layout="wide")

pages = st.navigation(
    {
        "Signaling games": [
            st.Page("views/home.py", title="Overview", icon=":material/home:", default=True),
        ],
        "Phase 1 · Start": [
            st.Page("views/single_run.py", title="One sender, one receiver", icon=":material/science:"),
        ],
        "Phase 2 · Check": [
            st.Page("views/batch.py", title="Many runs", icon=":material/stacked_bar_chart:"),
        ],
    }
)
pages.run()
