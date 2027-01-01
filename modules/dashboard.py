"""Welcome page and shared Plotly controls."""
import streamlit as st


def show_chart(fig, key):
    st.plotly_chart(fig, key=key, theme=None, use_container_width=True,
                    config={"displaylogo": False, "displayModeBar": "hover",
                            "scrollZoom": True, "doubleClick": "reset+autosize",
                            "toImageButtonOptions": {"scale": 2}})


FEATURES = {
    "Data Profile": "Check column types, missing values and duplicates.",
    "Visualizations": "Explore distributions and correlations in interactive charts.",
    "AI Insights": "Get a written analysis and suggested next steps from Gemini.",
    "Ask AI": "Ask questions about patterns in your data.",
    "Outliers": "Find unusual values with IQR and Z-score checks.",
    "SQL Query": "Filter, group and summarize rows with SQL.",
    "Reports": "Download your findings and charts as a PDF.",
}


def home(navigate, pages, filename):
    with st.container(key="welcome"):
        st.markdown('<div class="lens-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></div>',
                    unsafe_allow_html=True)
        st.markdown("<h1>Welcome to DataLens AI</h1>", unsafe_allow_html=True)
        if filename:
            st.text(f"Active dataset · {filename}")
            st.button("Continue analysis", icon=":material/arrow_forward:", type="primary",
                      on_click=navigate, args=("Data Profile",))
        else:
            st.write("Upload a CSV, Excel or JSON file to explore your data, build charts "
                     "and get AI insights. No coding required.")
            st.button("Get started", icon=":material/upload:", type="primary",
                      on_click=navigate, args=("Upload Data",))

    st.subheader("Explore your tools")
    for row in (list(FEATURES)[:4], list(FEATURES)[4:]):
        for column, name in zip(st.columns(len(row)), row):
            with column, st.container(key=f"feature_{pages[name]}"):
                st.button(name, icon=f":material/{pages[name]}:", key=f"open_{pages[name]}",
                          on_click=navigate, args=(name,), use_container_width=True)
                st.write(FEATURES[name])
