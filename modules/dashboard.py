"""Overview and chart controls shared by DataLens AI pages."""
import pandas as pd
import streamlit as st
from modules import visualizer


def sample_data():
    return pd.DataFrame({
        "Revenue": [2450, 3180, 2920, 4050, 3780, 4350, 4870, 4350, 5280, 4960,
                    5810, 5360, 6220, 5790, 6380, 7400, 6890, 7820, 7350, 8420],
        "Orders": [32, 43, 36, 58, 46, 51, 62, 56, 72, 68, 76, 69, 83, 74, 88, 95, 93, 102, 91, 117],
        "Category": ["Home", "Tech", "Office", "Sports", "Books", "Travel"]*2
                    + ["Home", "Tech", "Tech", "Office", "Tech", "Sports", "Home", "Books"],
        "Channel": ["Web", "Store", "Web", "Mobile", None]*4,
    })


def show_chart(fig, key):
    st.plotly_chart(fig, key=key, theme=None, use_container_width=True,
                    config={"displaylogo": False, "displayModeBar": "hover",
                            "scrollZoom": True, "doubleClick": "reset+autosize",
                            "toImageButtonOptions": {"scale": 2}})


def overview(df, profile, navigate):
    missing = int(profile["missing_info"]["Missing Count"].sum())
    metrics = st.columns(3)
    metrics[0].metric("Total Rows", f"{len(df):,}")
    metrics[1].metric("Columns", f"{len(df.columns):,}")
    metrics[2].metric("Data Completeness", f"{1 - missing / df.size:.1%}",
                      help="Share of all cells with a value.")
    numeric = [c for c in profile["column_types"]["numeric"] if df[c].notna().any()]
    categorical = [c for c in profile["column_types"]["categorical"] if df[c].notna().any()]
    with st.container(key="panel_trend"):
        title, control = st.columns([3, 2], vertical_alignment="center")
        if numeric:
            title.markdown("**Trend by row**")
            field = control.selectbox("Measure", numeric, label_visibility="collapsed")
            show_chart(visualizer.trend(df[field]), "trend_" + field)
        else:
            title.markdown("**Populated cells by column**")
            show_chart(visualizer.bars(df.count().nlargest(12), height=285), "populated")

    left, right = st.columns([1.25, 1])
    with left, st.container(key="panel_distribution"):
        title, control = st.columns([3, 2], vertical_alignment="center")
        if categorical:
            title.markdown("**Category distribution**")
            field = control.selectbox("Category", categorical, label_visibility="collapsed")
            counts = df[field].value_counts()
            show_chart(visualizer.bars(counts.head(8), height=235), "counts_" + field)
            if len(counts) > 8:
                st.caption("Top 8 categories by row count")
        elif numeric:
            title.markdown("**Distribution**")
            field = control.selectbox("Distribution", numeric, label_visibility="collapsed")
            show_chart(dict(st.session_state.dist_figs)[field], "overview_dist_" + field)
        else:
            st.markdown("**Column types**")
            st.dataframe(df.dtypes.astype(str).rename("Type"))
    with right, st.container(key="panel_highlights"):
        st.markdown(":violet[:material/auto_awesome: **Dataset highlights**]")
        if missing:
            most = profile["missing_info"].nlargest(1, "Missing Count").iloc[0]
            st.write(f"{missing:,} empty cells. {most['Column']} has the most ({most['Missing Count']:,}).")
        else:
            st.write("Every cell has a value.")
        st.divider()
        pairs = profile["top_correlations"]
        if not pairs.empty:
            pair = pairs.iloc[0]
            st.write(f"Strongest correlation between {pair['Column A']} and {pair['Column B']} "
                     f"(r = {pair['Correlation']:.2f}).")
        else:
            st.write(f"Duplicate rows account for {profile['duplicate_pct']:.1f}% of the data.")
        st.divider()
        if st.session_state.insights_text:
            st.markdown(st.session_state.insights_text[:180] + "…")
        st.button("View AI Insights", icon=":material/auto_awesome:", on_click=navigate,
                  args=("AI Insights",), use_container_width=True)
