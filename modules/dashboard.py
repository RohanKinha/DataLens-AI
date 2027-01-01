"""Shared Plotly controls."""
import streamlit as st


def show_chart(fig, key):
    st.plotly_chart(fig, key=key, theme=None, use_container_width=True,
                    config={"displaylogo": False, "displayModeBar": "hover",
                            "scrollZoom": True, "doubleClick": "reset+autosize",
                            "toImageButtonOptions": {"scale": 2}})
