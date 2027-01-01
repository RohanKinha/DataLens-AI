"""Interactive Plotly charts for DataLens AI."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PALETTE = ["#38BDF8", "#A78BFA", "#2DD4BF", "#FBBF24", "#FB7185",
           "#818CF8", "#F472B6", "#A3E635", "#FB923C", "#67E8F9"]
RAMP = ["#2DD4BF", "#38BDF8", "#818CF8", "#A78BFA", "#E879F9"]


def style(fig, title="", height=350):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#172338", plot_bgcolor="#172338",
        font=dict(family="Inter, Arial, sans-serif", color="#B8C8DD", size=12),
        title=dict(text=title, font=dict(size=16, color="#F8FAFC"), x=.045),
        height=height, margin=dict(l=45, r=24, t=55 if title else 15, b=40),
        hoverlabel=dict(bgcolor="#0B1120", font_color="#F8FAFC"),
        colorway=PALETTE, legend=dict(orientation="h", y=-.22),
        dragmode="zoom", bargap=.28, barcornerradius=5,
    )
    axes = dict(automargin=True, gridcolor="#304059", zerolinecolor="#40526C",
                fixedrange=False, griddash="dot")
    fig.update_xaxes(**axes, showgrid=False)
    fig.update_yaxes(**axes)
    return fig


def bars(counts, title="", height=320):
    fig = go.Figure(go.Bar(
        x=counts.index.astype(str), y=counts.values,
        marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(counts))],
        hovertemplate="%{x}<br>%{y:,} rows<extra></extra>",
    ))
    fig.update_xaxes(type="category")
    return style(fig, title, height)


def trend(series):
    # Use row positions even for non-sequential dataframe indices.
    y = series.reset_index(drop=True)
    step = max(1, int(np.ceil(len(y) / 1500)))
    values = y.groupby(y.index // step).mean() if step > 1 else y
    x = values.index * step + 1
    fig = go.Figure(go.Scatter(
        x=x, y=values, name="Block mean" if step > 1 else str(series.name),
        mode="lines+markers" if len(x) <= 80 else "lines",
        line=dict(color=PALETTE[0], width=3), marker=dict(size=6),
        fill="tozeroy", fillcolor="rgba(56,189,248,.12)",
    ))
    if len(values) > 2:
        window = min(7, max(2, len(values) // 5))
        fig.add_scatter(x=x, y=values.rolling(window).mean(), mode="lines",
                        name=f"{window}-point average", line=dict(color=PALETTE[1], width=2.5))
    style(fig, height=285)
    fig.update_layout(hovermode="x unified", legend=dict(y=1.04, yanchor="bottom"),
                      margin_t=38)
    fig.update_xaxes(title="Row" if step == 1 else f"First row of each {step}-row block")
    return fig


def plot_distribution_histograms(df, numeric_cols):
    figures = []
    for col in numeric_cols:
        values = df[col].dropna().to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        counts, edges = np.histogram(values, bins=min(32, max(1, int(np.sqrt(len(values))))))
        colors = px.colors.sample_colorscale(RAMP, np.linspace(0, 1, len(counts)))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.2, .8],
                            vertical_spacing=.04)
        fig.add_trace(go.Box(x=values, marker_color=PALETTE[1], name=col), row=1, col=1)
        fig.add_trace(go.Bar(
            x=(edges[:-1] + edges[1:]) / 2, y=counts, width=np.diff(edges)*.95,
            marker_color=colors, customdata=np.column_stack([edges[:-1], edges[1:]]),
            hovertemplate="%{customdata[0]:.5g} – %{customdata[1]:.5g}<br>%{y:,} rows<extra></extra>",
        ), row=2, col=1)
        fig.update_layout(showlegend=False)
        fig.update_yaxes(title="Rows", row=2, col=1)
        figures.append((col, style(fig, col)))
    return figures


def plot_correlation_heatmap(corr_matrix):
    if len(corr_matrix) < 2:
        return None
    fig = go.Figure(go.Heatmap(
        x=corr_matrix.columns, y=corr_matrix.index, z=corr_matrix.values,
        colorscale=["#FB7185", "#843D61", "#243047", "#17658B", "#38BDF8"],
        zmin=-1, zmax=1, colorbar=dict(title="r", thickness=12),
        texttemplate="%{z:.2f}" if len(corr_matrix) <= 12 else None,
        hovertemplate="%{x} × %{y}<br>r = %{z:.3f}<extra></extra>", hoverongaps=False,
    ))
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category", autorange="reversed")
    return style(fig, height=min(900, max(410, 38*len(corr_matrix))))


def plot_categorical_bar_charts(df, categorical_cols):
    return [(col, bars(df[col].value_counts().head(15), f"{col} · Top values"))
            for col in categorical_cols if df[col].notna().any()]


def plot_missing_values(missing_df):
    data = missing_df[missing_df["Missing Count"] > 0].sort_values("Missing %")
    if data.empty:
        return None
    fig = go.Figure(go.Bar(
        x=data["Missing %"], y=data["Column"], orientation="h",
        customdata=data["Missing Count"],
        marker=dict(color=data["Missing %"], cmin=0, cmax=100,
                    colorscale=[[0, "#2DD4BF"], [.1, "#FBBF24"], [.4, "#FB923C"], [1, "#F43F5E"]]),
        hovertemplate="%{y}<br>%{customdata:,} missing (%{x:.2f}%)<extra></extra>",
    ))
    fig.update_xaxes(ticksuffix="%")
    fig.update_yaxes(type="category")
    return style(fig, "Missing cells by column", max(310, 32*len(data)+100))


def _color_dimension(df, fallback):
    for col in df.select_dtypes(include=["object", "string", "category", "bool"]):
        if 2 <= df[col].nunique() <= len(PALETTE):
            return col
    return fallback


def plot_scatter_high_correlation(df, top_correlations, max_plots=6):
    figures = []
    for _, row in top_correlations.head(max_plots).iterrows():
        a, b = row["Column A"], row["Column B"]
        color = _color_dimension(df, b)
        data = df[list(dict.fromkeys([a, b, color]))].dropna(subset=[a, b]).copy()
        if color != b:
            data[color] = data[color].astype("string").fillna("(missing)")
        fig = px.scatter(data, x=a, y=b, color=color, opacity=.75,
                         color_discrete_sequence=PALETTE, color_continuous_scale=RAMP,
                         trendline="ols", trendline_scope="overall", trendline_color_override="#FBBF24")
        fig.update_layout(coloraxis_showscale=False)
        figures.append((f"{a}_vs_{b}", style(fig, f"{a} × {b} · r = {row['Correlation']:.2f}", 400)))
    return figures


def plot_outlier_boxplots(df, iqr_bounds, numeric_cols):
    figures = []
    for col in numeric_cols[:12]:
        values = df[col].dropna()
        if values.empty or col not in iqr_bounds:
            continue
        low, high = iqr_bounds[col]
        fig = go.Figure(go.Box(y=values, name=col, boxmean=True, boxpoints=False,
                               line_color=PALETTE[0], fillcolor="rgba(56,189,248,.22)"))
        for label, bound, points, color in [
            ("Lower", low, values[values < low], "#FBBF24"),
            ("Upper", high, values[values > high], "#FB7185"),
        ]:
            fig.add_hline(y=bound, line_dash="dot", line_color=color,
                          annotation_text=f"{label} {bound:.3g}", annotation_position="top left")
            fig.add_scatter(x=[col]*len(points), y=points, mode="markers",
                            marker_color=color, name=f"{label} outliers")
        fig.update_layout(showlegend=False)
        figures.append((col, style(fig, col)))
    return figures


def plot_pairplot_matrix(df, numeric_cols, max_cols=5):
    cols = numeric_cols[:max_cols]
    if len(cols) < 2:
        return None
    color = _color_dimension(df, cols[0])
    data = df[list(dict.fromkeys(cols + [color]))].dropna(subset=cols).copy()
    if data.empty:
        return None
    if color not in cols:
        data[color] = data[color].astype("string").fillna("(missing)")
    fig = px.scatter_matrix(data, dimensions=cols, color=color,
                            color_discrete_sequence=PALETTE, color_continuous_scale=RAMP)
    fig.update_traces(diagonal_visible=False, marker=dict(size=5, opacity=.68))
    return style(fig, height=650)
