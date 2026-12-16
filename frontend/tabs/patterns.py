"""[FE] Patterns tabs: PCA, anomaly detection, and k-means clustering."""

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html
from plotly.subplots import make_subplots

from backend import backend_api as be
from components import (CRITICAL, FILTER_INPUTS, MUTED, SERIES, badge, card, control, df_table, empty_fig, f2,
                        get_df, graph, panel, radio, safe_call, select, style_fig)
from data.data import NUMERIC_COLS, label

VARIANCE_TARGET = 90
THRESHOLDS = {"iqr": 1.5, "zscore": 3.0}
K_MAX = 10


def pca():
    out_controls = dbc.Row([
        dbc.Col(control("Feature", select("out-feature", NUMERIC_COLS, "Plays")), md=6),
        dbc.Col(control("Method", radio("out-method", {"iqr": "IQR (1.5 × IQR)", "zscore": "Z-score (|z| > 3)"},
                                        "iqr", inline=True)), md=6),
    ])
    return html.Div([
        card("PCA (standardized numerical features)", [
            html.Div(id="pca-badges", className="mb-2"),
            graph("pca-scree", 380),
        ], class_name="mb-3"),
        card("Anomaly detection", [out_controls, html.Div(id="out-badges", className="mb-2"), graph("out-graph", 400),
                                   html.Div(id="out-removal", className="mt-3")]),
    ])


@callback(Output("pca-scree", "figure"), Output("pca-badges", "children"), *FILTER_INPUTS)
def update_pca(years, genres, platform):
    df = get_df(years, genres, platform)
    r, alert = safe_call(be.pca, df, NUMERIC_COLS, True)
    if alert:
        return empty_fig("Scree plot", "No result", "Principal component", "Explained variance (%)"), alert

    evr = np.asarray(r["explained_variance_ratio"]) * 100
    pcs = [f"PC{i + 1}" for i in range(len(evr))]
    cum = np.cumsum(evr)
    scree = go.Figure()
    scree.add_bar(x=pcs, y=evr, name="Per component", marker_color=SERIES[0], text=[f2(v) for v in evr],
                  textposition="outside", hovertemplate="%{x}: %{y:.2f}%<extra></extra>")
    scree.add_scatter(x=pcs, y=cum, name="Cumulative", mode="lines+markers", line=dict(color=SERIES[1], width=2),
                      marker_size=8, hovertemplate="%{x}: %{y:.2f}%<extra></extra>")
    scree.add_hline(y=VARIANCE_TARGET, line_dash="dash", line_color=MUTED, annotation_text=f"{VARIANCE_TARGET}% target")
    style_fig(scree, "Scree plot: explained variance", "Principal component", "Explained variance (%)",
              legend_title="", height=380)

    sv = ", ".join(f2(v) for v in r["singular_values"])
    badges = [badge(f"Condition number: {f2(r['condition_number'])}", "warning"),
              badge(f"Singular values: {sv}", "secondary"),
              badge(f"PCs for {VARIANCE_TARGET}% variance: {int(np.searchsorted(cum, VARIANCE_TARGET) + 1)}"),
              badge(f"PC1 + PC2: {f2(cum[min(1, len(cum) - 1)])}%", "success")]
    return scree, badges


@callback(Output("out-graph", "figure"), Output("out-badges", "children"), Output("out-removal", "children"),
          *FILTER_INPUTS,
          Input("out-feature", "value"), Input("out-method", "value"))
def update_outliers(years, genres, platform, feature, method):
    df = get_df(years, genres, platform)
    thresh = THRESHOLDS[method]
    title = f"{label(feature)}: outliers by {'IQR' if method == 'iqr' else 'z-score'} (threshold {f2(thresh)})"
    r, alert = safe_call(be.outliers, df, feature, method, thresh)
    if alert:
        return empty_fig(title, "No result", "Release Year", label(feature)), alert, ""
    d = df[["Release_Year", feature, "Title"]].assign(Status=r["is_outlier"].map({True: "Outlier", False: "Normal"}))
    d = d.dropna(subset=[feature])
    d = d.sample(min(len(d), 8000), random_state=0)
    fig = px.scatter(d, x="Release_Year", y=feature, color="Status", hover_name="Title", opacity=0.5,
                     render_mode="webgl", color_discrete_map={"Normal": SERIES[0], "Outlier": CRITICAL},
                     category_orders={"Status": ["Normal", "Outlier"]})
    fig.update_traces(marker_size=8)
    for bound, name in ((r["lower"], "lower"), (r["upper"], "upper")):
        fig.add_hline(y=bound, line_dash="dash", line_color=MUTED, annotation_text=f"{name}: {f2(bound)}")
    log = feature != "Rating"
    fig.update_yaxes(type="log" if log else "linear")
    style_fig(fig, title, "Release Year", label(feature) + (" (log scale)" if log else ""),
              legend_title="Status", height=400)
    pct = r["n_outliers"] / max(len(df), 1) * 100
    before = df[feature].dropna()
    after = df.loc[~r["is_outlier"], feature].dropna()
    removal = pd.DataFrame([{"Data": name, "Games": f"{len(v):,}", "Mean": v.mean(), "Median": v.median(),
                             "Std": v.std(), "Max": v.max()} for name, v in (("Before removal", before),
                                                                           ("After removal", after))])
    removal = html.Div([html.Div(f"Effect of removing the outliers on {label(feature).lower()}",
                                 className="small fw-semibold mb-1"), df_table(removal)])
    return fig, [badge(f"Outliers: {r['n_outliers']:,}", "danger"), badge(f"Share: {f2(pct)}%", "secondary"),
                 badge(f"Bounds: [{f2(r['lower'])}, {f2(r['upper'])}]", "primary")], removal


def clustering():
    controls = panel(dbc.Row([
        dbc.Col(control("Number of clusters k", dcc.Slider(id="cl-k", min=2, max=8, step=1, value=3,
                                                           marks={i: str(i) for i in range(2, 9)}),
                        tip="Use the elbow and silhouette plots below to choose k."), lg=6),
        dbc.Col(html.Div(id="cl-badges"), lg=6, className="d-flex align-items-center"),
    ], className="g-3 compact-controls"), class_name="mb-3")
    return html.Div([
        controls,
        panel(graph("cl-scatter", 460), class_name="mb-3"),
        panel(graph("cl-k-graph", 380)),
    ])


@callback(Output("cl-scatter", "figure"), Output("cl-badges", "children"), *FILTER_INPUTS, Input("cl-k", "value"))
def update_clusters(years, genres, platform, k):
    r, alert = safe_call(be.cluster, get_df(years, genres, platform), k, NUMERIC_COLS)
    if alert:
        return empty_fig(f"K-means clusters (k = {k})", "No result", "PC1", "PC2"), alert
    order = [f"Cluster {i}" for i in range(1, k + 1)]
    p = r["points"].assign(cluster=lambda d: "Cluster " + d["cluster"].astype(str))
    f_sc = px.scatter(p, x="x", y="y", color="cluster", opacity=0.55, render_mode="webgl",
                      color_discrete_sequence=SERIES, category_orders={"cluster": order})
    f_sc.update_traces(marker_size=8, hovertemplate="%{x:.2f}, %{y:.2f}<extra></extra>")
    style_fig(f_sc, f"K-means clusters (k = {k})", r["x_label"], r["y_label"], legend_title="Cluster", height=460,
              subtitle="Standardized numerical features, projected onto the first two principal components")
    return f_sc, [badge(f"Silhouette: {f2(r['silhouette'])}", "success"), badge(f"k = {k}")]


@callback(Output("cl-k-graph", "figure"), *FILTER_INPUTS)
def update_k(years, genres, platform):
    r, alert = safe_call(be.choose_k, get_df(years, genres, platform), NUMERIC_COLS, K_MAX)
    if alert:
        return empty_fig("Choosing k: elbow and silhouette", "No result", "k", "Inertia")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Inertia (elbow)", "Silhouette score"))
    for col, (y, name, color) in enumerate([(r["inertia"], "Inertia", SERIES[0]),
                                            (r["silhouette"], "Silhouette", SERIES[1])], start=1):
        fig.add_scatter(x=r["k"], y=y, mode="lines+markers", name=name, line=dict(color=color, width=2),
                        marker_size=8, hovertemplate="k=%{x}: %{y:,.2f}<extra></extra>", row=1, col=col)
        fig.update_yaxes(title_text=name, row=1, col=col)
    style_fig(fig, "Choosing k for K-means", legend_title="Measure", height=380)
    fig.update_xaxes(title_text="k", showgrid=True, dtick=1)
    return fig
