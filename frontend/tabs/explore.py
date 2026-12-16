"""[FE] Explore tabs: numerical and categorical feature plots, ACF correlogram."""

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, callback, html
from scipy import stats

from backend import backend_api as be
from components import (FILTER_INPUTS, MUTED, NO_DATA, SERIES, SURFACE, card, control, df_table, empty_fig, f2,
                        get_df, graph, radio, safe_call, select, style_fig)
from data.data import CATEGORICAL_FEATURES, NUMERIC_COLS, NUMERIC_FEATURES, label

PLOTS = {"hist": "Histogram + KDE", "box": "Box", "violin": "Violin", "qq": "QQ-plot"}
SAMPLE = 5000
ACF_LAGS = 20


def _sample(data):
    return data.sample(SAMPLE, random_state=0) if len(data) > SAMPLE else data


def _log10(values):
    return np.log10(values.clip(lower=0) + 1)


def numerical():
    controls = card("Controls", [
        control("Feature", select("num-feature", NUMERIC_FEATURES, "Rating")),
        control("Plot type", radio("num-plot", PLOTS, "hist")),
        control("Options", dbc.Checklist(id="num-log", switch=True, value=[],
                                         options=[{"label": "Log10 scale", "value": "log"}]),
                tip="Counts are very skewed; log10(x + 1) spreads them out and keeps zeros."),
    ])
    return dbc.Row([
        dbc.Col(controls, lg=3),
        dbc.Col([card("Distribution", graph("num-graph", 460), class_name="mb-3"),
                 card("Summary statistics", html.Div(id="num-table"))], lg=9),
    ], className="g-3")


@callback(Output("num-graph", "figure"), Output("num-table", "children"), *FILTER_INPUTS,
          Input("num-feature", "value"), Input("num-plot", "value"), Input("num-log", "value"))
def update_numerical(years, genres, platform, feature, plot, log):
    df = get_df(years, genres, platform)
    xlab = f"log10({label(feature)} + 1)" if log else label(feature)
    if df.empty:
        return empty_fig(PLOTS[plot], NO_DATA, xlab, "Density"), ""
    v = df[feature].dropna().astype(float)
    if log:
        v = _log10(v)

    fig = go.Figure()
    if plot == "hist":
        fig.add_histogram(x=v, nbinsx=40, histnorm="probability density", name="Histogram", opacity=0.6,
                          marker=dict(color=SERIES[0], line=dict(color=SURFACE, width=1)),
                          hovertemplate="%{x}: %{y:.2f}<extra></extra>")
        s = _sample(v)
        if s.nunique() > 1:
            grid = np.linspace(s.min(), s.max(), 200)
            fig.add_scatter(x=grid, y=stats.gaussian_kde(s)(grid), mode="lines", name="KDE",
                            line=dict(color=SERIES[1], width=2), hovertemplate="%{x:.2f}: %{y:.2f}<extra></extra>")
        style_fig(fig, f"Histogram + KDE of {label(feature)}", xlab, "Density", legend_title="", height=460)
    elif plot == "qq":
        (osm, osr), (slope, intercept, _) = stats.probplot(_sample(v), dist="norm")
        fig.add_scatter(x=osm, y=osr, mode="markers", name="Sample quantiles",
                        marker=dict(color=SERIES[0], size=6, opacity=0.6),
                        hovertemplate="theoretical %{x:.2f}<br>sample %{y:.2f}<extra></extra>")
        fig.add_scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Normal line",
                        line=dict(color=SERIES[1], width=2, dash="dash"))
        style_fig(fig, f"QQ-plot of {label(feature)} vs. normal", "Theoretical quantiles",
                  f"Sample quantiles ({xlab})", legend_title="", height=460)
    else:
        if plot == "box":
            fig.add_box(y=v, name=label(feature), marker_color=SERIES[0], boxmean=True, hoverinfo="y")
        else:
            fig.add_violin(y=v, name=label(feature), line_color=SERIES[0], box_visible=True, meanline_visible=True,
                           points=False)
        style_fig(fig, f"{PLOTS[plot]} plot of {label(feature)}", "Feature", xlab, height=460)

    d = v.describe()
    table = pd.DataFrame([{"Count": int(d["count"]), "Mean": d["mean"], "Std": d["std"], "Min": d["min"],
                           "Q1": d["25%"], "Median": d["50%"], "Q3": d["75%"], "Max": d["max"],
                           "Skew": float(v.skew()), "Missing": int(df[feature].isna().sum())}])
    return fig, df_table(table)


def categorical():
    controls = card("Controls", [
        control("Feature", select("cat-feature", CATEGORICAL_FEATURES, "Primary_Genre")),
        control("Chart", radio("cat-chart", {"bar": "Bar (sorted)", "pie": "Pie"}, "bar")),
    ])
    cross = card("Top 4 genres by decade", [
        control("Bar mode", radio("cross-mode", {"group": "Grouped", "stack": "Stacked"}, "group", inline=True)),
        graph("cross-graph", 420),
    ])
    return dbc.Row([
        dbc.Col(controls, lg=3),
        dbc.Col([card("Top 10 categories", graph("cat-graph", 460), class_name="mb-3"), cross], lg=9),
    ], className="g-3")


@callback(Output("cat-graph", "figure"), *FILTER_INPUTS, Input("cat-feature", "value"), Input("cat-chart", "value"))
def update_categorical(years, genres, platform, feature, chart):
    df = get_df(years, genres, platform)
    title = f"Number of games by {label(feature).lower()} (top 10)"
    if df.empty:
        return empty_fig(title, NO_DATA, "Number of games", label(feature))
    counts = df[feature].value_counts().drop("Unknown", errors="ignore").head(10)

    if chart == "pie":
        fig = px.pie(names=counts.index, values=counts.values, color_discrete_sequence=SERIES)
        fig.update_traces(texttemplate="%{percent:.2%}", marker=dict(line=dict(color=SURFACE, width=2)),
                          hovertemplate="%{label}: %{value:,} (%{percent:.2%})<extra></extra>")
        return style_fig(fig, title, legend_title=label(feature), height=460)

    counts = counts.sort_values()
    fig = px.bar(x=counts.values, y=counts.index.astype(str), orientation="h", text=counts.values,
                 color_discrete_sequence=[SERIES[0]])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
                      hovertemplate="%{y}: %{x:,} games<extra></extra>")
    return style_fig(fig, title, "Number of games", label(feature), height=460)


@callback(Output("cross-graph", "figure"), *FILTER_INPUTS, Input("cross-mode", "value"))
def update_cross(years, genres, platform, mode):
    df = get_df(years, genres, platform)
    title = "Games per decade by primary genre"
    if df.empty:
        return empty_fig(title, NO_DATA, "Release decade", "Number of games")
    top = df["Primary_Genre"].value_counts().drop("Unknown", errors="ignore").head(4).index
    counts = (df[df["Primary_Genre"].isin(top)].groupby(["Release_Decade", "Primary_Genre"])
              .size().reset_index(name="games"))
    fig = px.bar(counts, x="Release_Decade", y="games", color="Primary_Genre",
                 barmode="group" if mode == "group" else "relative",
                 category_orders={"Primary_Genre": list(top)}, color_discrete_sequence=SERIES)
    fig.update_traces(marker_line=dict(color=SURFACE, width=1),
                      hovertemplate="%{x} · %{fullData.name}: %{y:,}<extra></extra>")
    return style_fig(fig, title, "Release decade", "Number of games", legend_title="Primary genre", height=420)


def trends():
    return card("Autocorrelation (ACF) correlogram", [
        control("Yearly series", select("acf-feature", NUMERIC_COLS, "Rating")),
        html.Div(id="acf-msg"),
        graph("acf-graph", 440),
    ])


@callback(Output("acf-graph", "figure"), Output("acf-msg", "children"), *FILTER_INPUTS,
          Input("acf-feature", "value"))
def update_acf(years, genres, platform, feature):
    r, alert = safe_call(be.acf, get_df(years, genres, platform), feature, ACF_LAGS)
    if alert:
        return empty_fig(f"ACF of yearly {label(feature).lower()}", "No result", "Lag (years)", "Autocorrelation"), alert
    lags, vals, conf = list(r["lags"]), list(r["acf"]), float(r["conf"])
    fig = go.Figure()
    for lag, v in zip(lags, vals):
        fig.add_scatter(x=[lag, lag], y=[0, v], mode="lines", line=dict(color=SERIES[0], width=2),
                        showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=lags, y=vals, mode="markers", name="ACF", marker=dict(color=SERIES[0], size=8),
                    hovertemplate="lag %{x}: %{y:.2f}<extra></extra>")
    fig.add_hrect(y0=-conf, y1=conf, fillcolor=SERIES[0], opacity=0.12, line_width=0)
    fig.add_scatter(x=[None], y=[None], mode="lines", name=f"95% band (±{f2(conf)})",
                    line=dict(color=SERIES[0], width=8), opacity=0.25)
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    return style_fig(fig, f"ACF of {r['series_name']}", "Lag (years)", "Autocorrelation", legend_title="",
                     height=420), ""
