"""[FE] Overview tab: summary numbers, release trend, top genres, decade share."""

import dash_bootstrap_components as dbc
import plotly.express as px
from dash import Input, Output, callback, html

from components import (FILTER_INPUTS, NO_DATA, SERIES, SURFACE, card, control, empty_fig, f2, get_df, graph, radio,
                        stat, style_fig)
from data.data import exploded

TREND_METRICS = {"count": "Games released", "rating": "Mean rating", "plays": "Median plays"}


def overview():
    kpis = dbc.Row([
        dbc.Col(stat("Games in view", "ov-n"), xs=6, lg=True),
        dbc.Col(stat("Mean rating", "ov-rating", "success"), xs=6, lg=True),
        dbc.Col(stat("Rated games (%)", "ov-rated", "info"), xs=6, lg=True),
        dbc.Col(stat("Median plays", "ov-plays", "warning"), xs=6, lg=True),
        dbc.Col(stat("Mean reviews", "ov-reviews", "secondary"), xs=6, lg=True),
    ], className="g-3 mb-3")
    trend = card("Releases over time", [control("Metric", radio("ov-metric", TREND_METRICS, "count", inline=True)),
                                        graph("ov-trend", 360)])
    return html.Div([
        kpis,
        dbc.Row([dbc.Col(trend, lg=12)], className="g-3 mb-3"),
        dbc.Row([dbc.Col(card("Top 10 genres", graph("ov-genres", 360)), lg=7),
                 dbc.Col(card("Share of games by release decade", graph("ov-decades", 360)), lg=5)], className="g-3"),
    ])


@callback(Output("ov-n", "children"), Output("ov-rating", "children"), Output("ov-rated", "children"),
          Output("ov-plays", "children"), Output("ov-reviews", "children"), *FILTER_INPUTS)
def update_kpis(years, genres, platform):
    df = get_df(years, genres, platform)
    if df.empty:
        return "0", "—", "—", "—", "—"
    return (f"{len(df):,}", f2(df["Rating"].mean()), f2(df["Rating"].notna().mean() * 100),
            f2(df["Plays"].median()), f2(df["Reviews"].mean()))


@callback(Output("ov-trend", "figure"), *FILTER_INPUTS, Input("ov-metric", "value"))
def update_trend(years, genres, platform, metric):
    df = get_df(years, genres, platform)
    title = f"{TREND_METRICS[metric]} per release year"
    if df.empty:
        return empty_fig(title, NO_DATA, "Release Year", TREND_METRICS[metric])
    g = df.groupby("Release_Year")
    series = {"count": g.size(), "rating": g["Rating"].mean(), "plays": g["Plays"].median()}[metric]
    fig = px.area(series.round(2).reset_index(name="value"), x="Release_Year", y="value")
    fig.update_traces(line_width=2, hovertemplate="%{x}: %{y:,.2f}<extra></extra>")
    return style_fig(fig, title, "Release Year", TREND_METRICS[metric], height=340)


@callback(Output("ov-genres", "figure"), *FILTER_INPUTS)
def update_genres(years, genres, platform):
    df = get_df(years, genres, platform)
    if df.empty:
        return empty_fig("Top genres", NO_DATA, "Number of games", "Genre")
    counts = exploded(df, "Genres")["Genres"].value_counts().head(10).sort_values()
    fig = px.bar(x=counts.values, y=counts.index, orientation="h", text=counts.values,
                 color_discrete_sequence=[SERIES[0]])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
                      hovertemplate="%{y}: %{x:,} games<extra></extra>")
    return style_fig(fig, "Top 10 genres by number of games", "Number of games", "Genre", height=340)


@callback(Output("ov-decades", "figure"), *FILTER_INPUTS)
def update_decades(years, genres, platform):
    df = get_df(years, genres, platform)
    if df.empty:
        return empty_fig("Release decade share", NO_DATA)
    counts = df["Release_Decade"].value_counts().sort_index()
    fig = px.pie(names=counts.index, values=counts.values, hole=0.45, color_discrete_sequence=SERIES)
    fig.update_traces(texttemplate="%{percent:.2%}", sort=False, marker=dict(line=dict(color=SURFACE, width=2)),
                      hovertemplate="%{label}: %{value:,} games (%{percent:.2%})<extra></extra>")
    return style_fig(fig, "Games by release decade", legend_title="Decade", height=340)
