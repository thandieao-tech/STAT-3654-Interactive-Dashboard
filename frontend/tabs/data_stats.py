"""[FE] Data & Stats tabs: cleaning, bias/split, similarity matrices, hypothesis tests."""

import dash_bootstrap_components as dbc
import plotly.express as px
from dash import Input, Output, callback, dcc, html

from backend import backend_api as be
from components import (FILTER_INPUTS, SERIES, SURFACE, badge, card, control, df_table, empty_fig, f2, get_df, graph,
                        heatmap, radio, safe_call, select, style_fig)
from data.data import NUMERIC_COLS, label, load_games

HEAD_COLS = ["Title", "Release_Year", "Primary_Genre", "Primary_Platform", "Rating", "Plays", "Backlogs", "Reviews"]
SEED = 42
KINDS = {"covariance": "Covariance", "pearson": "Pearson correlation", "euclidean": "Euclidean distance",
         "manhattan": "Manhattan distance", "cosine": "Cosine distance"}
ALPHA = 0.05


def prep():
    cleaning = card("Missing values & cleaning", [
        control("Show", radio("prep-missing-view", {"missing_before": "Before cleaning",
                                                    "missing_after": "After cleaning"}, "missing_before", inline=True)),
        html.Div(id="prep-rows", className="mb-2"),
        graph("prep-missing", 380),
    ])
    split = card("Bias & randomization: shuffled train/test split", [
        control("Test size", dcc.Slider(id="split-size", min=0.1, max=0.5, step=0.05, value=0.2,
                                        marks={0.1: "10%", 0.2: "20%", 0.3: "30%", 0.4: "40%", 0.5: "50%"})),
        html.Div(id="split-badges", className="mb-2"),
        graph("split-graph", 380),
    ])
    head = card("Cleaned data (first 10 rows)", df_table(load_games()[HEAD_COLS].head(10), 10))
    return html.Div([dbc.Row([dbc.Col(cleaning, lg=6), dbc.Col(split, lg=6)], className="g-3 mb-3"),
                     card("Cleaning method and data type per column", _methods_table(), class_name="mb-3"), head])


def _methods_table():
    r, alert = safe_call(be.cleaning_report)
    if alert:
        return alert
    t = r["missing"].merge(r["dtypes"], on="column")
    t = t[["column", "dtype_before", "dtype_after", "missing_before", "missing_after", "method"]]
    t.columns = ["Column", "Type before", "Type after", "Missing before", "Missing after", "Cleaning method"]
    return df_table(t, len(t))


@callback(Output("prep-missing", "figure"), Output("prep-rows", "children"), Input("prep-missing-view", "value"))
def update_missing(view):
    title = "Missing values per column " + ("before" if view == "missing_before" else "after") + " cleaning"
    r, alert = safe_call(be.cleaning_report)
    if alert:
        return empty_fig(title, "No result", "Missing values", "Column"), alert
    m = r["missing"].sort_values(view)
    fig = px.bar(m, x=view, y="column", orientation="h", text=view, color_discrete_sequence=[SERIES[1]])
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
                      hovertemplate="%{y}: %{x:,}<extra></extra>")
    rows = [badge(f"Rows before: {r['rows_before']:,}", "secondary"), badge(f"Rows after: {r['rows_after']:,}"),
            badge(f"Kept: {f2(r['rows_after'] / r['rows_before'] * 100)}%", "success")]
    return style_fig(fig, title, "Missing values", "Column", height=380), rows


@callback(Output("split-graph", "figure"), Output("split-badges", "children"), *FILTER_INPUTS, Input("split-size", "value"))
def update_split(years, genres, platform, size):
    title = "Class counts in the train and test sets"
    r, alert = safe_call(be.split_summary, get_df(years, genres, platform), size, SEED, True)
    if alert:
        return empty_fig(title, "No result", "Class", "Number of games"), alert
    long = r["class_counts"].melt(id_vars="label", var_name="set", value_name="games")
    fig = px.bar(long, x="label", y="games", color="set", barmode="group", text="games",
                 color_discrete_sequence=SERIES, category_orders={"set": ["train", "test"]})
    fig.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False,
                      marker_line=dict(color=SURFACE, width=1))
    badges = [badge(f"Train: {r['n_train']:,}"), badge(f"Test: {r['n_test']:,}", "info"),
              badge(f"Test share: {f2(r['n_test'] / (r['n_train'] + r['n_test']) * 100)}%", "secondary")]
    return style_fig(fig, title, "Class", "Number of games", legend_title="Set", height=380), badges


def statistics():
    sim = card("Statistics & similarity", [
        control("Matrix", radio("sim-kind", KINDS, "pearson", inline=True)),
        html.Div(id="sim-msg"),
        graph("sim-graph", 500),
    ])
    test = card(f"Hypothesis testing (α = {ALPHA})", [
        dbc.Row([
            dbc.Col(control("Test", radio("ht-test", {"t": "Two-sample t-test (means)",
                                                      "f": "F-test (variances)"}, "t")), md=6),
            dbc.Col(control("Feature", select("ht-feature", NUMERIC_COLS, "Rating")), md=6),
            dbc.Col(control("Genre A", dbc.Select(id="ht-a", size="sm")), md=6),
            dbc.Col(control("Genre B", dbc.Select(id="ht-b", size="sm")), md=6),
        ]),
        html.Div(id="ht-result"),
    ])
    return dbc.Row([dbc.Col(sim, lg=6), dbc.Col(test, lg=6)], className="g-3")


@callback(Output("sim-graph", "figure"), Output("sim-msg", "children"), *FILTER_INPUTS, Input("sim-kind", "value"))
def update_sim(years, genres, platform, kind):
    title = f"{KINDS[kind]} matrix"
    m, alert = safe_call(be.similarity, get_df(years, genres, platform), NUMERIC_COLS, kind)
    if alert:
        return empty_fig(title, "No result", "Feature", "Feature"), alert
    m = m.rename(index=label, columns=label)
    return heatmap(m, title, "Compared item", "Compared item", KINDS[kind].split()[0],
                   diverging=kind in ("covariance", "pearson"), height=500), ""


@callback(Output("ht-a", "options"), Output("ht-b", "options"), Output("ht-a", "value"), Output("ht-b", "value"),
          *FILTER_INPUTS)
def genre_choices(years, genres, platform):
    top = get_df(years, genres, platform)["Primary_Genre"].value_counts().drop("Unknown", errors="ignore").head(15)
    opts = [{"label": g, "value": g} for g in top.index]
    a = top.index[0] if len(top) else None
    b = top.index[1] if len(top) > 1 else a
    return opts, opts, a, b


@callback(Output("ht-result", "children"), *FILTER_INPUTS, Input("ht-test", "value"),
          Input("ht-feature", "value"), Input("ht-a", "value"), Input("ht-b", "value"))
def update_test(years, genres, platform, test, feature, a, b):
    if not a or not b:
        return dbc.Alert("Choose two genres.", color="secondary", className="mb-0 small")
    r, alert = safe_call(be.hypothesis_test, get_df(years, genres, platform), test, feature, a, b, ALPHA)
    if alert:
        return alert
    p = r["p_value"]
    result = dbc.Card(dbc.CardBody([
        html.Div([badge(f"Statistic: {f2(r['statistic'])}"),
                  badge(f"p-value: {f2(p)}" if p >= 0.01 else f"p-value: {p:.2e}", "danger" if p < ALPHA else "success"),
                  badge(f"n: {r['n_a']:,} / {r['n_b']:,}", "secondary")], className="mb-2"),
        html.Div([html.Strong("H0: "), r["h0"]], className="small"),
        html.Div([html.Strong("H1: "), r["h1"]], className="small"),
        html.Div([html.Strong("Conclusion: "), r["conclusion"]], className="small mt-1"),
    ]), className="bg-light border-0")
    return result
