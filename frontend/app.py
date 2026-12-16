"""[FE] Dash entry point: navbar, global filters, tab routing, CSV download."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, State, callback, dcc, html

from components import FILTER_INPUTS, get_df
from data.data import load_games, top_values
from tabs import data_stats, explore, models, overview, patterns

GROUPS = [
    ("overview", "Overview", [("overview", "Overview", overview.overview)]),
    ("explore", "Explore", [("numerical", "Numerical", explore.numerical),
                            ("categorical", "Categorical", explore.categorical),
                            ("trends", "Time series (ACF)", explore.trends)]),
    ("stats", "Data & Stats", [("prep", "Data Prep & Bias", data_stats.prep),
                               ("statistics", "Statistics & Tests", data_stats.statistics)]),
    ("models", "Models", [("regression", "Regression", models.regression),
                          ("classification", "Classification", models.classification)]),
    ("patterns", "Patterns", [("pca", "PCA & Outliers", patterns.pca), ("clustering", "Clustering", patterns.clustering)]),
]
SUBTABS = {gid: subs for gid, _, subs in GROUPS}
LAYOUTS = {sid: layout for _, _, subs in GROUPS for sid, _, layout in subs}
DATASET_URL = "https://www.kaggle.com/datasets/matheusfonsecachaves/popular-video-games"
FONTS = "https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap"

my_app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP, FONTS], suppress_callback_exceptions=True,
              title="Popular Video Games Dashboard")
server = my_app.server
# Dark mode on <html> so tooltips and menus rendered outside the layout are dark too
my_app.index_string = my_app.index_string.replace("<html>", '<html data-bs-theme="dark">', 1)


def navbar():
    return dbc.Navbar(dbc.Container(html.Div([
        html.Img(src=my_app.get_asset_url("videogamelogo.png"), height="40px", alt="Video game controller logo"),
        html.H1("Popular Video Games", className="brand-title mb-0"),
    ], className="d-flex align-items-center gap-2"), fluid=True), color="dark", dark=True, className="mb-3 app-navbar")


def filter_sidebar(df):
    lo, hi = int(df["Release_Year"].min()), int(df["Release_Year"].max())
    platforms = [{"label": "All platforms", "value": "ALL"}] + [{"label": p, "value": p}
                                                               for p in top_values(df, "Platforms", 25)]
    return dbc.Card([
        dbc.CardHeader(html.Div([
            html.H6("Filters", className="mb-0"),
            dbc.DropdownMenu([dbc.DropdownMenuItem("Download filtered CSV", id="dl-csv")], label="⋯", align_end=True,
                             size="sm", color="secondary", className="ms-auto export-menu"),
            dcc.Download(id="download"),
        ], className="d-flex align-items-center")),
        dbc.CardBody([
            html.Div(dbc.Badge("—", id="f-count", color="primary", className="kpi-badge-sm"), className="mb-3"),
            html.Div([
                html.Div([
                    dbc.Label("Release years", id="f-years-label", className="small fw-semibold mb-0"),
                    html.Span(id="f-years-text", className="years-text"),
                ], className="d-flex justify-content-between align-items-baseline mb-2"),
                dbc.Tooltip("Slices the whole dataset; every chart on every tab updates.", target="f-years-label"),
                dcc.RangeSlider(id="f-years", min=lo, max=hi, step=1, value=[lo, hi], marks={lo: str(lo), hi: str(hi)},
                                tooltip={"placement": "bottom", "always_visible": False}, allowCross=False),
            ], className="mb-4"),
            html.Div([
                dbc.Label("Genres (any of)", className="small fw-semibold mb-1"),
                dcc.Dropdown(id="f-genres", multi=True, placeholder="All genres", options=top_values(df, "Genres", 30)),
            ], className="mb-3"),
            html.Div([
                dbc.Label("Platform", className="small fw-semibold mb-1"),
                dbc.Select(id="f-platform", options=platforms, value="ALL", size="sm"),
            ], className="mb-3"),
            dbc.Button("Reset filters", id="f-reset", color="secondary", outline=True, size="sm", className="w-100"),
        ]),
    ], className="shadow-sm mb-3 filter-sidebar")


def serve_layout():
    return html.Div([
        navbar(),
        dbc.Container([
            dbc.Row([
                dbc.Col(filter_sidebar(load_games()), lg=3, xxl=2),
                dbc.Col([
                    dbc.Tabs([dbc.Tab(label=lbl, tab_id=gid) for gid, lbl, _ in GROUPS], id="tabs",
                             active_tab=GROUPS[0][0], className="mb-3 app-tabs"),
                    html.Div(id="tab-content"),
                ], lg=9, xxl=10),
            ], className="g-3"),
            html.Footer(["Data: ", html.A("Popular Video Games (Kaggle)", href=DATASET_URL, target="_blank")],
                        className="app-footer"),
        ], fluid=True),
    ])


my_app.layout = serve_layout


@callback(Output("tab-content", "children"), Input("tabs", "active_tab"))
def render_tab(active):
    subs = SUBTABS.get(active, GROUPS[0][2])
    if len(subs) == 1:
        return subs[0][2]()
    return html.Div([
        dbc.Tabs([dbc.Tab(label=lbl, tab_id=sid) for sid, lbl, _ in subs], id="subtabs",
                 active_tab=subs[0][0], className="mb-3 sub-tabs"),
        html.Div(id="subtab-content"),
    ])


@callback(Output("subtab-content", "children"), Input("subtabs", "active_tab"))
def render_subtab(active):
    return LAYOUTS[active]()


@callback(Output("f-count", "children"), Output("f-years-text", "children"), *FILTER_INPUTS)
def update_count(years, genres, platform):
    return f"{len(get_df(years, genres, platform)):,} games selected", f"{years[0]} – {years[1]}"


@callback(Output("f-years", "value"), Output("f-genres", "value"), Output("f-platform", "value"),
          Input("f-reset", "n_clicks"), State("f-years", "min"), State("f-years", "max"), prevent_initial_call=True)
def reset_filters(_, lo, hi):
    return [lo, hi], [], "ALL"


@callback(Output("download", "data"), Input("dl-csv", "n_clicks"), State("f-years", "value"),
          State("f-genres", "value"), State("f-platform", "value"), prevent_initial_call=True)
def download(_, years, genres, platform):
    df = get_df(years, genres, platform).copy()
    for col in ("Genres", "Platforms", "Developers"):
        df[col] = df[col].map("; ".join)
    return dcc.send_data_frame(df.round(2).to_csv, "video_games_filtered.csv", index=False)


if __name__ == "__main__":
    my_app.run(debug=True, host="0.0.0.0", port=8080)
