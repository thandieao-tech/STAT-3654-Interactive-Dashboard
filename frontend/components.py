"""[FE] Shared plot theme and UI building blocks (cards, controls, badges, tables)."""

import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.io as pio
from dash import Input, dcc, html

from data.data import filter_games, label, load_games

SERIES = ["#8f7cf7", "#f2994a", "#3cc4b4", "#e8c547", "#ef6b6b", "#5aa2f0", "#e86fb0", "#6cc070"]
SEQUENTIAL = ["#2a2552", "#3b3274", "#4f4396", "#6757b8", "#8f7cf7", "#b4a7fa", "#dcd5fd"]
SEQUENTIAL_SCALE = [[i / (len(SEQUENTIAL) - 1), c] for i, c in enumerate(SEQUENTIAL)]
DIVERGING = [[0.0, "#8f7cf7"], [0.5, "#34304f"], [1.0, "#f2994a"]]
WARNING, CRITICAL = "#f5b942", "#ef5f5f"
SURFACE = "#1d1a3b"
INK, INK_2, MUTED = "#f3f0ff", "#c9c3e6", "#8c86ad"
GRID, AXIS = "#2e2a52", "#433d6e"
FONT = 'Nunito, system-ui, -apple-system, "Segoe UI", sans-serif'
GRAPH_CONFIG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}

_axis_style = dict(showgrid=True, gridcolor=GRID, linecolor=AXIS, zeroline=False, automargin=True,
                   ticks="outside", tickcolor=AXIS, title=dict(font=dict(color=INK_2), standoff=12))
pio.templates["games"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, size=13, color=INK_2),
    title=dict(font=dict(size=16, color=INK), x=0.01, xanchor="left"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    colorway=SERIES,
    margin=dict(l=60, r=24, t=56, b=56),
    xaxis=_axis_style,
    yaxis=_axis_style,
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK_2)),
    hoverlabel=dict(bgcolor="#2a2552", bordercolor=SERIES[0], font=dict(family=FONT, color=INK)),
    bargap=0.2,
    colorscale=dict(sequential=SEQUENTIAL_SCALE, diverging=DIVERGING),
))
pio.templates.default = "games"

NO_DATA = "No games match the filters"
FILTER_INPUTS = [Input("f-years", "value"), Input("f-genres", "value"), Input("f-platform", "value")]


def get_df(years, genres, platform):
    return filter_games(load_games(), years, genres, platform)


def f2(value):
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return str(value)


def style_fig(fig, title, x=None, y=None, legend_title=None, height=420, subtitle=None):
    fig.update_layout(title_text=title, height=height)
    if subtitle:
        fig.update_layout(title_subtitle=dict(text=subtitle, font=dict(size=12, color=MUTED)),
                          margin_t=72)
    if x is not None:
        fig.update_xaxes(title_text=x, showgrid=True)
    if y is not None:
        fig.update_yaxes(title_text=y, showgrid=True)
    if legend_title is not None:
        fig.update_layout(legend_title_text=legend_title, showlegend=True)
    return fig


def empty_fig(title, message, x="", y=""):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=14, color=MUTED))
    style_fig(fig, title, x, y)
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    return fig


def heatmap(matrix, title, x, y, zlabel, diverging=False, height=460, fmt=",.2f", subtitle=None):
    z = matrix.values.astype(float)
    lim = float(abs(z).max()) or 1.0
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in matrix.columns], y=[str(i) for i in matrix.index],
        colorscale=DIVERGING if diverging else SEQUENTIAL_SCALE,
        zmin=-lim if diverging else None, zmax=lim if diverging else None,
        text=[[format(int(round(v)) if fmt.endswith("d") else v, fmt) for v in row] for row in z], texttemplate="%{text}",
        colorbar=dict(title=zlabel, tickformat=fmt), hovertemplate=f"%{{y}} × %{{x}}: %{{z:{fmt}}}<extra></extra>"))
    style_fig(fig, title, x, y, height=height, subtitle=subtitle)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def safe_call(fn, *args):
    """Return (result, None), or (None, alert) when the back end raises (e.g. too few games after filtering)."""
    try:
        return fn(*args), None
    except Exception as e:
        return None, dbc.Alert([html.Strong("Back-end error: "), f"{type(e).__name__}: {e}"],
                               color="danger", className="mb-0 small")


def card(title, body, class_name=""):
    return dbc.Card([dbc.CardHeader(html.H6(title, className="mb-0")), dbc.CardBody(body)],
                    className=f"shadow-sm {class_name}")


def panel(body, class_name=""):
    """A card with no header, for a single figure that carries its own title."""
    return dbc.Card(dbc.CardBody(body), className=f"shadow-sm {class_name}")


def metric(label_text, value, sub=None):
    return html.Div([html.Div(label_text, className="metric-label"), html.Div(value, className="metric-value"),
                     html.Div(sub, className="metric-sub") if sub else None], className="metric")


def graph(graph_id, height=420):
    return dbc.Spinner(dcc.Graph(id=graph_id, config=GRAPH_CONFIG, style={"height": f"{height}px"}),
                       color="primary", size="sm", delay_show=250)


def control(label_text, component, tip=None):
    if not tip:
        return html.Div([dbc.Label(label_text, className="form-label small fw-semibold mb-1"), component],
                        className="mb-3")
    label_id = f"{component.id}-label"
    return html.Div([
        dbc.Label([label_text, html.Span(" ⓘ", className="text-muted")], id=label_id,
                  className="form-label small fw-semibold mb-1"),
        dbc.Tooltip(tip, target=label_id, placement="top"),
        component,
    ], className="mb-3")


def select(control_id, columns, value):
    return dbc.Select(id=control_id, options=[{"label": label(c), "value": c} for c in columns], value=value,
                      size="sm")


def radio(control_id, options, value, inline=False):
    return dbc.RadioItems(id=control_id, options=[{"label": v, "value": k} for k, v in options.items()],
                          value=value, inline=inline)


def stat(label_text, value_id, color="primary"):
    return html.Div([html.Div(label_text, className="kpi-label"),
                     dbc.Badge("—", id=value_id, color=color, className="kpi-badge")], className="kpi")


def badge(text, color="primary"):
    return dbc.Badge(text, color=color, className="me-1 kpi-badge-sm")


def df_table(df, max_rows=15):
    def cell(v):
        if isinstance(v, float):
            return html.Td(f2(v), className="text-end num")
        if isinstance(v, (list, tuple)):
            return html.Td(", ".join(map(str, v[:3])) + (" …" if len(v) > 3 else ""))
        return html.Td(str(v))

    df = df.head(max_rows)
    return dbc.Table([html.Thead(html.Tr([html.Th(str(c)) for c in df.columns])),
                      html.Tbody([html.Tr([cell(v) for v in r]) for _, r in df.iterrows()])],
                     bordered=False, hover=True, striped=True, size="sm", responsive=True, className="mb-0 small")
