"""[FE] Models tabs: regression/regularization and classification results."""

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, callback, dcc, html

from backend import backend_api as be
from components import (CRITICAL, FILTER_INPUTS, MUTED, SERIES, WARNING, badge, card, control, df_table, empty_fig, f2,
                        get_df, graph, heatmap, metric, panel, radio, safe_call, style_fig)
from data.data import label

MODELS = {"ols": "OLS", "lasso": "Lasso (L1)", "ridge": "Ridge (L2)", "elasticnet": "Elastic net"}
TARGET = "Rating"
PREDICTORS = ["Plays", "Playing", "Backlogs", "Wishlist", "Lists", "Reviews"]
L1_RATIO = 0.5
TEST_SIZE = 0.2
METRICS = {"model": "Model", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
           "auc": "AUC", "cv_mean": "CV mean accuracy"}


def regression():
    controls = card("Model", [
        html.P(["Predicting ", html.Strong("Rating"), " from the six engagement counts."], className="small"),
        control("Regularization", radio("reg-model", MODELS, "ridge")),
        control("α (log10)", dcc.Slider(id="reg-alpha", min=-3, max=2, step=0.5, value=0,
                                        marks={-3: "0.001", -1: "0.1", 0: "1", 2: "100"}),
                tip="Regularization strength; ignored for OLS."),
    ])
    return dbc.Row([
        dbc.Col(controls, lg=3),
        dbc.Col([
            html.Div(id="reg-badges", className="mb-2"),
            dbc.Row([dbc.Col(panel(graph("reg-coef", 400)), lg=6),
                     dbc.Col(panel(graph("reg-fit", 400)), lg=6)],
                    className="g-3 mb-3"),
            panel(graph("reg-vif", 340)),
        ], lg=9),
    ], className="g-3")


@callback(Output("reg-coef", "figure"), Output("reg-fit", "figure"), Output("reg-vif", "figure"),
          Output("reg-badges", "children"), *FILTER_INPUTS, Input("reg-model", "value"), Input("reg-alpha", "value"))
def update_regression(years, genres, platform, model, log_alpha):
    df = get_df(years, genres, platform)
    alpha = 10 ** log_alpha
    t_coef = f"{MODELS[model]} coefficients for {label(TARGET)}"
    t_fit = f"{MODELS[model]}: actual vs. predicted {label(TARGET)}"

    vif, alert = safe_call(be.vif, df, PREDICTORS)
    if alert:
        f_vif = empty_fig("VIF per predictor", "No result", "VIF", "Predictor")
    else:
        v = vif.sort_values("vif")
        f_vif = px.bar(v, x="vif", y=v["feature"].map(label), orientation="h", text="vif",
                       color_discrete_sequence=[SERIES[0]])
        f_vif.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        f_vif.add_vline(x=5, line_dash="dash", line_color=WARNING, annotation_text="5 (moderate)")
        f_vif.add_vline(x=10, line_dash="dash", line_color=CRITICAL, annotation_text="10 (severe)")
        style_fig(f_vif, "Multicollinearity: VIF per predictor", "VIF", "Predictor", height=340,
                  subtitle="Variance inflation factor; above 5 is moderate, above 10 severe")

    r, alert = safe_call(be.regression, df, model, alpha, L1_RATIO, TARGET, PREDICTORS)
    if alert:
        return (empty_fig(t_coef, "No result", "Coefficient", "Predictor"),
                empty_fig(t_fit, "No result", "Actual", "Predicted"), f_vif, alert)

    c = r["coefficients"].sort_values("coef")
    f_coef = px.bar(c, x="coef", y=c["feature"].map(label), orientation="h", text="coef",
                    color=np.where(c["coef"] >= 0, "Positive", "Negative"),
                    color_discrete_map={"Positive": SERIES[0], "Negative": SERIES[1]})
    f_coef.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
    style_fig(f_coef, t_coef, "Coefficient", "Predictor", legend_title="Sign", height=400)

    y, yp = np.asarray(r["y_test"]), np.asarray(r["y_pred"])
    if len(y) > 5000:
        idx = np.random.default_rng(0).choice(len(y), 5000, replace=False)
        y, yp = y[idx], yp[idx]
    f_fit = px.scatter(x=y, y=yp, opacity=0.4, render_mode="webgl", color_discrete_sequence=[SERIES[0]])
    f_fit.update_traces(name="Test games", showlegend=True, marker_size=8,
                        hovertemplate="actual %{x:.2f}<br>predicted %{y:.2f}<extra></extra>")
    lo, hi = float(min(y.min(), yp.min())), float(max(y.max(), yp.max()))
    f_fit.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect fit", line=dict(color=MUTED, dash="dash"))
    style_fig(f_fit, t_fit, f"Actual {label(TARGET)}", f"Predicted {label(TARGET)}", legend_title="", height=400,
              subtitle="Test set")

    badges = [badge(f"R² train: {f2(r['r2_train'])}"), badge(f"R² test: {f2(r['r2_test'])}", "success"),
              badge(f"RMSE: {f2(r['rmse'])}", "warning"), badge(f"α: {f2(alpha)}", "secondary")]
    return f_coef, f_fit, f_vif, badges


def classification():
    controls = panel(html.Div([
        html.Span("Classifier", className="small fw-semibold me-3"),
        dbc.RadioItems(id="clf-model", options=[{"label": v, "value": k} for k, v in be.CLASSIFIERS.items()],
                       value="knn", inline=True),
        html.Span(f"{1 - TEST_SIZE:.0%}/{TEST_SIZE:.0%} train/test split · {be.DEFAULT_PARAMS['cv']}-fold CV",
                  className="small text-muted ms-lg-auto"),
    ], className="d-flex flex-wrap align-items-center gap-2 compact-controls"), class_name="mb-3")
    return html.Div([
        controls,
        html.Div(id="clf-metrics", className="mb-3"),
        dbc.Row([dbc.Col(panel(graph("clf-cm", 420)), lg=6),
                 dbc.Col(panel(graph("clf-roc", 420)), lg=6)], className="g-3 mb-3"),
        dbc.Row([dbc.Col(panel(graph("clf-cv-graph", 360)), lg=5),
                 dbc.Col(card("Compare all classifiers", html.Div(id="cmp-table")), lg=7)], className="g-3"),
    ])


@callback(Output("clf-cm", "figure"), Output("clf-roc", "figure"), Output("clf-cv-graph", "figure"),
          Output("clf-metrics", "children"), *FILTER_INPUTS, Input("clf-model", "value"))
def update_classification(years, genres, platform, model):
    name = be.CLASSIFIERS[model]
    r, alert = safe_call(be.classify, get_df(years, genres, platform), model, TEST_SIZE, be.DEFAULT_PARAMS)
    if alert:
        return (empty_fig(f"{name}: confusion matrix", "No result", "Predicted class", "True class"),
                empty_fig(f"{name}: ROC curves", "No result", "False positive rate", "True positive rate"),
                empty_fig(f"{name}: CV accuracy", "No result", "Fold", "Accuracy"), alert)

    f_cm = heatmap(pd.DataFrame(r["confusion"], index=r["labels"], columns=r["labels"]), f"{name}: confusion matrix",
                   "Predicted class", "True class", "Games", height=420, fmt=",d", subtitle="Test set counts")

    f_roc = go.Figure()
    for i, (cls, c) in enumerate(r["roc"].items()):
        f_roc.add_scatter(x=c["fpr"], y=c["tpr"], mode="lines", name=f"{cls} (AUC {f2(c['auc'])})",
                          line=dict(color=SERIES[i % len(SERIES)], width=2),
                          hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>")
    f_roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance (AUC 0.50)",
                      line=dict(color=MUTED, dash="dash", width=1))
    style_fig(f_roc, f"{name}: ROC curves", "False positive rate", "True positive rate",
              legend_title="Class", height=420, subtitle="One-vs-rest, test set")

    scores = np.asarray(r["cv_scores"])
    f_cv = px.bar(x=[f"Fold {i + 1}" for i in range(len(scores))], y=scores, text=[f2(s) for s in scores],
                  color_discrete_sequence=[SERIES[0]])
    f_cv.update_traces(textposition="outside", cliponaxis=False, name="Fold accuracy", showlegend=True)
    f_cv.add_hline(y=scores.mean(), line_dash="dash", line_color=SERIES[1], annotation_text=f"mean {f2(scores.mean())}")
    style_fig(f_cv, f"{name}: cross-validation accuracy", "Fold", "Accuracy", legend_title="", height=360,
              subtitle=f"{len(scores)}-fold, training set")
    f_cv.update_yaxes(range=[0, 1.05])

    metrics = dbc.Row([dbc.Col(metric(lbl, f2(v), sub), xs=6, md=True) for lbl, v, sub in [
        ("Accuracy", r["accuracy"], "test set"), ("Precision", r["precision"], "test set"),
        ("Recall", r["recall"], "test set"), ("F1", r["f1"], "test set"),
        ("CV accuracy", scores.mean(), f"± {f2(scores.std())}")]], className="g-3")
    return f_cm, f_roc, f_cv, metrics


@callback(Output("cmp-table", "children"), *FILTER_INPUTS)
def update_compare(years, genres, platform):
    r, alert = safe_call(be.compare_classifiers, get_df(years, genres, platform), TEST_SIZE)
    if alert:
        return alert
    return df_table(r.sort_values("accuracy", ascending=False).rename(columns=METRICS))
