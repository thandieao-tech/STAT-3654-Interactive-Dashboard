"""[FE] Static report figures (matplotlib/seaborn) and PrettyTable summary tables."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from prettytable import PrettyTable
from scipy import stats

from backend import backend_api as be
from data.data import NUMERIC_COLS, NUMERIC_FEATURES, label, load_games

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
CLASSES = be.CLASSES
PALETTE = dict(zip(CLASSES, ["#ef6b6b", "#e8c547", "#3cc4b4"]))
SEED = 42
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold", "axes.titlesize": 13, "lines.linewidth": 2})


def log10(values):
    return np.log10(values.clip(lower=0) + 1)


def style(ax, title, x, y, legend=False):
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(True, alpha=0.4)
    if legend:
        ax.legend(title=legend if isinstance(legend, str) else None)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}.png")


def f2(v):
    return f"{v:,.2f}"


df = load_games()
rated = df.dropna(subset=["Rating"]).copy()
rated["Rating_Class"] = pd.Categorical(rated["Rating_Class"], CLASSES, ordered=True)
for col in be.COUNT_COLS:
    rated[f"log_{col}"] = log10(rated[col])
sample = rated.sample(3000, random_state=SEED)
years = df[df["Release_Year"].between(1980, 2023)]
top_genres = df["Primary_Genre"].value_counts().drop("Unknown").head(4).index


def line_plot():
    d = years[years["Primary_Genre"].isin(top_genres)]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(d, x="Release_Year", y="Rating", hue="Primary_Genre", hue_order=top_genres, errorbar=None, ax=ax)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    style(ax, "Mean rating per release year, top 4 genres (1980-2023)", "Release year", "Mean rating (0-5)",
          "Primary genre")
    save(fig, "01_line_rating_by_year")


def bar_grouped_stacked():
    d = df[df["Primary_Genre"].isin(top_genres)]
    pivot = d.groupby(["Release_Decade", "Primary_Genre"]).size().unstack(fill_value=0)[top_genres]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    pivot.plot(kind="bar", ax=axes[0], width=0.8)
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="{:,.0f}", fontsize=7, rotation=90, padding=2)
    pivot.plot(kind="bar", stacked=True, ax=axes[1], width=0.8)
    axes[1].bar_label(axes[1].containers[-1], labels=[f"{t:,}" for t in pivot.sum(axis=1)], fontsize=8, padding=2)
    for ax, mode in zip(axes, ("Grouped", "Stacked")):
        ax.margins(y=0.12)
        ax.tick_params(axis="x", rotation=0)
        style(ax, f"{mode}: games per decade by primary genre", "Release decade", "Number of games", "Primary genre")
    save(fig, "02_bar_grouped_stacked")


def count_plot():
    order = df["Primary_Genre"].value_counts().drop("Unknown").head(10).index
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.countplot(df, y="Primary_Genre", order=order, color="#5aa2f0", ax=ax)
    ax.bar_label(ax.containers[0], fmt="{:,.0f}", padding=3)
    style(ax, "Top 10 primary genres (sorted)", "Number of games", "Primary genre")
    save(fig, "03_count_genres")


def pie_chart():
    counts = df["Primary_Genre"].value_counts().drop("Unknown")
    shares = pd.concat([counts.head(6), pd.Series({"Other": counts.iloc[6:].sum()})])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(shares, autopct="%.2f%%", startangle=90, pctdistance=0.8, wedgeprops=dict(edgecolor="white"),
           colors=sns.color_palette("deep", len(shares)))
    ax.legend(shares.index, title="Primary genre", loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_title("Share of games by primary genre")
    save(fig, "04_pie_genres")


def hist_kde():
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(rated, x="Rating", bins=40, kde=True, color="#8f7cf7", ax=ax, label="Histogram + KDE")
    mean = rated["Rating"].mean()
    ax.axvline(mean, color="#ef6b6b", ls="--", label=f"Mean = {f2(mean)}")
    style(ax, "Distribution of game ratings", "Rating (0-5)", "Number of games", True)
    save(fig, "05_hist_kde_rating")


def density_plot():
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(rated, x="log_Plays", hue="Rating_Class", hue_order=CLASSES, palette=PALETTE, fill=True,
                common_norm=False, alpha=0.3, ax=ax)
    style(ax, "Density of plays by rating class", "log10(Plays + 1)", "Density")
    ax.get_legend().set_title("Rating class")
    save(fig, "06_density_plays_by_class")


def pair_plot():
    cols = ["Rating", "log_Plays", "log_Backlogs", "log_Wishlist", "log_Reviews"]
    g = sns.pairplot(sample[cols + ["Rating_Class"]], hue="Rating_Class", hue_order=CLASSES, palette=PALETTE,
                     corner=True, plot_kws=dict(s=10, alpha=0.5), diag_kind="kde")
    for ax in g.axes.flat:
        if ax is not None:
            ax.grid(True, alpha=0.4)
    g._legend.set_title("Rating class")
    g.figure.suptitle("Pair plot of rating and log10 engagement counts (3,000-game sample)", y=1.02,
                      fontweight="bold")
    save(g.figure, "07_pair_plot")


def corr_heatmap():
    corr = df[NUMERIC_FEATURES].corr().rename(index=label, columns=label)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, linewidths=0.5,
                cbar_kws={"label": "Pearson r"}, ax=ax)
    style(ax, "Pearson correlation of numerical features", "Feature", "Feature")
    save(fig, "08_corr_heatmap")


def qq_plot():
    (osm, osr), (slope, intercept, r) = stats.probplot(sample["Rating"], dist="norm")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(osm, osr, s=10, alpha=0.5, label="Sample quantiles")
    ax.plot(osm, slope * osm + intercept, color="#ef6b6b", label=f"Normal line (r = {f2(r)})")
    style(ax, "QQ-plot of rating vs. normal distribution", "Theoretical quantiles", "Rating quantiles", True)
    save(fig, "09_qq_rating")


def box_plot():
    genres = rated["Primary_Genre"].value_counts().drop("Unknown").head(6).index
    d = rated[rated["Primary_Genre"].isin(genres)]
    order = d.groupby("Primary_Genre")["Rating"].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(d, x="Primary_Genre", y="Rating", order=order, hue="Primary_Genre", palette="deep", legend=False,
                ax=ax)
    style(ax, "Rating by primary genre (top 6, sorted by median)", "Primary genre", "Rating (0-5)")
    save(fig, "10_box_rating_by_genre")


def violin_plot():
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.violinplot(rated, x="Rating_Class", y="log_Wishlist", order=CLASSES, hue="Rating_Class", palette=PALETTE,
                   legend=False, inner="quartile", ax=ax)
    style(ax, "Wishlists by rating class", "Rating class", "log10(Wishlist + 1)")
    save(fig, "11_violin_wishlist_by_class")


def area_plot():
    d = years[years["Primary_Genre"].isin(top_genres)]
    pivot = d.groupby(["Release_Year", "Primary_Genre"]).size().unstack(fill_value=0)[top_genres]
    fig, ax = plt.subplots(figsize=(11, 5))
    pivot.plot.area(ax=ax, alpha=0.8)
    style(ax, "Games released per year by primary genre (stacked, 1980-2023)", "Release year", "Number of games",
          "Primary genre")
    save(fig, "12_area_releases")


def joint_plots():
    for kind, name in (("scatter", "13a_joint_scatter"), ("kde", "13b_joint_kde")):
        kw = dict(s=12, alpha=0.4) if kind == "scatter" else dict(fill=True)
        g = sns.jointplot(sample, x="log_Plays", y="Rating", hue="Rating_Class", hue_order=CLASSES, palette=PALETTE,
                          kind=kind, height=7, **kw)
        g.ax_joint.set_xlabel("log10(Plays + 1)")
        g.ax_joint.set_ylabel("Rating (0-5)")
        g.ax_joint.grid(True, alpha=0.4)
        g.ax_joint.get_legend().set_title("Rating class")
        g.figure.suptitle(f"Joint plot ({kind}): rating vs. plays", y=1.02, fontweight="bold")
        save(g.figure, name)


def plot_3d_contour():
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection="3d")
    for cls in CLASSES:
        d = sample[sample["Rating_Class"] == cls]
        ax.scatter(d["log_Plays"], d["log_Backlogs"], d["Rating"], s=8, alpha=0.5, color=PALETTE[cls], label=cls)
    ax.set_zlabel("Rating (0-5)")
    style(ax, "3D view: plays, backlogs and rating", "log10(Plays + 1)", "log10(Backlogs + 1)", "Rating class")
    save(fig, "14a_3d_scatter")

    x, y = rated["log_Plays"], rated["Rating"]
    kde = stats.gaussian_kde(np.vstack([sample["log_Plays"], sample["Rating"]]))
    xx, yy = np.meshgrid(np.linspace(x.min(), x.max(), 120), np.linspace(y.min(), y.max(), 120))
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(9, 6))
    filled = ax.contourf(xx, yy, zz, levels=12, cmap="viridis")
    lines = ax.contour(xx, yy, zz, levels=6, colors="white", linewidths=0.8)
    ax.clabel(lines, fmt="%.2f", fontsize=8)
    fig.colorbar(filled, ax=ax, label="Density", format="%.2f")
    style(ax, "Contour plot: joint density of plays and rating", "log10(Plays + 1)", "Rating (0-5)")
    ax.set_axisbelow(False)
    ax.grid(True, color="white", alpha=0.25)
    save(fig, "14b_contour")


def story_subplots():
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, col in zip(axes.flat, ["Plays", "Backlogs", "Wishlist", "Reviews"]):
        sns.kdeplot(rated, x=f"log_{col}", hue="Rating_Class", hue_order=CLASSES, palette=PALETTE, common_norm=False,
                    fill=True, alpha=0.25, ax=ax)
        style(ax, f"{col} by rating class", f"log10({col} + 1)", "Density")
        ax.get_legend().set_title("Rating class")
    fig.suptitle("Higher-rated games attract more engagement on every count", fontweight="bold", fontsize=15)
    save(fig, "15_subplots_engagement_story")


def acf_plot():
    r = be.acf(df, "Rating", 20)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.stem(r["lags"], r["acf"], basefmt="k-", label="ACF")
    ax.fill_between(r["lags"], -r["conf"], r["conf"], alpha=0.2, label=f"95% band (±{f2(r['conf'])})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    style(ax, f"ACF / correlogram of {r['series_name']}", "Lag (years)", "Autocorrelation", True)
    save(fig, "16_acf_rating")


def regression_fit():
    r = be.regression(df, "ridge", 1.0, 0.5, "Rating", be.COUNT_COLS)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(r["y_test"], r["y_pred"], s=8, alpha=0.3, label="Test games")
    lims = [min(r["y_test"].min(), r["y_pred"].min()), max(r["y_test"].max(), r["y_pred"].max())]
    ax.plot(lims, lims, "--", color="#ef6b6b", label="Perfect fit")
    style(ax, f"Ridge regression fit (R² test = {f2(r['r2_test'])}, RMSE = {f2(r['rmse'])})", "Actual rating",
          "Predicted rating", True)
    save(fig, "17_regression_fit")


def classifier_figures():
    r = be.classify(df, "lda", 0.2, be.DEFAULT_PARAMS)
    fig, ax = plt.subplots(figsize=(7, 6))
    for cls, c in r["roc"].items():
        ax.plot(c["fpr"], c["tpr"], color=PALETTE[cls], label=f"{cls} (AUC = {f2(c['auc'])})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance (AUC = 0.50)")
    style(ax, "LDA ROC curves (one-vs-rest)", "False positive rate", "True positive rate", "Class")
    save(fig, "18_roc_lda")

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(pd.DataFrame(r["confusion"], index=r["labels"], columns=r["labels"]), annot=True, fmt=",d",
                cmap="Blues", linewidths=0.5, cbar_kws={"label": "Games"}, ax=ax)
    style(ax, f"LDA confusion matrix (accuracy = {f2(r['accuracy'])})", "Predicted class", "True class")
    save(fig, "19_confusion_lda")


def pca_scree():
    r = be.pca(df, NUMERIC_COLS, True)
    evr = r["explained_variance_ratio"] * 100
    pcs = [f"PC{i + 1}" for i in range(len(evr))]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(pcs, evr, label="Per component")
    ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.plot(pcs, np.cumsum(evr), "o-", color="#f2994a", label="Cumulative")
    ax.axhline(90, ls="--", color="grey", label="90% target")
    style(ax, f"PCA scree plot (condition number = {f2(r['condition_number'])})", "Principal component",
          "Explained variance (%)", True)
    save(fig, "20_pca_scree")


def cluster_scatter():
    r = be.cluster(df, 3, NUMERIC_COLS)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(r["points"], x="x", y="y", hue="cluster", palette="deep", s=12, alpha=0.6, ax=ax)
    style(ax, f"K-means clusters, k = 3 (silhouette = {f2(r['silhouette'])})", r["x_label"], r["y_label"])
    ax.get_legend().set_title("Cluster")
    save(fig, "21_cluster_scatter")


def tables():
    out = []

    rep = be.cleaning_report()
    t = PrettyTable(["Column", "Missing before", "Missing after", "Method"], title="Cleaning summary")
    for _, row in rep["missing"].iterrows():
        t.add_row([row["column"], f"{row['missing_before']:,}", f"{row['missing_after']:,}", row["method"]])
    out.append(t)

    t = PrettyTable(["Feature", "Count", "Mean", "Std", "Min", "Median", "Max"], title="Numerical summary")
    for col in NUMERIC_FEATURES:
        d = df[col].describe()
        fmt = (lambda v: f"{v:.2f}") if col == "Release_Year" else f2
        t.add_row([label(col), f"{int(d['count']):,}"] + [fmt(d[k]) for k in ("mean", "std", "min", "50%", "max")])
    out.append(t)

    g = df[df["Primary_Genre"] != "Unknown"].groupby("Primary_Genre")
    top = g.size().sort_values(ascending=False).head(10)
    t = PrettyTable(["Primary genre", "Games", "Share (%)", "Mean rating"], title="Top 10 genres")
    for genre, n in top.items():
        t.add_row([genre, f"{n:,}", f2(n / len(df) * 100), f2(g["Rating"].mean()[genre])])
    out.append(t)

    cmp = be.compare_classifiers(df, 0.2)
    t = PrettyTable(["Model", "Accuracy", "Precision", "Recall", "F1", "AUC", "CV mean"], title="Classifier comparison")
    for _, row in cmp.iterrows():
        t.add_row([row["model"]] + [f2(row[k]) for k in ("accuracy", "precision", "recall", "f1", "auc", "cv_mean")])
    out.append(t)

    text = "\n\n".join(t.get_string() for t in out)
    print(text)
    (OUT / "tables.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    for make in (line_plot, bar_grouped_stacked, count_plot, pie_chart, hist_kde, density_plot, pair_plot,
                 corr_heatmap, qq_plot, box_plot, violin_plot, area_plot, joint_plots, plot_3d_contour, story_subplots,
                 acf_plot, regression_fit, classifier_figures, pca_scree, cluster_scatter, tables):
        make()
