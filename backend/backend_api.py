"""[BE] Back-end analytics"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_curve, silhouette_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import acf as sm_acf

SEED = 42
COUNT_COLS = ["Plays", "Playing", "Backlogs", "Wishlist", "Lists", "Reviews"]
MODEL_FEATURES = COUNT_COLS + ["Release_Year"]
LABEL = "Rating_Class"
CLASSES = ["Low", "Medium", "High"]
CLASS_BINS = [-np.inf, 3.0, 3.5, np.inf]
MAX_CLASSIFY_ROWS = 10_000
MAX_CLUSTER_ROWS = 5_000
N_DISTANCE_GENRES = 8

_report = {}


def _log_counts(frame):
    out = frame.copy()
    for col in out.columns.intersection(COUNT_COLS):
        out[col] = np.log1p(out[col])
    return out


def _sample(frame, n):
    return frame.sample(n, random_state=SEED) if len(frame) > n else frame


# ---------------------------------------------------------------- 1. Cleaning
def clean(raw):
    from data.data import parse_raw

    raw = raw.drop(columns=[c for c in raw.columns if str(c).startswith("Unnamed")])
    parsed = parse_raw(raw)
    n_dupes = int(raw.duplicated().sum())
    n_neg = (parsed[COUNT_COLS] < 0).sum()

    df = parse_raw(raw.drop_duplicates())
    df = df[df["Release_Year"].notna()].copy()
    df[COUNT_COLS] = df[COUNT_COLS].clip(lower=0)
    df["Summary"] = df["Summary"].fillna("")
    df["Release_Year"] = df["Release_Year"].astype(int)
    df["Release_Decade"] = (df["Release_Year"] // 10 * 10).astype(str) + "s"
    df[LABEL] = pd.cut(df["Rating"], bins=CLASS_BINS, labels=CLASSES, right=False).astype(object)

    methods = {
        "Rating": "kept as NaN: unrated games (median 1 play); excluded from rating-based analyses",
        "Summary": "filled with empty string",
        "Release_Year": "dropped rows (release date 'TBD')",
        "Release_Decade": "dropped rows (release date 'TBD')",
    }
    for col in COUNT_COLS:
        if n_neg[col]:
            methods[col] = f"{int(n_neg[col])} negative values clipped to 0"
    cols = [c for c in parsed.columns if c in df.columns]
    _report.update(
        rows_before=len(raw),
        rows_after=len(df),
        duplicates_dropped=n_dupes,
        missing=pd.DataFrame({
            "column": cols,
            "missing_before": [int(parsed[c].isna().sum()) for c in cols],
            "missing_after": [int(df[c].isna().sum()) for c in cols],
            "method": [methods.get(c, "none needed") for c in cols],
        }),
        dtypes=pd.DataFrame({
            "column": cols,
            "dtype_before": [str(raw[c].dtype) if c in raw else "derived" for c in cols],
            "dtype_after": [str(df[c].dtype) for c in cols],
        }),
    )
    return df


def cleaning_report():
    from data.data import load_games

    load_games()
    return _report


# ----------------------------------------------------- 2. Bias & randomization
def split_summary(df, test_size, seed, stratify):
    y = df[LABEL].dropna()
    y_train, y_test = train_test_split(y, test_size=test_size, random_state=seed, shuffle=True,
                                       stratify=y if stratify else None)
    counts = pd.DataFrame({
        "label": CLASSES,
        "train": [int((y_train == c).sum()) for c in CLASSES],
        "test": [int((y_test == c).sum()) for c in CLASSES],
    })
    unrated = df[LABEL].isna().mean() * 100
    return {
        "n_train": len(y_train),
        "n_test": len(y_test),
        "class_counts": counts,
        "bias_notes": [
            f"Selection bias: {unrated:.2f}% of games have no rating, so models only learn from games "
            "that enough Backloggd users played and rated.",
            "Self-selection / response bias: ratings come from volunteers on Backloggd, who skew toward "
            "enthusiast PC and console players rather than the general gaming population.",
            "Popularity bias: the scrape is ordered by popularity, so well-known titles are overrepresented "
            "relative to the full catalogue of released games.",
            "Temporal bias: recent games have had less time to collect plays and reviews, and future "
            "release dates are announcements rather than releases.",
            "Mitigation: rows are shuffled before a random train/test split"
            + (", stratified so each class keeps the same proportion in both sets." if stratify else "."),
        ],
    }


# ----------------------------------------------------- 3. Statistics/similarity
def similarity(df, features, kind):
    data = df[features].dropna()
    if kind == "covariance":
        return data.cov()
    if kind == "pearson":
        return data.corr(method="pearson")

    logged = _log_counts(data)
    scaled = (logged - logged.mean()) / logged.std()
    genres = df.loc[data.index, "Primary_Genre"]
    top = genres[genres != "Unknown"].value_counts().head(N_DISTANCE_GENRES).index
    centroids = scaled[genres.isin(top)].groupby(genres).mean().loc[top]
    metric = {"euclidean": "euclidean", "manhattan": "cityblock", "cosine": "cosine"}[kind]
    return pd.DataFrame(cdist(centroids, centroids, metric=metric), index=top, columns=top)


# -------------------------------------------------------------- 4. Time series
def acf(df, feature, nlags):
    yearly = df.groupby("Release_Year")[feature].mean()
    yearly = yearly.reindex(range(yearly.index.min(), yearly.index.max() + 1)).interpolate()
    nlags = min(nlags, len(yearly) - 1)
    return {
        "lags": np.arange(nlags + 1),
        "acf": sm_acf(yearly.to_numpy(), nlags=nlags),
        "conf": 1.96 / np.sqrt(len(yearly)),
        "series_name": f"mean {feature} per release year",
    }


# --------------------------------------------------------- 5. Hypothesis tests
def hypothesis_test(df, test, feature, group_a, group_b, alpha):
    a = df.loc[df["Primary_Genre"] == group_a, feature].dropna()
    b = df.loc[df["Primary_Genre"] == group_b, feature].dropna()
    if test == "t":
        statistic, p_value = stats.ttest_ind(a, b, equal_var=False)
        h0 = f"Mean {feature} of {group_a} games equals that of {group_b} games (μA = μB)."
        h1 = f"Mean {feature} differs between {group_a} and {group_b} games (μA ≠ μB)."
        effect = "means"
    else:
        statistic = a.var(ddof=1) / b.var(ddof=1)
        dfn, dfd = len(a) - 1, len(b) - 1
        p_value = 2 * min(stats.f.cdf(statistic, dfn, dfd), stats.f.sf(statistic, dfn, dfd))
        h0 = f"Variance of {feature} is equal for {group_a} and {group_b} games (σ²A = σ²B)."
        h1 = f"Variance of {feature} differs between {group_a} and {group_b} games (σ²A ≠ σ²B)."
        effect = "variances"
    if p_value < alpha:
        conclusion = (f"Reject H0 at alpha = {alpha:.2f} (p = {p_value:.2e}): the {effect} of {feature} "
                      f"differ significantly between {group_a} and {group_b}.")
    else:
        conclusion = (f"Fail to reject H0 at alpha = {alpha:.2f} (p = {p_value:.2f}): no significant "
                      f"difference in the {effect} of {feature} between {group_a} and {group_b}.")
    return {"statistic": float(statistic), "p_value": float(p_value), "h0": h0, "h1": h1,
            "conclusion": conclusion, "n_a": len(a), "n_b": len(b)}


# ----------------------------------------------------------- 6. Regression
def regression(df, model, alpha, l1_ratio, target, features):
    data = df[features + [target]].dropna()
    X, y = _log_counts(data[features]), data[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, shuffle=True)
    estimator = {
        "ols": LinearRegression(),
        "lasso": Lasso(alpha=alpha),
        "ridge": Ridge(alpha=alpha),
        "elasticnet": ElasticNet(alpha=alpha, l1_ratio=l1_ratio),
    }[model]
    pipe = make_pipeline(StandardScaler(), estimator).fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    return {
        "coefficients": pd.DataFrame({"feature": features, "coef": pipe[-1].coef_}),
        "r2_train": r2_score(y_train, pipe.predict(X_train)),
        "r2_test": r2_score(y_test, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "y_test": y_test.to_numpy(),
        "y_pred": y_pred,
    }


def vif(df, features):
    X = _log_counts(df[features].dropna())
    X = np.column_stack([np.ones(len(X)), X.to_numpy()])
    return pd.DataFrame({"feature": features,
                         "vif": [variance_inflation_factor(X, i + 1) for i in range(len(features))]})


# ---------------------------------------- 7. PCA / SVD and anomaly detection
def pca(df, features, standardize):
    X = _log_counts(df[features].dropna())
    Z = StandardScaler().fit_transform(X) if standardize else X - X.mean()
    model = PCA().fit(Z)
    singular = model.singular_values_
    return {
        "explained_variance_ratio": model.explained_variance_ratio_,
        "singular_values": singular,
        "condition_number": float(singular.max() / singular.min()),
    }


def outliers(df, feature, method, threshold):
    values = df[feature].dropna()
    if method == "iqr":
        q1, q3 = values.quantile([0.25, 0.75])
        lower, upper = q1 - threshold * (q3 - q1), q3 + threshold * (q3 - q1)
    else:
        mean, std = values.mean(), values.std()
        lower, upper = mean - threshold * std, mean + threshold * std
    is_outlier = ((df[feature] < lower) | (df[feature] > upper)).fillna(False).astype(bool)
    return {"n_outliers": int(is_outlier.sum()), "lower": float(lower), "upper": float(upper),
            "is_outlier": is_outlier}


# ---------------------------------------------------------- 8/9. Classification
CLASSIFIERS = {"knn": "K-Nearest Neighbors", "lda": "Linear Discriminant Analysis"}
DEFAULT_PARAMS = {"k": 5, "cv": 5}


def _classifier(model, params):
    return make_pipeline(StandardScaler(), {
        "knn": KNeighborsClassifier(n_neighbors=params["k"]),
        "lda": LinearDiscriminantAnalysis(),
    }[model])


def classify(df, model, test_size, params):
    data = _sample(df.dropna(subset=[LABEL]), MAX_CLASSIFY_ROWS)
    X, y = _log_counts(data[MODEL_FEATURES]), data[LABEL]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=SEED,
                                                        shuffle=True, stratify=y)
    clf = _classifier(model, params).fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)
    folds = StratifiedKFold(n_splits=params["cv"], shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(_classifier(model, params), X_train, y_train, cv=folds, scoring="accuracy")

    y_bin = label_binarize(y_test, classes=clf.classes_)
    roc = {}
    for cls in CLASSES:
        i = list(clf.classes_).index(cls)
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        roc[cls] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "cv_scores": cv_scores,
        "labels": CLASSES,
        "confusion": confusion_matrix(y_test, y_pred, labels=CLASSES),
        "roc": roc,
    }


def compare_classifiers(df, test_size):
    rows = []
    for key, name in CLASSIFIERS.items():
        r = classify(df, key, test_size, DEFAULT_PARAMS)
        rows.append({"model": name, "accuracy": r["accuracy"], "precision": r["precision"],
                     "recall": r["recall"], "f1": r["f1"],
                     "auc": np.mean([c["auc"] for c in r["roc"].values()]),
                     "cv_mean": r["cv_scores"].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 10. Clustering
def _cluster_matrix(df, features):
    data = _sample(df[features].dropna(), MAX_CLUSTER_ROWS)
    return StandardScaler().fit_transform(_log_counts(data))


def _kmeans(Z, k):
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    return model.labels_, model.inertia_


def cluster(df, k, features):
    Z = _cluster_matrix(df, features)
    labels, _ = _kmeans(Z, k)
    view = PCA(n_components=2).fit_transform(Z)
    return {
        "points": pd.DataFrame({"x": view[:, 0], "y": view[:, 1], "cluster": labels + 1}),
        "x_label": "PC1",
        "y_label": "PC2",
        "silhouette": silhouette_score(Z, labels),
    }


def choose_k(df, features, k_max):
    Z = _cluster_matrix(df, features)
    rows = []
    for k in range(2, k_max + 1):
        labels, inertia = _kmeans(Z, k)
        rows.append({"k": k, "inertia": inertia, "silhouette": silhouette_score(Z, labels)})
    return pd.DataFrame(rows)
