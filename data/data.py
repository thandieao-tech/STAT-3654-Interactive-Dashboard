"""[BE] Data loading: reads the Kaggle CSV, parses list columns, and runs the cleaning step."""

import ast
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from backend import backend_api


DATA_DIR = Path(__file__).resolve().parent

NUMERIC_COLS = ["Rating", "Plays", "Playing", "Backlogs", "Wishlist", "Lists", "Reviews"]
COUNT_COLS = ["Plays", "Playing", "Backlogs", "Wishlist", "Lists", "Reviews"]
LIST_COLS = ["Genres", "Platforms", "Developers"]

NUMERIC_FEATURES = NUMERIC_COLS + ["Release_Year"]
CATEGORICAL_FEATURES = ["Primary_Genre", "Primary_Platform", "Primary_Developer", "Release_Decade"]

LABELS = {
    "Rating": "Rating (0-5)",
    "Plays": "Plays",
    "Playing": "Currently Playing",
    "Backlogs": "Backlogs",
    "Wishlist": "Wishlists",
    "Lists": "User Lists",
    "Reviews": "Reviews",
    "Release_Year": "Release Year",
    "Primary_Genre": "Primary Genre",
    "Primary_Platform": "Primary Platform",
    "Primary_Developer": "Primary Developer",
    "Release_Decade": "Release Decade",
}


def label(col):
    return LABELS.get(col, col.replace("_", " "))


def find_csv():
    csvs = sorted(DATA_DIR.glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(f"No CSV found in {DATA_DIR}. Download the Kaggle popular-video-games CSV into data/.")
    return csvs[0]


def parse_count(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper().replace(",", "")
    multiplier = 1
    if text.endswith("K"):
        multiplier, text = 1_000, text[:-1]
    elif text.endswith("M"):
        multiplier, text = 1_000_000, text[:-1]
    try:
        return float(text) * multiplier
    except ValueError:
        return np.nan


def parse_list(value):
    if isinstance(value, list):
        return value
    if pd.isna(value) or str(value).strip() in ("", "[]"):
        return []
    try:
        parsed = ast.literal_eval(str(value))
        return [str(v).strip() for v in parsed] if isinstance(parsed, (list, tuple)) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [v.strip(" '\"") for v in str(value).strip("[]").split(",") if v.strip(" '\"")]


def parse_raw(raw):
    df = raw.copy()
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed")])
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]

    for col in COUNT_COLS:
        if col in df:
            df[col] = df[col].map(parse_count)
    if "Rating" in df:
        df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

    for col in LIST_COLS:
        if col in df:
            df[col] = df[col].map(parse_list)

    dates = pd.to_datetime(df.get("Release_Date"), format="%b %d, %Y", errors="coerce")
    df["Release_Year"] = dates.dt.year.astype("Int64")
    df["Release_Decade"] = (df["Release_Year"] // 10 * 10).astype("string") + "s"

    df["Primary_Genre"] = df["Genres"].map(lambda v: v[0] if v else "Unknown")
    df["Primary_Platform"] = df["Platforms"].map(lambda v: v[0] if v else "Unknown")
    df["Primary_Developer"] = df["Developers"].map(lambda v: v[0] if v else "Unknown")
    return df


@lru_cache(maxsize=1)
def load_games():
    return backend_api.clean(pd.read_csv(find_csv())).reset_index(drop=True)


def filter_games(df, years=None, genres=None, platform=None):
    out = df
    if years:
        out = out[out["Release_Year"].between(years[0], years[1])]
    # .astype(bool): an empty object-dtype mask would otherwise be treated as a column selection
    if genres:
        out = out[out["Genres"].map(lambda g: any(x in g for x in genres)).astype(bool)]
    if platform and platform != "ALL":
        out = out[out["Platforms"].map(lambda p: platform in p).astype(bool)]
    return out


def exploded(df, col):
    return df.explode(col).dropna(subset=[col])


def top_values(df, col, n=20):
    return exploded(df, col)[col].value_counts().head(n).index.tolist()
