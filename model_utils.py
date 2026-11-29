"""Shared data-prep and modeling helpers for the NBA Rookie Longevity project.

Used by both the analysis notebook and the Streamlit app, so the app scores
players with exactly the same cleaning, features and model as the notebook.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET = "TARGET_5Yrs"

# Columns that are exact arithmetic combinations of other columns
# (REB = OREB + DREB, FGM = FGA x FG%, 3P Made = 3PA x 3P%, FTM = FTA x FT%).
REDUNDANT = ["REB", "FGM", "3P Made", "FTM"]

BASE_FEATURES = ["GP", "MIN", "PTS", "FGA", "FG%", "3PA", "3P%", "FTA", "FT%",
                 "OREB", "DREB", "AST", "STL", "BLK", "TOV"]
ENGINEERED = ["TOTAL_MIN", "TS%", "PTS_PER36", "REB_PER36", "AST_TOV", "STOCKS"]
MODEL_FEATURES = BASE_FEATURES + ENGINEERED

FEATURE_LABELS = {
    "GP": "Games played", "MIN": "Minutes per game", "PTS": "Points per game",
    "FGA": "Field-goal attempts", "FG%": "Field-goal %", "3PA": "3-point attempts",
    "3P%": "3-point %", "FTA": "Free-throw attempts", "FT%": "Free-throw %",
    "OREB": "Offensive rebounds", "DREB": "Defensive rebounds", "AST": "Assists",
    "STL": "Steals", "BLK": "Blocks", "TOV": "Turnovers",
    "TOTAL_MIN": "Total season minutes", "TS%": "True shooting %",
    "PTS_PER36": "Points per 36 min", "REB_PER36": "Rebounds per 36 min",
    "AST_TOV": "Assist-to-turnover ratio", "STOCKS": "Steals + blocks",
}


def load_raw(path):
    return pd.read_csv(path)


def clean(df):
    """Return (clean_df, log) applying the documented cleaning steps."""
    log = {"raw_rows": len(df)}
    feats = [c for c in df.columns if c not in ["Name", TARGET]]

    # 1. Exact duplicate rows (same name, stats and label)
    df = df.drop_duplicates()
    log["exact_duplicates_removed"] = log["raw_rows"] - len(df)

    # 2. Same name + identical stats but contradictory labels -> label unreliable
    n_labels = df.groupby(["Name"] + feats, dropna=False)[TARGET].transform("nunique")
    log["conflicting_label_rows_removed"] = int((n_labels > 1).sum())
    df = df[n_labels == 1].copy()

    # 3. 3P% is missing only when 3PA == 0 -> a player with no attempts shot 0%
    log["missing_3p_pct_imputed"] = int(df["3P%"].isna().sum())
    df["3P%"] = df["3P%"].fillna(0.0)

    # 4. Tidy name (asterisk marks Hall of Famers) and integer target
    df["HOF"] = df["Name"].str.contains(r"\*", regex=True)
    df["Name"] = df["Name"].str.replace("*", "", regex=False).str.strip()
    df[TARGET] = df[TARGET].astype(int)

    log["clean_rows"] = len(df)
    return df.reset_index(drop=True), log


def add_features(df):
    """Engineer per-minute, efficiency and workload features."""
    d = df.copy()
    d["TOTAL_MIN"] = d["GP"] * d["MIN"]
    shot_attempts = d["FGA"] + 0.44 * d["FTA"]
    d["TS%"] = np.where(shot_attempts > 0, d["PTS"] / (2 * shot_attempts) * 100, 0.0)
    d["PTS_PER36"] = d["PTS"] / d["MIN"] * 36
    d["REB_PER36"] = (d["OREB"] + d["DREB"]) / d["MIN"] * 36
    d["AST_TOV"] = d["AST"] / (d["TOV"] + 0.1)
    d["STOCKS"] = d["STL"] + d["BLK"]
    return d


def split(df):
    X = df[MODEL_FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def build_final_model(params):
    """Logistic-regression pipeline with the hyperparameters chosen by GridSearchCV."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=params["C"], penalty=params["penalty"],
                                     class_weight=params["class_weight"],
                                     solver="liblinear", max_iter=5000,
                                     random_state=RANDOM_STATE)),
    ])


def tier(prob, hi=0.75, lo=0.50):
    if prob >= hi:
        return "High confidence"
    if prob >= lo:
        return "Monitor"
    return "At risk"


def save_config(path, params, extra=None):
    cfg = {"params": params}
    if extra:
        cfg.update(extra)
    Path(path).write_text(json.dumps(cfg, indent=2))


def load_config(path):
    return json.loads(Path(path).read_text())
